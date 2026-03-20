from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_BASE_URL = os.getenv('BACKEND_API_URL', 'http://localhost:8000')
DOCUMENT_TYPE_OPTIONS = [
    'purchase_contract',
    'sale_deed',
    'property_donation',
    'monetary_donation',
    'power_of_attorney',
    'notarial_will',
    'mortgage_deed',
    'family_composition_certificate',
    'unknown',
]

st.title('Chat')
st.caption('Ask questions about indexed estate-planning documents via `/api/chat`.')


def parse_csv_list(raw_value: str) -> list[str]:
    return [item.strip() for item in raw_value.split(',') if item.strip()]


def build_filters(
    *,
    document_types: list[str],
    person_names_raw: str,
    document_ids_raw: str,
    date_from_raw: str,
    date_to_raw: str,
) -> dict[str, Any]:
    filters: dict[str, Any] = {}

    person_names = parse_csv_list(person_names_raw)
    document_ids = parse_csv_list(document_ids_raw)

    if document_types:
        filters['document_types'] = document_types
    if person_names:
        filters['person_names'] = person_names
    if document_ids:
        filters['document_ids'] = document_ids
    if date_from_raw.strip():
        filters['date_from'] = date_from_raw.strip()
    if date_to_raw.strip():
        filters['date_to'] = date_to_raw.strip()

    return filters


def post_chat_request(api_base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{api_base_url.rstrip('/')}/api/chat"
    with httpx.Client(timeout=45.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


def normalize_sources(raw_sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for raw_source in raw_sources:
        if not isinstance(raw_source, dict):
            continue

        document_id = str(raw_source.get('document_id') or '').strip()
        if not document_id:
            continue

        page_numbers: list[int] = []
        for raw_page in raw_source.get('page_numbers') or []:
            try:
                page_number = int(raw_page)
            except (TypeError, ValueError):
                continue
            if page_number > 0 and page_number not in page_numbers:
                page_numbers.append(page_number)

        sources.append(
            {
                'document_id': document_id,
                'filename': str(raw_source.get('filename') or '').strip() or None,
                'document_type': str(raw_source.get('document_type') or '').strip() or None,
                'page_numbers': sorted(page_numbers),
                'excerpt': str(raw_source.get('excerpt') or '').strip() or None,
            }
        )

    return sources


def show_request_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        detail = ''
        try:
            response_json = exc.response.json()
            detail = str(response_json.get('detail') or '')
        except Exception:  # noqa: BLE001
            detail = exc.response.text

        st.error(f'Backend returned HTTP {status_code}. {detail}'.strip())
        return

    if isinstance(exc, httpx.RequestError):
        st.error(
            'Could not reach backend API. '
            'Check that FastAPI is running and the API URL is correct.'
        )
        return

    st.error(f'Unexpected error while sending chat request: {exc}')


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return

    with st.expander('Sources'):
        for source in sources:
            line = source['document_id']
            if source.get('filename'):
                line += f" ({source['filename']})"
            if source.get('document_type'):
                line += f" - {source['document_type']}"
            if source.get('page_numbers'):
                pages = ', '.join(str(page) for page in source['page_numbers'])
                line += f' - pages: {pages}'
            st.write(line)

            if source.get('excerpt'):
                st.caption(source['excerpt'])


if 'chat_messages' not in st.session_state:
    st.session_state['chat_messages'] = []

api_base_url = st.sidebar.text_input(
    'Backend API URL',
    value=st.session_state.get('chat_api_base_url', DEFAULT_API_BASE_URL),
    help='FastAPI base URL used by the chat page.',
)
st.session_state['chat_api_base_url'] = api_base_url

top_k = st.sidebar.slider('Top K chunks', min_value=1, max_value=20, value=5, step=1)
selected_document_types = st.sidebar.multiselect(
    'Document types',
    options=DOCUMENT_TYPE_OPTIONS,
    default=[],
)
person_names_raw = st.sidebar.text_input(
    'Person names (comma-separated)',
    value='',
    placeholder='Hendrik Janssen, Sophie Janssen',
)
document_ids_raw = st.sidebar.text_input(
    'Document IDs (comma-separated)',
    value='',
    placeholder='donation_money_009, mortgage_014',
)

with st.sidebar.expander('Optional date filters (YYYY-MM-DD)'):
    date_from_raw = st.text_input('Date from', value='', placeholder='2024-01-01')
    date_to_raw = st.text_input('Date to', value='', placeholder='2025-12-31')

if st.sidebar.button('Clear chat', use_container_width=True):
    st.session_state['chat_messages'] = []
    st.rerun()

for message in st.session_state['chat_messages']:
    with st.chat_message(message['role']):
        st.write(message['content'])

        if message['role'] == 'assistant':
            confidence = message.get('confidence')
            if confidence is not None:
                st.caption(f'Confidence: {confidence:.2f}')

            if message.get('is_uncertain') and message.get('uncertainty_message'):
                st.warning(message['uncertainty_message'])

            render_sources(message.get('sources') or [])

prompt = st.chat_input('Ask a question about the estate documents...')
if not prompt:
    st.stop()

user_message = {'role': 'user', 'content': prompt}
st.session_state['chat_messages'].append(user_message)

with st.chat_message('user'):
    st.write(prompt)

filters = build_filters(
    document_types=selected_document_types,
    person_names_raw=person_names_raw,
    document_ids_raw=document_ids_raw,
    date_from_raw=date_from_raw,
    date_to_raw=date_to_raw,
)

payload: dict[str, Any] = {
    'question': prompt,
    'top_k': int(top_k),
}
if filters:
    payload['filters'] = filters

with st.chat_message('assistant'):
    with st.spinner('Querying backend...'):
        try:
            response = post_chat_request(api_base_url, payload)
        except Exception as exc:  # noqa: BLE001
            show_request_error(exc)
            st.stop()

    assistant_content = str(response.get('answer') or '').strip() or 'No answer returned.'

    raw_confidence = response.get('confidence')
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    sources = normalize_sources(response.get('sources') or [])
    is_uncertain = bool(response.get('is_uncertain'))
    uncertainty_message = str(response.get('uncertainty_message') or '').strip() or None

    assistant_message = {
        'role': 'assistant',
        'content': assistant_content,
        'confidence': confidence,
        'sources': sources,
        'is_uncertain': is_uncertain,
        'uncertainty_message': uncertainty_message,
    }
    st.session_state['chat_messages'].append(assistant_message)

    st.write(assistant_content)
    st.caption(f'Confidence: {confidence:.2f}')
    if is_uncertain and uncertainty_message:
        st.warning(uncertainty_message)
    render_sources(sources)
