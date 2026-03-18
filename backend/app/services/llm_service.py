import json

from pydantic import ValidationError

from app.models.chat import ChatRequest, ChatResponse, SourceDocument, StructuredAnswer

UNCERTAINTY_MESSAGE = (
    "This answer is AI-generated and may be uncertain because it could not be fully validated."
)


class LLMService:
    def validate_request(self, payload: dict) -> ChatRequest:
        return ChatRequest.model_validate(payload)

    def validate_structured_output(self, raw_output: str) -> tuple[StructuredAnswer | None, bool]:
        try:
            data = json.loads(raw_output)
            structured_answer = StructuredAnswer.model_validate(data)
            return structured_answer, False
        except (json.JSONDecodeError, ValidationError):
            return None, True

    def build_response(
        self,
        *,
        answer_text: str,
        raw_structured_output: str | None = None,
        sources: list[SourceDocument | dict] | None = None,
    ) -> ChatResponse:
        structured_answer = None
        is_uncertain = False

        if raw_structured_output:
            structured_answer, is_uncertain = self.validate_structured_output(raw_structured_output)

        return ChatResponse(
            answer=answer_text.strip() or UNCERTAINTY_MESSAGE,
            sources=sources or [],
            confidence=0.4 if is_uncertain else 0.85,
            structured_answer=structured_answer,
            is_uncertain=is_uncertain,
            uncertainty_message=UNCERTAINTY_MESSAGE if is_uncertain else None,
        )
