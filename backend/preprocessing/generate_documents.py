"""
Generate synthetic estate planning PDFs and text copies.
Run once: python -m preprocessing.generate_documents
Reads prompts from preprocessing/prompts/, saves PDFs to data/pdfs/.
Skips documents whose PDF already exists (idempotent).
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:

    def load_dotenv(*args: object, **kwargs: object) -> bool:
        return False


try:
    from fpdf import FPDF
except ImportError:
    FPDF = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

PROMPTS_DIR = Path(__file__).parent / "prompts"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "pdfs"
TEXT_OUTPUT_DIR = Path(__file__).parent.parent / "data" / "documents"


def generate_text(client: object, prompt: str) -> str:
    """Call OpenAI API to generate document text."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a Belgian notary drafting formal legal documents.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=4000,
    )
    return response.choices[0].message.content


def save_as_pdf(text: str, filepath: Path) -> None:
    """Convert plain text to a simple formatted PDF."""
    if FPDF is None:
        raise RuntimeError("fpdf is not installed. PDF generation is unavailable.")

    pdf = FPDF()
    pdf.add_font("DejaVu", "", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("DejaVu", size=10)
    pdf.write(6, text)
    pdf.output(str(filepath))


def main() -> None:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if len(api_key) >= 2 and api_key[0] == api_key[-1] and ord(api_key[0]) in {34, 39}:
        api_key = api_key[1:-1].strip()
    client = None
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for prompt_file in sorted(PROMPTS_DIR.glob("*.txt")):
        pdf_name = prompt_file.stem + ".pdf"
        pdf_path = OUTPUT_DIR / pdf_name
        text_path = TEXT_OUTPUT_DIR / f"{prompt_file.stem}.txt"

        if pdf_path.exists():
            print(f"Skipping {pdf_name} (already exists)")
            continue

        if OpenAI is None:
            raise RuntimeError("openai is not installed. PDF generation is unavailable.")
        if FPDF is None:
            raise RuntimeError("fpdf is not installed. PDF generation is unavailable.")
        if client is None:
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set. Cannot generate new documents.")
            client = OpenAI(api_key=api_key)

        print(f"Generating {pdf_name}...")
        prompt = prompt_file.read_text(encoding="utf-8")
        text = generate_text(client, prompt)
        save_as_pdf(text, pdf_path)
        text_path.write_text(text, encoding="utf-8")
        print(f"Saved to {pdf_path}")


if __name__ == "__main__":
    main()
