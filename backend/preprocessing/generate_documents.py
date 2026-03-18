"""
Generate synthetic estate planning PDFs via OpenAI API.
Run once: python -m preprocessing.generate_documents
Reads prompts from preprocessing/prompts/, saves PDFs to data/pdfs/.
Skips documents whose PDF already exists (idempotent).
"""
from pathlib import Path

from fpdf import FPDF
from openai import OpenAI

PROMPTS_DIR = Path(__file__).parent / "prompts"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "pdfs"

def generate_text(client: OpenAI, prompt: str) -> str:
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
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Helvetica", size=11)
    # Split into lines and write — handles long text with word wrap
    for line in text.split("\n"):
        pdf.multi_cell(0, 6, line)
    pdf.output(str(filepath))

def main():
    client = OpenAI()  # reads OPENAI_API_KEY from env
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for prompt_file in sorted(PROMPTS_DIR.glob("*.txt")):
        pdf_name = prompt_file.stem + ".pdf"
        pdf_path = OUTPUT_DIR / pdf_name

        if pdf_path.exists():
            print(f"⏭ Skipping {pdf_name} (already exists)")
            continue

        print(f"📄 Generating {pdf_name}...")
        prompt = prompt_file.read_text(encoding="utf-8")
        text = generate_text(client, prompt)
        save_as_pdf(text, pdf_path)
        print(f"   ✅ Saved to {pdf_path}")

if __name__ == "__main__":
    main()