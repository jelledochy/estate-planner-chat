from __future__ import annotations

"""
Generate synthetic estate planning PDFs and a metadata manifest.
Run once: python -m preprocessing.generate_documents
Reads prompts from preprocessing/prompts/, saves PDFs to data/pdfs/,
and writes data/documents_manifest.json.
Skips documents whose PDF already exists (idempotent).
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
MANIFEST_PATH = Path(__file__).parent.parent / "data" / "documents_manifest.json"

TYPE_SLUGS = {
    "Purchase contract": "purchase_contract",
    "Sale deed": "sale_deed",
    "Property donation deed": "property_donation",
    "Monetary donation": "monetary_donation",
    "Power of attorney": "power_of_attorney",
    "Notarial will": "notarial_will",
    "Mortgage deed": "mortgage_deed",
    "Notarial certificate": "family_composition_certificate",
}

DOC_OVERRIDES = {
    "purchase_001": {
        "references": [],
        "notes": "First major family property acquisition by Hendrik and Maria.",
    },
    "purchase_002": {
        "references": [],
        "notes": "Hendrik acquires a coastal apartment as a private investment and holiday property.",
    },
    "purchase_003": {
        "references": [],
        "notes": "Thomas and Sarah purchase their first jointly owned residential apartment.",
    },
    "sale_004": {
        "references": ["purchase_001"],
        "notes": "Intra-family transfer of the Kerkstraat house to Thomas and Sarah at a favorable price.",
    },
    "donation_property_005": {
        "references": ["purchase_002"],
        "notes": "Hendrik donates the Knokke apartment to Emma and Lucas while reserving usufruct and habitation rights.",
    },
    "donation_money_006": {
        "references": ["sale_004"],
        "notes": "Advance on inheritance to support Thomas with renovations to the family house.",
    },
    "donation_money_007": {
        "references": ["donation_money_006"],
        "notes": "Parity donation to Emma to maintain fairness between the children.",
    },
    "donation_money_008": {
        "references": [],
        "notes": "Educational support gift to Sophie for university studies and living expenses.",
    },
    "donation_money_009": {
        "references": ["donation_money_008"],
        "notes": "Second monetary gift to Sophie as a graduation and start-in-life contribution.",
    },
    "poa_010": {
        "references": [],
        "notes": "General mandate from Hendrik to Emma covering broad personal, financial, property, and care administration.",
    },
    "poa_011": {
        "references": ["poa_010"],
        "notes": "Limited mandate from Maria to Thomas focused on practical financial administration only.",
    },
    "will_012": {
        "parties": {
            "testator": ["Hendrik Janssen"],
            "residual_heirs": ["Thomas Janssen", "Emma Janssen"],
            "specific_beneficiaries": ["Sophie Janssen"],
        },
        "amount": 25000,
        "amount_description": "specific legacy",
        "references": ["donation_money_006", "donation_money_007"],
        "notes": "Hendrik's will divides the residue equally between Thomas and Emma and grants Sophie a EUR 25,000 legacy.",
    },
    "will_013": {
        "parties": {
            "testator": ["Maria Janssen-De Vos"],
            "residual_heirs": ["Thomas Janssen", "Emma Janssen"],
            "charitable_beneficiaries": ["Sint-Jan Hospital Brugge Foundation"],
        },
        "amount": 2000,
        "amount_description": "charitable bequest",
        "references": ["donation_money_006", "donation_money_007"],
        "notes": "Maria's coordinated will divides the residue equally between Thomas and Emma and includes a modest charitable gift.",
    },
    "mortgage_014": {
        "parties": {
            "borrowers": ["Thomas Janssen", "Sarah Janssen-Peeters"],
            "lender": ["Belfius Bank NV"],
        },
        "amount": 80000,
        "amount_description": "loan principal",
        "references": ["sale_004"],
        "notes": "Mortgage financing for renovation and modernization works at Kerkstraat 12.",
    },
    "sale_015": {
        "parties": {
            "sellers": ["Thomas Janssen", "Sarah Janssen-Peeters"],
            "buyers": [],
        },
        "references": ["purchase_003"],
        "notes": "Sale of the Ghent apartment during the family's housing consolidation; buyer placeholders were left unresolved in the generated text.",
    },
    "certificate_016": {
        "parties": {
            "family_members": [
                "Hendrik Janssen",
                "Maria Janssen-De Vos",
                "Thomas Janssen",
                "Sarah Janssen-Peeters",
                "Emma Janssen",
                "Lucas Vermeer",
                "Sophie Janssen",
            ]
        },
        "references": ["will_012", "will_013"],
        "notes": "Administrative family composition certificate prepared for estate and patrimonial planning.",
    },
    "purchase_017": {
        "references": ["donation_money_007"],
        "notes": "Emma and Lucas purchase a main residence in Antwerp using personal funds, bank financing, and prior family support.",
    },
}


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


def extract_section(text: str, header: str) -> List[str]:
    """Return the bullet lines under a prompt section."""
    pattern = rf"^{re.escape(header)}:\n(.*?)(?:\n\n[A-Z][^\n]*:|\Z)"
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
    if not match:
        return []

    lines = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if line.startswith("- "):
            lines.append(line[2:].strip())
    return lines


def extract_line(text: str, pattern: str) -> Optional[str]:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        return None
    return match.group(1).strip()


def normalize_type(raw_type: str) -> str:
    for prefix, slug in TYPE_SLUGS.items():
        if raw_type.startswith(prefix):
            return slug
    return raw_type.lower().replace(" ", "_").replace("/", "_")


def parse_date(raw_date: str) -> str:
    return datetime.strptime(raw_date, "%d %B %Y").date().isoformat()


def clean_party_value(value: str) -> str:
    value = re.sub(r"\(born[^)]*\)", "", value)
    value = re.sub(r",\s*(married.*|purchasing.*|represented.*|jointly.*)$", "", value)
    value = re.sub(r",\s*(son|daughter|spouse).*?$", "", value)
    return value.strip(" .")


def split_party_names(value: str) -> List[str]:
    cleaned = clean_party_value(value)
    return [name.strip() for name in cleaned.split(" and ") if name.strip()]


def normalize_role(label: str) -> str:
    role = label.lower().replace(" / ", "_").replace("/", "_")
    role = role.replace(" ", "_").replace("-", "_")
    role = re.sub(r"[^a-z_]", "", role)
    if role.endswith("s"):
        return role
    if role in {"buyer", "seller", "donor", "donee", "borrower", "mortgagor"}:
        return f"{role}s"
    return role


def extract_parties(text: str) -> Dict[str, List[str]]:
    parties: Dict[str, List[str]] = {}
    for line in extract_section(text, "Parties"):
        if ":" not in line:
            continue
        label, value = line.split(":", 1)
        parties[normalize_role(label)] = split_party_names(value)
    return parties


def extract_property(text: str) -> Optional[Dict[str, str]]:
    property_lines = extract_section(text, "Property")
    if not property_lines:
        return None

    address = None
    property_type = None
    cadastral_ref = None

    for line in property_lines:
        if " at " in line and address is None:
            property_type, address = line.split(" at ", 1)
        elif line.lower().startswith("property type:"):
            property_type = line.split(":", 1)[1].strip()
        elif line.lower().startswith("cadastral reference:"):
            cadastral_ref = line.split(":", 1)[1].strip()

    property_data = {
        "address": address,
        "type": property_type.lower() if property_type else None,
        "cadastral_ref": cadastral_ref,
    }
    return {key: value for key, value in property_data.items() if value}


def parse_eur_amount(line: str) -> Optional[int]:
    match = re.search(r"EUR\s*([0-9][0-9,]*)", line)
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


def extract_amount(text: str, document_id: str) -> Tuple[Optional[int], Optional[str]]:
    financial_lines = extract_section(text, "Financial terms")
    for line in financial_lines:
        lowered = line.lower()
        if any(
            keyword in lowered
            for keyword in ("purchase price", "sale price", "amount donated", "estimated value")
        ):
            amount = parse_eur_amount(line)
            if amount is not None:
                description = line.split(":", 1)[0].strip().lower()
                return amount, description

    if document_id == "mortgage_014":
        return 80000, "loan principal"

    return None, None


def build_manifest_entry(prompt_file: Path) -> Dict[str, object]:
    prompt_text = prompt_file.read_text(encoding="utf-8")
    document_id = extract_line(prompt_text, r"^Document ID:\s*(.+)$")
    raw_type = extract_line(prompt_text, r"^Type:\s*(.+)$")
    raw_date = extract_line(prompt_text, r"^(?:Date of deed|Date of certificate):\s*(.+)$")

    if not document_id or not raw_type or not raw_date:
        raise ValueError(f"Missing core metadata in {prompt_file.name}")

    parties = extract_parties(prompt_text)
    property_data = extract_property(prompt_text)
    amount, amount_description = extract_amount(prompt_text, document_id)

    entry = {
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "text_filename": f"{document_id}.txt",
        "type": normalize_type(raw_type),
        "date": parse_date(raw_date),
        "parties": parties,
        "property": property_data,
        "amount": amount,
        "amount_description": amount_description,
        "references": [],
        "notes": None,
    }

    override = DOC_OVERRIDES.get(document_id, {})
    for key, value in override.items():
        entry[key] = value

    return entry


def write_manifest() -> None:
    manifest = [build_manifest_entry(prompt_file) for prompt_file in sorted(PROMPTS_DIR.glob("*.txt"))]
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote manifest to {MANIFEST_PATH}")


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

    write_manifest()


if __name__ == "__main__":
    main()
