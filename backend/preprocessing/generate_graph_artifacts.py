from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_MANIFEST_PATH = BACKEND_DIR / "data" / "documents_manifest.json"
DEFAULT_GRAPH_SCHEMA_PATH = BACKEND_DIR / "data" / "graph_schema.json"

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

ROLE_ALIASES = {
    "buyer": "buyers",
    "buyers": "buyers",
    "seller": "sellers",
    "sellers": "sellers",
    "donor": "donors",
    "donors": "donors",
    "donee": "donees",
    "donees": "donees",
    "principal_grantor": "grantors",
    "attorney_in_fact_mandatary": "attorneys",
    "borrowers_mortgagors": "borrowers",
    "lender_mortgagee": "lenders",
    "testator": "testator",
    "family_members": "family_members",
}

DATE_PATTERNS = (
    r"^Date of deed:\s*(.+)$",
    r"^Date of certificate:\s*(.+)$",
)

ENTITY_PATTERN = re.compile(r"\b[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){1,7}\b")


@dataclass
class PromptRecord:
    document_id: str
    filename: str
    document_type: str
    document_date: date
    parties: dict[str, list[str]]
    property_data: dict[str, str] | None
    amount: int | None
    notes: str | None
    prompt_text: str


def extract_line(text: str, pattern: str) -> str | None:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if match:
        return match.group(1).strip()
    return None


def extract_section(text: str, header: str) -> list[str]:
    pattern = rf"^{re.escape(header)}:\n(.*?)(?:\n\n[A-Z][^\n]*:|\Z)"
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
    if not match:
        return []

    lines: list[str] = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if line.startswith("- "):
            lines.append(line[2:].strip())
    return lines


def normalize_type(raw_type: str) -> str:
    for prefix, slug in TYPE_SLUGS.items():
        if raw_type.startswith(prefix):
            return slug
    return raw_type.lower().replace(" ", "_").replace("/", "_")


def parse_human_date(raw_date: str) -> date:
    return datetime.strptime(raw_date, "%d %B %Y").date()


def parse_prompt_date(prompt_text: str) -> date:
    for pattern in DATE_PATTERNS:
        raw_date = extract_line(prompt_text, pattern)
        if raw_date:
            return parse_human_date(raw_date)
    raise ValueError("Missing date field in prompt.")


def normalize_role(label: str) -> str:
    role = label.lower()
    role = role.replace(" / ", "_")
    role = role.replace("/", "_").replace("-", "_").replace(" ", "_")
    role = re.sub(r"[^a-z_]", "", role)
    role = re.sub(r"_+", "_", role).strip("_")
    role = ROLE_ALIASES.get(role, role)

    if role in {"buyer", "seller", "donor", "donee", "borrower", "lender"}:
        return f"{role}s"
    return role


def clean_party_value(value: str) -> str:
    value = re.sub(r"\(born[^)]*\)", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\bor another plausible .*$", "", value, flags=re.IGNORECASE)
    value = value.strip().rstrip(".")
    return value


def split_party_names(value: str) -> list[str]:
    cleaned = clean_party_value(value)
    if re.match(r"^(a|an)\s+plausible\b", cleaned.lower()):
        return ["Third-party purchasers"]

    parts = [part.strip() for part in re.split(r"\s+and\s+", cleaned) if part.strip()]
    names: list[str] = []

    for part in parts:
        name = part.split(",", 1)[0].strip().rstrip(".")
        if not name:
            continue
        if re.match(r"^(a|an)\s+plausible\b", name.lower()):
            names.append("Third-party purchasers")
            continue
        names.append(name)

    return dedupe_preserve_order(names)


def dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def extract_entities(text: str) -> list[str]:
    entities: list[str] = []
    for match in ENTITY_PATTERN.finditer(text):
        candidate = " ".join(match.group(0).split())
        if candidate in {"Document ID", "Date of"}:
            continue
        entities.append(candidate)
    return dedupe_preserve_order(entities)


def extract_parties(prompt_text: str, document_type: str) -> dict[str, list[str]]:
    parties: dict[str, list[str]] = {}

    for line in extract_section(prompt_text, "Parties"):
        if ":" not in line:
            continue
        label, raw_value = line.split(":", 1)
        role = normalize_role(label)
        parties[role] = split_party_names(raw_value.strip())

    testator_lines = extract_section(prompt_text, "Testator")
    if testator_lines:
        names: list[str] = []
        for line in testator_lines:
            names.extend(split_party_names(line))
        if names:
            parties["testator"] = dedupe_preserve_order(names)

    family_lines = extract_section(prompt_text, "Family members to include")
    if family_lines:
        family_members: list[str] = []
        for line in family_lines:
            name = line.split("(", 1)[0].strip().rstrip(",")
            if name:
                family_members.append(name)
        if family_members:
            parties["family_members"] = dedupe_preserve_order(family_members)

    if document_type == "notarial_will":
        estate_lines = extract_section(prompt_text, "Estate intentions")
        for line in estate_lines:
            lower_line = line.lower()
            entities = extract_entities(line)
            if "residue" in lower_line and entities:
                parties["residual_heirs"] = entities
            if "specific legacy" in lower_line and entities:
                parties["specific_beneficiaries"] = entities
            if "charitable bequest" in lower_line and entities:
                parties["charitable_beneficiaries"] = entities

        charitable_lines = extract_section(prompt_text, "Charitable legacy")
        for line in charitable_lines:
            entities = extract_entities(line)
            if entities:
                combined = parties.get("charitable_beneficiaries", []) + entities
                parties["charitable_beneficiaries"] = dedupe_preserve_order(combined)

    return parties


def normalize_property_type(value: str) -> str:
    cleaned = value.strip().lower().rstrip(".")
    cleaned = cleaned.replace("property", "").strip()
    return cleaned


def extract_property(prompt_text: str) -> dict[str, str] | None:
    property_lines = extract_section(prompt_text, "Property")
    if not property_lines:
        property_lines = extract_section(prompt_text, "Secured property")
    if not property_lines:
        return None

    address: str | None = None
    property_type: str | None = None
    cadastral_ref: str | None = None

    for line in property_lines:
        lower_line = line.lower()
        if lower_line.startswith("property type:"):
            property_type = normalize_property_type(line.split(":", 1)[1])
            continue
        if lower_line.startswith("cadastral reference:"):
            cadastral_ref = line.split(":", 1)[1].strip()
            continue
        if " at " in line and not address:
            candidate_type, candidate_address = line.split(" at ", 1)
            address = candidate_address.strip()
            if not property_type:
                property_type = normalize_property_type(candidate_type)

    if not any([address, property_type, cadastral_ref]):
        return None

    property_data: dict[str, str] = {}
    if address:
        property_data["address"] = address
    if property_type:
        property_data["type"] = property_type
    if cadastral_ref:
        property_data["cadastral_ref"] = cadastral_ref
    return property_data


def parse_eur_amount(text: str) -> int | None:
    match = re.search(r"EUR\s*([0-9][0-9,]*)", text)
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


def amount_score(line: str) -> int:
    lowered = line.lower()
    if "purchase price" in lowered:
        return 100
    if "sale price" in lowered:
        return 95
    if "amount donated" in lowered:
        return 90
    if "principal amount" in lowered:
        return 85
    if "estimated value" in lowered:
        return 80
    if "specific legacy" in lowered:
        return 75
    if "fixed sum" in lowered:
        return 70
    return 10


def extract_amount(prompt_text: str) -> int | None:
    candidate_lines: list[str] = []
    for header in ("Financial terms", "Loan terms", "Estate intentions", "Charitable legacy"):
        candidate_lines.extend(extract_section(prompt_text, header))

    best_amount: int | None = None
    best_score = -1

    for line in candidate_lines:
        amount = parse_eur_amount(line)
        if amount is None:
            continue
        score = amount_score(line)
        if score > best_score:
            best_score = score
            best_amount = amount

    if best_amount is not None:
        return best_amount

    fallback = parse_eur_amount(prompt_text)
    return fallback


def normalize_note_line(line: str) -> str:
    cleaned = re.sub(
        r"^(the|this)\s+(deed|document|certificate|will)\s+should\s+",
        "",
        line,
        flags=re.I,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".")
    if not cleaned:
        return line.strip().rstrip(".")
    return cleaned[0].upper() + cleaned[1:]


def extract_notes(prompt_text: str) -> str | None:
    required_lines = extract_section(prompt_text, "Required context to include")
    if required_lines:
        return normalize_note_line(required_lines[0])

    estate_lines = extract_section(prompt_text, "Estate intentions")
    if estate_lines:
        return normalize_note_line(estate_lines[0])

    return None


def parse_prompt_file(prompt_path: Path) -> PromptRecord:
    prompt_text = prompt_path.read_text(encoding="utf-8")

    document_id = extract_line(prompt_text, r"^Document ID:\s*(.+)$")
    raw_type = extract_line(prompt_text, r"^Type:\s*(.+)$")
    if not document_id or not raw_type:
        raise ValueError(f"Missing required metadata in {prompt_path.name}")

    document_date = parse_prompt_date(prompt_text)
    document_type = normalize_type(raw_type)
    parties = extract_parties(prompt_text, document_type=document_type)
    property_data = extract_property(prompt_text)
    amount = extract_amount(prompt_text)
    notes = extract_notes(prompt_text)

    return PromptRecord(
        document_id=document_id,
        filename=f"{document_id}.pdf",
        document_type=document_type,
        document_date=document_date,
        parties=parties,
        property_data=property_data,
        amount=amount,
        notes=notes,
        prompt_text=prompt_text,
    )


def normalize_address(address: str) -> str:
    lowered = address.lower()
    lowered = re.sub(r"[^a-z0-9]", "", lowered)
    return lowered


def infer_references(records: list[PromptRecord]) -> dict[str, list[str]]:
    references: dict[str, set[str]] = {record.document_id: set() for record in records}
    by_date: dict[date, list[PromptRecord]] = {}

    for record in records:
        by_date.setdefault(record.document_date, []).append(record)

    for record in records:
        refs = references[record.document_id]
        date_mentions = re.findall(r"\b\d{1,2}\s+[A-Z][a-z]+\s+\d{4}\b", record.prompt_text)
        for raw_date in set(date_mentions):
            try:
                mentioned_date = parse_human_date(raw_date)
            except ValueError:
                continue
            if mentioned_date == record.document_date:
                continue
            for matched in by_date.get(mentioned_date, []):
                refs.add(matched.document_id)

        lowered_text = record.prompt_text.lower()

        if "2020 transfer" in lowered_text and record.property_data:
            record_address = normalize_address(record.property_data.get("address", ""))
            for candidate in records:
                if candidate.document_id == record.document_id:
                    continue
                if candidate.document_date.year != 2020:
                    continue
                if not candidate.property_data:
                    continue
                candidate_address = normalize_address(candidate.property_data.get("address", ""))
                if record_address and record_address == candidate_address:
                    refs.add(candidate.document_id)

        if "broader power of attorney" in lowered_text:
            prior_general = [
                candidate
                for candidate in records
                if candidate.document_type == "power_of_attorney_general"
                and candidate.document_date < record.document_date
            ]
            if prior_general:
                prior_general.sort(key=lambda item: item.document_date)
                refs.add(prior_general[-1].document_id)

        if "earlier educational support in 2023" in lowered_text:
            donees = set(record.parties.get("donees", []))
            for candidate in records:
                if candidate.document_type != "monetary_donation":
                    continue
                if candidate.document_date.year != 2023:
                    continue
                if donees.intersection(candidate.parties.get("donees", [])):
                    refs.add(candidate.document_id)

        if "family funds previously received" in lowered_text or "prior family support" in lowered_text:
            buyers = set(record.parties.get("buyers", []))
            for candidate in records:
                if candidate.document_type != "monetary_donation":
                    continue
                if candidate.document_date >= record.document_date:
                    continue
                if buyers.intersection(candidate.parties.get("donees", [])):
                    refs.add(candidate.document_id)

        if "earlier family donation to thomas" in lowered_text:
            for candidate in records:
                if candidate.document_type != "monetary_donation":
                    continue
                if candidate.document_date >= record.document_date:
                    continue
                if "Thomas Janssen" in candidate.parties.get("donees", []):
                    refs.add(candidate.document_id)

        refs.discard(record.document_id)

    return {
        document_id: sorted(reference_ids)
        for document_id, reference_ids in references.items()
    }


def build_manifest(records: list[PromptRecord]) -> list[dict[str, Any]]:
    references = infer_references(records)
    manifest: list[dict[str, Any]] = []

    for record in records:
        manifest.append(
            {
                "document_id": record.document_id,
                "filename": record.filename,
                "type": record.document_type,
                "date": record.document_date.isoformat(),
                "parties": record.parties,
                "property": record.property_data,
                "amount": record.amount,
                "references": references.get(record.document_id, []),
                "notes": record.notes,
            }
        )

    return manifest


def build_graph_schema(records: list[PromptRecord]) -> dict[str, Any]:
    relationship_types = [
        {
            "type": "OWNS",
            "from": "Person",
            "to": "Property",
            "properties": [],
        },
        {
            "type": "SOLD",
            "from": "Person",
            "to": "Property",
            "properties": ["price", "date"],
        },
        {
            "type": "BOUGHT",
            "from": "Person",
            "to": "Property",
            "properties": ["price", "date"],
        },
        {
            "type": "DONATED_TO",
            "from": "Person",
            "to": "Person",
            "properties": ["amount", "date"],
        },
        {
            "type": "GRANTED_POWER_OF_ATTORNEY",
            "from": "Person",
            "to": "Person",
            "properties": ["rights", "expiry"],
        },
        {
            "type": "MARRIED_TO",
            "from": "Person",
            "to": "Person",
            "properties": [],
        },
        {
            "type": "PARENT_OF",
            "from": "Person",
            "to": "Person",
            "properties": [],
        },
        {
            "type": "CONCERNS",
            "from": "Document",
            "to": "Person",
            "properties": [],
        },
        {
            "type": "CONCERNS",
            "from": "Document",
            "to": "Property",
            "properties": [],
        },
    ]

    document_rules = {
        "purchase_contract": [
            {"relationship": "BOUGHT", "from_role": "buyers", "to_entity": "Property"},
            {"relationship": "SOLD", "from_role": "sellers", "to_entity": "Property"},
            {"relationship": "OWNS", "from_role": "buyers", "to_entity": "Property"},
        ],
        "sale_deed": [
            {"relationship": "SOLD", "from_role": "sellers", "to_entity": "Property"},
            {"relationship": "BOUGHT", "from_role": "buyers", "to_entity": "Property"},
            {"relationship": "OWNS", "from_role": "buyers", "to_entity": "Property"},
        ],
        "property_donation": [
            {"relationship": "DONATED_TO", "from_role": "donors", "to_role": "donees"},
            {"relationship": "OWNS", "from_role": "donees", "to_entity": "Property"},
        ],
        "monetary_donation": [
            {"relationship": "DONATED_TO", "from_role": "donors", "to_role": "donees"},
        ],
        "power_of_attorney": [
            {
                "relationship": "GRANTED_POWER_OF_ATTORNEY",
                "from_role": "grantors",
                "to_role": "attorneys",
            },
        ],
        "notarial_will": [
            {"relationship": "CONCERNS", "from_entity": "Document", "to_role": "testator"},
            {"relationship": "CONCERNS", "from_entity": "Document", "to_entity": "Person"},
        ],
        "mortgage_deed": [
            {"relationship": "CONCERNS", "from_entity": "Document", "to_role": "borrowers"},
            {"relationship": "CONCERNS", "from_entity": "Document", "to_entity": "Property"},
        ],
        "family_composition_certificate": [
            {
                "relationship": "MARRIED_TO",
                "from_role": "family_members",
                "to_role": "family_members",
            },
            {
                "relationship": "PARENT_OF",
                "from_role": "family_members",
                "to_role": "family_members",
            },
        ],
    }

    discovered_document_types = sorted({record.document_type for record in records})
    discovered_party_roles = sorted(
        {role for record in records for role in record.parties.keys()}
    )

    return {
        "graph_name": "estate_planning_knowledge_graph",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_prompts_dir": str(DEFAULT_PROMPTS_DIR),
        "nodes": [
            {"label": "Person", "primary_key": "name"},
            {"label": "Property", "primary_key": "address"},
            {"label": "Document", "primary_key": "document_id"},
        ],
        "relationships": relationship_types,
        "document_type_relationship_rules": {
            key: value for key, value in document_rules.items() if key in discovered_document_types
        },
        "discovered_document_types": discovered_document_types,
        "discovered_party_roles": discovered_party_roles,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate documents_manifest.json and graph_schema.json from prompt templates."
        )
    )
    parser.add_argument(
        "--prompts-dir",
        default=str(DEFAULT_PROMPTS_DIR),
        help="Directory containing prompt .txt files.",
    )
    parser.add_argument(
        "--manifest-path",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Output path for generated documents manifest JSON.",
    )
    parser.add_argument(
        "--graph-schema-path",
        default=str(DEFAULT_GRAPH_SCHEMA_PATH),
        help="Output path for generated graph schema JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompts_dir = Path(args.prompts_dir).expanduser().resolve()
    manifest_path = Path(args.manifest_path).expanduser().resolve()
    graph_schema_path = Path(args.graph_schema_path).expanduser().resolve()

    if not prompts_dir.exists():
        print(f"Prompts directory does not exist: {prompts_dir}", file=sys.stderr)
        return 1
    if not prompts_dir.is_dir():
        print(f"Prompts path is not a directory: {prompts_dir}", file=sys.stderr)
        return 1

    prompt_paths = sorted(prompts_dir.glob("*.txt"))
    if not prompt_paths:
        print(f"No prompt files found in {prompts_dir}", file=sys.stderr)
        return 1

    records: list[PromptRecord] = []
    for path in prompt_paths:
        try:
            records.append(parse_prompt_file(path))
        except Exception as exc:
            print(f"Failed to parse {path.name}: {exc}", file=sys.stderr)
            return 1

    records.sort(key=lambda item: item.document_id)
    manifest = build_manifest(records)
    graph_schema = build_graph_schema(records)

    write_json(manifest_path, manifest)
    write_json(graph_schema_path, graph_schema)

    print(f"Wrote {manifest_path} ({len(manifest)} document entries)")
    print(
        f"Wrote {graph_schema_path} "
        f"({len(graph_schema.get('relationships', []))} relationship definitions)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
