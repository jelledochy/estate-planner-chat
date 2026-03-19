from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = BACKEND_DIR / "data" / "documents_manifest.json"

DEFAULT_NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "estate-planner-dev")
DEFAULT_NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

IGNORED_PARTY_NAMES = {"purchasing together"}
COUPLE_SOURCE_ROLES = {"buyers", "sellers", "donors", "donees", "borrowers"}

ORGANIZATION_PATTERN = re.compile(
    r"\b(?:nv|bv|bvba|sa|llc|inc|bank|foundation|fund|development|projects?|vastgoed)\b",
    flags=re.IGNORECASE,
)
PARENT_NOTE_PATTERN = re.compile(
    r"\b(?:daughter|son)\s+of\s+([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+)+)"
)

CONSTRAINT_QUERIES = [
    (
        "CREATE CONSTRAINT person_name_unique IF NOT EXISTS "
        "FOR (p:Person) REQUIRE p.name IS UNIQUE"
    ),
    (
        "CREATE CONSTRAINT property_address_unique IF NOT EXISTS "
        "FOR (p:Property) REQUIRE p.address IS UNIQUE"
    ),
    (
        "CREATE CONSTRAINT document_id_unique IF NOT EXISTS "
        "FOR (d:Document) REQUIRE d.document_id IS UNIQUE"
    ),
]

UPSERT_PERSONS_QUERY = """
UNWIND $rows AS row
MERGE (p:Person {name: row.name})
ON CREATE SET p.created_at = datetime()
SET p.entity_kind = row.entity_kind,
    p.updated_at = datetime()
"""

UPSERT_PROPERTIES_QUERY = """
UNWIND $rows AS row
MERGE (p:Property {address: row.address})
ON CREATE SET p.created_at = datetime()
SET p.type = row.property_type,
    p.property_type = row.property_type,
    p.cadastral_ref = row.cadastral_ref,
    p.cadastral_reference = row.cadastral_ref,
    p.updated_at = datetime()
"""

UPSERT_DOCUMENTS_QUERY = """
UNWIND $rows AS row
MERGE (d:Document {document_id: row.document_id})
ON CREATE SET d.created_at = datetime()
SET d.filename = row.filename,
    d.type = row.type,
    d.date = CASE
        WHEN row.date IS NULL OR row.date = "" THEN NULL
        ELSE date(row.date)
    END,
    d.amount = row.amount,
    d.notes = row.notes,
    d.updated_at = datetime()
"""

MERGE_CONCERNS_PERSON_QUERY = """
UNWIND $rows AS row
MATCH (d:Document {document_id: row.document_id})
MATCH (p:Person {name: row.person_name})
MERGE (d)-[r:CONCERNS {role: row.role}]->(p)
SET r.updated_at = datetime()
"""

MERGE_CONCERNS_PROPERTY_QUERY = """
UNWIND $rows AS row
MATCH (d:Document {document_id: row.document_id})
MATCH (p:Property {address: row.address})
MERGE (d)-[r:CONCERNS {role: "property"}]->(p)
SET r.updated_at = datetime()
"""

MERGE_BOUGHT_QUERY = """
UNWIND $rows AS row
MATCH (p:Person {name: row.person_name})
MATCH (pr:Property {address: row.address})
MERGE (p)-[r:BOUGHT {document_id: row.document_id}]->(pr)
SET r.date = CASE
        WHEN row.date IS NULL OR row.date = "" THEN NULL
        ELSE date(row.date)
    END,
    r.price = row.price,
    r.updated_at = datetime()
"""

MERGE_SOLD_QUERY = """
UNWIND $rows AS row
MATCH (p:Person {name: row.person_name})
MATCH (pr:Property {address: row.address})
MERGE (p)-[r:SOLD {document_id: row.document_id}]->(pr)
SET r.date = CASE
        WHEN row.date IS NULL OR row.date = "" THEN NULL
        ELSE date(row.date)
    END,
    r.price = row.price,
    r.updated_at = datetime()
"""

MERGE_DONATED_TO_QUERY = """
UNWIND $rows AS row
MATCH (from_person:Person {name: row.from_person})
MATCH (to_person:Person {name: row.to_person})
MERGE (from_person)-[r:DONATED_TO {document_id: row.document_id}]->(to_person)
SET r.date = CASE
        WHEN row.date IS NULL OR row.date = "" THEN NULL
        ELSE date(row.date)
    END,
    r.amount = row.amount,
    r.donation_type = row.donation_type,
    r.updated_at = datetime()
"""

MERGE_POA_QUERY = """
UNWIND $rows AS row
MATCH (grantor:Person {name: row.grantor})
MATCH (attorney:Person {name: row.attorney})
MERGE (grantor)-[r:GRANTED_POWER_OF_ATTORNEY {document_id: row.document_id}]->(attorney)
SET r.date = CASE
        WHEN row.date IS NULL OR row.date = "" THEN NULL
        ELSE date(row.date)
    END,
    r.scope = row.scope,
    r.updated_at = datetime()
"""

MERGE_OWNS_QUERY = """
UNWIND $rows AS row
MATCH (p:Person {name: row.person_name})
MATCH (pr:Property {address: row.address})
MERGE (p)-[r:OWNS {document_id: row.document_id}]->(pr)
SET r.since_date = CASE
        WHEN row.since_date IS NULL OR row.since_date = "" THEN NULL
        ELSE date(row.since_date)
    END,
    r.current = row.current,
    r.updated_at = datetime()
"""

MERGE_MARRIED_TO_QUERY = """
UNWIND $rows AS row
MATCH (a:Person {name: row.person_a})
MATCH (b:Person {name: row.person_b})
MERGE (a)-[r:MARRIED_TO]->(b)
SET r.evidence_count = row.evidence_count,
    r.updated_at = datetime()
"""

MERGE_PARENT_OF_QUERY = """
UNWIND $rows AS row
MATCH (parent:Person {name: row.parent})
MATCH (child:Person {name: row.child})
MERGE (parent)-[r:PARENT_OF]->(child)
SET r.evidence_count = row.evidence_count,
    r.updated_at = datetime()
"""

MERGE_DOCUMENT_REFERENCES_QUERY = """
UNWIND $rows AS row
MATCH (from_doc:Document {document_id: row.from_document_id})
MATCH (to_doc:Document {document_id: row.to_document_id})
MERGE (from_doc)-[r:REFERENCES]->(to_doc)
SET r.updated_at = datetime()
"""


@dataclass
class GraphPayload:
    persons: list[dict[str, Any]]
    properties: list[dict[str, Any]]
    documents: list[dict[str, Any]]
    concerns_person: list[dict[str, Any]]
    concerns_property: list[dict[str, Any]]
    bought: list[dict[str, Any]]
    sold: list[dict[str, Any]]
    donated_to: list[dict[str, Any]]
    granted_poa: list[dict[str, Any]]
    owns: list[dict[str, Any]]
    married_to: list[dict[str, Any]]
    parent_of: list[dict[str, Any]]
    references: list[dict[str, Any]]

    def counts(self) -> dict[str, int]:
        return {
            "persons": len(self.persons),
            "properties": len(self.properties),
            "documents": len(self.documents),
            "concerns_person": len(self.concerns_person),
            "concerns_property": len(self.concerns_property),
            "bought": len(self.bought),
            "sold": len(self.sold),
            "donated_to": len(self.donated_to),
            "granted_poa": len(self.granted_poa),
            "owns": len(self.owns),
            "married_to": len(self.married_to),
            "parent_of": len(self.parent_of),
            "references": len(self.references),
        }


def normalize_name(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip()


def dedupe_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def infer_entity_kind(name: str) -> str:
    lowered = name.lower()

    if lowered in {"third-party purchasers", "third party purchasers"}:
        return "group"
    if ORGANIZATION_PATTERN.search(name):
        return "organization"
    if len(name.split()) >= 2:
        return "person"
    return "group"


def resolve_entity_kind(current: str | None, candidate: str) -> str:
    ranking = {"organization": 3, "group": 2, "person": 1}
    if not current:
        return candidate
    return candidate if ranking[candidate] > ranking[current] else current


def clean_optional_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file does not exist: {manifest_path}")
    if not manifest_path.is_file():
        raise ValueError(f"Manifest path is not a file: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Manifest must contain a top-level JSON list.")

    records: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest item at index {index} is not an object.")
        records.append(item)
    return records


def extract_party_lists(entry: dict[str, Any]) -> dict[str, list[str]]:
    parties = entry.get("parties")
    if not isinstance(parties, dict):
        return {}

    result: dict[str, list[str]] = {}
    for role, values in parties.items():
        if not isinstance(role, str) or not isinstance(values, list):
            continue

        normalized_names: list[str] = []
        for raw_name in values:
            if not isinstance(raw_name, str):
                continue
            normalized_name = normalize_name(raw_name)
            if not normalized_name:
                continue
            if normalized_name.lower() in IGNORED_PARTY_NAMES:
                continue
            normalized_names.append(normalized_name)

        if normalized_names:
            result[role] = dedupe_preserve_order(normalized_names)

    return result


def parse_parent_relations_from_notes(
    notes: str | None,
    parties_by_role: dict[str, list[str]],
) -> list[tuple[str, str]]:
    if not notes:
        return []

    donees = parties_by_role.get("donees", [])
    if len(donees) != 1:
        return []

    child = donees[0]
    pairs: list[tuple[str, str]] = []
    for match in PARENT_NOTE_PATTERN.finditer(notes):
        parent = normalize_name(match.group(1))
        if not parent or parent == child:
            continue
        pairs.append((parent, child))
    return pairs


def coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def build_graph_payload(records: list[dict[str, Any]]) -> GraphPayload:
    person_kinds: dict[str, str] = {}
    property_rows: dict[str, dict[str, Any]] = {}

    document_rows: list[dict[str, Any]] = []
    concerns_person_set: set[tuple[str, str, str]] = set()
    concerns_property_set: set[tuple[str, str]] = set()
    bought_set: set[tuple[str, str, str, str | None, int | None]] = set()
    sold_set: set[tuple[str, str, str, str | None, int | None]] = set()
    donated_to_set: set[tuple[str, str, str, str | None, int | None, str]] = set()
    poa_set: set[tuple[str, str, str, str | None, str]] = set()
    document_ref_set: set[tuple[str, str]] = set()

    couple_counter: Counter[tuple[str, str]] = Counter()
    parent_counter: Counter[tuple[str, str]] = Counter()
    ownership_events: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for entry in records:
        document_id = clean_optional_string(entry.get("document_id"))
        if not document_id:
            raise ValueError("Each manifest entry must include a non-empty document_id.")

        filename = clean_optional_string(entry.get("filename")) or f"{document_id}.pdf"
        document_type = (
            clean_optional_string(entry.get("type"))
            or clean_optional_string(entry.get("document_type"))
            or "unknown"
        )
        document_type_lower = document_type.lower()
        document_date = clean_optional_string(entry.get("date"))
        notes = clean_optional_string(entry.get("notes"))
        amount = coerce_int(entry.get("amount"))

        document_rows.append(
            {
                "document_id": document_id,
                "filename": filename,
                "type": document_type,
                "date": document_date,
                "amount": amount,
                "notes": notes,
            }
        )

        property_data = entry.get("property")
        property_address: str | None = None
        if isinstance(property_data, dict):
            property_address = clean_optional_string(property_data.get("address"))
            if property_address:
                property_rows[property_address] = {
                    "address": property_address,
                    "property_type": clean_optional_string(property_data.get("type")),
                    "cadastral_ref": clean_optional_string(property_data.get("cadastral_ref")),
                }
                concerns_property_set.add((document_id, property_address))

        parties_by_role = extract_party_lists(entry)

        for role, names in parties_by_role.items():
            for person_name in names:
                entity_kind = infer_entity_kind(person_name)
                person_kinds[person_name] = resolve_entity_kind(
                    person_kinds.get(person_name),
                    entity_kind,
                )
                concerns_person_set.add((document_id, person_name, role))

            if role in COUPLE_SOURCE_ROLES and len(names) == 2:
                first, second = sorted(names)
                if (
                    infer_entity_kind(first) == "person"
                    and infer_entity_kind(second) == "person"
                    and first != second
                ):
                    couple_counter[(first, second)] += 1

        references = entry.get("references")
        if isinstance(references, list):
            for raw_target in references:
                if not isinstance(raw_target, str):
                    continue
                target_document_id = clean_optional_string(raw_target)
                if target_document_id:
                    document_ref_set.add((document_id, target_document_id))

        if document_type_lower in {"purchase_contract", "sale_deed"}:
            buyers = parties_by_role.get("buyers", [])
            sellers = parties_by_role.get("sellers", [])
            if property_address:
                for buyer in buyers:
                    bought_set.add((buyer, property_address, document_id, document_date, amount))
                for seller in sellers:
                    sold_set.add((seller, property_address, document_id, document_date, amount))
                if buyers:
                    ownership_events[property_address].append(
                        {
                            "document_id": document_id,
                            "date": document_date,
                            "owners": buyers,
                        }
                    )

        elif document_type_lower == "property_donation":
            donors = parties_by_role.get("donors", [])
            donees = parties_by_role.get("donees", [])
            for donor in donors:
                for donee in donees:
                    donated_to_set.add(
                        (donor, donee, document_id, document_date, amount, document_type)
                    )
            if property_address and donees:
                ownership_events[property_address].append(
                    {
                        "document_id": document_id,
                        "date": document_date,
                        "owners": donees,
                    }
                )

        elif document_type_lower == "monetary_donation":
            donors = parties_by_role.get("donors", [])
            donees = parties_by_role.get("donees", [])
            for donor in donors:
                for donee in donees:
                    donated_to_set.add(
                        (donor, donee, document_id, document_date, amount, document_type)
                    )

            for parent, child in parse_parent_relations_from_notes(notes, parties_by_role):
                parent_counter[(parent, child)] += 1
                person_kinds[parent] = resolve_entity_kind(
                    person_kinds.get(parent),
                    infer_entity_kind(parent),
                )
                person_kinds[child] = resolve_entity_kind(
                    person_kinds.get(child),
                    infer_entity_kind(child),
                )

        elif "power_of_attorney" in document_type_lower:
            grantors = parties_by_role.get("grantors", [])
            attorneys = parties_by_role.get("attorneys", [])
            for grantor in grantors:
                for attorney in attorneys:
                    poa_set.add((grantor, attorney, document_id, document_date, document_type))

    owns_set: set[tuple[str, str, str | None, str, bool]] = set()
    for address, events in ownership_events.items():
        sorted_events = sorted(
            events,
            key=lambda item: ((item.get("date") or ""), item.get("document_id") or ""),
        )
        last_index = len(sorted_events) - 1
        for index, event in enumerate(sorted_events):
            owners = dedupe_preserve_order(event.get("owners", []))
            for owner in owners:
                owns_set.add(
                    (
                        owner,
                        address,
                        event.get("date"),
                        event.get("document_id"),
                        index == last_index,
                    )
                )

    married_rows: list[dict[str, Any]] = []
    for (first, second), evidence_count in sorted(couple_counter.items()):
        if evidence_count < 2:
            continue
        married_rows.append(
            {
                "person_a": first,
                "person_b": second,
                "evidence_count": evidence_count,
            }
        )

    parent_rows: list[dict[str, Any]] = []
    for (parent, child), evidence_count in sorted(parent_counter.items()):
        parent_rows.append(
            {
                "parent": parent,
                "child": child,
                "evidence_count": evidence_count,
            }
        )

    persons = [
        {"name": name, "entity_kind": kind}
        for name, kind in sorted(person_kinds.items(), key=lambda item: item[0])
    ]

    properties = sorted(property_rows.values(), key=lambda item: item["address"])
    documents = sorted(document_rows, key=lambda item: item["document_id"])

    concerns_person = sorted(
        [
            {
                "document_id": document_id,
                "person_name": person_name,
                "role": role,
            }
            for document_id, person_name, role in concerns_person_set
        ],
        key=lambda item: (item["document_id"], item["person_name"], item["role"]),
    )
    concerns_property = sorted(
        [{"document_id": doc_id, "address": address} for doc_id, address in concerns_property_set],
        key=lambda item: (item["document_id"], item["address"]),
    )
    bought = sorted(
        [
            {
                "person_name": person_name,
                "address": address,
                "document_id": document_id,
                "date": date_value,
                "price": price,
            }
            for person_name, address, document_id, date_value, price in bought_set
        ],
        key=lambda item: (item["document_id"], item["person_name"], item["address"]),
    )
    sold = sorted(
        [
            {
                "person_name": person_name,
                "address": address,
                "document_id": document_id,
                "date": date_value,
                "price": price,
            }
            for person_name, address, document_id, date_value, price in sold_set
        ],
        key=lambda item: (item["document_id"], item["person_name"], item["address"]),
    )
    donated_to = sorted(
        [
            {
                "from_person": from_person,
                "to_person": to_person,
                "document_id": document_id,
                "date": date_value,
                "amount": amount_value,
                "donation_type": donation_type,
            }
            for from_person, to_person, document_id, date_value, amount_value, donation_type in donated_to_set
        ],
        key=lambda item: (
            item["document_id"],
            item["from_person"],
            item["to_person"],
        ),
    )
    granted_poa = sorted(
        [
            {
                "grantor": grantor,
                "attorney": attorney,
                "document_id": document_id,
                "date": date_value,
                "scope": scope,
            }
            for grantor, attorney, document_id, date_value, scope in poa_set
        ],
        key=lambda item: (item["document_id"], item["grantor"], item["attorney"]),
    )
    owns = sorted(
        [
            {
                "person_name": person_name,
                "address": address,
                "document_id": document_id,
                "since_date": since_date,
                "current": current,
            }
            for person_name, address, since_date, document_id, current in owns_set
        ],
        key=lambda item: (item["document_id"], item["person_name"], item["address"]),
    )
    references = sorted(
        [
            {
                "from_document_id": from_document_id,
                "to_document_id": to_document_id,
            }
            for from_document_id, to_document_id in document_ref_set
        ],
        key=lambda item: (item["from_document_id"], item["to_document_id"]),
    )

    return GraphPayload(
        persons=persons,
        properties=properties,
        documents=documents,
        concerns_person=concerns_person,
        concerns_property=concerns_property,
        bought=bought,
        sold=sold,
        donated_to=donated_to,
        granted_poa=granted_poa,
        owns=owns,
        married_to=married_rows,
        parent_of=parent_rows,
        references=references,
    )


def execute_batch(
    session: Any,
    query: str,
    rows: list[dict[str, Any]] | None = None,
) -> None:
    if rows is not None and not rows:
        return

    if rows is None:
        session.run(query).consume()
        return

    session.run(query, rows=rows).consume()


def upsert_graph(payload: GraphPayload, *, uri: str, user: str, password: str, database: str) -> None:
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("neo4j package is not installed. Run `poetry install` first.") from exc

    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()

        with driver.session(database=database) as session:
            for query in CONSTRAINT_QUERIES:
                execute_batch(session, query)

            execute_batch(session, UPSERT_PERSONS_QUERY, payload.persons)
            execute_batch(session, UPSERT_PROPERTIES_QUERY, payload.properties)
            execute_batch(session, UPSERT_DOCUMENTS_QUERY, payload.documents)

            execute_batch(session, MERGE_CONCERNS_PERSON_QUERY, payload.concerns_person)
            execute_batch(session, MERGE_CONCERNS_PROPERTY_QUERY, payload.concerns_property)
            execute_batch(session, MERGE_BOUGHT_QUERY, payload.bought)
            execute_batch(session, MERGE_SOLD_QUERY, payload.sold)
            execute_batch(session, MERGE_DONATED_TO_QUERY, payload.donated_to)
            execute_batch(session, MERGE_POA_QUERY, payload.granted_poa)
            execute_batch(session, MERGE_OWNS_QUERY, payload.owns)
            execute_batch(session, MERGE_MARRIED_TO_QUERY, payload.married_to)
            execute_batch(session, MERGE_PARENT_OF_QUERY, payload.parent_of)
            execute_batch(session, MERGE_DOCUMENT_REFERENCES_QUERY, payload.references)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Populate the Neo4j knowledge graph from documents_manifest.json."
    )
    parser.add_argument(
        "--manifest-path",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to documents_manifest.json.",
    )
    parser.add_argument(
        "--neo4j-uri",
        default=DEFAULT_NEO4J_URI,
        help="Neo4j Bolt URI (for example: bolt://neo4j:7687).",
    )
    parser.add_argument(
        "--neo4j-user",
        default=DEFAULT_NEO4J_USER,
        help="Neo4j username.",
    )
    parser.add_argument(
        "--neo4j-password",
        default=DEFAULT_NEO4J_PASSWORD,
        help="Neo4j password.",
    )
    parser.add_argument(
        "--neo4j-database",
        default=DEFAULT_NEO4J_DATABASE,
        help="Neo4j database name.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and build payload only; do not write to Neo4j.",
    )
    return parser.parse_args()


def print_counts(payload: GraphPayload) -> None:
    counts = payload.counts()
    print("Prepared graph payload:")
    for key in sorted(counts):
        print(f"  - {key}: {counts[key]}")


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest_path).expanduser().resolve()

    try:
        records = load_manifest(manifest_path)
    except Exception as exc:
        print(f"Failed to read manifest: {exc}", file=sys.stderr)
        return 1

    try:
        payload = build_graph_payload(records)
    except Exception as exc:
        print(f"Failed to build graph payload: {exc}", file=sys.stderr)
        return 1

    print_counts(payload)

    if args.dry_run:
        print("Dry run complete. No changes were written to Neo4j.")
        return 0

    if not args.neo4j_password:
        print(
            "Neo4j password is empty. Provide --neo4j-password or set NEO4J_PASSWORD.",
            file=sys.stderr,
        )
        return 1

    try:
        upsert_graph(
            payload,
            uri=args.neo4j_uri,
            user=args.neo4j_user,
            password=args.neo4j_password,
            database=args.neo4j_database,
        )
    except Exception as exc:
        print(f"Failed to upsert graph into Neo4j: {exc}", file=sys.stderr)
        return 1

    print(
        "Graph population completed successfully "
        f"(uri={args.neo4j_uri}, database={args.neo4j_database})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
