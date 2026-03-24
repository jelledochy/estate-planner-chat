from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

from neo4j import Driver, GraphDatabase

DEFAULT_NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "estate-planner-dev")
DEFAULT_NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

DEFAULT_MAX_NODES = 80
DEFAULT_SUBGRAPH_DEPTH = 2
MAX_ALLOWED_NODES = 500
MAX_ALLOWED_DEPTH = 3
DEFAULT_MAX_SEED_PEOPLE = 3
DEFAULT_MAX_SEED_PROPERTIES = 3

DOCUMENT_ID_PATTERN = re.compile(r"\b[a-z]+(?:_[a-z]+)*_\d{3}\b", flags=re.IGNORECASE)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+", flags=re.IGNORECASE)
RELATIONSHIP_TYPE_PATTERN = re.compile(r"^[A-Z_]{2,64}$")

RELATIONSHIP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "OWNS": ("own", "owns", "owner", "owned"),
    "BOUGHT": ("buy", "bought", "purchase", "purchased", "acquired"),
    "SOLD": ("sell", "sold", "sale", "transferred"),
    "DONATED_TO": ("donate", "donated", "donation", "gift", "gave"),
    "GRANTED_POWER_OF_ATTORNEY": ("power of attorney", "poa", "attorney", "mandate"),
    "MARRIED_TO": ("married", "spouse", "husband", "wife"),
    "PARENT_OF": ("parent", "child", "daughter", "son", "mother", "father"),
    "CONCERNS": ("document", "documents", "deed", "contract", "concerns"),
}

RELATIONSHIP_ALIASES: dict[str, str] = {
    "owns": "OWNS",
    "own": "OWNS",
    "owner": "OWNS",
    "bought": "BOUGHT",
    "buy": "BOUGHT",
    "purchase": "BOUGHT",
    "purchased": "BOUGHT",
    "sold": "SOLD",
    "sell": "SOLD",
    "sale": "SOLD",
    "donate": "DONATED_TO",
    "donated": "DONATED_TO",
    "donation": "DONATED_TO",
    "gift": "DONATED_TO",
    "poa": "GRANTED_POWER_OF_ATTORNEY",
    "attorney": "GRANTED_POWER_OF_ATTORNEY",
    "power_of_attorney": "GRANTED_POWER_OF_ATTORNEY",
    "married": "MARRIED_TO",
    "spouse": "MARRIED_TO",
    "parent": "PARENT_OF",
    "child": "PARENT_OF",
    "concerns": "CONCERNS",
    "document": "CONCERNS",
}

NAME_TOKEN_STOPWORDS = {"de", "der", "den", "van", "von", "la", "le", "and", "the"}

NODE_COLOR_BY_LABEL = {
    "Person": "#4A90E2",
    "Property": "#2EAD67",
    "Document": "#F39C12",
    "Node": "#7F8C8D",
}

NODE_SIZE_BY_LABEL = {
    "Person": 30,
    "Property": 24,
    "Document": 20,
    "Node": 16,
}


class GraphService:
    """Neo4j-backed graph service for graph pages and query-driven subgraphs."""

    def __init__(
        self,
        *,
        neo4j_uri: str = DEFAULT_NEO4J_URI,
        neo4j_user: str = DEFAULT_NEO4J_USER,
        neo4j_password: str = DEFAULT_NEO4J_PASSWORD,
        neo4j_database: str = DEFAULT_NEO4J_DATABASE,
        driver: Driver | None = None,
    ) -> None:
        self._database = neo4j_database
        self._owns_driver = driver is None
        self._driver = driver or GraphDatabase.driver(
            neo4j_uri,
            auth=(neo4j_user, neo4j_password),
        )
        self._person_names_cache: list[str] | None = None
        self._property_addresses_cache: list[str] | None = None

    def close(self) -> None:
        if self._owns_driver:
            self._driver.close()

    def __enter__(self) -> GraphService:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get_full_graph(
        self,
        *,
        max_nodes: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        node_limit = None
        if max_nodes is not None:
            node_limit = self._sanitize_limit(max_nodes, default=DEFAULT_MAX_NODES)

        node_rows = self._fetch_all_nodes(limit=node_limit)
        return self._build_graph_payload(node_rows)

    def get_person_subgraph(
        self,
        person_name: str,
        *,
        depth: int = DEFAULT_SUBGRAPH_DEPTH,
        max_nodes: int = DEFAULT_MAX_NODES,
    ) -> dict[str, list[dict[str, Any]]]:
        clean_name = person_name.strip()
        if not clean_name:
            return {"nodes": [], "edges": []}

        safe_depth = self._sanitize_depth(depth)
        safe_limit = self._sanitize_limit(max_nodes, default=DEFAULT_MAX_NODES)
        node_rows = self._fetch_nodes_for_people(
            [clean_name],
            depth=safe_depth,
            limit=safe_limit,
            fuzzy_match=True,
        )
        return self._build_graph_payload(node_rows)

    def get_seed_subgraph(
        self,
        seed_node_ids: list[str],
        *,
        depth: int = DEFAULT_SUBGRAPH_DEPTH,
        max_nodes: int = DEFAULT_MAX_NODES,
    ) -> dict[str, list[dict[str, Any]]]:
        parsed = self._parse_public_node_ids(seed_node_ids)
        if not any(parsed.values()):
            return {"nodes": [], "edges": []}

        safe_depth = self._sanitize_depth(depth)
        safe_limit = self._sanitize_limit(max_nodes, default=DEFAULT_MAX_NODES)

        query = f"""
        MATCH (seed)
        WHERE (
            (seed:Person AND seed.name IN $person_names)
            OR (seed:Property AND seed.address IN $property_addresses)
            OR (seed:Document AND toLower(seed.document_id) IN $document_ids)
            OR elementId(seed) IN $element_ids
        )
        OPTIONAL MATCH path = (seed)-[*1..{safe_depth}]-(neighbor)
        WITH collect(DISTINCT seed) + collect(DISTINCT neighbor) AS nodes
        UNWIND nodes AS node
        WITH DISTINCT node
        WHERE node IS NOT NULL
        RETURN
            elementId(node) AS element_id,
            labels(node) AS labels,
            properties(node) AS properties
        ORDER BY
            coalesce(head(labels(node)), "Node"),
            coalesce(node.name, node.address, node.document_id, elementId(node))
        LIMIT $limit
        """

        node_rows = self._run_read(
            query,
            {
                "person_names": parsed["person_names"],
                "property_addresses": parsed["property_addresses"],
                "document_ids": parsed["document_ids"],
                "element_ids": parsed["element_ids"],
                "limit": safe_limit,
            },
        )
        return self._build_graph_payload(node_rows)

    def query_relationships(self, person: str, relationship_type: str) -> list[dict[str, Any]]:
        person_name = person.strip()
        relation = self._normalize_relationship_type(relationship_type)
        if not person_name or not relation or not RELATIONSHIP_TYPE_PATTERN.fullmatch(relation):
            return []

        query = f"""
        MATCH (p:Person)
        WHERE toLower(p.name) CONTAINS toLower($person_name)
        MATCH (p)-[r:{relation}]-(target)
        RETURN DISTINCT
            p.name AS person_name,
            labels(target) AS target_labels,
            properties(target) AS target_properties,
            properties(r) AS relationship_properties
        ORDER BY person_name
        """
        rows = self._run_read(query, {"person_name": person_name})
        results: list[dict[str, Any]] = []
        for row in rows:
            labels = [str(label) for label in (row.get("target_labels") or [])]
            target_props = self._serialize_mapping(row.get("target_properties"))
            results.append(
                {
                    "person": str(row.get("person_name") or person_name),
                    "relationship_type": relation,
                    "target_type": self._primary_label(labels),
                    "target_label": self._node_display_label(
                        self._primary_label(labels),
                        target_props,
                        fallback="Unknown",
                    ),
                    "target_properties": target_props,
                    "relationship_properties": self._serialize_mapping(
                        row.get("relationship_properties")
                    ),
                }
            )
        return results

    def get_query_subgraph(
        self,
        query: str,
        *,
        depth: int = DEFAULT_SUBGRAPH_DEPTH,
        max_nodes: int = DEFAULT_MAX_NODES,
        max_seed_people: int = DEFAULT_MAX_SEED_PEOPLE,
        max_seed_properties: int = DEFAULT_MAX_SEED_PROPERTIES,
    ) -> dict[str, Any]:
        """Limit the graph using people/property/document/relationship hints in a query."""
        query_text = query.strip()
        safe_depth = self._sanitize_depth(depth)
        safe_limit = self._sanitize_limit(max_nodes, default=DEFAULT_MAX_NODES)
        people_seed_limit = self._sanitize_limit(max_seed_people, default=DEFAULT_MAX_SEED_PEOPLE)
        property_seed_limit = self._sanitize_limit(
            max_seed_properties,
            default=DEFAULT_MAX_SEED_PROPERTIES,
        )

        if not query_text:
            graph = self.get_full_graph(max_nodes=safe_limit)
            graph["meta"] = {
                "strategy": "full_graph_fallback",
                "matched_people": [],
                "matched_properties": [],
                "matched_document_ids": [],
                "relationship_type": None,
            }
            return graph

        relationship_type = self._infer_relationship_type(query_text)
        matched_people = self._match_people_in_query(query_text, max_people=people_seed_limit)
        matched_properties = self._match_properties_in_query(
            query_text,
            max_properties=property_seed_limit,
        )
        matched_document_ids = self._extract_document_ids(query_text)

        node_rows: list[dict[str, Any]]
        strategy: str
        if matched_people:
            node_rows = self._fetch_nodes_for_people(
                matched_people,
                depth=safe_depth,
                limit=safe_limit,
                fuzzy_match=False,
            )
            strategy = "person_match"
        elif matched_properties:
            node_rows = self._fetch_nodes_for_properties(
                matched_properties,
                depth=safe_depth,
                limit=safe_limit,
                fuzzy_match=False,
            )
            strategy = "property_match"
        elif matched_document_ids:
            node_rows = self._fetch_nodes_for_documents(
                matched_document_ids,
                depth=safe_depth,
                limit=safe_limit,
            )
            strategy = "document_match"
        elif relationship_type:
            node_rows = self._fetch_nodes_for_relationship(relationship_type, limit=safe_limit)
            strategy = "relationship_match"
        else:
            node_rows = []
            strategy = "full_graph_fallback"

        if not node_rows:
            graph = self.get_full_graph(max_nodes=safe_limit)
            graph["meta"] = {
                "strategy": "full_graph_fallback",
                "matched_people": matched_people,
                "matched_properties": matched_properties,
                "matched_document_ids": matched_document_ids,
                "relationship_type": relationship_type,
            }
            return graph

        graph = self._build_graph_payload(node_rows, relationship_type=relationship_type)
        if relationship_type and not graph["edges"]:
            graph = self._build_graph_payload(node_rows)

        graph = self._prune_isolated_nodes(graph)

        graph["meta"] = {
            "strategy": strategy,
            "matched_people": matched_people,
            "matched_properties": matched_properties,
            "matched_document_ids": matched_document_ids,
            "relationship_type": relationship_type,
        }
        return graph

    def _fetch_all_nodes(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        query = """
        MATCH (node)
        RETURN
            elementId(node) AS element_id,
            labels(node) AS labels,
            properties(node) AS properties
        ORDER BY
            coalesce(head(labels(node)), "Node"),
            coalesce(node.name, node.address, node.document_id, elementId(node))
        """
        parameters: dict[str, Any] = {}
        if limit is not None:
            query = f"{query}\nLIMIT $limit"
            parameters["limit"] = limit
        return self._run_read(query, parameters)

    def _fetch_nodes_for_people(
        self,
        person_names: list[str],
        *,
        depth: int,
        limit: int,
        fuzzy_match: bool,
    ) -> list[dict[str, Any]]:
        names = [name.strip() for name in person_names if name.strip()]
        if not names:
            return []

        where_clause = (
            "toLower(p.name) CONTAINS toLower(person_name)"
            if fuzzy_match
            else "toLower(p.name) = toLower(person_name)"
        )

        query = f"""
        MATCH (p:Person)
        WHERE any(person_name IN $person_names WHERE {where_clause})
        OPTIONAL MATCH path = (p)-[*1..{depth}]-(neighbor)
        WITH collect(DISTINCT p) + collect(DISTINCT neighbor) AS nodes
        UNWIND nodes AS node
        WITH DISTINCT node
        WHERE node IS NOT NULL
        RETURN
            elementId(node) AS element_id,
            labels(node) AS labels,
            properties(node) AS properties
        ORDER BY
            coalesce(head(labels(node)), "Node"),
            coalesce(node.name, node.address, node.document_id, elementId(node))
        LIMIT $limit
        """
        return self._run_read(
            query,
            {
                "person_names": names,
                "limit": limit,
            },
        )
    def _fetch_nodes_for_properties(
        self,
        property_addresses: list[str],
        *,
        depth: int,
        limit: int,
        fuzzy_match: bool,
    ) -> list[dict[str, Any]]:
        addresses = [address.strip() for address in property_addresses if address.strip()]
        if not addresses:
            return []

        where_clause = (
            "toLower(pr.address) CONTAINS toLower(address)"
            if fuzzy_match
            else "toLower(pr.address) = toLower(address)"
        )

        query = f"""
        MATCH (pr:Property)
        WHERE any(address IN $property_addresses WHERE {where_clause})
        OPTIONAL MATCH path = (pr)-[*1..{depth}]-(neighbor)
        WITH collect(DISTINCT pr) + collect(DISTINCT neighbor) AS nodes
        UNWIND nodes AS node
        WITH DISTINCT node
        WHERE node IS NOT NULL
        RETURN
            elementId(node) AS element_id,
            labels(node) AS labels,
            properties(node) AS properties
        ORDER BY
            coalesce(head(labels(node)), "Node"),
            coalesce(node.name, node.address, node.document_id, elementId(node))
        LIMIT $limit
        """
        return self._run_read(
            query,
            {
                "property_addresses": addresses,
                "limit": limit,
            },
        )

    def _fetch_nodes_for_documents(
        self,
        document_ids: list[str],
        *,
        depth: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        doc_ids = [doc_id.strip().lower() for doc_id in document_ids if doc_id.strip()]
        if not doc_ids:
            return []

        query = f"""
        MATCH (d:Document)
        WHERE toLower(d.document_id) IN $document_ids
        OPTIONAL MATCH path = (d)-[*1..{depth}]-(neighbor)
        WITH collect(DISTINCT d) + collect(DISTINCT neighbor) AS nodes
        UNWIND nodes AS node
        WITH DISTINCT node
        WHERE node IS NOT NULL
        RETURN
            elementId(node) AS element_id,
            labels(node) AS labels,
            properties(node) AS properties
        ORDER BY
            coalesce(head(labels(node)), "Node"),
            coalesce(node.name, node.address, node.document_id, elementId(node))
        LIMIT $limit
        """
        return self._run_read(query, {"document_ids": doc_ids, "limit": limit})

    def _fetch_nodes_for_relationship(
        self,
        relationship_type: str,
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not RELATIONSHIP_TYPE_PATTERN.fullmatch(relationship_type):
            return []

        query = """
        MATCH (source)-[r]-(target)
        WHERE type(r) = $relationship_type
        WITH collect(DISTINCT source) + collect(DISTINCT target) AS nodes
        UNWIND nodes AS node
        WITH DISTINCT node
        RETURN
            elementId(node) AS element_id,
            labels(node) AS labels,
            properties(node) AS properties
        ORDER BY
            coalesce(head(labels(node)), "Node"),
            coalesce(node.name, node.address, node.document_id, elementId(node))
        LIMIT $limit
        """
        return self._run_read(
            query,
            {
                "relationship_type": relationship_type,
                "limit": limit,
            },
        )

    def _fetch_edges_for_nodes(
        self,
        node_element_ids: list[str],
        *,
        relationship_type: str | None = None,
    ) -> list[dict[str, Any]]:
        node_ids = [node_id for node_id in node_element_ids if node_id]
        if not node_ids:
            return []

        query = """
        MATCH (source)-[r]->(target)
        WHERE elementId(source) IN $node_ids
          AND elementId(target) IN $node_ids
          AND ($relationship_type IS NULL OR type(r) = $relationship_type)
        RETURN DISTINCT
            elementId(r) AS element_id,
            elementId(source) AS source_id,
            elementId(target) AS target_id,
            type(r) AS relationship_type,
            properties(r) AS properties
        ORDER BY relationship_type
        """
        return self._run_read(
            query,
            {
                "node_ids": node_ids,
                "relationship_type": relationship_type,
            },
        )

    def _build_graph_payload(
        self,
        node_rows: list[dict[str, Any]],
        *,
        relationship_type: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        unique_rows: dict[str, dict[str, Any]] = {}
        for row in node_rows:
            element_id = str(row.get("element_id") or "").strip()
            if element_id:
                unique_rows[element_id] = row

        if not unique_rows:
            return {"nodes": [], "edges": []}

        sorted_rows = sorted(unique_rows.values(), key=self._node_sort_key)
        nodes: list[dict[str, Any]] = []
        public_id_by_element_id: dict[str, str] = {}

        for row in sorted_rows:
            node = self._format_node(row)
            nodes.append(node)
            public_id_by_element_id[str(row["element_id"])] = str(node["id"])

        edges: list[dict[str, Any]] = []
        seen_edges: set[str] = set()
        edge_rows = self._fetch_edges_for_nodes(
            list(public_id_by_element_id.keys()),
            relationship_type=relationship_type,
        )
        for edge_row in edge_rows:
            source_public_id = public_id_by_element_id.get(str(edge_row.get("source_id") or ""))
            target_public_id = public_id_by_element_id.get(str(edge_row.get("target_id") or ""))
            if not source_public_id or not target_public_id:
                continue

            rel_type = str(edge_row.get("relationship_type") or "RELATED_TO")
            raw_edge_id = str(edge_row.get("element_id") or "")
            edge_id = f"{source_public_id}|{rel_type}|{target_public_id}|{raw_edge_id}"
            if edge_id in seen_edges:
                continue
            seen_edges.add(edge_id)

            edge_properties = self._serialize_mapping(edge_row.get("properties"))
            edges.append(
                {
                    "id": edge_id,
                    "source": source_public_id,
                    "target": target_public_id,
                    "label": rel_type,
                    "type": rel_type,
                    "title": self._build_edge_title(rel_type, edge_properties),
                    "properties": edge_properties,
                }
            )

        return {"nodes": nodes, "edges": edges}

    def _prune_isolated_nodes(self, graph: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        nodes = graph.get("nodes") or []
        edges = graph.get("edges") or []
        if not nodes or not edges:
            return {"nodes": nodes, "edges": edges}

        connected_node_ids: set[str] = set()
        for edge in edges:
            source = str(edge.get("source") or "").strip()
            target = str(edge.get("target") or "").strip()
            if source:
                connected_node_ids.add(source)
            if target:
                connected_node_ids.add(target)

        if not connected_node_ids:
            return {"nodes": [], "edges": edges}

        filtered_nodes = [
            node
            for node in nodes
            if str(node.get("id") or "").strip() in connected_node_ids
        ]
        return {"nodes": filtered_nodes, "edges": edges}

    def _format_node(self, row: dict[str, Any]) -> dict[str, Any]:
        element_id = str(row.get("element_id") or "")
        labels = [str(label) for label in (row.get("labels") or [])]
        properties = self._serialize_mapping(row.get("properties"))

        node_type = self._primary_label(labels)
        node_id = self._public_node_id(node_type, properties, element_id)
        return {
            "id": node_id,
            "label": self._node_display_label(node_type, properties, fallback=element_id),
            "type": node_type,
            "color": NODE_COLOR_BY_LABEL.get(node_type, NODE_COLOR_BY_LABEL["Node"]),
            "size": NODE_SIZE_BY_LABEL.get(node_type, NODE_SIZE_BY_LABEL["Node"]),
            "title": self._build_node_title(node_type, properties),
            "properties": properties,
        }

    def _node_sort_key(self, row: dict[str, Any]) -> tuple[int, str]:
        labels = [str(label) for label in (row.get("labels") or [])]
        properties = self._serialize_mapping(row.get("properties"))
        node_type = self._primary_label(labels)
        priority = {"Person": 0, "Property": 1, "Document": 2}.get(node_type, 3)
        identity = (
            str(properties.get("name"))
            or str(properties.get("address"))
            or str(properties.get("document_id"))
            or str(row.get("element_id") or "")
        )
        return priority, identity.casefold()

    @staticmethod
    def _primary_label(labels: list[str]) -> str:
        if "Person" in labels:
            return "Person"
        if "Property" in labels:
            return "Property"
        if "Document" in labels:
            return "Document"
        return labels[0] if labels else "Node"

    @staticmethod
    def _public_node_id(node_type: str, properties: dict[str, Any], element_id: str) -> str:
        if node_type == "Person" and properties.get("name"):
            return f"person:{properties['name']}"
        if node_type == "Property" and properties.get("address"):
            return f"property:{properties['address']}"
        if node_type == "Document" and properties.get("document_id"):
            return f"document:{properties['document_id']}"
        return f"node:{element_id}"

    @staticmethod
    def _node_display_label(node_type: str, properties: dict[str, Any], *, fallback: str) -> str:
        if node_type == "Person":
            name = str(properties.get("name") or "").strip()
            return name or fallback
        if node_type == "Property":
            address = str(properties.get("address") or "").strip()
            if not address:
                return fallback
            return address.split(",")[0].strip()
        if node_type == "Document":
            document_id = str(properties.get("document_id") or "").strip()
            return document_id or fallback
        for field in ("name", "address", "document_id"):
            value = str(properties.get(field) or "").strip()
            if value:
                return value
        return fallback

    @staticmethod
    def _build_node_title(node_type: str, properties: dict[str, Any]) -> str:
        preferred_fields = {
            "Person": ("name", "entity_kind"),
            "Property": ("address", "property_type", "cadastral_ref", "cadastral_reference"),
            "Document": ("document_id", "filename", "type", "date", "amount"),
        }
        lines = [node_type]
        for field in preferred_fields.get(node_type, ()):
            value = properties.get(field)
            if value in (None, "", [], {}):
                continue
            lines.append(f"{field}: {value}")
        return "\n".join(lines)

    @staticmethod
    def _build_edge_title(relationship_type: str, properties: dict[str, Any]) -> str:
        lines = [relationship_type]
        for key in sorted(properties):
            value = properties[key]
            if value in (None, "", [], {}):
                continue
            lines.append(f"{key}: {value}")
        return "\n".join(lines)

    def _infer_relationship_type(self, query_text: str) -> str | None:
        normalized_query = query_text.casefold()
        for relationship_type, keywords in RELATIONSHIP_KEYWORDS.items():
            if any(self._keyword_in_text(normalized_query, keyword) for keyword in keywords):
                return relationship_type
        return None

    def _normalize_relationship_type(self, relationship_type: str) -> str | None:
        raw = relationship_type.strip()
        if not raw:
            return None

        lowered = raw.casefold()
        if lowered in RELATIONSHIP_ALIASES:
            return RELATIONSHIP_ALIASES[lowered]

        upper = raw.upper()
        if upper in RELATIONSHIP_KEYWORDS and RELATIONSHIP_TYPE_PATTERN.fullmatch(upper):
            return upper

        inferred = self._infer_relationship_type(lowered)
        if inferred and RELATIONSHIP_TYPE_PATTERN.fullmatch(inferred):
            return inferred
        return upper if RELATIONSHIP_TYPE_PATTERN.fullmatch(upper) else None

    @staticmethod
    def _keyword_in_text(text: str, keyword: str) -> bool:
        if " " in keyword:
            return keyword in text
        pattern = rf"\b{re.escape(keyword)}\b"
        return re.search(pattern, text) is not None

    def _extract_document_ids(self, query_text: str) -> list[str]:
        seen: set[str] = set()
        matches: list[str] = []
        for match in DOCUMENT_ID_PATTERN.findall(query_text):
            normalized = match.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            matches.append(normalized)
        return matches

    @staticmethod
    def _parse_public_node_ids(seed_node_ids: list[str]) -> dict[str, list[str]]:
        person_names: list[str] = []
        property_addresses: list[str] = []
        document_ids: list[str] = []
        element_ids: list[str] = []

        for raw_node_id in seed_node_ids:
            node_id = str(raw_node_id or "").strip()
            if not node_id:
                continue

            lowered = node_id.casefold()
            if lowered.startswith("person:"):
                value = node_id.split(":", maxsplit=1)[1].strip()
                if value and value not in person_names:
                    person_names.append(value)
                continue

            if lowered.startswith("property:"):
                value = node_id.split(":", maxsplit=1)[1].strip()
                if value and value not in property_addresses:
                    property_addresses.append(value)
                continue

            if lowered.startswith("document:"):
                value = node_id.split(":", maxsplit=1)[1].strip().lower()
                if value and value not in document_ids:
                    document_ids.append(value)
                continue

            if lowered.startswith("node:"):
                value = node_id.split(":", maxsplit=1)[1].strip()
                if value and value not in element_ids:
                    element_ids.append(value)

        return {
            "person_names": person_names,
            "property_addresses": property_addresses,
            "document_ids": document_ids,
            "element_ids": element_ids,
        }

    def _match_people_in_query(self, query_text: str, *, max_people: int) -> list[str]:
        person_names = self._load_person_names()
        if not person_names:
            return []

        normalized_query = query_text.casefold()
        query_tokens = set(self._tokenize(normalized_query))
        scored: list[tuple[int, int, str]] = []

        for name in person_names:
            lowered_name = name.casefold()
            if lowered_name in normalized_query:
                score = 100 + len(lowered_name)
                scored.append((score, len(name), name))
                continue

            tokens = [
                token
                for token in self._tokenize(lowered_name)
                if len(token) > 2 and token not in NAME_TOKEN_STOPWORDS
            ]
            overlap = sum(1 for token in tokens if token in query_tokens)
            if overlap > 0:
                scored.append((overlap, len(name), name))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        unique_names: list[str] = []
        for _, _, name in scored:
            if name in unique_names:
                continue
            unique_names.append(name)
            if len(unique_names) >= max_people:
                break
        return unique_names
    def _match_properties_in_query(
        self,
        query_text: str,
        *,
        max_properties: int,
    ) -> list[str]:
        property_addresses = self._load_property_addresses()
        if not property_addresses:
            return []

        normalized_query = query_text.casefold()
        query_tokens = set(self._tokenize(normalized_query))
        scored: list[tuple[int, int, str]] = []

        for address in property_addresses:
            lowered_address = address.casefold()
            if lowered_address in normalized_query:
                score = 120 + len(lowered_address)
                scored.append((score, len(address), address))
                continue

            tokens = [token for token in self._tokenize(lowered_address) if len(token) > 2]
            overlap = sum(1 for token in tokens if token in query_tokens)
            has_house_number_match = any(
                token.isdigit() and token in query_tokens for token in tokens
            )

            if overlap >= 2 or (overlap >= 1 and has_house_number_match):
                bonus = 20 if has_house_number_match else 0
                scored.append((overlap + bonus, len(address), address))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        unique_addresses: list[str] = []
        for _, _, address in scored:
            if address in unique_addresses:
                continue
            unique_addresses.append(address)
            if len(unique_addresses) >= max_properties:
                break
        return unique_addresses

    def _load_property_addresses(self) -> list[str]:
        if self._property_addresses_cache is not None:
            return self._property_addresses_cache

        rows = self._run_read("MATCH (p:Property) RETURN p.address AS address ORDER BY p.address")
        addresses = [str(row.get("address") or "").strip() for row in rows if row.get("address")]
        self._property_addresses_cache = addresses
        return addresses

    def _load_person_names(self) -> list[str]:
        if self._person_names_cache is not None:
            return self._person_names_cache

        rows = self._run_read("MATCH (p:Person) RETURN p.name AS name ORDER BY p.name")
        person_names = [str(row.get("name") or "").strip() for row in rows if row.get("name")]
        self._person_names_cache = person_names
        return person_names

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [token.casefold() for token in TOKEN_PATTERN.findall(text)]

    def _run_read(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        with self._driver.session(database=self._database) as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    @staticmethod
    def _sanitize_limit(value: int | None, *, default: int) -> int:
        if value is None:
            return default
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return default
        return max(1, min(parsed, MAX_ALLOWED_NODES))

    @staticmethod
    def _sanitize_depth(value: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return DEFAULT_SUBGRAPH_DEPTH
        return max(1, min(parsed, MAX_ALLOWED_DEPTH))

    def _serialize_mapping(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            return {}
        return {str(key): self._serialize_value(val) for key, val in value.items()}

    def _serialize_value(self, value: Any) -> Any:
        if value is None or isinstance(value, str | int | float | bool):
            return value
        if isinstance(value, list):
            return [self._serialize_value(item) for item in value]
        if isinstance(value, tuple):
            return [self._serialize_value(item) for item in value]
        if isinstance(value, Mapping):
            return {str(key): self._serialize_value(val) for key, val in value.items()}
        if hasattr(value, "isoformat"):
            try:
                return value.isoformat()
            except Exception:
                pass
        return str(value)
