from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.services.graph_service import GraphService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple GraphService smoke test for query-based subgraphs."
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Natural-language query, e.g. 'What did Hendrik donate to Sophie?'",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Traversal depth for subgraph expansion (default: 2).",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=80,
        help="Maximum nodes to include in the returned graph (default: 80).",
    )
    parser.add_argument(
        "--max-seed-people",
        type=int,
        default=3,
        help="Maximum person matches extracted from query (default: 3).",
    )
    parser.add_argument(
        "--max-seed-properties",
        type=int,
        default=3,
        help="Maximum property matches extracted from query (default: 3).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Return the full graph instead of query-limited subgraph.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON payload.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write JSON result.",
    )
    return parser.parse_args()


def _format_meta(meta: dict[str, Any] | None) -> str:
    if not meta:
        return "strategy=full_graph"

    strategy = meta.get("strategy")
    people = ", ".join(meta.get("matched_people", [])) or "-"
    properties = ", ".join(meta.get("matched_properties", [])) or "-"
    doc_ids = ", ".join(meta.get("matched_document_ids", [])) or "-"
    relation = meta.get("relationship_type") or "-"
    return (
        f"strategy={strategy} | matched_people={people} | matched_properties={properties} | "
        f"matched_document_ids={doc_ids} | relationship_type={relation}"
    )


def _print_readable_graph(graph: dict[str, Any]) -> None:
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    meta = graph.get("meta")

    print("\n=== Graph Summary ===")
    print(f"nodes={len(nodes)} edges={len(edges)}")
    print(_format_meta(meta if isinstance(meta, dict) else None))

    print("\n=== Nodes (first 25) ===")
    for index, node in enumerate(nodes[:25], start=1):
        label = node.get("label")
        node_type = node.get("type")
        node_id = node.get("id")
        print(f"{index:>2}. [{node_type}] {label} ({node_id})")

    print("\n=== Edges (first 40) ===")
    node_by_id = {str(node.get("id")): node for node in nodes}
    for index, edge in enumerate(edges[:40], start=1):
        source_id = str(edge.get("source"))
        target_id = str(edge.get("target"))
        source_label = node_by_id.get(source_id, {}).get("label", source_id)
        target_label = node_by_id.get(target_id, {}).get("label", target_id)
        rel_type = edge.get("type") or edge.get("label") or "RELATED_TO"
        print(f"{index:>2}. {source_label} -[{rel_type}]-> {target_label}")


def main() -> None:
    args = parse_args()

    query = " ".join(args.query).strip()
    if not args.full and not query:
        query = input("Enter a user query: ").strip()

    with GraphService() as graph_service:
        if args.full:
            graph = graph_service.get_full_graph(max_nodes=args.max_nodes)
        else:
            graph = graph_service.get_query_subgraph(
                query,
                depth=args.depth,
                max_nodes=args.max_nodes,
                max_seed_people=args.max_seed_people,
                max_seed_properties=args.max_seed_properties,
            )

    _print_readable_graph(graph)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(graph, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"\nWrote JSON output to: {args.out}")

    if args.json:
        print("\n=== JSON ===")
        print(json.dumps(graph, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
