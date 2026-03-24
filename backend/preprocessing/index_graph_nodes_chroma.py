from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.graph_grounding_service import GraphGroundingService  # noqa: E402
from app.services.graph_service import GraphService  # noqa: E402


def main() -> int:
    try:
        with GraphService() as graph_service:
            graph_payload = graph_service.get_full_graph(max_nodes=None)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to fetch graph nodes from Neo4j: {exc}", file=sys.stderr)
        return 1

    nodes = [node for node in (graph_payload.get("nodes") or []) if isinstance(node, dict)]
    if not nodes:
        print("No graph nodes found to index.", file=sys.stderr)
        return 1

    grounding_service = GraphGroundingService()
    grounding_service.clear_index()

    try:
        stats = grounding_service.index_graph_nodes(nodes)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to index graph nodes into Chroma: {exc}", file=sys.stderr)
        return 1

    indexed = int(stats.get("indexed", 0))
    failed = int(stats.get("failed", 0))

    print(
        "Chroma graph-node indexing completed. "
        f"indexed={indexed}, failed={failed}, collection={grounding_service.collection_name}"
    )

    return 0 if indexed > 0 and failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
