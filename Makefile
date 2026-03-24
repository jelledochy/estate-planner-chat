SHELL := /bin/bash

POETRY ?= poetry
PYTHON ?= $(POETRY) run python

BACKEND_HOST ?= 0.0.0.0
BACKEND_PORT ?= 8000
STREAMLIT_PORT ?= 8501
BACKEND_API_URL ?= http://localhost:$(BACKEND_PORT)

NEO4J_URI ?= bolt://localhost:7687
NEO4J_USER ?= neo4j
NEO4J_PASSWORD ?= estate-planner-dev
NEO4J_DATABASE ?= neo4j

.PHONY: help install backend ui app lint \
	generate-docs graph-artifacts ocr embeddings preprocess populate-graph index-graph-chroma

help:
	@echo "Available targets:"
	@echo "  make install         - Install dependencies with Poetry"
	@echo "  make backend         - Run FastAPI backend (uvicorn)"
	@echo "  make ui              - Run Streamlit frontend"
	@echo "  make dev             - Run backend + UI together"
	@echo "  make preprocess      - Run graph artifacts + OCR + embeddings"
	@echo "  make generate-docs   - Generate synthetic PDFs and manifest"
	@echo "  make graph-artifacts - Generate documents_manifest.json"
	@echo "  make ocr             - Extract text JSON from PDFs"
	@echo "  make embeddings      - Build Chroma embeddings index"
	@echo "  make populate-graph  - Upsert manifest data into Neo4j"
	@echo "  make index-graph-chroma - Build Chroma ANN node index"
	@echo "  make lint            - Run ruff check"

install:
	$(POETRY) install

backend:
	$(POETRY) run uvicorn app.main:app --app-dir backend --reload --host $(BACKEND_HOST) --port $(BACKEND_PORT)

ui:
	BACKEND_API_URL=$(BACKEND_API_URL) $(POETRY) run streamlit run streamlit_app/app.py --server.port $(STREAMLIT_PORT)

app:
	$(MAKE) -j2 backend ui

generate-docs:
	$(PYTHON) backend/preprocessing/generate_documents.py

graph-artifacts:
	$(PYTHON) backend/preprocessing/generate_graph_artifacts.py

ocr:
	$(PYTHON) backend/preprocessing/run_ocr.py

embeddings:
	$(PYTHON) backend/preprocessing/run_embeddings.py

preprocess: graph-artifacts ocr embeddings

populate-graph:
	NEO4J_URI="$(NEO4J_URI)" \
	NEO4J_USER="$(NEO4J_USER)" \
	NEO4J_PASSWORD="$(NEO4J_PASSWORD)" \
	NEO4J_DATABASE="$(NEO4J_DATABASE)" \
	$(PYTHON) backend/preprocessing/populate_graph.py

index-graph-chroma:
	$(PYTHON) backend/preprocessing/index_graph_nodes_chroma.py

lint:
	$(POETRY) run ruff check .

format:
	$(POETRY) run ruff format .
