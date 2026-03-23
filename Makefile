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

.PHONY: help install backend ui dev test lint format \
	generate-docs graph-artifacts ocr embeddings preprocess populate-graph

help:
	@echo "Available targets:"
	@echo "  make install         - Install dependencies with Poetry"
	@echo "  make backend         - Run FastAPI backend (uvicorn)"
	@echo "  make ui              - Run Streamlit frontend"
	@echo "  make dev             - Run backend + UI together"
	@echo "  make preprocess      - Run graph artifacts + OCR + embeddings"
	@echo "  make generate-docs   - Generate synthetic PDFs and manifest"
	@echo "  make graph-artifacts - Generate documents_manifest.json + graph_schema.json"
	@echo "  make ocr             - Extract text JSON from PDFs"
	@echo "  make embeddings      - Build Chroma embeddings index"
	@echo "  make populate-graph  - Upsert manifest data into Neo4j"
	@echo "  make test            - Run pytest"
	@echo "  make lint            - Run ruff check"
	@echo "  make format          - Run ruff format"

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
	$(PYTHON) backend/preprocessing/populate_graph.py \
		--neo4j-uri "$(NEO4J_URI)" \
		--neo4j-user "$(NEO4J_USER)" \
		--neo4j-password "$(NEO4J_PASSWORD)" \
		--neo4j-database "$(NEO4J_DATABASE)"

lint:
	$(POETRY) run ruff check .

