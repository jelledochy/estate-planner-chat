# Estate Planner Chat

This project is a **RAG-powered estate planning assistant** with:
- A **Streamlit frontend** for chat, documents, and graph views
- A **FastAPI backend** for chat/doc/graph APIs
- A **ChromaDB vector index** for semantic retrieval
- A **Neo4j graph database** for relationship exploration
- An offline preprocessing pipeline that can generate **synthetic legal documents** and build runtime artifacts

## Pipeline Architecture

### 1) Preprocessing Pipeline

```mermaid
flowchart LR
  P["Prompt Templates (.txt)"] --> GD["generate_documents.py<br/>Python + OpenAI SDK + fpdf2"]
  GD --> PDF["Synthetic PDFs"]
  GD --> TXT["Synthetic TXT"]
  GD --> MAN["documents_manifest.json"]

  PDF --> OCR["run_ocr.py<br/>PyMuPDF"] --> EXT["Extracted JSON"]
  EXT --> EMB["run_embeddings.py<br/>LangChain Splitter + SentenceTransformers"] --> CH["ChromaDB"]

  P --> GGA["generate_graph_artifacts.py<br/>Python parsing/rules"]
  GGA --> MAN
  GGA --> GS["graph_schema.json"]

  MAN --> POP["populate_graph.py<br/>Neo4j Python Driver"] --> NEO["Neo4j"]
```

#### Preprocessing Step-by-Step

1. **Prompt templates (`backend/preprocessing/prompts/*.txt`)** define synthetic document scenarios and metadata hints.
2. **`generate_documents.py`** uses OpenAI to generate formal legal text, writes:
   - synthetic PDFs to `backend/data/pdfs/`
   - text copies to `backend/data/documents/`
   - metadata manifest entries in `backend/data/artifacts/documents_manifest.json`
3. **`run_ocr.py`** extracts text from PDFs using PyMuPDF into structured JSON files in `backend/data/extracted/`.
4. **`run_embeddings.py`** chunks extracted text and embeds chunks using `sentence-transformers`; vectors are upserted into **ChromaDB**.
5. **`generate_graph_artifacts.py`** derives metadata and graph rules, generating:
   - `data/artifacts/documents_manifest.json`
   - `data/artifacts/graph_schema.json`
6. **`populate_graph.py`** reads manifest entries, infers entities/relationships, and upserts nodes/edges into **Neo4j**.
7. At the end of preprocessing, runtime stores are ready:
   - **ChromaDB** for RAG retrieval
   - **Neo4j** for graph queries
   - **Manifest/Text files** for document APIs and filtering

---

### 2) Runtime Pipeline

```mermaid
flowchart LR
  subgraph CORE["Core Tech + Data"]
    CH["ChromaDB<br/>Vector Store"]
    NEO["Neo4j<br/>Graph Database"]
    MAN["documents_manifest.json<br/>Metadata Source"]
    SM["SentenceTransformer<br/>MiniLM Embeddings"]
    OA["OpenAI API<br/>gpt-4o-mini"]
  end

  subgraph API["FastAPI Runtime"]
    CHAT["/api/chat"]
    DOC["/api/documents"]
    GRAPH["/api/graph + /api/graph/subgraph"]

    QEMB["Embed question with SentenceTransformer"]
    RET["Retrieve relevant chunks from ChromaDB"]
    FILT["Apply metadata/date filters and build sources"]
    LLM["Single LLM call to OpenAI chat model"]
    RESP["Build chat response<br/>answer + sources + uncertainty<br/>fallback extractive summary if LLM fails"]

    DRESP["List/filter/detail document responses"]

    GSEED["Infer graph query strategy<br/>person/property/document/relationship"]
    GFETCH["Fetch subgraph from Neo4j"]
    GRESP["Format graph response<br/>nodes + edges + meta"]
  end

  subgraph UI["Streamlit UI"]
    STC["Chat Page"]
    STD["Documents Page"]
    STG["Graph + Persons Pages"]
  end

  SM --> QEMB
  CH --> RET
  MAN --> FILT
  OA --> LLM
  MAN --> DRESP
  NEO --> GFETCH

  CHAT --> QEMB --> RET --> FILT --> LLM --> RESP --> STC
  DOC --> DRESP --> STD
  GRAPH --> GSEED --> GFETCH --> GRESP --> STG
```

#### Runtime Step-by-Step

1. **Streamlit UI** sends HTTP requests to FastAPI endpoints.
2. **Documents flow (`/api/documents`)** reads manifest/text data and returns list/detail payloads.
3. **Chat flow (`/api/chat`)**:
   - embeds user query with SentenceTransformer
   - retrieves nearest chunks from ChromaDB
   - applies request filters (document type/id/person/date) and source grouping
   - makes one OpenAI chat call to generate the final answer
   - returns answer + sources + uncertainty flag (or fallback summary)
4. **Graph flow (`/api/graph`, `/api/graph/subgraph`)**:
   - infers the best query strategy from user query terms
   - fetches matching nodes/edges from Neo4j
   - formats response payload (`nodes`, `edges`, `meta`) for visualization
5. **Streamlit rendering**:
   - Chat page shows answer, timeline hints, and sources
   - Documents page provides browse/filter/detail UX
   - Graph/Persons pages render graph and relationship views

## Core Tech Stack

- **Frontend:** Streamlit, streamlit-agraph, httpx
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **LLM:** OpenAI API (`gpt-4o-mini` by default)
- **Embeddings/RAG:** sentence-transformers, LangChain text splitters, ChromaDB
- **Graph:** Neo4j Python driver + Neo4j database
- **Document processing:** PyMuPDF, fpdf2

## Running the App

### With Makefile

```bash
make install
make backend
make ui
```

Or run both backend and UI together:

```bash
make dev
```

### If `make` is not installed

```bash
poetry install
poetry run uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
BACKEND_API_URL=http://localhost:8000 poetry run streamlit run streamlit_app/app.py --server.port 8501
```

## Useful Pipeline Commands

```bash
make graph-artifacts   # regenerate documents_manifest.json and graph_schema.json
make ocr               # extract PDF text to JSON
make embeddings        # rebuild Chroma vectors
make preprocess        # graph-artifacts + ocr + embeddings
make populate-graph    # upsert manifest-derived graph into Neo4j
```
