## Plan: Estate Document Chat — RAG Application with Knowledge Graph

### TL;DR

Build a **Python (FastAPI) + React** web application that lets estate planners ask natural language questions about a fictional family's legal documents (deeds, power of attorney, donations). Documents are pre-processed via OCR, chunked, embedded, and stored in ChromaDB for RAG-based retrieval. An OpenAI LLM answers questions using retrieved context. A Neo4j knowledge graph visualizes family/entity relationships. Pydantic models validate all LLM outputs. Everything runs inside a **devcontainer** for zero local setup.

The ~20 synthetic documents are generated once as PDFs, OCR'd in a preprocessing step, and the extracted text is persisted — so the app starts instantly without re-running OCR.

---

### Architecture Overview (how the pieces fit together)

```
┌─────────────────────────────────────────────────────────────┐
│                    DEVCONTAINER                             │
│                                                             │
│  ┌──────────┐   ┌────────────┐   ┌──────────────────────┐  │
│  │ React UI │◄─►│  FastAPI   │◄─►│  OpenAI GPT-4o-mini  │  │
│  │ (Chat +  │   │  Backend   │   └──────────────────────┘  │
│  │  Graph)  │   │            │                              │
│  └──────────┘   │  Pydantic  │   ┌──────────────────────┐  │
│                 │  Validation│◄─►│  ChromaDB (vectors)   │  │
│                 │            │   └──────────────────────┘  │
│                 │            │                              │
│                 │            │◄─►┌──────────────────────┐  │
│                 └────────────┘   │  Neo4j (graph DB)     │  │
│                                  └──────────────────────┘  │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  PREPROCESSING (run once)                           │   │
│  │  FPDF2 → Generate PDFs                              │   │
│  │  PyMuPDF + Tesseract → Extract text (OCR)           │   │
│  │  LangChain Splitter → Chunk text                    │   │
│  │  sentence-transformers → Embed & store in Chroma    │   │
│  │  Neo4j loader → Populate knowledge graph            │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

### Steps

#### Phase 0: Prerequisites — Installing Docker on Windows (~30min, one-time)

> **Why Docker?** Docker lets you run your entire application (Python, Node.js, Tesseract, Neo4j) in isolated containers. You don't need to install any of these on Windows directly. The devcontainer takes care of everything.

##### Step 0a: Enable WSL2 (Windows Subsystem for Linux)

Docker Desktop on Windows **requires WSL2** as its backend. WSL2 runs a real Linux kernel inside Windows — Docker uses this to run Linux containers.

1. Open **PowerShell as Administrator** and run:
   ```powershell
   wsl --install
   ```
   This installs WSL2 + Ubuntu. **Restart your PC** when prompted.

2. After reboot, Ubuntu will open and ask you to create a Linux username/password. Pick anything — you rarely use this directly.

3. Verify it works:
   ```powershell
   wsl --version
   ```
   You should see `WSL version: 2.x.x`.

> **Explanation for junior**: WSL2 = "a lightweight Linux running inside Windows." Docker needs Linux to work. WSL2 provides that Linux layer without you needing to dual-boot or use a full VM. Your files stay on Windows; Docker just uses WSL2's Linux kernel to run containers.

##### Step 0b: Install Docker Desktop

1. Download **Docker Desktop for Windows** from https://www.docker.com/products/docker-desktop/
2. Run the installer. Make sure **"Use WSL 2 instead of Hyper-V"** is checked (it should be by default).
3. After install, **restart your PC** (again).
4. Open Docker Desktop. It will start the Docker engine.
5. Verify in PowerShell:
   ```powershell
   docker --version
   # → Docker version 27.x.x
   
   docker run hello-world
   # → "Hello from Docker!" = it works!
   ```

6. **Docker Desktop settings** (recommended):
   - Settings → Resources → WSL Integration → Enable for your Ubuntu distro
   - Settings → Resources → Memory: set to at least **6 GB** (Neo4j + Python + Node need this)

> **Explanation for junior**: Docker Desktop is a GUI app that manages the Docker engine on Windows. It sits in your system tray. When it's running, you can use `docker` commands in any terminal. It's free for personal/educational use.

##### Step 0c: Install VS Code Extension

1. Open VS Code
2. Install the **"Dev Containers"** extension (by Microsoft) — extension ID: `ms-vscode-remote.remote-containers`
3. That's it. VS Code will now detect `.devcontainer/` folders and offer to open projects inside containers.

---

#### Phase 0: Project Scaffolding & DevContainer (~2h)

> **Why?** A devcontainer means anyone (including the evaluator) can clone your repo, open it in VS Code, and everything "just works." No "it works on my machine" problems.

##### Step 1: Create the project folder structure

```
estate-planner-chat/
├── .devcontainer/
│   ├── devcontainer.json          # VS Code: "use docker-compose, attach to app"
│   └── docker-compose.yml         # Orchestrates all services together
├── backend/
│   ├── Dockerfile                 # Python 3.11 + Tesseract + Poetry
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                # FastAPI entrypoint
│   │   ├── config.py              # Settings (env vars, paths)
│   │   ├── models/                # Pydantic data catalog
│   │   │   ├── __init__.py
│   │   │   ├── documents.py       # Document schemas
│   │   │   ├── entities.py        # Person, Property, etc.
│   │   │   └── chat.py            # Chat request/response models
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── ocr_service.py     # OCR text extraction
│   │   │   ├── chunk_service.py   # Document chunking
│   │   │   ├── embed_service.py   # Embedding + ChromaDB
│   │   │   ├── llm_service.py     # OpenAI LLM calls
│   │   │   ├── rag_service.py     # RAG orchestration
│   │   │   └── graph_service.py   # Neo4j interactions
│   │   └── routers/
│   │       ├── __init__.py
│   │       ├── chat.py            # /api/chat endpoint
│   │       ├── documents.py       # /api/documents endpoint
│   │       └── graph.py           # /api/graph endpoint
│   ├── preprocessing/
│   │   ├── generate_documents.py  # Creates synthetic PDFs
│   │   ├── run_ocr.py             # Extracts text from PDFs
│   │   ├── run_embeddings.py      # Chunks + embeds + stores
│   │   └── populate_graph.py      # Loads entities into Neo4j
│   └── data/
│       ├── pdfs/                  # Generated PDF files
│       ├── extracted/             # OCR output (JSON files)
│       └── chroma_db/             # Persisted vector store
├── frontend/
│   ├── Dockerfile                 # Node 20 + React app
│   ├── src/
│   │   ├── components/
│   │   │   ├── ChatWindow.jsx     # Main chat interface
│   │   │   ├── MessageBubble.jsx  # Individual messages
│   │   │   ├── GraphView.jsx      # Neo4j visualization
│   │   │   ├── DocumentList.jsx   # Sidebar with documents
│   │   │   └── Layout.jsx         # App shell / layout
│   │   ├── services/
│   │   │   └── api.js             # Axios calls to backend
│   │   ├── App.jsx
│   │   └── index.jsx
│   └── package.json
├── pyproject.toml                 # Poetry dependency & tool config
├── poetry.lock                    # Pinned dependency versions
├── .env                           # OPENAI_API_KEY (not committed to git)
├── .gitignore
└── README.md
```

##### Step 2: Create `backend/Dockerfile`

This Dockerfile builds the Python environment with system-level tools (Tesseract for OCR) and Poetry for package management.

```dockerfile
# ---- Base image: Python 3.11 (slim = small, ~150MB vs ~900MB for full) ----
FROM python:3.11-slim

# ---- System dependencies ----
# These can't be installed via pip — they need apt (Linux package manager)
#   tesseract-ocr      = the OCR engine binary
#   tesseract-ocr-eng  = English language data for Tesseract
#   curl                = needed to download Node.js installer
#   poppler-utils       = PDF rendering tools (used by some PDF libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    poppler-utils \
    curl \
    && rm -rf /var/lib/apt/lists/*
#   ↑ Clean up apt cache to keep the image small

# ---- Install Node.js 20 (for running the React frontend in the same container) ----
RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

# ---- Install Poetry (Python package manager) ----
ENV POETRY_VERSION=1.8.3
RUN pip install "poetry==$POETRY_VERSION"

# Don't create a virtualenv inside Docker
# The container IS the isolated environment already
ENV POETRY_VIRTUALENVS_CREATE=false

# ---- Set working directory ----
WORKDIR /workspace

# ---- Install Python dependencies (cached layer) ----
# Copy ONLY dependency files first. If your code changes but deps don't,
# Docker reuses this cached layer → rebuilds take seconds, not minutes.
COPY pyproject.toml poetry.lock ./
RUN poetry install --no-interaction --no-ansi --no-root

# ---- Copy the rest of the app ----
COPY . .

# ---- Default command (overridden by devcontainer) ----
CMD ["sleep", "infinity"]
```

> **Key Docker concept — layer caching**: Docker builds images in layers. Each line in the Dockerfile is a layer. If a layer hasn't changed, Docker reuses it from cache. That's why we copy `pyproject.toml` before the code — dependencies change rarely, code changes constantly. This makes rebuilds fast.

##### Step 3: Create `frontend/Dockerfile`

```dockerfile
FROM node:20-slim

WORKDIR /workspace/frontend

# ---- Install dependencies first (cached layer, same trick as backend) ----
COPY package.json package-lock.json ./
RUN npm ci
#   ↑ "npm ci" = clean install from lockfile. Stricter than "npm install".
#     Guarantees reproducible builds (everyone gets identical versions).

# ---- Copy the rest of the frontend code ----
COPY . .

EXPOSE 5173

# --host 0.0.0.0 = listen on all interfaces (not just container's localhost)
# Without this, Vite only listens inside the container = unreachable from browser
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0"]
```

##### Step 4: Create `.devcontainer/docker-compose.yml`

Docker-compose **orchestrates multiple containers** so they work together automatically. This is the central piece that ties backend, frontend, and Neo4j together.

```yaml
version: "3.8"

services:
  # ===============================================================
  # APP — The main development container (Python + Node + Tesseract)
  # ===============================================================
  # This is where VS Code opens. You get a terminal here.
  app:
    build:
      context: ..                    # Build from project root (needs pyproject.toml)
      dockerfile: backend/Dockerfile
    volumes:
      # Mount your project folder into the container.
      # When you edit a file in VS Code, it's INSTANTLY reflected inside.
      # ":cached" = performance optimization for Windows/Mac.
      - ..:/workspace:cached
    ports:
      - "8000:8000"                  # FastAPI → http://localhost:8000
    environment:
      # These env vars are available inside the container.
      # ${OPENAI_API_KEY} reads from your .env file (see "env_file" below).
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      #
      # DOCKER DNS: "neo4j" here is NOT a URL — it's the service name below.
      # Docker-compose creates a private network and registers each service
      # name as a hostname. So "neo4j" resolves to the Neo4j container's IP.
      # This ONLY works between containers. From your browser, use "localhost".
      - NEO4J_URI=bolt://neo4j:7687
      - NEO4J_USER=neo4j
      - NEO4J_PASSWORD=estate-planner-dev
      - CHROMA_DB_PATH=/workspace/backend/data/chroma_db
    env_file:
      - ../.env                      # Load OPENAI_API_KEY from .env file
    depends_on:
      # Don't start the app until Neo4j is healthy (accepting connections).
      # Without this, your app might crash on startup because Neo4j isn't ready.
      neo4j:
        condition: service_healthy
    # Keep container running so VS Code can attach to it.
    # You'll start uvicorn manually in the terminal.
    command: sleep infinity

  # ===============================================================
  # FRONTEND — React dev server
  # ===============================================================
  frontend:
    build:
      context: ../frontend
      dockerfile: Dockerfile
    volumes:
      # Mount frontend code for live editing
      - ../frontend:/workspace/frontend:cached
      # IMPORTANT: This anonymous volume prevents the host's node_modules
      # (which may be empty or have Windows binaries) from overwriting
      # the container's node_modules (which has Linux binaries).
      - /workspace/frontend/node_modules
    ports:
      - "5173:5173"                  # Vite → http://localhost:5173
    environment:
      - VITE_API_URL=http://localhost:8000

  # ===============================================================
  # NEO4J — Knowledge graph database
  # ===============================================================
  # This runs the official Neo4j Community Edition image.
  # You don't build this — Docker downloads it automatically.
  neo4j:
    image: neo4j:5-community         # Pre-built image from Docker Hub
    ports:
      - "7474:7474"                  # Neo4j Browser UI → http://localhost:7474
      - "7687:7687"                  # Bolt protocol (Python driver uses this)
    environment:
      - NEO4J_AUTH=neo4j/estate-planner-dev   # username/password
      - NEO4J_PLUGINS=["apoc"]               # Useful graph utility functions
    volumes:
      # Named volume = data survives container restarts and rebuilds.
      # Without this, your graph data would be lost every time you rebuild.
      - neo4j_data:/data
    healthcheck:
      # Docker runs this command every 10 seconds to check if Neo4j is ready.
      # The "app" service waits for this to succeed before starting.
      test: ["CMD", "cypher-shell", "-u", "neo4j", "-p", "estate-planner-dev", "RETURN 1"]
      interval: 10s
      timeout: 5s
      retries: 5

# Named volumes persist data across container rebuilds
volumes:
  neo4j_data:
```

> **Docker DNS explained (the key concept)**:
>
> When docker-compose starts, it automatically creates a **private network** and registers each service name as a hostname:
>
> ```
> ┌─── docker-compose private network ────────────────────────────┐
> │                                                               │
> │   hostname "app"  ──→  Backend container (IP: 172.18.0.2)    │
> │   hostname "frontend" → Frontend container (IP: 172.18.0.3)  │
> │   hostname "neo4j" ──→ Neo4j container (IP: 172.18.0.4)      │
> │                                                               │
> └───────────────────────────────────────────────────────────────┘
> ```
>
> **Inside containers** → use service names: `bolt://neo4j:7687`
> **From your browser** → use `localhost` + exposed ports: `http://localhost:7474`
>
> Think of it like this: containers are houses on a private street. Each house has a name on the mailbox (service name). They can find each other by name. But from outside the street (your browser), you use the street address (localhost) + house number (port).

##### Step 5: Create `.devcontainer/devcontainer.json`

This file tells VS Code: "use docker-compose, attach to the `app` service, and install these extensions."

```jsonc
{
  "name": "Estate Planner Chat",
  
  // Use docker-compose (not a single Dockerfile)
  "dockerComposeFile": "docker-compose.yml",
  
  // VS Code attaches to this service (you get a terminal here)
  "service": "app",
  
  // Working directory inside the container
  "workspaceFolder": "/workspace",

  // Run after the container is created (first time only)
  // Installs Python deps + Node deps
  "postCreateCommand": "poetry install && cd frontend && npm install",

  // Ports forwarded from container to your Windows machine
  // This is why http://localhost:8000 works in your browser
  "forwardPorts": [8000, 5173, 7474, 7687],
  
  // VS Code extensions installed INSIDE the container
  "customizations": {
    "vscode": {
      "extensions": [
        "ms-python.python",           // Python language support
        "ms-python.vscode-pylance",    // Python type checking
        "charliermarsh.ruff",          // Linter + formatter
        "dbaeumer.vscode-eslint",      // JavaScript linting
        "esbenp.prettier-vscode"       // JavaScript formatting
      ],
      "settings": {
        "python.defaultInterpreterPath": "/usr/local/bin/python",
        "[python]": {
          "editor.defaultFormatter": "charliermarsh.ruff",
          "editor.formatOnSave": true
        },
        "[javascript][javascriptreact]": {
          "editor.defaultFormatter": "esbenp.prettier-vscode",
          "editor.formatOnSave": true
        }
      }
    }
  }
}
```

##### Step 6: Create `pyproject.toml`

```toml
[tool.poetry]
name = "estate-planner-chat"
version = "0.1.0"
description = "RAG-powered document chat for estate planners"
authors = ["Your Name <you@example.com>"]
readme = "README.md"
packages = [{include = "app", from = "backend"}]

[tool.poetry.dependencies]
python = "^3.11"
fastapi = "^0.115.0"           # web framework
uvicorn = {extras = ["standard"], version = "^0.30.0"}
openai = "^1.50.0"             # LLM calls + embeddings
chromadb = "^0.5.0"            # vector store
langchain-text-splitters = "^0.2.0"  # chunking
PyMuPDF = "^1.24.0"            # PDF text extraction
pytesseract = "^0.3.10"        # OCR fallback
fpdf2 = "^2.8.0"               # synthetic PDF generation
neo4j = "^5.20.0"              # knowledge graph driver
pydantic-settings = "^2.4.0"   # config management
python-dotenv = "^1.0.0"       # env vars
httpx = "^0.27.0"              # async HTTP client

[tool.poetry.group.dev.dependencies]
pytest = "^8.0.0"
pytest-asyncio = "^0.24.0"
ruff = "^0.6.0"                # linter + formatter
pre-commit = "^3.8.0"

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "N", "UP", "B"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"

[build-system]
requires = ["poetry-core"]
build-backend = "poetry.core.masonry.api"
```

##### Step 7: Create `.env` and `.gitignore`

**.env** (in project root — NOT committed to git):
```
OPENAI_API_KEY=sk-your-key-here
```

**.gitignore**:
```
.env
__pycache__/
*.pyc
node_modules/
backend/data/chroma_db/
backend/data/pdfs/
backend/data/extracted/
.ruff_cache/
```

##### How it all works together (the full flow)

```
YOU: Open project in VS Code
 │
 ├─ VS Code sees .devcontainer/devcontainer.json
 │   → Prompt: "Reopen in Container?" → Click "Yes"
 │
 ├─ VS Code runs: docker-compose -f .devcontainer/docker-compose.yml up
 │   ├─ Builds backend/Dockerfile → "app" container
 │   │   (Python 3.11 + Node 20 + Tesseract + Poetry)
 │   ├─ Builds frontend/Dockerfile → "frontend" container
 │   │   (Node 20 + React app)
 │   ├─ Pulls neo4j:5-community → "neo4j" container
 │   │   (Downloaded from Docker Hub, ~500MB, one-time)
 │   └─ Creates private network, registers DNS:
 │       app ──→ 172.18.0.2
 │       frontend ──→ 172.18.0.3
 │       neo4j ──→ 172.18.0.4
 │
 ├─ Waits for Neo4j healthcheck to pass (~15 seconds)
 │
 ├─ Runs postCreateCommand:
 │   poetry install        → installs all Python packages
 │   cd frontend && npm install → installs all Node packages
 │
 ├─ VS Code attaches to "app" container
 │   → You get a Linux terminal inside the container
 │   → All VS Code extensions are loaded
 │
 └─ READY! Open your browser:
     http://localhost:8000  → FastAPI (after you start uvicorn)
     http://localhost:5173  → React (auto-started by frontend container)
     http://localhost:7474  → Neo4j Browser (auto-started)
```

When you **close VS Code** or click "Reopen Locally":
```
VS Code runs: docker-compose down
 ├─ Stops app container
 ├─ Stops frontend container
 ├─ Stops neo4j container
 └─ Neo4j data is PRESERVED in the named volume (neo4j_data)
     → Next time you open, your graph is still there
```

> **Explanation for junior**: A devcontainer is a VS Code feature that runs your entire development environment inside Docker. When someone opens your repo, VS Code sees `.devcontainer/devcontainer.json` and offers to reopen inside the container. All dependencies are pre-installed. This is how real production teams work. You never need to run `docker build` or `docker-compose up` manually — VS Code does it all.
>
> **Why Poetry?** Poetry manages your Python dependencies via `pyproject.toml` (what you need) and `poetry.lock` (exact pinned versions). This is the modern Python standard — it replaces the old `requirements.txt` approach. The lockfile guarantees everyone gets identical dependency versions. Key commands: `poetry add <pkg>` to add a dependency, `poetry install` to install everything, `poetry run <cmd>` to run within the virtual environment.

---

#### Phase 1: The Family & Synthetic Documents (~3h)

> **Why?** You need realistic test data. By generating it programmatically, you can regenerate it anytime and the evaluator can see exactly how it was made.

4. **Design the fictional family** (the "Janssen family"). This is the data foundation for everything. Suggested structure:

   | Person | Role | Notes |
   |---|---|---|
   | Hendrik Janssen (78) | Patriarch | Grants power of attorney |
   | Maria Janssen-De Vos (75) | Matriarch | Co-owner of properties |
   | Thomas Janssen (52) | Son | Receives donation, buys property |
   | Sarah Janssen-Peeters (49) | Daughter-in-law | Co-buyer of property |
   | Emma Janssen (48) | Daughter | Receives donation, attorney-in-fact |
   | Lucas Vermeer (50) | Son-in-law (Emma's husband) | Co-receiver of donation |
   | Sophie Janssen (25) | Granddaughter (Thomas's) | Receives small donation |

5. **Design ~18 documents** across the family:
   - **Purchase contracts (koopaktes)** ×4 — e.g., Hendrik buying a house in 1985, Thomas buying an apartment in 2015, etc.
   - **Sale contracts (verkoopaktes)** ×3 — e.g., Hendrik selling a property in 2020
   - **Donation deeds (schenkingsaktes)** ×5 — monetary gifts from parents to children/grandchildren
   - **Powers of attorney (zorgvolmachten)** ×3 — Hendrik granting power to Emma, Maria granting power to Thomas, etc.
   - **Wills / testamentary dispositions** ×2 — estate planning documents
   - **Notarial certificate of inheritance** ×1 — after death of a family member

6. **Write the PDF generator** in `preprocessing/generate_documents.py`:
   - One function per document type (e.g., `generate_purchase_contract(buyer, seller, property, price, date, notary)`)
   - Use FPDF2 to create realistic-looking documents with headers, articles/sections, legal boilerplate
   - Store a **metadata manifest** (`documents_manifest.json`) that records all ground truth data — this is used later to populate Neo4j and to validate outputs

> **Explanation for junior**: The manifest is your "source of truth." Since you're generating the documents, you know exactly what's in them. This lets you later verify that the LLM extracts the correct answers. It also feeds directly into the knowledge graph.

---

#### Phase 2: OCR Preprocessing Pipeline (~2h)

> **Why this is its own phase**: The task requires OCR. We want to run it **once** and save the results, not every time the app starts. This is realistic — in production, you'd have an ingestion pipeline.

7. **Build `preprocessing/run_ocr.py`** that:
   - Scans the `data/pdfs/` directory for all PDF files
   - For each PDF:
     - First tries **PyMuPDF** (`fitz`) to extract embedded text (fast, works for digital PDFs)
     - If text extraction yields little/no text, falls back to **Tesseract** via `pytesseract` (for scanned documents)
   - Saves the output as structured JSON in `data/extracted/`:
     ```json
     {
       "document_id": "purchase_001",
       "filename": "koopakte_hendrik_1985.pdf",
       "document_type": "purchase_contract",
       "pages": [
         {"page_number": 1, "text": "...extracted text..."}
       ],
       "full_text": "...concatenated...",
       "extraction_method": "pymupdf",
       "extracted_at": "2026-03-16T10:00:00"
     }
     ```
   - Validates the output using a **Pydantic model** (`ExtractedDocument`)

8. **Make it idempotent**: if `data/extracted/purchase_001.json` already exists and the source PDF hasn't changed, skip it. This way the script only processes new/changed documents.

> **Explanation for junior**: "Idempotent" means running the script 10 times gives the same result as running it once. It doesn't redo work unnecessarily. This is a quality signal evaluators look for.

---

#### Phase 3: Pydantic Data Catalog (~2h)

> **Why Pydantic?** It serves three purposes: (1) validates data flowing through your app, (2) acts as living documentation of your data model, (3) validates structured LLM outputs so you catch hallucinations.

9. **Define the core models** in `backend/app/models/`:

   - **`documents.py`** — document schemas:
     - `ExtractedDocument` — OCR output structure
     - `DocumentChunk` — a chunk with text, metadata, embedding ID
     - `DocumentMetadata` — type, date, parties involved

   - **`entities.py`** — real-world entity schemas:
     - `Person` — name, birth_date, role_in_family
     - `Property` — address, type, cadastral_reference
     - `Transaction` — type (sale/purchase/donation), amount, date, parties
     - `PowerOfAttorney` — grantor, attorney, rights, conditions, expiry

   - **`chat.py`** — API schemas:
     - `ChatRequest` — question text, optional filters (doc type, person)
     - `ChatResponse` — answer text, source documents cited, confidence
     - `StructuredAnswer` — validated extraction (e.g., when asking "who sold what for how much", the LLM returns JSON that gets validated against a Pydantic model)

10. **Use Pydantic for LLM output validation**: When the LLM extracts structured info (e.g., "the seller is X, the price is Y"), parse its JSON output into a Pydantic model. If it fails validation (e.g., price is negative, date is in the future), you catch it and can re-prompt or flag uncertainty.

> **Explanation for junior**: Think of Pydantic models as "contracts." They say: "this is the shape of the data I expect." If the LLM returns something that doesn't match the contract, Pydantic raises an error immediately instead of letting bad data flow silently through your app. This is how you build reliable AI applications.

---

#### Phase 4: Embedding & RAG Pipeline (~3h)

> **Why RAG?** LLMs have limited context windows and no direct access to your documents. RAG = "find the most relevant document chunks first, then send only those to the LLM." This makes answers more accurate and cheaper (fewer tokens).

11. **Build `preprocessing/run_embeddings.py`**:
    - Load all extracted documents from `data/extracted/`
    - **Chunk** each document using LangChain's `RecursiveCharacterTextSplitter`:
      - `chunk_size=1000` characters (~150-200 words)
      - `chunk_overlap=200` characters (so no information is lost at boundaries)
    - **Embed** each chunk using `sentence-transformers` model `paraphrase-multilingual-MiniLM-L12-v2` (works well for multilingual, and you might sprinkle in Dutch legal terms)
    - **Store** in ChromaDB (`PersistentClient` pointing to `data/chroma_db/`)
    - Attach **metadata** to each chunk: `document_id`, `document_type`, `page_number`, `person_names_mentioned`

    This script runs once during preprocessing. ChromaDB persists to disk, so the app later just opens the existing collection.

12. **Build `services/rag_service.py`** (used at runtime):
    - `search(query: str, top_k: int = 5, filters: dict = None) → list[DocumentChunk]`
    - Embeds the user query using the same model
    - Queries ChromaDB for the top-k most similar chunks
    - Optionally filters by metadata (e.g., only search in donation deeds)
    - Returns chunks with their source document info

> **Explanation for junior**: Imagine you have 20 documents, each split into ~10 chunks = 200 chunks total. When a user asks "How much did Hendrik pay for the house in Bruges?", the embedding model converts this question to a vector (a list of numbers). ChromaDB finds the 5 chunks whose vectors are most similar to the question vector. Those 5 chunks likely contain the answer. We send those 5 chunks (not all 200) to the LLM, saving tokens and improving answer quality.

---

#### Phase 5: Knowledge Graph (~4h)

> **Why a knowledge graph?** Documents describe relationships: "Person A sold Property B to Person C." A graph database makes these relationships first-class citizens and allows visual exploration. This is a major bonus-point feature.

13. **Design the graph schema:**
    ```
    (Person)-[:OWNS]->(Property)
    (Person)-[:SOLD {price, date}]->(Property)
    (Person)-[:BOUGHT {price, date}]->(Property)
    (Person)-[:DONATED_TO {amount, date}]->(Person)
    (Person)-[:GRANTED_POWER_OF_ATTORNEY {rights, expiry}]->(Person)
    (Person)-[:MARRIED_TO]->(Person)
    (Person)-[:PARENT_OF]->(Person)
    (Document)-[:CONCERNS]->(Person)
    (Document)-[:CONCERNS]->(Property)
    ```

14. **Build `preprocessing/populate_graph.py`**:
    - Read the `documents_manifest.json` (the ground truth from document generation)
    - Create nodes for all Persons, Properties, and Documents
    - Create relationships based on the document data
    - Use Cypher `MERGE` statements (idempotent — safe to run multiple times)

15. **Build `services/graph_service.py`**:
    - `get_full_graph() → dict` — returns all nodes and edges for visualization
    - `get_person_subgraph(person_name) → dict` — returns the subgraph around one person
    - `query_relationships(person, relationship_type) → list` — e.g., "what does Hendrik own?"

16. **Build `routers/graph.py`**:
    - `GET /api/graph` — full graph data
    - `GET /api/graph/person/{name}` — subgraph for a person
    - Returns data in a format consumable by `react-force-graph`

> **Explanation for junior**: A knowledge graph is like a visual map of "who is connected to what." In a regular database, you'd need complex SQL joins to figure out that "Hendrik sold a house to Thomas, who later donated money to Sophie." In a graph database, you just traverse the edges. The visualization makes this intuitive for non-technical users like estate planners.

---

#### Phase 6: LLM Chat Service (~3h)

17. **Build `services/llm_service.py`**:
    - Thin wrapper around OpenAI API (`openai` Python library)
    - Defines the **system prompt** — this is critical. It should instruct the LLM to:
      - Only answer based on the provided document context
      - Cite which document(s) it used
      - Return structured JSON when asked for specific extractions
      - Say "I don't have enough information" rather than hallucinate
    - Function `chat(question: str, context_chunks: list[str], chat_history: list) → ChatResponse`
    - Uses **GPT-4o-mini** (fast, cheap, good enough for extraction tasks)

18. **Build `services/rag_service.py` — the orchestrator**:
    - This ties the RAG pipeline and LLM together:
      1. Receive user question
      2. Call `embed_service.search()` to find relevant chunks
      3. Build the prompt with the retrieved chunks as context
      4. Call `llm_service.chat()` with the augmented prompt
      5. Parse the response through Pydantic validation if structured output was requested
      6. Return the validated answer + source citations

19. **Build `routers/chat.py`**:
    - `POST /api/chat` — accepts `ChatRequest`, returns `ChatResponse`
    - Maintains chat history in-memory per session (simple dict, no database needed for a PoC)

> **Explanation for junior**: The "RAG orchestrator" is the brain of your application. It decides: "The user asked about Hendrik's property sales → search for relevant chunks → find 5 chunks about property sales involving Hendrik → send those to the LLM with the question → validate the answer → return it." Without RAG, the LLM would just have to guess from its training data and would hallucinate.

---

#### Phase 7: React Frontend (~5h)

20. **Set up React app** with Vite (faster than create-react-app):
    - Install `@chatscope/chat-ui-kit-react` for the chat interface
    - Install `react-force-graph-2d` for the knowledge graph visualization
    - Install `axios` for API calls

21. **Build the layout** — a two-panel design:
    - **Left sidebar**: List of documents in the system, family tree summary, filter controls
    - **Main area**: Tabbed view with "Chat" and "Knowledge Graph" tabs
    - Clean, professional theme (a simple CSS approach, or use a component library like Mantine or Chakra UI)

22. **Chat tab** (`ChatWindow.jsx`):
    - Chat input at the bottom
    - Message history with user/assistant bubbles
    - Source citations shown as clickable tags below each assistant message
    - Typing indicator while waiting for the API
    - Optional: quick-question buttons ("Who owns property X?", "Summarize Hendrik's donations")

23. **Graph tab** (`GraphView.jsx`):
    - Fetch graph data from `/api/graph`
    - Render with `react-force-graph-2d`
    - Color-code nodes by type (Person = blue, Property = green, Document = orange)
    - Click a node to see details or filter the chat to that entity
    - Basic legend

24. **Document list sidebar** (`DocumentList.jsx`):
    - Shows all ingested documents with type badges
    - Click to filter chat context to that document

---

#### Phase 8: Preprocessing Runner & Integration (~3h)

25. **Create a single preprocessing script** (`preprocessing/run_all.py`):
    ```
    Step 1: Generate synthetic PDFs  →  data/pdfs/
    Step 2: Run OCR extraction        →  data/extracted/
    Step 3: Chunk + embed + store     →  data/chroma_db/
    Step 4: Populate Neo4j graph      →  Neo4j database
    ```
    Each step checks if its output already exists (idempotent). Print clear progress messages.

26. **Add a `Makefile` or script commands** for convenience:
    - `make preprocess` — runs the full preprocessing pipeline
    - `make backend` — starts FastAPI with uvicorn
    - `make frontend` — starts React dev server
    - `make all` — preprocess then start both servers

27. **Write a solid `README.md`** covering:
    - Project overview and architecture diagram
    - How to open in devcontainer (one-click)
    - How to run preprocessing
    - How to start the application
    - Example questions to ask
    - Tech stack rationale

---

#### Phase 9: Polish & Testing (~3h)

28. **Add basic error handling** throughout:
    - FastAPI exception handlers for clean JSON error responses
    - Frontend error states (API down, empty responses)
    - Graceful handling of LLM timeouts

29. **Add a few unit tests** for critical paths:
    - Pydantic model validation works (valid + invalid data)
    - Chunking produces expected number of chunks
    - RAG service returns relevant results for known questions

30. **Manual end-to-end test** with sample questions:
    - "Who is Hendrik Janssen?"
    - "What properties does the Janssen family own?"
    - "How much did Thomas pay for his apartment?"
    - "Who has power of attorney over Hendrik?"
    - "Summarize all donations in the family"

---

### Time Budget Breakdown

| Phase | Description | Hours | Cumulative |
|-------|-------------|-------|------------|
| 0 | Project scaffolding & devcontainer | 2h | 2h |
| 1 | Family design & synthetic documents | 3h | 5h |
| 2 | OCR preprocessing pipeline | 2h | 7h |
| 3 | Pydantic data catalog | 2h | 9h |
| 4 | Embedding & RAG pipeline | 3h | 12h |
| 5 | Knowledge graph (Neo4j) | 4h | 16h |
| 6 | LLM chat service | 3h | 19h |
| 7 | React frontend | 5h | 24h |
| 8 | Integration & preprocessing runner | 3h | 27h |
| 9 | Polish, testing & README | 3h | 30h |

---

### Tech Stack Summary

| Component | Tool | Why this one? |
|---|---|---|
| Language | Python 3.11 | Required by task |
| Backend | FastAPI + Uvicorn | Auto-docs, Pydantic integration, async support |
| Frontend | React + Vite | Modern, fast builds, user preference |
| Chat UI | @chatscope/chat-ui-kit-react | Full chat component library, 15 min to working UI |
| Graph UI | react-force-graph-2d | Lightweight, interactive force-directed graph |
| LLM | OpenAI GPT-4o-mini | Best quality-per-hour for development |
| Embeddings | sentence-transformers (multilingual-MiniLM) | Open-source, local, multilingual support |
| Vector DB | ChromaDB | Zero infrastructure, pip install, persistent |
| OCR | PyMuPDF + Tesseract fallback | Fast for digital PDFs, robust for scanned |
| Graph DB | Neo4j Community (Docker) | The standard for knowledge graphs, free |
| PDF gen | FPDF2 | Lightweight, pure Python, Unicode support |
| Validation | Pydantic v2 | Data contracts for models and LLM output |
| Chunking | LangChain text splitters | Battle-tested, configurable |
| Pkg manager | Poetry | Modern Python standard, lockfile, dependency groups |
| DevContainer | Docker Compose | Reproducible environment, includes Neo4j |

---

### Verification

- **Preprocessing check**: Run `make preprocess`, verify `data/pdfs/` has ~18 PDFs, `data/extracted/` has matching JSONs, ChromaDB collection has chunks, Neo4j has nodes/edges
- **API check**: Hit `http://localhost:8000/docs` (FastAPI Swagger UI), test `/api/chat` with a sample question
- **Frontend check**: Open `http://localhost:5173`, ask a question in the chat, switch to graph view and see the family graph
- **Quality check**: Run `pytest` for unit tests, verify Pydantic validation catches malformed LLM outputs
- **Code quality**: Run `poetry run ruff check .` for linting, `poetry run ruff format .` for consistent formatting

### Decisions

- **OpenAI over Ollama**: saves ~3h setup, better quality; abstract behind interface for future swap
- **React over Angular**: user preference; same bonus potential if done well
- **ChromaDB over FAISS**: built-in persistence and metadata filtering, simpler API
- **DevContainer over local install**: evaluator can run it instantly, professional setup
- **English documents over Dutch**: easier to debug and present; can add Dutch terms later
- **FPDF2 over ReportLab**: simpler API, lighter dependency, sufficient for PoC
- **Poetry over requirements.txt**: modern standard, lockfile for reproducibility, dev dependency groups, tool config in one file
- **Single preprocessing script**: OCR runs once, not on every app start — as explicitly requested
