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
#
# NOTE: "poetry.lock*" uses a glob pattern — the asterisk makes the file
# OPTIONAL for COPY. On first clone, poetry.lock won't exist yet (Poetry
# generates it). Without the asterisk, docker build would fail with
# "COPY failed: file not found". With it, Docker silently skips the
# missing file, and "poetry lock" below generates it before install.
# Once generated, commit poetry.lock to git so subsequent builds use the
# cached dependency layer and everyone gets identical versions.
COPY pyproject.toml poetry.lock* ./
RUN poetry lock --no-interaction && poetry install --no-interaction --no-ansi --no-root

# ---- Copy the rest of the app ----
COPY . .

# ---- Default command (overridden by devcontainer) ----
CMD ["sleep", "infinity"]