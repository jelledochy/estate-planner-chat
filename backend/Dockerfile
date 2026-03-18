    # backend/Dockerfile

    FROM python:3.11-slim

    RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        tesseract-ocr \
        tesseract-ocr-eng \
        poppler-utils \
        curl \
        && rm -rf /var/lib/apt/lists/*

    RUN curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
        && apt-get install -y nodejs \
        && rm -rf /var/lib/apt/lists/*

    ENV POETRY_VERSION=1.8.3
    RUN pip install "poetry==$POETRY_VERSION"

    # Let Poetry create a virtual environment
    ENV POETRY_VIRTUALENVS_CREATE=true
    ENV POETRY_VIRTUALENVS_IN_PROJECT=true

    WORKDIR /workspace

    CMD ["sleep", "infinity"]