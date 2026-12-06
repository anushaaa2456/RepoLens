FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock* ./
RUN uv sync --no-dev --frozen || uv sync --no-dev

COPY app ./app
COPY evaluation ./evaluation

ENV ALLOW_LOCAL_PATHS=false
ENV DATABASE_URL=sqlite:////app/data/repolens.db
ENV CHROMA_PERSIST_DIR=/app/chroma_db
ENV REPOS_DIR=/app/data/repos

RUN mkdir -p /app/data/repos /app/chroma_db

EXPOSE 8000

CMD ["/app/.venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
