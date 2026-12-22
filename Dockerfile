# Filing Q&A service.
#   docker build -t filing-qa .
#   docker run -p 8000:8000 --env-file .env -v "$PWD/data:/app/data" filing-qa
# The FinanceBench PDFs and metadata must be under data/external/financebench (see README);
# indexes, the answer cache and traces are written under data/ as well.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    HF_HOME=/app/data/hf-cache
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY . .
RUN uv sync --frozen --no-dev

RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app/data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uv", "run", "--no-sync", "uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
