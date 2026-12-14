# Production image: API + web UI, with the embedding/reranker models and the
# prebuilt indexes baked in, so the container starts in seconds and never
# downloads anything at runtime.
FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/models \
    HF_HUB_DISABLE_TELEMETRY=1 \
    RAGSCOPE_DATA_DIR=/app/data \
    RAGSCOPE_RESULTS_DIR=/app/results \
    PORT=7860

WORKDIR /app

# dependencies first, for layer caching
COPY pyproject.toml README.md ./
COPY ragscope ./ragscope
RUN pip install .

# download the ONNX models at build time
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5'); TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY data/corpus ./data/corpus
COPY data/eval ./data/eval
COPY data/index ./data/index
COPY results ./results

RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/live')"

# exec form + sh -c so $PORT (set by Render/Railway/HF) is honoured.
# No --proxy-headers: trusting X-Forwarded-For from anyone would let clients spoof their IP.
# The app reads it itself, from the right, when RAGSCOPE_TRUSTED_PROXY_HOPS is set (see ops.py).
CMD ["sh", "-c", "exec uvicorn ragscope.api:app --host 0.0.0.0 --port ${PORT} --no-server-header"]
