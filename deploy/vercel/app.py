"""Vercel entry point: the same FastAPI app the Docker image runs."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("RAGSCOPE_DATA_DIR", str(HERE / "data"))
os.environ.setdefault("RAGSCOPE_RESULTS_DIR", str(HERE / "results"))
os.environ.setdefault("RAGSCOPE_MODELS_DIR", str(HERE / "models"))
os.environ.setdefault("FASTEMBED_CACHE_PATH", "/tmp/fastembed")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Vercel's edge overwrites X-Forwarded-For with the address it saw: exactly one trusted hop.
os.environ.setdefault("RAGSCOPE_TRUSTED_PROXY_HOPS", "1")

from ragscope.api import app  # noqa: E402

__all__ = ["app"]
