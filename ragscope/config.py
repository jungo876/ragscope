"""Settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("RAGSCOPE_DATA_DIR", str(ROOT / "data"))))

    # retrieval (defaults = the best configuration found by `ragscope eval-retrieval`)
    chunking: str = field(default_factory=lambda: _env("RAGSCOPE_CHUNKING", "parent"))
    retriever: str = field(default_factory=lambda: _env("RAGSCOPE_RETRIEVER", "hybrid_rerank"))
    top_k: int = field(default_factory=lambda: int(_env("RAGSCOPE_TOP_K", "5")))
    embedding_model: str = field(default_factory=lambda: _env("RAGSCOPE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: _env("RAGSCOPE_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))

    # folder with vendored ONNX models, one subfolder per model ("" = download via fastembed)
    models_dir: str = field(default_factory=lambda: _env("RAGSCOPE_MODELS_DIR", ""))

    # generation
    generation_model: str = field(default_factory=lambda: _env("RAGSCOPE_GENERATION_MODEL", "claude-opus-5-5"))
    generation_effort: str = field(default_factory=lambda: _env("RAGSCOPE_GENERATION_EFFORT", "low"))
    judge_model: str = field(default_factory=lambda: _env("RAGSCOPE_JUDGE_MODEL", "claude-opus-5-5"))
    judge_effort: str = field(default_factory=lambda: _env("RAGSCOPE_JUDGE_EFFORT", "medium"))

    # public-demo protection
    rate_limit_per_minute: int = field(default_factory=lambda: int(_env("RAGSCOPE_RATE_LIMIT_PER_MINUTE", "6")))
    daily_answer_cap: int = field(default_factory=lambda: int(_env("RAGSCOPE_DAILY_ANSWER_CAP", "300")))
    # every retrieving request (search or ask), per client: protects the CPU
    compute_rate_per_minute: int = field(default_factory=lambda: int(_env("RAGSCOPE_COMPUTE_RATE_PER_MINUTE", "30")))
    compute_burst: int = field(default_factory=lambda: int(_env("RAGSCOPE_COMPUTE_BURST", "10")))
    max_concurrent_retrievals: int = field(default_factory=lambda: int(_env("RAGSCOPE_MAX_CONCURRENT_RETRIEVALS", "4")))
    # number of reverse proxies in front of the app (0 = ignore X-Forwarded-For); see ops.py
    trusted_proxy_hops: int = field(default_factory=lambda: int(_env("RAGSCOPE_TRUSTED_PROXY_HOPS", "0")))
    metrics_token: str = field(default_factory=lambda: _env("RAGSCOPE_METRICS_TOKEN", ""))

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "corpus" / "fastapi_docs.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def golden_path(self) -> Path:
        return self.data_dir / "eval" / "golden.yaml"

    @property
    def results_dir(self) -> Path:
        return Path(_env("RAGSCOPE_RESULTS_DIR", str(ROOT / "results")))


settings = Settings()
