"""Assemble a self-contained Vercel bundle: code, the default index, results and ONNX models.

    python deploy/vercel/build.py <out_dir>
    cd <out_dir> && vercel deploy --prod

The models are vendored so a cold start never downloads anything. Only the default chunking's index
is included: with all four, the function sits at Vercel's size limit and some builds are rejected.
"""

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from fastembed import TextEmbedding  # noqa: E402
from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

from ragscope.config import settings  # noqa: E402

SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def vendor(cls, name: str, out: Path) -> None:
    src = Path(cls(name).model._model_dir)
    shutil.copytree(src, out / "models" / name.split("/")[-1], symlinks=False)


def main(out: Path) -> None:
    for d in ("ragscope", "data", "results", "models"):
        shutil.rmtree(out / d, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("app.py", "requirements.txt", "vercel.json"):
        shutil.copy2(HERE / f, out / f)
    shutil.copytree(ROOT / "ragscope", out / "ragscope", ignore=SKIP)
    shutil.copytree(ROOT / "data" / "index" / settings.chunking, out / "data" / "index" / settings.chunking)
    shutil.copytree(ROOT / "results", out / "results")
    vendor(TextEmbedding, settings.embedding_model, out)
    vendor(TextCrossEncoder, settings.reranker_model, out)
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"bundle: {out}  {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
