"""向量化並把索引存檔（embeddings.npy + chunks.json + meta.json）。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=2)
def load_embedder(name: str = EMBED_MODEL):
    """載入向量化模型（第一次會從 Hugging Face 下載，約 470 MB）。"""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed(texts: list[str], model) -> np.ndarray:
    """回傳正規化（長度 1）的向量，形狀 (N, d)；之後內積 = 餘弦相似度。"""
    return model.encode(texts, normalize_embeddings=True, batch_size=32,
                        show_progress_bar=len(texts) > 64, convert_to_numpy=True)


def build_index(chunks: list[dict], out_dir: str | Path, model=None,
                meta: dict | None = None) -> np.ndarray:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = model or load_embedder()
    E = embed([c["text"] for c in chunks], model)
    np.save(out / "embeddings.npy", E)
    (out / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"embed_model": EMBED_MODEL, **(meta or {})},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    return E


def load_index(out_dir: str | Path) -> tuple[list[dict], np.ndarray, dict]:
    out = Path(out_dir)
    chunks = json.loads((out / "chunks.json").read_text(encoding="utf-8"))
    E = np.load(out / "embeddings.npy")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    return chunks, E, meta
