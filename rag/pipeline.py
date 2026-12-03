"""一行建好（或載入）索引：給 ask.py、評測、Streamlit 共用。"""
from __future__ import annotations

import hashlib
from pathlib import Path

from rag.chunking import build_chunks
from rag.index import EMBED_MODEL, build_index, load_embedder, load_index
from rag.retrieve import Retriever


def _fingerprint(files: list[Path], size: int, overlap: int) -> str:
    h = hashlib.sha256(f"{EMBED_MODEL}|{size}|{overlap}".encode())
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _list_files(source: str | Path) -> list[Path]:
    p = Path(source)
    if p.is_dir():
        return [f for f in p.iterdir() if f.suffix.lower() in {".pdf", ".md", ".txt"}]
    return [p]


def load_retriever(source: str | Path, index_root: str | Path = "index",
                   size: int = 400, overlap: int = 50, with_vectors: bool = True) -> Retriever:
    """source 是檔案或資料夾。索引不存在、或文件／設定改過時，自動重建。"""
    files = _list_files(source)
    if not files:
        raise FileNotFoundError(f"找不到文件：{source}")
    if not with_vectors:
        return Retriever(build_chunks(source, size, overlap))

    out = Path(index_root) / f"size{size}_overlap{overlap}"
    fp = _fingerprint(files, size, overlap)
    model = load_embedder()
    try:
        chunks, E, meta = load_index(out)
        if meta.get("fingerprint") != fp:
            raise FileNotFoundError("文件或設定已變更")
    except FileNotFoundError:
        chunks = build_chunks(source, size, overlap)
        E = build_index(chunks, out, model, meta={"fingerprint": fp, "size": size,
                                                   "overlap": overlap})
    return Retriever(chunks, E, model)
