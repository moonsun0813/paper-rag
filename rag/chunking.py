"""讀取文件（PDF / Markdown / 純文字）、清理、切段。

每一段都帶出處：PDF 記頁碼，文字檔記「檔名＋段落序號」。
段落不跨頁（PDF）也不跨檔案（文字檔），所以出處永遠是單一位置。
"""
from __future__ import annotations

import re
from pathlib import Path

# 頁尾的頁碼：阿拉伯數字（1, 23）或小寫羅馬數字（iii, vii）
_PAGE_NO_TAIL = re.compile(r"\s+(?:\d{1,3}|[ivxlc]{1,6})$")


def load_pdf(path: str | Path) -> list[tuple[int, str]]:
    """回傳 [(頁碼, 該頁文字), ...]，頁碼從 1 開始。"""
    import pymupdf  # 延遲匯入：只處理 .md/.txt 時不需要安裝 PyMuPDF

    with pymupdf.open(str(path)) as doc:
        return [(i + 1, page.get_text()) for i, page in enumerate(doc)]


def clean(text: str, strip_page_no: bool = False) -> str:
    """把換行與連續空白壓成單一空白；PDF 頁面另外移除頁尾的頁碼。"""
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")  # PDF 連字
    return _PAGE_NO_TAIL.sub("", text) if strip_page_no else text


def chunk_text(text: str, size: int = 400, overlap: int = 50) -> list[str]:
    """以字元數切段，相鄰兩段重疊 overlap 個字元。"""
    if not 0 <= overlap < size:
        raise ValueError("需要 0 <= overlap < size")
    chunks, start, step = [], 0, size - overlap
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


def _pdf_chunks(path: Path, size: int, overlap: int) -> list[dict]:
    out = []
    for page_no, raw in load_pdf(path):
        for piece in chunk_text(clean(raw, strip_page_no=True), size, overlap):
            out.append({"source": path.name, "page": page_no, "text": piece})
    return out


def _split_sections(raw: str) -> list[tuple[str, str]]:
    """依 Markdown 標題切成 [(標題, 內文), ...]；沒有標題的文字檔整份算一節。"""
    sections, title, buf = [], "", []
    for line in raw.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((title, "\n".join(buf)))
            title, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((title, "\n".join(buf)))
    return sections


def _text_chunks(path: Path, size: int, overlap: int) -> list[dict]:
    """Markdown / 純文字：每個標題底下的內容分別切段，段落不跨節。
    段落開頭加上「標題：」，讓檢索看得到這段在講哪個主題；出處記檔名＋小節標題。"""
    out = []
    for title, body in _split_sections(path.read_text(encoding="utf-8")):
        text = clean(f"{title}：{body}" if title else body)
        for piece in chunk_text(text, size, overlap):
            out.append({"source": path.name, "page": None, "section": title or None,
                        "text": piece})
    return out


def build_chunks(paths, size: int = 400, overlap: int = 50) -> list[dict]:
    """把一個或多個檔案切段。支援 .pdf、.md、.txt；也可以傳入資料夾。"""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in {".pdf", ".md", ".txt"})
        else:
            files.append(p)

    out: list[dict] = []
    for f in files:
        if f.suffix.lower() == ".pdf":
            out += _pdf_chunks(f, size, overlap)
        elif f.suffix.lower() in {".md", ".txt"}:
            out += _text_chunks(f, size, overlap)
        else:
            raise ValueError(f"不支援的檔案類型：{f}")
    for i, c in enumerate(out):
        c["id"] = i
    return out


def cite(chunk: dict) -> str:
    """出處的顯示文字，例如「thesis.pdf 第 31 頁」或「spc_rules.md › 規則 2」。"""
    if chunk.get("page") is not None:
        return f"{chunk['source']} 第 {chunk['page']} 頁"
    if chunk.get("section"):
        return f"{chunk['source']} › {chunk['section']}"
    return chunk["source"]
