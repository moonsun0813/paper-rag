import pytest

from rag.chunking import build_chunks, chunk_text, clean, cite


def test_chunk_overlap():
    # 長度 10，size=4，overlap=1 → 步長 3 → 起點 0, 3, 6
    assert chunk_text("abcdefghij", size=4, overlap=1) == ["abcd", "defg", "ghij"]


def test_short_text_single_chunk():
    assert chunk_text("abc", size=4, overlap=1) == ["abc"]


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("abc", size=4, overlap=4)


def test_no_duplicate_tail():
    # 長度 11，size=4，overlap=1 → 起點 0, 3, 6, 9；最後一段 "jk" 長度不足 size，
    # 但它包含新的字元，所以要保留；之後不能再多出一段重複的尾巴。
    chunks = chunk_text("abcdefghijk", size=4, overlap=1)
    assert chunks == ["abcd", "defg", "ghij", "jk"]
    # 剛好切完時（長度 10）不應多一段只有重疊字元的 "j"
    assert chunk_text("abcdefghij", size=4, overlap=1)[-1] == "ghij"


def test_every_char_covered():
    text = "".join(chr(0x4E00 + i) for i in range(1000))
    chunks = chunk_text(text, size=37, overlap=5)
    # 重建：第一段完整，之後每段去掉前 overlap 個字
    rebuilt = chunks[0] + "".join(c[5:] for c in chunks[1:])
    assert rebuilt == text


def test_evidence_length_guarantee():
    """任何長度 <= overlap + 1 的子字串一定完整落在某一段裡（README 有推導）。"""
    text = "".join(chr(0x4E00 + i) for i in range(500))
    size, overlap = 40, 10
    chunks = chunk_text(text, size, overlap)
    L = overlap + 1
    for a in range(len(text) - L + 1):
        assert any(text[a:a + L] in c for c in chunks)


def test_clean_removes_page_number_and_ligatures():
    assert clean("the ﬁnal  error\n is small 23", strip_page_no=True) == "the final error is small"
    assert clean("Abstract text iv", strip_page_no=True) == "Abstract text"
    # 一般文字檔不刪結尾數字（例如「規則 4」）
    assert clean("連續 8 點同側為規則 4") == "連續 8 點同側為規則 4"


def test_markdown_chunks_have_source(tmp_path):
    f = tmp_path / "rules.md"
    f.write_text("# 規則\n\n## 規則 1\n一點超出 3σ。\n\n## 規則 4\n連續 8 點同側。\n",
                 encoding="utf-8")
    chunks = build_chunks(tmp_path, size=400, overlap=50)
    assert [c["text"] for c in chunks] == ["規則 1：一點超出 3σ。", "規則 4：連續 8 點同側。"]
    assert cite(chunks[1]) == "rules.md › 規則 4"


def test_plain_text_without_headings(tmp_path):
    (tmp_path / "a.txt").write_text("只有內文", encoding="utf-8")
    chunks = build_chunks(tmp_path / "a.txt")
    assert chunks[0]["text"] == "只有內文" and cite(chunks[0]) == "a.txt"
