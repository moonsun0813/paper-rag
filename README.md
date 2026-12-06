# paper-rag：用自己的碩士論文實作 RAG 問答

把 57 頁的碩士論文（KAN-PINN 的殘差自適應採樣）變成可以用中文提問、回答附頁碼出處的問答系統。
**不使用 LangChain 等框架**，自己實作 RAG 的五個階段，並用自建評測集量化檢索品質。

```
PDF ─► 切段（保留頁碼）─► 向量化 ─► 檢索（向量／BM25／混合）─► LLM 只根據段落回答並標出處
                                         ▲
                              eval/：Recall@k、MRR（不呼叫 LLM）
```

## 方法

| 階段 | 做法 | 檔案 |
|---|---|---|
| 讀取與清理 | PyMuPDF 逐頁抽文字；壓縮空白、移除頁尾頁碼、還原 PDF 連字（ﬁ → fi） | `rag/chunking.py` |
| 切段 | 以字元數切段（預設 size 400 / overlap 50），**段落不跨頁**，每段都有明確頁碼 | `rag/chunking.py` |
| 向量化 | `paraphrase-multilingual-MiniLM-L12-v2`（支援中英文），向量正規化成長度 1 | `rag/index.py` |
| 檢索 | 向量：正規化後內積 = 餘弦相似度，一次矩陣乘法 E q 算完所有分數<br>BM25：jieba 斷詞＋NFKC 正規化＋停用詞<br>混合：兩者各取前 20 名，用 Reciprocal Rank Fusion 合併 | `rag/retrieve.py` |
| 生成 | temperature 0；只能根據段落回答、每個論點標 [編號]、找不到就回答「文件中找不到相關資訊」 | `rag/generate.py` |

**為什麼 RRF 用排名而不是分數相加**：餘弦相似度落在 [−1, 1]，BM25 分數沒有上限，尺度不同不能直接相加；RRF 第 r 名得 1/(60 + r) 分，只用排名。

## 評測

`eval/qa.jsonl` 有 28 題，每題標記一段**論文原文**（evidence）而不是段落編號，所以同一份題目可以用在所有切段設定上。
evidence 長度都控制在 overlap + 1 = 51 字以內：切段步長 s = size − overlap，長度 L ≤ overlap + 1 的字串一定完整落在某一段（推導：取 j = ⌊a/s⌋，最壞情況 a = js + s − 1，需 a + L ≤ js + size，得 L ≤ overlap + 1）。`tests/test_chunking.py` 也用窮舉驗證了這個性質。

| 設定 | Recall@1 | Recall@3 | Recall@5 | MRR | 跨語言題 Recall@3 |
|---|---|---|---|---|---|
| 向量，size 200 / overlap 50 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 向量，size 400 / overlap 50 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 向量，size 800 / overlap 50 | 待填 | 待填 | 待填 | 待填 | 待填 |
| BM25，size 200 / overlap 50 | 0.14 | 0.18 | 0.29 | 0.19 | 0.09 |
| BM25，size 400 / overlap 50 | 0.11 | 0.32 | 0.43 | 0.23 | 0.18 |
| BM25，size 800 / overlap 50 | 0.18 | 0.39 | 0.46 | 0.32 | 0.32 |
| 混合（RRF），size 400 / overlap 50 | 待填 | 待填 | 待填 | 待填 | 待填 |

> 「待填」的列需要下載向量化模型，執行 `python -m eval.run_eval` 後貼上結果。

**目前的發現**：論文本文是英文、提問是中文，28 題中有 22 題是「中文問題、英文原文」。BM25 只看字面重疊，這類題目的 Recall@3 只有 0.18；只有摘要（中文）或問題裡夾了英文專有名詞（Burgers、RAD-1）的題目找得到。這說明了為什麼需要多語向量檢索，也是向量與混合檢索要回答的問題。

**選定設定**：（跑完向量檢索後填一句話，例如「混合檢索、size 400：Recall@3 最高，且段落長度適合放進提示詞」）

### 生成品質（人工檢查）

- 10 題回答與 evidence 一致的題數：待填 / 10；出處編號正確：待填 / 10
- 拒答測試（`eval/unanswerable.jsonl`，5 題論文中沒有的問題）：拒答 待填 / 5

**為什麼檢索和生成分開評**：答錯時要先知道是「沒找到對的段落」還是「找到了但 LLM 讀錯或亂編」，兩者的修法完全不同。

## 執行

pip install -r requirements.txt
# 把論文放到 data/thesis.pdf
# 先在 Claude Console 複製 API 金鑰，再執行：
.\set_env.ps1
python ask.py               # 第一次會下載向量化模型並建立索引
python -m eval.run_eval     # 檢索評測，不呼叫 LLM
pytest -q

## 限制

- PDF 抽出的數學公式會亂掉（例如 ∇θℓ 的上下標），這是 PDF 抽文字的已知限制。
- 段落不跨頁：每段都有頁碼可以當出處，代價是跨頁的句子會被切斷。
- 評測集只有 28 題，且由作者本人標記。
- 論文尚未公開，`data/` 與 `index/` 不上傳；CI 上用到論文的測試會自動跳過。

## 文件

- [實驗記錄](docs/experiments.md)：每次實驗的設定、數據與分析
- [錯誤筆記](docs/troublesnote.md)：開發時遇到的環境與工具問題
