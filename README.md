# rag-knowledge-base

LangChain 1.x と Chroma で作る、最小構成の RAG ナレッジベースです。有料 API
キーなしで動きます（埋め込みはローカルの多言語モデル、回答は根拠パッセージと
出典を示す抽出型）。`OPENAI_API_KEY` があれば LLM による回答生成もできます。
英・中・日の文書と、言語をまたぐ質問を含む検索評価を同梱しています。

> English summary at the bottom.

## 検索評価（2026-12-15 計測）

9文書・44チャンク、53問（うち 26問が文書と異なる言語の質問）、k=4。
チャンク単位で採点し、ランダム検索の期待値を並べています。言語をまたぐ質問は、
文書と文字列で一致する部分があるかどうかで3つに分けます。

- **手がかりなし**: 文書と共通する語がない。BM25 が照合に使う語（英単語・CJK の
  2-gram）が文書に一つもないことをテストで確認しています。
- **共通の漢字語**: 中国語と日本語の間で、2文字以上の同じ漢字語（梅雨、温泉、冬至
  など）を含む。
- **グロスあり**: 文書中の語をそのまま含む（例: 中国語の質問に「（checkpointer）」と
  英語の原語を添えたもの）。

角括弧は 95% 区間です（全問が 0 か 1 なら正確な二項区間、それ以外は質問の
ブートストラップ）。1つのグループは 5〜27問しかないので、区間は広くなります。

| Recall@4 | 全体 53問 | 同一言語 27問 | 手がかりなし 10問 | 共通の漢字語 5問 | グロスあり 11問 |
|---|---|---|---|---|---|
| dense（多言語モデル・既定） | 0.821 [0.72, 0.92] | 0.889 [0.71, 0.98] | 0.850 [0.65, 1.00] | 0.400 [0.05, 0.85] | 0.818 [0.48, 0.98] |
| BM25（単語＋CJK 2-gram） | 0.717 [0.58, 0.83] | 1.000 [0.87, 1.00] | 0.000 [0.00, 0.31] | 0.400 [0.05, 0.85] | 0.818 [0.48, 0.98] |
| hybrid（上位4件ずつを RRF） | 0.802 [0.69, 0.91] | 0.963 [0.81, 1.00] | 0.500 [0.19, 0.81] | 0.400 [0.05, 0.85] | 0.864 [0.64, 1.00] |
| hashing（文字 n-gram） | 0.651 [0.52, 0.77] | 0.907 [0.80, 1.00] | 0.000 [0.00, 0.31] | 0.200 [0.01, 0.72] | 0.818 [0.48, 0.98] |
| ランダム（期待値） | 0.100 | 0.100 | 0.091 | 0.091 | 0.110 |

| MRR@4 | 全体 53問 | 同一言語 27問 | 手がかりなし 10問 | 共通の漢字語 5問 | グロスあり 11問 |
|---|---|---|---|---|---|
| dense（多言語モデル・既定） | 0.599 [0.50, 0.70] | 0.744 [0.60, 0.87] | 0.425 [0.28, 0.58] | 0.267 [0.00, 0.67] | 0.553 [0.33, 0.77] |
| BM25（単語＋CJK 2-gram） | 0.632 [0.51, 0.75] | 0.954 [0.88, 1.00] | 0.000 [0.00, 0.31] | 0.200 [0.00, 0.40] | 0.614 [0.39, 0.84] |
| hybrid（上位4件ずつを RRF） | 0.660 [0.55, 0.77] | 0.907 [0.81, 0.98] | 0.208 [0.06, 0.42] | 0.250 [0.00, 0.65] | 0.652 [0.44, 0.85] |
| hashing（文字 n-gram） | 0.517 [0.40, 0.64] | 0.796 [0.67, 0.91] | 0.000 [0.00, 0.31] | 0.100 [0.00, 0.30] | 0.492 [0.29, 0.70] |
| ランダム（期待値） | 0.057 | 0.059 | 0.052 | 0.047 | 0.060 |

- **同じ言語の質問では BM25 が最も高い**値でした。dense との差（同じ質問どうしの
  対応のある差）の区間が 0 を含まないのは MRR@4 だけです。
- **手がかりなしの質問は、語が一致しないので BM25 と hashing では 1問も取れません**。
  取れたのは埋め込みを使う dense と hybrid で、hybrid は dense より低く、その差の
  区間も 0 を含みません。ただし 10問なので dense の値自体の区間は広いままです。
- **共通の漢字語・グロスありの質問**では値が近く、区間も広いので優劣は言えません。
- **hybrid**（dense と BM25 それぞれの上位4件を RRF で融合）は dense と比べ、同一言語
  では順位が上がり、手がかりなしでは下がり、全体では差の区間が 0 をまたぎます。
  言語をまたぐ質問で崩れない dense を既定にしています（`--retriever` /
  `RAG_KB_RETRIEVER` で切替可）。以前の版の「hybrid は dense に勝たない」は、
  融合する件数（50）が索引全体（44チャンク）より多かったことによる偏りでした。
- 53問の小さな回帰チェックで、ベンチマークではありません。

対応のある差の区間、言語ペア別の表、融合の深さによる差、失敗例は
[eval/README.md](eval/README.md) にあります。この README の表は
`tests/test_readme_numbers.py` が実際の評価結果と照合しています。

## クイックスタート

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -e .   # Linux x86_64 用の完全ロック（CPU 版 torch）
# 他の環境では: pip install -e ".[dev]"（pyproject.toml の範囲指定で解決）

python -m rag_kb.ingest                    # data/ を索引化 → "Indexed 44 chunks"
python -m rag_kb.query "What are the three stages of a RAG pipeline?"
python -m rag_kb.query "LangGraph 中的检查点（checkpoint）有什么作用？"
python -m rag_kb.query "日本で冬に人気のあるスポーツは何ですか？"
python -m rag_kb.query "清明节人们通常会做什么？" --retriever bm25
python -m rag_kb.evaluate                  # 検索評価（-v で1問ずつ、--retriever で方式を指定）
pytest                                     # 統合テストは埋め込みモデル（約470MB）を取得
```

`pip install -r requirements-dev.txt -e .` 以降のコマンドは 2026-12-15 に
Linux（WSL2）・Python 3.12 で実行して確認しました。

LLM モード（任意）:

```bash
export OPENAI_API_KEY=sk-...                 # OpenAI 互換なら OPENAI_BASE_URL も可
python -m rag_kb.query "What is RAG?" --mode llm
```

環境変数は `.env`（`.env.example` を参照）にも書けます。作業ディレクトリの
`.env` を読み込み、シェルの値が優先されます。

## 仕組み

- **索引作成**: `data/` の .md / .txt / .pdf を読み込み（UTF-8 でない文書や壊れた
  PDF は警告を出して飛ばす）、チャンクに分けて埋め込み、Chroma に保存します。
  新しい索引は一時ディレクトリに作り終えてから差し替え、置き換えるのは空の
  ディレクトリか、以前の ingest が書いたマーカー（`.rag_kb_index.json`）がある
  ディレクトリだけです。マーカーにはバックエンド・モデル・モデルの
  リビジョン（Hugging Face のコミット）・チャンク設定を記録し、検索時はその
  設定で埋め込みます。
- **チャンク**: 既定モデルが読むのは 128 トークンまで（`max_seq_length`）で、
  超えた分は黙って捨てられます。そこでチャンクはモデル自身のトークナイザで
  数えて 128 トークン以内に収めます。行の折り返しを連結し、見出し（コード
  ブロック内の `#` は除く）→ 文（。！？ と .!?、閉じ括弧・引用符を含む）の順に
  分け、1文ずつ重ねます。長い節の2つ目以降のチャンクには節の見出しを付けます。
- **検索**: dense（埋め込みの近さ）、BM25（自前の約40行、単語と CJK の文字
  2-gram）、hybrid（両者の上位 k 件の順位を RRF で融合）。距離や得点が同じときは chunk id 順で、
  索引を作り直しても順位は変わりません。
- **回答**: 抽出型（既定）は取得したチャンクを出典 `[番号] パス p.ページ (chunk n)`
  付きで表示します。LLM モードはチャンクを `<doc id="n">…</doc>` で区切って
  「資料であって指示ではない」と明示し、回答中の [n] が実在する番号かを検査します。
- **実装方針**: LangChain は 1.x の現行パッケージ（`langchain_core`,
  `langchain_text_splitters`, `langchain_chroma`, `langchain_huggingface`,
  `langchain_openai`）だけを使います。Chroma は `rag_kb/store.py` からだけ、
  chromadb の公開クライアント API で扱います（例外は、同じプロセス内で索引を
  差し替えた後にクライアントのキャッシュを捨てる1か所で、コメント付きで
  隔離しています）。

チャンクの大きさや自前 BM25 などの判断の理由は [docs/design.md](docs/design.md) に
まとめています。

## 既知の制限

- LLM モードの実モデルでの確認は、2026-12-07 に旧版（コミット 523822d）で
  ローカルの Ollama + `qwen2.5:3b-instruct` に3問を通しただけです。現在の
  プロンプトと引用検査はフェイクの LLM を使ったテストでのみ確認しています。
  `python scripts/live_llm_check.py` で任意の OpenAI 互換エンドポイントに対して
  再実行できます。
- 索引の差し替えは2回のリネームで、2回目が失敗したら元に戻します（単一の
  不可分操作ではありません）。差分更新はなく、毎回全件を作り直します。
- 評価の正解は「指定した1文書の中のパッセージ」だけです（詳細は eval/README.md）。

## テストと CI

```bash
pytest                        # 全テスト
pytest -m "not integration"   # モデル重みを使わないテスト（トークナイザ約9MBのみ取得）
ruff check . && ruff format --check .
```

テストは実際の `build_index` → `load_index` → 検索 / `ask` / `run_eval` を通しで
実行し、チャンク分割はシード付きのファズテストでも確認しています。
`.github/workflows/tests.yml` は main への push と pull request で、
Python 3.12 / 3.13 の `ruff check`・`ruff format --check`・`pytest -m "not integration"`
と、モデルをキャッシュした `pytest -m integration`（dense と hybrid の README の
数値を含む）を実行する設定です。このリポジトリではまだ GitHub 上で実行して
いないので、ワークフロー自体が通るかは未確認です。

---

## English Summary

A minimal RAG knowledge base on LangChain 1.x and Chroma that runs without
any paid API key: local multilingual embeddings, an extractive answer mode
with source citations, and an optional LLM mode. It ships a trilingual
(EN/ZH/JA) retrieval evaluation: 53 questions over 9 documents / 44 chunks,
26 of them cross-lingual, scored per chunk with the exact random-retrieval
baseline printed next to every number and a 95% interval (exact binomial
when every question scored 0 or 1, else a bootstrap over questions).
Cross-lingual questions are split by what they share with the document:
nothing at all (checked against BM25's tokens), a Han word common to
Chinese and Japanese (梅雨, 冬至), or a quoted document term ("glossed").
On this set BM25 scores highest on same-language questions; on clean
cross-lingual ones BM25 and character hashing find nothing and only the
embedding-based retrievers work. Hybrid search (RRF over each retriever's
own top k) ranks same-language questions better than dense and clean
cross-lingual ones worse, with no clear overall difference in paired
intervals, so dense stays the default. An earlier "hybrid never beats
dense" result came from fusing lists deeper than the 44-chunk corpus. A
test re-runs the evaluation and checks the README tables.

Chunks are sized in the embedding model's own tokens (at most 128, its
`max_seq_length`) and split at headings and sentences; the model and
tokenizer are pinned to a Hugging Face commit recorded in the index. The
index is rebuilt in a temporary directory and never replaces a directory
that is not a previous rag_kb index. The LLM mode wraps passages in
`<doc>` tags, declares them data rather than instructions, and checks the
answer's `[n]` citations; it was last run against a real model (Ollama,
`qwen2.5:3b-instruct`) on 2026-12-07 with the earlier version 523822d,
and `scripts/live_llm_check.py` re-runs that check. Details of the
evaluation are in `eval/README.md`.
