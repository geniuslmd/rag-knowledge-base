# rag-knowledge-base

LangChain 1.x と Chroma で作る、最小構成の RAG ナレッジベースです。有料 API
キーなしで動きます（埋め込みはローカルの多言語モデル、回答は根拠パッセージと
出典を示す抽出型）。`OPENAI_API_KEY` があれば LLM による回答生成もできます。
英・中・日の文書と、言語をまたぐ質問を含む検索評価を同梱しています。

> English summary at the bottom.

## 検索評価（2026-12-14 計測）

9文書・44チャンク、53問（うち 26問が文書と異なる言語の質問）、k=4。
チャンク単位で採点し、すべての値にランダム検索の期待値を並べています。
クロスリンガル問題は、文書中の用語をそのまま含む「グロスあり」（例: 中国語の
質問に「（checkpointer）」と英語の原語を添えたもの）と、含まない「グロスなし」に
分けて報告します。値は Recall@4 / MRR@4 です。

| 検索方式 | 全体 53問 | 同一言語 27問 | クロスリンガル・グロスなし 15問 | グロスあり 11問 |
|---|---|---|---|---|
| dense（多言語モデル・既定） | 0.821 / 0.599 | 0.889 / 0.744 | 0.700 / 0.372 | 0.818 / 0.553 |
| BM25（単語＋CJK 2-gram） | 0.717 / 0.642 | 1.000 / 0.954 | 0.133 / 0.067 | 0.818 / 0.659 |
| hybrid（RRF, k=60） | 0.679 / 0.599 | 0.889 / 0.870 | 0.133 / 0.089 | 0.909 / 0.629 |
| hashing（文字 n-gram） | 0.651 / 0.517 | 0.907 / 0.796 | 0.067 / 0.033 | 0.818 / 0.492 |
| ランダム（期待値） | 0.100 / 0.057 | 0.100 / 0.059 | 0.091 / 0.050 | 0.110 / 0.060 |

- 同じ言語の質問では BM25 が最も強く（Recall@4 1.000）、言語をまたぎ原語の
  手がかりもない質問で実用になるのは dense だけです（BM25 0.133、dense 0.700）。
- 単純な RRF による hybrid は、この評価では dense に勝ちませんでした。グロスなしの
  クロスリンガル問題では BM25 の結果がほぼ雑音で、等しい重みで融合すると
  dense が当てていた正解を押し下げます。そのため既定は dense にしています
  （`--retriever` / `RAG_KB_RETRIEVER` で切替可）。
- 53問の小さな回帰チェックで、1問で全体の Recall が約 0.02 動きます。
  ベンチマークではありません。

採点方法、言語ペア別の表、失敗例の分析、hybrid の設定による差は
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

`pip install -r requirements-dev.txt -e .` 以降のコマンドは 2026-12-14 に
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
  2-gram）、hybrid（両者の順位の RRF）。距離や得点が同じときは chunk id 順で、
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
ruff check .
```

テストは実際の `build_index` → `load_index` → 検索 / `ask` / `run_eval` を通しで
実行し、チャンク分割はシード付きのファズテストでも確認しています。
`.github/workflows/tests.yml` は main への push と pull request で
Python 3.12 / 3.13 の ruff と `pytest -m "not integration"` を実行する設定です
（このリポジトリではまだ GitHub 上で実行していません）。

---

## English Summary

A minimal RAG knowledge base on LangChain 1.x and Chroma that runs without
any paid API key: local multilingual embeddings, an extractive answer mode
with source citations, and an optional LLM mode. It ships a trilingual
(EN/ZH/JA) retrieval evaluation: 53 questions over 9 documents / 44 chunks,
26 of them cross-lingual, scored per chunk with the exact random-retrieval
baseline printed next to every number. Cross-lingual questions are split
into "glossed" ones (which quote a document term verbatim, e.g. an English
term in parentheses in a Chinese question) and clean ones; the table at
the top gives all four retrievers. On this set BM25 is best on
same-language questions, only the dense multilingual model works on clean
cross-lingual ones, and plain RRF fusion does not beat dense, so dense is
the default. A test re-runs the evaluation and checks the README table.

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
