# rag-knowledge-base

LangChain 1.x で作る、最小構成で本当に動く RAG（検索拡張生成）ナレッジベース。
**有料 API キーなしでそのまま動きます。** 埋め込みはローカルの多言語モデル、
ベクトルストアはローカルの Chroma、デフォルトの回答は「根拠パッセージ＋出典表示」
の抽出型です。`OPENAI_API_KEY` がある場合だけ、任意で LLM による回答生成もできます。

> English summary at the bottom.

## アーキテクチャ

```
data/ (.txt/.md/.pdf)
  └─ ingest: ロード → チャンク分割 (128トークン/文単位・1文重なり) → 埋め込み → Chroma へ保存
query: 質問を埋め込み → 類似度検索 top-k → 2つの回答モード
  ├─ extractive (既定): 取得パッセージを出典 [番号] ファイル名 (chunk n) 付きで表示
  └─ llm (任意): ChatOpenAI が出典番号付きで回答を生成
eval:  期待ソース付き質問セットで Recall@k / MRR を自前計算（ragas 不使用）
```

- 埋め込み: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`（384次元、
  中国語・日本語・英語対応）。初回だけモデル（約470MB）をダウンロードします。
- 代替バックエンド: `RAG_KB_EMBEDDING=hashing` で scikit-learn の
  HashingVectorizer（文字 2〜3-gram）を使う代替に切替可能。モデル重みが不要で、
  表層の文字列一致だけで検索する語彙ベースラインです（言語をまたぐ質問には
  原理的に弱い。下の評価比較を参照）。
- 検索結果は距離が同じなら chunk id 順に並べるので、索引を作り直しても順位は
  変わりません（`rag_kb.store.retrieve`）。問い合わせ時の埋め込みは、索引を
  作ったときのバックエンド・モデル（索引ディレクトリのマーカーファイルに記録）を
  自動で使います。

## クイックスタート（検証済みコマンド）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -e .     # 固定版（requirements*.txt）で導入

python -m rag_kb.ingest                      # data/ を索引化 → "Indexed 15 chunks"
python -m rag_kb.query "What are the three stages of a RAG pipeline?"
python -m rag_kb.query "LangGraph 中的检查点（checkpoint）有什么作用？"
python -m rag_kb.query "日本の秋の行事や食べ物には何がありますか？"
python -m rag_kb.evaluate                    # 検索評価
pytest                                        # 12 tests
```

LLM モード（任意）:

```bash
export OPENAI_API_KEY=sk-...
python -m rag_kb.query "What is RAG?" --mode llm
```

環境変数は export する代わりに、`.env.example` を `.env` にコピーして書いても
構いません（作業ディレクトリの `.env` を python-dotenv で読み込みます。
シェルで export 済みの値が優先されます）。

GitHub Models（無料枠、GitHub トークンをキーとして使う場合）:

```bash
export OPENAI_API_KEY=<github-token>
export OPENAI_BASE_URL=https://models.github.ai/inference
export RAG_KB_LLM_MODEL=openai/gpt-4o-mini
python -m rag_kb.query "What is RAG?" --mode llm
```

### LLM モードのライブテスト（実測、2026-12-07）

ローカル実行の Ollama（0.40.21）+ `qwen2.5:3b-instruct` に対して、
OpenAI 互換エンドポイント経由で `--mode llm` を実測しました
（`OPENAI_API_KEY` はダミー値で可、Ollama は検証しません）。

```bash
export OPENAI_API_KEY=ollama
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export RAG_KB_LLM_MODEL=qwen2.5:3b-instruct
python -m rag_kb.query "What are the three stages of a RAG pipeline?" --mode llm
```

| 質問 | 結果（要約） | 応答時間 |
|---|---|---|
| EN: RAG パイプラインの3段階 | "indexing, retrieval, and generation" と正確に回答。引用 [1] = rag-basics.md chunk 1（該当記述を含むチャンク） | 約97秒 |
| ZH: LangGraph の checkpointer の役割 | 中国語で3つの能力（崩壊後の再開・スレッド毎の履歴・human-in-the-loop）を回答。引用 [1] = langgraph-intro.md chunk 5 | 約96秒 |
| JA: 日本の秋の行事や食べ物 | 日本語で紅葉・収穫に感謝する祭り・旬の食べ物（栗、さつまいも、秋刀魚）を回答。引用 [1] = japan-seasons.md chunk 1 | 約99秒 |

3問とも、回答は取得した文脈の範囲内のみで、引用先は索引の実チャンクと
照合して正しく、回答言語も質問言語と一致しました。応答時間は小規模な
共有 CPU の VM で、埋め込みモデル読込を含むエンドツーエンドの値です
（生成速度は約2.6 tok/s）。引用は回答冒頭に [1] が付く形式で、主張
ごとの細かい対応付けまではしていません。

同じ3問は `python scripts/live_llm_check.py` で、環境変数が指す任意の
OpenAI 互換エンドポイントに対して再実行できます。GitHub Models は文書化された
選択肢として残しますが、生成は未検証です（「既知の制限」参照）。

## 評価結果（実測）

同梱の評価セット（`eval/questions.json`、英・中・日の30問、各問に期待ソース付き。
うち13問は文書と異なる言語で質問するクロスリンガル問題）、k=4、
サンプル3文書（15チャンク）での実測値です（2026-12-07 計測）。

| バックエンド | Recall@4 | MRR |
|---|---|---|
| 多言語モデル（既定） | **1.000** | **1.000** |
| hashing 代替 | 0.767 | 0.719 |

注意: コーパスが3文書しかないため、既定バックエンドの満点は「配管が正しく
つながっている」ことの確認（回帰チェック）であって、実運用の性能指標
（ベンチマーク）ではありません。hashing 代替の失敗は日本語文書
（japan-seasons.md）への質問に集中しました（同文書の10問中7問が未取得
または低順位）。日本語は単語分割できず、英・中から日本語文書への
クロスリンガル質問は語彙一致が原理的に働かないためで、多言語モデルとの
差がそのまま数値に出ています。

## 設計メモ

- **LangChain 1.x の現行 API のみ使用**。`langchain.text_splitter` のような
  旧名前空間は 1.x で削除済みのため、`langchain_text_splitters`、
  `langchain_openai`、`langchain_core.prompts` 等の現行パッケージから import
  しています（古いチュートリアルからの移行で一番つまずく所です）。
- ベクトルストアは公式パートナーパッケージ `langchain-chroma` 経由の
  Chroma で、索引は `index/chroma/` に永続化されます。当初は
  `langchain_community` 経由の FAISS を使っていましたが、同パッケージが
  sunset（保守終了）宣言済みのため移行しました。移行にあわせて文書
  ローダーも `langchain_community` から自前実装（テキストは標準ライブラリ、
  PDF は `pypdf`）に切り替え、依存から完全に外しています。
- **チャンクは埋め込みモデル自身のトークン数で区切ります。** 既定モデルの
  `max_seq_length` は 128 トークンで、それを超えた入力は黙って切り捨てられます。
  以前の「500 文字」チャンクは日本語だと 300 トークンを超え、後半の約 6 割が
  埋め込まれていませんでした。窓の長いモデル（例: multilingual-e5 系の
  512 トークン）に替える案もありましたが、既定モデルのままチャンク上限を
  128 トークン（特殊トークン込み）に合わせました。理由は (1) 同梱文書の段落は
  128 トークン前後に収まり、細かいチャンクでも文脈が失われにくい、(2) e5 系は
  クエリ／パッセージの接頭辞の扱いと別モデルのダウンロードが増える、(3) 既存の
  評価との比較を保てる、の3点です。`RAG_KB_CHUNK_TOKENS` がモデルの窓を超えると
  埋め込み読込時にエラーにしています。
- 分割は「ハードラップされた行の連結（CJK 同士は空白なし）→ 見出しで節に分割 →
  文（。！？ と .!?）に分割 → 文単位で詰める」の順です。チャンクが節をまたぐ
  ことはなく、同じ節の連続するチャンクは直前の 1 文を重ねます。予算を超える
  1 文だけは読点・空白で分け、極端に短い末尾は直前のチャンクに併合します。
  トークン数はバックエンドによらず既定モデルのトークナイザで数えるので、両
  バックエンドは同じチャンクを索引します（そのため hashing バックエンドも
  初回にトークナイザ約 9MB をダウンロードします。モデル重みは不要です）。
- 抽出型を既定にしたのは意図的です。取得した根拠そのものを見せるので、
  ハルシネーションが原理的に起きず、検索層のデバッグがそのままできます。
  LLM モードは同じ検索結果を受け取り、出典番号の引用を強制しています。
- 評価指標は自前実装です。Recall@k と MRR 程度なら外部フレームワークを
  入れるより、定義を確認しながら書く方が学習効果が高いと判断しました。

## 既知の制限

- 索引の再構築は全件やり直しです（差分更新なし。再 ingest で旧コレクションは
  丸ごと置き換わります）。
- LLM モードは 2026-12-07 にローカル Ollama + `qwen2.5:3b-instruct` で
  ライブテスト済みです（上記「LLM モードのライブテスト」）。ただし
  小型モデルでの確認であり、引用は回答冒頭の [1] 形式で、主張ごとの
  厳密な対応付けは保証しません。また、この VM では応答に約100秒
  かかりました（実用速度は実行環境に依存します）。
- GitHub Models 経由の生成は未検証です。2026-12-07 の試行は、作者環境の
  接続ヘルパーがモデル応答の代わりに固定文字列（"OK"）を返したため成立して
  いません。そのヘルパーに依存したスクリプトは削除し、標準の
  `OPENAI_BASE_URL` 経由で動く `scripts/live_llm_check.py` に置き換えました。

## テスト

```bash
pytest                    # ユニット + 統合スモーク（モデル読込）全12件
pytest -m "not integration"   # モデル不要の高速スイート（11件）
```

---

## English Summary

A minimal, genuinely runnable RAG knowledge base built on LangChain 1.x.
It runs end-to-end **without any paid API key**: local multilingual
embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, 384-dim, ZH/JA/EN),
a local Chroma index (via the official `langchain-chroma` partner
package), and an extractive default answer mode that returns retrieved
passages with numbered source citations. Setting `OPENAI_API_KEY`
enables an optional LLM mode (ChatOpenAI) that synthesizes a cited
answer over the same retrieval pipeline (usable with a plain OpenAI
key, or with a GitHub token via GitHub Models — see the Japanese
quickstart). A built-in 30-question evaluation set (EN/ZH/JA,
including 13 cross-lingual questions) computes Recall@k and MRR with
a hand-rolled implementation — measured on the bundled 3-document
sample corpus: Recall@4 = 1.000, MRR = 1.000 for the multilingual
backend, and Recall@4 = 0.767, MRR = 0.719 for the hashing fallback
(a plumbing/regression check, not a benchmark). The LLM mode was live-tested on 2026-12-07 against a locally running
Ollama (`qwen2.5:3b-instruct`) via its OpenAI-compatible endpoint:
all three test questions (EN/ZH/JA) were answered from the retrieved
context only, with citations verified against the actual index chunks
and the answer language matching the question language, at roughly
95–100 s per question end-to-end on a small shared-CPU VM (see the
Japanese live-test section above). GitHub Models remains a documented
option, but generation through it is untested: an attempt on
2026-12-07 went through a local helper that returned a canned response
instead of real model output. `scripts/live_llm_check.py` reruns the
three live-test questions against any OpenAI-compatible endpoint.
All commands in the Japanese quickstart above were verified by
actually running them on the pinned versions in `requirements.txt`.
