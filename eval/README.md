# 検索評価の詳細

`python -m rag_kb.evaluate` の採点方法と、全出力・言語ペア別の結果・失敗例です。
下の出力ブロックは 2026-12-14 の実行結果をそのまま貼ったもので、
`tests/test_readme_numbers.py` が現在のコードの出力と一致するかを確認しています。

## データ

`eval/questions.json` の各問は次の形です。

```json
{"question": "...", "source": "rag-basics.md", "passages": ["文書から逐語で抜き出した短い文"], "gloss": true}
```

- 9文書（英4・中2・日3）。うち6文書は、元の3文書と話題が近い「紛らわしい文書」
  としてこのリポジトリ用に書き下ろしたものです（ベクトル検索、ワークフロー
  エンジン、LLM エージェント、二十四節気、情報検索、和食）。
- 質問と文書の言語は文字種から判定します（かな → 日、漢字のみ → 中、他 → 英）。
- `gloss: true` は、言語をまたぐ質問が文書中の用語をそのまま含むことを示します
  （下記）。

## 採点

- **チャンク単位。** 取得したチャンクが `source` の文書のもので、パッセージを
  含めば（空白は無視）正解です。分割を変えてもラベルは有効で、どのチャンクにも
  含まれないパッセージはエラーにします（0点として黙って数えない）。
- **Recall@k** は「パッセージのうち上位 k 件のどれかに含まれた割合」、
  **MRR@k** は「最初の正解チャンクの順位の逆数（k 位以内になければ 0）」の平均です。
  パッセージが別々のチャンクにある問題は 4問だけで、残り 49問では
  Recall@k は Hit@k（上位 k 件に正解があるか）と同じ値になります。
- **ランダム基準値**は「全チャンクから k 件を無作為に選んだときの期待値」を
  チャンク数と正解チャンク数から厳密に計算したものです（式はテストで総当たりと
  照合しています）。

## グロスありとグロスなし

旧版のクロスリンガル問題 20問のうち 9問は、「LangGraph 中的检查点（checkpointer）
有什么作用？」のように英語の原語を括弧で添えていました。英語の文書と文字列で
一致するので、語彙ベースの検索でも当たり、クロスリンガル性能を高く見せていました。
そこで次の条件に当てはまる問題を「グロスあり」として別に集計します
（規則は `rag_kb.evaluate.is_glossed`、データのタグとの一致はテストで確認）。

- 質問に3文字以上のラテン文字の語があり、それが文書に単語として現れる。
- 英語の質問に、文書に現れる2文字以上の CJK の語がある。
- 中国語と日本語の間では、質問の括弧内の語が文書にそのまま現れる
  （共通の漢字そのものは数えません）。

## 結果（k=4、2026-12-14）

BM25 はチャンクのテキストだけを使うので、索引のバックエンドによらず同じ値です。

```text
$ python -m rag_kb.evaluate
retriever=dense, k=4: 53 questions (26 cross-lingual, 4 with passages in different chunks), 44 chunks from 9 documents
subset                    n         Recall@4            MRR@4
all                      53  0.821 (rnd 0.100)  0.599 (rnd 0.057)
same-language            27  0.889 (rnd 0.100)  0.744 (rnd 0.059)
cross-lingual clean      15  0.700 (rnd 0.091)  0.372 (rnd 0.050)
cross-lingual glossed    11  0.818 (rnd 0.110)  0.553 (rnd 0.060)

subset                    n         Recall@4            MRR@4
en->en                   14  0.857 (rnd 0.109)  0.768 (rnd 0.064)
en->ja                    4  0.750 (rnd 0.091)  0.396 (rnd 0.047)
en->zh                    5  0.700 (rnd 0.091)  0.467 (rnd 0.056)
ja->en                    4  1.000 (rnd 0.123)  0.625 (rnd 0.070)
ja->ja                    9  0.889 (rnd 0.091)  0.722 (rnd 0.057)
ja->zh                    3  0.333 (rnd 0.091)  0.167 (rnd 0.047)
zh->en                    7  0.857 (rnd 0.103)  0.488 (rnd 0.054)
zh->ja                    3  0.667 (rnd 0.091)  0.444 (rnd 0.047)
zh->zh                    4  1.000 (rnd 0.091)  0.708 (rnd 0.047)
```

```text
$ python -m rag_kb.evaluate --retriever bm25
retriever=bm25, k=4: 53 questions (26 cross-lingual, 4 with passages in different chunks), 44 chunks from 9 documents
subset                    n         Recall@4            MRR@4
all                      53  0.717 (rnd 0.100)  0.642 (rnd 0.057)
same-language            27  1.000 (rnd 0.100)  0.954 (rnd 0.059)
cross-lingual clean      15  0.133 (rnd 0.091)  0.067 (rnd 0.050)
cross-lingual glossed    11  0.818 (rnd 0.110)  0.659 (rnd 0.060)

subset                    n         Recall@4            MRR@4
en->en                   14  1.000 (rnd 0.109)  1.000 (rnd 0.064)
en->ja                    4  0.250 (rnd 0.091)  0.250 (rnd 0.047)
en->zh                    5  0.000 (rnd 0.091)  0.000 (rnd 0.056)
ja->en                    4  0.500 (rnd 0.123)  0.250 (rnd 0.070)
ja->ja                    9  1.000 (rnd 0.091)  0.861 (rnd 0.057)
ja->zh                    3  0.000 (rnd 0.091)  0.000 (rnd 0.047)
zh->en                    7  0.857 (rnd 0.103)  0.750 (rnd 0.054)
zh->ja                    3  0.667 (rnd 0.091)  0.333 (rnd 0.047)
zh->zh                    4  1.000 (rnd 0.091)  1.000 (rnd 0.047)
```

```text
$ python -m rag_kb.evaluate --retriever hybrid
retriever=hybrid, k=4: 53 questions (26 cross-lingual, 4 with passages in different chunks), 44 chunks from 9 documents
subset                    n         Recall@4            MRR@4
all                      53  0.679 (rnd 0.100)  0.599 (rnd 0.057)
same-language            27  0.889 (rnd 0.100)  0.870 (rnd 0.059)
cross-lingual clean      15  0.133 (rnd 0.091)  0.089 (rnd 0.050)
cross-lingual glossed    11  0.909 (rnd 0.110)  0.629 (rnd 0.060)

subset                    n         Recall@4            MRR@4
en->en                   14  0.857 (rnd 0.109)  0.857 (rnd 0.064)
en->ja                    4  0.250 (rnd 0.091)  0.250 (rnd 0.047)
en->zh                    5  0.000 (rnd 0.091)  0.000 (rnd 0.056)
ja->en                    4  0.750 (rnd 0.123)  0.312 (rnd 0.070)
ja->ja                    9  0.889 (rnd 0.091)  0.833 (rnd 0.057)
ja->zh                    3  0.000 (rnd 0.091)  0.000 (rnd 0.047)
zh->en                    7  0.857 (rnd 0.103)  0.667 (rnd 0.054)
zh->ja                    3  0.667 (rnd 0.091)  0.444 (rnd 0.047)
zh->zh                    4  1.000 (rnd 0.091)  1.000 (rnd 0.047)
```

```text
$ RAG_KB_EMBEDDING=hashing python -m rag_kb.ingest --index-dir /tmp/rag-kb-hashing && python -m rag_kb.evaluate --index-dir /tmp/rag-kb-hashing
retriever=dense, k=4: 53 questions (26 cross-lingual, 4 with passages in different chunks), 44 chunks from 9 documents
subset                    n         Recall@4            MRR@4
all                      53  0.651 (rnd 0.100)  0.517 (rnd 0.057)
same-language            27  0.907 (rnd 0.100)  0.796 (rnd 0.059)
cross-lingual clean      15  0.067 (rnd 0.091)  0.033 (rnd 0.050)
cross-lingual glossed    11  0.818 (rnd 0.110)  0.492 (rnd 0.060)

subset                    n         Recall@4            MRR@4
en->en                   14  0.893 (rnd 0.109)  0.726 (rnd 0.064)
en->ja                    4  0.000 (rnd 0.091)  0.000 (rnd 0.047)
en->zh                    5  0.000 (rnd 0.091)  0.000 (rnd 0.056)
ja->en                    4  0.750 (rnd 0.123)  0.396 (rnd 0.070)
ja->ja                    9  0.889 (rnd 0.091)  0.815 (rnd 0.057)
ja->zh                    3  0.000 (rnd 0.091)  0.000 (rnd 0.047)
zh->en                    7  0.857 (rnd 0.103)  0.548 (rnd 0.054)
zh->ja                    3  0.333 (rnd 0.091)  0.167 (rnd 0.047)
zh->zh                    4  1.000 (rnd 0.091)  1.000 (rnd 0.047)
```

## 読み方

- **同一言語では BM25 が最も強い**（Recall@4 1.000、MRR@4 0.954）。語彙が
  そのまま一致する質問では、単語と CJK 2-gram の一致で十分でした。
- **グロスなしのクロスリンガル問題で実用になるのは dense だけ**です
  （Recall@4 0.700。BM25 0.133、hashing 0.067 はランダムの 0.091 と同程度）。
  グロスありの問題では4方式とも 0.818 以上で、差が出ません。
- **言語ペア別**では、dense の弱点は日本語の質問 → 中国語の文書（3問中1問）
  でした。BM25 は英語 → 中国語・日本語 → 中国語で1問も取れません。
- **hybrid（RRF）は dense に勝ちませんでした。** グロスなしのクロスリンガル問題
  では BM25 の上位がほぼ雑音で、同じ重みで融合すると dense が当てた正解を
  押し下げます。融合に使う深さを変えた結果（一回限りの実験、FUSION_DEPTH を
  変えて同じ索引で評価）は次のとおりで、浅くすると改善しますが、どの設定でも
  全体の Recall@4 は dense の 0.821 に届きません。

  | 融合の深さ | 全体 | 同一言語 | グロスなし | グロスあり |
  |---|---|---|---|---|
  | 4 | 0.802 / 0.659 | 0.963 / 0.907 | 0.467 / 0.222 | 0.864 / 0.644 |
  | 10 | 0.717 / 0.610 | 0.889 / 0.870 | 0.267 / 0.128 | 0.909 / 0.629 |
  | 20 | 0.698 / 0.604 | 0.889 / 0.870 | 0.200 / 0.106 | 0.909 / 0.629 |
  | 50（既定） | 0.679 / 0.599 | 0.889 / 0.870 | 0.133 / 0.089 | 0.909 / 0.629 |

  この結果を見て深さ4を既定にすると評価セットへの過適合になるので、既定は
  通常の設定（深さ50）のまま、既定の検索方式は dense にしています。質問の言語と
  文書の言語が同じだと分かっている用途なら BM25 か hybrid が向いています。
- 53問しかなく、1問で全体の Recall が約 0.02、グロスなし 15問では約 0.07 動きます。
  小さな回帰チェックであって、ベンチマークではありません。

## 失敗例: 「日本の秋の行事や食べ物には何がありますか？」

以前はクイックスタートの例に使っていた質問ですが、dense では正解の
`japan-seasons.md` の「## 秋」のチャンクが 7位で、上位4件に入りません
（Recall@4 = 0）。上位は次の4件でした。

1. `japan-seasons.md#1` — 文書冒頭の概要。「食べ物、祭り、年中行事など」と、
   質問の語をそのまま一般論として含みます。
2. `washoku.md#4` — 郷土料理と季節感の段落（紛らわしい文書）。
3. `japan-seasons.md#5` — 冬の節。
4. `solar-terms.md#3` — 中国の節日と食べ物の段落。

質問の「行事」「食べ物」が概要や他文書の一般的な記述と強く一致し、「秋」の
1文字の重みが埋め込みでは小さいためと考えています。BM25 は「秋」の 2-gram で
正解を4位に入れ、hybrid では5位でした。この問題は評価セットに残し、
クイックスタートの例は「日本で冬に人気のあるスポーツは何ですか？」
（4方式とも正解が1位）に替えました。
