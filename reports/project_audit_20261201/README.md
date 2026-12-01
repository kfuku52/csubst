# CSUBST 全体点検（2026-12-01）

対象は `master` の `cab952b` と今回の作業差分。点検開始時の追跡ファイルは 1,547 件。Python 458 ファイルの構文木・名前参照を調べ、CLI、数値計算、ファイル出力、構造マッピング、検証ツール、配布物の間で、呼び出しと実際の出力を照合した。既存の研究レポートは作成当時の記録として扱った。

## 修正した問題

| 箇所 | 修正と確認方法 |
| --- | --- |
| sdist・wheel | 広すぎるパッケージ検索が、解析ディレクトリに置いた `csubst_user_results/user_script.py` を wheel に収録した。検索を `csubst` パッケージ以下に限定した。sdist から開発者ローカルの `tests/cython_test.py` を除外し、配布物にも検査を追加した。 |
| `make package` | wheel の再ビルド先 `dist/from-sdist/` が存在すると Twine がディレクトリを配布物として読み、正常なビルドも失敗した。検査対象を sdist と wheel に絞った。 |
| search の再実行 | 以前の表を履歴へ移す途中で失敗すると、表が欠けたまま元の実行記録が `complete` と表示された。完了記録を先に退避し、表の移動や新しい記録の作成が失敗したら、元の表を戻してから完了記録を復元する。2 か所に書き込み障害を模擬し、元ファイルの内容と再試行を検証した。 |
| 手動構造アラインメント | `search --epistasis_user_alignment` で鎖の配列同一性の計算にも指定ファイルを渡すようにした。サイトを除外した場合は、元の全長で照合してから保持サイトの座標を取り出す。PyMOL から受け取った FASTA をいったんファイルに書く処理も削除した。 |
| PDB 残基番号 | 以前は `10, 10A, 11` を先に `10, 11` に縮めたため、2 番目が 11 に誤対応し、3 番目が未対応になった。PyMOL の FASTA と同じ原子選択と順序で位置を確定し、整数の出力は順に `10, 0, 11` となる。 |
| PyMOL 画像・ファイル出力 | 鎖数が上限と等しいときも画像を無効化し、後続ジョブに無効状態が残っていた。判定を構造ごとに行うよう修正した。セッションと MAFFT 出力の保存前に、既存の入力・ログ衝突検査を適用した。MAFFT が失敗したときは以前のアラインメントを保持し、同期コマンド終了後のポーリングを削除した。 |
| FASTA と 3Di | `>A first tip` と樹上の `A` が通常の解析では一致し、構造用の翻訳では欠損扱いになっていた。完全ヘッダーと先頭 ID の照合を共通化し、二重に実装されていた翻訳を削除した。 |
| カットオフ | 正規表現の文字クラスにあるリテラルの括弧をグループ開始と誤認し、次の条件まで取り込んでいた。事前確認と実行が同じトークン分割と引用符処理を使うようにした。 |
| 一時ディレクトリ | 片付ける対象を終了時の環境変数から再取得していた。作成時のパスと所有プロセスを記録し、環境変数が途中で変わっても自分が作成したディレクトリだけを片付ける。 |
| ベンチマーク集計 | コピー元とコピー先が共存すると、マニフェストの古い絶対パスを拾い、両方の結果を集計していた。マニフェストに対する相対パスを優先し、要約表とマニフェストの探索を一巡にまとめた。 |
| 数値計算・不要なコード | 全枝のコドン状態を集約するときに同形の出力を再確保してコピーしていた。積の結果を直接返す。サイト表の直積から作業列とコピーを削除した。追跡ファイルに呼び出し・文字列参照のない非公開ヘルパー 9 件、到達不能な return、効果のない式も削除した。 |
| 可視化 | R スクリプトが引数 1 個をデバッグ実行と誤判定し、作者固有のディレクトリへ移動していた。入力先を明示的に扱い、ノートブックから同じ固定パスと古い実行ログを削除した。ヒートマップは白い欠損色を保って Matplotlib の非推奨呼び出しを取り除いた。 |

## 点検時に利用方針を確認した項目

12 月 2 日に対応した。下記は対応前の判断材料。PDB の文字列列追加、R 例の配布終了、旧 Python 関数の非推奨化、研究環境の固定、3Di 入力の明示化、強制終了時の手動復元手順を採用した。

1. **挿入番号や 0 以下の PDB 番号をどう出力するか。** 現行の整数列は 0 を欠損に使い、接触度計算も正の整数だけを対象とする。`10A` 自体を PyMOL 選択・接触度・TSV に渡すには、著者残基番号と挿入コードを別列にするなどの出力仕様が必要。後続残基のずれは今回修正した。[PyMOL マッピング](../../csubst/parser_pymol.py)
2. **強制終了した search の自動復旧を保証するか。** 上記の復元は Python が例外を扱える場合に行う。履歴への複数ファイルの移動中に強制終了・電源断が起きると、表が履歴と出力先に分かれ得る。今回の修正で、その状態を現行の完了記録が参照することは防いだ。次回起動時の自動復元まで要件にするには、移動の進捗をディスクに記録するなどの仕組みが要る。[検索実行の管理](../../csubst/output_run.py)
3. **旧 R 可視化が扱う出力形式。** 現在も `csubst_tree.nwk`、`csubst_alignment_aa.fa`、`csubst_b.tsv`、`foreground.txt`、組み合わせ表を同じディレクトリから読む。現在の標準配置では `inspect` と `search` の出力が分かれる。既存結果をまとめたフォルダ向けの例として残すか、現行 CLI 向けに移植するかを決める必要がある。[R スクリプト](https://github.com/kfuku52/csubst/blob/8f03546822cfe090a30061d3e0217fe52c36775b/csubst/csubst_visualization.r)・[ノートブック](https://github.com/kfuku52/csubst/blob/8f03546822cfe090a30061d3e0217fe52c36775b/csubst/csubst_visualization.ipynb)
4. **旧 Python 関数の外部利用。** `get_codon_table_obsolete` と `calc_substitution_patterns` に現行パイプラインからの呼び出しは見当たらない。どちらもモジュールから直接 import できるため、廃止前に下流の解析スクリプトでの利用有無を確認したい。[遺伝暗号表](../../csubst/genetic_code.py)・[枝の組み合わせ](../../csubst/combination.py)
5. **過去の研究スクリプトを最新版でも動かすか。** 2026 年 9 月の再現コードは削除済みの omega 内部関数を、10 月の計測は削除済みの `scan_ctmc._joint_infer` を参照する。前者を新しい推定法へそのまま置き換えると検証対象が変わる。再現時のリビジョンを固定するか、現行実装の独立した検証を用意するかが判断点。[9 月の再現コード](../scientific_review_20260910/reproduce.py)・[10 月の計測](../performance_round2_20261022/proposal07.py)
6. **3Di ベンチマークの既定データ。** 引数なしの `tools/bench_3di_modes.sh` は Git の対象外である `data/GH19_chitinase_tiny` を要求する。クリーンなチェックアウトでは入力がなく終了コード 2 になる。過去の計測値と比較するには同じ入力が必要なので、配布可能な入手先を示すか、利用者指定のデータを必須にするかを決めたい。[ベンチマーク](../../tools/bench_3di_modes.sh)

## 状態テンソルの比較

macOS arm64、Python 3.12.15、NumPy 2.5.5。180 枝相当 × 1,500 サイト × 61 コドンの float32 入力を 20 状態に集約した。修正前後とも乱数の seed は 42。BLAS スレッドを 1 に指定し、1 枝のウォームアップ後にプロセスを分けて各 5 回測定した。下表は中央値。所要時間には実行間のばらつきがある。

| 指標 | 修正前 | 修正後 |
| --- | ---: | ---: |
| プロセス最大 RSS | 208.7 MiB | 188.1 MiB |
| 集約関数の経過時間 | 11.75 ms | 7.67 ms |

全 10 回の出力バイト列の SHA-256 は `8c61efef0314a2c43f5721d7d82ae0b383a82914f53303683203660740378d46`。入力と測定手順は次のとおり。

```python
import hashlib
import resource
import time
import numpy as np
from csubst.sequence import _cdn2group_state

x = np.random.default_rng(42).random((180, 1500, 61), dtype=np.float32)
orders = list(map(str, range(20)))
groups = {k: list(range(int(k), 61, 20)) for k in orders}
_cdn2group_state(x[:1], orders, groups)
start = time.perf_counter()
out = _cdn2group_state(x, orders, groups)
print(time.perf_counter() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      hashlib.sha256(memoryview(out)).hexdigest())
```

各プロセスに `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` を設定する。macOS の `ru_maxrss` はバイト単位。

別途、C 順序・Fortran 順序、6 種類の dtype・バイト順、空の枝軸・サイト軸、全枝・選択枝を組み合わせた 108 ケースで、修正前後の配列の形、dtype、全バイトが一致した。

## 検証範囲

追跡ソースを一時ディレクトリに複製し、開発用環境と非 editable の wheel 検証環境を分けた。主なバージョンは Python 3.12.15、NumPy 2.5.5、pandas 3.1.2、SciPy 1.18.1、Matplotlib 3.11.2。ソーステストには任意依存も導入した。

- 実際の PyMOL 3.2.0a0 と MAFFT 7.526 を使用。3 残基のローカル PDB と、説明付きの 2 配列を入力し、手動アラインメントと MAFFT の両経路で残基番号が `[10, 0, 11]` になることを確認した。
- IQ-TREE 3.1.4 を使い、`python -m pytest -q tests/integration/test_3di_model_expectations.py` の 11 件に成功した。
- R 4.4.3 でスクリプトとノートブックの全コードセルをパースし、座標関数を実行した。Biostrings、ggtree、ggmsa、rkftools を含む作図環境での PDF 生成は未検証。
- Linux の性能基準、他の OS・Python 版、サニタイザー、外部モデルの重みを使う推論、大規模な科学的再較正は今回の実行範囲外。静的な呼び出し調査だけでは、外部スクリプトや動的な利用まで判定できない。

| 検査 | 結果 |
| --- | --- |
| `make test`、任意依存と IQ-TREE を含むソース環境 | 並列対象 2,461 件、別実行のプロセス系 5 件が成功。スキップ 0。プロセス系の終了時に pytest 自身の一時フォルダ清掃で警告 1 件。 |
| `make test-fast` と `make test-native` | fast は 1,890 件成功、当初未導入の Transformers により 1 件スキップ。このケースは任意依存を導入した全体実行で成功。厳格モードの実拡張テストは 19 件成功。 |
| `make lint typecheck` と `git diff --check` | Ruff、リポジトリ衛生検査、ドキュメント検査、指定 27 モジュールの mypy、差分検査が成功。ドキュメント検査は本体の 24 文書が対象。Wiki は対象外。 |
| 拡張なしの sdist | `CSUBST_SKIP_EXTENSIONS=1` でインストールし、`CSUBST_DISABLE_EXTENSIONS=1 python .github/scripts/run_sdist_tests.py` を実行。2,423 件とプロセス系 5 件が成功。スキップ 38 件の内訳は実拡張が必要な 34 件と、この環境に入れていない Torch が必要な 4 件。 |
| 配布物の内容 | `make package`、配布物の内容検査、Twine のメタデータ検査が成功。最終版の sdist からネイティブ拡張付き wheel を再ビルドし、変更したパッケージ内の Python ソース 21 ファイルが作業ツリーとバイト単位で一致すること、検証用の利用者ディレクトリが含まれないことを確認した。 |
| インストール済み wheel | ソースツリー外から `CSUBST_TEST_INSTALLED=1` と pytest の `--import-mode=importlib` を使い、2,461 件とプロセス系 5 件が成功。スキップ 0。 |
| PGK・PEPC の数値回帰 | インストール済み wheel で `CSUBST_STRICT_EXTENSIONS=1 python .github/scripts/sites_parity_check.py --installed --numerical-only` が成功。PGK の枝 23・51 で `omegaCany2spe` は 1.910709、収斂・分岐サイトは 5・7。PEPC の枝 9・108 では 0.030734、0・2。いずれも既存の基準を満たした。 |

## 12 月 2 日の追加対応と検証

- PDB の著者残基番号は文字列列 `pdb_residue_label_<object>_<chain>` に保存する。接触度表には `epistasis_contact_residue_label` を追加した。PyMOL 3.2.0a0.post5859 を使い、2 本の鎖の `-1`、`0`、`10`、`10A`、`11` の個別選択、接触度、VESM 着色、TSV を検証した。PGK の `sites` 実行でも 417 行の表、PyMOL セッション、出力マニフェストを確認した。
- 引数なしの 3Di ベンチマークは使用例を表示して終了コード 2 を返す。PGK の入力を指定した `MODES=no THREADS=1` 実行は完走し、記録された 8 ファイルの SHA-256 が元の入力と一致した。予測器の重みを必要とする direct・translate の再計測は対象外。
- 9 月の再現コードは監査対象の本体と最初のスクリプト版を組み合わせて実行した。保存済み結果との差は 2 個の浮動小数点値の末尾だけだった。10 月の案 07 は基準版と同じ本体を含むコミットで実行し、PGK・PEPC の同等性検査に成功した。実行手順を各報告に追加した。
- 手元の下流リポジトリと Wiki を検索し、旧 R 例と旧 Python 関数の現役の呼び出しは見つからなかった。R の 2 ファイルは過去版への固定リンクを残して削除した。Python の 2 関数は `DeprecationWarning` と従来の返り値を実行確認した。
- `search` の履歴移動の途中で検証用プロセスに SIGKILL を送り、前回の完了記録と表 2 枚を記載した手順で別ディレクトリに復元した。3 ファイルすべての内容が停止前と一致した。
- プッシュ前の基点は本体 `8f03546822cfe090a30061d3e0217fe52c36775b`、Wiki `1229c51421a98044bd843ad5bcd2b4f570b2a800`。最終版 1.19.5 を macOS arm64・Python 3.12.15 で検証した。対象の回帰 53 件、`make test-native` 19 件、`make test` 2,460 + 5 件が成功。生成済み C から組み立てた wheel のインストール後も 2,460 + 5 件が成功し、PGK・PEPC の既存数値基準を満たした。拡張なしの sdist は 2,426 + 5 件成功、実拡張を必要とする 34 件をスキップ。Ruff・mypy・配布物の内容検査・Twine・Wiki を含む文書検査も成功した。
