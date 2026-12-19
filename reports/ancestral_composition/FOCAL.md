# 1組の評価枝で配列と立体構造の寄与を比較する

[focal.py](focal.py) は、2枝間の `any2spe` を対象に、補正前後の
ωCを比較する研究用コマンドです。構造ファイルなしで全配列と部位の
変わりやすさを使えます。構造ファイルを渡すと、残基の詰まり具合と
その並べ替え対照を追加します。通常の `csubst search` の既定値、
ファイル形式、出力先は変わりません。

## 同梱のPGKで試す

リポジトリのルートで実行します。CSUBSTの開発環境に加えて
BiopythonとIQ-TREEを使います。検証環境はmacOS arm64、
CSUBST 1.19.14（b058daa）、Python 3.12.15、Biopython 1.89、
NumPy 2.5.5、pandas 3.1.2、SciPy 1.18.1、IQ-TREE 3.1.4です。
例では入力順で先頭の12種を評価枝にしています。生物学的な
前景枝の選定例ではありません。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
d=reports/ancestral_composition
cp csubst/dataset/PGK.alignment.fa* csubst/dataset/PGK.tree.nwk "$work/"
grep '^>' "$work/PGK.alignment.fa" | cut -c2- | head -n 12 > "$work/focal.txt"

python "$d/focal.py" --alignment_file "$work/PGK.alignment.fa" \
  --rooted_tree_file "$work/PGK.tree.nwk" --iqtree_prefix "$work/PGK.alignment.fa" \
  --focal "$work/focal.txt" --outdir "$work/sequence" --site_predictions

python "$d/focal.py" --alignment_file "$work/PGK.alignment.fa" \
  --rooted_tree_file "$work/PGK.tree.nwk" --iqtree_prefix "$work/PGK.alignment.fa" \
  --focal "$work/focal.txt" --outdir "$work/structure" --site_predictions \
  --structure_file reports/3di_pilot_20260910/references/PGK_2X15_A/reference.pdb \
  --reference_tip Homo_sapiens_ENSG00000102144 --chain A

python "$d/check_focal.py" --compare "$work/sequence" "$work/structure"
cat "$work/structure/contrast.tsv"
cat "$work/structure/site_scores.tsv"
```

## 自分のデータでの指定

* 標準遺伝暗号のコドンアラインメント、同じ種名の有根樹、
  評価したい末端のFASTA識別子を1行に1つ書いたファイルを渡します。
  背景はその他の適格な末端枝です。`--background` で明示できます。
  内部枝を含めるときは両ファイルに同じCSUBST解析の枝番号を書き、
  `--labels branch_id` を指定します。2群は重複不可です。根の直下の
  枝と、共通の親を持つ枝対は除外します。各群に少なくとも1枝対が
  必要です。姉妹枝を含める `--exclude_sister_pair no` は学習条件と異なります。
* `--iqtree_prefix` を省くとECMK07+F+R4で新たに推定します。
  単一速度の比較には `--iqtree_model ECMK07+F` を指定します。
  既存の推定を使う場合は、接頭辞に続く `.iqtree`、`.treefile`、
  `.log`、`.state`、`.rate` を揃えてください。由来情報のファイルが
  存在する場合は整合性を検査します。由来情報のない古い推定は、
  アラインメントや系統樹が本当に対応しているか別途確認が必要です。
* 構造はPDBまたはmmCIF（gzip対応）の第1モデルから指定鎖のCαを使います。
  `--reference_tip` で対応する配列を指定します。鎖IDの既定はAです。
  低い被覆率や一致率の警告があれば `mapping.tsv` を確認してください。
  未対応の部位にも配列情報は使えます。8 Å接触だけから推定する方法は
  [別の比較コマンド](../ancestral_coupling/USAGE.md)で扱います。
* 係数は[哺乳類37遺伝子](../ancestral_enzymes/README.md)で学習済みです。
  この中の遺伝子を評価する場合は、例えば `--omit_gene ALDOA` と指定し、
  その遺伝子を除いた学習結果を使います。学習範囲外への適用は探索的です。

## 結果の読み方

両方の期待値モデル（`empirical_all` と `codon`）で同じ枝対を使います。
枝間距離は親ノード間の枝長の和です。距離は評価用の層別にだけ使います。
補正では背景枝対の祖先アミノ酸分布とN一致数を使います。通常のurnの
期待値や全体の祖先再構成には評価枝の情報も入ります。

| 行名 | 意味 |
| --- | --- |
| `none` | 丸め前の4カウントによる基準 |
| `global` | 当該位置を除く全配列での親のアミノ酸分布の平均距離による補正 |
| `site_VA` | globalに加え、各部位と配列上の近傍の変わりやすさで期待Nを配分 |
| `pair_VA` | globalから予測した一致部位の特徴の平均で枝対別の期待N総数を補正 |
| `site_VAP`、`pair_VAP` | 各VAモデルに立体構造上の詰まり具合を追加したモデル |
| `site_VAS`、`pair_VAS` | 詰まり具合を部位間で並べ替えた対照 |
| `damped_` で始まる行 | 背景の情報が限られるときに係数を弱める[探索的な推定](SHRINKAGE.md) |

`global` から先の処理は、評価枝対をまとめた期待N総数を保存します。
したがって、枝対別や距離帯別のωCは変わりますが、全体をプールした
ωCは同じです。`damped_` 系列では対応する `damped_global` が基準です。
どの方法でも観測N・観測S・期待Sは固定します。構造情報の追加分は
同じ系列内でVAPとVAを比較し、VASにも勝るかを確認します。

* `summary.tsv` は各距離帯で4カウントを合計した後にωCを求めます。
  `any_count_below_one` は各合計のいずれかが1未満であることを示します。
  `contrast.tsv` の `near_over_far` は最短側と最長側の距離帯のωC比です。
  同距離の枝対は同じ帯に入れるので空の帯もあり得ます。未定義値は
  `NA` とし、擬似カウントを加えません。比が1に近いことだけで
  有効な補正とは判断できません。
* `pairs.tsv.gz` は各枝対の4カウントとωC、`scores.tsv` は基準からの
  N一致数、部位配分、N/S比の対数スコアの変化です。観測N一致1件あたり
  で、正が改善です。`pair_` の部位配分は対応する全配列補正と同一です。
* `branches.tsv`、`sites.tsv`、`coefficients.tsv`、`calibration.tsv`
  で枝の所属、部位の順位、実際の係数、背景からの推定強度を確認できます。
  出力には未使用のディレクトリ名を指定します。入力は一時領域にコピーし、
  全出力を書き終えた後にハッシュと状態を記録した `run.json` を作成します。

## ωCを変えずに一致の起こる部位を予測する

`--site_predictions` で[部位予測](conditional_sites.py)を追加します。
各枝対の未補正の期待N総数を固定します。枝対内の未補正の期待Nを
部位ごとに Bᵢ とし、`site_VA`、`site_VAP`、`site_VAS` の係数と
部位の順位との内積を zᵢ とします。背景または対象の親の分布が
欠ける部位では zᵢ を0にします。各枝対内で次の量を求めます。

    Eᵢ = Bᵢ exp(zᵢ) × Σⱼ Bⱼ / Σⱼ Bⱼ exp(zⱼ)

期待Nの総和が0なら全位置で0とします。この出力の計算には全配列
補正や枝間距離を使いません。例えば、立体構造が一致の位置の予測に
どれだけ寄与したかは、次の表の `VAP` から `VA` の値を引いて調べます。

* `site_scores.tsv` は全評価枝対（`all`）と距離帯別（`1`～`4`）の
  成績です。`allocation_gain` は、観測Nを重みに log(Eᵢ/Bᵢ) を
  全枝対・全部位で合計し、観測Nの合計で割った値です。正なら未補正より
  高い予測スコアです。観測Nの総和が0の場合や、正の観測に対して
  期待Nが0のセル（`impossible_cells`）がある場合は `NA` にします。
* `site_predictions.tsv.gz` の `site` はアラインメントの先頭を1とする
  コドン位置です。各部位で対象の枝対の観測N・期待N・対数スコアへの
  寄与を合計します。最後の列は枝対ごとの対数比を使うため、集計後の
  期待Nの比からは再現できません。`sites.tsv` や `mapping.tsv` と
  部位番号で対応付けられます。

この指定を省くと2ファイルは作成されません。既存の `scores.tsv`
の部位スコアには全配列補正も含まれます。いずれも有意性の検定や
個別の部位についての収斂の判定には使えません。

## 検証

上のPGKで64評価枝対、204背景枝対、PEPCの先頭24種で273評価枝対、
1,024背景枝対を確認しました。配列のみの14通りは構造を追加しても
全組の数値文字列が一致しました。保存した出力を改変した試験では、
ハッシュだけを再計算しても集計値の不一致を検出しました。
次の試験は[酵素](../ancestral_enzymes/README.md)と
[追加タンパク質](../ancestral_replication/README.md)の保存済み入力を使います。

```sh
python "$d/check_focal.py" --fresh
python "$d/check_focal.py" --clade "$work/fits" "$work/raw/models" "$work/aldoa" --gene ALDOA
python "$d/check_focal.py" --clade "$work/replica-fits" "$work/replica-raw/models" "$work/fntb" \
  --panel replication --gene FNTB
```

新たにPGKの枝長と祖先状態を推定した試験では、1枝対だけの評価で
遠縁側が空のため比は未定義になりました。ALDOAとFNTBはそれぞれ
135対と131対を評価し、30通りの期待Nを別計算しました。コマンドと
別計算の最大絶対差は、それぞれ2.64 × 10⁻¹⁶と5.56 × 10⁻¹⁶以下でした。
[部位別の独立計算](check_conditional_sites.py)でも、各帯・各位置の
期待Nの最大絶対差はそれぞれ2.78 × 10⁻¹⁷と1.67 × 10⁻¹⁶以下でした。
PGKとPEPCの配列のみ・構造ありの4例では `--site_predictions` を
追加しても、既存の表は圧縮ファイルも含めて全バイトが一致しました。

| 全評価枝対での部位予測スコア | VA | VAP | VAP − VA |
| --- | ---: | ---: | ---: |
| PGK urn | 0.38569 | 0.37734 | −0.00835 |
| PGK codon | 0.54844 | 0.55632 | +0.00787 |
| PEPC urn | 0.20712 | 0.17437 | −0.03275 |
| PEPC codon | 0.57421 | 0.55640 | −0.01781 |

PEPCは同梱のアラインメントの先頭24種を指定し、[3ZGE](https://www.rcsb.org/structure/3ZGE)
の鎖Aを `Flaveria_australasica_Z25853` に対応させた結果です。
これら2例では構造を加えて改善したのはPGKのcodonだけです。
[他の遺伝子での検証](PLACEMENT.md)では平均的に改善しており、個々の
タンパク質での効果には幅があります。
