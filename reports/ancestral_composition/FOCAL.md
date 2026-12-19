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
  --focal "$work/focal.txt" --outdir "$work/sequence" --site_predictions --distance_diagnostics

python "$d/focal.py" --alignment_file "$work/PGK.alignment.fa" \
  --rooted_tree_file "$work/PGK.tree.nwk" --iqtree_prefix "$work/PGK.alignment.fa" \
  --focal "$work/focal.txt" --outdir "$work/structure" --site_predictions --distance_diagnostics \
  --structure_file reports/3di_pilot_20260910/references/PGK_2X15_A/reference.pdb \
  --reference_tip Homo_sapiens_ENSG00000102144 --chain A

python "$d/check_focal.py" --compare "$work/sequence" "$work/structure"
cat "$work/structure/contrast.tsv"
cat "$work/structure/site_scores.tsv"
awk -F '\t' 'NR==1 || ($2=="matched_contact" && $3=="none") ||
    ($2=="matched_capped" && $3=="matched_global")' "$work/structure/distance_effects.tsv"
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
  未対応の部位にも配列情報は使えます。接触表を直接入力するときは
  [別の比較コマンド](../ancestral_coupling/USAGE.md)を使います。
* 係数は[哺乳類37遺伝子](../ancestral_enzymes/README.md)で学習済みです。
  この中の遺伝子を評価する場合は、例えば `--omit_gene ALDOA` と指定し、
  その遺伝子を除いた学習結果を使います。学習範囲外への適用は探索的です。

## 結果の読み方

両方の期待値モデル（`empirical_all` と `codon`）で同じ枝対を使います。
枝間距離は親ノード間の枝長の和です。距離は補正の評価にだけ使います。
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

## 枝間距離に対する変化を比較する

`--distance_diagnostics` は単独でも `--site_predictions` と組み合わせても
使えます。従来の表は変わりません。補正モデルは背景枝対で推定します。
距離の傾きは補正後に評価枝対で測る診断量で、補正には戻しません。

* `distance.tsv` は推定法ごとに、4距離帯のωC（`q1` が最近縁、`q4` が
  最遠縁）、`log_ratio = ln(q1 / q4)`、4帯の対数値の母標準偏差
  `profile_rms`、NとN/Sの対数予測スコアの未補正からの変化を示します。
  `min_count` は4帯の観測N、観測S、期待N、期待Sの計16個の合計値の
  最小値です。1未満は特に注意が必要です。距離の同値は分けません。
* `rank_slope` と `path_slope` は、各枝対の期待N/Sを基準にした観測N/Sの
  [連続的な距離勾配](../ancestral_structure/CONTINUOUS.md)です。
  前者は中心化した距離の平均順位を枝対数で割った値、後者は標準化した
  枝間距離に対する対数オッズの傾きです。負の値は遠いほど小さい傾向を
  示します。`rank_gain` と `path_gain` は傾きの追加による当てはまりの
  増分を観測N合計で割った値です。各枝対は独立ではありません。
* 傾きの状態は `rank_status` と `path_status` に記録します。
  `ok` 以外では傾きは `NA` です。期待値ゼロの正の観測は `impossible`、
  情報のある枝対なしは `no_information`、NまたはSがすべてゼロなら
  `missing_channel`、距離が一定なら `no_spread`、完全分離または
  準完全分離なら `separation` です。擬似カウントは足しません。
* `distance_effects.tsv` では `adjustment` を `control` と比較します。
  `*_reduction` は絶対値が小さくなった量、`count_gain` と `odds_gain` は
  観測Nあたりの予測スコアが上がった量です。正ならその指標で改善です。
  近縁・遠縁の逆転や過補正は `distance.tsv` の符号で確認してください。

構造を指定すると、距離8 Å以内のCα対を `contacts.tsv` に保存し、配列上で
2残基を超えて離れた対を接触とします。該当する接触が1つ以上必要です。
接触、同数の配列上の近傍、同数のランダムな近傍、全配列のすべてで親の
アミノ酸分布を比較できる位置にそろえ、各部位で背景の期待N合計を保ちます。
対象外の位置は元の期待値を使います。14種類の追加補正について、枝対ごとの
値を `matched_pairs.tsv.gz` に、係数、背景で期待Nのある部位数、利用可能な
評価枝対と部位の組数、その組での未補正期待N合計を `matched_coefficients.tsv`
に出します。

| 指標 | 比較する内容 |
| --- | --- |
| `matched_contact` 対 `none` | 接触近傍だけを使った補正と未補正 |
| `matched_capped` 対 `matched_global` | 接触近傍と全配列の係数の和を、全配列だけの場合と同じ上限 ln(100) にしたときの追加効果 |
| `matched_fixed` 対 `matched_global` | 係数の和を全配列だけの推定値に固定したときの追加効果 |
| `matched_combined` 対 `matched_twice` | 各係数を個別に制限し、全配列の説明変数を2回使った対照と比較 |
| `matched_capped_sequence`、`matched_capped_shuffle` | 接触の代わりに配列上の近傍、ランダム近傍を使う対照 |
| `matched_global` 対 `global` | 同じ全配列指標を使い、利用可能な位置の制限だけを変えた比較 |
| `pair_VAP` 対 `pair_VA` | 全部位で、残基の詰まり具合を加える効果 |

上のPGKの例で、コドンモデルの `matched_contact` は `log_ratio` を
1.37669から1.36116、`rank_slope` を−1.97529から−1.95496に変えました。
一方、N/S予測スコアは0.00164低下しました。Urnの接触係数はゼロでした。
距離差の縮小だけでは補正の有効性は判断できません。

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

同じ4例で `--distance_diagnostics` を加えた場合も既存の全出力表が一致し、
PGKでは部位予測の有無で距離の表が変わらないことも確認しました。
1枝対の再推定では両方の距離勾配が欠測でした。ALDOAとFNTBでは
[独立計算](check_focal_distance.py)で元の接触表を使い、各28通りの
期待Nの最大絶対差は1.12 × 10⁻¹⁶以下、許容範囲内の一次近似での
最大改善幅は観測Nあたり1.68 × 10⁻⁸以下でした。保存された傾きの
数値を改変し、ファイルのハッシュだけ更新した場合も検出しました。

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
