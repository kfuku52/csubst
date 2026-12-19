# 全配列補正の枝数・置換カテゴリへの拡張

**3枝では全配列補正で距離差が平均約6%縮んだ。** 2枝で得た係数の流用でも
改善の大半が得られた。4枝以上や、すべての置換カテゴリに一律に使えるという根拠は弱い。
評価する枝を含むグローバルな推定の結果で、標準 CLI と既存の推定値は変更していない。

## 3枝の any2spe を全列挙した結果

哺乳類43遺伝子、適格な3枝の組 **5,334,216件**（1遺伝子29,126〜204,948件）。
距離差 D は近い四分位と遠い四分位の ωC 比の自然対数の絶対値で、0が最小。
各遺伝子で計算してから平均した。

| モデル | 補正前 D | 3枝で推定 | 改善量と95%区間 | 改善 / 同じ / 悪化 | 係数0 / 上限 | 全帯の4量 ≥1 / ≥5 |
|---|---:|---:|---:|---:|---:|---:|
| Codon | 1.638 | 1.536 | 0.102 [0.056, 0.147] | 29 / 7 / 7 | 7 / 27 | 33 / 26 |
| Urn empirical_all | 1.300 | 1.227 | 0.073 [0.030, 0.117] | 25 / 9 / 9 | 9 / 25 | 29 / 19 |

* 相対的な縮小は6.2%と5.6%。4距離帯の対数 ωC の標準偏差も平均0.027と0.021縮小。
  4帯の観測・期待 N/S がすべて5以上の遺伝子でも、D の平均改善量は0.122と0.136だった。
  補正後にも大きな距離差が残る。
* 2枝の係数を流用した改善量は0.097と0.068。3枝で再推定する追加効果は
  0.005 [−0.013, 0.022] と0.006 [−0.012, 0.024]。上限・下限に達する遺伝子は
  どちらも34/43で、3枝独自の係数が安定に測れているとは言い難い。
* 同じ43遺伝子から各4,096組だけ抽出すると全帯の4量が1以上の遺伝子は両モデルで2件。
  全列挙と標本の間で係数が0と上限の間を振り切った遺伝子が5件と4件あった。
  全列挙が可能なら優先する。4,096組の結果から全集団での置換数不足は判断できない。
* 別の脊椎動物で同じ9遺伝子を調べた3枝全206,818組では、平均改善量は0.098と0.102。
  ただし両モデルで全帯の4量が1以上なのは1遺伝子だけで、9件とも係数が境界にあった。

## 他のカテゴリと4枝以上

![カテゴリ別の距離差の縮小とカウントの充足度](arity.png)

左はカテゴリ別に直接補正したときの D の平均改善量で、正の値が改善。右は
4帯で4量すべてが1以上の遺伝子数。**図は2枝全193,714組、3〜6枝は各遺伝子・枝数4,096組**。
上表の3枝は全列挙なので数値が異なる。

* Codon 3枝の `spe2dif` は26遺伝子で改善、2遺伝子で悪化し、平均改善量0.079。
  `spe2any` は24件改善、5件悪化で0.078。`any2any` は Codon 0.076、Urn 0.052。
  `dif2spe` は全帯の4量が1以上の遺伝子が0件。`dif2any` と `dif2dif` は
  2枝で平均がそれぞれ0.015、0.033悪化した。
* 哺乳類8遺伝子で全カテゴリを3枝全1,028,350組でも確認した。`any2any` は
  Codon 6/8、Urn 7/8で改善し、平均改善量は0.097、0.146。Codon の `spe2dif`
  は5件改善、3件変化なし。非哺乳類9件では `any2any` の改善量は0.009、0.074、
  Codon の `any2dif` は0.030悪化した。分類群への一般化には限界がある。
* 4枝以上の `any2spe` は今回の通常標本で全帯の4量が1以上の遺伝子が0件。
  `any2any` でも4枝は11件と5件、5枝は1件と0件、6枝は両方0件。
  観測数が小さい場合、端数の正の値だけでも大きな対数比が出る。

### 付属データで組数を増やした場合

近縁 / 遠縁の ωC 比を示す。1に近いほど距離差が小さい。最後の行だけ標本。
どちらの遺伝子も3枝では Urn が改善した。PGK は4枝の標本で両モデルとも係数上限に
達したが、全列挙では両方0になった。

| any2spe | 組数 | Codon 補正前 → 後 | Urn 補正前 → 後 | 4帯の4量の最小値 Codon / Urn |
|---|---:|---:|---:|---:|
| PEPC 3枝 | 307,432 | 0.85 → 0.85 | 2.22 → 1.51 | 61.75 / 57.99 |
| PGK 3枝 | 24,982 | 1.23 → 1.23 | 1.18 → 1.12 | 7.42 / 1.89 |
| PGK 4枝 | 257,780 | 0.87 → 0.87 | 0.79 → 0.79 | 1.21 / 0.17 |
| PEPC 4枝 | 131,072 | 0.69 → 0.69 | 2.31 → 1.78 | 0.28 / 0.28 |

### カテゴリ間の整合性

* カテゴリ別に直接補正すると、ECN の `any2any = any2spe + any2dif` にずれが出る。
  3枝の通常標本では平均で Codon 0.61%、Urn 0.46%。互いに重ならないカテゴリから
  加算すると等式を保てる。このとき `any2any` の平均改善量は0.070と0.057。
  複数カテゴリを同時に出す場合はこの方式が候補になる。加算は ECN の段階で行う。
* Urn の `each` は基本カテゴリごとに個別の重みを学習する。哺乳類8遺伝子の3枝で
  `dif` を含む5カテゴリを引き算で作ると、全40ケースで一部の部位の期待値が負になった。
  `dif2spe` は7/8遺伝子で、部位を合算しても負になる組があった。
  この矛盾は今回の補正を掛ける前から生じている。負の値を0に置換して補正することは避けた。
  `empirical_all` の3カテゴリと Codon の9カテゴリではこの問題は生じなかった。

今回の係数は OCN の配分で推定したため、ωC の距離差が最小になる保証はない。
真の収斂と配列の類似度が関連する場合、真のシグナルまで補正しうる。
当面は未補正値と補正値を併記し、係数の境界、各帯の4量、2枝係数を使った場合との差を
確認する用途が適切と考える。既知の収斂を残せるか、偽陽性を抑えられるかは未検証。

## 解析方針

2枝の [any2spe 補正](../ancestral_neighborhood/README.md#estimator)を
K = 2, 3, 4, 5, 6 で調べる。各遺伝子、枝数、モデル、カテゴリについて
評価する組を含む全体で係数を1つ推定する。形質や観測置換数による事前選抜をせず、
根直下、同じ祖先系列にある枝、姉妹枝を除く。枝数の増加で組が多くなるため、
2枝は全件、3枝以上は一様な非復元標本を基本とし、全列挙でも確認する。

* 部位ごとに全親ノードで有効な位置を使い、親のアミノ酸事後分布の全変動距離を
  すべての枝ペアで平均する。対象部位を除く位置での平均を予測に使う。
  評価指標の枝間距離は CSUBST の `dist_bl` と同じ親間の最大経路長とする。
* 既存の指数減衰をカテゴリごとに直接適用する。さらに重ならないカテゴリを
  補正してから和を取る方法で、カテゴリ間の等式が保たれるかを比較する。
  `dif` は「すべてが同じ」の補集合。K ≥ 3 では一部が同じ場合を含む。
* Codon は全9通り、Urn は [empirical_all の対象](../../docs/URN_CALIBRATION.md)
  の3通りを主に見る。祖先状態を区別する場合の Urn は `each` を別途確認し、
  引き算で矛盾が起きる場合は失敗として記録する。
* 各距離四分位で4カウントを合算後に得た ωC の近縁・遠縁間の絶対対数差、
  全4帯の対数値のばらつき、推定係数の境界、4帯すべての観測・期待N/Sが
  1以上ある遺伝子数を調べる。推定に使った組での記述的な比較であり、
  未知データでの精度や真値の復元を直接示さない。

## 計算と判定

枝の組 $B$ の各親 $b$、各部位 $j$ でアミノ酸の周辺事後確率を正規化して $p_{bj}$ とする。
全親に情報のある部位を $V_B$ とし、部位 $i$ の予測に使う距離を次のように置いた。

$$
x_{Bi}=\frac{1}{|V_B\setminus\{i\}|}
\sum_{j\in V_B\setminus\{i\}}
\frac{1}{\binom{K}{2}}\sum_{a<b\in B}\frac{1}{2}\sum_r|p_{ajr}-p_{bjr}|.
$$

これは親配列の違いを一組の枝ペアにつき同じ重みで平均した値であり、
部位 $i$ の置換の一致は距離に含まれない。任意の K で同じ 0〜1 の範囲になる。
各カテゴリの補正前の部位別 ECN を $E_{Bi}$ とする。

$$
E'_{Bi}=E_{Bi}\frac{\exp(-\beta x_{Bi})}{Z_i},\qquad
Z_i=\frac{\sum_B E_{Bi}\exp(-\beta x_{Bi})}{\sum_B E_{Bi}} .
$$

全評価組を含め、遺伝子・枝数・モデル・カテゴリごとに係数を1つ推定する。
部位内の組への配分 $E'_{Bi}/\sum_B E'_{Bi}$ について OCN を重みとした対数尤度を
最大にする。従来の範囲 $0\le\beta\le\ln(100)$ でスコア方程式を解いた。
対象位置または比較位置が欠ける組・部位は係数1で据え置き、正規化からも外す。
有効な観測量がないときは補正しない。S と観測値は変えない。
そのため**部位別の全組の ECN 総和も、全組を合算した ωC も変わらない**。
変わるのは組ごとの値と距離帯どうしの比較である。

* 入力は joint endpoint の事後確率と、それに対応する Codon または Wallenius Urn の期待値。
  基本4カテゴリは各部位で K 枝の同じ分類の確率を掛けて和を取る。S は同一アミノ酸群内の
  コドンで集計する。親間の最大経路長で4等分し、同値は低い側に入れた。
  過去のクレード分割への割り当て可否は問わないため、過去の検証との数値の直接比較には注意が要る。
* 各距離帯の ωC は $\sum OCN\sum ECS/(\sum ECN\sum OCS)$。
  擬似カウントを使わず、4帯とも4量が正の場合だけ距離差を計算した。
  主指標は $D=|\ln(\omega_{C,Q1}/\omega_{C,Q4})|$。改善量は補正前の D から補正後の D を引いた値。
  遺伝子を等重みにした。区間は遺伝子単位の復元抽出1万回による平均改善量の百分位区間。
  探索的な比較で多重比較補正は行っていない。各枝の組を独立な反復とは数えない。
* `mass1` と `mass5` は補正前の4帯 × 4量の最小値が1以上、5以上の遺伝子数。
  事後確率の和は端数を含む。これらは情報不足を見つける目安であり、有効標本サイズや検定の保証はない。
  一様抽出では抽出組の総和を使い、全数への換算はしていない。
* `direct` は各カテゴリ個別の補正。`joined` は Codon の `spe2spe`、`spe2dif`、
  `dif2spe`、`dif2dif` を別々に補正し、必要なものを足す。Urn の `empirical_all` は
  `any2spe` と `any2dif` を足す。`pair` は同じ遺伝子・モデル・カテゴリの2枝の
  係数を固定し、K 枝で正規化だけやり直す。3方式とも推定と評価に使う枝は重なる。

## 出力と再現

[遺伝子別](by_gene.tsv) の `raw`、`direct`、`joined`、`pair` は符号付き自然対数比、
`_sd` は4帯の対数 ωC の標準偏差。`on/os/en/es` は補正前の全組の合計。
`bad_n/s` は引き算で負になった期待値の組×部位数、`rows_n/s` は部位を足しても負の組数。
丸め誤差の判定には該当する各項の最大値 × 256 × 機械イプシロンを用いる。
`split_error` は個別補正による any2any と any2spe + any2dif の絶対差の和を any2any の総和で割った値。
`disagreement` は個別補正と加算方式の差を同様に集計したもの。`NA` は対象外か推定不能を表す。

[集計表](summary.tsv) の `mammals` は `validation` 35と `confirmation` 8を合わせた結果。
`each` は後者のみ。`other` は前者と遺伝子が重なる非哺乳類9データを別集計。
`all_mammals` は `triples` 35 と `exhaustive` 8 の3枝全列挙の any2spe。
`exhaustive` と非哺乳類の `complete` は全カテゴリの3枝全列挙。
同じ遺伝子の複数の解析を独立例として足していない。PEPC と PGK は遺伝子別だけに掲載した。
`examples` は通常標本、`all_examples` は全列挙、`wide` は PEPC の4枝の拡大標本。

macOS arm64、Python 3.12.15、NumPy 2.5.5、SciPy 1.18.1、pandas 3.1.2、
Matplotlib 3.11.2、CSUBST 1.19.14（33c7cf5 の計算コード）を使用。
既存の [35遺伝子](../ancestral_structure/validation/README.md#reproduction)、
[8遺伝子](../ancestral_structure/confirmation/README.md)、
[その他の脊椎動物](../ancestral_structure/validation/nonmammals/README.md)
の手順で作った `$work` 内の IQ-TREE 適合結果と、付属の PEPC、PGK を使う。
下記はインストール済みの開発環境でリポジトリのルートから実行する。集計は空の出力先を使う。

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
d=reports/ancestral_arity
out=$(mktemp -d)
mkdir "$out/inputs" "$out/large"
python - "$out/inputs" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'reports/ancestral_enzymes')
from check_replay import setup
for name in ('PEPC', 'PGK'):
    setup(Path(sys.argv[1]).resolve() / name)
PY
python "$d/check.py" "$work/confirmation-fits/ACER3"
python "$d/check.py" "$out/inputs/PGK"
run_panel() {
    panel=$1
    source_dir=$2
    shift 2
    mkdir "$out/$panel"
    for f in "$source_dir"/*/counts.tsv; do
        fit_dir=${f%/*}
        python "$d/measure.py" "$fit_dir" "$out/$panel/${fit_dir##*/}.tsv" "$@"
    done
}
run_panel validation "$work/validation-fits"
run_panel confirmation "$work/confirmation-fits" --each
run_panel other "$work/new-taxa-fits"
run_panel examples "$out/inputs"
run_panel triples "$work/validation-fits" --matches --limit 0 --arity 2 3
run_panel exhaustive "$work/confirmation-fits" --limit 0 --arity 2 3
run_panel complete "$work/new-taxa-fits" --limit 0 --arity 2 3
python "$d/measure.py" "$out/inputs/PGK" "$out/large/PGK.tsv" --matches --limit 0 --arity 2 3 4
python "$d/measure.py" "$out/inputs/PEPC" "$out/large/PEPC.tsv" --matches --limit 0 --arity 2 3
python "$d/measure.py" "$out/inputs/PEPC" "$out/large/PEPC4.tsv" --matches --limit 131072 --arity 2 4
python "$d/summarize.py" "$out" "$out/results"
python "$d/figure.py" "$out/results"
```

`check.py` は各枝数17組で観測値・期待値を本体の計算と照合し、2枝 any2spe は
保存済みの全適格組でも照合する。距離計算、組の列挙、2枝の既存推定器との一致、加算関係、
大規模実行と通常実行の一致も検査する。計算時には補正後の ECN 部位総量の保存を検査する。
