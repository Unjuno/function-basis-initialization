# cascade-v001: validation による段階的計算の受理と直接最適化への切替

## 1. 位置づけと事前固定

作成日：2026-12-08（Asia/Tokyo）。この計画は nested-init-v001 の開発 16 関数と確認 96 関数の結果を見た後に作成した、新しい方策の確認実験である。既存 96 関数をこの方策の確認結果として再利用しない。

確認 96 関数では同じ LS 呼出回数・非線形評価上限で direct が 91/96、staged_random が 83/96、staged_tangent が 71/96 成功した。tangent の上位性は棄却された。この結果を受け、既存の staged_random の費用が小さい可能性を validation で選別する方策を検証する。nested_init.py の fitters、閾値、候補生成、選択規則、係数境界を変更しない。変更するのは component の実行方策だけである。

cascade.py、cascade_protocol.md、import する nested_init.py の SHA-256、環境、試行数を実行前に pre_run.json へ記録する。終了までソースを変更せず、全係数と全選択を保存・ハッシュした後で test・外挿を生成する。途中成績による停止・設定変更・標本数変更を行わない。技術的実行失敗は統計的停止とは分けて記録し、同じ結果ディレクトリを黙って上書きしない。

## 2. H：反証可能な共同仮説

既知の nested-phase 構造、合成関数の既定分布、float64/SciPy TRF、4 worker・BLAS 1 thread の環境で、cascade が次の双方を満たす。

1. direct が成功するのに cascade が失敗する確率の片側 95% 上限が 5% 未満。
2. 関数あたり CPU 秒の層別平均について、cascade/direct 比の paired bootstrap 片側 95% 上限が 0.80 未満。

利得で害を相殺しない。direct が失敗し cascade が成功する関数数は別途記録する。これは既知構造に対する計算方策の検証であり、パラメータの一意な回復・区間全点の誤差保証・自然なネットワークからの元素発見の証明ではない。

## 3. T：データ・処理・最小検証

- 新規 root seed：202612083003。
- 固定標本数：192 関数。index 偶数・奇数に各 96 関数。
- 既存 make_task の乱数生成順序をそのまま使用。偶数は線形付加項なし、奇数は線形付加項あり。
- train：96 個の中点、validation：96 個の独立な擬似乱数点、test：512 個の中点、すべて入力区間 [-2, 2]。train 平均・標準偏差だけで出力を正規化。
- 外挿：[-4, -2) と (2, 4] の合計 512 点。区間内成功かつ外挿閾値達成を outer_pass とする。
- 成功：validation と test の両方で RMSE が 0.01 以下、最大絶対誤差が 0.05 以下。
- 全係数の許容範囲：[-20, 20]。正解係数による全標本上の再構成誤差と境界内存在を評価時に検証。

### 実行方策

baseline direct は既存 run_arm('direct') を新たに実行する。

cascade はまず既存 run_arm('staged_random') を実行する。既存規則で選ばれた最終深さ 3 の fit が validation の両閾値を満たせば、その fit を早期受理する。満たさなければ run_arm('direct') を実行し、direct の選択をそのまま最終選択とする。fallback 後に二つの component の間で選び直さない。受理判断に test・外挿・教師係数を使用しない。

baseline direct と fallback direct は同じ seed で別々に実計算する。結果を共有して時間を省かない。両者の全 fit 係数・選択・nfev/njev の一致を検証する。fitter に渡す引数は観測データと再現用 identity だけである。

実行順は (index // 2) の偶奇で切り替える。両方の target 層の内部で baseline 先行と cascade 先行が各 48 関数となり、線形項と順序を交絡させない。

### 費用

各 component は 1216 LS 呼出、24 fits、各 fit 最大 80 nfev。baseline は常に 1 component、cascade は 1 または 2 components。cascade の fallback は 48 fits / 2432 LS の総費用を負担する。

CPU 時間は time.process_time で測定。cascade は最初の component 開始から受理判断・必要時の fallback 終了までを含む。各 component の CPU 時間と経過時間も保存する。教師生成・共通データ生成・保存後の test 評価は双方の比較費用から除く。4 worker の待機・スケジュールの影響を受ける経過時間も補助的に保存する。

LS の列数・深さ、初期候補数、nfev、njev、実測 residual/Jacobian 呼出、打切り回数、clip と rank 縮退数を保存する。同じ呼出回数を同じ FLOP と解釈しない。

## 4. 変数表

| 記号 | 意味（日本語） | SI 単位 | 定義 | 定義域・前提 | 型 |
|---|---|---|---|---|---|
| j | 関数 index | 1 | 固定 seed で生成した対象の識別子 | 0 から 191 | 整数スカラー |
| s | 線形項の有無を表す層 | 1 | index の偶奇 | 0 または 1 | 整数スカラー |
| n_s | 層の関数数 | 1 | 各層で 96 | 正整数 | 整数スカラー |
| B_j, C_j | baseline と cascade の成功指標 | 1 | validation と test の両閾値を満たすと 1 | 0 または 1 | 二値スカラー |
| H_j | 有害な差の指標 | 1 | baseline 成功かつ cascade 失敗 | 0 または 1 | 二値スカラー |
| k_s | 層内の有害な差の数 | 1 | 層内 H_j の合計 | 0 から n_s | 整数スカラー |
| p_s | 層の有害な差の母確率 | 1 | 既定の関数分布と固定アルゴリズムでの発生確率 | [0,1] | 確率 |
| U_s | 層ごとの害の上限 | 1 | 片側 97.5% Clopper–Pearson 上限 | [0,1] | 実スカラー |
| U_H | 等重み母集団の害の上限 | 1 | 二層 U_s の平均 | [0,1] | 実スカラー |
| t_C,j, t_B,j | cascade、baseline の CPU 時間 | s | 関数ごとの process_time の差 | 正値 | 実スカラー |
| μ_C, μ_B | CPU 時間の層別等重み平均 | s | 各層の標本平均をさらに平均 | 正値 | 実スカラー |
| R | 平均 CPU 時間の比 | 1 | μ_C / μ_B | 正値 | 実スカラー |
| R* | paired bootstrap での平均 CPU 比 | 1 | 各層内で関数 index を復元抽出し再計算 | 正値、20000 抽出 | 実標本ベクトル |
| Q_0.95 | 標本の 95 パーセンタイル | 1 | numpy percentile による補間分位点 | R* に適用 | 実スカラー |
| BetaQuantile | Beta 分布の分位点 | 1 | scipy.stats.beta.ppf | 形状母数は正値 | 関数 |

害の指標を H_j = B_j (1 - C_j) とする。k_s = n_s の場合 U_s = 1、それ以外は次で計算する。

\[
U_s = \operatorname{BetaQuantile}(0.975; k_s+1, n_s-k_s),
\qquad U_H = (U_0+U_1)/2.
\]

各層の片側 97.5% 上限が同時に母確率を覆う確率は Bonferroni により少なくとも 95%。同時に覆う場合、等重みの母確率平均も上限平均で覆われる。害を利得で減算しないため、成功率差に対する非劣性より保守的な基準となる。

CPU の主指標は、個別 ratio の平均ではなく、次の平均の比である。

\[
R=\mu_C/\mu_B.
\]

bootstrap は層内で同一 index の cascade と baseline 時間を一緒に抽出する。各層 96 個を復元抽出し、層を等重みで平均し、R* を得る。抽出 20000 回、seed 83003。主判定に Q_0.95(R*) を使用する。個別 ratio の平均と分位点は補助指標として保存する。

**次元チェック：** 害の指標と確率は無次元。CPU 平均の比では秒が相殺される。0.05 と 0.80 はそれぞれ無次元の確率閾値・比の閾値である。

## 5. D：合否

PASS は U_H < 0.05 と Q_0.95(R*) < 0.80 の両方を満たす場合のみ。それ以外は UNCERTAIN とする。この実験では、上限が基準を超えたことだけで劣化を立証したとして FAIL としない。

二つの条件を交差させた判定であり、害の上限と CPU の上限を「二指標同時の 95% 信頼区間」と呼ばない。害の上限は二層の二項モデルの下で保守的な被覆を持つ。CPU percentile bootstrap は近似である。

## 6. C：破れ方・対立仮説

- validation だけで早期受理した fit が test で失敗し、direct が成功する。害の数と false_early_accept_test を分けて記録する。
- fallback が頻繁に起き、先行した staged_random の費用のため全体 CPU が増える。
- 段階的最適化が区間内を近似しても外挿に失敗する。外挿に関する早期受理失敗数も記録するが、主仮説には入れない。
- CPU 差が対象関数やこの実行環境に依存する。別 hardware、別バージョン、雑音、別関数分布への速度保証はしない。

false_early_accept_test は早期受理かつ test 閾値未達。false_early_accept_outer は早期受理かつ outer_pass 未達（区間内の失敗も含む）。これらは baseline 成功を条件としないため harm と同一ではない。

## 7. U：不確かさ・監査

主要な不確かさは、有限個の関数抽出、局所最適化の盆地、有限評価点、特定の擬似乱数・事前分布、CPU 条件の変動に由来する。CPU bootstrap は関数抽出に対する変動を表し、hardware や日次再現性の区間ではない。合成標準不確かさ u_c および包含係数 k は、この実験では定義・推定しない。bootstrap 区間を計量学の拡張不確かさへ読み替えない。

全 fit の係数、初期係数、候補 bank hash、train/validation 誤差、component 選択、受理判断、計算費用、乱数 identity を保存する。独立監査では教師と予測を別実装で再計算し、選択・受理・害・CP 上限・paired bootstrap・ハッシュを照合する。baseline と fallback の一致は独立に二度計算した結果の一致であり、新しい独立標本ではない。

## 8. 出力

- results_cascade_v001/pre_run.json：事前固定、環境、ソース hash。
- results_cascade_v001/frozen_fits.json.gz：192 関数の全 component fits と選択。
- results_cascade_v001/seal.json：評価前の保存結果 hash。
- results_cascade_v001/metrics.csv：各関数の direct と cascade の評価・費用。
- results_cascade_v001/summary.json：全体・層別の成功、外挿、早期受理、害、費用、主判定。

実行は `python3 cascade.py`。本プロトコルの作成時点では新規 192 関数の結果は未取得である。
