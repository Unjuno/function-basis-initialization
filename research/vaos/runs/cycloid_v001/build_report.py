"""Build the Japanese research report from immutable experiment records."""
from pathlib import Path
import csv, json, hashlib
import numpy as np

B=Path(__file__).resolve().parent
N=B/'cycloid_study'
s=json.loads((N/'summary.json').read_text())
timing=json.loads((N/'serial_timing_summary.json').read_text())
toy=json.loads((B/'toy/summary.json').read_text())
protocol=json.loads((N/'protocol.json').read_text())
names={'relu':'ReLU＋GD','leaky_relu':'Leaky ReLU','softplus':'Softplus',
       'quadratic_smooth':'二次式による平滑化','hermite_matched':'端点・傾きを揃えた三次式',
       'cycloid_arc':'サイクロイド弧の活性化','cycloid_ease':'サイクロイド運動則の活性化',
       'momentum':'ReLU＋モメンタム', 'loss_cycloid_half':'損失変換・正則版',
       'loss_cycloid_exact':'損失変換・厳密サイクロイド版',
       'coordinate_cycloid_half':'重みの座標変換・正則版',
       'lr_cosine':'角度基準の学習率＝余弦減衰',
       'lr_cycloid_x':'横座標基準の学習率'}

parts=[r'''# VAOS Cycloid Interpretations v001 — サイクロイドは学習を速めるか

実行・報告日：2026-12-12（Asia/Tokyo）

## 1. 〈本論〉

### 1.1 結論

**4通りの解釈を7つの具体的なサイクロイド由来方式にし、通常の対照とともに実行した。今回の小規模・合成課題では、いずれも「20%以上の到達速度改善と最終精度の維持」を安定して満たさなかった。** サイクロイド固有の学習高速化、または新しい元素の発見を認定する結果ではない。

一方、通常のモメンタム法は同じ比較で改善を示した。これは「更新の力学を設計する」という方向が検証可能であることを示す。本研究だけで普遍的な最良方式を特定したわけではない。

**数学的事実**：重力下でサイクロイドが速いことから、勾配降下でも速いことは導けない。同じ始終点・同じ二本の曲線で、重力下ではサイクロイドが6.45%速く、過減衰勾配流では10.64%遅くなる有限時間の反例を導出・数値確認した。証明は後半に全文を収録する。

**今回の実測**：ニューラルネットワーク13方式、2次元最適化7方式。主実験3,064適合、うち確認記録1,672。適合数は統計的な独立標本数ではない。NNは4固定課題×16seedの64条件で、主要な推測単位は16個のseedブロック。toyは5固定課題×24開始条件の120条件。

**未確認**：実データ、大規模・深層モデル、GPU・コンパイル済み実装、学習可能な形状パラメータ、全ての可能なサイクロイド設計。今回の結論は選んだ定義と予算の範囲に限る。ユーザーの実際のReLUネットのコード・データは使用していない。過去のVAOS 77係数モデルの再実験でもない。

### 1.2 解釈を分ける

| 解釈 | 実際に変更したもの | 比較対象・識別方法 |
|---|---|---|
| 活性化の角を曲線にする | 本物のサイクロイド弧、サイクロイド運動則から作る平滑活性化 | ReLU、Leaky ReLU、Softplus、二次平滑化、端点・傾きを一致させた三次Hermite |
| 損失の高さを変形する | 損失値の単調変換。正則版と導関数ゼロを許す厳密版 | 同じ損失依存学習率との更新一致を照合 |
| 重み空間の座標を変える | 各重みのサイクロイド的再パラメータ化 | 同じ実効初期重みから開始。特異版は停止反例も検査 |
| 学習の進行速度を曲線に合わせる | 角度基準、横座標基準の二つの学習率減衰 | 学習率倍率の離散平均を1に正規化。角度基準は既知の余弦減衰 |

「全て」とは、上の定式化した4解釈を全て実行したという意味であり、無限に存在する曲線変形・ネットワーク構造を網羅したという意味ではない。

![入力グラフ、活性化、実際の損失面、物理反例](figures/geometry_and_counterexample.png)

### 1.3 測定条件

| 項目 | ニューラルネット実験 |
|---|---|
| 課題 | 2入力の滑らかな三角関数、2入力のReLU折線、8入力の相互作用、2入力の高周波振動 |
| モデル | 隠れ層1層・幅24、線形の1出力、biasあり |
| 学習係数 | 2入力で97個、8入力で241個。同一課題内の全方式で同じ数 |
| データ | train256、validation256、test1,024。独立な一様入力。教師はノイズなし |
| 標準化 | 教師の平均・標準偏差はtrainだけから計算 |
| 更新 | float64、全バッチ256、600更新、10更新ごとにvalidation計測 |
| 開発 | 4seed、学習率4候補。各課題・方式で同じ16試行予算 |
| 学習率の選択 | 開発の目標到達更新数中央値を優先。未達は601。tieは最終validation MSE、さらにtieは小さい学習率 |
| 確認 | 未使用16seed。学習率を再調整せず適用 |
| 初期値 | 同じ行列を各活性化に使用。活性化間では初期出力は異なる。ReLUの更新方式比較は同じ実効重みから開始 |
| CPU | AMD EPYC 9V74、観測2.596152 GHz、クロック固定なし |
| ソフトウェア | Python3.12.16、NumPy2.3.5、SciPy1.17.0、OpenBLAS0.3.30、float64 |
| 並列条件 | 主適合は4プロセス・各BLAS1スレッド。時間比較は別途1プロセス・BLAS1で実行 |
| 時間測定 | 各方式×4課題で同じseedを5反復。600更新の学習ループ、定期validation込み。初期化・最終testは別列 |

活性化の幅は0.5に固定し学習させていない。逆関数は正則区間で6回のNewton更新、ReLUの0での微分は0。厳密損失変換の小さい係数は `2*sin(loss/(2*scale))**2` で計算して桁落ちを避けた。GPU、float32、量子化、特殊カーネルに結果を外挿しない。

### 1.4 主結果：対応比較

誤差比は同じ課題・同じseedで候補の最終test MSEをReLUのMSEで割り、その64個の比の中央値を取ったもの。1未満が改善。課題を混ぜたMSE中央値同士の割り算ではない。

時間比は各課題の5反復の中央値をReLUで割り、4課題間で中央値を取ったもの。各方式の1更新当たりの算術量は同一ではない。到達数はvalidationの正規化MSEが0.1以下になったrun数。

| 方式 | 対応test MSE比・中央値 | 目標到達数 / 64 | 600更新の時間比・中央値 |
|---|---:|---:|---:|
''']
for m,v in s.items():
    parts.append(f"| {names[m]} | {v['paired_test_mse_ratio_median']:.3f} | {v['validation_hits']} | {timing['aggregate'][m]['median_cost_ratio_to_relu']:.2f} |\n")
parts.append(r'''
**解釈**：本物のサイクロイド弧は対応誤差を中央値で約34%増やし、この数値逆関数実装の時間は約13.2倍だった。端点・傾きを揃えた三次関数より有利な結果も得ていない。平滑化や曲率の配置が特定課題で有効な可能性は残るが、今回の候補を採用する根拠はない。

時間比13.2倍は実装依存である。サイクロイド一般に13倍の計算が必須という下界ではない。今回のニューロン数・CPU・NumPy・Newton逆解に関する測定であり、補間、近似式、コンパイル、GPUによって変わり得る。

**部分的な改善も隠さない**：滑らかな2入力課題では余弦減衰の目標到達中央値235更新、ReLUの一定学習率375更新だった。ただし到達数は13/16対14/16で、他課題と精度維持を含めた主要判定は通らない。toyの2 ReLUでは横座標基準の学習率が1更新に到達した例群があるが、初期学習率が基礎値の約4倍になる効果との分離ができていない。

![対応誤差と計算時間](figures/paired_results_and_cost.png)

### 1.5 課題別の結果

各欄は最終test MSEの16seed中央値。課題ごとの出力はtrainで標準化している。

| 方式 | 滑らかな2入力 | 折線2入力 | 相互作用8入力 | 高周波2入力 |
|---|---:|---:|---:|---:|
''')
for m,v in s.items():
    parts.append('| '+names[m]+' | '+' | '.join(f"{v['per_task'][t]['median_test_mse']:.6f}" for t in ['smooth2','hinge2','interaction8','oscillation2'])+' |\n')
parts.append(r'''
相互作用と高周波は多くの方式で目標未達である。未達を落として成功例だけの速度を比較してはいない。ただし未達を601にした代理値は、真の収束時間ではない。到達の計測間隔が10更新なので、細かな速度差を分解できない。

![4課題の学習曲線](figures/learning_curves.png)

帯はReLU、サイクロイド弧、モメンタムの25–75パーセンタイル。線は各方式の中央値、破線は共通の目標MSE0.1。

### 1.6 H / T / D / C / U

| 項目 | 定義と今回の結果 |
|---|---|
| H：反証可能仮説 | 固定した4課題をまとめたseedブロックで、候補がReLUより目標到達の更新数を幾何平均で20%以上減らし、最終test MSEの幾何平均を悪化させることなく達成する確率が50%を超える |
| T：最小検証 | 確認16seed、各4課題。600更新で固定停止、逐次有意性停止なし。開発と確認を分離 |
| D：合否 | 8比較を見込んだBonferroni補正を用いるexact Clopper–Pearson片側区間。成功率下限が50%超でPASS、上限が50%未満でFAIL、それ以外UNCERTAIN |
| C：対立説明 | 平滑化だけの効果、実効学習率の違い、初期出力の違い、選択した幅や有限学習率グリッド、課題に合う表現、単なる前処理、CPU実装コスト |
| U：不確かさ | 4固定課題から一般課題への外挿不可。16seedは小さい。時間は5反復の中央値・範囲で報告し、ランダム変動と系統誤差を無理に一つに合成しない。合成標準不確かさu_cのモデルは未同定、拡張係数kは未設定。二項信頼区間に正規近似のk=2を混ぜない |

到達比には0更新到達に備える0.5の共通加算を使う。最終的に発散したrunは、途中で一度閾値を下回っていても失敗扱い。この定義と区間計算を確認結果を見る前に固定した。ローカルな事前固定であり、第三者機関への事前登録ではない。

| サイクロイド由来候補 | 成功seed / 16 | 補正片側上限 | 判定 |
|---|---:|---:|---|
''')
for m in protocol['cycloid_candidates']:
    v=s[m]
    parts.append(f"| {names[m]} | {v['success_seed_blocks']} | {100*v['adjusted_one_sided_upper']:.2f}% | {v['screening_verdict']} |\n")
parts.append(f"\n通常モメンタムは14/16成功、同じ補正をかけた片側下限{s['momentum']['adjusted_one_sided_lower']*100:.2f}%でPASSだった。対照の改善を新規サイクロイド元素と認定してはいけない。今回のFAILはこの複合仮説と設定に関するもので、全てのサイクロイド使用法の不可能性を意味しない。\n")
parts.append(r'''
### 1.7 2次元の追加検証

3種類の条件数を持つ回転二次形式、Rosenbrock、2個のReLUのbiasだけを学習する損失を比較した。各24seed・600更新。二次形式とRosenbrockは初期損失の1万分の1、2 ReLUは10分の1を目標とする。

このtoy実験は別の事前固定プロトコルで、開発の最終相対損失を優先して学習率を選んだ。浮動小数点の精度床まで到達する簡単な問題では、これが速度に最適な選択ではないため、主記録を保持し、速度優先の事後感度解析を追加した。感度解析は同じ確認seedの再使用であり、独立な確認ではない。

| 方式 | 条件数1 | 条件数10 | 条件数100 | Rosenbrock | 2 ReLU |
|---|---:|---:|---:|---:|---:|
''')
toy_names={'gd':'GD','momentum09':'モメンタム','loss_cycloid_r05':'損失変換・正則版',
           'loss_cycloid_r1':'損失変換・厳密版','coordinate_cycloid_r05':'座標変換・正則版',
           'schedule_theta':'角度基準LR','schedule_x':'横座標基準LR'}
for m,n in toy_names.items():
    v=[next(q for q in toy['summaries'] if q['task']==t and q['method']==m)['median_censored_hit_step'] for t in ['quadratic_k1','quadratic_k10','quadratic_k100','rosenbrock','two_relu_bias']]
    parts.append('| '+n+' | '+' | '.join('未達' if x==601 else f'{x:g}' for x in v)+' |\n')
parts.append(r'''
表の「未達」は代理値601の中央値で、600更新で打ち切ったことを示す。全seed未達という意味とは限らず、到達数はtoy/summary.jsonに保存した。

速度優先の感度解析では、条件数100のモメンタムの中央値は43.5更新、GDは172更新だった。詳細はtoy/REPORT.mdとspeed_sensitivity_summary.json。学習率スケジュールの初期倍率は角度型2倍、横座標型約4倍なので、一部の速さは大きな最初の一歩でも説明できる。

### 1.8 ERROR CHECK：実装と記録

| 照合項目 | 結果 |
|---|---|
| 活性化7方式の有限差分 | 最大絶対差3.59×10⁻¹⁰以下 |
| 手書きネット勾配・1,708座標 | 最大scaled差4.45×10⁻¹⁰ |
| 13方式の30更新を別実装と比較 | パラメータ差6.00×10⁻¹⁵以下 |
| サイクロイド座標の逆写像 | 最大残差3.56×10⁻¹⁵ |
| 損失変換と等価な可変LR | 軌道差6.66×10⁻¹⁶ |
| 保存NN832モデルのtest MSE復元 | 記録値との差0 |
| 保存toy840最終座標・35軌跡 | 損失復元差0 |
| 52個のNN設定選択・主要統計 | 独立再集計と一致 |
| 明示した実装検証条件 | 66/66 PASS |

保存モデルの予測再評価は元のpredictを再使用している。活性化、勾配、逆解、更新、集計は別の計算と照合したが、外部研究者・外部環境での完全再現ではない。

toyの最終JSON出力でNumPy boolのシリアライズエラーが発生した。全適合CSVと軌跡は保存済みだったため、再適合せず集計だけを復旧した。経緯はtoy/recovery.mdに残した。NN学習に中断・欠損はない。

### 1.9 再現とファイル

必要パッケージはrequirements.txt。ZIPを展開して次を実行する。ネットワーク取得や外部データを必要としない。既存結果は再実行で上書きされるため、元のZIPは保持する。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cycloid_study/nn_experiment.py --workers 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python toy/run_toy.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python toy/speed_sensitivity.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validation/validate_production.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validation/audit_results.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cycloid_study/benchmark_serial.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python make_figures.py
```

コード、全CSV、選択記録、保存重み、理論、プロトコル、環境、検証器、図、manifestを同梱する。浮動小数点の丸めとBLAS実装が異なる場合は完全一致を要求せず、明示した数値許容差で比較する。時間値の再現は保証しない。

## 2. 〈応用・転用例〉

| 分野 | 今回の結果から移せる考え方 | 限界 |
|---|---|---|
| 古典力学・最適制御 | 曲線だけでなく速度を決める運動法則と予算を明示する。学習にも慣性・減衰の設計を持ち込む | 重力の最速性をそのままニューラルネットへ移植しない |
| 数値最適化・微分幾何 | 座標変換が誘導する計量とJacobianの条件を調べる。特異点を避け、方向別の条件数を制御する | 一つの固定した対角変換が全問題に有利とは限らない |
| 機械学習・統計実験設計 | 表現能力、更新数、1更新の計算費用、汎化誤差を別々に測る。対応比較と独立seedを使う | 小さい合成課題は実用ネットの代用として不十分 |
| VAOSの機能空間探索 | パラメータの見た目より、同じ関数変化を起こす更新の計量を評価するという既存の方向へ接続できる | この接続自体は次の研究仮説であり、今回の新規元素認定ではない |

最短の次段階は、目的を「一定精度までの実時間短縮」に固定し、必要な能力を「曲率の推定・更新の安定化・費用の計測」とすること。現在地は、素朴なサイクロイド形状仮説を切り分けた小規模検証である。実際のネットを対象に、既存のモメンタム・適応的更新を基準として、曲率に合わせる制約付き前処理を次の候補にする。新しい形を先に決めて成功を期待する根拠は今回得ていない。

## 3. 〈次に考える問い〉

**速くしたい対象は「損失面の見た目」か、それとも「同じ目標誤差に到達するまでの総計算時間」か。後者を目的とすると、曲線の形、方向別の曲率、慣性のどれを学習すべきか。**

## 4. 数学的証明・全変数表

以下は別途レビューした理論文書の全文。実験値と理論上の反例を混同せず読む。

''')
theory=(B/'theory_review.md').read_text()
# Keep all proofs while nesting the independent review beneath this report.
theory='\n'.join('#'+line if line.startswith('#') else line for line in theory.splitlines())
parts.append(theory)
parts.append(r'''

## 5. 追加の一次文献

- Glorot, Bordes & Bengio. *Deep Sparse Rectifier Neural Networks*, AISTATS 2011. https://proceedings.mlr.press/v15/glorot11a.html
- Loshchilov & Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts*, ICLR 2017. https://arxiv.org/abs/1608.03983 。本実験の角度型は余弦減衰を使うが、warm restartを含むSGDR全体を再実験したわけではない。
- Putland. *The cycloid as brachistochrone: A one-page proof, from first principles, without calculus*, 2025, arXiv preprint. https://arxiv.org/abs/2507.22548 。本報告の過減衰反例は自己導出で、この文献がNN速度を支持するわけではない。
- Amari. *Natural Gradient Works Efficiently in Learning*, Neural Computation 10(2), 1998. https://doi.org/10.1162/089976698300017746 。座標・計量という関連研究であり、今回のサイクロイド変換を自然勾配と同定しない。

## 〈50字超要約〉

サイクロイドを活性化、損失変換、重み座標、学習率の4通りに分けて検証した。今回の7候補は複合的な高速化条件を満たさず、通常モメンタムが改善した。重力で最速の形が勾配降下でも最速になる推論は、有限時間の反例によって否定できる。
''')
(B/'VAOS_Cycloid_v001_report.md').write_text(''.join(parts))
(B/'requirements.txt').write_text('numpy==2.3.5\nscipy==1.17.0\nmatplotlib=='+__import__('matplotlib').__version__+'\nthreadpoolctl=='+__import__('threadpoolctl').__version__+'\n')
ledger={'primary_fits':3064,'primary_confirmation_records':1672,
        'network':{'development':832,'confirmation':832,'fixed_tasks':4,'confirmation_seeds':16,'seed_blocks_for_inference':16},
        'toy':{'development':560,'confirmation':840,'fixed_tasks':5,'confirmation_starts_per_task':24},
        'additional_fits':{'toy_speed_sensitivity_same_cases':840,'toy_trajectory_repeats':35,
                           'network_serial_timing_repeats':260,'timing_warmups':13,'independent_short_update_checks':26},
        'warning':'Additional fits and numerical checks do not increase independent statistical sample size.'}
(B/'experiment_ledger.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2))
print('report generated', (B/'VAOS_Cycloid_v001_report.md').stat().st_size,'bytes')
