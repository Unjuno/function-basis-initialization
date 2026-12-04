# 先行研究と本研究の位置づけ

確認日: 2026-12-05（日本時間）

## 1. 現時点で分かっていること

**文献で確認した事実:** 活性化関数に合わせた重みの初期化、対象信号に応じた周波数帯域の選択、複数の信号から学ぶ初期パラメータには、既に直接関連する先行研究がある。したがって、「活性化関数と初期化を組み合わせる」という着想だけを新規性として扱わない。

**本研究の仮説:** 新しい対象関数の許可された観測値から、その関数に適した活性化関数・基底の組合せと初期化を選択できる可能性がある。さらに、選択や事前学習の計算費用を含めても、開発用関数で選んだ固定設定より有利になるかを検証する。これは未確立の仮説であり、以下の文献が本プロジェクトの選択器の有効性を証明するわけではない。

本表は、目的に直接関係する基礎文献と近い先行研究を一次資料で確認したもの。2026年までの全論文を網羅した系統的レビューではなく、優先権や「世界初」を判断する根拠にはしない。書誌情報は [references.bib](references.bib) に収録した。

## 2. 一次資料で確認した9文献

| 文献 | 確認できる内容 | 本研究での役割と適用範囲 |
| --- | --- | --- |
| Glorot, Bengio (2010), **Understanding the difficulty of training deep feedforward neural networks**, AISTATS. [PMLR](https://proceedings.mlr.press/v9/glorot10a.html) | 活性化の飽和、層を通る活性値・勾配の変化を分析し、初期化法を提案する。 | tanh等の初期化を設計する際の基本比較。対象関数の形から最適な初期化を選ぶ手法ではない。 |
| He, Zhang, Ren, Sun (2015), **Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification**, ICCV. [arXiv:1502.01852](https://arxiv.org/abs/1502.01852) | 整流型活性化の性質を考慮した初期化とPReLUを提案する。 | ReLU系の標準的な比較条件。画像分類での結果だけから、本研究の関数近似での優位性を結論しない。 |
| Pennington, Schoenholz, Ganguli (2017), **Resurrecting the sigmoid in deep learning through dynamical isometry: theory and practice**, NeurIPS. [arXiv:1711.04735](https://arxiv.org/abs/1711.04735) | 指定されたランダムネットワークの仮定のもとで、入出力ヤコビアンの特異値分布と学習を分析する。 | 初期化後の条件数や勾配伝播を調べる理論的背景。有限幅・任意形状・任意データのモデルへ無条件に一般化しない。 |
| Ramachandran, Zoph, Le (2017), **Searching for Activation Functions**, arXiv preprint. [arXiv:1710.05941](https://arxiv.org/abs/1710.05941) | 演算子の組合せから活性化関数を自動探索し、Swish等を評価する。 | 活性化関数の自動発見に直接関係する。既存の活性化を列挙して比較するだけでは、新しい探索原理の実証にはならない。 |
| Sitzmann, Martel, Bergman, Lindell, Wetzstein (2020), **Implicit Neural Representations with Periodic Activation Functions**, NeurIPS. [arXiv:2006.09661](https://arxiv.org/abs/2006.09661) / [論文集](https://proceedings.neurips.cc/paper_files/paper/2020/hash/53c04118df112c13a8c34b38343b9c10-Abstract.html) | 正弦活性化と対応する初期化を用いるSIRENを提案し、信号・導関数・PDE等で検証する。ハイパーネットワークによる事前分布も扱う。 | 活性化と初期化を組にする重要な先例。本実装の単純な正弦レシピをSIRENの忠実な再現とは呼ばない。 |
| Tancik et al. (2020), **Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains**, NeurIPS. [arXiv:2006.10739](https://arxiv.org/abs/2006.10739) / [著者ページ](https://bmild.github.io/fourfeat/) | Fourier入力特徴により有効なカーネルの帯域を変え、低次元回帰で問題に応じた特徴設定を調べる。 | 関数の周波数特性と表現を対応させる先例。固定入力特徴と、学習する内部重みは区別して記録する。 |
| Finn, Abbeel, Levine (2017), **Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks**, ICML. [arXiv:1703.03400](https://arxiv.org/abs/1703.03400) / [PMLR](https://proceedings.mlr.press/v70/finn17a.html) | 複数タスクから、少数の観測と勾配更新で適応しやすい初期パラメータを学ぶ。 | 学習した初期化の基本比較。新しい関数への適応費用に加え、メタ学習費用を別途計上する。 |
| Tancik et al. (2021), **Learned Initializations for Optimizing Coordinate-Based Neural Representations**, CVPR. [arXiv:2012.02189](https://arxiv.org/abs/2012.02189) / [著者ページ](https://www.matthewtancik.com/learnit) | 信号クラスに対して座標ネットワークの初期重みを学び、適合の高速化と部分観測からの再構成を評価する。 | **明確化された研究目標に特に近い先行研究。** 関数群に適した初期値を学ぶという主張だけでは、この研究との差を示せない。 |
| Jagtap, Kawaguchi, Karniadakis (2020), **Adaptive activation functions accelerate convergence in deep and physics-informed neural networks**, Journal of Computational Physics. [DOI:10.1016/j.jcp.2019.109136](https://doi.org/10.1016/j.jcp.2019.109136) | 学習可能な活性化スケールを用い、滑らかな関数・不連続関数・PDE等の近似を調べる。 | 連続的な活性化パラメータの適応を比較する先例。離散的な「元素」が必要だという証拠ではない。 |

書誌上の注意: 最後の文献の [arXiv:1906.01170](https://arxiv.org/abs/1906.01170) はJagtapとKarniadakisの2名による2019年版。ここではKawaguchiを含む3名の著者による2020年の雑誌版を引用する。Learned InitializationsのarXiv番号は **2012.02189** で、2020年のプレプリントと2021年の会議発表を混同しない。

## 3. 最も近い先行研究との差をどう検証するか

Learned Initializationsは、信号クラスに合う初期重みを学ぶという目的を既に扱っている。Fourier Featuresは、対象に合わせて表現の帯域を選ぶ考えを既に扱っている。SIRENは、正弦活性化と初期化を組として設計している。これらを踏まえ、本研究では次の項目を**提案・検証予定の貢献**として扱う。

1. 対象関数の観測から得られる情報と、選択する活性化・局所パラメータ・初期化の関係を、再現可能な条件表として記録する。
2. 開発用関数で選択した固定設定、対象ごとの検証データを使う探索、低コストの選択器を比較する。
3. 未使用の関数と評価点に対して、誤差・学習の進行・失敗率・探索を含む計算費用を報告する。
4. 混合が単一の構成要素より有利になる条件と、有利にならない条件の両方を記録する。

現在の幅32の比較実装は、同じパラメータ数で活性化と初期化の違いを見るための小規模な実験である。単純な正弦レシピは独自に定義した比較条件として記載する。SIREN、メタ学習、Fourier Featuresを忠実に再現したとの主張や、それらを上回ったとの主張は、この実装だけでは行わない。

「元素」は候補を整理する作業上の呼称とする。有限個であること、他の候補に分解できないこと、異なるネットワーク間で同一であることは未証明。連続的なスケールや混合比で説明できる可能性も残す。

## 4. 比較実験に関係する具体的な注意

Learned Initializationsの[補足資料](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Tancik_Learned_Initializations_for_CVPR_2021_supplemental.pdf)は、初期化によって適した最適化法が変わるため、検証集合で最適化法とハイパーパラメータを調整したと説明している。実験の一部では、学習した初期化にSGD、標準のランダム初期化にAdamが適していた。

したがって、最適化法を固定した比較は「指定した最適化法・予算の下での結果」と解釈する。固定条件による因果的な比較と、各方式を公平に調整した実用上の比較は、異なる問いとして実験記録を分ける。

本研究の実験設計上は、次の区別も明示する。

- 関数ごとの解析式・真の周波数・クラスラベルを選択器に渡す場合は、観測値だけを使う方式と分けてオラクル条件として扱う。
- 同一関数の点を分ける評価と、関数自体を分ける評価を区別する。前者だけでは新しい関数への選択規則の汎化を示せない。
- 学習更新回数、パラメータ数、実時間を別々に記録する。同じ更新回数であっても、異なる活性化の計算費用は同一とは限らない。
- 複数の乱数シードは各関数内の反復として扱う。評価点やチェックポイントを独立した関数の数に数えない。

## 5. 関連する3分野

| 分野 | この研究との接点 | 転用の候補 |
| --- | --- | --- |
| 数値解析・関数近似 | 対象の滑らかさ、周波数、局在性に応じた基底の選択 | 信号圧縮、補間、PDEの解の近似 |
| 最適化・ランダム行列理論 | 初期化、勾配伝播、ヤコビアンの条件と学習の進み方 | 学習初期の診断、発散や停滞を避ける初期化 |
| メタ学習・統計的実験計画 | 関数間の転移、選択器の評価、探索費用と不確かさ | 新しい計測対象への適応、費用制約下の自動設定 |

次の検証課題: **少数の観測から設定を選ぶ費用まで含めたとき、選択器は開発用関数で選んだ固定設定に勝てるか。**
