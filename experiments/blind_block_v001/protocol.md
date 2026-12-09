# blind-block-v001：学習済み教師の事前指定ポートにおける機能圧縮

## 1. 目的と主張の範囲

学習済みネットワーク内の専有するスカラー部分関数を、その入力・出力観測だけから小型の活性化構成へ近似変換し、元の下流を固定した状態で機能を保存できるかを検証する。位置・ポート・スカラー性は設計者が先に指定する。未知ネットワークから部位そのものを自動発見する実験ではない。教師は人工関数を実際にend-to-end学習し、教師の元重みを複製して冗長化する構成は使わない。

一次仮説は、指定した同分布の独立教師集団で、warm_fitによる有限点機能保存と50%以上の保存量削減の同時成功率が50%を超えること。初期値再利用の優越性、係数の共同構造、未学習関数群、域外、計算費用は別の事前指定副次・探索的結果として扱う。閾値は本研究の実用的判定基準であり、普遍定数や文献で保証された最適値ではない。

## 2. 対象とデータ分離

| 項目 | 固定値 |
|---|---|
| 開発教師 | gated/windowed/phase/softplusの各8、計32独立課題・教師 |
| 一次確認 | 同4群の各32、計128独立課題・教師 |
| 未学習関数群 | doublephase/chirpの各16、計32。探索的 |
| 教師block | ReLU/sin/tanh/Gaussianを各4含む平行16ユニット＋アフィンバイパス、50学習係数 |
| 教師下流 | 7格納係数。教師学習前に設定し、教師学習時・置換時とも固定 |
| 教師学習 | [-2,2]の256中点。正規化人工targetへfull networkをTRFで適合、解析Jacobian、最大300残差評価、係数±12、1開始 |
| 圧縮観測 | [-2,2]の96訓練中点＋独立一様96検証点 |
| 最終評価 | 同区間512層別jitter点、域外[-4,-2)と(2,4]各256点。全選択固定後に生成 |
| 正規化 | blockは96訓練出力の平均/std。fullは同じ96点の元教師full出力の平均/std。std下限1e-12 |

各課題は新しい潜在target係数と教師学習乱数を持つ。初期値反復、評価点、同じ係数の再計算を独立教師数へ足さない。教師の学習不足・上限停止・低分散・圧縮失敗を事後除外しない。教師targetへの学習品質も全件報告する。生成範囲、専用SeedSequenceラベル、透明な生成器はteachers.pyに固定する。

適合器へ渡すのはid/fit_seed/x/y/xv/yv/mu/sdの8キーだけ。idとfit_seedは教師生成乱数から独立したストリームで、不透明なIDを使う。設定もfitting/thresholds/arms/scramble_seedだけに縮小し、教師構造・重み・個体群ラベル・教師生成seed・下流係数・評価点は渡さない。fitter.pyはteachers.pyをimportせず、教師ファイルを読まない。共有環境での暗号学的秘匿や、人間が生成分布を知らない盲検を主張しない。根拠は検査できる関数引数・読込依存・固定順序である。

## 3. 候補集合と初期値の対照

候補は39。アフィン1、単体4、非順序平行ペア10、順序付き直列ペア16、同活性化の平行3ユニット4、平行4ユニット4。ReLU/sin/tanh/Gaussianという同じ基本演算を使い、積など新しいプリミティブは追加しない。スカラー係数は2～14。直列の2段目は入力スキップを持つ。全構成に出力アフィンバイパスがある。ノード順は適合前に固定し、学習後に係数との対応を壊すグラフだけの正準化をしない。

開発32教師それぞれ、38非線形候補×3開始、最大120残差評価で適合する。各教師・各構成の検証リスク最小の係数1件を採用し、構成ごとに32ドナーを保持する。成功した教師だけに限定しない。ライブラリ・元係数・raw座標へ戻した係数・全開発適合を固定してから確認教師を作る。

| arm | 構成ごとの32初期候補 | オンラインの処理 |
|---|---|---|
| warm | 独立開発教師の学習済み内部係数 | 訓練のみで出力LS、訓練MSE上位2から全係数適合 |
| cold | 通常の乱数内部係数 | 同じ32候補・同じLS・同じ上位2・同じ最適化 |
| scrambled | warmの内部係数列を列ごとに独立並べ替え | 周辺分布と候補数を維持し、同じ処理 |

出力の初期校正は非有界線形LS後に係数を境界内へclipする。これは有界LSの厳密最適解とは呼ばない。出力LS後の全32係数・訓練誤差・順位・採用indexを保存する。候補順位へ検証値を使わない。各armの非線形fitは38構成×2開始=76、全arm228/教師。アフィン候補は各armでLS1回のみ。最大80残差評価、解析Jacobian、有界TRF、係数±20、停止許容値1e-9、float64。境界は正規化座標の最適化係数へ適用し、生出力へ戻した配備係数を同じ境界へ拘束しない。

最終選択は局所検証で行う。RMSE0.01以下かつ最大絶対誤差0.05以下の候補があれば、最小スロット、次に閾値規格化リスク、次に保存順。なければ最小リスク、次にスロット、保存順。各armで最適化後fitと最適化前fixedを別々に選ぶ。fixedは内部係数を移植し出力だけ校正した条件で、追加の非線形学習をしない。すべて同じ上位2候補集合を用いる。

## 4. 配備モデルと介入

| 条件 | 処理 | 解釈 |
|---|---|---|
| 元教師 | 参照blockとfullを計算 | 比較起点 |
| 除去 | blockを96訓練出力の平均へ置換 | 対象経路への依存の検査 |
| sham | 元のblockを元の下流へ戻す | 実装検査。元素の証拠数へ加えない |
| 圧縮候補の再注入 | 各選択モデルでblockを完全置換し、下流は同じ7係数 | 機能圧縮 |
| 無関係候補 | warm_fitが選んだ同構成の開発ドナーを一様に1件選び、無調整でraw係数を注入 | 小さいモデルなら何でも回復する、という対立説明の検査 |

無関係候補はdefault_rng(SeedSequence([fit_seed,901]))で選び、元ID・raw係数を評価前sealに保存する。全下流係数のSHA-256は一致させる。下流再学習は行わない。除去後の圧縮候補再注入は直接置換と同じ関数であり、別の独立実験・追加適合に数えない。

blockの最終出力層はアフィンなので、平均・stdを出力係数とbiasへ厳密に折り込む。配備ファイルは候補graph/係数/元headだけを持ち、教師block・生成器・観測配列・ドナーライブラリを保持しない。別のstandalone decoderで推論を検査する。

数えるのは、全体の格納スカラー数（teacher50+head7=57、student2～14+head7=9～21）、float64係数bytes、canonical JSON全体のbytes。JSONにはgraph metadataも含む。実行プログラム・Python/BLAS runtimeは両者に共通する依存として別扱いで、これを含むアプリ全体の50%削減とは呼ばない。係数数が小さいことは候補集合の設計上満たされる条件で、近似精度の独立した証拠ではない。速度・演算費用とは別に扱う。

## 5. H / T / D / C / U

**H**：開発と同じ4群を等重みとした新規教師集団で、warm_fitの圧縮・機能保存成功確率が50%を超える。

**T**：開発32、一次128、未学習群32を固定し、全件完了で停止する。確認結果を見た閾値・候補・開始数・seed変更・標本追加はしない。教師学習が悪くても除外しない。全結果を保存する。

**D（個体）**：局所の検証・内側評価、下流fullの検証・内側評価のすべてで、訓練尺度による正規化RMSE0.01以下かつ最大誤差0.05以下。さらに全体の格納スカラー比とcanonical JSON byte比がともに0.5以下。下流不変・独立配備可能であることを検算する。域外は一次判定に含めない。

**D（集団）**：4群それぞれ32件の二項成功数から、片側98.75% Clopper–Pearson下限・上限を計算し、それぞれ等平均する。各側についてunion boundで少なくとも片側95%の保守的境界となる。平均下限が0.5より大ならPASS、平均上限が0.5より小ならFAIL、他UNCERTAIN。複数のモデルから最良の一次方式を事後選択しない。

副次はwarm_fit対cold_fit、warm_fit対scrambled_fit、warm_fixed対cold_fixed、warm_fit対warm_fixedの対応成功率差。4群内復元抽出20,000回の等重みbootstrap、95%百分位、seedはconfig.bootstrapに比較順の0～3を足す。実用差5ポイントも示すが、多重性未調整の探索的比較であり、一次PASSと混同しない。全方式・全群・域外・個別構成は全件報告する。

**C**：人工的に指定したスカラーポート、教師自体の学習不足、候補の表現力と探索数、局所解、有限点間の見逃し、分布変更、ライブラリの偶然性、固定係数対照の有利不利で破れる。coldと同等なら、圧縮が成功しても学習済み初期値の優越は示せない。

**U**：固定したライブラリに条件付けた教師課題の標本不確かさ、教師最適化・有限予算・浮動小数点・BLAS・共有CPUを分ける。信頼区間は物理計測の合成標準不確かさではない。測定モデルを定めないため合成標準不確かさと包含係数は設定しない。

## 6. 費用・環境・保存

Python3.12、NumPy2.3.5、SciPy1.17.0、threadpoolctl3.6.0、CPU float64、4worker、BLAS/OMP/MKL各1。CPU型・非固定クロックのsnapshot・NumPy/SciPy両BLAS・整数ABI・実thread数をpre_runへ記録する。教師残差256点、student残差96点。教師学習、ライブラリ構築、初期bankのLS/探索、非線形適合、選択、全処理wallを別に残す。全失敗・上限停止を費用から除かない。nfevと実関数呼出しとCPUを区別する。

開発student非線形適合3,648、確認student非線形適合36,480、合計40,128。教師学習192適合を別記。affineのLSはこれらの非線形適合数に入れない。初期bankは確認160×3×38×32=583,680候補の校正・評価で、全候補係数を保存する。

prepare→library seal→fit→teacher/fit seal→evaluateの順序を強制。pre_runのcore source hashを毎段階確認し、既存出力へ上書きしない。全teacher係数、観測、全candidate p0/p、全bank、選択、単独配備モデル、評価raw予測、CSV、統計、SHA-256を公開する。保存係数の検算と最適化の再実行を分ける。公開Gitによる固定の有無・実際のコミット時刻は証拠として記録し、ローカル日時だけを外部事前登録と呼ばない。

## 7. 数学と一次資料

式の変数表・完全証明・正規化の単位確認はtheory.mdに置く。下流はblockへの微分が1以上かつ1.9以下となる設計なので、飽和により局所誤差を完全に隠す機構を避ける。ただし正規化尺度の比は別に考慮し、局所・full両方を実測する。

- Hinton et al., Distilling the Knowledge in a Neural Network, arXiv:1503.02531. https://arxiv.org/abs/1503.02531
- Romero et al., FitNets: Hints for Thin Deep Nets, arXiv:1412.6550. https://arxiv.org/abs/1412.6550
- Finn et al., Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks, ICML2017. https://proceedings.mlr.press/v70/finn17a.html
- Clopper & Pearson (1934), DOI:10.1093/biomet/26.4.404. https://doi.org/10.1093/biomet/26.4.404

教師出力・内部表現による学習は既存蒸留と関連する。今回、更新後誤差をメタ目的として初期値自体を訓練しないためMAML型メタ学習とは称さず、ドナー内部係数の再利用と呼ぶ。

English summary: This prespecified synthetic experiment compresses an exclusively owned scalar block inside trained teachers while freezing their downstream computation. It compares donor, random, and marginal-preserving scrambled initialization banks with equal online search and optimization budgets. Its primary endpoint is finite-point local and downstream fidelity together with actual per-model storage reduction. It does not discover port locations, certify continuous-domain equivalence, or establish universal parameter elements.
