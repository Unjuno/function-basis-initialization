# VAOS Curvature v002 — 適応曲率キャッシュと行サブサンプリング

## 結論
単一スレッド BLAS で再測定した事前固定確認24乱数種・4課題・7方式・2反復（1,344適合）において、適応キャッシュ、64行近似＋適応キャッシュの両方は主成功条件0/24（片側97.5% Clopper–Pearson上限14.2474%）。今回の実装と課題分布ではFAIL。幅96の補足224適合は探索的。新規元素認定0件。

## 重要な訂正
初回実行では NumPy OpenBLAS が5スレッド、SciPy OpenBLAS が1スレッドで起動していた。初回データ・集計・検証結果を initial_threads/ に保存。プロセス起動前に環境変数を明示して両BLASを1スレッドに固定し、同じ乱数種・アルゴリズム・設定で全適合を再実行した。二つの実行は同一乱数種であり独立標本数を増やさない。初回は参考、ルート直下の結果が主結果。ハッシュ照合によって事前固定コード・プロトコルの不変を確認した。

## 主結果（4課題で幾何平均した比を24乱数種間で中央値集計）
|方式|打切り込み到達時間比|最終テストMSE比|到達数/96|成功/24|
|---|---:|---:|---:|---:|
|毎更新全GN|1|1|64|対照|
|固定10|1.43026|0.82708|64|0|
|適応全GN|1.02204|0.94499|64|0|
|64行毎更新|1.31347|1.07055|60|0|
|64行固定10|1.92573|0.85088|64|0|
|64行適応|1.39124|1.08083|60|0|
|Adam|1.90445|3.80538|59|0|

目標正規化検証MSE 0.1、55 msで打切り。成功条件は時間比≤0.8、誤差比≤1、両反復で到達した課題数が対照以上、数値破綻なし。一次比較は適応全GN・64行適応の2方式。その他は記述比較。

幅96（385または961パラメータ）では、64行毎更新は打切り時間比0.83556、誤差比1.28438、到達19/32（全GN16/32）。64行適応は0.85237、1.28222、18/32。小規模で短時間の補足実験なので採用根拠にはしない。

## 再現手順
Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, pandas, threadpoolctl。AMD EPYC 9V74、観測2.596GHz（非固定）、float64、全バッチ256、NumPy/SciPy OpenBLAS 0.3.30各1スレッド。CPUの実時間は環境依存。元の出力を残すには別ディレクトリに展開して実行する。環境記録を新規取得するには既存environment.jsonを削除する。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c frozen.sha256
python -c 'import numpy,scipy.linalg; from threadpoolctl import threadpool_info; print(threadpool_info())'
python run.py confirm 0 24
python run.py wide 0 8
python summarize.py confirm
python summarize.py wide
python verify.py
```
分割呼び出しも可能（seed範囲は半開区間、上書き注意）。各seedのCSVとNPZを保存。初回の設定不一致は correction.md を参照。ハッシュは固定ソースの確認用で出力ファイルの固定時間再現を保証しない。

## ファイル
- protocol_v002.json: 今回のローカル事前固定プロトコル。外部事前登録ではない。
- run.py / previous_network.py / reference_network_v001.py / protocol.json / prior_selection.json: 前回実装・設定を利用した実験。
- confirm_all.csv, confirm_seed_blocks.csv, confirm_per_task.csv, confirm_summary.json: 主結果。
- wide_*.csv, wide_summary.json: 幅96の補足。
- confirm_6xxx_weights.npz, wide_6xxx_weights.npz: 保存された重み。
- verify.py, verification.json: 独立ニューロン和の予測復元、直接法との連立解比較、固定20更新再実行。
- environment.json, frozen.sha256, correction.md, initial_threads/: 実行環境・固定記録・初回の設定不一致を含む記録。

## 限界
曲率近似は64行一様抽出でありSVD最良低ランク近似ではない。減衰係数は前回選定を共通化し個別最適化していない。閾値0.25、32更新上限、64行、55/80ms、成功条件は実験者設定。4固定課題への乱数入力・初期化であって未知関数・実データではない。線形化不一致は選んだ方向に限定され、全方向のスペクトル保証ではない。予算超過更新は破棄し直前の状態を保存。実際の最大超過は主14.803ms、補足2.232ms。時間計測は微小時間帯のOS負荷等を含む。独立外部再現なし。
