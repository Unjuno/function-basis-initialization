# VAOS Curvature and Inertia v001

2026-12-12（Asia/Tokyo）。固定ReLUの学習について、曲率取得・分解・線探索を含む150 msの評価予算で8方式を比較した再現パッケージです。

## 最初に読むもの

- `VAOS_Curvature_v001_report.md`：日本語の結果、実験計画、証明、限界。
- `comparison.csv` / `summary.json`：機械可読の主要集計。
- `validation/validation_report.md`：実装と全保存モデルの監査。
- `theory/curvature_review.md`：理論の補足証明と一次資料。
- `toy/REPORT.md`：方向の情報を切り分けた二次形式実験。

毎更新全行列GNは21/24 seed blockで事前条件を満たし、補正片側下限0.647629でPASSでした。対角GNはFAIL、10更新ごとGNはUNCERTAIN、10更新ごとGN＋慣性は境界近くのPASSです。これは既存手法の小規模な有効性確認であり、新規元素認定は0件です。

## 環境

実測：Intel Xeon Platinum 8573C、観測2.300 GHz・クロック非固定、Python3.12.16、NumPy2.3.5、SciPy1.17.0、OpenBLAS0.3.30、float64、単一プロセス・BLAS1スレッド。ニューラルの全バッチは256。

依存パッケージは `requirements.txt`、実際のBLASファイル・構成は `environment.json` に記録しています。再実行時のCPU、BLAS、負荷、ライブラリ版が変わると計時・更新数・最終モデルも変わります。パッケージ版をそろえても、同じ実時間を保証しません。

すべてのコマンドはこのREADMEと同じディレクトリで実行します。

## 1. 保存ファイルの完全性を確認

```bash
python verify_manifest.py
```

`manifest.json` 自体は自己参照を避けてハッシュ対象に含めません。アーカイブ全体のSHA256は別の `.sha256` ファイルです。これはファイルの同一性確認であり、実験の妥当性や著者の真正性を証明する電子署名ではありません。

## 2. 学習をやり直さず集計を確認

```bash
OPENBLAS_NUM_THREADS=1 python summarize_sensitivity.py
OPENBLAS_NUM_THREADS=1 python validation/validate_network.py
OPENBLAS_NUM_THREADS=1 python validation/audit_results.py
```

感度分析スクリプトは既存データから再計算してJSONと照合し、既存ファイルを書き換えません。数値実装検証は短い診断用更新、有限差分、人工時計を使用します。全結果監査は保存係数から全1,536モデルの損失を復元し、8代表例を記録済みの確定反復数だけ再実行します。診断結果JSONはvalidation配下へ書きます。生の確認CSVや保存係数は変更しません。

主集計だけを同じ観測から作り直す場合：

```bash
OPENBLAS_NUM_THREADS=1 python network.py --stage summarize
python make_figures.py
python build_report.py
```

これらは集計・図・報告書を書き換えるので、配布時のファイルを残したい場合は別ディレクトリへコピーして実行してください。

## 3. 1モデルの確定済み更新を再実行

```bash
OPENBLAS_NUM_THREADS=1 python replay_saved.py --task interaction8 --method full_gn --seed 5001 --repeat 0
```

壁時計の打切りを外し、保存された完了反復数で停止します。元環境の監査では8方式すべて最終係数差0でした。異なる環境では丸めや線探索分岐が変わり得ます。この照合は計時実験の外部再現ではありません。

## 4. ニューラル実験を最初から再実行

**元の配布結果を残すため、展開ディレクトリのコピーで実行してください。** 以下は開発選択・確認CSV・モデルを新しい実行結果で上書きします。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python network.py --stage development
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python network.py --stage confirmation
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python network.py --stage summarize
```

開発512適合、確認1,536適合。各方式の事前ウォームアップ後、1適合150 msの評価予算で計測し、同時に別のベンチマークを実行しません。ウォームアップ、データ生成、共通初期値生成、最終テストの費用は予算に含めません。実処理は期限を超えることがあり、超過した提案を破棄して直前のモデルを評価します。データと初期重みは同梱 `reference_network_v001.py` からseedで再構成されます。

モデル・関数・条件の変更は新しい研究バージョンに分けてください。今回の `protocol.json` は新規ニューラル適合前のローカル固定仕様で、外部事前登録ではありません。

## 5. 二次形式の方向対照を再実行

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python toy/run_curvature_toy.py
```

開発480、確認720、数値診断30軌跡。解析的なHessianの取得費用を除く機構実験です。ニューラルでの曲率取得費用込みのベンチマークとは区別します。こちらもコピー上で実行してください。

## 評価単位とファイル

|項目|記録|
|---|---|
|ニューラル統計単位|24seed block。各block内の4課題と2計時反復を別標本として増やさない|
|ニューラル確認生記録|`confirmation.csv`：1,536行|
|2反復を集約したケース|`case_results.csv`：768行、8方式×4課題×24seed|
|主仮説のseed集約|`seed_blocks.csv`|
|保存モデル|`saved_models/`：各課題384モデル、計1,536|
|監視曲線|`curves.csv`：24,419行。記録は疎、検証は毎更新|
|事後診断|`timing_sensitivity.json` と `fixed_control_sensitivity.json`。主判定を変更しない|
|二次形式の独立単位|72基礎問題。軸整列・回転は同じ問題の対応表現|

精度の閾値は検証用MSEで判定し、最終精度は別のテストデータで測ります。未到達を150 msで打ち切って集計し、成功例だけの速度中央値を報告しません。詳しい集約式と停止規則は `protocol.json` を参照してください。
