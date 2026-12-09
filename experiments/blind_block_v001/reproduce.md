# blind-block-v001：第三者による検証と再実行

## 1. 検証する主張

確認128教師でwarm_fit 103件、cold_fit 102件の同時成功。一次仮説は4群等平均の成功率下限が50%を超えること。warmがcoldより有利という仮説のPASSではない。外側は全160教師・8方式で0件成功。[報告書](report_ja.md)が適用範囲と失敗を示す。

検証対象を固定するには、配布されたGit commitの完全SHAを記録し、そのcommitをcheckoutする。ブランチの先端だけを記録すると後の更新と区別できない。最終配布commit自身を文書内に埋め込む循環は避け、レビュー画面とGit履歴で識別する。

## 2. 依存環境

リポジトリ直下から実行する。Python 3.12、CPU、float64。保存時の版はPython 3.12.16、NumPy 2.3.5、SciPy 1.17.0。依存固定とBLAS/ABI/クロック/バッチはrequirements-lock.txtとresults/pre_run.jsonに記録した。検算自体にGPU、外部API、学習済み外部モデルは不要。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verification.txt
python -m pip install -e . --no-deps
```

## 3. 保存した結果を別実装で検算する

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/blind_block_v001/verify.py \
  --results experiments/blind_block_v001/results \
  --phase complete \
  --output /tmp/blind-block-independent-verification.json
```

出力ファイルは新規名にする。成功時はstatusがPASS、primary.verdictがPASS、primary.rateが0.8046875となる。primary.groups内のsuccessesの合計は103、nの合計は128である。最大差は環境依存だが設定許容差を超えてはならない。保存済みの参照結果はverification.jsonである。

検証器は実験の教師・候補・適合・実行モジュールをimportしない。生成分布、全係数、初期候補の由来、線形校正、選択順位、最小配備、全保存予測、CSV、統計、費用、各sealを再計算する。上限停止、精度失敗、全候補を母数から除外しない。

保存した候補スコアによる安定順位は厳密照合し、別実装の集計順で生じる丸め等価の順位差を別に記録する。今回42/18,720 banksで後者があり、960最終選択はすべて一致した。チェック回数は標本数ではない。

## 4. リポジトリ全体の統合検証

```bash
python tools/verify_research_release.py --out /tmp/fbi-release-verification-new
```

出力先はリポジトリ外の存在しないディレクトリとする。全配布ファイルのSHA-256、元の51単体テスト、guarded-cascadeの6テスト、新実験の20テスト、既存比較・直近アーカイブ、新実験の全検算を実行する。

統合statusはPASS_WITH_DOCUMENTED_HISTORICAL_LIMITSを期待する。旧6実験の一部完全検証器は公開入力の欠損で実行不能であり、既知の不足ファイル名以外の失敗は受理しない。新しいblind-block-v001の完全検算はPASSを要求する。旧実験の欠損を新実験の検証成功と混同しない。

## 5. 最適化から再実行する

以下は保存係数の再計算とは別の検証である。時間・局所最適解のbit一致は保証しない。新しい空の出力先を使い、保存原本を上書きしない。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/blind_block_v001/run.py prepare --output /tmp/blind-block-rerun-new

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/blind_block_v001/run.py fit --output /tmp/blind-block-rerun-new

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/blind_block_v001/run.py evaluate --output /tmp/blind-block-rerun-new

python experiments/blind_block_v001/verify.py \
  --results /tmp/blind-block-rerun-new \
  --phase complete \
  --output /tmp/blind-block-rerun-verification-new.json
```

prepareは開発とライブラリだけ、fitは新規教師・候補適合・配備固定だけ、evaluateは前段seal確認後の最終入力生成と評価だけを行う。設定や生成分布を変える研究は別実験IDで行い、この版の結果へ追記しない。

## 6. ファイルから主張を追跡する

| 検証したいこと | 主な原本 |
|---|---|
| 生成条件・測定環境・source identity | config.json、results/config.json、results/pre_run.json |
| 教師が実際に学習されたか | development_teachers.json.gz、confirmation_teachers.json.gz、teacher_quality.json |
| donorの由来・全開発候補 | development_fits.json.gz、library.json.gz、library_seal.json |
| 失敗も含む全オンライン候補・適合 | confirmation_fits_000.json.gz〜015.json.gz |
| 最終評価前に選択が固定されたか | fit_seal.json、publication_sequence.json、公開commit c4ba15d |
| 教師を残さず小型モデルを実行できるか | deployments.json.gz中のmodel、verify.pyの独立順伝播 |
| 同じ評価点・予測で誤差を再計算できるか | predictions_000.npz〜003.npz、metrics.csv |
| 一次103/128・片側境界・対応差 | summary.json、verify.py、verification.json |
| 教師品質・失敗内訳 | teacher_quality.json、analysis_diagnostics.json、analysis_notes.md |
| 費用を落としていないか | development_costs.json、online_costs.json、全fitのCPU/nfev/njev/LS欄 |
| データ改変がないか | 段階別seal、results_seal.json、ルートRESEARCH_MANIFEST.json、固定Git commit |

results内の合計は106,414,418 bytes。全原本を含み、図のために間引いたデータを本体として配布していない。NPZはobject pickleを使わず読み込める。SHA-256は同一性を検査し、記録された内容が実世界を代表することを保証するものではない。

## 7. 図を再生成する

```bash
python experiments/blind_block_v001/plot_results.py \
  --results experiments/blind_block_v001/results \
  --out /tmp/blind-block-figures-new
```

報告用依存はMatplotlib 3.10.8とNoto Sans CJK JP。図の入力ハッシュとcountsを照合してからPNG/PDFを出力する。既存成果を上書きしない。フォント・描画ライブラリ差による画素単位一致を科学的な成功条件とはしない。正式な図はfigures_reviewed内で、入力と出力のhashは同フォルダのfigure_manifest.jsonに記録した。

## 8. 再現時に報告すべきもの

Git commit、OS/CPU、Python/NumPy/SciPy、BLAS ABIとthread数、実行コマンド、検証JSON、失敗ログを記録する。異なる結果を得た場合は係数由来・保存予測の検算失敗と、再最適化の異なる収束先を区別する。CPU時間差を確認しただけで成功率や機能等価性を否定しない。
