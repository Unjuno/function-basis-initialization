# VAOS — 保存済み実験の研究台帳

既存の Function Basis Initialization の研究を継承する記録用サブディレクトリ。元の実験ディレクトリを独立に保ち、原本のコード・プロトコル・失敗結果・監査記録を改変せず保存する。統合時点で新規元素の認定は0件。

## 実験一覧（原報告の判定）

| 実験 | 独立確認単位 | 判定・主な結果 |
|---|---:|---|
| [v006 E-Metric / E-Stable](runs/emetric_v001/README.md) | 512関数 | 安定計量3/512、FAIL |
| [v007 E-Pareto](runs/pareto_select_v001/README.md) | 512関数 | Pareto20 0/512、FAIL |
| [v008 E-Select](runs/pareto_select_v001/selection/protocol.md) | 256関数 | 境界選択44/256、FAIL。理想選択85/256は診断 |
| [v009 E-Compose](runs/compose_v001/README.md) | 512関数 | 異種合成の理想選択206/512、FAIL |
| [v010 E-Family / E-Atlas](runs/family_v001/README.md) | 512関数 | 新機能族95/512、FAIL。統合集合277/512はUNCERTAIN |
| [Cycloid v001](runs/cycloid_v001/VAOS_Cycloid_v001_report.md) | NN 16乱数ブロック | サイクロイド由来7方式は0/16、FAIL |
| [Curvature v001](runs/curvature_v001/VAOS_Curvature_v001_report.md) | 24乱数ブロック | 毎更新全行列GN 21/24、PASS（既存方式） |
| [Curvature v002](runs/curvature_v002/README.md) | 24乱数ブロック | 適応再利用、64行適応再利用とも0/24、FAIL（BLAS1スレッド再測定） |

適合数を独立標本数として数えない。理想選択はテスト正解を参照する診断であり、展開可能な選択器ではない。77係数の関数近似実験と、固定ReLUの曲率実験は別系列・別予算である。統計条件、HW、時計、バッチ、精度、実装版、未達条件は各原報告を参照。外部再現および普遍的な元素発見は未確立。

## 保管範囲と再現

7つの回収済みZIP（合計119,047,788バイト、626ファイル、ディレクトリエントリを除く）について [archive_manifest.json](archive_manifest.json) にZIP全体と各メンバーのSHA-256、バイト数、Git blob SHA-1、GitHub登録有無を記録した。現在のチェックインは345ファイル。残り281ファイル（重み、大規模な生CSV、図、原本のローカルパスを含む診断1件など）は元ZIPに保持し、このコミットには含めていない。全量のGitHub公開・外部再実行が完了したとは主張しない。v001〜v005のVAOS原本は本マニフェストの対象外。過去の既存リポジトリの研究資産を削除しない。

完全な原本をローカルに復元するには、7個の原本ZIPを同一ディレクトリに用意し、次を実行する（Gitチェックアウトとは別の未作成ディレクトリを指定）。

```sh
python research/vaos/restore_archives.py --archives /path/to/archives --target /path/to/new-vaos-workspace
```

復元器はZIPと全メンバーのSHA-256を照合し、既存のターゲットを拒否する。復元後、各 `runs/<id>/README.md` に従う。現在のGitHub部分集合のみでは、保存重みの照合や一部の実験を完全には再実行できない。実時間はHW/クロック/BLAS/バッチ/負荷に依存する。過去報告の「GitHub未登録」等は当時の状態として保持する。

## 次の検証（未実行）

E-Curvature：行列を明示しない共役勾配法、低ランク前処理、残差補正を比較する。全行列GNと比較し、到達時間20%以上短縮、最終精度・到達数維持を事前固定条件として再検証する。近似解法の費用、減衰係数の公平な調整、スペクトル変動、BLAS実スレッド数を測定する。次の実験は独立ディレクトリ・新規seedで実施し、既存記録を上書きしない。
