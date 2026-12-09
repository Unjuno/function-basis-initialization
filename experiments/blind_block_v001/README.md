# blind-block-v001 — learned-block replacement with frozen downstream computation

この実験は、実際に学習した教師の事前指定スカラーポートを、教師内部情報を適合器に渡さずに小型モデルへ変換する。元の下流を固定したまま、局所と全体の機能、実際の格納量、初期値の再利用、除去・誤再注入の対照を検査する。部位そのものの自動発見、一般のネットワークでの元素認定、連続全域の厳密等価を主張しない。

English: A controlled, prespecified compression study of actually trained teacher blocks. The student sees local input/output observations only. Donor, random and coefficient-scrambled initial banks have equal online budgets. Deployed students do not retain the teacher block or donor bank. Finite-point fidelity, storage, transfer and computation costs are reported separately.

## 完了結果

**一次の圧縮仮説はPASS：warm_fit 103/128（80.47%）、4群等平均の保守的片側95%下限62.33%。** 成功例の格納係数は元57から中央値15、範囲12–21。成功例のcanonical model JSON比は中央値0.29844。

**重み転用の優越は未確認：cold_fitも102/128。** 対応差+0.78ポイント、探索的95%区間−5.47〜+7.03ポイント。warm_fixedは30/128、うち27件がsoftplus。未学習群warm_fitは9/32。外側の局所・下流精度は全160教師・8方式で0件合格。元素認定は0。

[日本語の完全報告](report_ja.md) / [English summary](summary_en.md) / [第三者検証手順](reproduce.md) / [独立検算PASS](verification.json) / [公開固定順序](publication_sequence.json)

[全CSV](results/metrics.csv)、[機械可読集計](results/summary.json)、[全係数・全初期候補・保存予測](results/)、[図](figures_reviewed/)、[失敗診断](analysis_notes.md)を同梱する。保存係数の独立検算は最適化の再実行ではない。

## 固定した実験

- 開発32教師、同分布の確認128教師、開発に含まない2関数群32教師。
- 教師50学習係数＋固定下流7係数。小型候補39構成、2～14係数＋同じ下流。
- 初期候補数32・構成ごとの非線形開始数2を3方式で統一。
- 一次基準はwarm_fitの圧縮・局所機能・下流機能保存が同時に成立する割合の保守的片側95%下限が50%を超えること。
- 成功・失敗・上限停止、全初期候補係数、全fitの初期/最終係数を保存。

[固定プロトコル](protocol.md) / [設定](config.json) / [APIと保存契約](CONTRACT.md) / [数学的根拠](theory.md)

## 保存記録を検算

```bash
python -m pip install -r experiments/blind_block_v001/requirements-lock.txt
python experiments/blind_block_v001/verify.py --results experiments/blind_block_v001/results
```

## 最適化から再実行

リポジトリ直下から、まだ存在しない出力先を指定する。各段階は既存の成果を上書きせず、source hashと前段sealを確認する。

```bash
python experiments/blind_block_v001/run.py prepare --output /tmp/fbi-blind-block-v001
python experiments/blind_block_v001/run.py fit --output /tmp/fbi-blind-block-v001
python experiments/blind_block_v001/run.py evaluate --output /tmp/fbi-blind-block-v001
python experiments/blind_block_v001/verify.py --results /tmp/fbi-blind-block-v001
```

prepareは教師とライブラリの開発だけ、fitは確認候補の適合・選択・配備固定だけ、evaluateは固定内容を照合してから最終評価入力を生成する。別BLAS環境で同じ局所最適解・時間・係数へのビット単位一致を保証しない。保存結果の検算と最適化の再実行を分けて報告する。

主要出力はresults内のconfig/pre_run、開発原本、libraryとseal、確認教師・観測・16個の全候補batch、deployments、4個の全選択予測NPZ、metrics、summary、各sealである。SHA-256は完全性を検査するもので、データの真実性や仮説の正しさそのものを証明しない。
