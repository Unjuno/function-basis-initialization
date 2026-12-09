# Function Basis Initialization

**対象関数の観測から、活性化関数の組合せと重み・バイアスの初期化を選ぶ研究。**

The research question is whether observations of a new function can predict a useful activation/basis composition and initialization, with gains that survive held-out evaluation and explicit accounting of search cost.

「パラメータ元素」は研究上の仮称です。有限個の普遍的な元素の存在を前提にせず、再利用できる**関数近似レシピと局所パラメータ構造**を、適用条件・失敗条件とともに記録します。ネットワーク構造は実験条件として管理します。

## 2026-12-09：学習済みブロックの圧縮を検証 — blind-block-v001

**確認128教師の103件で、局所と固定下流の機能を有限評価点で保存し、小型モデルへ置換できた。成功例の格納係数は57から中央値15（範囲12–21）へ減少した。** 一次基準である4群等平均の成功率の保守的片側95%下限は62.33%で、固定境界50%を超えた。

ただしランダム初期値も102/128成功。donor初期値との差は+0.78ポイント、探索的95%区間−5.47〜+7.03ポイントで、**再利用重みの優越は未確証**。内部固定では30/128、未学習群では9/32、域外では全160教師・全方式で0件成功。事前指定スカラーポート・合成教師・有限点の結果に限定し、元素認定は0を維持する。

実際に学習した192教師、学生40,640適合記録、584,160初期候補、960選択、対照込み1,280評価行を全保存。科学コード、donorライブラリ、選択モデルと全候補ハッシュを段階的に公開してから最終評価を行った。独立実装の完全照合はPASS。

- [新実験の報告・失敗と費用](experiments/blind_block_v001/report_ja.md) / [English summary](experiments/blind_block_v001/summary_en.md)
- [第三者検証と最適化からの再実行](experiments/blind_block_v001/reproduce.md)
- [全生データ](experiments/blind_block_v001/results/) / [独立検算結果](experiments/blind_block_v001/verification.json)
- [固定プロトコル](experiments/blind_block_v001/protocol.md) / [公開固定順序](experiments/blind_block_v001/publication_sequence.json)
- [完全導出・変数表・誤差伝播](experiments/blind_block_v001/theory.md) / [図と入力ハッシュ](experiments/blind_block_v001/figures_reviewed/)

```bash
python -m pip install -r requirements-verification.txt
python tools/verify_research_release.py --out /tmp/fbi-verification-new
```

新実験は全入力を含む。旧実験の一部にある原本欠損は統合検証で明示する。保存結果の再計算と最適化の再実行を区別し、推論速度の優越は主張しない。

## 2026-12-09：先行する新規240関数と第三者検証用の研究一式

**新規240関数を実行し、旧11比較を再集計した。元素認定は0のまま。** 観測配置を変えた `guarded-cascade-v003` では、無雑音192関数で混合検証の切替166/192合格、直接165/192、害0件。害上限3.77%と残差評価回数比上限0.765の一次基準を満たした。残差評価回数は29.84%減った一方、初期化LSと適合数は32.29%増えた。CPU10%削減の確証には達しておらず、雑音・高周波摂動では全fallbackで費用が増える。外側16点の正解を観測した校正実験であり、未知領域の外挿保証ではない。

- [統合研究報告・4つの成果](docs/research_review_20261209.md)
- [第三者向け一括検証・再学習手順](docs/reproduce_review_20261209.md)
- [新規実験の固定プロトコルと全係数](experiments/guarded_cascade_v003/)
- [既存結果の独立集計と不足原本](docs/public_results_audit_20261209.md)
- [同定限界の完全証明・64同値表現の正準化](docs/theory_limits_20261209.md)
- [直近cascade-v002全原本](experiments/cascade_v002_archive/) / [開発元のnested-init・cascade-v001全原本](experiments/nested_init_v001_archive/)

```bash
python -m pip install -r requirements-verification.txt
python tools/verify_research_release.py --out /tmp/fbi-verification-20261209
```

元データを変更せず検算し、未公開原本を要する旧完全検算の制約も出力する。新規実験と直近原本は全非線形適合の初期・最終係数を含む。初期化bank全候補や最適化の逐次軌跡は同義ではない。

## 初期パイロットの実験設計

`pilot-v001` は1次元の関数近似に限定した、再現可能な最初の比較実験です。

- 5関数群：多項式、振動、局在した山、折れ曲がり、混合。
- 開発20関数・未使用評価30関数。各関数について独立した訓練・検証・評価位置を用意。
- 8レシピ、4初期化seed、隠れ幅32、97学習パラメータ、Adam 300更新。
- 訓練観測だけの特徴量で選ぶ方法を、開発データで一度だけ選んだ固定レシピ、全候補を訓練する検証探索と比較。
- 同じ関数のseed反復はまとめ、統計上の単位を関数にする。

これは固定した合成関数分布・最適化条件でのパイロットです。深いネットワーク、LLM、未知の関数群、実データへの有効性は別途検証します。

## pilot-v001 の結果

**一次比較: FAIL。** 開発20関数640試行、未使用評価30関数960試行が完了（数値的失敗0件）。観測特徴による選択は、開発で固定した `sine_high` に対して相対改善率 −38.78%（95%層別bootstrap区間 −93.52%〜+0.22%）。事前の10%改善目標を達成しなかった。対象ごとの検証探索は +43.18% の探索的改善だが、8回の適合を要する。区分線形補間がこの設定ではより低い誤差を示す。

[結果報告](results/pilot_v001/report_ja.md) · [機械可読集計](results/pilot_v001/summary.json) · [全評価メトリクス](results/pilot_v001/holdout/metrics.csv) · [事後診断](results/pilot_v001/posthoc_diagnostics.md) · [保存物とハッシュ](results/pilot_v001/artifact_manifest.json)

この結果は、現行の低コスト選択器の失敗を示すものであり、元素の存在や一般的な初期化選択の可能性を否定するものではない。次版の評価集合は新規に用意する。

## pilot-v002 の結果

**一次比較: FAIL（固定法へのフォールバックにより0%）。** 開発60関数・評価50関数、主比較3520適合、追加の対照介入1200適合。開発内CVで最良の適応規則は+3.13%に留まり、5%のゲートに達しなかった。全8候補の検証探索は+56.50%（探索的）。対照介入ではsinの入力重みスケール拡大で+97.33%、tanhで−34.07%、観測スペクトル対別関数スペクトルで+89.16%。いずれも指定条件での結果で、元素の普遍性を示さない。97節点補間に対する優位性も未確立。

[事前固定プロトコル](docs/protocol_v002.md) · [結果報告](results/pilot_v002/report_ja.md) · [一次集計](results/pilot_v002/summary_v002.json) · [対照介入](results/pilot_v002/factorial_summary_v002.json) · [時間測定](results/pilot_v002/timing_summary_v002.json) · [保存物](results/pilot_v002/artifact_manifest.json)

## 再現

Python 3.11以上、CPU、NumPy float64。実測環境の版は `requirements-lock.txt` と各実験の `environment.json` に記録します。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m fbi.benchmark --config configs/pilot_v001.json --output results/reproduction --phase development
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m fbi.benchmark --config configs/pilot_v001.json --output results/reproduction --phase holdout
python -m fbi.analysis --input results/reproduction
```

開発段階が `selector.json` を保存し、評価段階はその固定済み選択規則を読み込みます。出力先に既存の同名フェーズがある場合は上書きせず停止します。別の実行は別の出力先を指定してください。

## 研究記録

| 文書 | 内容 |
|---|---|
| [実験プロトコル](docs/protocol_v001.md) | 仮説、データ分離、8レシピ、判定条件、限界 |
| [先行研究](docs/related_work.md) / [BibTeX](docs/references.bib) | 一次資料を確認した9文献と研究との差分 |
| [v18監査](docs/legacy_v18_audit.md) | 従来の結果を引き継ぐ前のコード・データ照合 |
| [研究ロードマップ](docs/roadmap.md) | 次に反証すべき仮説と実装順序 |
| [結果](results/) | 設定・生データ・選択規則・評価・実行環境 |

従来のv18監査対象については、過去のアーカイブ全体を転載せず、照合した内容と出典を監査文書に残しています。2026-12-09版では第三者検証に必要な直近2アーカイブを別途同梱しました。新しい実験の成功・失敗を同じ形式で保存します。

## 開発方針

解析的勾配は有限差分と照合します。選択規則へ評価誤差・関数ラベル・解析式の真の周波数を渡しません。レシピの名称・コード・初期化分布を一致させます。新規性や「元素」の認定は、独立検証と対照実験が揃うまで主張しません。


## パラメータ元素表：ネットワーク部分グラフの研究

- [元素候補の定義・分類・結合規則](docs/parameter_element_atlas.md)
- [motif-v001の固定プロトコル](docs/protocol_motif_v001.md)
- [motif-v001結果](results/motif_v001/report_ja.md): 80関数・560回の回路構成。主比較FAIL（合成グラフ辞書の幾何平均誤差比5.50倍）。構成候補を追加するだけでは優位性を示せない。
- [学習済みReLU折点の探索的解析](results/relu_knot_audit_v001/report_ja.md): 320行。対象折点付近への傾き変化量の集中を観測したが、特異的除去の因果的優位性は未確認。

設計済みモチーフ・自然出現・因果的機能・再利用と合成予測を段階分けする。現在は元素の認定や周期律の発見ではない。


## 層間元素表：活性化順序・接続・中間出力
- [層間元素表の仕様](docs/layer_element_schema.md)
- [固定プロトコル](docs/protocol_layer_v001.md)
- [layer-v001結果](results/layer_v001/report_ja.md): 104条件、30関数、6240適合、31680層記述子。生成順序に整合する2層構成は逆順に対し57.14%改善（95%区間37.22〜71.42%、一次比較PASS）。対象生成構造が既知の限定された合成関数実験であり、元素の自然発見や普遍性は未確立。
- [公開データの復元・ハッシュ](results/layer_v001/result_archive.json) · [独立集計検算](src/fbi/verify_layer_atlas.py)

失敗条件を含む全比較を保存し、結合則は測定された対象・予算に条件づけて扱う。結果を見た後に条件を変更する場合は別バージョンに分離する。


## layer-v003：再現性と接続マスク

- [v002の結果](results/layer_v002/report_ja.md)：全256三層条件、17,760試行。順序効果の再現はUNCERTAIN。
- [v003プロトコル](docs/protocol_layer_v003.md) · [結果](results/layer_v003/report_ja.md) · [一次比較](results/layer_v003/summary.json)：7,872試行。接続効果の群間差74.77%、一次比較PASS。人工分布・固定条件に限定される。
- [生評価CSV（gzip）](results/layer_v003/metrics.csv.gz) · [保存物とハッシュ](results/layer_v003/result_archive.json) · [検算](results/layer_v003/verification.json)


## translation-v001：活性化変換の逆設計

[プロトコル](docs/protocol_translation_v001.md) · [結果](results/translation_v001/report_ja.md) · [変換表](results/translation_v001/summary.json) · [選択構造](results/translation_v001/selected_parameters.json.gz)。52グラフ、21目標、3276回の連続最適化。8パラメータ以内で19/21近似基準達成（固定内部重み対照2/21）。有限区間・有限標本の結果であり、万能変換・数学的最小性・元素発見を保証しない。


## search-v001：DAG構造探索

[プロトコル](docs/protocol_search_v001.md) · [結果](results/search_v001/report_ja.md) · [集計](results/search_v001/summary.json) · [検算](results/search_v001/verification.json)。120関数、23040論理適合（18240物理適合）。適応探索は固定テンプレートに-8.75ポイント、一次FAIL。複合関数と4ノード候補の不足を次版で検証する。認定元素0。


## search-v002：サイズ割当を統制したDAG探索

[プロトコル](docs/protocol_search_v002.md) · [報告](results/search_v002/report_ja.md) · [集計](results/search_v002/summary.json) · [検算](results/search_v002/verification.json) · [ゲート成功グラフ](results/search_v002/gated_successes.json)。120関数、30720論理適合・23520物理適合、6720線形適合。割当適応は固定テンプレートに-19.375ポイント、一次FAIL。ゲート付きsinの13成功反復は全て固定テンプレート集合外（事後診断）。元素認定0。


## transfer-v001：成功構造の再利用と積による合成

[プロトコル](docs/protocol_transfer_v001.md) · [報告](results/transfer_v001/report_ja.md) · [集計](results/transfer_v001/summary.json) · [検算](results/transfer_v001/verification.json)。新規100関数・15900適合。元13対活性化配置換え13は+10pt、一次UNCERTAIN。既知の積生成群で積方式が加算より群等重み+75pt（副次探索）。元素認定0。
