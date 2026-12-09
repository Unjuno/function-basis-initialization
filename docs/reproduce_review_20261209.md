# 第三者向け検証手順 — 2026-12-09

## 1. 検証するもの

この版は、公開済み研究の数値再集計、保存資料にあった直近2版の完全な科学計算記録、新規の観測配置実験、同値変換の理論と実行コードをまとめる。研究上の成功・失敗と、記録の再計算が成功することを区別する。検算が通っても、普遍的な元素の存在や、有限点の間の一様誤差は証明されない。

| 検証の種類 | 入力 | この版の対応 | 結論の限界 |
|---|---|---|---|
| ファイル完全性 | SHA-256一覧と各ファイル | 全配布ファイル、旧アーカイブの元一覧 | ハッシュはデータの真実性や外部事前登録の証明ではない |
| 統計の再計算 | 全対象のCSV、設定 | 旧11比較、cascade-v002、新規v003 | 選択前の原本がない旧実験では全選択の妥当性を証明できない |
| 保存係数の再評価 | 係数、教師定義、入力点、選択記録 | 公開旧4,107選択モデル、直近v002と新規v003の全適合 | 再最適化とは別。旧選択モデルのforward関数は共用 |
| 最適化を最初から再実行 | コード、固定seed、依存ライブラリ | 新規v003のCLIとv002の元ランナー | 別BLASで係数・局所解・時間の完全一致は保証しない |
| 理論の実装照合 | 正弦対称性と数値例 | 完全証明、全64変換の検査コード | 列挙した対称性以外の同値性まで完全分類しない |

## 2. 環境を準備する

公開ブランチは `research/verification-20261209`。長期の検証では、報告に付した固定コミットをcheckoutする。ブランチ名だけは後から進むことがある。

```bash
git clone https://github.com/Unjuno/function-basis-initialization.git
cd function-basis-initialization
git checkout research/verification-20261209
git rev-parse HEAD
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verification.txt
```

Python 3.12、NumPy 2.3.5、SciPy 1.17.0、Matplotlib 3.10.8、threadpoolctl 3.6.0を検証環境に用いた。モデル計算はCPU float64、量子化なし。BLAS整数ABIと実際のスレッド数、CPU、記録時クロック、残差バッチ数は各実験の `pre_run.json` に記録する。固定したクロックではない。GPUは必要ない。

## 3. 一括で保存結果を検証する

出力先には存在しない、リポジトリ外のディレクトリを指定する。このコマンドは元の結果を上書きしない。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/verify_research_release.py --out /tmp/fbi-verification-20261209
```

終了時に `PASS_WITH_DOCUMENTED_HISTORICAL_LIMITS` を出力することが期待される。これは配布した範囲の検算の成功を意味する。`verification.json` に、旧実験の原本不足を含む検算範囲を記録し、各段階の標準出力・エラーを別ログへ保存する。欠落や数値不一致が新たに見つかれば停止する。単に以前の `verification.json` を読むだけで成功扱いにはしない。

一部の旧実験では、元の完全検算器が未公開の軌跡や全候補を要求する。その実行は不足ファイル名付きで記録される。対象は `layer-v002`、`layer-v003`、`translation-v001`、`search-v001`、`search-v002`、`transfer-v001`。この制約と、公開CSVからの再集計が一致することは両立する。[詳細監査](public_results_audit_20261209.md)を参照。

## 4. 新しい実験の検算と再学習を分ける

保存された全非線形適合の初期・最終係数から再評価するだけなら、次を実行する。

```bash
python experiments/guarded_cascade_v003/verify.py \
  --results experiments/guarded_cascade_v003/results
```

最適化から再実行する場合は、別の新規出力先を指定する。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/guarded_cascade_v003/run.py \
  --output /tmp/fbi-v003-refit-20261209
python experiments/guarded_cascade_v003/verify.py \
  --results /tmp/fbi-v003-refit-20261209
```

240関数、11,520非線形適合、583,680初期化最小二乗を実行する。保存結果の検算より費用が大きい。新しい実行のCPU時間を元実験の値へ一致させる検査は行わない。独立関数の数は240であり、同じseedによる再実行で増えたとは数えない。

各方法が利用できる正解観測は訓練96・検証96の計192点。実験全体は2検証配置の比較のため、各関数あたり計288点を取得する。mixed配置の16点は元の訓練域の外で正解を観測しているため、「正解を観測しない外挿」とは異なる。回数比、初期化LS、CPU秒、観測数を別の費用として確認する。

## 5. 最新の旧実験と開発入力の対応

`experiments/cascade_v002_archive/` は初回とBLAS1技術再実行の両方を保存している。元アーカイブの全30ハッシュはそのまま照合できる。

```bash
cd experiments/cascade_v002_archive
sha256sum -c SHA256SUMS
cd ../nested_init_v001_archive
sha256sum -c SHA256SUMS
cd ../..
```

旧192関数を用いた開発再解析の入力も同梱した。リポジトリ直下から次を実行すると、旧版で選んだ厳格ゲートの開発結果が復元される。

```bash
python experiments/cascade_v002_archive/rerun/development.py \
  experiments/nested_init_v001_archive/results_cascade_v001/frozen_fits.json.gz
```

これらのアーカイブは原文を保存しているため、当時のREADMEに「GitHub未反映」と書かれている。その記述は作成時の状態を指す。この版で公開された範囲は本手順と配布一覧で判断する。

## 6. 検証報告に残す項目

第三者が結果を報告する際は、固定コミット、実行コマンド、Python/NumPy/SciPy/BLASの版と整数ABI、CPU、実際のスレッド数、元と再実行のJSON、失敗時の最初のログを示す。差が出た場合は、ファイル欠損、丸めによる同点選択、係数の対称性、異なる局所解、統計集計、実時間を分けて調べる。

「同一関数を異なる係数で表しただけ」を新しい元素と誤認しないため、[理論ノート](theory_limits_20261209.md)にある正準化と関数の比較を併用する。ただし、その正準化で揃わないだけで異なる関数だと断定することもできない。
