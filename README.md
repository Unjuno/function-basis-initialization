# Function Basis Initialization

**対象関数の観測から、活性化関数の組合せと重み・バイアスの初期化を選ぶ研究。**

The research question is whether observations of a new function can predict a useful activation/basis composition and initialization, with gains that survive held-out evaluation and explicit accounting of search cost.

「パラメータ元素」は研究上の仮称です。有限個の普遍的な元素の存在を前提にせず、再利用できる**関数近似レシピと局所パラメータ構造**を、適用条件・失敗条件とともに記録します。ネットワーク構造は実験条件として管理します。

## 現在の実験

`pilot-v001` は1次元の関数近似に限定した、再現可能な最初の比較実験です。

- 5関数群：多項式、振動、局在した山、折れ曲がり、混合。
- 開発20関数・未使用評価30関数。各関数について独立した訓練・検証・評価位置を用意。
- 8レシピ、4初期化seed、隠れ幅32、97学習パラメータ、Adam 300更新。
- 訓練観測だけの特徴量で選ぶ方法を、開発データで一度だけ選んだ固定レシピ、全候補を訓練する検証探索と比較。
- 同じ関数のseed反復はまとめ、統計上の単位を関数にする。

これは固定した合成関数分布・最適化条件でのパイロットです。深いネットワーク、LLM、未知の関数群、実データへの有効性は別途検証します。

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

過去のアーカイブ全体はこのリポジトリに転載せず、照合した内容と出典を監査文書に残します。新しい実験の成功・失敗を同じ形式で保存します。

## 開発方針

解析的勾配は有限差分と照合します。選択規則へ評価誤差・関数ラベル・解析式の真の周波数を渡しません。レシピの名称・コード・初期化分布を一致させます。新規性や「元素」の認定は、独立検証と対照実験が揃うまで主張しません。
