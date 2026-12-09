# guarded-cascade-v003

**A reproducible observation-design experiment for nested-sine initialization.**
The model class and optimization budget are fixed. We compare 96 interior
validation observations with 80 interior plus 16 wider-range observations,
reusing identical training-only fits. On 192 new noiseless functions the wider
validation cascade passed the prespecified harm and residual-call-count gates.
This is not a uniform extrapolation guarantee, a new element discovery, or a
proof of wall-clock acceleration. Noise and model-perturbation stress results
are retained.

- [日本語結果報告](report_ja.md)
- [実行前固定プロトコル](protocol.md)
- [設定](config.json)
- [機械可読結果](results/summary.json)
- [全評価行](results/metrics.csv)
- [全非線形適合の初期・最終係数と選択](results/frozen.json.gz)
- [再検算結果](verification.json)

## 検算

このディレクトリで実行する。検算器は結果を読み取り、stdoutにJSONを返す。
既存ファイルは上書きしない。Python 3.11以上と同梱固定依存を使用する。

```bash
python -m pip install -r requirements-lock.txt
python verify.py --results results
```

## 再学習

出力先は新規ディレクトリを指定する。既存の結果と同じ場所には書き込めない。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest -v test_guarded.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run.py --output results_reproduction
python verify.py --results results_reproduction
```

同じ設定でも環境間のビット単位一致や時間の一致は保証しない。
`results/pre_run.json` にsource hashes、版、BLAS、CPU、クロックsnapshotを記録した。
`results/seal.json` は、未使用評価値の計算前に全係数と両配置の選択を固定した記録である。
すべてローカルの時刻・ハッシュ固定であり、外部機関への事前登録ではない。
