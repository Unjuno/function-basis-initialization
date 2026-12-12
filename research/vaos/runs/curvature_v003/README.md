# VAOS Curvature v003 — 構造的曲率復元と残差補正

**一次判定: 全4候補 FAIL。新規元素認定0件。** 幅96の事前固定確認24乱数ブロック（4課題・5方式・2反復、960適合）で、毎更新の明示的Jacobian全行列GNに対する到達時間20%以上短縮、最終精度および到達数維持を同時に満たす確率が50%を超えるという仮説は棄却された。幅24・384の各8乱数ブロック（各160適合）と、事後の固定初期状態ベンチマーク504計時は別の診断。主結果を後付け変更しない。

## English summary

The locally frozen comparison of full-batch damped Gauss–Newton against an exact structured sample-space kernel, diagonal PCG, 32-row sketch-preconditioned PCG, and cached dual PCG fails the joint speed/accuracy/hit-count criterion for all four candidates at width 96. A post-hoc fixed-state benchmark suggests that the exact structured Jacobian contraction becomes cheaper at wider settings, but does not establish end-to-end training acceleration. No new mathematical primitive or parameter element is certified.

## Primary results

| method | capped time ratio (median seed block) | final test MSE ratio | hits / 96 (both repeats) | successful seed blocks / 24 | one-sided upper CP, alpha=.0125 |
|---|---:|---:|---:|---:|---:|
| full | 1 | 1 | 52 | control | — |
| kernel_exact | .98365 | .97638 | 52 | 1 | .23793 |
| cg_diag | .99363 | 1.39784 | 66 | 0 | .16689 |
| cg_sketch32 | 1.28175 | 1.36614 | 56 | 0 | .16689 |
| dual_cache_pcg | 1.14690 | 1.20641 | 52 | 0 | .16689 |

The four task ratios are combined geometrically after taking medians across the two repetitions within each seed/task/method. A hit requires both repeats. Seeds are the statistical unit, not the 960 individual fits. The three iterative arms also have 0/24 successes vs the exact kernel in descriptive secondary comparisons. CG-diag increases interaction8 hits from 4 to 18 /24 but worsens smooth2, hinge2, and oscillation2 accuracy; all arms miss the oscillation2 target. Median case-level fractions of committed iterative steps with relative primal residual > .001 are 1.000 (diag), .645 (sketch), .469 (cached dual). These are diagnostic summaries, not failure flags: inexact directions may still pass Armijo.

## Supplemental and post-hoc diagnostics

| width | exact kernel vs full time ratio | final MSE ratio | n seeds / repeats | status |
|---:|---:|---:|---|---|
| 24 | 1.56860 | 1.35840 | 8 / 1 | exploratory |
| 96 | .98365 | .97638 | 24 / 2 | primary |
| 384 | .88712 | .83146 | 8 / 1 | exploratory |

At width 384, exact-kernel hit count 17/32 vs full 16/32, success count 0/8. Budgets differ by width (55/80/120 ms), so these are not an isolated causal experiment on width. In the post-hoc direction-only benchmark: 24 distinct initial states (four widths, two tasks, three seeds), seven shuffled timing repeats for each of three methods. At width 1536, interaction8, p=15361, median direct time 33.020693 ms, structured 6.835404 ms, explicit dual RHS 30.147207 ms; paired seed-median ratios .213747 and .228043 vs respective controls. The first ratio's across-seed range is [.185042,.218686]. Both exact routes agree within numerical tolerance, maximum relative direction error 1.87e-9 across the benchmark. This is not a learning-time result. At width24 smooth2 the structured route is ~5.54x slower than the direct primal route. No general-purpose improvement is asserted. See `direction_benchmark_summary.json` and all raw records.

## Numerical audit

1,280 saved models, 3,840 separately implemented MSE checks (max absolute difference 8.882e-16), 48 initial/final algebraic states (max relative JVP 7.82e-16, VJP 1.33e-15, kernel 3.77e-16, direction 1.22e-8), 15 separately implemented success-count checks, frozen source hashes all pass. For those 48 states, max relative equation residuals 1.62e-9 (explicit) and 3.30e-9 (structured). No independent external reproduction or full trajectory replay claimed.

## Environment and limitations

Intel Xeon Platinum 8573C observed 2.300 GHz, unfixed frequency, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, OpenBLAS 0.3.30, actual BLAS 1 thread verified, float64, serial fits, 256 training /256 validation /1024 test points. A first command was rejected by the pre-run thread check before any fits (NumPy initialized at five threads); shell-level environment override corrected this. Timing includes setup, all GN/PCG computations, Armijo and validation; excludes data generation, shared preparation, warmup, final test and saving. Only completed within-budget updates are committed; max confirmation commit 79.996 ms, max confirmation wall overshoot 31.758 ms. Median repeated timing relative difference among paired hits 11.36%. Damping inherited from v001 and shared by arms, no independent PCG tuning; CG cap 24, tolerance .001, sketch size 32, max cache age 8. Timed short synthetic full-batch CPU fits; no GPU, large real data, deeper networks, or general learning speed claims. Choice of widths, seeds, candidate thresholds, timing budgets, and post-hoc diagnostic was made by the experimenter.

## Reproduce

The original previous-network and reference-network code, inherited prior selection and original protocol are included. For a new measured run, start in an empty directory and copy only the Python files, protocol JSONs, prior_selection.json, frozen.sha256, and requirements-lock.txt from this archive (or use the source-only GitHub subset after removing copied historical outputs). The runner refuses to overwrite existing shard CSVs. Each group can be run in seed-index slices to avoid execution limits. For verification of the historical models, extract the complete ZIP and run only sha256sum -c manifest.sha256 and verify_v003.py. The raw records and weights supplied are historical measured data, not identical timing targets.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
sha256sum -c frozen.sha256
python run_v003.py confirm 0 24
python run_v003.py small 0 8
python run_v003.py large 0 8
python summarize_v003.py confirm
python summarize_v003.py small
python summarize_v003.py large
python verify_v003.py
python bench_v003.py
```

Dependencies: numpy==2.3.5, scipy==1.17.0, threadpoolctl (version recorded in requirements-lock.txt). The full downloadable ZIP includes all weight shards; the GitHub subset may omit large binary files, whose size and SHA-256 are recorded in `manifest.sha256`. Verify manifest before claiming a full restore.

## Next: E-Kernel

Exploit exact local contraction identities rather than truncate current curvature. Next compare an adaptive choice of exact primal/dual/structured routes (selection cost charged) against the fastest independently chosen exact control, and test multilayer identities. Prospective width/batch grid and end-to-end fresh seeds are required. No claim of a novel mathematical primitive: matrix-free GN, CG, empirical tangent kernels and structured contractions are known mathematical techniques; the question is whether a small reusable computational rule transfers across architectures and shapes.
