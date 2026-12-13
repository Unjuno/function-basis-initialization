# VAOS E-Cell v001 — exact gate-region Gauss–Newton compression

## Results and scope
Locally fixed protocol, not external preregistration. All comparisons use scalar-output fully connected ReLU networks, float64, full batch, damping computed from the original full Jacobian trace, and a direct Cholesky solve. A shape-specific dense or structured exact baseline was selected from 3 development seeds before confirmation. No new mathematical primitive or universal element is claimed.

- Fixed states: 12 shapes × 16 new seeds = 192 states, 4 methods × 3 timing repeats = 2,304 records. Router success 16/16 seed blocks; one-sided 95% CP lower 82.925%; median geometric mean time ratio 0.581097 (range 0.528625–0.660203). Max relative direction error 4.306e-13. The cell route was used in 74/192 states.
- Independent focused learning: 3 prespecified low-dimensional task/shape pairs × 16 new seeds × 2 methods × 2 repeats = 192 fits. Router success 16/16; one-sided 95% CP lower 82.925%; median geometric mean capped-time ratio 0.135198 (range 0.115806–0.220030); median geometric mean final MSE ratio 0.0158749. Requiring both repeats to hit the target, baseline 47/48 and router 48/48. No nonfinite failures. These are separate endpoints, not a joint familywise-95% claim.
- Full-batch 1,024 training points, validation 256, test 1,024. Time budget 0.2 s per learning run. Target normalized validation MSE <=0.1. Model sizes 1,185–4,353 parameters. Timings include forward/backprop, grouping, QR, solve, line search and validation. Exclude setup and final test. Last completed update within the deadline is retained; actual wall-time overshoot max 63.796 ms. Fixed-state timings have explicit warmups; learning timing uses randomized method order without a separately excluded per-method warmup. Finite-budget error improvement is not a different optimization trajectory in exact arithmetic; it results from more completed updates, subject to finite-precision line-search differences.
- CPU AMD EPYC 9V74, observed 2.596 GHz (not locked), Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, OpenBLAS 0.3.30, serial BLAS 1 thread each.
- Verification: 27 new states, 76,896 finite-difference components, 18 rank-deficient compressed cells, 576 independently computed MSE values from saved weights. See verification.json.

## Mechanism and boundary
Partition samples by the entire hidden ReLU gate pattern. For each cell, parameter Jacobian rows are affine functions of original input: J_c = Xbar_c M_c, with Xbar_c=[X_c,1]. Thin QR (or identity for small groups) supplies an orthonormal column span containing J_c. Let Q be the grouped orthonormal embedding; then J=Q Jtilde and Jtilde=Q^T J. Thus J^T J=Jtilde^T Jtilde and J^T r=Jtilde^T Q^T r. The damped normal equations are identical. Compression keeps min(n_c,d+1) rows per cell, with no numerical-rank truncation. The solve dimension is k=sum_c min(n_c,d+1). No training sample, residual contribution to the gradient, or curvature direction is approximated away in exact arithmetic. The loss itself still needs the full data.

Router falls back to the development-selected baseline unless k<=0.6 n and k<=0.8 p. This threshold is heuristic, not a theorem about runtime. On fixed states, 8D did not compress at all; route overhead is real. The 2D depth-2 width-64 and depth-3 width-32 cases were faster under forced cell compression than under the router, so the conservative threshold misses opportunities. No claims about high-dimensional real data, GPU, transformers, vector output, generalization beyond the synthetic tasks or fastest existing exact solvers overall. Known structured NTK work: Novak et al., Fast Finite Width Neural Tangent Kernel, ICML 2022, https://proceedings.mlr.press/v162/novak22a.html . The grouped projection is an application of elementary linear algebra; a full novelty search is not done.

## Reproduction
Archive contains original results and all weights. To rerun, copy run.py, protocol.json, summarize.py, audit.py to an empty directory (the experiment refuses to overwrite seed CSVs). Install pinned requirements in a separate Python environment. Run:

```
OPENBLAS_NUM_THREADS=1 python run.py dev
OPENBLAS_NUM_THREADS=1 python run.py choose
OPENBLAS_NUM_THREADS=1 python run.py confirm
OPENBLAS_NUM_THREADS=1 python run.py learning
OPENBLAS_NUM_THREADS=1 python summarize.py
OPENBLAS_NUM_THREADS=1 python audit.py
```

For the archived data run only summarize.py and audit.py. Timing will vary with machine and load. Frozen protocol/source SHA256s describe the original study. Results are not a new experiment if merely re-aggregated.

## Next experiment
Use held-out seeds and shape classes with small/large input dimensions and controlled activation-region multiplicity. Compare a dimension-aware adaptive cost model, fixed conservative router, forced-cell exact solve, exact layerwise kernel, explicit smaller-side solve, and matrix-free solver to a fixed numerical residual tolerance. Include repeated exact gate patterns versus local intrinsic-dimension data with distinct gates, memory measurement and end-to-end timings; do not infer high-dimensional acceleration from low-dimensional results. Separate exact grouping from approximate merging and test spectral/residual guarantees before any approximate merge.
