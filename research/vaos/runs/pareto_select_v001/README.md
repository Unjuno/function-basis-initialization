# VAOS v007 E-Pareto / v008 E-Select

## Main result
The original v007 primary hypothesis and the subsequent independent exploratory v008 selection hypothesis both failed. No new elementary operator is certified. A key negative result is the pointwise oracle ceiling of the four fitted candidates used in v008: improving the selector alone cannot meet the chosen joint target within this menu.

## Counts and method
- v007: 64 new development tasks, 512 independent confirmation tasks; 192 development pair matrices from joint ridge fits; 3,584 rank-2 fits across 7 arms. Exact v006 generator, basis, ALS and chart inherited in `prior.py`. New seeds. Oracle support. 77 stored scalars per task (41 main effects and 3×12 rank-2 chart values), plus pivot/support indices; 44 shared dictionary scalars per arm in folded representation. Actual archive includes full and compact forms for verification, not a compressed deployment-size measurement.
- v008: 256 fresh tasks, 1,024 full-data fits and 2,048 384-point split fits = 3,072. Same frozen four v007 dictionaries. Random and boundary selection use only training labels, then select the corresponding full-data fit. The selected predictions are aliases, not extra fits. Dictionary identity requires two extra bits; the system needs all four shared dictionaries. The diagnostic oracle uses test labels and is not a deployable algorithm.
- Totals: 832 generated functions including development, 768 evaluation tasks, 6,656 rank-2 fits plus 64 development joint ridge fits. Do not use model counts as independent samples.

## v007 test medians
| Method | Inside MSE | Outside MSE | Dense-grid max amplification |
|---|---:|---:|---:|
| fixed | 0.010073924 | 4.462936 | 12.45364 |
| metric | 0.010080163 | 4.9443117 | 22.35208 |
| cut20 | 0.032107476 | 4.9855318 | 0.99435382 |
| penalty20 | 0.010081261 | 4.712789 | 19.976792 |
| pareto5 | 0.01010004 | 4.3681446 | 4.9999987 |
| pareto20 | 0.010081261 | 4.712789 | 19.976792 |
| pareto50 | 0.010080163 | 4.9443117 | 22.35208 |

Primary: Pareto20 versus both fixed and metric, at least 20% reduction in each region. 0/512; one-sided 95% Hoeffding upper 0.054088; FAIL. The dense-grid check confirms the specified amplification caps numerically; it does not prove continuum or pointwise bounds. Gap bounds for the discretized objective are recorded in dictionary.json. Some SLSQP starts reached the iteration limit; all accepted candidates were reorthonormalized and screened for feasibility. The Pareto20 solution is numerically equivalent to penalty20.

## v008 pilot
| Method | Joint successes / 256 | Inside MSE median | Outside MSE median |
|---|---:|---:|---:|
| fixed | 0 | 0.012404602 | 4.394597 |
| metric | 18 | 0.011204382 | 4.6480733 |
| pareto5 | 60 | 0.011271548 | 4.3643037 |
| cut20 | 25 | 0.032048598 | 4.3827251 |
| boundary | 44 | 0.01099804 | 4.1622809 |
| random | 39 | 0.01107602 | 4.2367907 |
| oracle | 85 | 0.011227081 | 3.7761988 |

Primary: boundary selector versus fixed, inside at most +5% and outside at least 20% reduction. 44/256; one-sided 95% upper 0.248367; FAIL. Oracle diagnostic 85/256 (33.20%); upper 0.408523. Oracle is pointwise optimal for the chosen joint event among the exact four fitted candidates; see theory.md. Boundary selection helps some local tasks but does not outperform the fixed Pareto5 arm on the joint event across all tasks. The marginal median MSE is not the median paired reduction. Paired reductions and family diagnostics are in JSON.

## Reproduce / inspect
Run from this directory with Python 3.13, NumPy, SciPy. Set OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, OMP_NUM_THREADS=1, BLIS_NUM_THREADS=1 before launching Python. `prior.py` is inherited and is not the v007 driver. The directory contains the sealed output of this run; first copy it to a separate work directory for reruns, since outputs will be overwritten. To reproduce, run:

```
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
python prepare.py
python evaluate.py 0 512
python summarize.py
python verify.py
cd selection
python run.py 0 256
python summarize.py
python verify.py
```

For archive integrity run `sha256sum -c SHA256SUMS` before modifying anything (from the top directory). See `prefit_source.sha256`, `dictionary.sha256` and `selection/prefit.sha256` for frozen files. Rerunning on a different build may change low-order floating point, optimization starts accepted, elapsed times and hashes. Local hash freeze is not external registration. The independent evaluators reconstruct predictions from the stored compact coefficients, not from ALS. Selection verifier checks stored validation-score argmins and oracle consistency but does not independently refit split models. The split fit algorithm and raw task seeds are supplied for rerunning.

## Limitations
Previous v007 optimizer/dictionary binary not available; exact v006 generator and fitter and v007 protocol available. This is a reconstructed implementation, not an exact byte-for-byte reproduction of prior v007 exploratory work. See recovery.md. One initial confirmation invocation timed out before producing any completed shard and was rerun with unchanged seeds/algorithm and enforced process-level BLAS thread limits. Four worker processes; float64. Oracle support masks and pairs are supplied; task distribution is synthetic and generated with a specific rank-2 structure. No unknown-family evaluation, real datasets, naturally trained networks, external reproducibility or cost-matched benchmark. Domain extrapolation uses uniform independently sampled coordinates in the specified regions. Gram estimates are grid approximations. v008 thresholds, candidate menu and split procedure were set locally before v008 generation by the assistant, not separately approved by the user. Family-level comparisons and oracle ceiling are descriptive/post hoc. New element certification: zero.

## Next step
Stop tuning only the selector or stability cap. Expand the functional menu with independently oriented factors or pair-specific mixtures, under equal deployed scalar budget and explicit dictionary identity overhead. Separate the effect of expanded candidate class from extra training compute. First test the oracle ceiling with new tasks, then test the deployable selector. A high oracle ceiling is necessary but not sufficient. See theory.md.
