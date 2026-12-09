# structural-element-v001 — confirmed negative result and fixed-bank ceiling

2026-12-10. 512 fresh confirmation teachers, 64 exploratory out-of-family teachers. The previous 32-teacher development library (1,280 fits) was reused unchanged. Every student uses 3 parallel activation units, affine skip, 11 fitted scalars and the same frozen 7-scalar head. All weights are cold-initialized. The 20 possible multisets of 3 primitives (ReLU/sin/tanh/Gaussian) are each fitted from 3 starts per teacher. Actual audit: 34,560 candidate fits; 69,120 counterfactual policy-prefix evaluations. The three primary policies each have exactly 24 online candidates. This is not equal total CPU expense.

## Primary

| Policy | Successes / 512 |
|---|---:|
| Local8 | 284 |
| Global8 | 288 |
| Random8 | 261 |
| Irrelevant8 (exploratory) | 292 |
| Uniform20 (exploratory) | 263 |

Local minus global: -0.78125 percentage points, wins/losses 4/8, simultaneous conservative 95% interval [-3.97230,+2.00009] pp. FAIL against pre-fixed >5pp margin.
Local minus random: +4.4921875 pp, wins/losses 30/7, interval [+0.96947,+9.29103] pp. UNCERTAIN against >5pp margin. Joint primary FAIL. Intervals invert binomial tails for discordance and conditional wins; eight tails each alpha=.00625, Bonferroni projection. Conditional on the frozen library and synthetic IID sampling model.

Out-of-family counts (64): 7,7,6,7,6. All 34,560 actual candidates fail the exterior local-and-head fidelity conjunction. Successful local8 JSON size ratio median .325464, range .315136–.336185. 18 vs 57 stored scalars, reduction 68.421%. 564/576 teacher optimizations reach the 120-evaluation cap; none excluded. Teacher imitation is not latent-target recovery.

## Post-hoc diagnostic (not a confirmatory endpoint)

The hindsight test oracle over all 60 saved candidates per teacher succeeds on 303/512. 209 have no feasible saved candidate. Global8 achieves 288; no selector of this fixed bank can improve the observed count by more than 15 (2.9296875 pp). Proof: for each teacher, a chosen candidate's binary success is at most the maximum over all candidates. Sum and subtract the global8 count. This is a finite saved-bank bound, not a population or expressivity bound; additional starts, iterations, or new graphs can change it.

Exhaustive fixed-subset hindsight coverage, sizes 1–8: 222,246,260,272,280,288,294,298. At size 8 all 125,970 subsets were checked. Maximum coverage subset graph IDs [10,12,14,15,16,17,18,19]; not a validated selector. Current global8 [15,19,14,11,12,13,9,18] coverage 288. Graph IDs are zero-based combinations with replacement of primitive IDs 0=ReLU,1=sin,2=tanh,3=Gaussian, in lexicographic order.

## Public checkpoints and validation

- Pre-run hash freeze: 072235632fe961bc0ba853d5c6bb400e5bf19ba8
- Pre-evaluation fit hash freeze: 591a30fc8c444765be4764dcdf1897917b6177ab
- Independent saved-result verification PASS: 3,818,367 numeric scalar checks, maximum absolute discrepancy 4.547473508864641e-13. No optimizer replay or external replication.
- fit.npz SHA256 e0684f628e2cce49479bb9e1f3c37db1a46be39b11ca9ea58a1f543cf88c6367
- evaluation.npz SHA256 0f31636ae1c0b4ca4fd3d2d26a3ea03083370d06c85c219b6e873daa569da8f7
- summary.json SHA256 02d47d73e80c50a1a31967bd0aa15f486789730a115ab9cbab4ccad5e90f8ad1
- Full reproducibility ZIP (27,136,560 bytes, distributed separately in chat): SHA256 797ae27128b61d68a19442a0a241a64c19c098d21e2f18410f44deb1670dbbd7. Contains exact source, frozen library, protocol, raw coefficients, all evaluation records, verifier, proof and manifest. Large binary originals are not in this PR.

Runtime: Linux, CPython 3.13.5, NumPy 2.3.5, SciPy 1.17.0, OpenBLAS 0.3.30, float64. Xeon Platinum 8573C, 2300 MHz snapshot not fixed, four workers, recorded worker BLAS max 1, residual batches 96 (student) and 256 (teacher), 60 vectorized candidates per teacher. Fit wall 46.5135 s, including teacher construction and records. No latency superiority claim.

Related work: Rice, The Algorithm Selection Problem (1976), DOI 10.1016/S0065-2458(08)60520-3; Feurer et al., Efficient and Robust Automated Machine Learning, NeurIPS 2015. No general novelty or element certification claimed.

Next: extend the candidate grammar and separately increase the optimization budget on fresh tasks, with matched 18-scalar models and candidate-count comparisons. Recognized parameter elements remain zero.
