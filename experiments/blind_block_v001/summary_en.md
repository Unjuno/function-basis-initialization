# blind-block-v001 — result and scope

## Main result

At a prespecified scalar port in actually trained synthetic teachers, compact replacements preserved local and frozen-downstream behavior at the specified finite validation and interior evaluation points in **103/128 confirmation tasks (80.47%)**. The conservative one-sided 95% lower bound for the equal-weight mean over four families was **62.33%**, above the frozen 50% decision threshold. The primary compression hypothesis passed.

This is **not evidence that donor initialization outperforms random initialization**. Cold initialization succeeded on 102/128 tasks; the paired difference was +0.78 percentage points, with an exploratory stratified percentile-bootstrap interval of −5.47 to +7.03 points. Warm versus coefficient-scrambled initialization was +5.47 points, interval 0.00 to +10.94. Four secondary comparisons had no multiplicity adjustment.

Holding internal coefficients fixed yielded 30/128 warm successes, versus 31/128 cold and 33/128 scrambled. Output least-squares calibration and bank selection remained active in these fixed-internal controls. Twenty-seven of the 30 warm-fixed successes were softplus-family tasks. No broad no-retuning transfer claim is supported.

Out-of-family results were 9/32 warm, 5/32 cold, and 7/32 scrambled. **All eight policies failed the exterior joint local/full thresholds on every one of the 160 evaluation teachers.** Interior fidelity therefore does not establish global functional equivalence.

## Storage and experimental control

Teachers stored 50 trained block coefficients plus seven fixed downstream scalars. Successful warm replacements stored a median of 15 total scalars, range 12–21: a median 73.68% reduction. Their complete per-instance canonical model JSON ratio had median 0.29844, range 0.23412–0.41130. Shared evaluator/runtime code is excluded. The deployed model does not retain the teacher block, observations, generator, or donor library; output normalization is folded into affine output coefficients.

There were 32 development teachers, 128 confirmation teachers in four equal strata, and 32 out-of-family teachers. The fitter received only local observations, normalization statistics, an anonymous identifier, and an independent fitting seed. This is computational isolation, not human blinding, and the candidate dictionary incorporates prior knowledge of the primitive operators. All three initialization arms used 32 bank candidates and two nonlinear starts per non-affine graph, with identical online residual-evaluation caps and start counts. No capped run or poor teacher was excluded.

Public checkpoints fixed the scientific source before production, the independently verified library before confirmation teacher generation, and all deployment choices and raw-candidate hashes before held-out input generation. Complete raw files accompany the final release. This publication sequence is not an external trial-registration attestation.

## Verification and cost

The independent verifier does not import the scientific generation/fitting/evaluation modules. It recomputes teacher and student outputs, provenance, normalization, choices, deployment sizes, all prediction arrays and metric rows, exact binomial bounds, paired bootstrap summaries, and cost arithmetic. Verification passed; the largest absolute numerical discrepancy was 1.819e−12. Roundoff-equivalent bank ranking differences occurred in 42/18,720 banks; all 960 final selections agreed independently. The primary sample size remains 128 teachers, regardless of millions of internal checks.

The release contains 192 teachers, 40,640 student fit records (40,128 nonlinear), 584,160 online initial candidates, 960 selections, and 1,280 deployment/evaluation records. Complete raw results occupy 106,414,418 bytes. Verifying saved coefficients is distinct from rerunning optimization or reproducing measured timing.

On an Intel Xeon Platinum 8573C (recorded 2299.998 MHz, not locked), float64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, OpenBLAS 0.3.30, four worker processes and one BLAS thread each, confirmation fitting CPU seconds per teacher were warm median 0.859 [Q1 0.760, Q3 1.264], cold 0.926 [0.804, 1.460], scrambled 0.908 [0.791, 1.404]. Student residual batch size was 96; teacher training used 256. Development student/library cost was another 61.022 CPU seconds. NumPy used ILP64 BLAS while SciPy dgemm used int32 indices. No deployment-latency or end-to-end speed superiority hypothesis was tested.

## What remains unproven

Automatic discovery of the replacement port, multi-dimensional or real-data performance, continuous-domain error guarantees, universal reusable elements, superior donor weights, and end-to-end speed gains remain unestablished. Recognized “parameter elements” remain zero. The appropriate follow-up is a new frozen study of a precisely defined reuse benefit under total-cost accounting, using fresh confirmation tasks.

See [Japanese report](report_ja.md), [reproduction guide](reproduce.md), [full mathematical derivations](theory.md), [summary](results/summary.json), and [independent receipt](verification.json).
