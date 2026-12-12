# Curvature v001 independent design review

Recorded before implementation validation or performance outcomes.

## Timing estimand

The experiment compares predictions committed within a nominal 0.15-second training budget on one CPU environment. The budget must include optimizer preparation, curvature construction, factorization/solve, line search, training and validation monitoring, and bookkeeping required to make the iterate available. Data generation, common initialization, and the final held-out test computation are excluded consistently. This is an implementation-dependent latency comparison, not a hardware-independent algorithmic complexity result.

A candidate iterate can be committed only after all required work, including its validation measurement, completes within the deadline. The wall clock cannot interrupt a BLAS call, so total execution may exceed the nominal budget. Store the overshoot separately and evaluate the last committed model; do not claim all wall-clock execution took at most 0.15 seconds.

Warm all relevant code paths, including Cholesky and line search, before timing. Execute single process with one BLAS thread and no competing local experimental computations. Randomize method order within seed/repetition blocks using a fixed seed; store execution order. Use two repeats to characterize local timing variation, but do not count repeats as independent statistical units.

## Fairness and identification

- All methods retain ReLU and exactly the same trainable architecture.
- Effective initial parameters, train/validation/test samples and target normalization match across methods for each task/seed.
- Development and confirmation seeds are disjoint and new relative to the earlier cycloid experiment. The four target formulas remain fixed; fresh seeds do not make fresh independent function families.
- Every method receives four predefined configurations on four development seeds and the same per-fit training budget.
- Per-task baseline selection among GD, momentum, Adam and GD with line search must use development data only. Freeze the baseline and all configurations before confirmation.
- The target-reaching score must preserve all nonattainment as censoring at the budget. At the seed-block level include the declared final-test no-harm and hit-count conditions.
- Final-test results must not select configurations, control methods, curve labels or model checkpoints.

## Numerical semantics to freeze

- The Jacobian is that of predictions, with columns matching the flattened parameter order.
- The Gauss–Newton matrix is positive semidefinite by construction. It is not the exact Hessian; the residual-weighted second-derivative term is generally nonzero when both hidden and output weights are trained.
- Positive damping makes the mathematical system positive definite. Never explicitly construct its inverse; solve by factorization.
- Define whether the line-search limit means 12 trials or 12 reductions. Record attempted evaluations, acceptance and failure.
- Define cached-curvature refreshes using accepted update counts or attempt counts, and record actual recomputations.
- A momentum direction that is not descending must be reset before Armijo; record resets.
- Define numerical failure and factorization failure behavior before observing outcomes.

## Planned checks

1. Independent finite differences for every output-Jacobian column and loss gradient.
2. Direct residual/Jacobian relation for the gradient; Gram symmetry and nonnegative spectrum within numerical tolerance.
3. Independent dense solves versus Cholesky, including residuals for diagonal and full matrices.
4. Independent updates for all eight optimizers, including Adam bias correction and curvature caching.
5. Armijo acceptance inequality and direction reset behavior.
6. Deterministic fake-clock tests for overshoot before and after validation, showing no late iterate is committed.
7. Saved-model reconstruction, row uniqueness, deadline validity, tuning and baseline selection, seed-block aggregation and exact interval recomputation.

## Limits of inference

Twenty-four independent seed blocks, each containing four fixed tasks and repeated timing, provide conditional evidence for this workload and implementation. Shared-host timing drift can introduce dependence that binomial intervals do not remove. Two timing repeats offer only limited information about latency tails. Report raw repeat variation, overshoot and all failures; do not treat numerical check counts or repeated fits as an increased independent sample count.
