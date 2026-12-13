# Independent validation design review

Date: 2026-12-12 JST. This file records checks proposed before seeing confirmation outcomes.

## Identification and fairness

1. A cycloid is a parametric planar curve. A candidate activation must specify a single-valued branch and its tails. The exact regular arc proposed here is a valid branch with finite derivative; its use does not inherit a physical fastest-descent guarantee.
2. Common parameter initialization does not imply common initial outputs for distinct activations. Use shared absolute standardized-MSE thresholds, fixed on development only, for comparisons of iteration counts. If relative-to-initial thresholds are also reported, flag the different initial-function issue.
3. Compare the exact arc to a cubic Hermite smoothing with identical transition interval, endpoint values, and endpoint slopes. Otherwise an advantage cannot be attributed to cycloidal shape rather than smoothing width or displacement.
4. Learning-rate selection by final validation MSE optimizes final performance, not explicitly hitting time. State this decision in any speed claim. Keep all development budgets equal and never tune against confirmation results.
5. Nonattainment must remain in the statistics as censoring or failure. A median over only successful runs can make a worse method look fast.
6. Four synthetic function families with repeated seeds support conditional statements about those families, not a universal claim about deep learning. Seeds share a task distribution; do not count gradient evaluations or floating-point checks as independent statistical evidence.
7. Same network dimensions and trainable coefficient counts do not imply equal computational cost: the arc needs inversion and trigonometric operations. Report both updates and elapsed time, with sequential isolated timing if possible. Shared-host concurrent timings should be descriptive only.
8. Reparameterization comparisons require identical effective initial weights, using inverse transform, and the evaluated objective must be the original MSE. Loss transforms should also be reported using original MSE.
9. Physical trajectories may use a known endpoint as a boundary condition, but numerical optimization algorithms must not receive the true minimizer. Physical travel times are illustrative and are not training speed measurements.

## Planned independent numerical checks

- Forward values and analytic derivatives of each activation, with independent finite differences away from nondifferentiable points.
- Exact cycloid inverse residual and agreement with a bracketing root solver.
- Endpoint continuity, derivative continuity, and derivative range [0,1] for the exact arc and smoothing controls.
- Handwritten full-network gradient by random coordinate finite differences, excluding ReLU preactivations within finite-difference crossing distance.
- Coordinate inverse residual and equality of effective initial weights.
- Monotone loss-transform gradients by finite difference.
- Step-by-step equivalence of loss-transform descent with a separately implemented adaptive scalar learning rate.
- Exact cycloid coordinate singularity: zero Jacobian at a non-optimal point prevents movement.
- Schedule nonnegativity and declared normalization.
- CSV row counts, unique run identifiers, finite metrics, common seeds, tuning selections, and independent recomputation of final summaries.
