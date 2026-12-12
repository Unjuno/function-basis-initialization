# VAOS v007/v008: mathematical interpretation

All variables are dimensionless (normalized synthetic inputs and outputs).

| Symbol | Definition / domain | Type | SI |
|---|---|---|---|
| K | inner-domain Gram matrix, positive definite, 10x10 | real matrix | 1 |
| L | outer-domain Gram matrix, positive semidefinite, 10x10 | real matrix | 1 |
| A | K^(-1/2) L K^(-1/2), 10x10 | symmetric PSD matrix | 1 |
| U | 10x4 matrix, U^T U = I | real matrix | 1 |
| P | U U^T, orthogonal rank-4 projector | real matrix | 1 |
| Q | I-P, complementary projector | real matrix | 1 |
| C_j | whitened pair interaction coefficients, 10x10, nonzero | real matrix | 1 |
| m | number of development interaction matrices (192) | positive integer | 1 |
| M | mean of (C_j C_j^T + C_j^T C_j)/||C_j||_F^2 | symmetric PSD matrix | 1 |
| r | subspace rank (4) | positive integer | 1 |
| tau | outer-to-inner energy amplification cap, nonnegative | scalar | 1 |
| lambda | nonnegative penalty multiplier | scalar | 1 |
| eta_i | eigenvalues of M-lambda A in descending order | scalar | 1 |
| J(U) | tr(U^T M U) | scalar | 1 |
| F | supremum of J over feasible U | scalar | 1 |
| e_j(U) | ||C_j-P C_j P||_F^2/||C_j||_F^2 | scalar | 1 |
| a | model identity in finite candidate menu | categorical | 1 |
| E_i(a), E_o(a) | held-out inner/outer mean squared error of a fitted model | scalar, nonnegative | 1 |
| g(a) | joint success indicator, 0 or 1 | scalar | 1 |
| a* | oracle choice minimizing E_o among models with E_i <= 1.05 E_i(fixed) | categorical | 1 |
| n,k | number of tasks, number of successes | nonnegative integers | 1 |
| pbar | mean of task-level success probabilities in the prespecified equal-weight mixture | probability | 1 |
| alpha | one-sided tail probability 0.05 | probability | 1 |

## 1. Exact relationship between the mode objective and double-sided projection error
Because P,Q are orthogonal complementary projections, the four blocks PCP, PCQ, QCP, QCQ are pairwise Frobenius-orthogonal (use P Q=Q P=0 and cyclic invariance of trace). Their sum is C. Hence

||C-PCP||_F^2=||PCQ||_F^2+||QCP||_F^2+||QCQ||_F^2.

Also ||QC||_F^2=||QCP||_F^2+||QCQ||_F^2 and ||CQ||_F^2=||PCQ||_F^2+||QCQ||_F^2. By trace cyclicity, ||QC||_F^2+||CQ||_F^2=2||C||_F^2-tr(U^T(CC^T+C^TC)U). Therefore the sum is at least the projection error and at most twice that error. Normalize by ||C||_F^2 and average:

(2-J(U))/2 <= mean_j e_j(U) <= 2-J(U).

Zero matrices can be excluded or treated with zero contribution and corresponding nonzero count; actual development matrices are nonzero. This is a surrogate for projection of fitted ridge matrices; not the prediction MSE, does not impose the rank-2 restriction, and says nothing directly about extrapolation. The exact stored objective is based on the regularized training fits. For independent x,y with whitened inner Gram I, the error of a pair matrix is its squared Frobenius norm; no independence assertion is made for fitted coefficients themselves. Units: normalized squared quantities divide identical squared units, leaving dimensionless values.

## 2. Upper bound on the constrained optimum
For any feasible U, U^T A U <= tau I, so tr(U^T A U) <= r tau. For lambda>=0,

J(U)=tr(U^T (M-lambda A)U)+lambda tr(U^T A U)
     <= sum_{i=1}^r eta_i + lambda r tau.

To justify the eigenvalue step, diagonalize H=M-lambda A in an orthonormal basis. Put w_i equal to the squared norm of row i of U in that basis. Then 0<=w_i<=1 (U U^T is a projector), sum w_i=r, and the trace equals sum eta_i w_i. Compared to the top-r sum, the difference is sum_{i<=r} eta_i(1-w_i)-sum_{i>r} eta_i w_i. The weights in the two sums total the same nonnegative number, and all first-sum eigenvalues are >= all second-sum eigenvalues, so the difference is nonnegative. Thus the bound holds, even if H is indefinite. Taking the smallest bound over any finite nonnegative multiplier grid is valid. Feasible J gives a lower bound on F. In this run the relative gap (upper-J)/upper was 5.65e-6 at tau=5 and 3.17e-8 at tau=20, for the discretized matrices in floating point. This is not a proof of exact global optimality or an interval-arithmetic certificate. All quantities dimensionless.

## 3. Oracle ceiling within a frozen menu
Let g(a)=1 if E_i(a)<=1.05 E_i(fixed) and E_o(a)<=0.8 E_o(fixed), 0 otherwise. The feasible inner-error set is nonempty since it contains fixed. The oracle a* minimizes outer MSE over this set. If any menu member a has g(a)=1, it is in the feasible set and E_o(a*)<=E_o(a)<=0.8 E_o(fixed). The oracle itself satisfies the inner constraint, hence g(a*)=1. Conversely, if g(a*)=1 it is a successful menu member. Thus g(a*)=max_a g(a). Any selector of one of these already fitted members is bounded pointwise by the oracle; this includes even selectors with access to the test labels. The empirical ceiling 85/256 therefore constrains only this exact fitted menu and criterion, not arbitrary compositions, alternative fitting or a larger dictionary.

For independent task indicators, not necessarily identically distributed, Hoeffding gives Pr(k/n - pbar >= t) <= exp(-2 n t^2) and the analogous lower-tail inequality. Setting t=sqrt(log(1/alpha)/(2n)) yields the one-sided upper confidence bound min(1,k/n+t). For oracle k=85,n=256 the upper bound is 0.4085233 (approximately 40.85%). The oracle diagnostic is post hoc, not a prespecified primary test; no simultaneous or multiple-comparison-adjusted coverage is asserted. The population interpretation requires the independent random-task model in the fixed 16-cell mixture and does not extend to real data. Counts, ratios and logarithm arguments are dimensionless.
