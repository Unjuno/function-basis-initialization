# nested-init-v001 — confirmation protocol

Date: 2026-12-08 (Asia/Tokyo). Local freeze before confirmation fitting; this is not externally timestamped preregistration. Source `nested_init.py` is unchanged from the completed development run.

## Motivation and exposure

Previous grammar-search and insertion experiments failed to fit nested_phase even with the correct structure in 12/16 and9/16 cases, respectively, at their smaller two-start budget. Their counts are not used as a paired control here. Development seed202612083001 supplied16 new functions: direct15/16, staged_random13/16, staged_tangent12/16, with outer pass14/16,11/16,11/16. These data have been seen. No algorithm, hyperparameter, primary endpoint, planned confirmation seed or sample size was changed after development. Development observations are not pooled into confirmation.

## Objective and scope

Test whether observation-residual-based multilevel initialization improves a known-correct three-sine serial model. The structure is given to all arms. This is an optimization positive control. No graph discovery, unique parameter recovery, continuous-domain error guarantee or natural learned element is claimed.

## Data and isolation

Confirmation seed202612083002, 96 new independent function draws using exactly the earlier nested_phase generation distribution and RNG draw order. Half have no linear trend and half have a random signed trend. Fitters receive observations and initialization RNG identity only; teacher coefficients are not arguments of `run_arm`. Training96 midpoints in[-2,2], validation96 independent uniform positions. Normalize output by train population mean/std. Only train data govern initialization and parent expansion. Final depth3 fit chosen by smallest validation risk (maximum of RMSE/.01 and maximum-error/.05), then integer fit id. Test512 disjoint midpoints in[-2,2], outer512 points in[-4,-2)∪(2,4], generated after every fit vector and arm choice is written and hashed. Teacher exact coefficients are evaluated only after this seal.

## Arms and budgets

| Arm | Depth1/2/3 nonlinear fits | LS calls with2/3/4 columns | Initial candidates |
|---|---:|---:|---:|
| direct | 0/0/24 | 0/1216/0 | 1216 |
| staged_random | 4/8/12 | 0/1152/64 | 1216 |
| staged_tangent | 4/8/12 | 384/768/64 | 832 |

Every arm uses1216 useful linear LS calls, 24 nonlinear fits and max_nfev80 per fit (1920 residual-call cap per arm). This matches counts and caps, not FLOPs, actual evaluations or time. Analytic Jacobian calls, residual calls, LS dimensions, candidates, CPU time and wall time are recorded. Each arm is physically computed separately. Arm order rotates by function index. Four processes, one BLAS thread, float64. Full coefficient bounds[-20,20]; SciPy1.17 TRF, dense analytic Jacobian, ftol=xtol=gtol=1e-9, default x_scale=1. Actual environment is retained in pre_run.json.

Initializer frequencies .6..7, phases[-pi,pi], initial couplings[-1.6,1.6]. Full optimization bounds do not enforce the initialization ranges. Direct uses1216 independent raw nested hidden vectors, each with a three-column output LS estimate. The stage arms begin with64 frequency points and a four-column sinusoid/cosinusoid/input/constant LS; amplitude/phase conversion gives a one-sine model. All output LS estimates are individually clipped into(-20,20). Clipped LS is not asserted to solve a constrained LS problem; clip/rank-deficiency counts are retained.

Each stage chooses4 depth1, then8 depth2, then12 depth3 fits. A child inserts a sine into the innermost parent's argument while retaining the former parent coefficients. Random insertion uses96 draws per parent. Tangent insertion uses32 frequencies: regress the parent residual on the insertion sensitivity multiplied by sin/cos, convert coefficients to phase and coupling, cap coupling magnitude at1.6, try scales .5 and1, and refit output coefficients. If inferred magnitude<1e-6, substitute.25 before scaling. Each parent therefore consumes32 two-column+64 three-column solves. Candidate scores use the actual nonlinear training MSE.

Candidate selection sorts by training MSE then candidate id; it first avoids RMS prediction distances below.05, then fills by score if necessary. At each expansion, one best candidate from every parent is retained, and remaining starts are chosen from all candidates with the same rule. Mandatory representatives can be close to each other; no claim of global pairwise separation is made. Direct applies the same score/distance/fallback rule to its bank. All intermediate fits are retained. Validation is computed for logging at every depth, but read for selection only among final depth3 fits.

## H — falsifiable hypothesis

On this noiseless scalar generator, fixed point sets, software and compute envelope, staged_tangent increases the jointly validation-and-test-confirmed success rate by more than10 percentage points relative to direct. Both RMSE<=.01 and maximum absolute error<=.05 are required on validation and test separately. A SciPy termination status is not this success criterion.

## T — minimum verification and stopping

Fixed n_min=n=96 functions. Execute all96 without sequential stopping. Development16 and historical functions excluded. Function is the statistical unit. Primary paired difference uses20,000 percentile bootstrap resamples, separately within even/odd trend groups and equally averaged, RNGseed83002. Prespecified source/Jacobian checks occur before fitting; an independent verifier recalculates target generation, all saved fits, initial banks/choices/budgets, final evaluation, hashes and bootstrap without importing the model implementation.

## D — decisions

For the primary95% interval of the tangent-minus-direct rate difference, PASS when lower bound>.10, FAIL when upper bound<.10, otherwise UNCERTAIN. FAIL rejects the specified >10-point improvement at this interval rule; it does not by itself prove zero improvement. Superiority/inferiority around zero is reported separately when supported. Equality at the.10 boundary is UNCERTAIN. No optional sample-size extension.

Secondary descriptive endpoints: tangent-minus-random, random-minus-direct, outer pass, train/test error, eval/candidate counts, time, exact feasible coefficient certificate and per-function failures. Secondary intervals have no multiplicity correction and are not new primary claims. Development uncertainty is descriptive only.

## C — competing explanations / failure modes

Direct may improve mostly from many candidate screenings and restarts; staged early models may select a misleading basin. Tangent regression may be inaccurate for finite couplings or nearly zero sensitivities. Stage-random equality would undermine attribution to residual sensitivity. In-range success with failed outer evaluation would undermine an interpretation of generating-function recovery. Known grammar and parameter distribution give an informative prior unavailable in general discovery.

## U — uncertainty

Sampling uncertainty is represented by the paired stratified percentile interval. It is an approximate finite-sample interval, not a distribution-free coverage guarantee. Floating point error, local minima, finite train/validation/test grids, bound choices, prior distribution, noise-free setting, single dimension and shared-machine timing remain limitations. Numerical discrepancy checks are not confidence intervals. No metrological combined standard uncertainty u_c or coverage factor k is assigned: there is no physical measurement/error model supporting such quantities. Timing is a one-environment observation; report per-function median and range, HW/clock snapshot,96-point batches and worker/thread counts. Natural-element certificates remain0.
