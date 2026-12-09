# Implementation contract — blind-block-v001

This is a controlled compression of a prespecified, exclusively owned scalar block inside an actually trained teacher. It does not discover the location of a block or a universal element. All scientific settings are in config.json. Do not evaluate confirmation test grids until root seals every candidate and selection. Do not tune on confirmation outcomes.

## Files and ownership

- models.py, fitter.py, test_models.py: student implementation agent.
- teachers.py, test_teachers.py, theory.md: teacher/theory agent.
- verify.py: independent verifier agent. No importing student/teacher numerical forward functions.
- run.py, protocol.md, reporting: root.

All scripts are standalone in this directory, import siblings by name, use NumPy float64 and unittest, and do not mutate frozen sources. Python dictionaries must be JSON serializable in returned records; observations may use NumPy arrays. Never write into results from model/teacher/fitter functions.

The q passed to fitter/models calibration/selection is a reduced dictionary with ONLY `fitting`, `thresholds`, `arms`, `scramble_seed`. It contains no teacher architecture, teacher root seeds, family names, or split membership. `scramble_seed` is the independent config root_seeds.scramble. Teacher/evaluator APIs receive the full config.

## Candidate API: models.py

- `candidate_bank()` returns deterministic list of 39 dictionaries with `id` integer 0..38, `name`, `top`, `acts`, `slots`. Order: affine (2 slots); atomic four activations in config order; unordered parallel pairs (10); ordered chain pairs (16); homogeneous parallel width 3 (4); homogeneous parallel width 4 (4). Nonlinear graph count 38. No products or new primitive operators. `top` is affine/parallel/chain; affine acts=[]; atomic uses parallel.
- `predict(p, arm, x, jac=False)` returns y, or (y,J). Parallel p=[w,b,a] for each node, then [l,d]. Chain two nodes p=[w1,b1,w2,v2,b2,a,l,d]. Affine p=[l,d]. Same semantics as translation.py; Gaussian exp(-z*z/2).
- `output_indices(arm)` returns the linear output coefficient positions; `basis(p,arm,x)` returns design matrix in that order.
- `random_parameters(arm,rng,bound)` supplies internal w signed uniform(.3,4), b uniform(-2,2); chain v uniform(-2,2); output initially zero. No teacher or family metadata.
- `calibrate(p,arm,x,y,q)` returns a new p with least-squares output fit using rcond then clips all coefficients inside bounds by 1e-3. One LS call. Document clipping is not bounded-LS optimality.
- `denormalize(p,arm,mu,sd)` scales every output coefficient by sd and adds mu to output bias. No extra deployment constants.
- `select(records,q,stage='fit')` returns record index: validation feasible first, then smallest slots, then min max(rmse/.01,max_abs/.05), then stable index; otherwise lowest normalized risk, then slots/index. stage='fixed' reads initial validation errors. Selection only sees local observations.
- `student_bundle(arm,p_raw,head)` returns minimal deployable dict: schema=1, kind='student', graph={top,acts}, p=list, head=list. `deploy_predict(bundle,x)` handles student and teacher model definitions without teacher/generator imports. `deployment_sizes(bundle)` returns stored scalar count (len(p)+len(head)), float64 coefficient bytes, and length in bytes of canonical JSON (sort_keys=True,separators=(',',':'),allow_nan=False). Teacher bundle has schema=1,kind='teacher',acts=list16,p=list50,head=list7.

## Teacher API: teachers.py

- `specifications(q,split)` creates ordered opaque-ID specifications for development/confirmation/out_of_family. Private family/identity and teacher RNG may be stored but only observations reach fitter. Opaque ID and fit_seed use independent streams, not group-named IDs or teacher seeds.
- `train_teacher(spec,q)` trains the full network end to end with fixed head and 50 optimized block coefficients: 16 parallel units (balanced four activations, shuffled), affine bypass. Head array [beta,gamma,b,one,alpha,delta,e]; D(x,z)=one*z+alpha*tanh(beta*z+gamma*x+b)+delta*x+e; one=1, alpha in [.2,.6], beta in [.7,1.5], other b/gamma/delta/e bounded as documented. Head is created before training and never optimized. No duplicated-unit construction.
- Fit 256 midpoint inputs over [-2,2] to a generated latent target normalized by its own training mean/std. Primary families gated/windowed/phase/softplus, stress doublephase/chirp. Fixed ranges documented in code/theory; original target family is hidden from fitter. One random initialization with output LS, SciPy TRF analytic Jacobian, max_nfev=300, bound12. Preserve poor fits, boundaries, max-nfev stops; no retries/exclusions based on outcome.
- Returned teacher record has keys: `id`, `split`, `family`, `identity`, `fit_seed`, `spec`, `bundle` (minimal teacher deployment), `p0`, `training` (nfev,njev,status,cpu_seconds,wall_seconds,target_mean,target_sd,train_rmse,train_max,initial_rmse), `head_sha256`. Additional provenance allowed. All arrays serialized lists.
- `block_predict(record,x)` and `full_predict(record,x)` use saved teacher; `head_predict(head,x,z)` implements D. `observations(record,q)` returns ONLY `{id,fit_seed,x,y,xv,yv,mu,sd}`. x=96 midpoints, xv=96 independent sorted uniforms, y/yv normalized block values using train mean/std. No evaluation points generated in this function.
- `evaluation_inputs` returns `{xt: interior_array, xo: exterior_array}`. Full-output normalization uses the mean/std of the saved teacher full output on the same 96 observation training inputs, with floor=1e-12; it is never inferred from validation or test outputs.
- `evaluation_inputs(record,q)` called ONLY after seal: 512 stratified-jitter interior inputs and 256 per exterior side. All disjoint train/val and teacher construction inputs. Deterministic from private spec identity. `reference_target(record,x)` may expose normalized construction target to evaluator for teacher-quality reporting, never to fitter.

## Fitting API: fitter.py

- `fit_development(obs,q)` uses 3 random starts per nonlinear graph and max_nfev120; affine uses 1 LS only. Returns `{id,fit_seed,mu,sd,records:[...],by_graph:{graph_id_string:record_index},cost:{...}}`. by_graph picks min validation risk (not minimum slots because graph fixed), all 32 source teachers retained regardless success.
- `build_library(development_records,q)` creates warm bank (one selected final normalized p per development teacher per graph) and fixed scrambled bank (each INTERNAL coefficient column independently permuted across 32 donors, outputs refit later). Returns graph IDs, all donor IDs and coefficients, permutation indices, digest fields if useful. No confirmation observations. Keep source raw p = denormalize using donor mu/sd for unrelated reinjection control.
- `fit_confirmation(obs,library,q)` uses warm/cold/scrambled: each nonlinear graph scores 32 internal initial candidates after train-only output LS, then optimizes the best 2 by train MSE (stable ties). Cold bank has same count/LS/search using independent RNG; scrambled uses frozen marginal-preserving bank. Bank ranking never uses validation. All arms same graphs/starts/max_nfev80. Affine one LS per arm, no optimizer. Returns `{id,fit_seed,mu,sd,records:[...],selections:{warm_fit:index,warm_fixed:index,...},initialization_banks:[...],cost:{warm:{...},cold:{...},scrambled:{...}}}`.
- Each fit record: `arm` (dev/warm/cold/scrambled), `graph_id`, `start`, `donor_id` or null, `bank_index`, `p0`, `p`, `initial_train` [rmse,max], `initial_val` [rmse,max], `train` [rmse,max], `val` [rmse,max], `nfev`, `njev`, `status`, `cpu_seconds`, `wall_seconds`, `slots`. Count actual residual/jacobian calls separately if feasible. affine nfev=njev=0,status=100.
- initialization_banks retain ALL calibrated p0 candidates and train errors, plus selected bank indices per arm/graph; do not store only hashes. Costs separately record LS calls, bank search CPU, nonlinear fit CPU, wall times, nfev/njev/fit counts, all outcomes included.
- Fitter may import models, NumPy, SciPy, stdlib only. It must not import teachers or open teacher/spec files. Only permitted observations, frozen library and config influence fitting.

## Evaluation and controls (root)

Primary: warm_fit in 128 confirmation teachers (4 independent groups of32). Success requires local validation+interior-test RMSE<=.01,max<=.05, downstream validation+interior-test same thresholds after separate train-only output normalization, plus total deployment scalar ratio<=.5 AND canonical JSON byte ratio<=.5. Head exactly unchanged, no original block retained. Per-group exact binomial lower/upper at alpha/4, averaged for conservative one-sided95 bounds; PASS lower>.5, FAIL upper<.5, otherwise UNCERTAIN. Other methods, warm-cold and warm-scrambled paired stratified20000 bootstrap, fixed-internal transfer, exterior evaluation, OOD and teacher training quality are predeclared secondary/exploratory.

Controls: original teacher; block replaced by its training mean; original reinserted (sham, wiring test only); unrelated same-graph development compact model with raw donor p, deterministic source chosen without target observations. Compact reinjection equals direct replacement and is not another independent sample. All intermediate responses/selected deployments retained. No downstream refitting. Source library construction cost and teacher construction cost separate from per-target online cost. Do not infer speedup from coefficient or nfev counts.

Unrelated donor index is drawn uniformly from the selected warm_fit's same-graph library using default_rng(SeedSequence([fit_seed,901])). The chosen index/ID/raw coefficients are sealed before evaluation. Every candidate already satisfies the scalar-size threshold by construction (at most21 stored scalars versus teacher57); that threshold does not provide independent evidence about prediction fidelity.
