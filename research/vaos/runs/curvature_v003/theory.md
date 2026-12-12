# Mathematical note — exact sample-space curvature construction

All quantities are dimensionless (SI 1) because inputs, model parameters, and targets are treated in normalized numerical coordinates. Dimensions below denote shapes, not physical units.

| Symbol | Meaning | Definition / domain / shape | SI |
|---|---|---|---|
| n,d,m,p | batch, input, hidden width, parameter count | positive integers; p=m(d+2)+1 | 1 |
| i,j,k,l | indices | i,j=1..n; k=1..d; l=1..m | 1 |
| X,x_i | batch and row | real n×d matrix, row d-vector | 1 |
| W,b,v,c | hidden weights, biases, output weights, bias | real d×m matrix, m-vectors b,v, scalar c | 1 |
| Z,H,A | preactivation, activation, output-weighted activation derivative | Z=XW+1 b^T; H=max(Z,0); A_il=v_l 1[Z_il>0]; n×m real matrices | 1 |
| f,y,r | predictions, labels, residual | f=Hv+c1; y real n-vector; r=f-y | 1 |
| L | mean squared loss | r^Tr/n, nonnegative scalar | 1 |
| J | prediction Jacobian | n×p, derivatives w.r.t. flattened W,b,v,c; away from ReLU kinks (at kinks implemented derivative convention 0) | 1 |
| C | unscaled sample Gram | JJ^T, symmetric PSD n×n | 1 |
| q | scalar MSE factor | 2/n >0 | 1 |
| G,g | Gauss–Newton matrix and gradient | qJ^TJ, qJ^Tr; p×p PSD matrix, p-vector | 1 |
| λ | damping | positive scalar | 1 |
| B,T | damped parameter/sample operators | B=qJ^TJ+λI_p, T=qJJ^T+λI_n; SPD | 1 |
| δ | GN direction | solution of Bδ=-g; p-vector | 1 |
| 1,I,⊙ | all-ones vector, identity, elementwise multiplication | shape inferred | 1 |

## 1. Exact contraction

For sample i, f_i = sum_l v_l max(sum_k X_ik W_kl+b_l,0)+c. At differentiable preactivations, partial derivatives are

∂f_i/∂W_kl=X_ik A_il; ∂f_i/∂b_l=A_il; ∂f_i/∂v_l=H_il; ∂f_i/∂c=1.

Using the definition of matrix multiplication, C_ij is the sum of all products of corresponding derivatives:

C_ij = sum_{k,l} X_ik A_il X_jk A_jl + sum_l A_il A_jl + sum_l H_il H_jl + 1.

Finite sums factor into (sum_k X_ik X_jk)(sum_l A_il A_jl). Adding the hidden-bias contribution gives

C_ij = (x_i·x_j+1)(A_i·A_j)+H_i·H_j+1.

Thus

**JJ^T = (XX^T+11^T) ⊙ (AA^T) + HH^T + 11^T.**

The identity also holds for the implemented Jacobian convention at a kink. It is a local identity at the current parameter vector, not an equality of nonlinear functions over finite steps.

## 2. Equivalent damped GN solve

The objective L=r^Tr/n has gradient g=(2/n)J^Tr at differentiable points. The linearized regularized least squares objective for the displacement is ||r+Jδ||²/n + λ||δ||²/2, whose gradient w.r.t. δ equals g+(qJ^TJ+λI)δ. For any nonzero u, u^TBu=q||Ju||²+λ||u||²>0, so B is SPD and invertible. Identically T is SPD because for nonzero z, z^TTz=q||J^Tz||²+λ||z||²>0. Direct multiplication gives BJ^T=qJ^TJJ^T+λJ^T=J^TT. Multiplication by T^{-1} gives BJ^TT^{-1}=J^T. Therefore δ=-qJ^TT^{-1}r satisfies Bδ=-qJ^Tr=-g, and uniqueness follows from B being invertible. QED.

Shape check: T is n×n, T^{-1}r is n-vector, J^T maps n to p, δ is p-vector. C terms are all n×n. Numerical evaluation uses Cholesky solves rather than explicit inverse formation.

## 3. Cost and scope

Explicit J storage is n p entries. Dense JJ^T contraction is O(n²p). Factored Gram construction uses XX^T, AA^T, HH^T: O(n²(d+m)) plus elementwise O(n²). The dual Cholesky still costs O(n³) and storage O(n²); J^T u can be formed by the analytic derivative blocks without J, O(n m d) arithmetic. Activations/weighted derivatives still cost O(nm) space. A smaller p can favor direct primal factorization (O(p³)) over dual routes. These are arithmetic/storage bounds, not runtime guarantees; constants, backend, temporary allocations, memory bandwidth and batch size matter.

## 4. Relation to prior art and classification

The sample Gram JJ^T is the empirical neural tangent kernel for scalar output. Structured finite-width kernel computation is a known research direction, e.g. Novak, Sohl-Dickstein & Schoenholz, *Fast Finite Width Neural Tangent Kernel*, ICML 2022, https://proceedings.mlr.press/v162/novak22a.html . Matrix-free curvature-vector products and iterative optimization are also established; this local single-layer identity and implementation are not claimed as a new mathematical operation. The candidate E-Kernel is an engineering research direction: identify reusable exact contraction patterns with cost-aware deployment and out-of-sample benefits.
