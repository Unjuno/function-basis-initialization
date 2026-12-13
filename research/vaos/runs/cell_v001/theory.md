# Exact gate-region compression proof

## Symbols (dimensionless normalized regression)
|Symbol|Meaning|Domain/type|SI|
|---|---|---|---|
|n,d,p|batch size, input dimension, trainable scalar count|positive integers|1|
|x_i|input|R^d vector|1|
|Xbar_c|augmented inputs of cell c, rows [x_i^T,1]|n_c by (d+1) real matrix|1|
|c,n_c|full hidden gate pattern identifier, sample count in cell|finite index, positive integer|1|
|f_theta|scalar output fully connected ReLU network|real function|1|
|theta|all trainable weights and biases|R^p vector|1|
|a_l(x)|augmented input of layer l, including constant 1|real vector|1|
|b_l(x)|backprop derivative of scalar output w.r.t. preactivations at layer l|real vector|1|
|M_c|coefficient matrix for affine Jacobian in cell c|(d+1) by p real matrix|1|
|J,J_c|full Jacobian, cell rows|n by p, n_c by p real matrices|1|
|Q_c,Q|local and grouped orthonormal embeddings|n_c by k_c, n by k real matrices|1|
|k_c,k|retained rows per cell and total|min(n_c,d+1), sum of k_c|1|
|Jtilde,rtilde|compressed Jacobian and projected residual|k by p matrix, R^k vector|1|
|r|prediction minus target|R^n vector|1|
|mu|positive damping in unnormalized least squares|positive real scalar|1|
|delta|damped GN parameter update|R^p vector|1|
|I|identity matrix|appropriate square size|1|

## Proof
At fixed parameters, two samples in the same full hidden gate pattern use the same diagonal 0/1 masks at every hidden layer. Starting from x, the affine map of each layer followed by a fixed diagonal mask maps an affine function of x to another affine function of x. Induction implies all augmented activations a_l(x) are affine in x on the cell. Starting from the linear scalar output, reverse-mode backprop uses only the fixed parameter matrices and fixed masks, so all b_l are constant on the cell (ReLU derivative at 0 is chosen as 0 in this implementation). For each layer the derivative w.r.t. its augmented weight matrix is the outer product of a_l(x) and b_l. Each entry is affine in x. Concatenation over all trainable layers gives J_c=Xbar_c M_c for a fixed M_c. In particular rank(J_c)<=d+1.

If n_c<=d+1 set Q_c=I. Otherwise take a thin QR of Xbar_c, Xbar_c=Q_c R_c. Keep all d+1 orthonormal columns, even for rank-deficient Xbar_c. Thus Q_c^T Q_c=I and Q_c Q_c^T Xbar_c=Xbar_c in exact arithmetic. Multiplying by M_c gives Q_c Q_c^T J_c=J_c. Stack Q_c as disjoint-support block embeddings with the same permutation as the implementation. Then Q^T Q=I and QQ^T J=J.

Define Jtilde=Q^T J and rtilde=Q^T r. Since QQ^T is symmetric and idempotent,
Jtilde^T Jtilde=J^T QQ^T J=J^T J,
Jtilde^T rtilde=J^T QQ^T r=(QQ^T J)^T r=J^T r.
Consequently the unique minimizers of ||J delta+r||^2+mu||delta||^2 and ||Jtilde delta+rtilde||^2+mu||delta||^2 coincide: their normal equations are identical and mu>0 makes both normal matrices positive definite. Equivalently, for every delta, ||J delta+r||^2=||Jtilde delta+rtilde||^2+||(I-QQ^T)r||^2, and the last term is constant in delta.

The compressed dual solution is delta=-Jtilde^T (Jtilde Jtilde^T+mu I)^(-1) rtilde. Multiplication by the normal matrix yields -(Jtilde^T Jtilde+mu I)Jtilde^T (Jtilde Jtilde^T+mu I)^(-1)rtilde=-Jtilde^T rtilde because (Jtilde^T Jtilde+mu I)Jtilde^T=Jtilde^T(Jtilde Jtilde^T+mu I). Positive definiteness implies uniqueness. Damping is computed from the original trace; trace(J^T J)=trace(Jtilde^T Jtilde) also follows from the identity. No numerical truncation threshold is applied.

The dense dual factorization changes from n to k rows (storage for one dense matrix scales as k^2/n^2; Cholesky leading arithmetic scales as k^3/n^3), but the grouping and projection costs must be paid. These ratios do not assert measured end-to-end time or memory. With all gate patterns distinct, k=n, so no compression is possible. Nonlinear activations without fixed affine pieces and general vector-output networks require separate derivations. All matrix shapes are consistent: J^T J and Jtilde^T Jtilde are p by p, both right-hand sides are p-vectors, both dual systems have matching residual dimensions. All quantities here are dimensionless.
