# VAOS E-Compose — mathematical notes

## Symbols (all dimensionless, float64 implementation)

| symbol | meaning | SI | domain / type |
|---|---|---|---|
| x | input after support selection | 1 | real 8-vector |
| m(x) | main-effect design | 1 | real 41-vector, constant and clipped Legendre terms |
| b | main coefficients | 1 | real 41-vector |
| psi | ambient bounded basis | 1 | real 10-vector of scalar functions |
| B_a | shared dictionary | 1 | real 10x4 matrix, a=0,1,2,3 |
| z_a(t) | dictionary features B_a^T psi(t) | 1 | real 4-vector |
| p | pair index | 1 | integer 1,2,3 |
| a=(a_1,a_2,a_3) | dictionary IDs | 1 | {0,1,2,3}^3 |
| C_p | interaction coefficients | 1 | real 4x4 matrix, rank <=2 |
| R_p | selected 2 rows of C_p | 1 | real 2x4 matrix |
| W_p | coefficients for remaining rows | 1 | real 2x2 matrix |
| f_a | composed scalar prediction | 1 | real-valued function |
| e_I(a),e_O(a) | interior/exterior MSE of fitted candidate on a task | 1 | nonnegative scalars |
| H,C | homogeneous and composed finite sets | 1 | H subset C, sizes 4 and 64 |
| g(a) | joint success indicator | 1 | {0,1} |
| G_S | maximum success over set S | 1 | {0,1} |
| n | number of independently generated tasks | 1 | positive integer |
| Delta | mean paired coverage gain | 1 | [0,1] |
| alpha | one-sided error probability | 1 | (0,1) |

## Model and coefficient count

f_a(x)=b^T m(x)+sum_{p=1}^3 z_{a_p}(x_{2p-1})^T C_p z_{a_p}(x_{2p}).

For rank exactly two, choose any two independent rows R_p. The row space has dimension two, so each other row is a unique linear combination of the two selected rows. The two combinations form W_p. Reinsert the rows of R_p and W_p R_p in their original order, recovering C_p. The construction needs 8+4=12 continuous coefficients and a two-row index. Conversely, any such reconstruction has row space contained in span(rows R_p), hence rank <=2. For rank less than two, two selected rows spanning the row space suffice (coefficients need not be unique); pseudoinverse gives a representation. Finite precision may truncate very small singular directions; the archived run verifies the matrix and output reconstruction numerically rather than claiming exact arithmetic. Total continuous coefficients: 41+3*12=77. The dictionary identity needs 6 bits for three 4-way choices versus 2 bits for one common identity. Shared dictionary, pivot/support indices and serialization overhead are not included in 77. At float64, 77 floats occupy 616 bytes before metadata. All terms in f_a are dimensionless, as are MSE and success indicators.

## Nested coverage proof

For a fixed task, fit each candidate under the frozen algorithm. Define g(a)=1 exactly when e_I(a)<=1.05 e_I(fixed) and e_O(a)<=0.8 e_O(fixed); otherwise 0. Because H is a subset of C, every candidate in H is also in C with the same fitted coefficients and errors. The maximum of g over C is therefore at least the maximum over H. Since g is binary, G_C-G_H is either 0 or 1. A selector restricted to C cannot attain success greater than G_C on any task, because its selected candidate is a member of C. If there is a feasible interior candidate meeting the exterior threshold, the feasible candidate with the smallest exterior MSE also meets that threshold. If none exists, no feasible choice can succeed. The fixed baseline is always interior-feasible, so the oracle is well-defined. Summing the pointwise difference over n tasks and dividing by n gives Delta>=0, exactly the fraction of tasks newly covered by C. For independent bounded indicators, Hoeffding gives one-sided radius sqrt(log(1/alpha)/(2n)) around the empirical mean, even with different cell-specific probabilities; the design estimates an equal-weight mixture of 16 strata. The same bound applies to the paired gain indicator. This is not an upper bound over all possible coefficient optimizers, dictionaries, or data distributions. It is the ceiling of these finitely evaluated candidate fits. The lower and upper bounds are each one-sided 95% bounds, not a joint two-sided 95% interval.

## Limits

The model has additive pair contributions; this test does not establish a new irreducible operation or emergent mathematical function unavailable to arbitrary additive models. The 64 candidates cost more to fit than 4; no equal-compute or equal-total-bit causal claim. The additional factor-space diagnostic accesses exterior labels for a representational projection; its results cannot be interpreted as train-only generalization.
