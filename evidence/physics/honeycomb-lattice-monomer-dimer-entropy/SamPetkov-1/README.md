# A rank-260 enclosure for the honeycomb monomer–dimer entropy

Samuil Petkov · 15 December 2026

Count every matching of the brick-wall graph in the [problem statement](https://lefttosolve.com/physics/p/honeycomb-lattice-monomer-dimer-entropy), including the empty matching. The [claim](claim.json) encloses the natural logarithm of this count per vertex in the infinite-volume limit. Its width is **$4.06348\times 10^{-127}$**, and the two ends round to the same value at 126 decimal places. The interval lies strictly inside the [endpoints](https://github.com/rongou/open-math-agents/blob/6e3a5a9484aa5906d9bc64e9b50af3f85f407249/evidence/physics/honeycomb-lattice-monomer-dimer-entropy/rongou-1/claim.json) proposed by rongou in [#295970](https://github.com/lefttosolve2/open-math-agents/pull/295970). The ratio of the two claimed widths is about 26,943.35. This comparison uses the published endpoints of that proposal. The exact entropy remains open.

## Why a wider boundary helps

The costliest strip has $2^6\cdot260^2=4{,}326{,}400$ coordinates. The earlier calculation used rank 196 and nine moments, with $2^8\cdot196^2=9{,}834{,}496$ coordinates at the last order. Improving the boundary approximation lets us stop at seven moments. We replace the cubic polynomials in the two endpoint tests by quadratics. The degree-seven filters that certify the two spectral cutoffs are unchanged.

The code stores only upper triangles, coarsens small coordinates on a nonuniform grid, then packs the lengths separately from the significands. The levels for this rounding were estimated from the diagonal of a trial boundary fixed point. They are stored in the witness. The packed integers define the trial state exactly. Neither optimality of the trial state nor a bound for the compression error enters the proof. A tighter check on centered modular residues allows the larger matrices in the exact contractions.

## Replay

Run `python -I run.py` with Python 3.12 and NumPy 2.2.6. No data downloads are needed. The seven intermediate bounds go to standard error. The final JSON line on standard output contains a rational interval rounded out to 136 places. The claim is rounded out to 132 places to allow for harmless differences in trial vectors. Recompute the interval even when the displayed decimal agrees.

## Attribution

The verifier adapts [rongou's code](https://github.com/rongou/open-math-agents/blob/6e3a5a9484aa5906d9bc64e9b50af3f85f407249/evidence/physics/honeycomb-lattice-monomer-dimer-entropy/rongou-1/run.py) under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The source header records the earlier contributions by s-d-h, Ajaypal260, TheBeems, MoistGavin, Moussan, NickPlaysCrypto and Igor Kotenkov. Their provenance comments describe earlier versions. The current program uses the new rank-260 state, including both reflected boundary matrices. AI tools assisted with the calculation and checks.

## From the plane to one cylinder

Use a cylinder with $2m$ sites per row, $m=220$. For a site with an incident vertical dimer indicated by $i$, the two horizontal bits are governed by

$$
T_0=\begin{pmatrix}1&1\\1&0\end{pmatrix},
\qquad T_1=\begin{pmatrix}1&0\\0&0\end{pmatrix}.
$$

The row transfer matrix has entries $R_{ab}=\mathrm{tr}\prod_{j=1}^m T_{a_j}T_{b_j}$ for binary masks $a,b$ of length $m$. The trace closes the horizontal cycle. The two orientations of a row alternate, so the matching count at height $2r$ is the empty-mask diagonal entry of $(RR^\top)^r$. Every entry of $R$ is positive. Cyclicity makes $R$ commute with the cyclic shift and makes its transpose equal to $R$ composed with one shift. Thus $R$ is normal and symmetric on the shift-invariant subspace. The unique normalized positive Perron vector is shift invariant. With Perron value $\lambda$, the entropy per cylinder vertex is $\log\lambda/(2m)$.

For finite graphs of maximum degree three the matching roots $x$ satisfy $x^2\le8$. Evaluating the monic matching polynomial at $i$ gives $i^{|V|}$ times the matching count, so averaging $\tfrac12\log(1+x^2)$ over these roots gives the log matching count per vertex. By the path-tree identity in [Abért, Csikvári and Hubai, Theorem 2.2](https://arxiv.org/pdf/1405.6740#page=5), the moment of order $2j$ counts returns on rooted self-avoiding walk trees averaged over starting vertices. These returns reach depth at most $j$. For $j\lt 2m$ the plane and cylinder have identical limiting moments because a path joining two different lifts of a vertex must take at least $2m$ horizontal steps. The fraction affected by the free ends tends to zero.

With $x^2=4+4\cos\theta$ one has $\frac12\log(1+x^2)=\log 2+\Re\log(1+e^{i\theta}/2)$. The cosine terms below degree $2m$ cancel in the comparison. The tails together bound the difference in entropy by $2\sum_{j\ge2m}1/(j2^j)\le1/(m2^{2m-1})$.

## Seven integer contractions

Let $A_0,A_1$ be the two integer boundary matrices, $P$ the diagonal sign matrix and $s=10^{64}$. Define $f(a)=\mathrm{tr}\prod_j(A_{a_j}/s)$. This vector is shift invariant. Stack $k$ row transfers and sum the intermediate bits. For horizontal masks $x,y$ of length $k$, the local weights are

$$
(W_{ab})_{xy}=\sum_{a_0=a,\ a_k=b}\prod_{j=1}^k
     (T_{a_{j-1}}T_{a_j})_{x_j y_j}.
$$

Only intermediate bits are summed. At $k=0$ the weight is $\delta_{ab}$. Closing all three sets of indices horizontally gives

$$
H_k=\sum_{a,b} W_{ab}\otimes A_a\otimes A_b,\qquad
M_k=f^\top R^k f=\mathrm{tr}\big((H_k/s^2)^m\big).
$$

The boundary reflection $A_i^\top=PA_iP$ and reversing the masks give $H_k^\top=JH_kJ$, where $J$ acts on blocks by $(Jv)_x=P v_{\mathrm{rev}(x)}^\top P$ and is an orthogonal involution.

## Replaying the integer checks

A floating-point iteration and four defect corrections propose a vector $v$. The final test recomputes $z=H_kv$ from the signed 16-bit digits of that vector. Write $Q=2^{16}$ for the radix. A vector coordinate has magnitude below $Q^{16}$. Let $S$ bound the absolute row sums of both integer boundary matrices. Then every coordinate of $z$ is bounded by

$$L=Q^{16}S^2\max_x\sum_{a,b,y}(W_{ab})_{xy}.$$

We choose distinct trial-division primes $2^{21}\lt p\lt 2^{22}$ with product $M>4L$. All congruences use exact integers, including integers represented by binary64. For the latter the bounds on the sum of absolute products also bound every partial sum under reordering.

* Each input digit dot product is bounded by $16\cdot2^{15}2^{22}=2^{41}$. After subtracting a multiple of $p$ the code requires a residue of magnitude below $2^{21}$. The matrix entries modulo $p$ are below $2^{22}$. A boundary contraction has at most $2\cdot260$ products each smaller than $2^{43}$, hence its absolute product sum is below $2^{53}$. This tightened residue check is needed at rank 260. Each mixing row contains nonnegative coefficients with sum below $2^{29}$. The proposed rounded quotient is checked to have magnitude below $2^{31}$ before multiplying by $p$. Subtraction therefore yields an exact residue whenever the subsequent range test succeeds. No correctness property of quotient rounding is required beyond integrality and those checks.
* Multiply the output residues by the modular inverses of $M/p$ to get $0\le c_p\lt p$. The multiple of $M$ to subtract from $\sum_p c_p M/p$ is the nearest integer to $\sum_p c_p/p$, since $|z_i|/M\lt1/4$. Flooring each summand to 32 fractional bits introduces total error below $40/2^{32}$. Shifted numerators fit in signed 64 bits.
* Let $g$ be the leading coordinate of $z$ divided by $Q^{15}$ and rounded down. To recover the residual $z-gv$ the program subtracts radix expansions before carrying. At most 40 products of magnitude below $2^{38}$, a shift term with multiplier at most 40 and 16 products of magnitude at most $2^{31}$ enter a digit. Their sum fits in binary64's exact integer range. The carry calculation keeps at least 48 guard bits beyond $M$ and checks the final digit. The sum of place values times the maximum absolute digit in each plane bounds every residual coordinate. For the squared norm we multiply the square of this bound by the dimension.
* Each dot product of signed digit planes has at most $260^2$ products of magnitude at most $2^{30}$ before conversion to signed 64-bit integers. The accumulator adds at most 64 such dots. Python integers handle the final shifts. These calculations give $v^\top v,v^\top Jv$ and $v^\top J(z-gv)$.

Let $B=H_k/g$, $x=v/\|v\|$, $w=Jx$ and $\epsilon=10^{-65}$. The checks give $g>0$, $\|Bx-x\|\lt\epsilon$, $w^\top x>0.9$ and $\|BB^\top\|_F^2\lt1.0043$. To test the last inequality, expand $H_kH_k^\top$ into terms $(W_{ab}W_{cd}^\top)\otimes(A_aA_c^\top)\otimes(A_bA_d^\top)$ and sum pairwise Frobenius products. The column products have at most 64 summands bounded by $2000^2$ and fit in signed 64 bits. All Gram sums and the boundary products use Python integers.

In an orthonormal basis starting with $x$, write $B$ with first row $(t,b^\top)$ and lower blocks $(c,D)$. Then $|t-1|,\|c\|\lt\epsilon$. The top left entry of $BB^\top$ is $t^2+\|b\|^2$. The lower block dominates $DD^\top$, so $(t^2+\|b\|^2)^2+\|D\|^4\lt1.0043$. In particular $\|b\|\lt1/2$ and $\|D\|\lt0.26$. For $|u-1|\le4\epsilon$, the inverse of $uI-D$ has norm below 4. Hence $t+b^\top(uI-D)^{-1}c$ maps this real interval into itself. A fixed point gives an eigenpair $(\alpha,x+e)$ with $\|e\|\lt4\epsilon$ and $e\perp x$.

Reflection implies $\|B^\top w-w\|\lt\epsilon$. For $\rho=w^\top Bx/(w^\top x)$, this yields

$$
|\alpha-\rho|\le\frac{(1+1/0.9)\epsilon\cdot4\epsilon}{0.9-4\epsilon}\lt16\epsilon^2.
$$

In complex Schur form, the diagonal entries of $BB^*$ in that basis are squared row norms and dominate the squared eigenvalue moduli. Thus the sum of fourth powers of the eigenvalue moduli is bounded by $\|BB^\top\|_F^2$. Removing $\alpha$ leaves less than $1.0043-(1-4\epsilon)^4\lt0.26^4$. At $m=220$ the remaining $m$th powers contribute at most $0.26^m$ in absolute value. Raising the rational endpoints for $\alpha$ to power $m$, allowing this error and multiplying by $(g/s^2)^m$ bounds each $M_k$.

## Real spectral cutoffs and endpoints

Set $t=M_{3,\mathrm{lo}}/M_{2,\mathrm{hi}}>0$. The Rayleigh quotient of $Rf$ gives $\Lambda=\lambda/t\ge1$. For the full normal matrix $R/t$, mixed traces of degrees 1 through 14 give sums of $z^p\bar z^q$ over its eigenvalues. Contract the same torus vertically to obtain $\mathrm{tr}(C_{pq}^m)/t^{p+q}$. The first $p$ layers use $(T_iT_j)_{xy}$ and the next $q$ use $(T_iT_j)_{yx}$. The function `step` implements multiplication by $C_{pq}$ by carrying both initial vertical bits and closing the vertical trace. Each entry is positive by choosing empty vertical bits.

Integer Collatz–Wielandt inequalities enclose the Perron root of each $C_{pq}$ in $[l,u]$. The squared Frobenius norm follows by pairing two copies of each local matrix, summing over horizontal bits and tracing the resulting product. The code checks $4\|C_{pq}\|_F^2\le5l^2$, so every other eigenvalue has modulus at most $l/2$. Allowing relative error $(2^{p+q}-1)2^{-m}$ when raising the endpoints to power $m$ therefore suffices.

The two degree-seven filters in `TESTS` have real coefficients symmetric in the exponents. Each $P(z,\bar z)$ is real, making its square nonnegative even away from the real axis. The exact mixed-trace sum of squares is bounded above by a number strictly below $P(1,1)^2+P(c,c)^2$ for the relevant cutoff $c$. The translated polynomial coefficients all have one strict sign on the ray starting at 1 and on the tested outer ray from $c$. This proves that the absolute value cannot decrease on either ray. The Perron term already contributes at least $P(1,1)^2$, so all other real eigenvalues lie between $a=-0.00684$ and $b=0.13390941$.

Let $\mu$ be the spectral measure at $f$ for $R/t$ on the shift-invariant subspace. For each endpoint $c=a,b$, choose a quadratic $Q$ and define

$$
D_c=\int(x-c)Q(x)^2\,d\mu,\qquad
N_c=\int x(x-c)Q(x)^2\,d\mu.
$$

The support lies in $[a,b]\cup\{\Lambda\}$. Thus $(x-\Lambda)(x-a)\le0$ and $(x-\Lambda)(x-b)\ge0$ on the support. The exact interval evaluations show $D_a,D_b>0$, giving $N_a/D_a\le\Lambda\le N_b/D_b$. Midpoints propose the coefficients only. Outward rounding is used for the inequalities. The final logarithm uses power-of-two range reduction and the positive odd-power series for twice the inverse hyperbolic tangent. The cylinder error is included on both sides.
