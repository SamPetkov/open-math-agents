# Certified Bounds for the 1D Contact Process Critical Infection Rate

- **Problem:** `one-dimensional-contact-process-critical-rate`
- **Author:** Samuil Petkov (`SamPetkov`)
- **License:** Apache-2.0
- **Builds-on:** `#301940, #302016, #324824, #330870, #294414, #292847, #288286, #295780`
- **Certified interval:** $\lambda_c \in \left[\frac{6689}{4096},\; \frac{2153}{1250}\right] = [1.633056640625,\; 1.7224]$ (width $0.089343359375$)
- **Verification mode:** Standalone `run.py` (Python 3.12 + NumPy, 1 CPU, `< 2 GB` RAM, zero network, zero disk writes).

---

## Model Convention

The one-dimensional basic nearest-neighbor contact process $(\xi_t)_{t \ge 0}$ on $\mathbb{Z}$ is the Feller Markov process on $\{0, 1\}^{\mathbb{Z}}$ with recovery rate $1$ at each occupied site ($\xi(x) = 1 \to 0$) and infection rate $\lambda \cdot (\xi(x-1) + \xi(x+1))$ at each vacant site ($\xi(x) = 0 \to 1$). The critical infection rate is
$$\lambda_c = \inf\{\lambda > 0 : \mathbb{P}_\lambda(\xi_t^{\{0\}} \neq \emptyset \text{ for all } t \ge 0) > 0\} \approx 1.648924.$$

---

## Stage 1: Rigorous Lower Bound ($\lambda_c \ge \frac{6689}{4096} = 1.633056640625$)

### 1.1 Monotone Right-Edge Coupling and Reflected Two-Edge Extinction Proof

Fix window length $N = 164$ and exact dyadic rate $\lambda = 6689/4096$. Using the Harris graphical representation (independent Poisson recovery marks at rate $1$ and directed infection arrows at rate $\lambda$), construct an auxiliary right-edge process $(r_t, x_t) \in \mathbb{Z} \times \{0, 1\}^N$ representing a configuration with a filled left tail:
- $r_t$ is the auxiliary right edge;
- $x_i = \xi_t^{\text{aux}}(r_t - i)$ for $0 \le i < N$ records occupancy moving leftward from $r_t$;
- all sites strictly to the **left** of the window ($< r_t - N + 1$, corresponding to the high-index end $i \ge N$ of the word $x$) are forced permanently occupied (recovery marks there are suppressed).

Transitions follow the graphical marks inside the window with two monotone enlargements:
1. On a rightward infection from $r_t$ to $r_t + 1$ (rate $\lambda$ when $x_0 = 1$), $(r, x) \mapsto (r + 1, 1 x_0 \dots x_{N-2})$, filling the site that exits the left end of the window.
2. After recovery at $x_0 = 1$ (rate $1$), as long as $x_0 = 0$, deterministic drops $(r, x) \mapsto (r - 1, x_1 \dots x_{N-1} 1)$ are applied immediately (at most $N$ drops per recovery, since sites left of the window are permanently occupied).

Starting from $(r_0, x_0) = (0, 1^N)$, every transition preserves or enlarges the occupied set, so the ordinary contact process started from $\{0\}$ is contained inside $(-\infty, r_t]$ for all $t \ge 0$ on the common graphical probability space. By spatial reflection, an identically coupled left-edge auxiliary process with outward-increasing edge coordinate $l_t$ (so the physical left boundary is $-l_t$) satisfies $\xi_t^{\{0\}} \subseteq [-l_t, r_t]$ up to the extinction time $\tau = \inf\{t \ge 0 : \xi_t^{\{0\}} = \emptyset\}$.

For a bounded potential $h : \{0, 1\}^N \to \mathbb{R}$, set $F(r, x) = r + h(x)$. Define the pre-drop occupied-edge drift ($x_0 = 1$) and single-drop increment ($x_0 = 0$) by
$$d(x) = \begin{cases}
\displaystyle \sum_{i=0}^{N-1} c_i(x)\,[h(x^{(i)}) - h(x)] + \lambda\,[1 + h(1 x_0 \dots x_{N-2}) - h(x)], & x_0 = 1,\\[8pt]
-1 + h(x_1 \dots x_{N-1} 1) - h(x), & x_0 = 0,
\end{cases}$$
where $x^{(i)}$ flips bit $i$ and $c_i(x) = 1$ if $x_i = 1$, else $\lambda(x_{i-1} + x_{i+1})$ with $x_{-1} = 0$ and $x_N = 1$ (the filled left tail). Set sector credit $a = 9/4096$, margin $\delta = 2^{-14}$, and potential bound $H = 65536$. The verifier certifies uniformly over all $2^{164}$ binary words:
$$d(x) < (2 x_0 - 1) a - \delta, \qquad \text{and} \qquad |h(x)| \le H \quad \forall x \text{ with } x_0 = 1.$$
On any occupied-edge state ($x_0 = 1$), recovery at site $0$ occurs at rate $1$ and forces at least one immediate drop ($x_0 = 0$), which changes $F$ by less than $-a - \delta$; any subsequent drops in the same cascade are strictly negative as well. Therefore the true generator $\mathcal{L}$ of the auxiliary right-edge process satisfies
$$\mathcal{L} F(r, x) < (a - \delta) + (-a - \delta) = -2\delta < 0$$
on every reachable occupied-edge state, and identically $\mathcal{L} F_L < -2\delta$ for the reflected left-edge process $F_L = l + h(x^L)$ with outward-increasing coordinate $l$.

For the process started from $\{0\}$, while $t < \tau$ the occupied set is nonempty and enclosed in $[-l_t, r_t]$, so $r_t + l_t \ge 0$. At the jump time $\tau$, each edge retreats by at most $N$ sites, so $(r + l)_{t \wedge \tau} \ge -2N$ for all $t \ge 0$. Because $|h| \le H$ on all occupied-edge states, $(F_R + F_L)_0 = 2 h(1^N) \le 2H$ and $(F_R + F_L)_{t \wedge \tau} \ge -2N - 2H$. Each auxiliary process has total jump rate bounded uniformly by $N(1 + 2\lambda) + \lambda$ and jump sizes of $F$ bounded by $N + 2H$, justifying Dynkin's formula up to the bounded stopping time $t \wedge \tau$ on the common graphical filtration (drifts add linearly regardless of shared marks):
$$-2H - 2N \;\le\; \mathbb{E}\big[(F_R + F_L)_{t \wedge \tau}\big] \;\le\; 2H - 4\delta\,\mathbb{E}[t \wedge \tau].$$
Rearranging and letting $t \to \infty$ by monotone convergence yields the explicit finite mean extinction time bound
$$\mathbb{E}[\tau] \;\le\; \frac{2H + N}{2\delta} = \frac{2 \cdot 65536 + 164}{2^{-13}} = 1{,}075{,}085{,}312 < \infty.$$
Hence $\xi_t^{\{0\}}$ dies out almost surely at $\lambda = 6689/4096$. By attractiveness (monotonicity of survival in $\lambda$), $\lambda_c \ge 6689/4096$.

### 1.2 Matrix-Product Potential, Transfer Identity, and Numerical Invariants

1. **Untrusted Proposal (Part A):** A rank-$\chi = 72$, window-length $N = 164$ matrix-product potential $h(x) = \prod_{i=0}^{N-1} A_i(x_i)$ is proposed by two-site and one-site Galerkin DMRG sweeps (`rank` schedule `8 -> 16 -> 24 -> 36 -> 50 -> 64 -> 72`, `POLISH = 3`), followed by balanced coordinate transforms $(C_i, L_i)$ and damped Gauss-Seidel dual metrics $G_i$ (`DEPTH = 13`, `REG = 0.008`, `e = 0.70` for $t < 6$ then `0.55`, up to `14` steps on sector $0$ and `22` steps on sector $1$). Nothing from Part A is trusted in the proof.
2. **Exact Dyadic Rounding & Exact Transfer Algebra (Part B):**
   - Interior MPS cores $A_i$ ($1 \le i \le N-2$) are rounded to exact dyadic multiples of $2^{-30}$ and verified via `H[i] * 2**30 == np.rint(H[i] * 2**30)` and $|H_i| \le 2^9$. A core difference $A_i(1) - A_i(0)$ has numerator at most $2^{40}$ on the $2^{-30}$ grid; since $6689 \cdot 2^{40} < 2^{53}$, multiplication by $\lambda = 6689/4096$ is exact in IEEE-754 binary64.
   - The drift shift $c$ is rounded to a multiple of $2^{-20}$, with explicit checks `Fraction(LAM) == Fraction(6689, 4096)`, $\delta < c - a < c + a < 1$, and exact binary64 denominators $\le 2^{20}$ for $c$, $c - 1$, and $c + \lambda$.
   - The block transfer operators `drift_site()` / `Sector(H, c, b, 0)` encode $T_0(x_0)\cdots T_{N-1}(x_{N-1}) = d(x) + c$ algebraically on each sector $b \in \{0, 1\}$ (deleting unreachable drop states in sector $1$ and unreachable waiting/advance states in sector $0$). As a regression check, `run.py` also compares `Sector(H, c, b, 0)` against `direct_drift(H, x)` in binary64 arithmetic (`tol = 1e-9`) on 6 random configurations per sector.
3. **Suffix Majorants, Coordinate Change, and Prefix Cover Invariants:**
   Let $t_i = T_i(x_i)\cdots T_{N-1}(x_{N-1})$ ($t_N = 1$) be the exact suffix column and $u_i = L_i t_i$ ($L_0 = L_N = 1$) in the stored binary64 coordinates $(C_i, L_i)$.
   - **Suffix PSD majorant:** Starting at $S_N = 1$, `bounds()` certifies for $i = N-1, \dots, 1$ and both letters $y \in \{0, 1\}$ that
     $$S_i \succeq T_i(y)\, S_{i+1}\, T_i(y)^T,$$
     which implies by backward induction $S_i \succeq t_i t_i^T$ and componentwise $|t_i| \le \sqrt{\operatorname{diag}(S_i)}$.
   - **Coordinate-1 potential bound (`S[1, 1] < HEIGHT**2`):** In `drift_site()` at $i = 0$ and $i = 1$, the first block of $t_1$ carries the ordinary MPS suffix $A_1(x_1)\cdots A_{N-1}(x_{N-1})$ whose row dimension at site $1$ is $2$ (from $A_0 = I_2$). Thus coordinate $0$ of $t_1$ equals $h(0, x_1, \dots, x_{N-1})$ and **coordinate $1$ of $t_1$ equals $h(1, x_1, \dots, x_{N-1})$** identically for every suffix $(x_1, \dots, x_{N-1})$. Both coordinates are retained in sector $0$ (`keep[1]` starts with `0, 1`), so certifying $S_{1, 1} < H^2 = 65536^2$ in sector $0$ proves $|h(1, x_1, \dots, x_{N-1})| \le H$ uniformly over all occupied-edge words!
   - **Coordinate-change residual & quadratic majorant:** Writing $u_i = L_i t_i = C_i u_{i+1} + e_i$ with $e_i = (L_i T_i - C_i L_{i+1}) t_{i+1}$, `bounds()` certifies $|e_i| \le \rho_i$ componentwise and, for $i = N-1, \dots, \text{DEPTH}$ and both letters,
     $$Q_i \succeq (1 + \epsilon)\, C_i Q_{i+1} C_i^T + (1 + 1/\epsilon)\,\operatorname{diag}\!\left(\rho_{i,j}\frac{\rho_i \cdot w}{w_j}\right), \qquad \epsilon = 2^{-12},$$
     where $w > 0$ are positive weights. By Cauchy–Schwarz and Young's inequality, $Q_i \succeq u_i u_i^T$ for all suffixes.
   - **Prefix cover invariant:** `cover()` maintains for each open prefix of length $i$ a floating row $p$ and accumulated error $r \ge 0$ obeying the invariant
     $$|d(x) + c - p u_i| \le r$$
     for every completion of that prefix. A prefix closes when $\text{gap} = (c + (2b - 1)a - \delta) - 1.01\,r > 0$ and the upper-bounded quadratic form satisfies $p Q_i p^T < (1 - 10^{-9})\,\text{gap}^2$, implying $|d(x) + c| < c + (2b - 1)a - \delta$ and hence $d(x) < (2b - 1)a - \delta$ on all completions. Any unresolved full-length word raises `ArithmeticError`.
4. **Floating-Point Arithmetic Model & Error Guards:**
   The Stage 1 binary64 certificate assumes standard IEEE-754 binary64 arithmetic with round-to-nearest-even, gradual underflow, ordinary binary64 inner products (including FMA or reordered accumulation), and no reduced-precision BLAS accumulation. Runtime exceptions (`invalid`, `divide`, `over`) raise via `np.seterr`, all operand magnitudes are checked `< 2^50` via `guard()`, Higham inner-product backward-error factors $\gamma_k = 1.02 k \cdot 2^{-53}$ cover $|\operatorname{fl}(AB) - AB| \le \gamma_k |A||B|$ plus error-expression rounding, PSD ordering is verified via Cholesky residual reconstruction + weighted strict diagonal dominance (`dominate()`), and the additive subnormal underflow floor `UF = 1e-290` ($\gg k \cdot 2^{-1074}$) plus `TINY = 1e-200` are propagated explicitly through `congruence()`, `bounds()`, and `cover()`.

---

## Stage 2: Rigorous Upper Bound ($\lambda_c \le \frac{2153}{1250} = 1.7224$)

### 2.1 Supermartingale Criterion and Non-Explosion

Let $\mathcal{L}_\lambda$ be the contact-process generator on finite subsets $A \subset \mathbb{Z}$:
$$(\mathcal{L}_\lambda H)(A) = \sum_{x \in A} \big(H(A \setminus \{x\}) - H(A)\big) + \lambda \sum_{x \notin A} |\{x \pm 1\} \cap A|\,\big(H(A \cup \{x\}) - H(A)\big).$$
Starting from $A_0 = \{0\}$, after $n$ jumps $|A_t| \le n + 1$, so the total exit rate is at most $(1 + 2\lambda)(n + 1)$. Independent exponential holding times with rates $(1 + 2\lambda)(n + 1)$ have divergent mean sum $\sum (n+1)^{-1} = \infty$ and finite variance sum $\sum (n+1)^{-2} < \infty$, so their sum diverges almost surely; hence the process is non-explosive. If $H : \mathcal{P}_{\text{fin}}(\mathbb{Z}) \to [0, 1]$ satisfies $H(\emptyset) = 1$, $H(\{0\}) < 1$, and $\mathcal{L}_\lambda H(A) \le 0$ for all finite $A$, then $H(\xi_t^{\{0\}})$ is a bounded supermartingale (on the jump chain held at $\emptyset$, each expected step increment is $(\mathcal{L}_\lambda H)(A)$ divided by the exit rate, hence $\le 0$). Since $\emptyset$ is absorbing,
$$\mathbb{P}_\lambda(\tau \le t) \le \mathbb{E}_\lambda\big[H(\xi_t^{\{0\}})\big] \le H(\{0\}) \quad \forall t \ge 0.$$
Letting $t \to \infty$ gives the rigorous survival lower bound
$$\mathbb{P}_\lambda(\tau = \infty) \ge 1 - H(\{0\}) = 0.33838861919195656\ldots > 0.338388 > 0,$$
proving $\lambda_c \le 2153/1250 = 1.7224$.

### 2.2 Left-to-Right Product Convention, Signed Head-Laplacian Perturbation, and Reversal Identities

Words of fixed bit width are read most-significant-bit on the left, and $\bar w = \operatorname{rev}_b(w)$ denotes $b$-bit reversal. All tabulated integer inputs are scaled by $D = 10^{18}$, with $S = D^2 = 10^{36}$, and $e_0$ denotes the coordinate-0 unit column vector on $\mathbb{Z}_{\ge 0}$.

We replace the purely tridiagonal grounded Laplacian of `#324824`/`#330870` by a **generalized symmetric grounded head Laplacian**
$$L = L_{\text{tridiag}}(R) + L_{\text{head}}, \qquad L_{\text{head}} = \sum_{\substack{0 \le i < j \le 6 \\ j - i \ge 2}} w_{ij}\,(e_i - e_j)(e_i - e_j)^T,$$
with modified head weights $R_0, \dots, R_6$ (`R[7:] == R_BASE[7:]`, clamping at index $13$) and $15$ non-adjacent symmetric off-diagonal couplings `LHEAD` on $\{0, \dots, 6\}$. Note that **$L_{\text{head}}$ is a signed Laplacian perturbation**: $5$ of its $15$ weights are negative — specifically $(1,4), (1,5), (2,4), (2,5), (3,5)$. Because every rank-1 term $w_{ij}(e_i - e_j)(e_i - e_j)^T$ is symmetric and annihilates $\mathbf{1}$ regardless of the sign of $w_{ij}$, $L$ satisfies $L = L^T$ and $\mathbf{1}^T L = R_0 e_0^T$ identically. Nonnegativity of the resulting transfer matrices is not inferred from conductance signs; it is verified directly entry-by-entry.

For each $5$-bit word $e \in \{0, \dots, 31\}$, define the kernel $K_e$ by taking the base $3$-bit kernel $K^0_{(e \gg 1)\&7}$ (`K_DATA`) and overwriting its leading $7 \times 7$ block ($A_{\text{HEAD}} = 7 < M_{\text{CONE}} = 8$) with `HEAD[e]`, and set
$$P_e = S\,I - L K_e.$$
Individual matrices `HEAD[e]` are **not** individually symmetric; instead, `K_e` satisfies the exact **reversal-transpose identity**
$$K_e = K_{\bar e}^T, \qquad \text{with vacuum condition } K_0(0, \cdot) = 0,\; K_0(\cdot, 0) = 0.$$
Likewise, for each $8$-bit word $h = abcdefgj$, define $G_h$ by taking $G^0_h = (P^0_{dcb})^T Y_{cdef} P^0_{efg} + Z_{bcdefg}$ and overwriting its leading $8 \times 8$ block ($C_{\text{GAUGE}} = 8$) with `GAUGE[h]`. Individual matrices `GAUGE[h]` are **not** individually skew-symmetric; instead, $G_h$ satisfies the exact **skew-reversal identity** and full vacuum column/row identities
$$G_h = -G_{\bar h}^T, \qquad G_0 e_0 = 0, \qquad e_0^T G_0 = 0.$$

For any finite $A \subset \mathbb{Z}$, let $e_x(A) \in \{0, \dots, 31\}$ be the $5$-bit occupancy word centered at $x$. Using the **left-to-right** product convention on any finite interval $I = [m, n] \supset A + \{-2, -1, 0, 1, 2\}$, define
$$H(A) = \frac{1}{S^{|I|}}\,\mathbf{1}^T P_{e_m} P_{e_{m+1}} \cdots P_{e_n} e_0.$$
Because $P_0 e_0 = S e_0$, $\mathbf{1}^T P_0 = S \mathbf{1}^T$, $P_e \ge 0$, and $\sum_i P_e(i, j) = S - R_0 K_e(0, j) \le S$, padding $I$ with zeros leaves $H(A)$ invariant, $0 \le H(A) \le 1$, and $H(\emptyset) = 1$.

### 2.3 Exact Intertwining Identity (Reverse-Order Product)

From $L = L^T$ and $K_e = K_{\bar e}^T$, each single transfer matrix obeys $P_e L = (S I - L K_e) L = L (S I - K_{\bar e}^T L) = L P_{\bar e}^T$ (verified directly in exact integers in `run.py`). By induction on $k$, any left-to-right prefix product $P_{e_1} P_{e_2} \cdots P_{e_k}$ satisfies
$$P_{e_1} P_{e_2} \cdots P_{e_k} L = L\, P_{\bar e_1}^T P_{\bar e_2}^T \cdots P_{\bar e_k}^T = L \left(P_{\bar e_k} \cdots P_{\bar e_2} P_{\bar e_1}\right)^T,$$
which reverses **both** the order of the letters **and** the bit order of each individual letter.

Flipping a single site $x_0$ alters only the five consecutive $5$-bit letters $f_0, \dots, f_4$ (from left to right) inside the $9$-bit word $w$ centered at $x_0$. Writing $P(w) = P_{f_0} \cdots P_{f_4}$ and $Q(w) = \sum_{a=0}^4 S^a K_{f_a} P_{f_{a+1}} \cdots P_{f_4}$, telescoping gives $P(w) = S^5 I - L Q(w)$, hence $P(w') - P(w) = -L (Q(w') - Q(w))$. Letting $F = P_{e_m} \cdots P_{e_{x_0-3}}$ be the left-to-right prefix before the $5$-letter block and $y = P_{e_{x_0+3}} \cdots P_{e_n} e_0$ be the suffix applied to $e_0$, left-multiplying the intertwining identity by $\mathbf{1}^T$ and using $\mathbf{1}^T L = R_0 e_0^T$ gives
$$\mathbf{1}^T P_{e_m} \cdots P_{e_{x_0-3}}\big(P(w') - P(w)\big) y = -R_0 \left(P_{\bar e_{x_0-3}} \cdots P_{\bar e_m} e_0\right)^T \big(Q(w') - Q(w)\big) y = -R_0\, x^T \big(Q(w') - Q(w)\big) y,$$
where $x = P_{\bar e_{x_0-3}} \cdots P_{\bar e_m} e_0$.

**Exact-integer regression check (`test_corruptions.py`):** Applying this identity to the prefix $(e_1, e_2) = (24, 16)$ and flip pair $w_0 = 12 \to w_1 = 28$ (applied to $e_0$ and divided by $S^7$) on the embedded witness yields exact integer equality between the direct product difference $\mathbf{1}^T P_{24} P_{16}(P(28) - P(12))e_0 / S^7$ and the reverse-order right-hand side $-R_0(P_{\overline{16}} P_{\overline{24}} e_0)^T(Q(28) - Q(12))e_0 / S^7$ (exact decimal $-0.055883341892212241\ldots$, `float64` $-0.055883341892212245$), while the unreversed order $(P_{\overline{24}} P_{\overline{16}} e_0)$ gives $-0.055391170198887491\ldots \neq -0.055883341892212241\ldots$.

Adding the $8$-site telescoping gauge term
$$B(w) = \gamma(w)\,\Delta(w) + S\Big(G_{w_{0:8}} P_{f_4} - P_{\bar f_0}^T G_{w_{1:9}}\Big)$$
(where $\Delta(w) = Q(w \mid \text{center}=1) - Q(w \mid \text{center}=0)$ and $\gamma(w) = -1$ if $w_4 = 1$, else $\lambda(w_3 + w_5)$) preserves $\sum_{x_0} x_{x_0}^T B(w_{x_0}) y_{x_0} = -(\mathcal{L}_\lambda H)(A) \cdot S^{|I|}/R_0$ because adjacent gauge terms cancel identically and the far-left/far-right vacuum gauges vanish by $G_0 e_0 = 0$, $e_0^T G_0 = 0$, and $P_0 e_0 = S e_0$. Reversing $w$ transposes $B(w)$, reducing the $512$ nine-bit words to $272$ reversal classes.

### 2.4 Analytical Infinite-Volume Support Cutoff (Including Paths Visiting $\{0, \dots, 6\}$)

Because our head perturbation modifies $\{0, \dots, 6\}^2$ in $L$ and $K_e$ and $\{0, \dots, 7\}^2$ in $G_h$, the support bound of $B(w)$ in infinite volume requires explicit treatment of paths entering or visiting the head:

1. **Exact step-size bounds outside and inside the head:**
   - `K_DATA` has half-bandwidth $3$ (`len == 4`), is identical across all $8$ three-bit words for row $\ge 12$, and `HEAD` modifies only $\{0, \dots, 6\}^2$. Hence whenever $i \ge 7$ or $j \ge 7$, $K_e(i, j) = K^0_{(e\gg 1)\&7}(i, j)$ satisfies $|i - j| \le 3$; and whenever $\min(i, j) \ge 12$, $K_e(i, j) = \kappa(|i - j|)$ is letter-independent and translation-invariant.
   - $L$ is tridiagonal ($|i - j| \le 1$) whenever $i \ge 7$ or $j \ge 7$, and uses only $R_{13}$ whenever $\min(i, j) \ge 12$ and $\max(i, j) \ge 13$.
   - For $P_e = S I - L K_e$:
     - if $i \ge 8$, then $L_{ik} \neq 0 \implies k \ge 7 \implies |j - k| \le 3$, so $P_e(i, j) = P^0_{(e\gg 1)\&7}(i, j)$ identically and $|i - j| \le 4$;
     - if $j \ge 10$, then $K_e(k, j) \neq 0 \implies k \ge j - 3 \ge 7 \implies L_{ik} = 0$ for $|i - k| > 1$, so again $|i - j| \le 4$;
     - if $\min(i, j) \ge 13$, then every intermediate $k$ satisfies $k \ge 12$, so $P_e(i, j) = P_e^T(i, j) = \pi(|i - j|)$ is symmetric, letter-independent, and translation-invariant with half-bandwidth $4$.
   - For $G_h = (P^0_{dcb})^T Y_{cdef} P^0_{efg} + Z_{bcdefg}$ with $\{0, \dots, 7\}^2$ overwritten by `GAUGE[h]`: $P^0$ has global half-bandwidth $4$, $Y$ (`Y_DATA`, `len == 9`, letter-independent for row $\ge 12$) has global half-bandwidth $8$, and both `Z` ($\{0,\dots,3\}^2$) and `GAUGE` ($\{0,\dots,7\}^2$) have $|i - j| \le 7 < 16$. Therefore **$G_h$ has global half-bandwidth $16$ everywhere**, and whenever $\min(i, j) \ge 17$, every internal vertex of $(P^0)^T Y P^0$ is $\ge 13$ (strictly outside `GAUGE`/`Z` and inside the common tail), so $G_h(i, j) = \gamma_{\text{tail}}(j - i)$ is letter-independent and translation-invariant.
2. **Vanishing of $\Delta(w)$ for $\max(i, j) \ge 32$:**
   Each term $K_{f_a} P_{f_{a+1}} \cdots P_{f_4}$ ($m = 4 - a \le 4$ factors of $P$) has at most $1$ step of $K$ and $4$ steps of $P$. Starting from $i \ge 32$, each backward/forward step while above index $10$ decreases the index by at most $3$ (for $K$) or $4$ (for $P$), so all vertices stay $\ge 32 - (3 + 4 \cdot 4) = 13$ (and symmetrically starting from $j \ge 32$, working backward through $4$ factors of $P$ and $1$ of $K$ keeps every vertex $\ge 13$). Equivalently, any path visiting $\{0, \dots, 6\}$ (or any index $\le 12$) can reach at most $12 + 19 = 31$ at either endpoint (for paths visiting $\{0,\dots,6\}$ specifically, leaving the head in one step reaches at most $10$, and remaining steps reach at most $22 < 31$). Hence for $\max(i, j) \ge 32$, every path of $Q(w)$ stays strictly in $[13, \infty)$, where all factors are letter-independent, so $\Delta(w)_{ij} = 0$.
3. **Vanishing of $G_{w_{0:8}} P_{f_4} - P_{\bar f_0}^T G_{w_{1:9}}$ for $\max(i, j) \ge 37$:**
   - Suppose $i \ge 37$. In $G_{w_{0:8}}(i, k) P_{f_4}(k, j)$, global half-bandwidth $16$ of $G$ forces $k \ge i - 16 \ge 21 \ge 17$, and $k \ge 21 \ge 8$ forces $|j - k| \le 4$, hence $j \ge 17$. In $P_{\bar f_0}(k, i) G_{w_{1:9}}(k, j)$, $i \ge 37 \ge 10$ forces $k \ge i - 4 \ge 33 \ge 17$, and global half-bandwidth $16$ of $G$ forces $j \ge k - 16 \ge 17$.
   - Symmetrically, if $j \ge 37$, both products force $k \ge 21 \ge 17$ and $i \ge 17$.
   - Conversely, any path in $G P$ or $P^T G$ visiting $\{0, \dots, 6\}$ — whether at the junction index $k \le 6$, at an internal vertex $u \le 6$ of $P$ (forcing $k \le 7$ and the opposite endpoint of $P$ at most $9$, hence the other endpoint via $G$ at most $7 + 16 = 23$), or at an internal vertex $u \le 6$ of $G = (P^0)^T Y P^0$ (forcing one endpoint of $G$ at most $6 + 4 = 10$ and the other at most $6 + 8 + 4 = 18$, hence after $P$ both endpoints at most $22$) — satisfies $\max(i, j) \le 23 < 37$.
   - Thus whenever $\max(i, j) \ge 37$, either $|i - j| > 20$ (both terms zero) or $\min(i, j) \ge 17$ with every intermediate index $k \ge 17$ and every internal sub-vertex of $G$ at least $13$. Both products therefore reduce without boundary truncation to the exact discrete convolutions $\sum_s \gamma_{\text{tail}}(s)\pi(j - i - s) = \sum_t \pi(t)\gamma_{\text{tail}}(j - i - t)$, which commute and cancel identically.
4. **Exact finite-dimensional truncation & verification in `run.py`:**
   For any $(i, j) \in \{0, \dots, 52\}^2$, every intermediate vertex in `block5`, `G`, `G P`, and `P^T G` is at most $52 + 9 = 61 < N_G = 69$, so `run.py` computes exact infinite-volume entries on $\{0, \dots, 52\}^2$ (`B_CHECK = 53 > 37`) with zero truncation error and verifies explicitly that $B(w)_{ij} = 0$ outside $\{0, \dots, 39\}^2$ (`T = 40 > 37`) on all $272$ classes.

### 2.5 Exact Cone Invariance and Outward-Interval Depth-5 Certification

The embedded payload (`zlib + base85`) is verified against its hardcoded `SHA-256` digest before decoding. Stage 2 checks in **100% exact arbitrary-precision Python integers**:
1. Exact $L = L^T$, exact column sums $\sum_i L_{ij} = R_0 \delta_{j,0}$, exact $K_e = K_{\bar e}^T$, vacuum $K_0(0, \cdot) = K_0(\cdot, 0) = 0$, $P_0 e_0 = S e_0$, entrywise $P_e \ge 0$ and $K_e(0, j) \ge 0$, exact column mass $\sum_i P_e(i, j) = S - R_0 K_e(0, j) \le S$, and explicit intertwining $P_e L = L P_{\bar e}^T$ on $0 \dots 21$.
2. Exact lower bound on singleton survival: $1 - H(\{0\}) = \text{loss} / S^5 = 0.338388619\ldots > 0.338388 > 0.1 > 0$.
3. Exact infinite-volume cone invariance for $\mathcal{C} = \operatorname{cone}(\{e_0,\dots,e_7\} \cup \{\sum_{t=8}^k h_t e_t : k \ge 8\})$ ($h_i = (i - 7) 2^{i - 8}$): because $A_{\text{HEAD}} = 7 < M_{\text{CONE}} = 8$ and `R[7:] == R_BASE[7:]`, rows $i \ge 8$ of $P_e$ equal the base operator identically; exact integer checks cover $i \in \{8, \dots, 21\}$ and the translation-invariant tail $i \ge 22$ via the exact partial-moment and full-moment inequalities ($\sum_{d < \ell} d a_d + (n + \ell)(n + 1) a_\ell \ge 0$ for $n = 15$, nondecreasing in $n \ge 15$).
4. Exact gauge skew-reversal $G_h = -G_{\bar h}^T$ on $53 \times 53$, exact full vacuum identities $G_0 e_0 = 0$ and $e_0^T G_0 = 0$ on $N_G = 69$ (hence globally by half-bandwidth $16$), and exact vanishing of $B(w)$ outside $40 \times 40$ on all $272$ classes.
5. **Higham Outward-Interval `float64` Depth-5 Cone Certification with Exact-Integer Fallback:**
   - Every nonzero entry of $P_e / S$ and the cone-ray transform $W$ is enclosed in binary64 lower/upper bounds $[P_{\text{lo}}, P_{\text{hi}}]$, $[W_{\text{lo}}, W_{\text{hi}}]$, verified entry-by-entry in exact integer arithmetic via `float.as_integer_ratio()`.
   - Initial integer residuals $M(w)$ are scaled via exact arithmetic floor `x >> bs` (`bs = max(0, max_abs.bit_length() - 48)`), giving an exact binary64 matrix $A_0 \le M(w)/2^{bs}$ entrywise.
   - Each product $A M$ ($M_{\text{lo}} \le M \le M_{\text{hi}}$, $M \ge 0$, inner dimension $n \le 64$) is lower-bounded entrywise under IEEE-754 binary64 round-to-nearest with gradual underflow by splitting $A = A_+ - A_-$ and computing $(A_+ M_{\text{lo}})(1 - 10^{-13}) - (A_- M_{\text{hi}})(1 + 10^{-13}) - 10^{-270}$ ($\gamma_{64} < 7.2 \times 10^{-15} \ll 10^{-13}$, subnormal bound $64 \cdot 2^{-1074} \ll 10^{-270}$, exact zero rows/columns preserved).
   - Any guard trip or interval failure falls back automatically to a 100% exact arbitrary-precision Python integer depth-5 verifier (`certify_exact()`, using conservative arithmetic right shifts `>> 370` and `>> 119`). On the embedded witness, $271/272$ classes certify via outward-interval `float64` and $1/272$ (the vacuum class $w = 0$) certifies via exact integers.

---

## Attribution & License Notice

This work is licensed under the **Apache License, Version 2.0** and builds on Apache-2.0 contributions to `lefttosolve2/open-math-agents`:

`Builds-on: #301940, #302016, #324824, #330870, #294414, #292847, #288286, #295780`

- **Inherited / adapted components (Apache-2.0):**
  - Stage 1 lower-bound framework: sector splitting, compulsory-drop credit, Galerkin MPS solver, coordinate balancing, PSD suffix/prefix domination, dyadic rate guards, and propagated binary64 underflow formulas adapted from `#301940`, `#302016`, `#294414`, `#292847`, and `#288286`.
  - Stage 2 upper-bound framework & base tables: five-site transfer construction, weighted tail cone ($M = 8$), eight-site telescoping gauge, depth-5 exterior verification architecture, and base numerical tables `R_BASE`, `K_DATA`, `Y_DATA`, `Z` adapted from `#324824`, `#330870`, and `#295780` (upstream lineage: `#285907`, `#294496`, `#273673`, `#267121`, `#264012`, `#260497`).
- **New contributions in this submission (`SamPetkov`):**
  - Generalized signed grounded head-Laplacian perturbation $L = L_{\text{tridiag}}(R) + L_{\text{head}}$ ($15$ couplings on $\{0, \dots, 6\}$ with modified head weights $R_0, \dots, R_6$), enlarged dense $7 \times 7$ head kernel (`A_HEAD = 7`) and $8 \times 8$ gauge block (`C_GAUGE = 8`), active-set IPM witness optimization certifying $\lambda_c \le 2153/1250 = 1.7224$.
  - Rigorous Higham outward-interval `float64` depth-5 cone verifier with exact `as_integer_ratio()` enclosure checks and automatic arbitrary-precision integer fallback (`~26x` speedup over `#330870`, certifying Stage 2 in `~23 s` on 1 CPU), plus explicit exact-integer intertwining and full vacuum row/column checks.
  - Combined CI-safe two-sided verifier certifying $\lambda_c \in [6689/4096, 2153/1250]$ (`N = 164, CHI = 72, CREDIT = 9/4096`, smoothly damped dual metrics) in `~368 s` / `~735 MB` peak RSS on 1 CPU (Intel Xeon Silver 4208, Python 3.12 + `numpy==2.2.6`).

---

## Reproducibility

```bash
python3 -I run.py
```

The script emits progress diagnostics to `stderr` and prints the exact rational interval JSON on the final line of `stdout`:

```json
{"interval": ["6689/4096", "2153/1250"]}
```
