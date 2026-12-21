# Certified Global Minimum Energy of the 8-Atom Lennard-Jones Cluster ($E_8^*$)

**Author:** Samuil Petkov (`SamPetkov`)  
**Problem:** `lennard-jones-eight-atom-cluster-minimum`  
**Builds-on:** `#296671`

## 1. Certified Result

We prove rigorously that the global minimum energy

$$E_8^* = \inf_{x_1, \dots, x_8 \in \mathbb{R}^3} 4 \sum_{1 \le i < j \le 8} \left(\|x_i - x_j\|^{-12} - \|x_i - x_j\|^{-6}\right)$$

satisfies $E_8^* \in [\mathrm{lo}, \mathrm{hi}]$ with exact width $10^{-395}$ (395 decimal places; 399-character decimal endpoints in `claim.json`):

- `lo = -19.82148919215476063622914060124439904083150562895319676063567325092350703584719907191437636480246173071889674421192438895826454347007040383185740692167070337790479654772808582824150278935606424783843692264855279189717965146889710263770772418214534058064545712948526956421471578638069118800443448010746183580869935346384746316760839883979770064393791606560374786276051447031773726332030126669813763`
- `hi = -19.82148919215476063622914060124439904083150562895319676063567325092350703584719907191437636480246173071889674421192438895826454347007040383185740692167070337790479654772808582824150278935606424783843692264855279189717965146889710263770772418214534058064545712948526956421471578638069118800443448010746183580869935346384746316760839883979770064393791606560374786276051447031773726332030126669813762`

`run.py` is a self-contained verifier requiring only Python 3.12 and NumPy. All floating-point operations (dual parameter proposals and eigenvalue hints) are untrusted; every inequality in the proof is certified in exact Python `int` and `fractions.Fraction` arithmetic. The proof does not assume a priori existence of a global minimizer.

---

## 2. Equilibrium Rescaling & Optimal Scale Normalization

Under the equilibrium-distance rescaling $X_i = 2^{-1/6} x_i$ with squared pairwise distances $q_{ij} = \|X_i - X_j\|^2$, the physical potential $V(x)$ is identically

$$E(X) = \sum_{1 \le i < j \le n} \left(q_{ij}^{-6} - 2 q_{ij}^{-3}\right) = A(X) - 2 B(X),$$

where $A(X) := \sum_{i < j} q_{ij}^{-6}$ and $B(X) := \sum_{i < j} q_{ij}^{-3}$. Thus $\inf_x V(x) = \inf_X E(X) = E_n^*$.

**Lemma 1 (Optimal scale normalization).** *Let $X \in (\mathbb{R}^3)^n$ have distinct atoms ($q_{ij} > 0$, so $A(X) > 0$ and $B(X) > 0$). Define the uniform dilation $s := (A(X) / B(X))^{1/6} > 0$ and $Y := s X$. Then $A(Y) = B(Y) = B(X)^2 / A(X)$ and*

$$E(X) - E(Y) = A(X) - 2 B(X) + \frac{B(X)^2}{A(X)} = \frac{\big(A(X) - B(X)\big)^2}{A(X)} \ge 0.$$

*Proof.* Pairwise squared distances scale as $q_{ij}(Y) = s^2 q_{ij}(X)$, so $A(Y) = s^{-12} A(X) = B(X)^2 / A(X)$ and $B(Y) = s^{-6} B(X) = B(X)^2 / A(X)$, yielding $E(Y) = A(Y) - 2 B(Y) = -B(X)^2 / A(X) \le E(X)$. $\square$

We call a configuration $Y$ **scale-normalized** if $A(Y) = B(Y)$. By Lemma 1:
1. To prove $E_n^* > -T$ (used for $N = 7$ at $T_7 = 16.50539$) or $E_8^* \ge \mathrm{lo}$ (at sublevel $T_8 = 19.8209$), it suffices to treat scale-normalized configurations $Y$ with $E(Y) \le -T$ (since configurations with $E(Y) > -T_8 > \mathrm{lo}$ already satisfy $E(X) \ge E(Y) > \mathrm{lo}$).
2. For every scale-normalized configuration ($A = B$, $E = -A = -B$) and **every** scalar $\beta \ge 1$, the discrepancy $(2 - \beta)(A - B)$ vanishes identically, giving

$$A(Y) - \beta B(Y) = (\beta - 1) E(Y).$$

Hence every scale-normalized configuration with $E(Y) \le -T_n$ satisfies

$$A(Y) - \beta B(Y) + (\beta - 1) T_n = (\beta - 1)\big(E(Y) + T_n\big) \le 0 \qquad (\forall\, \beta \ge 1).$$

Both global branch-and-bound forests ($N = 7$ and $N = 8$) and the structural bounds are applied to scale-normalized configurations; Lemma 1 then extends the resulting global lower bounds unconditionally to all $X \in (\mathbb{R}^3)^n$.

---

## 3. Stage 1: Exact 395-Digit Local 4-Scale Certificate & Sharp Procrustes Capture Bridge

### 3.1 Exact Rational Upper Bound & Orthogonal Slice

`REF_P_INT` defines the 11 independent coordinates of a $C_s$-symmetric capped pentagonal bipyramid $P \in \mathbb{Q}^{8 \times 3}$ at precision $10^{-210}$, and `REF_LAM_INT` defines $\lambda \approx 2^{1/6}$ certified to satisfy $\lambda^6 \le 2 < (\lambda + 10^{-220})^6$. Exact rational evaluation in `verify_local_certificate()` checks:
- Physical upper bound $U := V(\lambda P) < \mathrm{hi}$, giving $E_8^* \le U < \mathrm{hi}$;
- Sublevel feasibility $E(P) < -T_8 = -19.8209$ and $U < -T_8$;
- Ambient gradient norm $\|\nabla E(P)\|_2 < G_{\lim} := 10^{-202}$;
- Marked-edge graph ($q_{ij} > S_8 = 1.94$) of the graph-ordered permutation $P_g$ equals the canonical reserved graph `008030508cc4a872`.

Let $Z \in \mathbb{Q}^{6 \times 24}$ span the 6 infinitesimal rigid-motion generators (3 translations and 3 rotations) at $P$, and define the 18-dimensional orthogonal slice $\mathcal{S} := \ker(Z)$. For any $X \in \mathbb{R}^{8 \times 3}$, define the Procrustes distance

$$D(X, P) := \min_{R \in O(3),\, t \in \mathbb{R}^3} \|X R - \mathbf{1} t^T - P\|_F.$$

Because optimal centering eliminates $t$ via $t = \frac{1}{8}\sum_i (R^T X_i - P_i)$ and $O(3)$ is compact, a minimizer $(R, t)$ exists for every $X$ (and $E$ is $O(3)$-invariant, including reflections). Setting $\tilde{X} := X R - \mathbf{1} t^T$ and $h := \tilde{X} - P$, first-order optimality with respect to translations and skew-symmetric rotations gives $\mathbf{1}^T h = 0$ and $P^T h = (P^T h)^T$, i.e., $h \in \mathcal{S}$ with $\|h\|_F = D(X, P)$ and $E(X) = E(P + h)$.

### 3.2 Signed Pair-Secant Penalty & 8-Matrix Convex Combination

For any $h \in \mathcal{S}$ with $\|h\|_F \le R_o$ and pair $(i, j)$ with $v = P_i - P_j$, $q = \|v\|^2$, and $w = h_i - h_j$, write $\Delta := \|v + w\|^2 - q = L + N$, where $L := 2 \langle v, w \rangle$ and $N := \|w\|^2 \ge 0$. Since $N = \|h_i - h_j\|^2 \le 2(\|h_i\|^2 + \|h_j\|^2) \le 2 \|h\|_F^2 \le 2 R_o^2 =: u$, we have $|L| \le 2 \sqrt{q u} < \mathrm{width}$ and $\Delta \in [-\mathrm{width}, \mathrm{width} + u]$. For $\psi(t) = t^{-6} - 2 t^{-3}$ and $\mathrm{slope} = \psi'(q) = f_{\mathrm{pair}}(q)/2$, the remainder $\psi(q + \Delta) - \psi(q) - \mathrm{slope}\cdot\Delta = \Delta^2 Q(\Delta) / \big(q^6 (q + \Delta)^6\big)$ has a degree-6 polynomial numerator $Q(\Delta)$ and strictly positive denominator on $[-\mathrm{width}, \mathrm{width} + u]$. Expanding $Q(\Delta)$ and $(q + \Delta)^6$ in the Bernstein basis on $[-\mathrm{width}, 0]$ and $[0, \mathrm{width} + u]$ (`exact_secants`) certifies rational lower bounds $\mathrm{left}$ (for $\Delta \le 0$) and $\mathrm{right}$ (for $\Delta \ge 0$).

Choose $a := \min(\mathrm{left}, \mathrm{right}) - 10^{-10} < \min(\mathrm{left}, \mathrm{right})$, set $b := \mathrm{left}$ if $a \ge 0$ else $\mathrm{right}$, and $k := \lceil a b / (b - a) \rceil_{10^{-10}}$ verified to satisfy $k \ge 0$ and $k \ge a$ (in particular, when $a < 0$, $k \ge 0$ enforces $b \le 0$). In both signs of $a$, $(b - a)(k - a) \ge a^2$ holds, so the quadratic completion

$$b(L + N)^2 - a L^2 + k N^2 = (b - a)\left(L + \frac{b}{b - a} N\right)^2 + \left(k - \frac{a b}{b - a}\right) N^2 \ge 0$$

holds for all $L \in \mathbb{R}, N \ge 0$. On the complementary sign of $\Delta = L + N$:
- If $a \ge 0$ and $L + N \ge 0$: either $L \ge 0$ (so $\mathrm{right}(L+N)^2 \ge a L^2 \ge a L^2 - k N^2$), or $L < 0 \le L + N$ (so $|L| \le N$ and $a L^2 - k N^2 \le (a - k) N^2 \le 0 \le \mathrm{right}(L+N)^2$).
- If $a < 0$ (hence $b = \mathrm{right} \le 0$) and $L + N < 0$: then $L < -N \le 0$, so $(L+N)^2 < L^2$; if $\mathrm{left} \ge 0$ then $\mathrm{left}(L+N)^2 \ge 0 \ge a L^2 - k N^2$, and if $\mathrm{left} < 0$ then $\mathrm{left}(L+N)^2 > a(L+N)^2 > a L^2 \ge a L^2 - k N^2$.

Thus for every pair $(i, j)$ and all $\|h\|_F \le R_o$,

$$\psi(q + \Delta) - \psi(q) - \mathrm{slope}\cdot L \ge \lfloor \mathrm{slope} \rfloor_{10^{-10}} N + a L^2 - k N^2.$$

To absorb the quartic penalty $-k N^2 = -k \|h_i - h_j\|^4$ into a quadratic form, use $\|h_i - h_j\|^2 \le 2(\|h_i\|^2 + \|h_j\|^2)$ to obtain, for $h \ne 0$ and convex vertex weights $\theta_t := \|h_t\|^2 / \|h\|_F^2$ ($\theta_t \ge 0$, $\sum_{t=0}^7 \theta_t = 1$),

$$\|h_i - h_j\|^4 \le 2 \|h\|_F^2 \sum_{t=0}^7 \theta_t \mathbf{1}_{t \in \{i, j\}} \|h_i - h_j\|^2 \le 2 R_o^2 \sum_{t=0}^7 \theta_t \mathbf{1}_{t \in \{i, j\}} \|h_i - h_j\|^2.$$

Summing over all 28 pairs shows that if each of the 8 vertex-indexed $24 \times 24$ penalized matrices $M_t$ in `verify_secant_ball()` (with pair coefficient $c_{ij}^{(t)} = \lfloor \mathrm{slope}_{ij} \rfloor - 2 R_o^2 k_{ij}\mathbf{1}_{t \in \{i,j\}}$, plus $100 Z^T Z - \gamma I$) is positive definite, then for every $h \in \mathcal{S}$ with $\|h\|_F \le R_o$,

$$E(P + h) - E(P) - \langle \nabla E(P), h \rangle - \gamma \|h\|_F^2 \ge \sum_{t=0}^7 \theta_t \, h^T M_t h \ge 0.$$

Positive definiteness of every $24 \times 24$ matrix in `verify_secant_ball()` and `verify_convex_ball()` is certified by `bareiss_pos_24()`, which forms the exact integer matrix $H = \lfloor 10^{10} M \rfloor - 24 I_{24}$ and verifies all 24 exact Bareiss Sylvester pivots are strictly positive. Because the entrywise floor error lies in $[0, 1)$, the difference $10^{10} M - H$ has diagonal entries $\ge 24$ and 23 off-diagonal entries of magnitude $< 1$, hence is strictly diagonally dominant ($10^{10} M - H \succ 0$), so $H \succ 0 \implies M \succ 0$.

### 3.3 Four-Scale Cascade: Two Sublevel Contractions + Radial Monotonicity

`verify_local_certificate()` certifies four nested balls in $\mathcal{S}$:
1. Outer secant ball $R_o = 0.15$: quadratic secant lower bound $\gamma_o = 22/25 = 0.88$ (8 matrices);
2. Middle secant ball $R_m = 0.03$: quadratic secant lower bound $\gamma_m = 6$ (8 matrices);
3. Inner strict-convexity ball $R_1 = 0.01$: $\nabla^2 E(P + h)|_{\mathcal{S}} \succeq \mu_1 I$ with $\mu_1 = 9/2 = 4.5$ ($\varepsilon = 1/20$, 1 matrix);
4. Tight strict-convexity ball $R_0 = 1/2000$: $\nabla^2 E(P + h)|_{\mathcal{S}} \succeq \mu_0 I$ with $\mu_0 = 19$ ($\varepsilon = 1/250$, 1 matrix).

From these four certificates, we prove that **every** configuration $X$ with $E(X) \le -T_8$ and $D(X, P) \le R_o$ satisfies $E(X) > \mathrm{lo}$:
- **Sublevel contraction $R_o \to R_m \to R_1$:** Let $\Delta E_{\mathrm{sub}} := -T_8 - E(P) > 0$. Exact rational checks verify $\gamma_o R_m^2 - G_{\lim} R_m > \Delta E_{\mathrm{sub}}$ and $\gamma_m R_1^2 - G_{\lim} R_1 > \Delta E_{\mathrm{sub}}$. Since $t \mapsto \gamma t^2 - G_{\lim} t$ is strictly increasing for $t \ge G_{\lim}/(2\gamma) \ll R_1$, no point in $R_m \le \|h\|_F \le R_o$ or $R_1 \le \|h\|_F \le R_m$ can satisfy $E(P + h) \le -T_8$. Hence $\{E \le -T_8\} \cap \{D(X, P) \le R_o\} \subseteq \{D(X, P) < R_1\}$.
- **Radial monotonicity on $R_0 \le \|h\|_F \le R_1$:** Line 747 verifies the exact inequality $G_{\lim} < \mu_1 R_0$ (under the legacy assertion label `'R1 -> R0 contraction'`, which certifies radial monotonicity rather than geometric sublevel containment in $R_0$). For any unit direction $v \in \mathcal{S}$ ($\|v\|_F = 1$), put $f(t) := E(P + t v)$ on $[0, R_1]$. Strong convexity on $B_{\mathcal{S}}(P, R_1)$ gives $f''(t) \ge \mu_1$ and $f'(0) = \langle \nabla E(P), v \rangle \ge -G_{\lim}$, so for all $t \in [R_0, R_1]$,
  $$f'(t) = f'(0) + \int_0^t f''(s)\,ds \ge -G_{\lim} + \mu_1 t \ge -G_{\lim} + \mu_1 R_0 > 0.$$
  Thus every point $P + t v$ in the annulus $R_0 \le t \le R_1$ satisfies $E(P + t v) \ge E(P + R_0 v)$, extending the energy lower bound from $B_{\mathcal{S}}(P, R_0)$ to the entire ball $B_{\mathcal{S}}(P, R_1)$.
- **Tight lower bound on $B_{\mathcal{S}}(P, R_0)$:** Strong convexity with modulus $\mu_0 = 19$ on $\|h\|_F \le R_0$ gives
  $$E(P + h) \ge E(P) - G_{\lim}\|h\|_F + \frac{\mu_0}{2}\|h\|_F^2 \ge E(P) - \frac{G_{\lim}^2}{2\mu_0} > \mathrm{lo}.$$

### 3.4 Sharp Procrustes Gram Capture Lemma

Let $P_{\mathrm{loc}}$ be the 10-digit rational rounding of $P_g$, verified to satisfy $\|P_{\mathrm{loc}} - P_g\|_F < \varepsilon_{\mathrm{loc}} := 10^{-8}$. Given weights $d_i \ge d_{\min} = 2/5$, set $D = \operatorname{diag}(d)$, $s = \|d\|_2^2$, $J = I - d d^T / s$, $Y_0 = J D P_{\mathrm{loc}}$, $Y = J D X$, $Z = Y_0 Y_0^T$, and $G = Y Y^T$. Suppose $Y_0^T Y_0 \succ L_{\mathrm{gram}} I_3$ ($L_{\mathrm{gram}} = 4/5$, verified by 3 exact Cholesky pivots in `exact_localized_margin()`) and $\|G - Z\|_F < \delta = 13/200$.

Choose $R \in O(3)$ from the polar decomposition so that $Y_0^T Y R \succeq 0$ is symmetric positive semidefinite. Then
$$(Y_0^T Y R)^2 = Y_0^T (Y Y^T) Y_0 = Y_0^T G Y_0 = (Y_0^T Y_0)^2 + Y_0^T (G - Z) Y_0.$$
For any unit vector $u \in \mathbb{R}^3$, putting $z = Y_0 u$ gives $\|z\|_2^2 = u^T Y_0^T Y_0 u > L_{\mathrm{gram}}$ and $u^T (Y_0^T Y R)^2 u = \|z\|_2^4 + z^T(G - Z)z \ge \|z\|_2^2 (\|z\|_2^2 - \|G - Z\|_F) > L_{\mathrm{gram}}(L_{\mathrm{gram}} - \delta)$, so $\lambda_{\min}(Y_0^T Y R) > \sqrt{L_{\mathrm{gram}}(L_{\mathrm{gram}} - \delta)}$, and by Weyl's inequality on the top-3 eigenvalues of $G$ and $Z$, $\lambda_{\min}(Y^T Y) = \lambda_3(G) \ge \lambda_3(Z) - \|G - Z\|_2 > L_{\mathrm{gram}} - \delta$. Setting $W := Y R + Y_0$ and $\Delta := Y R - Y_0$, we have $\Delta^T W = R^T Y^T Y R - Y_0^T Y_0 + (R^T Y^T Y_0 - Y_0^T Y R)$, which is symmetric because $Y_0^T Y R$ is symmetric, and $W^T W = R^T Y^T Y R + Y_0^T Y_0 + 2 Y_0^T Y R \succ (\sqrt{L_{\mathrm{gram}}} + \sqrt{L_{\mathrm{gram}} - \delta})^2 I_3$. Since $\Delta W^T + W \Delta^T = 2(G - Z)$ and $\operatorname{tr}((\Delta^T W)^2) = \|\Delta^T W\|_F^2 \ge 0$,

$$\|2(G - Z)\|_F^2 = \|\Delta W^T + W \Delta^T\|_F^2 = 2\operatorname{tr}(\Delta^T \Delta W^T W) + 2\operatorname{tr}\big((\Delta^T W)^2\big) \ge 2 \lambda_{\min}(W^T W)\|\Delta\|_F^2 \ge 2\left(\sqrt{L_{\mathrm{gram}}} + \sqrt{L_{\mathrm{gram}} - \delta}\right)^2 \|\Delta\|_F^2.$$

Since $\|G - Z\|_F < \delta$, taking square roots yields the strict bound $\|\Delta\|_F < \frac{\sqrt{2}\,\delta}{\sqrt{L_{\mathrm{gram}}} + \sqrt{L_{\mathrm{gram}} - \delta}}$. Moreover, $\Delta = D\big((X R - \mathbf{1} t_X^T) - (P_{\mathrm{loc}} - \mathbf{1} t_0^T)\big)$ for the $a$-weighted centroids $t_X, t_0$, so $d_{\min} D(X, P_{\mathrm{loc}}) \le \|\Delta\|_F$. By the triangle inequality and exact rational square-root brackets ($0.8944^2 < L_{\mathrm{gram}}$, $0.8573^2 < L_{\mathrm{gram}} - \delta$, $1.4143^2 > 2$),

$$D(X, P_g) \le D(X, P_{\mathrm{loc}}) + \|P_{\mathrm{loc}} - P_g\|_F < \frac{1.4143 \cdot (13/200)}{(2/5)(0.8944 + 0.8573)} + 10^{-8} < 0.13121 < 0.15 = R_o.$$

---

## 4. Weighted Hollow-Distance Identity, Rank-3 Spectral Dual & Multi-$\alpha$ Localization

Let $d = (d_1, \dots, d_n) > 0$, $a_i = d_i^2$, $s = \sum_i a_i$, $D = \operatorname{diag}(d)$, $J = I - d d^T / s$, and $G = (J D X)(J D X)^T \succeq 0$ ($\operatorname{rank}(G) \le 3$, $G d = 0$). Let $Q_{ij} = q_{ij}$ ($Q_{ii} = 0$) be the hollow squared-distance matrix, let $M$ be any symmetric hollow center matrix ($M_{ii} = 0$), and set $G_0 := -\frac{1}{2} J (D M D) J$ and $A_G := G - G_0$.

**Lemma 2 (Weighted hollow-distance-matrix identity).** *For $H := Q - M$ (hollow symmetric) and $A_G = -\frac{1}{2} J (D H D) J$,*

$$\sum_{1 \le i < j \le n} a_i a_j (q_{ij} - M_{ij})^2 = 2\|A_G\|_F^2 + s \sum_{i=1}^n \frac{(A_G)_{ii}^2}{a_i} + (\operatorname{tr} A_G)^2.$$

*Proof.* Because $J(D H D)J = -2 A_G$ and $J = I - d d^T / s$, we can write $D H D = -2 A_G + d v^T + v d^T$ for some $v \in \mathbb{R}^n$. Taking the diagonal uses $(D H D)_{ii} = 0$ to fix $v_i = (A_G)_{ii} / d_i$. Using $A_G d = 0$, the cross terms $\langle A_G, d v^T \rangle = d^T A_G v = 0$ vanish, giving
$$\|D H D\|_F^2 = 4\|A_G\|_F^2 + 2 \|d\|_2^2 \|v\|_2^2 + 2 (d^T v)^2 = 4\|A_G\|_F^2 + 2 s \sum_{i=1}^n \frac{(A_G)_{ii}^2}{a_i} + 2(\operatorname{tr} A_G)^2.$$
Dividing by 2 yields the identity. $\square$

For arbitrary dual multipliers $u \in \mathbb{R}^n$ and $\tau \in \mathbb{R}$, applying the convex tangents $s (A_G)_{ii}^2 / a_i \ge 2 u_i (A_G)_{ii} - a_i u_i^2 / s$ and $(\operatorname{tr} A_G)^2 \ge 2 \tau \operatorname{tr} A_G - \tau^2$, and defining $W := J \operatorname{diag}(u + \tau \mathbf{1}) J$ (so $\langle A_G, W \rangle = \sum_i (u_i + \tau)(A_G)_{ii}$ because $A_G = J A_G J$) and $B := G_0 - \frac{1}{2} W$, we obtain

$$\sum_{i < j} a_i a_j (q_{ij} - M_{ij})^2 \ge 2\langle G_0, G_0 - W \rangle - \left(\tau^2 + \frac{1}{s}\sum_{i=1}^n a_i u_i^2\right) + 2\|G\|_F^2 - 4\langle G, B \rangle.$$

- **Direct rank-3 spectral bound (`build_shifted_fast`, `top3_sq`):** For any $G \succeq 0$ with $\operatorname{rank}(G) \le 3$, Eckart–Young / von Neumann gives
  $$2\|G\|_F^2 - 4\langle G, B \rangle = 2\|G - B\|_F^2 - 2\|B\|_F^2 \ge -2 \sum_{m=1}^3 \max\big(\lambda_m(B), 0\big)^2.$$
  `build_shifted_fast()` forms the exact integer matrix $\mathrm{shifted} = \mathrm{unit} \cdot B$ ($\mathrm{unit} = 2 \cdot 400 \cdot s_{\mathrm{int}}^2 \cdot 10^5$, where $d_{\mathrm{int}} = 20 d$ and $s_{\mathrm{int}} = \sum d_{\mathrm{int},i}^2 = 400 s$). `top3_sq()` certifies upper bounds $b_m \ge \max(\lambda_m(\mathrm{shifted}), 0)$ ($m = 1, 2, 3$) by exact integer Bareiss Sylvester sign-change counts (`bareiss_count_above`) of $b_m I - \mathrm{shifted}$; zero pivots return `None` and retry larger slacks, guaranteeing valid bounds for repeated or negative eigenvalues.
- **Localized multi-$\alpha$ split (`exact_localized_margin`):** For any $\alpha \in \{13/20, 1/4, 1/20\}$ and target Gram matrix $Z = Y_0 Y_0^T$,
  $$2\|G\|_F^2 - 4\langle G, B \rangle = 2\alpha \|G - Z\|_F^2 - 2\alpha \|Z\|_F^2 + 2(1 - \alpha)\|G\|_F^2 - 4\langle G, B - \alpha Z \rangle.$$
  Whenever $\|G - Z\|_F \ge \delta$, the first term is $\ge 2\alpha \delta^2$, and minimizing the remaining rank-3 term over $G \succeq 0$ ($\operatorname{rank}(G) \le 3$) yields
  $$2(1-\alpha)\|G\|_F^2 - 4\langle G, B - \alpha Z \rangle \ge -\frac{2}{1-\alpha}\sum_{m=1}^3 \max\big(\lambda_m(B - \alpha Z), 0\big)^2.$$
  Rounding $S_{\mathrm{int}} = \lfloor 10^{12}(B - \alpha Z) \rfloor + 8 I_8$ adds a diagonally dominant positive semidefinite error matrix, so `top3_sq(S_int)` upper-bounds $\sum_{m=1}^3 \max(\lambda_m(B - \alpha Z), 0)^2$ exactly.
- **Combining with the scale-normalized scalar budget (`support_exact`):** For any scale-normalized configuration $Y$ with $E(Y) \le -T_n$, vertex loss budget $\sum_{j \ne i} \ell(q_{ij}) \le C_n$ ($C_7 = 21 - T_7$; $C_8 = 7 + T_7 - T_8$ by deleting atom $i$ and using $E_7^* > -T_7$), multipliers $r_i \ge 0$ ($\eta_{ij} = r_i + r_j$), $\beta \ge 1$, and $k > 0$:
  $$0 \ge (\beta - 1) T_n - C_n \sum_{i=1}^n r_i + \sum_{i < j} \phi_{ij}(q_{ij}) + k \cdot \mathrm{rank\_bound},$$
  where $\phi_{ij}(q) := (1 + \eta_{ij}) q^{-6} - (\beta + 2\eta_{ij}) q^{-3} + \eta_{ij} - k a_i a_j (q - M_{ij})^2$. Because $q^8 \phi_{ij}''(q) = 42(1+\eta_{ij}) - 12(\beta+2\eta_{ij})q^3 - 2 k a_i a_j q^8$ is strictly decreasing for $q > 0$, $\phi_{ij}$ has at most one convex-to-concave inflection point; `support_exact()` uses this monotonicity to certify an exact integer-floored lower bound on $\min_{q \in [\mathrm{lo}_{ij}, \mathrm{hi}_{ij}]} \phi_{ij}(q)$ via endpoint tests, an exact checked interior tangent bound, or rational Bernstein subdivision (`ratio_floor`). Thus `margin > 0` excludes every scale-normalized configuration in the box (direct leaf) or forces $\|G - Z\|_F < \delta$ (localized leaf, restricted strictly to `008030508cc4a872`).

---

## 5. Pair-Loss Profile, Structural Caps & Graph/Orbit Completeness

### 5.1 Piecewise-Linear Pair-Loss Profile (`build_profile`)

For the pair loss $\ell(q) = (1 - q^{-3})^2$, $\ell$ decreases on $(0, 1]$, vanishes at $q = 1$, increases on $[1, \infty)$, and is strictly concave ($\ell''(q) = 6 q^{-5}(7 q^{-3} - 4) < 0$) for $q > (7/4)^{1/3} \approx 1.2051$. `build_profile()` constructs the concave piecewise-linear lower envelope $p(m) := \min_{0 \le r \le 3} L_r(m)$ from knots $(m_0, b_0) = (2.83, 0.693)$, $(m_1, b_1) = (3.15, 0.806)$, $(m_2, b_2) = (3.80, 0.910)$ with initial slope $s_0 = 0.91$, chords $L_1, L_2$, and horizontal line $L_3 \equiv b_2$:

1. **Reduction to $x, y \ge 1$:** If $x < 1$ and $y \le 1$, then $x + y < 2 < m_0 - b_0 / s_0 \approx 2.068$, where $p(x + y) \le L_0(x + y) < 0 \le \ell(x) + \ell(y)$. If $x < 1 < y$, increasing $x$ to $1$ decreases $\ell(x)$ to $0$ while increasing $x + y$ (and $p$ is nondecreasing), so $\ell(x) + \ell(y) \ge \ell(1) + \ell(y) \ge p(1 + y) \ge p(x + y)$.
2. **Checked square $[1, S_{\max}]^2$ ($S_{\max} = 2.121$):** Adaptive quadtree subdivision certifies $\ell(x) + \ell(y) \ge \min(L_0, L_1)(x + y)$ on the entire square $[1, 2.121]^2$. In particular, every $(x, y) \ge (1, 1)$ with $x + y < m_0 = 2.83$ satisfies $x, y < 1.83 < S_{\max}$, and every unmarked pair $x, y \le S_8 = 1.94 < S_{\max}$ (including $x < 1 < y$ by replacing $x \mapsto 1$, and $x, y \le 1$ since $L_0(x+y) < 0$) obeys $\ell(x) + \ell(y) \ge \min(L_0, L_1)(x + y)$ using only lines $(0, 1)$.
3. **Beyond $[1, S_{\max}]^2$ ($x + y \ge m_0 = 2.83$):** At each knot $m_j$, 1,000-subinterval monotonicity bounds verify $g(m_j) := \inf_{x, y \ge 1,\, x + y = m_j} (\ell(x) + \ell(y)) \ge b_j$, and line 852 verifies $m_j / 2 > (7/4)^{1/3}$ (strictly inside the concave domain of $\ell$). For $m = (1 - \lambda) m_j + \lambda m_{j+1} \in [m_j, m_{j+1}]$ and $1 \le u \le v = m - u$: if $u \le m_j / 2$, then $m_j - u, m_{j+1} - u \ge m_j / 2 > (7/4)^{1/3}$ so concavity of $\ell$ gives $\ell(u) + \ell(m - u) \ge (1 - \lambda) b_j + \lambda b_{j+1}$; if $u > m_j / 2$, then both $u$ and $v$ lie in the concave region $[m_j / 2, \infty)$, so $\ell(u) + \ell(v) \ge \ell(m_j / 2) + \ell(m - m_j / 2) \ge (1 - \lambda) b_j + \lambda b_{j+1}$. For $m \ge m_2 = 3.80$, monotonicity of $g$ gives $g(m) \ge g(m_2) \ge b_2 = L_3(m)$. For $N = 8$, a pair $(x, y)$ with 1 marked edge ($y > S_8$) satisfies $1 + y > 2.94 > m_0$ (where $L_0 > L_1$, so lines $(1, 2, 3)$ suffice), and a pair with 2 marked edges ($x, y > S_8$) satisfies $\ell(x) + \ell(y) \ge 2 \ell(S_8) =: L_4$.

### 5.2 Weighted Midpoint Inequality, Marked-Edge Surplus Ordering & Squared-Distance Caps

Here $H_7 = 4.23$ and $H_8 = 7.6$ are upper bounds on **squared** pairwise distances $q_{ij} = \|X_i - X_j\|^2$ (Euclidean diameters $\le \sqrt{4.23} \approx 2.057$ and $\le \sqrt{7.6} \approx 2.757$ in equilibrium units).

For any atom pair $(u, v)$ at squared distance $q_{uv} = x$ and remaining atoms $w_1, \dots, w_{n-2}$ with midpoint displacements $z_i = X_{w_i} - \frac{1}{2}(X_u + X_v)$, the parallelogram identity gives $q_{u w_i} + q_{v w_i} = \frac{1}{2} x + 2\|z_i\|^2$. Assigning each $w_i$ a valid profile line $(a_i, b_i)$ ($a_i \ge 0$) with $W := \sum_i a_i > 0$ and applying the weighted-centroid variance identity $\sum_i 2 a_i \|z_i\|^2 \ge \sum_{i < j} \frac{2 a_i a_j}{W} \|z_i - z_j\|^2$ yields

$$\sum_{i=1}^{n-2} \big(\ell(q_{u w_i}) + \ell(q_{v w_i})\big) \ge \frac{W}{2} x + \sum_{i=1}^{n-2} b_i + \sum_{1 \le i < j \le n-2} w_{ij} q_{w_i w_j}, \qquad w_{ij} := \frac{2 a_i a_j}{W}.$$

- **Bisection conservatism (`quad_cost`):** For $w > 0, r > 0$, $h(q) = w q + r \ell(q)$ has derivative $q^{-7}\big(w q^7 + 6 r(q^3 - 1)\big)$, whose bracketed factor strictly increases from $-6 r$ at $q = 0$ to $w > 0$ at $q = 1$. The 18-step bisection maintains $a < q^* \le b \le 1$; since $w q$ increases and $r \ell(q)$ decreases on $(0, 1]$, $\phi(w, r) := \inf_{q > 0}(w q + r \ell(q)) = w q^* + r \ell(q^*) \ge w a + r \ell(b) = \texttt{quad\_cost}(w, r)$.
- **$N = 7$ (`prove_diameter_7`):** Combining the midpoint bound with the total-loss budget $\sum \ell \le C_7 = 21 - T_7$ certifies $q_{ij} \ge Q_7 = 0.68$, marked-edge count $|E| \le 5$ ($S_7 = 1.97$, since $6 \ell(S_7) > C_7$), and squared diameter $q_{ij} \le H_7 = 4.23$.
- **$N = 8$ (`prove_n8_caps`):** Using $E_7^* > -T_7$ and $T_{\mathrm{cap}} = 19.815 < T_8 = 19.8209$, single-atom deletion gives $\sum_{p \ne u} \ell(q_{up}) < C_{\mathrm{cap}} = 7 + T_7 - T_{\mathrm{cap}}$, establishing $q_{ij} \ge Q_8 = 0.699$, max marked degree $\le 4$ ($5 \ell(S_8) > C_{\mathrm{cap}}$), and total marked edges $|E| \le 10$ ($11 \ell(S_8) > 28 - T_{\mathrm{cap}}$). For a marked edge $(u, v)$ ($q_{uv} = x > S_8$) with $k$ one-marked neighbors, $d$ two-marked neighbors, and $m$ internal marked edges among the 15 pairs $\{w_i, w_j\}$, taking $(1 - r)$ times the summed two-vertex deletion budget ($< 2 C_{\mathrm{cap}}$) plus $r$ times the full-cluster budget ($\le 28 - T_{\mathrm{cap}}$) for any $r \in (0, 1]$ gives
  $$(2 - r)\ell(x) + \sum_{i=1}^6 \big(\ell(q_{u w_i}) + \ell(q_{v w_i})\big) + r \sum_{i < j} \ell(q_{w_i w_j}) < 2 C_{\mathrm{cap}} + r(28 - T_{\mathrm{cap}} - 2 C_{\mathrm{cap}}).$$
  Each marked internal pair contributes at least $w_{ij} S_8 + r \ell(S_8)$, a surplus $\Delta(w_{ij}, r) := w_{ij} S_8 + r \ell(S_8) - \phi(w_{ij}, r)$ over the unmarked floor $\phi(w_{ij}, r)$. By the envelope theorem, $\partial_w \Delta(w, r) = S_8 - q^*(w) \ge S_8 - 1 > 0$, so the sum over any $m$-subset $S$ of internal edges is minimized by the $m$ smallest weights $S_{\min}$:
  $$\sum_{e \in S}(w_e S_8 + r \ell(S_8)) + \sum_{e \notin S} \phi(w_e, r) \ge \sum_{e \in S_{\min}}(w_e S_8 + r \ell(S_8)) + \sum_{e \notin S_{\min}} \texttt{quad\_cost}(w_e, r).$$
  Binary search over integer hundredths $x \in [194, 760]$ certifies all 98 exact $(k, d, m)$ squared-distance caps (covering every admissible triple with $k + 2d \le 6$ and $m \le 9 - k - 2d$) and global squared diameter $H_8 = 7.6$; `root8()` applies the conservative upper bound $\min(7.6, (\mathrm{caps}[k,d,m] + 1)/100)$ on each marked edge.

### 5.3 Canonical Graph Enumeration & Orbit-Splitting Coverage Induction

- **Hereditary graph completeness (`enumerate_graphs`, `canonical_graph`):** Deleting a minimum-degree vertex $v$ (degree $d$) from any $n$-vertex graph $G$ with $\Delta(G) \le \Delta_{\max}$ and $|E(G)| \le E_{\max}$ yields an $(n - 1)$-vertex graph $G'$ with $\Delta(G') \le \Delta_{\max}$, $|E(G')| = |E(G)| - d$, and every vertex $j$ satisfying $\deg_{G'}(j) + \mathbf{1}_{j \sim v} = \deg_G(j) \ge d$ (hence $d \le \min_j \deg_{G'}(j) + 1$). Thus every admissible graph is reached by one-vertex augmentation from a canonical $(n-1)$-vertex representative (generating all 40 canonical $N = 7$ graphs and all 1,134 canonical $N = 8$ graphs). In `canonical_graph`, twin vertices in a color class share identical adjacency outside themselves, so every internal permutation is an automorphism and testing a single representative ordering preserves the exact lexicographic minimum.
- **Orbit-splitting coverage induction (`edge_group_n`, `orbit_split_m`):** At the root of each graph $G$, `edge_group_n()` computes the full finite automorphism group $\Gamma_0 = \operatorname{Aut}(G)$ (verifying $\mathrm{id} \in \Gamma_0$), which preserves the root box $B_0$. Inductively, at any node $(B, \Gamma)$ where $\Gamma \le \operatorname{Aut}(G)$ is a finite subgroup preserving $B$ (verified via `orbit invariance`), splitting edge $k$ with orbit $O = \Gamma \cdot k$ at midpoint $m \in (\mathrm{lo}_k, \mathrm{hi}_k)$ produces two children with subgroup $\Gamma$ or stabilizer $\Gamma_k = \{\gamma \in \Gamma : \gamma(k) = k\}$:
  - **`max`-type split (`is_short = False`, all $N = 8$ splits and marked $N = 7$ splits):** Left child sets $\mathrm{hi}_i \leftarrow m$ for all $i \in O$ (keeping $\Gamma$, which preserves $O$); right child sets $\mathrm{lo}_k \leftarrow m$ on $k$ alone (keeping $\Gamma_k$). Any $q \in B$ has either $\max_{i \in O} q_i \le m$ (so $q \in B_L$), or some $i^* \in O$ with $q_{i^*} > m$; since $\Gamma$ is a group, there exists $\gamma \in \Gamma$ with $\gamma(i^*) = k$, and $\gamma \cdot q \in B_R$ has identical energy and marked graph.
  - **`min`-type split (`is_short = True`, unmarked $N = 7$ splits):** Symmetrically, left child sets $\mathrm{hi}_k \leftarrow m$ (keeping $\Gamma_k$) and right child sets $\mathrm{lo}_i \leftarrow m$ for all $i \in O$ (keeping $\Gamma$), covering $\min_{i \in O} q_i \ge m$ directly and $\min_{i \in O} q_i < m$ via $\gamma \in \Gamma$.
  By induction and exact `pivs` stream exhaustion (`p_pos == len(pivs)`), the 946 $N = 7$ leaves and 83,739 $N = 8$ leaves (83,131 direct + 608 localized in `008030508cc4a872`) cover all admissible configurations up to vertex relabeling.

---

## 6. Verification & Resource Profile

Tested under `python3 -I run.py` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` on 1 CPU (Linux x86_64, Python 3.12.13, `numpy==2.2.6`, 2 GB memory cap):

- **File sizes:** `run.py` = 487,093 bytes, `claim.json` = 837 bytes (total package well under 1,000,000 bytes).
- **Total wall time:** 233.13 s (Stage 1: 9.66 s; Stage 2 $N = 7$: 4.80 s; Stage 3 $N = 8$ caps & enumeration: 4.10 s; Stage 4 $N = 8$: 140.98 s untrusted 16-wave/`q10` replay + 73.26 s exact `int`/`Fraction` audit; `rescued = 0` on both $N = 7$ and $N = 8$).
- **Peak RSS:** 309.0 MB.
- **Worst exact certified margins:** `5.92e-08` ($N = 7$ direct), `1.15e-06` ($N = 8$ direct), `1.18e-05` ($N = 8$ localized).
- **Output:** prints `{"interval": [lo, hi]}` on `stdout`, verified by `physics_claim.py` via exact rational comparison.

---

## 7. Attribution & License Notice

This contribution builds on **PR `#296671`** by `rongou` on `lefttosolve2/open-math-agents` (distributed under the **Apache License, Version 2.0**, `Builds-on: #296671`), which itself built on earlier contributions **PR `#244105`** and **PR `#257145`**.

- **Adapted / inherited components (Apache-2.0):** The overarching proof decomposition into local slice verification, self-contained $N = 7$ bound, $N = 8$ marked-edge structural caps and graph inventory, and weighted rank-3 Gram / localized Gram dual certification—specifically the signed Bernstein pair-secant construction, vertex-signature automorphism enumeration, piecewise-linear pair-loss profile and $(k, d, m)$ edge-cap framework, and Bareiss inertia / exact scalar-floor certification structure.
- **New and independently computed components (`SamPetkov`):**
  1. Independent 210-digit rational $C_s$ configuration and 220-digit $\lambda \approx 2^{1/6}$ certifying a **395-decimal-place interval** of width $10^{-395}$ ($10^{155}\times$ narrower than `#296671`, 399-char endpoints);
  2. 4-scale nested local certificate ($R_o = 0.15 \to R_m = 0.03 \to R_1 = 0.01 \to R_0 = 1/2000$ with $\gamma_o = 0.88, \gamma_m = 6, \mu_1 = 4.5, \mu_0 = 19$) using two sublevel contractions plus radial monotonicity on $[R_0, R_1]$;
  3. Sharp Procrustes Gram capture lemma ($D(X, P_g) < 0.13121 < 0.15 = R_o$) with multi-$\alpha$ localization ($\alpha \in \{13/20, 1/4, 1/20\}$, $\delta = 13/200$, $L_{\mathrm{gram}} = 4/5$, $d_{\min} = 2/5$);
  4. Wider global sublevel threshold $T_8 = 19.8209$ (184× wider gap than `#296671`'s $19.821486$), completely regenerated 83,739-leaf pure-midpoint `max`-type orbit-split $N = 8$ forest (zero `cuts` stream) and 946-leaf $N = 7$ forest, monotone hereditary graph pruning, fused rank-2 dual ascent, and 16-wave immediate-DFS-neighbor + 3-tier `q10` wavefront proposal engine (`233.13 s` on 1 CPU, `rescued = 0`).
