# Certified Proof of Permanent Escape and Global Absence of Collisions in Burrau's Pythagorean Three-Body Problem

**Author:** Samuil Petkov (`SamPetkov`)  
**Problem:** `pythagorean-three-body-problem-escape-proof`  
**Claimed interval:** `{"interval": ["1", "1"]}` ($\chi = 1$)

## 1. Theorem Statement

Consider the planar Newtonian three-body problem ($G = 1$) with masses $m_1 = 3$, $m_2 = 4$, $m_3 = 5$:
$$m_i \ddot q_i = \sum_{j \ne i} \frac{m_i m_j (q_j - q_i)}{|q_j - q_i|^3}, \qquad q_i \in \mathbb{R}^2 \quad (i = 1, 2, 3),$$
with exact initial conditions at $t = 0$:
$$q_1(0) = (1, 3), \quad q_2(0) = (-2, -1), \quad q_3(0) = (1, -1), \qquad \dot q_1(0) = \dot q_2(0) = \dot q_3(0) = (0, 0).$$
The program `run.py` rigorously certifies $\chi = 1$, i.e., that the unique solution satisfies all three conditions:
1. It is smooth and **collision-free for all $t \ge 0$** ($|q_i(t) - q_j(t)| > 0$ for all $i \ne j$ and all $t \ge 0$);
2. The lightest body ($m_1 = 3$) **escapes to infinity** from the center of mass of $(m_2, m_3)$:
   $$\rho(t) := \left|q_1(t) - \frac{4 q_2(t) + 5 q_3(t)}{9}\right| \to +\infty \quad \text{as } t \to +\infty;$$
3. The binary separation $|q_2(t) - q_3(t)|$ **remains uniformly bounded** for all $t \ge 0$.

`run.py` uses only the Python standard library (`fractions`, `json`, `math`, `sys`, `time`), zero external packages, zero network, and zero disk writes. Untrusted floating-point helpers are used only to propose candidate step sizes, adjoint matrices, and QR preconditioners; every accepted proof inequality is verified strictly in exact arbitrary-precision integer arithmetic (`int` scaled by $2^P$ with $P = 160$, exact `math.isqrt`, and `fractions.Fraction`) with zero reliance on floating-point accuracy.

---

## 2. Exact Reduction to Global $(2,3)$-Levi-Civita Regularized Coordinates

### 2.1 Exact Jacobi reduction
Let $M_{23} = m_2 + m_3 = 9$, $M = m_1 + m_2 + m_3 = 12$, reduced masses $\mu_{23} = \frac{m_2 m_3}{M_{23}} = \frac{20}{9}$ and $\mu_1 = \frac{m_1 M_{23}}{M} = \frac{9}{4}$, and ratios $\alpha = \frac{m_3}{M_{23}} = \frac{5}{9}$, $\beta = \frac{m_2}{M_{23}} = \frac{4}{9}$ ($\alpha + \beta = 1$). At $t = 0$, the exact center of mass and total linear momentum vanish:
$$\sum_{i=1}^3 m_i q_i(0) = (0, 0), \qquad \sum_{i=1}^3 m_i \dot q_i(0) = (0, 0).$$
Because pairwise gravitational forces satisfy $F_{ij} = -F_{ji}$, $\sum m_i q_i(t) \equiv (0,0)$ and $\sum m_i \dot q_i(t) \equiv (0,0)$ identically on the maximal collision-free interval $[0, T_{\max})$. Introducing exact Jacobi coordinates
$$r = q_3 - q_2, \qquad R = q_1 - \frac{m_2 q_2 + m_3 q_3}{M_{23}} = \frac{M}{M_{23}} q_1 = \frac{4}{3} q_1,$$
we have the exact inverse relations $q_1 = \frac{3}{4} R$, $q_2 = -\frac{1}{4} R - \alpha r$, $q_3 = -\frac{1}{4} R + \beta r$, and pair vectors
$$d_{23} = q_3 - q_2 = r, \qquad d_{12} = q_1 - q_2 = R + \alpha r, \qquad d_{13} = q_1 - q_3 = R - \beta r.$$
The exact initial Jacobi state is $r(0) = (3, 0)$, $R(0) = (\frac{4}{3}, 4)$, $\dot r(0) = \dot R(0) = (0, 0)$, with exact conserved total energy and total angular momentum:
$$E = \frac{1}{2}\mu_{23}|\dot r|^2 + \frac{1}{2}\mu_1|\dot R|^2 - \frac{20}{|r|} - \frac{12}{|d_{12}|} - \frac{15}{|d_{13}|} = -\frac{769}{60}, \qquad L_{\text{tot}} = \mu_{23}(r \times \dot r) + \mu_1(R \times \dot R) = 0.$$
The exact Jacobi equations of motion are
$$\ddot r = -M_{23}\frac{r}{|r|^3} + F_{\text{tid}}, \qquad \ddot R = -\frac{4}{3}\left(\frac{4 d_{12}}{|d_{12}|^3} + \frac{5 d_{13}}{|d_{13}|^3}\right), \qquad F_{\text{tid}} := 3\left(\frac{d_{13}}{|d_{13}|^3} - \frac{d_{12}}{|d_{12}|^3}\right).$$

### 2.2 Global Levi-Civita regularization of pair $(2, 3)$
Because along Burrau's orbit the only close binary encounters occur between masses $m_2 = 4$ and $m_3 = 5$ (whereas $|d_{12}| \ge 0.47$ and $|d_{13}| \ge 0.071$ remain strictly bounded away from zero throughout $[0, T]$), a **single global coordinate chart** regularizes every close encounter without any chart-switching wrapping error.

Identifying $\mathbb{R}^2 \cong \mathbb{C}$, introduce the Levi-Civita variable $u = u_1 + i u_2 \in \mathbb{C}$ with $r = u^2$ (i.e., $r_x = u_1^2 - u_2^2$, $r_y = 2 u_1 u_2$, $|r| = |u|^2 = u_1^2 + u_2^2$) and Sundman fictitious time $s$ defined by
$$\frac{dt}{ds} = |u|^2 = |r|, \qquad t(0) = 0.$$
Writing $' = d/ds$ and $w = u'$, we have $r' = 2 u w$, $\dot r = 2 u w / |u|^2$, and $|\dot r|^2 = 4|w|^2 / |u|^2$. Differentiating $r' = |u|^2 \dot r$ and equating with $r'' = 2 w^2 + 2 u w'$ yields
$$w' = \frac{2|w|^2 - M_{23}}{2|u|^2}\, u + \frac{1}{2}|u|^2 \bar u F_{\text{tid}} = \frac{1}{2} h_{23}\, u + \frac{1}{2}|u|^2 \bar u F_{\text{tid}},$$
where $h_{23} = \frac{1}{2}|\dot r|^2 - \frac{M_{23}}{|r|} = \frac{2|w|^2 - 9}{|u|^2}$ is the binary specific energy. Eliminating $h_{23}$ via exact total energy conservation $E_0 = -\frac{769}{60}$,
$$h_{23}(u, R, v_R) := \frac{9}{20}\left(-\frac{769}{60} - \frac{9}{8}|v_R|^2 + \frac{12}{|d_{12}|} + \frac{15}{|d_{13}|}\right),$$
gives the smooth 8-dimensional autonomous regularized ODE for $X = (u_1, u_2, w_1, w_2, R_x, R_y, v_{Rx}, v_{Ry})$:
$$\begin{aligned}
u' &= w, & w' &= \frac{1}{2}\big(h_{23} u + |u|^2 \bar u F_{\text{tid}}\big), \\
R' &= |u|^2 v_R, & v_R' &= |u|^2 \ddot R,
\end{aligned}$$
together with $t' = |u|^2$.

**Exact equivalence lemma.** Along any smooth solution of this 8D regularized ODE, define the energy defect $\Delta(s) := 2|w(s)|^2 - 9 - |u(s)|^2 h_{23}(s)$. Direct differentiation gives
$$\Delta' = 4(w \cdot w') - 2(u \cdot w) h_{23} - |u|^2 h_{23}' = \big(2(u \cdot w)h_{23} + |u|^2 r' \cdot F_{\text{tid}}\big) - 2(u \cdot w)h_{23} - |u|^2(F_{\text{tid}} \cdot r') \equiv 0$$
identically (using $\mu_1 \frac{M}{M_{23}} = m_1 = 3$ and $m_2 \alpha = m_3 \beta = \mu_{23} = \frac{20}{9}$). For the exact Burrau initial condition $u(0) = (\sqrt{3}, 0)$, $w(0) = (0, 0)$, $R(0) = (\frac{4}{3}, 4)$, $v_R(0) = (0, 0)$, we have $\Delta(0) = 0 - 9 - 3(-3) = 0$, hence $\Delta(s) \equiv 0$ identically. Therefore, on any interval $[0, S]$ where $|u(s)|^2 > 0$, $|d_{12}(s)| > 0$, and $|d_{13}(s)| > 0$, the time map $s \mapsto t(s) = \int_0^s |u(\sigma)|^2 d\sigma$ is a $C^\infty$ strictly increasing diffeomorphism onto $[0, T]$ ($T = t(S)$), and $r(t(s)) = u(s)^2$, $R(t(s)) = R(s)$ is the exact unique collision-free Newtonian solution on $[0, T]$.

Moreover, the binary angular momentum simplifies polynomially without division by $|u|^2$:
$$L_{23} = \mu_{23}(r \times \dot r) = \mu_{23} \operatorname{Im}\!\left(\bar u^2 \frac{2 u w}{|u|^2}\right) = 2 \mu_{23}(u_1 w_2 - u_2 w_1) = \frac{40}{9}(u_1 w_2 - u_2 w_1).$$

---

## 3. Rigorous Finite-Time Validated Integration on $[0, T]$

All verified computations use exact Python arbitrary-precision integers scaled by $2^P$ ($P = 160$, `ONE = 1 << 160`, `MASK = ONE - 1`). For every integer $a$ and $b > 0$, Python's `a // b` and `a >> P` compute exact mathematical floor, while `ceil_div(a, b) = -((-a) // b)` and `ceil_shift(a, P) = -((-a) >> P)` compute exact mathematical ceiling. Square roots of non-negative integers use Python's exact `math.isqrt`.

### 3.1 Exact 1D Taylor models on $\tau \in [0, 1]$
On each step $[s_n, s_n + h]$ ($h = h_{\text{int}} / 2^P > 0$), rescale time to $\tau = (s - s_n) / h \in [0, 1]$. A 1D Taylor model $\mathcal{A} = (a_0, \dots, a_d; \rho_A)$ with $a_k \in \mathbb{Z}$, $\rho_A \in \mathbb{Z}_{\ge 0}$ encloses every function $A: [0, 1] \to \mathbb{R}$ satisfying
$$\left|A(\tau) - \sum_{k=0}^d \frac{a_k}{2^P} \tau^k\right| \le \frac{\rho_A}{2^P} \qquad \forall \tau \in [0, 1].$$
Every arithmetic operation in the trusted kernel (`tm_add`, `tm_sub`, `tm_scale_int`, `tm_scale_rat`, `tm_add_const_rat`, `tm_scale_dyadic`, `tm_mul`, `tm_sq`) tracks all rounding remainders, polynomial degree-truncation tails $\sum_{j+l > d} |a_j||b_l|$, and cross terms exactly upward into $\rho$.

**Exact inverse square root (`tm_inv_sqrt`).** Given a rigorous 1D Taylor model $\mathcal{S}$ and an untrusted candidate polynomial $Q(\tau)$ of identical degree ($\operatorname{len}(Q) = \operatorname{len}(\mathcal{S}_{\text{coeffs}})$) with $Q(0) > 0$ and exact integer coefficients, compute the exact defect Taylor model $\mathcal{E} = \mathcal{S} \cdot Q^2 - 1$ and its sup-norm bound $\epsilon = \sum_k |\mathcal{E}_k| + \rho_{\mathcal{E}}$. If $\epsilon < 1$, then $S(\tau) Q(\tau)^2 \ge 1 - \epsilon > 0$ for every $\tau \in [0, 1]$ and every $S \in \mathcal{S}$; by continuity and $Q(0) > 0$, both $Q(\tau) > 0$ and $S(\tau) > 0$ on $[0, 1]$. Applying the Mean Value Theorem to $g(u) = u^{-1/2}$ between $1$ and $1 + \eta \in [1 - \epsilon, 1 + \epsilon]$ gives
$$\left|S(\tau)^{-1/2} - Q(\tau)\right| = Q(\tau)\left|(1 + \eta)^{-1/2} - 1\right| \le \frac{\|Q\|_1 \, \epsilon}{2 (1 - \epsilon)^{3/2}} \le \frac{\|Q\|_1 \, \epsilon}{2 (1 - \epsilon)^2}.$$
Hence $(Q; \lceil \frac{\|Q\|_1 \epsilon \cdot 2^P}{2(1-\epsilon)^2} \rceil)$ is a rigorous 1D Taylor model of $S(\tau)^{-1/2}$, and simultaneously certifies $S(\tau) > 0$ everywhere on $[0, 1]$.

### 3.2 Pullback variation-of-constants error transport (trusted step verifier)
At $s = 0$, the exact Burrau Levi-Civita initial state $(\sqrt{3}, 0, 0, 0, \frac{4}{3}, 4, 0, 0)$ belongs by **exact membership** to the initial dyadic enclosure $x_0 + A_0[-1, 1]^8$ (where $A_0$ has rank 2, enclosing the non-dyadic coordinates $u_1(0) = \sqrt{3}$ and $R_x(0) = \frac{4}{3}$, while the six exact dyadic coordinates carry zero initial radius).

At the start of step $n$, the exact state lies in the parallelepiped-plus-box enclosure
$$X(s_n) = \hat X_n + e_0, \qquad e_0 = A_n \xi + \zeta, \quad |\xi_j| \le 1, \quad |\zeta_i| \le d_{n,i}/2^P.$$
Untrusted generators propose a degree-$N$ ($N = 32$) scaled polynomial $P(\tau)$ with $P(0) = \hat X_n$, inverse-square-root polynomials $Q_{12}, Q_{13}$, degree-$K$ ($K = 8$) matrix polynomials $W(\tau), V(\tau)$ with $W(0) = V(0) = I_8$, a matrix $M \approx W(1)^{-1}$, and an approximate QR pair $(Q, Q_{\text{inv}})$. The **trusted kernel (`verify_step_from_hints`)** first strictly validates all input shapes, uniform polynomial lengths (`len(p) == N + 1` for all 8 components and $Q_{12}, Q_{13}$, `len(W[i][j]) == len(V[i][j]) == K + 1` with $0 \le K \le N$), non-negativity of all radii ($d_{n,i} \ge 0$), and exact Python `int` types (`type(c) is int`, rejecting `bool`/`float`), and then certifies the step as follows:

1. **Exact residual bound:** Using 1D Taylor model evaluation (`verify_residual`), compute $\rho_{\text{res}, i} \ge \sup_{\tau \in [0, 1]} |h f_i(P(\tau)) - P_i'(\tau)|$.
2. **A priori tube enclosure, first-exit contradiction, and continuation lemma (Claim 1):** Let $e(\tau) = X(s_n + h\tau) - P(\tau)$ and $z(\tau) = W(\tau) e(\tau)$, so $z(0) = e_0$. Propose a positive tube radius $r_{\text{rough}} \in \mathbb{R}_{>0}^8$ and evaluate the exact degree-$K$ Jacobian Taylor model `eval_jac_tm` on the closed, compact tube
   $$\mathcal{T} := \big\{(\tau, P(\tau) + z) : \tau \in [0, 1],\; |z_i| \le r_{\text{rough}, i}\big\}.$$
   The certified lower bounds $r_{12} \ge r_{12,\text{lo}} > 0$ and $r_{13} \ge r_{13,\text{lo}} > 0$ returned by `eval_jac_tm` place the entire closed tube $\mathcal{T}$ inside the smooth ($C^\infty$) domain of the regularized 8D vector field $f$ (which has no $|u|^{-1}$ singularity). Hence local existence and uniqueness yield a unique smooth solution on a maximal interval $[0, \tau_{\max}) \subseteq [0, 1]$ with $\tau_{\max} > 0$. By the integral Mean Value Theorem, for every $\tau \in [0, \tau_{\max})$ while $|e(\tau)| \le r_{\text{rough}}$, the segment $P(\tau) + \theta e(\tau)$ ($\theta \in [0, 1]$) remains in the convex fiber $\mathcal{T}(\tau)$, so $h(f(P(\tau)+e) - f(P(\tau))) = \bar J(\tau) e(\tau)$ where $\bar J(\tau) = \int_0^1 h Df(P(\tau) + \theta e(\tau)) d\theta$ lies inside the same convex Taylor model `J_tube`. Compute exact non-negative matrix bounds
   $$E_W \ge \sup_{\tau \in [0, 1]} |W'(\tau) + W(\tau) \bar J(\tau)|, \qquad \Delta_{VW} \ge \sup_{\tau \in [0, 1]} |V(\tau) W(\tau) - I_8|.$$
   Using the exact algebraic identity $e(\tau) = V(\tau) z(\tau) - (V(\tau) W(\tau) - I_8) e(\tau)$ and $z(\tau) = e_0 + \int_0^\tau [(W' + W\bar J) e + W(h f(P) - P')] d\sigma$, any trajectory remaining in $|e| \le r_{\text{rough}}$ on $[0, \tau_*]$ satisfies componentwise
   $$|e(\tau_*)| \le \sup_{\tau \in [0, 1]} |V(\tau) e_0| + |V|_{\max}\big(E_W r_{\text{rough}} + |W|_{\max} \rho_{\text{res}}\big) + \Delta_{VW} r_{\text{rough}} =: r_{\text{tight}}.$$
   Verifying $r_{\text{tight}, i} < r_{\text{rough}, i}$ strictly for all $i = 0, \dots, 7$ completes the compact first-exit and continuation proof:
   - Because $V(0) = I_8$ is enforced exactly, $|e(0)| = |V(0) e_0| \le \sup_{\tau \in [0,1]} |V(\tau) e_0| \le r_{\text{tight}} < r_{\text{rough}}$, so $e(0)$ starts strictly inside $(-r_{\text{rough}}, r_{\text{rough}})$.
   - At any hypothetical first boundary contact $\tau_* \in (0, \tau_{\max})$ where $|e_k(\tau_*)| = r_{\text{rough}, k}$ while $|e| \le r_{\text{rough}}$ on $[0, \tau_*]$, the pullback inequality yields $r_{\text{rough}, k} = |e_k(\tau_*)| \le r_{\text{tight}, k} < r_{\text{rough}, k}$, a contradiction.
   - Hence the solution remains inside the compact subset $\mathcal{T}$ of the smooth domain on $[0, \tau_{\max})$, excluding finite-time loss of existence before $\tau = 1$ by the escape-from-compact-sets theorem for locally Lipschitz ODEs. Therefore the solution extends smoothly to all of $[0, 1]$ with $|e(\tau)| \le r_{\text{tight}} < r_{\text{rough}}$ for every $\tau \in [0, 1]$.
3. **Absence of $(2, 3)$ collisions and strict monotonicity of $t(s)$:** `verify_no_binary_collision` certifies $r_{23}(\tau) = u_1(\tau)^2 + u_2(\tau)^2 \ge r_{23,\text{lo}} > 0$ for all $\tau \in [0, 1]$ via 1D Taylor model squaring (falling back to exact outward-rounded dyadic interval Horner bisection near close pericenters). This certifies both absence of $(2, 3)$ collisions and $dt/ds = r_{23} > 0$.
4. **End-of-step pullback transport:** Setting $\Delta_{MW} := |M W(1) - I_8|$, the exact identity $e(1) - M e_0 = M(W(1) e(1) - e_0) - (M W(1) - I_8) e(1)$ yields (without ever inverting $W(1)$!)
   $$|e(1) - M e_0| \le |M|\big(E_W r_{\text{tight}} + |W|_{\max} \rho_{\text{res}}\big) + \Delta_{MW} r_{\text{tight}} =: \delta_{\text{step}}.$$
5. **Exact Lohner QR re-orthogonalization:** For any $v = e(1)$ and any exact dyadic matrices $Q, Q_{\text{inv}}$, the exact identity $v = Q (Q_{\text{inv}} v) + (I_8 - Q Q_{\text{inv}}) v$ maps the enclosure into $A_{n+1}[-1, 1]^8 + [-d_{n+1}, d_{n+1}]$ with all rounding remainders and $|I_8 - Q Q_{\text{inv}}| r_{\text{end}}$ rigorously absorbed into $d_{n+1}$.
6. **Physical time increment:** Integrating the tube Taylor model $|u(\tau)|^2$ on $[0, 1]$ yields certified bounds $0 < \Delta t_{\text{lo}} \le t(s_n + h) - t(s_n) \le \Delta t_{\text{hi}}$.

---

## 4. Analytical Proof of Permanent Escape, Bounded Binary, and Global Collision-Freeness for $t \ge T$

At the terminal time $T = t(S_{\text{end}})$, `verify_terminal_escape` converts the final dyadic enclosure into exact `fractions.Fraction` intervals, verifies both independent exact-invariant cross-checks $0 \in \Delta(T)$ and $0 \in L_{\text{tot}}(T)$, and verifies the hypotheses of the following theorem in exact rational arithmetic.

**Theorem (Asymptotic Escape, Bounded Binary, and No Future Collisions).**
Suppose the exact solution exists and is collision-free on $[0, T]$, with conserved energy $E_0 = -\frac{769}{60}$. Fix positive constants $r_* > 0$, $v_\infty > 0$, $L_{\min} > 0$, and let $\rho_0 \le \rho(T)$ satisfy $u_0 := \rho_0 - \alpha r_* > 0$ and $u_{0,\beta} := \rho_0 - \beta r_* > 0$ ($\alpha = \frac{5}{9}$, $\beta = \frac{4}{9}$). Suppose at time $T$:
1. $|r(T)| < r_*$ and $\dot\rho(T) > 0$;
2. $W_0 := \frac{1}{2}\dot\rho(T)^2 - \frac{M}{\rho(T) - \alpha r_*} > \frac{1}{2} v_\infty^2$ (where $M = 12$);
3. $U_{\text{out}} := \frac{12}{u_0} + \frac{15}{u_{0,\beta}}$ satisfies $E_0 + U_{\text{out}} < 0$ and $B := (-E_0) + \frac{1}{2}\mu_1 v_\infty^2 - U_{\text{out}} > \frac{20}{r_*}$;
4. $|L_{23}(T)| - \Delta L > L_{\min}$, where
   $$\Delta L := \frac{3 \mu_{23} m_1 r_*^2}{v_\infty}\left(\frac{1}{2 u_0^2} + \frac{\alpha r_*}{3 u_0^3}\right) = \frac{20 r_*^2}{v_\infty}\left(\frac{1}{2 u_0^2} + \frac{\alpha r_*}{3 u_0^3}\right).$$

Then the maximal collision-free existence time is $T_{\max} = +\infty$, and for ALL $t \ge T$:
- $\rho(t) \ge \rho_0 + v_\infty(t - T) \to +\infty$,
- $\frac{L_{\min}^2}{2 \mu_{23} m_2 m_3} = \frac{9 L_{\min}^2}{800} < |r(t)| \le \frac{20}{B} < r_*$,
- $|q_1(t) - q_2(t)| \ge u_0 > 0$ and $|q_1(t) - q_3(t)| \ge u_{0,\beta} > 0$.

**Proof.** Let $[0, T_{\max})$ be the maximal interval of smooth collision-free existence ($T_{\max} > T$), and let $t_1 \in (T, T_{\max}]$ be the supremum of all $\tau \in [T, T_{\max})$ such that $\dot\rho(t) > v_\infty$ and $|r(t)| < r_*$ for all $t \in [T, \tau]$. At $t = T$, $\frac{1}{2}\dot\rho(T)^2 = W_0 + \frac{M}{\rho(T) - \alpha r_*} > W_0 > \frac{1}{2}v_\infty^2$ and $\dot\rho(T) > 0$, so $\dot\rho(T) > v_\infty$; together with $|r(T)| < r_*$ and continuity, $t_1 > T$.

For every $t \in [T, t_1)$ and every $s \in [T, t]$:
- $\rho(s) \ge \rho(T) + v_\infty(s - T) \ge \rho_0 + v_\infty(s - T) \ge \rho_0$, so $|R + \alpha r| \ge \rho - \alpha r_* \ge u_0 > 0$ and $|R - \beta r| \ge \rho - \beta r_* \ge u_{0,\beta} > 0$.
- By Cauchy–Schwarz, $\ddot\rho = \frac{R\cdot\ddot R}{\rho} + \frac{|\dot R|^2 - \dot\rho^2}{\rho} \ge -|\ddot R|$. Since $\beta < \alpha$,
  $$|\ddot R| \le \frac{M}{M_{23}}\left(\frac{m_2}{|R+\alpha r|^2} + \frac{m_3}{|R-\beta r|^2}\right) \le \frac{M}{(\rho - \alpha r_*)^2}.$$
  Since $\dot\rho(s) > 0$, $\frac{d}{ds}\left(\frac{1}{2}\dot\rho^2 - \frac{M}{\rho - \alpha r_*}\right) = \dot\rho\left(\ddot\rho + \frac{M}{(\rho - \alpha r_*)^2}\right) \ge 0$, so integrating over $[T, t]$ yields
  $$\frac{1}{2}\dot\rho(t)^2 \ge W_0 + \frac{M}{\rho(t) - \alpha r_*} > W_0 \implies \dot\rho(t) \ge \sqrt{2 W_0} > v_\infty.$$
- From exact energy conservation $E_0 = \frac{1}{2}\mu_{23}|\dot r|^2 + \frac{1}{2}\mu_1|\dot R|^2 - \frac{20}{|r|} - \frac{12}{|R+\alpha r|} - \frac{15}{|R-\beta r|}$ and $|\dot R| \ge \dot\rho > v_\infty$:
  $$\frac{20}{|r(t)|} \ge (-E_0) + \frac{1}{2}\mu_1 v_\infty^2 - U_{\text{out}} = B \implies |r(t)| \le \frac{20}{B} < r_*.$$
- Differentiating $L_{23} = \mu_{23}(r \times \dot r)$ cancels both $-M_{23} r/|r|^3$ and the $r \times r$ tidal terms:
  $$\dot L_{23} = \mu_{23} m_1 (r \times R)\left(\frac{1}{|R - \beta r|^3} - \frac{1}{|R + \alpha r|^3}\right).$$
  Applying the Mean Value Theorem to $g(\lambda) = |R + \lambda r|^{-3}$ on $[-\beta, \alpha]$ (length $\alpha + \beta = 1$, where $|R + \lambda r| \ge \rho - \alpha r_* > 0$ and $|g'(\lambda)| \le 3|r||R + \lambda r|^{-4}$) gives $|\dot L_{23}(s)| \le \frac{3\mu_{23} m_1 r_*^2 \rho(s)}{(\rho(s) - \alpha r_*)^4}$. Changing variables $u = \rho(s) - \alpha r_*$ with $ds = d\rho / \dot\rho \le du / v_\infty$:
  $$|L_{23}(t) - L_{23}(T)| \le \frac{20 r_*^2}{v_\infty} \int_{u_0}^\infty \left(\frac{1}{u^3} + \frac{\alpha r_*}{u^4}\right) du = \Delta L \implies |L_{23}(t)| \ge |L_{23}(T)| - \Delta L > L_{\min}.$$
- Finally, since $E_0 + U_{\text{out}} < 0$, total energy conservation implies $\frac{1}{2}\mu_{23}|\dot r(t)|^2 < \frac{20}{|r(t)|}$, so
  $$L_{\min}^2 < L_{23}(t)^2 \le \mu_{23}^2 |r(t)|^2 |\dot r(t)|^2 < 2\mu_{23} m_2 m_3 |r(t)| \implies |r(t)| > \frac{9 L_{\min}^2}{800} =: r_{\min} > 0.$$

If $t_1 < T_{\max}$, passing to the limit $t \uparrow t_1$ gives $\dot\rho(t_1) \ge \sqrt{2 W_0} > v_\infty$ and $|r(t_1)| \le \frac{20}{B} < r_*$, contradicting maximality of $t_1$; hence $t_1 = T_{\max}$. If $T_{\max} < \infty$, then on $[T, T_{\max})$ all pairwise separations are uniformly bounded below ($\ge \min(r_{\min}, u_0, u_{0,\beta}) > 0$), so potential and kinetic energies (hence $|\dot r|, |\dot R|$ and $|R|$) are uniformly bounded, confining the solution to a compact subset of the collision-free phase space — contradicting the maximal-solution escape-from-compact-sets theorem. Hence $T_{\max} = +\infty$. $\square$

---

## 5. Certified Output Summary

Running `python3 -I run.py` integrates from exact $t = 0$ to $T \in [65.03158091966719,\; 65.03158091966720]$ (interval width $\le 6.13 \times 10^{-17}$) in $2{,}166$ verified steps ($0$ retries), with final 8D state enclosure radius $\le 8.24 \times 10^{-18}$ ($2^{-56.75}$). Every numerical bound below is strictly outward-rounded from the exact rational/dyadic enclosures computed by `run.py`:

- **Certified finite-time collision-free bounds on $[0, T]$:**
  - $r_{23}(t) \ge 0.0000922510 > 0$,
  - $r_{13}(t) \ge 0.0710073771 > 0$,
  - $r_{12}(t) \ge 0.4707322000 > 0$.
- **Independent invariant containment at $T$:**
  - $0 \in \Delta(T)$ (interval width $\le 1.82 \times 10^{-16}$),
  - $0 \in L_{\text{tot}}(T)$ (interval width $\le 1.17 \times 10^{-16}$).
- **Exact rational escape verification at $T$** (witnesses $r_* = \frac{3}{2}$, $v_\infty = 2$, $L_{\min} = \frac{1}{2}$):
  - $\rho(T) \ge 16.608215 > \alpha r_* = \frac{5}{6}$, $\dot\rho(T) \ge 2.477949 > 0$, $|r(T)| \le 0.633316 < \frac{3}{2}$,
  - $W_0 \ge 2.309415 > \frac{1}{2}v_\infty^2 = 2$,
  - $|r(t)| \le 1.280818 < \frac{3}{2}$ for all $t \ge T$,
  - $|L_{23}(T)| \ge 0.743666$, $\Delta L \le 0.046801$, $|L_{23}(t)| \ge 0.696865 > \frac{1}{2}$ and $|r(t)| > \frac{9}{3200} = 0.0028125$ for all $t \ge T$.
- **Final certified stdout:** `{"interval": ["1", "1"]}`.
