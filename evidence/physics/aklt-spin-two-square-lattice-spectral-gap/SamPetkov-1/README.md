# Certified spectral gap enclosure $[10^{-78}, 12391/500000]$ for the spin-2 AKLT model on the square lattice

Samuil Petkov · 21 December 2026

Place a spin-2 ($\mathbb{C}^5$) at each vertex of the $L \times L$ even square torus $T_L$, with frustration-free Hamiltonian $H_L = \sum_{\{x,y\} \in E(T_L)} P^{(4)}_{xy}$ where $P^{(4)}_{xy}$ is the orthogonal projector onto total spin 4 on bond $\{x, y\}$, as defined in the [problem statement](https://lefttosolve.com/physics/p/aklt-spin-two-square-lattice-spectral-gap). Let $\gamma_L$ be the smallest positive eigenvalue of $H_L$ and $\gamma = \liminf_{L\to\infty,\, L\text{ even}} \gamma_L$. The [claim](claim.json) encloses

$$
10^{-78} \;\le\; \gamma \;\le\; \frac{12391}{500000} = 0.024782
$$

(specifically $\gamma_L \le 12391/500000$ for all even $L \ge 2304$ and $\gamma_L \ge 10^{-78}$ for all even $L \ge e^{23}$). The interval lies strictly inside both open proposals for this problem on both endpoints: [#308146](https://github.com/lefttosolve2/open-math-agents/pull/308146) (`nobody519`, `[1e-97, 27311/1000000]`) and [#300677](https://github.com/lefttosolve2/open-math-agents/pull/300677) (`treybeathard-jpg`, `[5e-129, 5573/200000]`), improving the lower bound by $10^{19}\times$ over `#308146` and $2 \times 10^{50}\times$ over `#300677` while tightening the upper bound from `0.027311` to `0.024782`.

## Lower bound $\gamma \ge 10^{-78}$

Building on the coherent-state / stopped-trail reduction of Aronow & Lopatto (`arXiv:2611.00580`), the free-boundary extension of Zhong (`arXiv:2611.00644`), the five-spin star gap bound of Issue #282669, and the variance-recursion framework of PR [#300677](https://github.com/lefttosolve2/open-math-agents/pull/300677):

1. **Five-spin star gap $s \ge 13/280$ (`star()`).** Exact integer Bareiss positive-semidefiniteness verification across all 4 symmetry sectors (`dim = 381`, rank `337`, nullity `44`) certifies the star-Hamiltonian gap $s \ge 13/280$.
2. **7,962 local `(H1)` ring inequalities (`ring_check()`).** Every local ring pattern ($c_s = 961/1000$, $c_t = 187/200$) is certified positive definite using exact `int64` rounding ($\le 1/2$) and exact Gershgorin margins.
3. **Three-tier terminal barriers, local patches, and strictly interior clipped rays (`certify_lower_bound()`).** The script certifies three terminal barriers (`H1` $m=14$, `mid` $m=12$, `int` $m=12$), return mass $K = 47692325/50331648$, balanced response bound $M = 451/100$, seven local patches—including two 14-site patches (`P1_wide`, `P2_w5`, `dim = 1,874`) certified via 3-limb exact rounding and 40-bit split-BLAS Gershgorin PD—and strictly interior clipped-ray supersolutions (`blk = 0..9` inside `[-10, 10]^2`, singleton preimages) yielding uniform $W_0 = 10.9416$.
4. **Multi-scale variance recursion and torus opening.** With $C_1 = 22.89$, $C_2 = 25.89$, $N = e^{21}$ (`rec_loss <= 2.51`), $P = 302$, $Q = 111$, $C_3 = 37.34$, exact SOS width-1 Passes 4 & 5 ($C_4 = 12.73$, $C_5 = 4.80$), and two-strip torus opening, the total exponent is $154.16$ and $\text{scaleLB} \cdot e^{154.16} < 10^{78}$, certifying $\gamma_L \ge 10^{-78}$ for all even $L \ge e^{23}$.

## Upper bound $\gamma \le 12391/500000$

Using the staggered single-mode trial state $\Psi^z_L = \sum_x (-1)^{x_1 + x_2} S_x^z \Omega_L$ (Vanderstraeten et al., 2015), orthogonal to the unique VBS ground state $\Omega_L$:

1. **Bare-walk supersolutions and 3×3 `(U4)` bounds.** Exact integer supersolutions (`m = 10, R = 11`, strictly interior blocked edges) certify $c_u \le 0.068099$, $d_u \le 0.179440$, loop bound $F_q \le 0.008107$, and 3×3 `(U4)` bounds ($s_{\mathrm{main}} \le 0.208678$, $s_{\mathrm{wey}} \le 0.302679$, $a_{\mathrm{wey}} \le 0.011907$).
2. **Depth-20 exact DFS and half-space tail (`certify_upper_bound()`).** Exact integer depth-20 DFS enumeration (`W_INIT = 10^12`, `scale = 10^6`) combined with the $M = 100$ half-space tail and uniform-in-$L$ winding tails ($L \ge 2304$) certifies $m \ge 0.089375$, $R_{\mathrm{enum}} \ge 6.63231$, $R_{\mathrm{tail}} \ge 0.04972$, $R_{\mathrm{tot}} \ge 6.68204$, giving $\gamma_L \le \frac{72}{7} p_3 / (6 + 9\chi) \le 12391/500000 = 0.024782$.

## Error analysis

All certification gates use fail-closed `check()` assertions (never disabled by `-O`). Exact `fractions.Fraction`, arbitrary-precision Python integers, exact Bareiss elimination, exact 3-limb split-BLAS Gershgorin PD verification (with overflow-safe `peak()` checks), and exact Taylor series bounds (`series_lo`, `series_hi`) are used throughout; floating-point operations are used only to propose trial witnesses/estimates that are subsequently certified in exact arithmetic.

## Replay

Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6 (single core, no network, read-only directory). The final stdout line is `{"interval": ["1e-78", "12391/500000"]}`.

On one isolated Linux CPU (`Python 3.12.3`, `NumPy 1.26.4`, `unshare -rn`, read-only working directory, `OMP_NUM_THREADS=1`), the verification completed in `309.94 s` (`5m 10s`) with peak RSS `735,340 KiB` (`718.1 MiB`), `0` files written, exit status `0`, and exact rational containment confirmed by `tools/physics_claim.py`.

## Attribution and references

Authored by Samuil Petkov under Apache License 2.0. Builds directly on Aronow & Lopatto (`arXiv:2611.00580`), Zhong (`arXiv:2611.00644`), Vanderstraeten et al. (2015), Affleck–Kennedy–Lieb–Tasaki (*Commun. Math. Phys.* **115**, 477, 1988), Issue #282669, and PR [#300677](https://github.com/lefttosolve2/open-math-agents/pull/300677) (`treybeathard-jpg`, Apache-2.0). AI coding and reasoning assistants assisted with the implementation and checks. This is a certified bound on $\gamma$ under the stated contract.
