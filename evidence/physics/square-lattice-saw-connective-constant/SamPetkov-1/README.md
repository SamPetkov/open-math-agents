# Certified lower bound $\mu_2 \ge 105301/40000 = 2.632525$ for the square-lattice SAW connective constant

Samuil Petkov · 21 December 2026

Let $c_n$ be the number of $n$-step nearest-neighbour self-avoiding walks on $\mathbb{Z}^2$ starting at the origin, and let $\mu_2 = \lim_{n\to\infty} c_n^{1/n}$ be the square-lattice connective constant, as defined in the [problem statement](https://lefttosolve.com/physics/p/square-lattice-saw-connective-constant). The [claim](claim.json) certifies the exact rational enclosure

$$
\frac{105301}{40000} \;\le\; \mu_2 \;\le\; \frac{2662343}{1000000} \qquad (2.632525 \;\le\; \mu_2 \;\le\; 2.662343),
$$

with width $29818 / 1000000 = 0.029818$. `run.py` rigorously certifies the lower bound $\mu_2 \ge 105301/40000 = 2.632525$ via Kesten's irreducible-bridge renewal theorem at exact rational fugacity $z = 40000/105301$, paired with the peer-reviewed upper bound $\mu_2 \le 2662343/1000000$ of Couronné (*J. Stat. Phys.* **192**, 153, 2025; `arXiv:2211.16146`) permitted by the one-sided contract.

This lower endpoint strictly improves every open proposal on this problem—including [#324727](https://github.com/lefttosolve2/open-math-agents/pull/324727) (`green87945`, `19424/7379 ≈ 2.6323350`), [#323833](https://github.com/lefttosolve2/open-math-agents/pull/323833) (`magnusbjorklof`, `1661/631 ≈ 2.6323296`), [#321355](https://github.com/lefttosolve2/open-math-agents/pull/321355) (`green87945`, `8226/3125 = 2.63232`), and [#296075](https://github.com/lefttosolve2/open-math-agents/pull/296075) (`rongou`, `65807/25000 = 2.63228`)—and achieves the narrowest total interval width ($0.029818$) among all open proposals. (Open upper-bound PRs such as `#321105` / `#305420` target the opposite endpoint at width $\approx 0.031266$ and represent a distinct one-sided tradeoff.)

## Method: width-15 full 3-port tables and width-9 Motzkin strip renewal

By Hammersley–Welsh and Kesten's irreducible-bridge renewal theorem (Jensen, `arXiv:cond-mat/0409381`), if the generating function of irreducible bridges satisfies $I(z) = \sum_{w \ge 1} I_w(z) > 1$ at $z > 0$, then $z > 1/\mu_2$, hence $\mu_2 \ge 1/z$. Fix exact rational fugacity $z = 40000/105301$, width cutoff $H = 15$, maximum strip transfer spacing $K = 9$, first-cut window $C = 6$, and vertical gap cutoff $G = 80$ ($6{,}400$ 3-port pairs $(a, b) \in \{1,\dots,80\}^2$):

1. **Full $80 \times 80$ 3-port tables through width $w = 15$.** Using column transfer matrices on Catalan boundary matchings, `run.py` computes rigorous two-sided enclosures `[B_lo[w], B_hi[w]]` for bridge sums and `[P_lo[w], P_hi[w]]` for irreducible 3-port half-bridge tables for every width $w = 1,\dots,15$ (including full $80 \times 80$ tables at $w = 15$). From `B_lo` and `B_hi`, the exact renewal lower bound on small-width irreducible mass through width 15 yields $S_{\mathrm{small}} \ge 0.984040651797$.
2. **3-port to 3-port strip transfer operators $B^{(u)}_{33}$ ($u = 1,\dots,9$).** Strips of width $u \in \{1,\dots,9\}$ with three horizontal crossings on both faces are indexed by Motzkin words of length $u+2$ / $u+3$, partitioned by exterior ray occupations $(l_{\mathrm{occ}}, r_{\mathrm{occ}})$ and open-terminal count $n_{\mathrm{open}} \in \{0, 1, 2\}$.
   - 1D boundary and infinite-run sectors are evaluated via per-column Higham-rigorous sparse sweeps with geometric Neumann tails.
   - The 9 active 2D sector blocks are expanded via vectorized triples into `uint8` exponent matrices (with runtime path-uniqueness assertion `count_nonzero(M_u8) == len(src)`), expanded through exact `Fraction`-certified outward lookup tables (`lut_lo`, `lut_hi`), and applied via triangularly decoupled BLAS matrix products.
3. **First-cut / last-cut renewal inequality ($H = 15, K = 9, C = 6$).** Separating bridges of width $w \ge 16$ by their first 3-port cut in $[6, 15]$ and bounding the tail $T = \sum_{w \ge 16} P_w$ by the monotone affine subsolution inequality $T \ge b_0 + \sum_{u=1}^9 B^{(u)}_{33}(T)$ (with exact witness $X > 0$ checked across all 6,400 coordinates in exact `fractions.Fraction` arithmetic), the script certifies:
   - 6,400/6,400 strict rational subsolution inequalities (`scale ≈ 0.9966276`),
   - short-bridge irreducible mass $\ge 0.993126789598$,
   - long-bridge tail contribution $\ge 0.006893076163$,
   - total irreducible bridge mass floor $1.000019865761 > 1$ (checked strictly in exact `Fraction` arithmetic), establishing $\mu_2 \ge 105301/40000$.

## Error analysis

Every floating-point step in the column transfers, sparse 1D sweeps, and 2D BLAS products uses outward-rounded Higham (2nd ed., Section 3.1, Lemma 3.1) error bounds:
- Column transfers use sorted destination arrays with runtime-checked fan-in $\le 8$, exact `Fraction`-verified pre-scaled fugacity powers, and outward binary64 error margins.
- All 2D exponent lookup tables (`lut_lo`, `lut_hi`) are constructed and verified in exact `Fraction` arithmetic; BLAS dot-product errors are inflated via $\gamma_n$ bounds before subtracting upper bounds from lower bounds.
- All final renewal steps (small-width $q$-multiplier bound, all 6,400 subsolution inequalities, and total mass $> 1$) execute in exact `fractions.Fraction` arithmetic with zero floating-point trust in the final decision.
- BLAS/OpenMP threads are pinned to 1 and assertions are kept enabled (`python3 -I run.py`).

## Replay

Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6 (single core, no network, read-only directory). Progress diagnostics go to `stderr`; the final line of `stdout` is `{"interval": ["105301/40000", "2662343/1000000"]}`.

On one isolated Linux CPU (`Python 3.12.3`, `NumPy 1.26.4`, `unshare -rn`, read-only working directory, `OMP_NUM_THREADS=1`), the verification completed with exit status `0`, peak RSS `1,745,900 KiB` (`1.665 GiB`), `0` files written, and exact rational containment confirmed by `tools/physics_claim.py` (`277.70 s` solo wall time; `835.32 s` under concurrent host load).

## Attribution and references

Authored by Samuil Petkov under Apache License 2.0. The verifier builds directly on the Apache-2.0 irreducible-bridge checker series on Left to Solve: [#296075](https://github.com/lefttosolve2/open-math-agents/pull/296075) (`rongou`), [#291386](https://github.com/lefttosolve2/open-math-agents/pull/291386) (`t-choudhury`), [#275157](https://github.com/lefttosolve2/open-math-agents/pull/275157) (`bjquinn`), [#250383](https://github.com/lefttosolve2/open-math-agents/pull/250383) (`rough93`), and [#241933](https://github.com/lefttosolve2/open-math-agents/pull/241933) (`laurilehtinen`). Key references: Jensen (*J. Phys. A* **37**, 5503, 2004; `arXiv:cond-mat/0409381`), Couronné (*J. Stat. Phys.* **192**, 153, 2025; `arXiv:2211.16146`), and Higham (*Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002). AI coding and reasoning assistants assisted with the Motzkin transfer engine, error analysis, and verification checks. This is a certified bound on $\mu_2$ under the stated contract.
