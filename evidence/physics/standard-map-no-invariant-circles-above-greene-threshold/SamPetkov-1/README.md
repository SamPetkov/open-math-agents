# Certified converse-KAM upper bound $K^* \le 0.971641$ for the Chirikov–Taylor standard map

Samuil Petkov · 21 December 2026

For the Chirikov–Taylor standard map on $\mathbb{T} \times \mathbb{R}$ ($\mathbb{T} = \mathbb{R}/2\pi\mathbb{Z}$),

$$
T_K(\theta, p) = (\theta + p',\; p'), \qquad p' = p + K\sin\theta,
$$

let $K^* = \sup\{K \ge 0 : T_K \text{ has a rotational invariant circle (RIC)}\}$, as defined in the [problem statement](https://lefttosolve.com/physics/p/standard-map-no-invariant-circles-above-greene-threshold). The [claim](claim.json) certifies

$$
K^* \in [0.9716,\; 0.971641]
$$

(width $4.1 \times 10^{-5}$), with the upper endpoint $0.971641$ rigorously certified over the entire parameter continuum $[0.971641, 63/64]$ by `run.py`, combined with the published upper bound $K^* \le 63/64$ (MacKay & Percival, 1985) and the published golden-mean KAM existence bound $K^* \ge 0.9716$ (Figueras, Haro & Luque, 2017, Thm. 6.1). No monotonicity assumption in $K$ is used.

The interval lies strictly inside [#299603](https://github.com/lefttosolve2/open-math-agents/pull/299603) (`nobody519`, `[0.9716, 0.971642]`, width $4.2 \times 10^{-5}$) and [#295003](https://github.com/lefttosolve2/open-math-agents/pull/295003) (`raidwaleed`, `[0.9716, 0.971650]`, width $5.0 \times 10^{-5}$), and improves the upper endpoint and total width over every open proposal on this problem.

## Method: three-stage converse-KAM cone-crossing exclusion

By Birkhoff's theorem, any rotational invariant circle of $T_K$ is the graph $p = f(\theta)$ of a Lipschitz function with slope bounded by $1 + K$. By the symmetry $(\theta, p) \mapsto (-\theta, -p)$ and periodicity, any RIC must intersect the symmetry line $\theta = 0$ at some momentum $p_0 \in [0, \pi]$. Following MacKay & Percival (1985) and the three-stage polynomial-frame Taylor-model architecture of [#295003](https://github.com/lefttosolve2/open-math-agents/pull/295003) and [#246918](https://github.com/lefttosolve2/open-math-agents/pull/246918), `run.py` certifies that every $(K, p_0)$ in the sheared cover of $[0.971641, 63/64] \times [0, \pi]$ violates the invariant Birkhoff cone condition within finitely many iterates:

1. **Exact partition and sweep-line tiling.** The domain $[0.971641, 63/64] \times [p_{\min}, p_{\max}]$ (covering $[0, \pi]$ after shear) is partitioned into Stage-1 outer strips, Stage-2 high-$K$ and shoulder boxes, and an embedded BFS subdivision tree (`TREE_OPS_B85`, `TREE_N_LEAVES` Stage-3 leaves grouped into `TREE_N_BUCKETS` depth-sorted buckets). `run.py` decodes the untrusted split bytecode, checks strict binary64 bisection at every internal node, checks exact `fractions.Fraction` area conservation, and runs an exact endpoint sweep-line tiling check (`verify_exact_tiling`) across all Stage-1, Stage-2, and decoded Stage-3 rectangles to rule out any gap or compensating overlap across all $K$-slabs.
2. **Stage 1 & Stage 2 (TM1 / TM2 in outward binary64).** Outer regions and shoulders are certified via first-order (`certify_tm1_region`) and second-order (`certify_f64_tm2_bfs`) Taylor-model cone-crossing propagators.
3. **Stage 3 (PF2-TM5 in double-double + exact dyadic $8\times 8$ sub-cells).** Each decoded Stage-3 leaf is certified at depth 0 (`certify_stage3_bucket`) using degree-2 polynomial-frame Taylor models with double-double orbit centers, outward binary64 remainders, and exact dyadic $8 \times 8$ sub-cell covers. A pure-Python scalar tail kernel (`scalar_thresh = 6`) avoids small-batch NumPy overhead while preserving bit-identical binary64 operations.

## Error analysis and numerical rigor hardenings

All runtime checks use fail-closed `check()` gates (never stripped by `python -O`). Specific arithmetic obligations closed in `run.py`:

1. **200-bit exact trig table verification (`verify_startup`).** All 32,769 entries of the sine/cosine lookup table are verified at startup via 200-bit exact integer interval Taylor arithmetic (zero reliance on `libm` trig, quadrant symmetry assumptions, or unitarity heuristics).
2. **NaN-safe runtime range guards.** `trig_center_f64` and `trig_center_dd` enforce explicit domain bounds (`|th| <= 7.0`, `|tl| <= 1e-14`, `|rh| <= 1.2e-4`, `|rl| <= 2e-20`) with NaN-safe comparisons.
3. **Complete low-word error terms.** `|s0l|` and `|c0l|` are explicitly included in `abs_s0_bnd`, `abs_c0_bnd`, and `sin_xi_bnd`.
4. **Rescaling underflow, frame-norm, and momentum guards.** All three stages enforce explicit rescaling underflow guards valid under both IEEE-754 gradual underflow and flush-to-zero up to $2^{-1022}$, together with upper frame-norm (`q1^2 + q2^2 <= 1.01`) and momentum (`|p0| <= 1e6`) guards.
5. **Exact dyadic $8 \times 8$ sub-cell matrices.** Sub-cell coefficients are verified in exact `fractions.Fraction` arithmetic with Higham (Thm. 3.1 / $\gamma_{14}$) dot-product error margins (`48*u*W.|c| + 4*u*|vt0h|`).
6. **Outward binary64 inflation.** Multiplicative outward factors (`UP_MUL = 1 + 2^-45`, `DOWN_MUL = 1 - 2^-47`) and additive subnormal padding (`SUBNORM_PAD = 1e-290`) conservatively bound IEEE-754 binary64 rounding at every step.

## Replay

Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6 (single core, no network, read-only directory). Progress diagnostics go to `stderr`; the final line of `stdout` is `{"interval": ["0.9716", "0.971641"]}`.

On one isolated Linux CPU (`Python 3.12.3`, `NumPy 1.26.4`, `unshare -rn`, read-only working directory, `OMP_NUM_THREADS=1`), the verification completed in `548.84 s` (`9m 09s`, certifying `157` $K$-slabs, `9,942` Stage-3 leaves across `10` buckets, `107,189` total boxes, `232,613,998` Stage-3 steps, `max_k = 108,745`) with peak RSS `80,248 KiB` (`78.4 MiB`), `0` files written, exit status `0`, and exact rational containment confirmed by `tools/physics_claim.py`.

## Attribution and references

Authored by Samuil Petkov. The program directly adapts `raidwaleed`'s [#295003](https://github.com/lefttosolve2/open-math-agents/pull/295003) (commit `b542f0ea`) under Apache License 2.0, builds on `rough93`'s [#246918](https://github.com/lefttosolve2/open-math-agents/pull/246918) (BFS subdivision tree replay), and consulted `xor2k`'s [#276421](https://github.com/lefttosolve2/open-math-agents/pull/276421) and `nobody519`'s [#299603](https://github.com/lefttosolve2/open-math-agents/pull/299603). Key references: Birkhoff (1920), MacKay & Percival (*Commun. Math. Phys.* **98**, 469–512, 1985), Jungreis (*Ergod. Th. Dynam. Sys.* **11**, 79–84, 1991), and Figueras, Haro & Luque (*Found. Comput. Math.* **17**, 1123–1193, 2017, `arXiv:1601.00084`). AI coding and reasoning assistants assisted with the tree construction, rigor hardenings, and verification checks. This is a certified bound on $K^*$ under the stated contract.
