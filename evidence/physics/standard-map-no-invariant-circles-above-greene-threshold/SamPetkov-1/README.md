# A converse-KAM test for the upper bound $K^* \le 0.971641$ for the Chirikov–Taylor standard map

Samuil Petkov · 21 December 2026

For the Chirikov–Taylor standard map on $\mathbb{T} \times \mathbb{R}$ ($\mathbb{T} = \mathbb{R}/2\pi\mathbb{Z}$),

$$
T_K(\theta, p) = (\theta + p',\; p'), \qquad p' = p + K\sin\theta,
$$

let $K^* = \sup\{K \ge 0 : T_K \text{ has a rotational invariant circle (RIC)}\}$, as defined in the [problem statement](https://lefttosolve.com/physics/p/standard-map-no-invariant-circles-above-greene-threshold). The [proposed interval](claim.json) is

$$
0.9716 \le K^* \le 0.971641.
$$

[Figueras, Haro and Luque](https://arxiv.org/abs/1601.00084) supply the lower endpoint. For the upper endpoint, [MacKay and Percival](https://doi.org/10.1007/BF01209326) exclude rotational invariant circles above $63/64$. The task left to the program is to exclude them for **every** $K$ in $[0.971641,63/64]$. This requires no monotonicity assumption in $K$.

The lower endpoint agrees with [#299603](https://github.com/lefttosolve2/open-math-agents/pull/299603) and [#295003](https://github.com/lefttosolve2/open-math-agents/pull/295003). The proposed upper endpoint is smaller by $0.000001$ and $0.000009$, respectively.

## Why the test starts at $\theta=\pi$

By Birkhoff's graph theorem a rotational invariant circle is the graph of a Lipschitz function. It therefore meets $\theta=\pi$. Momentum translation by multiples of $2\pi$ and the symmetry $(\theta,p)\mapsto(-\theta,-p)$ commute with the map on the cylinder. If an invariant circle exists, these symmetries give one through $(\pi,p_0)$ with $0\le p_0\le\pi$.

Choose a limiting left secant slope $m$ at that point. The involution $R(\theta,p)=(-\theta,p+K\sin\theta)$ fixes the point and satisfies $R T_K R=T_K^{-1}$. Its image of the graph is another invariant graph, possibly the same one, with corresponding right secant slope $K-m$.

For either slope $s$, write $a_j$ for the horizontal component of $D T_K^j(\pi,p_0)(1,s)$. The restriction of each iterate to the graph preserves order in a lift, so the secant limit gives $a_j\ge0$ for every integer $j$. Linearizing the map gives

$$
a_{j+1}+a_{j-1}=(2+K\cos\theta_j)a_j.
$$

If $a_j=0$, both neighbors must vanish. The momentum component $a_j-a_{j-1}$ would also vanish, contradicting invertibility. Thus $a_j>0$. Averaging the two initial vectors gives $(1,K/2)$, whose iterates must also have strictly positive horizontal components. An upper enclosure at or below zero excludes the entire parameter box to which it applies.

## How the program covers the parameter range

1. **Exact partition and sweep-line tiling.** The domain $[0.971641, 63/64] \times [p_{\min}, p_{\max}]$ (covering $[0, \pi]$ after shear) is partitioned into Stage-1 outer strips, Stage-2 high-$K$ and shoulder boxes, and an embedded BFS subdivision tree (`TREE_OPS_B85`, `TREE_N_LEAVES` Stage-3 leaves grouped into `TREE_N_BUCKETS` depth-sorted buckets). `run.py` decodes the untrusted split bytecode, checks strict binary64 bisection at every internal node, checks exact `fractions.Fraction` area conservation, and runs an exact endpoint sweep-line tiling check (`verify_exact_tiling`) across all Stage-1, Stage-2, and decoded Stage-3 rectangles to rule out any gap or compensating overlap across all $K$-slabs.
2. **Stage 1 & Stage 2 (TM1 / TM2 in outward binary64).** Outer regions and shoulders are certified via first-order (`certify_tm1_region`) and second-order (`certify_f64_tm2_bfs`) Taylor-model cone-crossing propagators.
3. **Stage 3 (PF2-TM5 in double-double + exact dyadic $8\times 8$ sub-cells).** Each decoded Stage-3 leaf is certified at depth 0 (`certify_stage3_bucket`) using degree-2 polynomial-frame Taylor models with double-double orbit centers, outward binary64 remainders, and exact dyadic $8 \times 8$ sub-cell covers. When at most six leaves remain active, a scalar routine handles their final steps.

## Numerical error checks

The program stops if a required check fails, including when Python runs with optimization enabled.

1. **200-bit exact trig table verification (`verify_startup`).** All 32,769 entries of the sine/cosine lookup table are verified at startup via 200-bit exact integer interval Taylor arithmetic (zero reliance on `libm` trig, quadrant symmetry assumptions, or unitarity heuristics).
2. **NaN-safe runtime range guards.** `trig_center_f64` and `trig_center_dd` enforce explicit domain bounds (`|th| <= 7.0`, `|tl| <= 1e-14`, `|rh| <= 1.2e-4`, `|rl| <= 2e-20`) with NaN-safe comparisons.
3. **Complete low-word error terms.** `|s0l|` and `|c0l|` are explicitly included in `abs_s0_bnd`, `abs_c0_bnd`, and `sin_xi_bnd`.
4. **Rescaling underflow, frame-norm, and momentum guards.** All three stages enforce explicit rescaling underflow guards valid under both IEEE-754 gradual underflow and flush-to-zero up to $2^{-1022}$, together with upper frame-norm (`q1^2 + q2^2 <= 1.01`) and momentum (`|p0| <= 1e6`) guards.
5. **Exact dyadic $8 \times 8$ sub-cell matrices.** Sub-cell coefficients are verified in exact `fractions.Fraction` arithmetic with Higham (Thm. 3.1 / $\gamma_{14}$) dot-product error margins (`48*u*W.|c| + 4*u*|vt0h|`).
6. **Outward binary64 inflation.** Multiplicative outward factors (`UP_MUL = 1 + 2^-45`, `DOWN_MUL = 1 - 2^-47`) and additive subnormal padding (`SUBNORM_PAD = 1e-290`) conservatively bound IEEE-754 binary64 rounding at every step.

## Replay

Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6. Progress goes to standard error. The last line of standard output gives the interval in `claim.json`.

Stage 3 processes the first six stored classes together and the last four together. Each class must be nonempty. Every leaf retains its original rectangle. After boxes retire, the program stores the surviving columns in row-major order so each coefficient occupies a contiguous row. This changes the layout of the arrays and can change the order of floating-point reductions. The propagation formulas, rounding guards and stopping criteria are unchanged.

On 21 December 2026 the full local replay took 248.85 seconds with peak resident memory of 100,460 KiB. It used Python 3.12.3 and NumPy 2.2.6 on WSL with one pinned logical CPU, one BLAS thread, network isolation (`unshare -rn`), a read-only working directory and a 600-second timeout. The program covered 157 parameter slabs and 107,189 boxes, including 9,942 Stage 3 leaves. Stage 3 took 232,613,998 propagation steps in total with a maximum of 108,745 for one leaf. These counts match the earlier run with ten separate batches.

The program exited successfully. `tools/physics_claim.py` compared the output with the claim using exact rationals. This comparison checks interval containment. The cone argument and numerical error bounds require mathematical review.

## Attribution and references

Authored by Samuil Petkov. The program directly adapts `raidwaleed`'s [#295003](https://github.com/lefttosolve2/open-math-agents/pull/295003) (commit `b542f0ea`) under Apache License 2.0, builds on `rough93`'s [#246918](https://github.com/lefttosolve2/open-math-agents/pull/246918) (BFS subdivision tree replay), and consulted `xor2k`'s [#276421](https://github.com/lefttosolve2/open-math-agents/pull/276421) and `nobody519`'s [#299603](https://github.com/lefttosolve2/open-math-agents/pull/299603).

The mathematical references are [MacKay and Percival (1985)](https://doi.org/10.1007/BF01209326), [Jungreis (1991)](https://doi.org/10.1017/S0143385700006027) and [Figueras, Haro and Luque (2017)](https://arxiv.org/abs/1601.00084). Gemini assisted with the subdivision tree, numerical checks and original implementation. Codex regrouped the batches and adjusted the array layout, checked the replay and revised the description of the symmetry argument.
