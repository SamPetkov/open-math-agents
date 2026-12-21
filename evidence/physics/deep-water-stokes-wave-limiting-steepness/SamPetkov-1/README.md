# Certified 131-digit enclosure for the steepness of the extreme deep-water Stokes wave

Samuil Petkov · 21 December 2026

This contribution encloses the limiting steepness $s_{\mathrm{ext}} = H / \lambda$ of the extreme ($120^\circ$-crest) periodic irrotational gravity wave on deep water, as defined in the [problem statement](https://lefttosolve.com/physics/p/deep-water-stokes-wave-limiting-steepness). The [claim](claim.json) specifies exact 155-decimal rational endpoints:

- Lower endpoint: `0.14106348397993608209382274935070861204467316669983108473204531590263379427889695934328436098131617587543294020769128793625619692238115472402282779572990432`
- Upper endpoint: `0.14106348397993608209382274935070861204467316669983108473204531590263379427889695934328436098131617587543294020769128793625619692238773187566358501700191972`

The exact rational width is $657715164075722127201540 \times 10^{-155} < 6.5772 \times 10^{-132}$, with 131 agreeing decimal places after the decimal point. The interval lies strictly inside the interval proposed in [#297607](https://github.com/lefttosolve2/open-math-agents/pull/297607) (width $\approx 4.7717 \times 10^{-60}$, narrowing factor $\approx 7.2550 \times 10^{71}\times$) and all other open proposals for this problem.

## Functional setting and uniqueness

Let $s \in (0, \pi)$ denote the potential coordinate from the $120^\circ$ stagnation crest ($s=0$) to the trough ($s=\pi$), and define the limiting Nekrasov kernel and operators

$$
G(s, t) = \frac{1}{\pi}\log\left|\frac{\sin((s+t)/2)}{\sin((s-t)/2)}\right|, \qquad
(Lf)(s) = \int_0^\pi G(s, t)\,f(t)\,dt,
$$

$$
\theta_f = \frac{1}{3}Lf, \qquad I_f(s) = \int_0^s \sin\theta_f(u)\,du, \qquad \Psi(f) = \frac{\sin\theta_f}{I_f}.
$$

We work in the complete affine metric space $\bar f + X$, where $X$ is the pointwise weighted Banach space of measurable functions $g : (0, \pi) \to \mathbb{R}$ with norm $\|g\|_X = \sup_{0 < s < \pi} s^{7/8}|g(s)|$, together with the closed pointwise nonnegative cone $K_+ = \{\bar f + h : h \in X,\ \bar f(s) + h(s) \ge 0\ \forall s \in (0,\pi)\}$. For a fixed point $f_\star = \Psi(f_\star) \in B_r(\bar f) \cap K_+$, the physical steepness is

$$
\mathcal{S}[I_\star] = \frac{H}{\lambda} = \frac{3\,I_\star(\pi)^{2/3}}{4\int_0^\pi I_\star(s)^{-1/3}\cos\theta_\star(s)\,ds}.
$$

Global uniqueness of the odd positive solution of the limiting deep-water Nekrasov equation is invoked from Kobayashi (*IMA J. Appl. Math.* **75**, 647–675, 2010), which identifies $\mathcal{S}[I_\star] = s_{\mathrm{ext}}$.

## Method: primal trial, trough-factorized height adjoint, and quadratic error cancellation

1. **Primal trial profile $H(z)$.** The script decodes an explicit analytic profile $H(z)$ on the unit disk combining 65 Grant fractional powers ($A_{\max} = 7.5$), 250 deterministic dyadic tapered poles ($S_p = 141004$), and 365 Fourier terms (680 coefficients at 304 fractional bits; indicial roots $\mu_1, \mu_2, \mu_3$ and adjoint root $\omega$ certified at 512 bits). Zero-freeness on $\overline{\mathbb{D}}$ is certified by checking $\operatorname{Re} H(e^{is}) \ge 0.879242 > 0.7$ via the Harmonic Minimum Principle.
2. **Analytic trough-factorized height adjoint $F_H(z)$.** To achieve quadratic $O(\varepsilon_{\mathrm{primal}}^2)$ error in $\log\mathcal{S}$, the program constructs an analytic adjoint $F_H(z) = G_{12}(z)\log(1+z) + R_{\mathrm{smooth}}(z)$ (13 trough-logarithm Taylor coefficients at 448 bits plus 896 free parameters: 50 complex-exponent oscillatory pairs, 41 real powers, 230 crest poles, 165 trough poles, and 360 Fourier modes at 288 bits). This eliminates the nonlocal Clausen convolution in the adjoint ODE and splits the steepness change into a signed residual integral, a linear adjoint defect $E_{\mathrm{lin}} \le 2.2390 \times 10^{-131}$, and a quadratic nonlinear remainder $E_{\mathrm{nl}} \le 9.2283 \times 10^{-133}$.
3. **Domain decomposition and pure-integer interval arithmetic.** `run.py` uses only the Python 3.12 standard library (zero external dependencies) with exact scaled-integer outward interval arithmetic (`PBOX = 640` bits for caps and final assembly, `CBOX = 192` bits with `BF = 224` internal bits on Bernstein $E_4$ ellipses, `BP = 576` bits at primal Chebyshev–Gauss nodes, and `BA = 384` bits at adjoint nodes; pole expansion degrees `L_DEG_P = 132`, `L_DEG_A = 92`).
   - **Crest cap $[0, \pi 2^{-58}]$:** 3-channel truncated Puiseux interval algebra ($\epsilon_{\mathrm{crest}} \le 1.5730 \times 10^{-71}$, $\mathrm{adj}_{\mathrm{crest}} \le 2.3107 \times 10^{-66}$).
   - **114 seamless Chebyshev panels** (54 crest dyadic + 28 interior of width $\pi/32$ + 32 trough dyadic; $N \in \{256, 276\}$): Bernstein $E_4$ ellipse complex interval bounds (Harmonic Minimum & Maximum Modulus Principles), Chebyshev–Goertzel node evaluation, and exact Fejér-1 signed quadrature.
   - **Trough cap $[\pi - \pi 2^{-36}, \pi]$:** 2-channel Taylor–log interval algebra ($\epsilon_{\mathrm{trough}} \le 8.4905 \times 10^{-82}$, $\mathrm{adj}_{\mathrm{trough}} \le 1.3790 \times 10^{-76}$).
   - **Contraction certification:** 641-cell 64-bit dyadic mesh using exact midpoints `s_mid` bounds $\|D\Psi(\bar f)\|_X \le k_0 \le 0.872072 < 0.92$ (crest rows $\le 0.775184$). Combined with the explicit 5-term Fréchet Lipschitz bound ($\le 500$) and $\epsilon_{\mathrm{primal}} \le 2.1488 \times 10^{-69}$, $d_0 \le 5.7875 \times 10^{-69}$, Picard iteration starting at $\Psi(\bar f) \in B_r(\bar f) \cap K_+$ contracts inside $r \le 4.9077 \times 10^{-68}$ with $k_{\mathrm{contr}} = k_0 + 500r \le 0.872072 < 1$ and $d_0 + k_{\mathrm{contr}} r \le r$.

## Error analysis

Every fixed-point node error allowance is derived operation by operation inside `run.py` (conversion, interpolation, pole-band truncation, perturbed Chebyshev–Goertzel recurrence, transcendental range-guarded Taylor bounds, reciprocal/nonlinear operations, argument perturbation, and both omitted endpoint caps), with zero heuristic power-of-two shifts and zero-intermediate-rounding integer division for reciprocal derivatives. Python floating-point operations appear only in diagnostic `stderr` formatting and one guarded loop-index heuristic (whose choice is verified in exact integer arithmetic). Final 155-decimal endpoints are formatted with verified outward rounding.

## Replay

Run `python3 -I run.py` using Python 3.12 (standard library only, no network, read-only directory). Diagnostics print to `stderr`; the final line of `stdout` is the exact JSON interval matching `claim.json`.

On one isolated Linux CPU (`Python 3.12.3`, standard library only, `unshare -rn`, read-only working directory, `OMP_NUM_THREADS=1`), the verification completed in `283.18 s` (`4m 43s`) with peak RSS `37,408 KiB` (`36.5 MiB`), `0` files written, exit status `0`, and exact rational containment confirmed by `tools/physics_claim.py`.

## Attribution and references

Authored by Samuil Petkov. The program `run.py` is an independent pure-stdlib Python implementation. For the Stokes-wave benchmark formulation and progression on Left to Solve, I acknowledge `mmkolpakov` (#239731), `jaykobdetar` (#264541), `moussan` (#272147), and `rongou` (#297607). Key references: Toland (1978), Amick–Fraenkel–Toland (1982), Grant (*J. Fluid Mech.* **59**, 1973), Fraenkel (*Arch. Ration. Mech. Anal.* **183**, 2007), Kobayashi (*IMA J. Appl. Math.* **75**, 647–675, 2010), and Deconinck–Dyachenko–Lushnikov–Semenova (`arXiv:2211.05473`). AI coding and reasoning assistants assisted with the algorithm design, implementation, and verification checks. This contribution certifies a rigorous enclosure of $s_{\mathrm{ext}}$ conditional on Kobayashi's (2010) global uniqueness theorem and the program's interval error analysis.
