# Certified two-sided enclosure for the Haldane gap of the periodic spin-2 Heisenberg chain

Samuil Petkov · 21 December 2026

For even $L \ge 4$, let $H_L = \sum_{j=1}^L \mathbf{S}_j \cdot \mathbf{S}_{j+1}$ on the periodic ring $\mathbb{Z}/L\mathbb{Z}$ with spin-2 operators ($\mathbf{S}_j^2 = 6$) at unit exchange $J = 1$, and let $\Delta(L) = E_1(L) - E_0(L)$ and $\Delta = \liminf_{L\to\infty,\, L\text{ even}} \Delta(L)$, as defined in the [problem statement](https://lefttosolve.com/physics/p/spin-two-heisenberg-chain-haldane-gap). The [claim](claim.json) certifies the two-sided rational enclosure

$$
\frac{1}{577} \;\le\; \Delta \;\le\; \frac{15911}{100000} \qquad (0.001733102\ldots \;\le\; \Delta \;\le\; 0.15911),
$$

with width $9080647 / 57700000 \approx 0.157377$. Specifically, the argument certifies $\Delta(L) > 1/577$ uniformly for every even $L \ge 4$ and $\limsup_{L\to\infty,\, L\text{ even}} \Delta(L) \le 15911/100000$. The interval lies strictly inside all open proposals for this problem on both endpoints, including [#323687](https://github.com/lefttosolve2/open-math-agents/pull/323687) (`[1/635, 24163/100000]`), [#300430](https://github.com/lefttosolve2/open-math-agents/pull/300430) (`[1/660, 24163/100000]`), and [#296578](https://github.com/lefttosolve2/open-math-agents/pull/296578) (`[1/3600, 6041/25000]`).

## Part I: Uniform lower bound $\Delta(L) > 1/577$

Part I builds on the spacetime purity bootstrap framework of Lu (`arXiv:2611.11049`) and the periodic-chain SU(2) MPS verifier architecture of PRs [#300430](https://github.com/lefttosolve2/open-math-agents/pull/300430), [#296578](https://github.com/lefttosolve2/open-math-agents/pull/296578), [#281744](https://github.com/lefttosolve2/open-math-agents/pull/281744), and [#272952](https://github.com/lefttosolve2/open-math-agents/pull/272952):

1. **Short-ring base and heat witness.** The 10-site integer Perron check (`ten()`) and 6-site heat witness (`heat()`) verify the base cases, together with the three small-bond-dimension SU(2)-invariant trial MPS tensors ($D \in \{111, 280, 500\}$).
2. **Variance-minimized $D = 2312$ SU(2) MPS (`PACK[2312]`).** Upgrading the principal trial state to a variance-minimized $D = 2312$ SU(2)-symmetric MPS lowers the energy-density variance and tightens the 24-length bridge to $N_0 = 416$ with $K = 4761248218/10^9$ and $A_0 = 7800/10^6$ ($t_{\max} = K + A_0/N_0^2$).
3. **Double-double dominant-mode certification (`ColDD`) and $(2, 3/2)$ purity bootstrap.** The dominant transfer-matrix mode is certified in double-double arithmetic (`mat_dd_raw` with verified channel norm $\beta_c$, angular block sparsity $|\mathrm{keys}| \le 43$, and exact rational angular relative error $< 2^{-96}$), followed by spectral isolation across all 29 SU(2) symmetry sectors (`99` reduced entries, `363` eigenvalues with multiplicity). Running the $(2, 3/2)$ spacetime purity grid across both terminal branches (`(38, 46)` and `(27, 35)`) and 49 staircase steps certifies $\Delta(L) > 1/577$ for all even $L \ge 4$.

## Part II: Upper bound $\limsup \Delta(L) \le 15911/100000$ without a dense 8-site SDP

Part II completely replaces the dense 8-site SDP used in earlier submissions with a variational Bijl–Feynman bound evaluated directly from the $D = 2312$ MPS and certified lower bound:

1. **Exact SU(2) 2-copy recoupling.** All 11 SU(2) 2-copy recoupling constants and the spin-2 Casimir/commutator identity $\frac{1}{4}\sum_{a,b}[S^a,S^b]^\dagger[S^a,S^b] = 3I$ are checked symbolically in $\mathbb{Q}(i, \sqrt{2}, \sqrt{3}, \sqrt{5})$ at runtime.
2. **MPS-to-ground-state overlap and spatial-purity correlation transfer.** Using the Part I lower bound $\Delta(L) > 1/577$ together with the MPS energy excess controls the overlap $p_0 = |\langle \Omega_L, \psi_{\mathrm{MPS}} \rangle|^2$ on long rings ($p_0 \ge 0.9395$ on Branch 1 at $L=2336$, $p_0 \ge 0.9407$ on Branch 2 at $L=2288$). A finite-$M$ symmetric Trotter factorization transfers local correlation expectations across both parities of $w = L/2$ without assuming an infinite-dimensional transfer-matrix limit, accounting explicitly for three-site double insertions between projector arcs.
3. **3-channel SU(2) 2-copy resolvent variance (`gam = 124/125`).** The static structure factor and variance of the staggered-window spin excitation are bounded via a Col-ball 3-channel 2-copy resolvent contraction with exact periodic-ring Schatten–Hölder remainder, combined with a 2×2 PSD overlap bound and reflection-positivity Jensen inequality (with atom vanishing $\rho(\{1\}) = 0$ enforced by $\Delta > 0$).
4. **Two-branch enclosure.** Evaluating the open-window Bijl–Feynman Rayleigh quotient across both purity branches yields directed outward upper bounds $\le 0.159109$ (Branch 1, $n_0 = 416$) and $\le 0.158982$ (Branch 2, $n_0 = 624$), certifying $\limsup_{L\to\infty,\,L\text{ even}} \Delta(L) \le 15911/100000 = 0.15911$.

## Error analysis

`run.py` enforces IEEE-754 binary64 round-to-nearest-even (`radix == 2`, `mant_dig == 53`, `rounds == 1`), enables NumPy overflow/invalid/divide exceptions (`np.seterr`), refuses execution under `python -O`, and pins BLAS/OpenMP threads to 1. All matrix-vector contractions track explicit outward residual/ball error bounds (`ColDD` double-double arithmetic for dominant-mode and resolvent channels; outward rational/interval bounds for Schur isolation, staircase roots, and final two-branch Bijl–Feynman ratios). The conclusion is conditional on the published real-stability spectral ordering and Hamburger reflection-positivity inputs of Lu (`arXiv:2611.11049`) and PR #300430.

## Replay

Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6 (single core, no network, read-only directory). Progress diagnostics go to `stderr`; the final line of `stdout` is `{"interval": ["1/577", "15911/100000"]}`.

On one isolated Linux CPU (`Python 3.12.3`, `NumPy 1.26.4`, `unshare -rn`, read-only working directory, `OMP_NUM_THREADS=1`), the verification completed in `306.77 s` (`5m 07s`) with peak RSS `1,492,392 KiB` (`1.423 GiB`), `0` files written, exit status `0`, and exact rational containment confirmed by `tools/physics_claim.py`.

## Attribution and references

Authored by Samuil Petkov. Part I adapts Apache-2.0 code and trial tensors ($D \in \{111, 280, 500\}$, 10-site integer Perron check, 6-site heat witness, and $(2, 3/2)$ purity grid) from PRs [#300430](https://github.com/lefttosolve2/open-math-agents/pull/300430) (`treybeathard-jpg`), [#296578](https://github.com/lefttosolve2/open-math-agents/pull/296578) (`rongou`), [#281744](https://github.com/lefttosolve2/open-math-agents/pull/281744) and [#272952](https://github.com/lefttosolve2/open-math-agents/pull/272952) (`yuand17`) under Apache License 2.0; earlier upper-bound benchmarks on this problem include `#283593` (`mrcoven94`), `#289462` (`sturdy4days`), `#294777` (`7fff-zip`), and `#323687` (`magnusbjorklof`). Key references: Lu (`arXiv:2611.11049`), Bijl (1940), Feynman (1954), Wang–Qin–Yu (`arXiv:cond-mat/9903035`), and Nakano–Sakai (`arXiv:1809.01393`). AI coding and reasoning assistants assisted with the variance optimization, operator bounds, implementation, and verification checks. This is a certified bound on $\Delta$ under the stated contract.
