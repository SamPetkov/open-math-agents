# Certified Two-Sided Enclosure for the Hard-Core Uniqueness Threshold on $\mathbb{Z}^2$

**Author:** Samuil Petkov (`SamPetkov`)

This contribution certifies the rigorous two-sided rational enclosure
$$
  \frac{2893}{1000} \;=\; 2.893 \;\le\; \lambda_u \;\le\; 4.549 \;=\; \frac{4549}{1000}
$$
for the uniqueness threshold $\lambda_u = \sup\{\lambda > 0 : |\mathcal{G}(\lambda')| = 1\;\forall \lambda' \in (0, \lambda]\}$ of the hard-core lattice gas on $\mathbb{Z}^2$. Both endpoints are certified from scratch inside a single standalone script `run.py` using 100% exact integer and `fractions.Fraction` arithmetic (zero floating-point operations anywhere in `run.py`):

- **Lower endpoint ($\lambda_u \ge 2893/1000 = 2.893$):** establishes uniqueness of the infinite-volume Gibbs measure simultaneously for every activity $\lambda \in (0, 2.893]$, improving the published baseline $2.538$ (Sinclair, Srivastava, Štefankovič, and Yin 2017) by $+0.355$.
- **Upper endpoint ($\lambda_u \le 4549/1000 = 4.549$):** establishes phase coexistence ($|\mathcal{G}(\lambda)| \ge 2$) simultaneously for every activity $\lambda \ge 4.549$, improving the published baseline $5.3506$ (Blanca, Chen, Galvin, Randall, and Tetali 2019) by $-0.8016$.

The exact critical activity (conjectured numerically near $\lambda_c \approx 3.796255$) remains open; this certificate establishes only the stated rigorous enclosure.

---

## Summary of Main Methodological Advances

1. **Lower bound — Known-Available-Site Tracking in the Weitz Deletion Tree (`AVAIL_R3`, `AVAIL_R4`):**
   Finite-memory deletion-tree automata ordinarily track only *certainly deleted* sites (`wall`) plus recent rear-diagonal sibling deletions (`flag`), discarding information about sites already resolved as *available* once they move beyond distance $1$. When the query path turns $90^\circ$ or $180^\circ$, previously resolved available sites rotate back into a descendant's second Manhattan shell; forgetting their availability forces the automaton to branch on phantom walls that can never occur on $\mathbb{Z}^2$. Tracking the exact minimal forward-and-backward reachable available-site mask up to Manhattan radius $4$ (`AVAIL_R4`, 23 coordinate bits outside shell $1$ and rear diagonals) ensures that in $24{,}481 / 35{,}129 = 69.69\%$ of all real $\mathbb{Z}^2$ depth-$10$ recursive calls at least one second-shell site is already certified available in `avail` (pruning the corresponding phantom-wall branches), while collapsing the radius-$6$, budget-$7$ automaton to $39{,}960$ bisimulation equivalence classes and certifying uniqueness through $\lambda = 2.893$.

2. **Upper bound — All-4-Shift Boundary-Vacancy Theorem and Per-Shift Disjoint Multi-Site Clusters:**
   In the trimmed-component Peierls shift map $J = (I \setminus W) \cup ((I \cap W) + s) \cup S_B$, every even cell $u \in A$ adjacent in $\mathbb{Z}^2$ to an exterior odd vertex $q \in \partial_{\mathrm{ext}} W$ cannot lie in a filled finite hole of $\mathbb{Z}^2 \setminus R_0$; hence $u \in N(K)$ is forced *vacant* in $I$ (Lemma A1). Consequently, for *every* cardinal shift $s \in \{\mathrm{NW}, \mathrm{SW}, \mathrm{SE}, \mathrm{NE}\}$, every $q \in \partial_{\mathrm{ext}} W$ with $q, N(q) \subseteq D_N$ and $q - s \notin P$ is forced vacant in $J$, and every $h \in H$ with $h - s \in A_{\mathrm{touch}} \setminus P$ is forced vacant in $J$ (Theorem A2). Exploiting this continuous boundary vacancy, we define provisional local-window cluster awards across all four shifts whose awarded clusters are **per-shift pairwise vertex-disjoint** (equivalently, disjoint as shift-labeled pairs $(v, s)$), combining two $2 \times k$ exterior–interior ladders (`2x2`, `2x3`, `2x4`, `L3`, `P5`, `T7`, `T9`) and two $1 \times k$ pure-exterior lines (`1x2`, `1x3`, `1x4`), combined by geometric mean across the four shifts with rigorous pinned-cluster deletion bounds, exact symbolic polynomial proofs of all global tailed-block inequalities ($\lambda > 0$) and weight monotonicity ($\lambda \ge 4$), and full standalone proofs of occupied-witness counting and forbidden-subword soundness.

---

## Part I: Lower Bound Proof ($\lambda_u \ge 2893/1000$)

### 1.1 Deletion-Tree Recursion and Local-Geometry Invariant

Consider a finite box $\Lambda \subset \mathbb{Z}^2$ with an arbitrary admissible exterior boundary configuration $\tau$, and delete all sites blocked by occupied exterior neighbors. In the remaining induced subgraph $G$, let $R_G(v) = \mu_G(v \in I) / \mu_G(v \notin I)$ denote the occupancy ratio at $v$, and write $h_G(v) = \log(1 + R_G(v))$. Deleting $v$, ordering its available neighbors $u_1, \dots, u_d$ in $G$, and conditioning successively on their vacancies gives the exact Weitz deletion-tree identity
$$
  R_G(v) \;=\; \lambda \prod_{j=1}^{d} \frac{1}{1 + R_{G_j}(u_j)}
  \;\Longleftrightarrow\;
  \sum_{j=1}^{d} h_{G_j}(u_j) \;=\; \log\!\left(\frac{\lambda}{e^{h_G(v)} - 1}\right),
  \qquad G_j = G \setminus \{v, u_1, \dots, u_{j-1}\}.
$$
We unroll this recursion to depth $k$ strictly in the interior of $\Lambda$ (leaving at least $k + 15$ lattice layers from $\partial \Lambda$ so that no exterior boundary site is touched in the initial query tree).

In each non-root recursive call, place the queried vertex at the origin $(0,0)$ and its parent at $(-1,0)$, and carry a deterministic ghost state $(\mathrm{wall}, \mathrm{flag}, \mathrm{avail})$ satisfying the inductive invariant:
1. $\mathrm{wall} \subseteq \mathrm{deleted}(G)$, with exact equality on the first shell $\{(\pm 1, 0), (0, \pm 1)\}$ and the two rear diagonals $\{(-1, \pm 1)\}$.
2. $\mathrm{flag} \subseteq \mathrm{wall} \cap \{(-1, \pm 1)\}$ records sites that were available neighbors of the parent at the start of the parent query and were deleted as earlier siblings during that parent call.
3. $\mathrm{avail} \cap \mathrm{deleted}(G) = \emptyset$: every marked site in $\mathrm{avail}$ is strictly *available* (undeleted) in $G$.

**Inductive maintenance of the invariant.**
- *Base case (root children):* Ordering the four root neighbors cyclically gives four initial calls whose parent $(-1,0)$ and a subset of $\{(-1, \pm 1)\}$ are deleted, with $\mathrm{flag} = 0$ and $\mathrm{avail} = 0$ (which trivially satisfies $\mathrm{avail} \cap \mathrm{deleted}(G) = \emptyset$).
- *Second-shell resolution and witness filtering:* At state $(\mathrm{wall}, \mathrm{flag}, \mathrm{avail})$, inspect the five second-shell sites $S_2 = \{(2,0), (1,\pm 1), (0,\pm 2)\}$. Sites already in $\mathrm{wall}$ are deleted; sites already in $\mathrm{avail}$ are certainly available and cannot be added to $w$; all other sites in $S_2$ branch over both possibilities. Because the set of sites deleted *prior* to the parent query is connected, contains the grandparent, avoids the origin, and excludes $\mathrm{flag}$, every missing non-parent first neighbor (at distance $2$ from the parent, hence already deleted before the parent call) must have at least one deleted neighbor in $S_2 \cup \{(-1,\pm 1)\}$ outside $\mathrm{flag}$. Any completion $w$ failing this test cannot occur on $\mathbb{Z}^2$.
- *Available-site update:* For a surviving completion $w$ matching the exact deletion status of $S_2$ in $G$, every site in $S_2 \setminus w$ is guaranteed available in $G$. Setting $\mathrm{av}_{\mathrm{res}} = \mathrm{avail} \cup (S_2 \setminus w)$ preserves $\mathrm{av}_{\mathrm{res}} \cap \mathrm{deleted}(G) = \emptyset$.
- *Cropping and canonical reflection:* Cropping retains all sites of $w$ reached from the origin by breadth-first search avoiding $w$ within radius $r$ and wall-hit budget $b$, plus $w \cap \{(-1,\pm 1)\}$, and restricts $\mathrm{av}_{\mathrm{res}}$ to the pre-selected coordinate mask `avail_pts` minus visible walls. Dropping marks from `wall`, `flag`, or `avail` only relaxes constraints and never falsifies the invariant. Reflecting all three bitmasks simultaneously about the incoming axis preserves the local geometry.
- *Child transitions:* In the resolved frame, we query available neighbors in order $(1,0), (0,1), (0,-1)$. Before the loop, $\mathrm{av}_{\mathrm{cur}} = (\mathrm{av}_{\mathrm{res}} \cup (\mathrm{shell1\_rear} \setminus \mathrm{wall})) \setminus (\mathrm{wall} \cup \{0\})$ is strictly available in $G \setminus \{0\}$. For each available child $v$, translating and rotating $\mathrm{removed}$, recent siblings $\mathrm{removed} \setminus (\mathrm{wall} \cup \{0\})$, and $\mathrm{av}_{\mathrm{cur}}$ into $v$'s frame produces $(\mathrm{nextwall}, \mathrm{newrear}, \mathrm{nextav})$. After querying $v$, we add $v$ to $\mathrm{removed}$ and remove $v$ from $\mathrm{av}_{\mathrm{cur}}$; because the recursive sub-call on $v$ does not alter the graph passed to subsequent siblings of $v$, all remaining bits of $\mathrm{av}_{\mathrm{cur}}$ remain strictly available in $G \setminus \{0, u_1, \dots, u_j\}$.

The coordinate masks `AVAIL_R3` ($9$ coordinates) and `AVAIL_R4` ($23$ coordinates) are the exact sets of coordinates (outside origin and $\mathrm{shell1\_rear}$) that are simultaneously forward-reachable from $\mathrm{shell1\_rear} \cup S_2$ and backward-reachable to $S_2$ inside Manhattan radius $3$ and $4$, respectively. `collapse_automaton` computes a bisimulation quotient of the state graph and explicitly certifies that every original `(state, action)` pair maps into the strictly sorted retained edge list via exact 64-bit key lookup.

### 1.2 Band Contraction Inequality and Uniqueness

On an activity band $L \le \lambda \le A$ ($L \ge 0$, $A > 0$), write $t = \log(1+\lambda)$, $T = \log(1+A)$, and normalized coordinate $x = T h / t \in (0, T]$. Define $p_t(x) = 1 - e^{-tx/T}$ and $S_t(x) = \int_x^T dz / p_t(z)$. Then $\sum_{j=1}^d x_j = S_t(x)$ and $|\partial x / \partial x_j| = p_t(x)$. At fixed $x$, $S_t(x)$ decreases in $t$ while $p_t(x) S_t(x)$ increases in $t$. Checking $(1+L)^D \ge (1+A)^{D-1}$ in exact rational arithmetic guarantees $t/T \ge \rho := 1 - 1/D$, hence $\rho p_T \le p_t \le p_T$ and $\rho S_t \le S_T \le S_t$.

Starting from initial degree domains $I_d = [\log(1 + A/(1+A)^d), T]$, six outward-rounded rounds of interval propagation narrow each state $i$'s domain to $[l_i, u_i]$ using $\rho b_i \le S_T(x) \le c_i$, where $b_i = \min_{\text{actions}} \sum_j l_j$ and $c_i = \max_{\text{actions}} \sum_j u_j$. For each state $i$, define the piecewise-linear concave potential
$$
  g_i(x) \;=\; \min_{u \in \mathcal{U}} \{F_{i,u} + u x\},
  \qquad B_{i,v} \;=\; \max_{\text{actions of } i} \sum_{j \text{ child}} F_{j,v},
  \qquad \bar B_{i,v} \;=\; \max(B_{i,v}, \rho B_{i,v}).
$$
Then for every common slope $v \in \mathcal{U}$,
$$
  p_t(x)\sum_j g_j(x_j) \;\le\; \max\!\bigl(0,\; p_T(x)(\bar B_{i,v} + v S_T(x))\bigr).
$$
Writing $H(x) = p_T(x)(\bar B_{i,v} + v S_T(x))$, direct differentiation gives
$$
  -H''(x) \;=\; \bigl(1 - p_T(x)\bigr)\!\left(\bar B_{i,v} + v S_T(x) + \frac{v}{p_T(x)}\right).
$$
On each knot cell $[x_k, x_{k+1}]$ of width $w$, upper-bounding $-H'' \le C$ and adding $C w^2 / 8$ to both endpoint upper bounds yields a piecewise-linear function dominating $\max(0, H(x))$ everywhere on $[x_k, x_{k+1}]$. Verifying entrywise $T(F) \le F$ in integer units $1/(mZ)$ ($Z = 500{,}000$) with strict slack $\eta = 12/(mZ)$ proves $g_i(x) \ge \eta > 0$ and
$$
  p_t(x)\sum_{j=1}^d g_j(x_j) \;\le\; g_i(x) - \eta
$$
simultaneously for all $\lambda \in [L, A]$. Linear interpolation of frontier messages at depth $k$ (with $6 + 3$ extra interior layers) shrinks the weighted speed $|\dot x| / g_i(x)$ by a factor at most $1 - \eta / M < 1$ per generation, so single-site marginal variation between the two extreme checkerboard boundary conditions vanishes as $k \to \infty$. By standard bipartite monotonicity of the hard-core heat-bath coupling, every cylinder marginal coincides across all exterior conditions, establishing $|\mathcal{G}(\lambda)| = 1$ for all $\lambda \in (0, 2.893]$.

Four contiguous bands certify $(0, 2.893]$:

| Band $[L, A]$ | $D$ | Automaton | Raw states | Reduced states | Accepted $(n, m)$ |
|---|---:|---|---:|---:|---|
| $(0,\, 2.70]$ | $1$ | `R5 B6 AVAIL_R3` | $5{,}978$ | $2{,}217$ | $(46, 7)$ |
| $[2.70,\, 2.83]$ | $38$ | `R6 B7 AVAIL_R3` | $32{,}962$ | $14{,}455$ | $(96, 14)$ |
| $[2.83,\, 2.875]$ | $110$ | `R6 B7 AVAIL_R4` | $353{,}816$ | $39{,}960$ | $(112, 16)$ |
| $[2.875,\, 2.893]$ | $280$ | `R6 B7 AVAIL_R4` (reused, warm-started from Band 3) | $353{,}816$ | $39{,}960$ | $(240, 40)$ |

**Exact integer overflow and rounding analysis (Part I).**
`_log_down(x)` reduces $x \ge 1$ into $[1, 2]$ by at most $16$ halvings and sums $2\operatorname{atanh}((y-1)/(y+1))$ through degree $31$ in exact `Fraction` arithmetic; each omitted tail is below $2(1/3)^{33}/(33 \cdot 8/9) < 1.3 \times 10^{-17}$, so the floored integer is strictly below $Z\log(x)$ by less than $2$ units. `p` has floor error $< 1$ unit. Runtime checks enforce $|F| < 3.1 \times 10^8$, $p \ge 15{,}000$, $h < 1.5 \times 10^6$, $s < 4.5 \times 10^6$, cell width $< 10^5$, and $G < 1.1 \times 10^9$, guaranteeing all `int32` sums/differences (magnitude $< 1.9 \times 10^9 < 2^{31}$) and `int64` curvature/endpoint products ($< 4 \times 10^{15} < 2^{63}$) are strictly overflow-free.

---

## Part II: Upper Bound Proof ($\lambda_u \le 4549/1000$)

### 2.1 Trimmed Component, Filled Contour, and Complete Proof of Occupied-Witness Counting

Following the observation-square Peierls framework of Blanca–Chen–Galvin–Randall–Tetali (2019), fix a large integer $m \ge \max(30, L/4)$ (where $L = 128 \cdot 999{,}999$, held fixed while taking $N \to \infty$) and work in the finite diamond $D_N = \{v \in \mathbb{Z}^2 : \|v\|_1 \le N\}$ ($N > 2m + 4$) under the finite-volume Gibbs measure $\mu_{N,\mathrm{even}}$ with even sites occupied and odd sites vacant outside $D_N$. In rotated coordinates $(X, Y) = ((x+y-1)/2,\, (y-x+1)/2)$, odd sites are grid vertices and even sites are unit squares indexed by their lower-left corners. Let $U_m = [-m, m]^2$ (odd sites), $P = [-m-1, m]^2$ (their $K_m = 4(m+1)^2$ incident even cells), $O_m = \{\text{every } v \in U_m \text{ is unblocked in } I\} = \{\text{every } u \in P \text{ is vacant in } I\}$, and $E_{m,s} = \{\text{every odd site in } P + s \text{ is vacant in } I\}$ for each cardinal shift $s \in \{\mathrm{NW}, \mathrm{SW}, \mathrm{SE}, \mathrm{NE}\}$.

Given $I \in O_m$, let $K$ be the maximal star-connected (king-connected in rotated odd coordinates) component of unblocked odd centers containing $U_m$, and iteratively trim $K$ by deleting any *vacant* odd center $r \in K \setminus U_m$ having at least *two* private even neighbors (even neighbors not adjacent to any other odd site of the current $K$), retaining the star-connected component of $U_m$ after each deletion. Set $R_0 = K \cup N(K)$, let $W = A \sqcup H$ be the union of $R_0$ with all finite components of $\mathbb{Z}^2 \setminus R_0$ (where $A \subseteq \mathcal{E}$ are even cells and $H \subseteq \mathcal{O}$ are odd vertices), and put $B = \mathcal{E} \setminus A$. Then:
- $W \subseteq D_N$ (since even sites outside $D_N$ are occupied, blocking all odd sites outside $D_N$), $H$ is king-connected and contains $U_m$, every $h \in H$ has all four even neighbors in $A$, every $u \in A$ has at least one odd neighbor in $H$, and $\mathbb{Z}^2 \setminus W$ is the unique infinite $4$-connected component of $\mathbb{Z}^2 \setminus R_0$.
- **Single directed-edge-simple closed boundary circuit (diagonal-contact resolution):** Let $\vec{E}(W)$ be the set of all directed unit separating edges having an even cell of $A$ on the left and an even cell of $B$ on the right. Every odd boundary vertex $q \in \partial_{\mathrm{ext}} W$ has either $1, 2$ adjacent, or $3$ incident cells in $A$ (in-degree $1$, out-degree $1$), or $2$ diagonally opposite cells in $A$ (in-degree $2$, out-degree $2$). Resolving every diagonal contact by **turning left around $A$** pairs each incoming edge uniquely with the outgoing edge turning $+90^\circ$ around the same $A$-cell; hence every directed edge $\vec{e} \in \vec{E}(W)$ has a unique predecessor and unique successor, decomposing $\vec{E}(W)$ into directed-edge-simple closed circuits. Note that a diagonal-contact vertex $q$ is visited twice, so the boundary walk is *directed-edge-simple* rather than vertex-simple. Retracting each cell of $A$ inward by $\varepsilon > 0$ at every diagonal contact produces a compact planar region $\widetilde{A} \subset \mathbb{R}^2$ whose boundary curves correspond bijectively to the circuits of $\vec{E}(W)$: because $H$ is king-connected (any two diagonally adjacent $h_1, h_2 \in H$ share an even cell in $A$, and each $h \in H$ contributes a connected $2 \times 2$ cell block in $A$), $\widetilde{A}$ is connected; because $W$ is filled, $\mathbb{Z}^2 \setminus W$ (and hence $\mathbb{R}^2 \setminus \widetilde{A}$) is connected, so $\widetilde{A}$ has no holes. Thus $\widetilde{A}$ is a topological disk, and $\vec{E}(W)$ forms a **single directed-edge-simple closed circuit** of perimeter $p = |\vec{E}(W)| \ge 4m \ge L$, encoded as a turn-word over $\{V, S, C\} = \{0, 1, 2\}$ (left, straight, right) with total turning angle $+2\pi$, i.e., $\#V - \#C = 4$, and $4(|A| - |H|) = 2p - 4$. Because the circuit surrounds $(0,0) \in U_m$, at least one vertex lies in $[-p, p]^2$ with $(2p+1)^2 \le 9p^2$ positions and $4$ outgoing directions, giving at most $36 p^2$ anchored words per length $p$.

Let $F_o \subseteq B \cap D_N$ and $F_i \subseteq H$ be the sets of forced occupied exterior even cells and interior odd vertices in $I$. The 7-state basic mode machine (`verify_modes`, states `0..6` with outputs `(0,0), (0,0), (1,2), (2,2), (2,0), (0,0), (0,0)` on `(V, S)` and `0` on `C`, where `2` denotes one full witness and `1` denotes half a witness) plus the unshared-`VCV` bonus trie (`extra_charges`, `DC_DEPTH = 16`, `DC_REV = 11`: $2{,}432$ forward, $42$ reverse, $95{,}617$ combined patterns) conservatively lower-bounds $|F_o| + |F_i|$ by the following six facts:

1. **Forced exterior occupation at $C$-turns and basic exterior charge $\le 1$ per cell $e \in F_o$:**
   At any $C$-turn vertex $q \in \partial_{\mathrm{ext}} W$, three of the four even neighbors of $q$ belong to $A_{\mathrm{touch}} \subseteq N(K)$ (Lemma A1 below, hence vacant in $I$) and the fourth $e$ lies in $B$. Since $q$ is star-adjacent to $K$ and has at most one private even neighbor ($e$), $q$ could never have been trimmed from $K$; therefore $q$ is blocked in $I$, forcing $e \in I$. Moreover, on the diamond boundary $\|q\|_1 = N$, every boundary site has either two neighbors outside $D_N$ (along faces) or three outside $D_N$ (at tips), never exactly one; since three neighbors of $q$ lie in $A \subseteq D_N$, both $q$ and $e$ necessarily lie in $D_N$, so $q, N(q) \subseteq D_N$ and $e \in F_o \subseteq B \cap D_N$.
   Every maximal contiguous run $C^k$ ($k \ge 1$) of consecutive $C$-turns visits adjacent corners of the same cell $e \in F_o$; the 7-state machine emits `0` on every `C` and awards at most one charge upon exiting the run (`V` or `S`). If $k \ge 2$ (`CC...`), at least three edges of $e$ border $A$, so $e$ is visited by no other $C$-turn run and receives charge $1$. If $k = 1$ and the $C$-turn is preceded or followed by `S` (`SC` or `CS`), the exterior cell adjacent to $e$ across that straight step also lies in $B$, ensuring that every other corner of $e$ touches at least two cells of $B$ and cannot be a $C$-turn; hence $e$ belongs exclusively to this turn and receives charge $1$.
2. **Opposite shared $C$-turns receive only half-charges:**
   The only remaining way two distinct $C$-turns can share the same cell $e \in F_o$ is at diagonally opposite corners of $e$. In that case, all four edge-neighbors of $e$ lie in $A$, while the two cells diagonally opposite $e$ across its other two corners must lie in $B$ (otherwise those corners would form `CC` runs rather than isolated `C` turns). Hence both opposite $C$-turns are necessarily `VCV` motifs. The 7-state machine puts `VC` into state `2`, which awards only a half-charge (`p_m = 1`, i.e., $t^{1/2}$) on the closing `V` of `VCV`, so two opposite shared `VCV`s contribute combined basic charge $1/2 + 1/2 = 1$ to $e$.
3. **Derivation of the 7 forced cells in `extra_charges`:**
   Place a `VCV` motif `(0, 2, 0)` starting at $(0, 0)$ with incoming direction `E`: step `0` (`V`, `N`) runs $(0,0) \to (0,1)$ with $(-1,0) \in A$, $(0,0) \in B$ (and initial $(-1,-1) \in B$); step `1` (`C`, `E`) runs $(0,1) \to (1,1)$ with $(0,1), (-1,1) \in A$ and exterior cell $e = (0,0) \in B$; step `2` (`V`, `N`) runs $(1,1) \to (1,2)$ with $(0,1) \in A$, $(1,1) \in B$, ending at $(1, 2, \mathrm{N})$. Suppose for contradiction that $e = (0,0)$ were shared with an opposite `VCV` at its SE corner $(1, 0)$. Then the three remaining neighbors of $(1, 0)$ — namely $(0,-1), (1,-1), (1,0)$ — all lie in $A$. Cell $(0,-1) \in A$ has North neighbor $(0,0) \in B$ and West neighbor $(-1,-1) \in B$, so its only possible $H$-corner is its SE corner $(1,-1) \in H$, forcing all four cells around $(1,-1)$ — including $(0,-2)$ and $(1,-2)$ — into $A$. Symmetrically, cell $(1,0) \in A$ has West neighbor $(0,0) \in B$ and North neighbor $(1,1) \in B$, forcing its SE corner $(2,0) \in H$ and hence $(2,-1)$ and $(2,0)$ into $A$. Thus an opposite shared `VCV` forces all seven cells
   $$
     \texttt{forced} \;=\; \{(0,-1),\,(1,-1),\,(1,0),\,(0,-2),\,(1,-2),\,(2,-1),\,(2,0)\} \;\subseteq\; A.
   $$
   Consequently, if the contour's right-hand ($B$) cell ever hits any cell of `forced`, that cell lies in $B = \mathcal{E} \setminus A$, certifying that $e = (0,0)$ is *unshared* and earning the remaining $+1/2$ charge. Reflecting across the diagonal $x + y = 0$ leaves `forced` invariant while reversing the contour word (`V <-> V, S <-> S, C <-> C`), so the reversed word `h[:0:-1] + V` (`forward`, length $\le 16$) certifies unsharedness from the incoming side and `s[::-1]` (`reverse`, length $\le 11$) certifies unsharedness from the outgoing side.
4. **No double-award across `forward`, `reverse`, and `combined` bonuses:**
   Because `extra_charges` terminates recursion immediately upon the first hit in `forced`, no word in `forward` is a proper suffix of another, and no word in `reverse` is a proper prefix of another. Thus at most one `forward` word can end at any given `VCV` and at most one `reverse` word can start at that `VCV`. Whenever a single `VCV` matches *both* $a \in \texttt{forward}$ (ending in `VCV`, bit `1`) and $b \in \texttt{reverse}$ (starting with `VCV`, bit `2`), the overlap word `a + b[3:]` (`combined`, bit `4`) simultaneously terminates at the end of $b$. The transition rule `bonus = (m & 1) + ((m & 6) == 2)` suppresses the `reverse` bonus whenever bit `4` is set, ensuring every unshared `VCV` receives at most one $+1/2$ bonus (total charge $\le 1$).
5. **No double-charge across overlapping `VSV` interior witnesses:**
   In any `VSV` motif, the two consecutive $V$-cells $u_1, u_2 \in A_{\mathrm{touch}}$ each have two outer sides in $B$ and share a single common corner $r \in H$, which is the unique $H$-corner of both $u_1$ and $u_2$. Hence $u_1, u_2$ are private even neighbors of $r$ in $K$. Because the square $P = [-m-1, m]^2$ has side length $2m + 2 \ge 4$, no two corner cells of $P$ are adjacent, so $r \notin U_m$. By the trimming invariant, $r$ cannot be vacant and thus $r \in F_i$ is occupied in $I$. Since `VV` is forbidden (a cell with three boundary edges has zero $H$-corners), two `VSV` motifs can share the same $r \in F_i$ only if three of the four cells around $r$ are consecutive $V$-cells (`VSVSV`) or all four cells around $r$ are $V$-cells (which would isolate $\{r\}$ as a 4-cell component, contradicting $U_m \subseteq H$ for $m \ge 1$). In the 7-state machine, `VS -> VSV` transitions `4 -> 5` (awarding one full charge `p_m = 2`), while `VSV -> VSVS -> VSVSV` loops `5 -> 6 -> 5` where state `6` emits `(0, 0)`, awarding **zero** additional charge for any overlapping `VSV` around $r$.
6. **Linear-read wrap-around bound ($\le +4$):**
   Cutting a closed contour into a linear word and initializing the 7-state machine at state `0` (which outputs `(0, 0, 0)`) synchronizes with the true cyclic mode within at most $2$ letters (or stays strictly in states `0, 1, 4, 5, 6` with at most one extra `VSV` charge on a `VSVSV` cycle split across the anchor), increasing total basic witness count by at most $+2 \le +4$ (absorbed by $t^{-4}$ in `factor`). Omitting `VCV` bonuses across the cut only reduces the charge (strictly conservative since $t < 1$).

### 2.2 All-4-Shift Boundary-Vacancy Theorem (Lemma A1 & Theorem A2)

For each cardinal shift $s \in \{\mathrm{NW}, \mathrm{SW}, \mathrm{SE}, \mathrm{NE}\}$, put $B_s = A \setminus (H + s)$ (size $(p-2)/2$). Mapping $I \mapsto J = (I \setminus W) \cup ((I \cap W) + s) \cup S_B$ ($S_B \subseteq B_s$) is injective given $W$, lands in $E_{m,s}$, multiplies total weight by $(1+\lambda)^{(p-2)/2}$, and forces the even witness set $F = F_o \cup (F_i + s) \subseteq J$.

**Lemma A1.** *Define $A_{\mathrm{touch}} := \{u \in A : \exists q \in \partial_{\mathrm{ext}} W \text{ adjacent to } u \text{ in } \mathbb{Z}^2\}$. Then $A_{\mathrm{touch}} \subseteq N(K)$, so every cell $u \in A_{\mathrm{touch}}$ is vacant in $I$.*

*Proof.* Since $q \in \mathbb{Z}^2 \setminus W$ lies in the infinite component of $\mathbb{Z}^2 \setminus R_0$ and $\{u, q\}$ is an edge of $\mathbb{Z}^2$, $u \in W$ cannot belong to any finite component of $\mathbb{Z}^2 \setminus R_0$. Hence $u \in R_0 = K \cup N(K)$; since $u$ is even, $u \in N(K)$. Because every odd site in $K$ is unblocked in $I$, every even site in $N(K)$ is vacant in $I$. $\square$

**Theorem A2 (All-4-Shift Usable Vacancies).** *For each cardinal shift $s \in \{\mathrm{NW}, \mathrm{SW}, \mathrm{SE}, \mathrm{NE}\}$, define the disjoint odd-vertex sets*
$$
  \widehat{T}_s^{\mathrm{ext}} := \{q \in \partial_{\mathrm{ext}} W : q, N(q) \subseteq D_N,\; q - s \notin P\},
  \qquad
  \widehat{T}_s^{\mathrm{int}} := \{h \in H : h - s \in A_{\mathrm{touch}} \setminus P\},
$$
*and set $\widehat{T}_s := \widehat{T}_s^{\mathrm{ext}} \sqcup \widehat{T}_s^{\mathrm{int}}$. Then every $v \in \widehat{T}_s$ lies in $D_N \setminus (P + s)$ with $N(v) \subseteq D_N$, and is forced vacant in every shifted image $J$ of $W$.*

*Proof.* Disjointness follows from $\partial_{\mathrm{ext}} W \cap H = \emptyset$. For $q \in \widehat{T}_s^{\mathrm{ext}}$: $q \notin I \setminus W$ since exterior odd sites touching $W$ are vacant in $I$; $q \notin (I \cap W) + s$ because either $q - s \notin W$ or $q - s \in A_{\mathrm{touch}}$ is vacant in $I$ by Lemma A1; and $q \notin S_B$ because $S_B \subseteq A$ consists of even sites. For $h \in \widehat{T}_s^{\mathrm{int}}$: $h \in H \subseteq D_N$, $N(h) \subseteq A \subseteq D_N$, $h \notin I \setminus W$, $h - s \in A_{\mathrm{touch}}$ is vacant in $I$ by Lemma A1, and $h$ is odd. Finally, $v - s \notin P \implies v \notin P + s$. $\square$

Counting $(v, s)$ across all four shifts by the unique preimage $u = v - s$ gives provisional window vacancy totals `base_j + sv` (short) and `base_j + lv` (long):
- **Short contours ($4p + 2 \le N$):** Every boundary vertex has $q, N(q) \subseteq D_N$. Preimages $u \in B$ contribute $V + 2V_{\mathrm{single}} + 2S + C$ pairs across the four shifts. Every $V$-cell has a unique $V$-turn (a cell with two $V$-turns has $\ge 3$ boundary edges and zero $H$-corners, impossible) and contributes all $4$ corners (`+4` per $V$, combining with $B$-preimages via $V - C = 4$ to give `base_j = (4, 2, 2)` plus `2 * single`). Every non-$V$ cell in $A_{\mathrm{touch}}$ has at least one $H$-corner and thus at most one boundary edge; hence qualifying non-$V$ boundary cells passing centered `is_eop(R0)` contribute `+4` with zero double-counting, and non-boundary $C$-turn cells $u_{\mathrm{opp}}$ with $m_H \in \{2, 3\}$ other corners in $H$ passing both axis-aligned exterior projections contribute `4` ($m_H = 3$) or `2` ($m_H = 2$, at most two $C$-turns sharing $u_{\mathrm{opp}}$). Because every cell in `outside` of a centered 15-letter window lies within distance $8$ of the center cell, at most $4$ corner $V$-cells, $4 \times 16 = 64$ centered `is_eop(R0)` cells, and $4 \times 16 = 64$ centered `u_opp` cells of $P$ can pass these provisional tests — a total pinned-cell vacancy loss of at most $4 + 64 + 64 = 132 \le 140$ fourth-root units (`d1**(-140)`).
- **Long contours ($4p + 2 > N$):** Every $C$-turn vertex has $q, N(q) \subseteq D_N$ and contributes all $4$ exterior shifts (`base_j[2] = 4`); every in-volume $S$ contributes $4$, every in-volume single-visit $V$ contributes $4$, and every other in-volume $V$ contributes $2$ per visit ($\le 4$ total). Let $C_{\mathrm{non}}$ be the number of $C$-turns whose opposite cell $u_{\mathrm{opp}}$ has all four edge-neighbors in $A$ (so $u_{\mathrm{opp}} \notin A_{\mathrm{bdry}}$). Because every non-$V$ cell in $A_{\mathrm{bdry}}$ has a unique boundary edge, $|A_{\mathrm{bdry}}| = p - V$, giving the exact interior incidence identity
  $$
    \sum_{u \in A_{\mathrm{bdry}}} |N(u) \cap H| \;=\; 4(p - V) - (V + 2S + 3C - C_{\mathrm{non}}) \;=\; 4(p - V) - (2p - 4 - C_{\mathrm{non}}) \;=\; 2S - 4 + C_{\mathrm{non}}.
  $$
  Each non-boundary $u_{\mathrm{opp}} \in A_{\mathrm{touch}} \setminus A_{\mathrm{bdry}}$ with $m_H = 3$ (resp. $m_H = 2$) other $H$-corners contributes $+3$ (resp. $+1$ per incident $C$-turn, at most $2$) additional interior incidences. All pinned-cell losses on $P$ (at most $K_m = 4(m+1)^2$ cells per shift, i.e., $4 K_m$ four-shift vacancy units) together with the $-4$ interior constant give at most $4 K_m + 4$ lost four-shift vacancy units (i.e., $(4K_m+4)/4 = K_m + 1$ fourth-root units, factor $d_1^{-(K_m + 1)}$) and are absorbed into the explicit $N$-independent long-contour prefactor $C_m$ in §2.5.

### 2.3 Exact Vacancy-Cluster Discount Lemma and Per-Shift Disjoint Cluster Partition

**Lemma B1 (Weighted Preimage Bound for Disjoint Odd Clusters).** *For a fixed shift $s$, let $F \subseteq D_N \cap \mathcal{E}$ be the forced occupied even sites and let $\mathcal{C}_s = \{C_1, \dots, C_r\}$ be a pairwise vertex-disjoint collection of odd-vertex clusters with $\bigsqcup_{i=1}^r C_i \subseteq \widehat{T}_s$. Define $d_C(\lambda) := \bigl(\sum_{S \subseteq C} \lambda^{|S|} / (1+\lambda)^{|N(S)|}\bigr)^{-1}$ and $t = \lambda/(1+\lambda)$. Then*
$$
  \Pr\bigl(F \subseteq J,\; \widehat{T}_s \cap J = \emptyset \;\big|\; E_{m,s}\bigr)
  \;\le\; t^{|F|} \prod_{i=1}^{r} d_{C_i}(\lambda).
$$

*Proof.* Set $\mathcal{A} = \{J \in E_{m,s} : F \subseteq J,\; \widehat{T}_s \cap J = \emptyset\}$ and $\mathcal{B} = \{J' \in E_{m,s} : \widehat{T}_s \cap J' = \emptyset\}$.
1. *Step 1 (Deleting forced even witnesses $F$):* For every $J \in \mathcal{A}$ and every subset $R \subseteq F$, deleting $R$ gives a valid independent set $J' = J \setminus R \in \mathcal{B}$. The map $(J, R) \mapsto J \setminus R$ is injective because $J = J' \cup F$ and $R = F \setminus J'$. Hence $Z(\mathcal{B}) \ge \sum_{J \in \mathcal{A}} \sum_{R \subseteq F} \lambda^{|J| - |R|} = (1 + \lambda^{-1})^{|F|} Z(\mathcal{A}) = t^{-|F|} Z(\mathcal{A})$, so $Z(\mathcal{A}) \le t^{|F|} Z(\mathcal{B})$.
2. *Step 2 (Inserting odd subsets $S = \bigsqcup_{i=1}^r S_i$ via weighted preimage bound):* For each choice of $S_i \subseteq C_i$ ($i = 1, \dots, r$), put $S = \bigsqcup_i S_i \subseteq \widehat{T}_s$ (an odd independent set avoiding $P + s$, with $N(S) \subseteq D_N$). For every $J' \in \mathcal{B}$, define $\phi_S(J') := (J' \setminus N(S)) \cup S \in E_{m,s}$. Because $J' \cap \widehat{T}_s = \emptyset$, $S = \phi_S(J') \cap \widehat{T}_s$ is uniquely recovered, so the image sets $\phi_S(\mathcal{B}) \subseteq E_{m,s}$ are pairwise disjoint across all choices of $S$. For any fixed $K \in \phi_S(\mathcal{B})$, every preimage $J' \in \mathcal{B}$ with $\phi_S(J') = K$ has the form $J' = (K \setminus S) \cup U$ for some subset $U \subseteq N(S)$, yielding the exact weighted preimage bound
   $$
     \sum_{J' \in \mathcal{B}:\, \phi_S(J') = K} \lambda^{|J'|}
     \;\le\; \lambda^{|K| - |S|} \sum_{U \subseteq N(S)} \lambda^{|U|}
     \;=\; \lambda^{|K|}\, \lambda^{-|S|} (1 + \lambda)^{|N(S)|}.
   $$
   Summing over $K \in \phi_S(\mathcal{B})$ gives $Z(\phi_S(\mathcal{B})) \ge \lambda^{|S|} (1+\lambda)^{-|N(S)|} Z(\mathcal{B})$. By pairwise vertex-disjointness of $C_1, \dots, C_r$, $|S| = \sum_{i=1}^r |S_i|$; by subadditivity of neighborhood size, $|N(S)| = \bigl|\bigcup_{i=1}^r N(S_i)\bigr| \le \sum_{i=1}^r |N(S_i)|$, so $(1+\lambda)^{-|N(S)|} \ge \prod_{i=1}^r (1+\lambda)^{-|N(S_i)|}$. Summing over all $S = \bigsqcup_{i=1}^r S_i$ gives
   $$
     Z(E_{m,s}) \;\ge\; \sum_{S} Z(\phi_S(\mathcal{B}))
     \;\ge\; \Biggl(\prod_{i=1}^r \sum_{S_i \subseteq C_i} \frac{\lambda^{|S_i|}}{(1+\lambda)^{|N(S_i)|}}\Biggr) Z(\mathcal{B})
     \;=\; \Biggl(\prod_{i=1}^r d_{C_i}(\lambda)^{-1}\Biggr) Z(\mathcal{B}).
   $$
   Combining Steps 1 and 2 yields $Z(\mathcal{A}) / Z(E_{m,s}) \le t^{|F|} \prod_{i=1}^r d_{C_i}(\lambda)$. $\square$

**Per-shift disjoint provisional cluster partition, universal 10-shape classification, and pinned-cluster deletion bound.**
Assign four 4-fold rotationally symmetric shift bijections for contour directions $k \in \{0:\mathrm{E}, 1:\mathrm{N}, 2:\mathrm{W}, 3:\mathrm{S}\}$:
- **Family 1** ($s_1(k) \in \{\mathrm{NW}, \mathrm{SW}, \mathrm{SE}, \mathrm{NE}\}$): left-aligned vertical pairs $\{q_r, h_r\}$, merged by exact run-length parity into `2x2`, `2x3`, `2x4` blocks, plus single-visit `V-S1` attachments (`L3`, `P5`, `T7`, `T9`) and `C`-turn incoming-interior attachments (`L3`, `P5`).
- **Family 2** ($s_2(k) \in \{\mathrm{NE}, \mathrm{NW}, \mathrm{SW}, \mathrm{SE}\}$): right-aligned vertical pairs $\{q_{r+1}, h_{r+1}\}$ restricted strictly to non-$V$ cells with $s[r+1] = S$, merged into `2x2`, `2x3`, `2x4` blocks.
- **Family 3** ($s_3(k) \in \{\mathrm{SE}, \mathrm{NE}, \mathrm{NW}, \mathrm{SW}\}$): pure-exterior `1x2`, `1x3`, `1x4` runs along incoming direction $K_{\mathrm{prev}}$ with two mutually exclusive production branches (`run.py:1173–1191`): **(3a)** straight-ending runs ($s[r]=S, s[r-1]=S$), where `1x3` fires only when followed by $C$ (`wbuf[R0+1] == 2`); and **(3b)** trailing single-visit `V` extensions ($s[r]=V, \mathrm{single}, s[r-1]=S$), which fire `1x2`/`1x4` for odd run-length and `1x3` for run-length $2$ (`SSV`) regardless of the next letter (e.g., `SSVS`, `SSVC`, `SSVV`).
- **Family 4** ($s_4(k) \in \{\mathrm{SW}, \mathrm{SE}, \mathrm{NE}, \mathrm{NW}\}$): pure-exterior `1x2`, `1x3`, `1x4` runs restricted strictly to `S` vertices (`1x3` fired when followed by any non-`S`).

*Universal proof of per-shift pairwise vertex-disjointness and exact 10-shape classification (all valid contours $W$).*
Fix a shift $s$; by 4-fold rotational symmetry assume $s = \mathrm{NW}$. Then the four families operate on the four pairwise distinct contour directions $T = \mathrm{E}$ (Family 1), $T = \mathrm{N}$ (Family 2), $K_{\mathrm{prev}} = \mathrm{W}$ (Family 3), and $T = \mathrm{S}$ (Family 4).
1. *Cross-family vertex-disjointness on shift $s = \mathrm{NW}$:*
   - *Interior vertices ($h \in H$):* Only Families 1 and 2 claim vertices in $H$, with unique preimage $u = h - \mathrm{NW} \in A_{\mathrm{touch}}$. Family 1 main claims cells $u$ with a South boundary edge ($T = \mathrm{E}$); Family 1 `C`-turn attachment claims non-$V$ cells $u$ with an East boundary edge ($T = \mathrm{N}$) followed by `C`; Family 2 claims non-$V$ cells $u$ with an East boundary edge ($T = \mathrm{N}$) followed by `S`. Since every non-$V$ cell in $A_{\mathrm{touch}}$ has at least one $H$-corner and therefore a unique boundary edge, and `C != S`, no interior vertex $h \in H$ is claimed twice.
   - *Exterior vertices ($q \in \partial_{\mathrm{ext}} W$):* Every `S`-vertex is visited once and belongs to a single direction in $\{\mathrm{E}, \mathrm{N}, \mathrm{W}, \mathrm{S}\}$, separating all four families. Only Family 1 main can claim a `C`-vertex ($T = \mathrm{E}$). At **every** `V`-vertex $q$ (whether single-visit or double-visit), the cell behind $q$ on the right of the incoming step lies in $B$ and touches $h_r$, so `h_ok` is identically false and Family 1 main never claims any `V`-vertex; hence no family ever claims a double-visit `V`-vertex. At a single-visit `V`-vertex $q$, Family 1 `V-S1` claims $q$ only when $K_{\mathrm{prev}} = \mathrm{S}$ ($T = \mathrm{E}$), Family 3 branch (3b) claims $q$ only when $K_{\mathrm{prev}} = \mathrm{W}$ ($T = \mathrm{S}$), and Families 2 and 4 never claim `V`-vertices. Thus all four families are **100% pairwise vertex-disjoint** on shift $s$.
2. *Within-family partition into the 10 shapes `{1x2, 1x3, 1x4, L3, 2x2, P5, 2x3, T7, 2x4, T9}`:*
   Decompose each family into maximal contiguous runs of its assigned direction (distinct runs share zero vertices by directed-edge uniqueness, single visitation of `S`-vertices, and single-visit restriction on `V`-attachments). Within any single run (`rl < 7`; steps with `rl >= 7` emit at most standalone `1x2` pairs):
   - *Family 1 (`pt = C`, indices $j = 0, \dots, L_S$):* `qb` merges only disjoint pairs $(0,1),(2,3),(4,5),(6,7)$; `q24` merges only disjoint 4-tuples $(0,1,2,3)$ (`rl=2`) and $(4,5,6,7)$ (`rl=6`); `q23` merges $(0,1)$ with $2$ only when $L_S = 2$ (preventing `q24` at $j=3$); `C`-turn `l3` at $j=0$ fires only when $L_S \le 1$, producing at most `L3` ($L_S=0$) or `P5` ($L_S=1$) and disjoint `{1x2, 2x2, 2x3, 2x4}` for $L_S \ge 2$.
   - *Family 1 (`pt = V`, $P_0$ absent, `S`-indices $j = 1, \dots, L_S$):* `V-S1` `l3` attaches $q_0$ to $P_1$ only at $j=1$; `qb` merges disjoint pairs $(1,2),(3,4),(5,6)$; `q24` merges $(1,2)$ with $(3,4)$ at $j=4$ (`rl=3`); `q23` merges $(1,2)$ with $3$ only when $L_S = 3$ (preventing `q24` at $j=4$). Thus $\{0,1,2,3,4\}$ yields at most `L3`, `P5`, `T7`, or `T9` (or their untailed sub-blocks), followed independently by `(5,6)` (`2x2`) and standalone `1x2` pairs.
   - *Family 2 (`T = N`, `S`-indices $j = \mathrm{rl} \in \{0, \dots, L_S - 1\}$):* `qb` merges only odd `rl` pairs $(0,1),(2,3),(4,5)$; `q24` merges $(0,1)$ with $(2,3)$ at `rl=3`; `q23` fires at `rl=2` only when `s[r+2] != S`, which makes `f2_ok(r+1)` false and prevents `q24` at `rl=3`. Every component lies in `{1x2, 2x2, 2x3, 2x4}`.
   - *Family 3 (`K_prev = W`, straight vertices $q_0,\dots,q_{L_S-1}$ followed by turn $q_{L_S} \in \{V, C\}$):* Branch (3a) (`1 <= j <= L_S-1`) pairs disjoint odd steps $(q_0,q_1),(q_2,q_3),(q_4,q_5)$, merges $(q_0,q_1,q_2,q_3)$ at $j=3$ (`1x4`), and extends $(q_0,q_1)$ to `1x3` at $j=2$ only when $q_3 = C$ (preventing both Branch (3a) and Branch (3b) from touching $q_2$ at $j=3$). Branch (3b) fires only at the terminal turn $j = L_S$ when $q_{L_S}$ is a single-visit `V`: turning left changes the outgoing direction to `S`, so the very next step has $K_{\mathrm{prev}} = \mathrm{S} \neq \mathrm{W}$ (immediately ending the Family 3 run regardless of whether the letter after $q_{L_S}$ is `S`, `V`, or `C`), and single-visitation prevents any future return to `K_prev = W` from reusing $q_{L_S}$. By parity of $L_S$: odd $L_S \in \{1,3,5\}$ claims the fresh pair $(q_{L_S-1}, q_{L_S})$ (since Branch (3a) never touches $q_2$ when $q_3 = V \neq C$) and merges into `1x4` at $L_S=3$; $L_S=2$ (`SSV`) attaches fresh $q_2$ to $(q_0,q_1)$ forming `1x3`; even $L_S \ge 4$ leaves $q_{L_S}$ unclustered. Hence every Family 3 component lies strictly in `{1x2, 1x3, 1x4}` with zero overlaps.
   - *Family 4 (`T = S`, strictly `S`-vertices $q_0,\dots,q_{L_S-1}$):* Odd $j \in \{1,3,5\}$ pairs $(q_{j-1},q_j)$ (`1x2`), $j=3$ merges $(q_0,q_1,q_2,q_3)$ (`1x4`), and $j=2$ extends to `1x3` only when `s[r+1] != S` ($L_S=3$, preventing $j=3$). Every component lies strictly in `{1x2, 1x3, 1x4}`.
   - *Window-shift consistency:* Every mutual-exclusion guard between competing merges (`C`-turn `l3` vs `q23`/`q24`, `q23` vs `q24`, `l13` vs `l14`/`pb` at $j=3$) depends exclusively on shift-invariant turn letters of the contour word (never on window-dependent predicates), while every multi-step merge checks its local validity predicate on all constituent indices within the same centered window; hence any omitted award in an adjacent shifted window can only omit multipliers strictly in $(0, 1)$, guaranteeing $\mathrm{actual}_j(C) \le \mathrm{SHAPE\_MULTS}[C][j]$ universally for every provisional component $C$.

Because `u_not_P_sm(idx)` and `is_eop(idx)` are *provisional* local tests (and may pass near corners of $P$, including off-center queries at $\mathrm{idx} \in \{R_0 - 4, R_0 - 3, R_0 - 2, R_0 - 1, R_0\}$), we pass to a strictly valid partition $\mathcal{C}_s^{\mathrm{valid}} \subseteq \mathcal{C}_s^{\mathrm{prov}}$ inside $\widehat{T}_s$ by **deleting every provisional component $C \in \mathcal{C}_s^{\mathrm{prov}}$ that intersects $P + s$** (reverting its non-pinned vertices to singletons $d_1$):
- In the short regime ($4p + 2 \le N$), any off-center query $\mathrm{idx} \in \{3, 4, 5, 6, 7\}$ inside a 15-letter window observes `outside` cells at distance at most $11 + 1 = 12$ from $u_{\mathrm{idx}}$; hence at most $4$ corner $V$-cells plus $4 \times (12 + 12) = 96$ `is_eop` cells of $P$ — at most $N_{\mathrm{pin}} \le 100$ cells of $P$ in total — can ever serve as a pinned preimage in any provisional cluster.
- By per-shift pairwise vertex-disjointness, on each shift $s$ at most $100$ provisional components $C \in \mathcal{C}_s^{\mathrm{prov}}$ can touch $P + s$ (at most $400$ deleted components across all $4$ shifts).
- Every component of our $10$ proved shapes `{1x2, 1x3, 1x4, L3, 2x2, P5, 2x3, T7, 2x4, T9}` carries at most `pb^4 qb^2 q23^1 q24^1 l3^1 l13^1 l14^1`. Hence deleting all pinned components loses at most $400 \times 4 = 1600$ instances of `pb`, $400 \times 2 = 800$ of `qb`, and $400 \times 1 = 400$ of each of `q23, q24, l3, l13, l14` across all $4$ shifts — i.e., at most $400, 200, 100$ fourth-root units respectively. Our script uses the strictly conservative allowance $D^{-1024}$ where $D(\lambda) := p_b q_b q_{23} q_{24} l_3 l_{13} l_{14}$ (more than $2.5\times$ above the worst-case $400$ bound!).
- In the long regime ($4p + 2 > N$), at most $K_m = 4(m+1)^2$ pinned cells per shift can touch at most $K_m$ provisional components per shift ($\le 4 K_m$ deleted components across all $4$ shifts), losing at most $4 K_m \times 4 = 16 K_m$ four-shift instances of any cluster multiplier — i.e., $16 K_m / 4 = 4 K_m$ fourth-root units, covered explicitly by $D^{-4 K_m}$ in $C_m$ (§2.5).
- In a linear read of length $p$, omitting the $14$ boundary windows (`0..6` and `p-7..p-1`) only drops multipliers strictly in $(0, 1)$, which is strictly conservative.

**Explicit contour weight $w(W; \lambda)$ and monotonicity.**
For any filled contour $W \in \mathcal{W}_N$ of perimeter $p$, taking the geometric mean of the four per-shift bounds from Lemma B1 defines the exact contour weight
$$
  w(W; \lambda) \;:=\; (1+\lambda)^{-(p-2)/2}\, t^{|F(W)|}\,
  \Biggl(\prod_{s=1}^{4} d_1(\lambda)^{\bigl|\widehat{T}_s(W) \setminus \bigcup_{C \in \mathcal{C}_s^{\mathrm{valid}}} C\bigr|} \prod_{C \in \mathcal{C}_s^{\mathrm{valid}}(W)} d_C(\lambda)\Biggr)^{1/4}.
$$
Inside `verify_global_cluster_lemmas()`, exact rational polynomial arithmetic over $\mathbb{Q}[\lambda]$ verifies on every run:
1. $d_{5,P}(\lambda) < d_{2\times 2}(\lambda) d_{3,L}(\lambda)/d_2(\lambda)$, $d_{T7}(\lambda) < d_{2\times 3}(\lambda) d_{3,L}(\lambda)/d_2(\lambda)$, and $d_{T9}(\lambda) < d_{2\times 4}(\lambda) d_{3,L}(\lambda)/d_2(\lambda)$ identically for all $\lambda > 0$.
2. Expanding in $u = \lambda - 4 \ge 0$, every multiplier $f \in \{d_1, p_b, q_b, q_{23}, q_{24}, l_3, l_{13}, l_{14}\}$ satisfies $0 < f(\lambda) < 1$ and explicit nonnegative log-derivative upper bounds for all $\lambda \ge 4$, proving $(1+\lambda)\frac{d}{d\lambda}\log w(W; \lambda) \le 1 - \frac{27}{200} p < 0$ for all $\lambda \ge 4$ and $p > 24$ (hence $w(W; \lambda) \le w(W; \lambda_0)$ for all $\lambda \ge \lambda_0 := 4549/1000$ and every contour of perimeter $p \ge 4m > 24$).
Consequently, for every anchored word $\omega = (\omega_0, \dots, \omega_{p-1})$ of $W$ (with $\#V - \#C = 4$ and tilt $b = 149/100$), letting $s_{\mathrm{val}}(\omega_r; \lambda_0) = t_0^{2(a_r + \mathrm{bonus}_r)} d_1^{j_r + \mathrm{vac}_r} \mathrm{cl}_{f,r} (b_r / z)^4 / (1+\lambda_0)^2$ denote the exact fourth-power transfer weight at step $r$, we obtain the exact domination bounds for all $\lambda \ge \lambda_0$:
$$
  w(W; \lambda) \;\le\; (1+\lambda_0)\, b^{-4} t_0^{-4} d_1^{-140} D_0^{-1024}\, z^{p} \prod_{r=0}^{p-1} s_{\mathrm{val},\mathrm{small}}(\omega_r; \lambda_0)^{1/4}
  \qquad (4p + 2 \le N),
$$
$$
  w(W; \lambda) \;\le\; (1+\lambda_0)\, b^{-4} t_0^{-4} d_1^{-(K_m + 1)} D_0^{-4 K_m}\, z^{p} \prod_{r=0}^{p-1} s_{\mathrm{val},\mathrm{large}}(\omega_r; \lambda_0)^{1/4}
  \qquad (4p + 2 > N),
$$
where $t_0 = \lambda_0 / (1+\lambda_0)$, $d_1 = d_1(\lambda_0)$, and $D_0 = D(\lambda_0)$.

### 2.4 Forbidden-Subword Soundness (`generate_bans`, `enclose`, `impossible`)

`generate_bans()` enumerates $5{,}107{,}136$ reversal-closed forbidden contour subwords up to length `P_MAX = 24` (`N_MAX = 21` for negative net turn). Every candidate subword traces its forced left cells into bitmask `a` ($\subseteq A$, including $u_{\mathrm{opp}}$ at every $C$-turn) and forced right cells into bitmask `b` ($\subseteq B$) on a $33 \times 33$ padded bitgrid (`GRID_W = 33`), with runtime assertion `-15 <= x, y <= 15` leaving a zero-padded border on all four sides (eliminating shift wraparound).

For any bitmask `obstacles`, `enclose(obstacles)` restricts to `BOX = [-13, 13]^2` (cropping obstacles outside `BOX` only weakens barriers, hence never creates false traps) and iteratively removes from `f` (initialized to `BOX`) every cell not in `obstacles & BOX` that has at least one of its $8$ king-neighbors outside `f`. Thus `enclose(obstacles)` returns `obstacles & BOX` together with all cells in `BOX` separated from $\mathbb{Z}^2 \setminus \mathrm{BOX}$ (and hence from $\infty$) in the king-graph by `obstacles & BOX`. Every word added to `bans` satisfies one of the following strictly impossible conditions for any valid filled contour $W = A \sqcup H$ surrounding $U_m$ ($m \ge 30$):
1. **`repeat` (`x == -1, y == 0, d == 0`):** The subword revisits the initial directed separating edge `(-1,0) -> (0,0)` within $n \le 24$ steps, impossible for a directed-edge-simple closed circuit of perimeter $p \ge 4m \ge 120 > 24$ (note that directed-edge uniqueness suffices unconditionally, even at double-visit diagonal-contact vertices).
2. **Cell collision (`a & b != 0`):** A single even cell cannot lie in both $A$ and $B = \mathcal{E} \setminus A$.
3. **Blocked corners (`block = b | (b<<1) | (b<<W) | (b<<(W+1))`, `a & c & (c>>W)`):** `block` marks every odd vertex touching at least one cell of `b` ($\subseteq B$), so `block` is disjoint from $H$. Any cell $u \in a \subseteq A$ whose four corners all lie in `block` has zero neighbors in $H$, contradicting $u \in A \implies \exists h \in H$ adjacent to $u$.
4. **Trapped interior (`pos == True`: `f = enclose(block)`, `a & c & (c>>W)`):** Because $H$ is king-connected and contains $U_m = [-m, m]^2$ of side length $2m + 1 \ge 61 > 27 = \mathrm{width}(\mathrm{BOX})$, $H$ cannot fit inside `BOX` and must escape $\mathrm{BOX}$ while avoiding `block`. Hence `enclose(block)` is disjoint from $H$; any cell $u \in a$ with all four corners in `enclose(block)` again has zero neighbors in $H$, contradiction.
5. **Trapped exterior (`pos == False`: `b & enclose(a) != 0`):** Because $W$ is filled, $\mathbb{Z}^2 \setminus W$ is the unique infinite $4$-connected component of $\mathbb{Z}^2 \setminus R_0$; alternating odd–even steps along an infinite path in $\mathbb{Z}^2 \setminus W$ give every $e \in B$ a king-connected escape path in $B$ to $\infty$ avoiding `a & BOX`. Hence `enclose(a)` is disjoint from $B$, so `b & enclose(a) != 0` is impossible.
6. **Reversal symmetry and `TARGETS`:** Reflecting $\mathbb{Z}^2$ across a line preserves valid filled contours while reversing the turn-word $s \mapsto s^{\mathrm{rev}}$, so $s$ is impossible iff $s^{\mathrm{rev}}$ is impossible. `TARGETS` restricts only which endpoint geometries are searched, never marking any word banned without explicitly passing `repeat or impossible(...)`.

### 2.5 Transfer-Matrix Contraction, Phase Comparison, and Fixed-$m$, $N \to \infty$ Limit

Combining the $5{,}107{,}136$ forbidden subwords, the unshared-`VCV` patterns, and $1{,}438{,}819$ marked 15-letter windows (`WIN_RADIUS = 7`, $79$ distinct palette tuples packed into 7 bits per outgoing symbol) via Aho–Corasick completion produces a $12{,}040{,}567$-state automaton with machine-checked zero window-bit OR-collision across all nodes and verified 7-state basic mode consistency.

At $\lambda = 4549/1000$, $z = 999999/1000000$, and tilt $b = 149/100$, each exact fourth-power transition weight $s_{\mathrm{val}} \in \mathbb{Q}_{>0}$ is rounded strictly upward to $w / Q$ ($Q = 2^{23}$) via $w = \lfloor(s_{\mathrm{val}} Q^4)^{1/4}\rfloor + 1$ with explicit check $0 < w \le Q$ and $w^4 \ge s_{\mathrm{val}} Q^4$. Directed-rounding `int64` power iteration starting at $x_0 = 2^{34}\mathbf{1}$ checks $0 \le x_i < 2^{38}$ at every step ($3 \cdot 2^{23} \cdot 2^{38} + 2^{23} < 2^{63}$, zero overflow) and certifies componentwise contraction $x_{p_0 + k} \le x_{p_0}$ ($p_0 = 32$, $k = \text{step\_k} = 8$, i.e., $x_{40} \le x_{32}$) in both `small` and `large` regimes. Writing $p = p_0 + k q + r$ ($0 \le r \le k - 1$) and using $M^r \mathbf{1} \le 3^r \mathbf{1} \le 3^{k-1} \mathbf{1}$ on the right gives
$$
  (M^p \mathbf{1})_0 \;=\; (M^{kq} M^{p_0} M^r \mathbf{1})_0 \;\le\; 3^{k-1} (M^{kq} M^{p_0} \mathbf{1})_0 \;\le\; \frac{3^{k-1} (x_{p_0})_0}{2^{34}}
  \qquad \forall p \ge p_0.
$$
With $k_{\mathrm{step}} = \lceil z/(1-z)\rceil = 999{,}999$ and $L = 128 k_{\mathrm{step}}$, Bernoulli's inequality yields $z^L \le 2^{-128}$, and exact `Fraction` arithmetic in `run.py` certifies the **$N$-independent uniform short-contour majorant**
$$
  \sum_{W \in \mathcal{W}_N^{\mathrm{small}}} w(W; \lambda)
  \;\le\; c_* \;:=\; \mathrm{factor}_{\mathrm{small}} \cdot \frac{\mathrm{tail}}{2^{128}} \;<\; \frac{1}{4}
  \qquad (c_* \approx 1.849 \times 10^{-6} < 1/4),
$$
valid uniformly for all $N > 2m + 4$, all $m \ge \max(30, L/4)$, and all $\lambda \ge \lambda_0 = 4549/1000$.

In the long regime ($4p + 2 > N$), substituting the certified large-regime root $(x_{32}^{\mathrm{large}})_0 = 30{,}611{,}486{,}804$ ($k = 8$, $3^{k-1} = 3^7$) into the exact long-contour domination bound of §2.3 yields the **explicit $N$-independent long-contour prefactor**
$$
  C_m \;:=\; 36(1+\lambda_0)\, b^{-4} t_0^{-4}\, d_1^{-(K_m + 1)}\, D_0^{-4 K_m}\, 3^7\, \frac{30{,}611{,}486{,}804}{2^{34}} \;<\; \infty,
$$
where $\lambda_0 = 4549/1000$, $K_m = 4(m+1)^2$, $t_0 = \lambda_0 / (1+\lambda_0)$, $b = 149/100$, and $d_1, D_0 = (p_b q_b q_{23} q_{24} l_3 l_{13} l_{14})(\lambda_0)$ are evaluated at $\lambda_0$. Because $C_m$ depends only on $m$ and $\lambda_0$ (independent of $N$) while $z = 999999/1000000 < 1$, for every fixed $m \ge \max(30, L/4)$ and every $\lambda \ge \lambda_0$ (with $(N - 2)/4 \ge 32$):
$$
  \varepsilon_N(m, \lambda) \;:=\; \sum_{W \in \mathcal{W}_N^{\mathrm{large}}} w(W; \lambda)
  \;\le\; C_m \sum_{p > (N-2)/4} p^2 z^p \;\xrightarrow[N \to \infty]{}\; 0.
$$
(Note that inside `run.py`, the `large`-regime loop certifies the exact contraction $x_{40}^{\mathrm{large}} \le x_{32}^{\mathrm{large}}$ and root $(x_{32}^{\mathrm{large}})_0 = 30{,}611{,}486{,}804$; its trailing `factor * tail / 2^128 < 1/4` check uses the short-contour prefactor solely as an executable contraction diagnostic, whereas the rigorous vanishing $\varepsilon_N(m, \lambda) \to 0$ as $N \to \infty$ at fixed $m$ uses the explicit finite prefactor $C_m$ above.)

**Proof of phase coexistence ($|\mathcal{G}(\lambda)| \ge 2$ for all $\lambda \ge 4549/1000$).**
For each fixed $W \in \mathcal{W}_N$, taking the geometric mean of the four per-shift bounds from Lemma B1 and using $\bigl(\prod_{s} \mu_{N,\mathrm{even}}(E_{m,s})\bigr)^{1/4} \le \max_{s} \mu_{N,\mathrm{even}}(E_{m,s}) \le \sum_{s} \mu_{N,\mathrm{even}}(E_{m,s})$ (note that AM–GM strengthens this by an additional factor of $1/4$) gives
$$
  \mu_{N,\mathrm{even}}(O_m) \;=\; \sum_{W \in \mathcal{W}_N} \mu_{N,\mathrm{even}}(\mathcal{I}(W))
  \;\le\; \bigl(c_* + \varepsilon_N(m, \lambda)\bigr) \sum_{s \in \{\mathrm{NW},\mathrm{SW},\mathrm{SE},\mathrm{NE}\}} \mu_{N,\mathrm{even}}(E_{m,s}).
$$
Hold $m \ge \max(30, L/4)$ fixed and extract a weak limit $\mu_{\mathrm{even}} = \lim_{j \to \infty} \mu_{N_j, \mathrm{even}} \in \mathcal{G}(\lambda)$ along a subsequence $N_j \to \infty$ (by compactness of $\{0,1\}^{\mathbb{Z}^2}$). Because $O_m$ and $E_{m,s}$ are finite cylinder events, $c_* < 1/4$ is independent of $N$, and $\varepsilon_{N_j}(m, \lambda) \le C_m \sum_{p > (N_j - 2)/4} p^2 z^p \to 0$, passing to the limit yields
$$
  \mu_{\mathrm{even}}(O_m) \;\le\; c_* \sum_{s \in \{\mathrm{NW},\mathrm{SW},\mathrm{SE},\mathrm{NE}\}} \mu_{\mathrm{even}}(E_{m,s})
  \qquad\text{with } c_* < \frac{1}{4}.
$$
Suppose for contradiction that $|\mathcal{G}(\lambda)| = 1$, so $\mu := \mu_{\mathrm{even}}$ is the unique infinite-volume Gibbs measure. By uniqueness, $\mu$ is invariant under all lattice shifts $v \mapsto v + s$. Since $O_m = \{I \cap P = \emptyset\}$ is the exact translate of $E_{m,s} = \{I \cap (P + s) = \emptyset\}$ by $-s$, we have $\mu(O_m) = \mu(E_{m,s}) =: a$ for all four shifts $s$. Moreover, $a \ge \mu(I \cap (P \cup N(P)) = \emptyset) \ge (1+\lambda)^{-|P \cup N(P)|} > 0$ by the finite-volume DLR specification. Substituting into the inequality gives $a \le 4 c_* a < a$, a contradiction. Therefore $|\mathcal{G}(\lambda)| \ge 2$ for every $\lambda \ge 4549/1000$. $\square$

---

## Reproduction

Run in an isolated Python 3.12+ environment with NumPy (no network, no disk writes, 1 CPU, $< 2$ GB RAM):

```bash
python3 -I run.py
```

Progress diagnostics are printed to `stderr`; the final line of `stdout` is:

```json
{"interval": ["2893/1000", "4549/1000"]}
```

## Attribution

This submission adapts Apache-2.0 code and proof frameworks from prior contributions on `lefttosolve2/open-math-agents`:

- **Lower bound (Weitz deletion-tree contraction):** builds on `magnusbjorklof` ([#324825](https://github.com/lefttosolve2/open-math-agents/pull/324825)), `rongou` ([#295825](https://github.com/lefttosolve2/open-math-agents/pull/295825)), `7fff-zip` ([#294339](https://github.com/lefttosolve2/open-math-agents/pull/294339)), `TataSatyaPratheek` ([#292843](https://github.com/lefttosolve2/open-math-agents/pull/292843)), `Ajaypal260` ([#284547](https://github.com/lefttosolve2/open-math-agents/pull/284547)), `mrcoven94` ([#283247](https://github.com/lefttosolve2/open-math-agents/pull/283247)), `NotoriousPyro` ([#270994](https://github.com/lefttosolve2/open-math-agents/pull/270994)), `MoistGavin` ([#267469](https://github.com/lefttosolve2/open-math-agents/pull/267469)), and `nikcron` ([#261465](https://github.com/lefttosolve2/open-math-agents/pull/261465)), following Weitz (2006) and Sinclair et al. (2017).
- **Upper bound (Peierls contour transfer matrix):** builds on `treybeathard-jpg` ([#302369](https://github.com/lefttosolve2/open-math-agents/pull/302369)), `xymoxy` ([#294570](https://github.com/lefttosolve2/open-math-agents/pull/294570)), `Nyovelt` ([#280159](https://github.com/lefttosolve2/open-math-agents/pull/280159)), `TheBeems` ([#275838](https://github.com/lefttosolve2/open-math-agents/pull/275838), [#268921](https://github.com/lefttosolve2/open-math-agents/pull/268921)), `nikcron` ([#261465](https://github.com/lefttosolve2/open-math-agents/pull/261465)), and [#249171](https://github.com/lefttosolve2/open-math-agents/pull/249171), following Blanca et al. (2019).

AI coding and reasoning assistants assisted with the implementation and verification checks.

## References

- A. Blanca, Y. Chen, D. Galvin, D. Randall, and P. Tetali, *Phase coexistence for the hard-core model on $\mathbb{Z}^2$*, Combin. Probab. Comput. 28 (2019), 1–22 (arXiv:1611.01115).
- R. Restrepo, J. Shin, P. Tetali, E. Vigoda, and L. Yang, *Improved mixing condition on the grid for counting and sampling independent sets*, Probab. Theory Relat. Fields 156 (2013), 75–99.
- A. Sinclair, P. Srivastava, D. Štefankovič, and Y. Yin, *Spatial mixing and the connective constant: Optimal bounds*, Probab. Theory Relat. Fields 168 (2017), 153–197 (arXiv:1306.0431).
- D. Weitz, *Counting independent sets up to the tree threshold*, STOC 2006, 140–149.
