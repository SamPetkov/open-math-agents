# Rational bounds for the monomer-dimer entropy of the honeycomb lattice

With unit monomer and dimer activities, the entropy per vertex satisfies

$$
0.58170036637941671552 < h_{\rm hc} < 0.58170036637974006856.
$$

This interval improves both endpoints of the published benchmark on the [problem page](https://lefttosolve.com/physics/p/honeycomb-lattice-monomer-dimer-entropy). The calculation uses a finite suffix table to determine which earlier sites can still block a path. It gives an independent moment-based check. [PR 276190](https://github.com/lefttosolve2/open-math-agents/pull/276190) reports 30 moments and [PR 221510](https://github.com/lefttosolve2/open-math-agents/pull/221510) reports 34. This program recomputes all moments through index 36 without importing their code or data. The separate transfer-matrix approach in [PR 292418](https://github.com/lefttosolve2/open-math-agents/pull/292418) reports a much narrower interval. These references describe prior submissions. No claim is made to verify those submissions, to have the tightest bound or to determine the exact entropy. Run `python run.py` with assertions enabled to reproduce the rational endpoints.

## Reduction to a Stieltjes integral

Let $X$ have the matching measure of the infinite honeycomb lattice and put $Y=X^2$. The measure is the limit of the empirical matching-root measures of growing brick-wall rectangles. Indeed, the fraction of vertices within any fixed distance of the boundary tends to zero. The maximum degree is three, so the Heilmann–Lieb root bound gives $0\leq Y\leq8$. See Abért, Csikvári and Hubai, [Theorems 2.1, 2.2 and 2.7](https://arxiv.org/pdf/1405.6740#page=4). For each finite graph, evaluating its monic matching polynomial at $i$ gives the number of all matchings times $i^{|V|}$. Factoring the polynomial and taking logarithms of absolute values gives, after passing to the weak limit,

$$
h_{\rm hc}=\tfrac12\mathbb E\log(1+Y)
=\tfrac12\int_0^1 F(t)\,dt,\qquad
F(t)=\mathbb E\frac{Y}{1+tY}.
$$

## Computing all 37 moments through order 72

By Theorem 2.2 of the cited paper, $\mathbb E[Y^k]$ counts closed walks of length $2k$ from the root of the self-avoiding walk tree. This follows for the infinite lattice by locality, since such a walk reaches depth at most $k$. A tree vertex is a simple path from the lattice origin. Each child appends a vertex absent from the path. Decompose a closed tree walk into excursions, each taking one step to a child, a closed walk in its descendant tree, then one step back. With $z$ counting pairs of steps, the generating function at a vertex is

$$
A(z)=(1-z\sum_{\text{children }j} A_j(z))^{-1}.
$$

Thus coefficients up to degree $d$ need the child series only through degree $d-1$. The root has three equivalent children.

Represent the honeycomb by integer triples with coordinate sum 0 or 1. From a sum-zero site one may add any coordinate unit vector $e_i$, and from a sum-one site one may subtract any such vector. This is the brick-wall lattice. Explicitly write $a=(0,1,-1)$ and $b=(1,0,-1)$, and map a brick site $(i,j)$ with $i+j$ even to $ia+((j-i)/2)b$. Map an odd site $(i,j)$ to the image of $(i,j-1)$ plus $e_0$. The horizontal bonds from an even site then have displacements $e_0,e_2$, and the bond to $(i+1,j)$ has displacement $e_1$.

At each nonroot vertex put the tip at the origin and its predecessor at $e_0$. The remaining choices are $e_1,e_2$ unless blocked by an earlier path site. For a move to $e_i$, send each old point $v$ to $e_i-v$, then exchange coordinates 0 and $i$. This preserves the graph, sends the new tip to zero and the old tip to $e_0$. Add that old tip to the blocked set. Reflecting coordinates 1 and 2 preserves the rooted problem. The code applies that reflection when it reduces the ordered suffix lexicographically, transforming all older sites as well. Both moves are counted even when they lead to equivalent states.

The speedup is to precompute the effect of the last 9 blocked sites of the path, called the suffix. Keep these blocked sites in order and the older ones as a separate list. At a move the old tip enters the suffix, and the oldest suffix site, if displaced, becomes an ordinary older site. For each suffix $S$, the code tabulates by breadth-first search the distances $D_S(v)$ from the current origin along paths that have no element of $S$ in their interior. The search labels suffix sites but never expands from them. It suffices to search inside the radius-$N$ ball in the $\ell^1$ norm, since a single lattice edge changes that norm by at most one.

With remaining depth $d$, discard any older blocked site $v$ for which $D_S(v)>d$. Even the first attempted visit to it in a legal continuation would give a path of length at most $d$ avoiding the suffix until that visit. Moreover the subset $\{s\in S:D_S(s)\le d\}$ determines every restriction imposed by the suffix through depth $d$. Indeed any path meeting $S$ within that budget first meets this subset, and any path meeting the subset also meets $S$. The table `alias` can therefore substitute any suffix with the same subset, leaving the older blocked sites fixed. This preserves the entire truncated tree. It remains valid when recursion renormalizes the substituted state, since only continuations of depth at most $d$ are ever queried. The two bounded caches affect time and memory only.

The first 25 moments match the data [on page 15 above Table 1](https://arxiv.org/pdf/1405.6740#page=15) of the cited paper. The remaining 12 $\mathbb E[Y^k]$ for $k=25,\ldots,36$ computed by this recursion are

~~~
615166163063075042043
4626755896163950449903
34840447698193449322047
262649261822460721513743
1982075615595252625391535
14972195602554199888031817
113199531303929050964807031
856589680942964068986953919
6487055330637561645196134639
49164135054974044987546725729
372869185581924316400900503251
2829793220164322880006160682145
~~~

## Two polynomial bounds

For either weight $w(y)=y$ or $w(y)=8-y$, the program finds an integer polynomial $P$ of degree 18 and checks that $\mathbb E[w(Y)P(Y)Y^i]=0$ for $i=0,\ldots,17$. For $t>0$ put $z=-1/t$ and define

$$
B(z)=\mathbb E\left[w(Y)\frac{P(z)-P(Y)}{z-Y}\right],\qquad R_w(t)=\frac{z B(z)}{P(z)}.
$$

At every sample the program checks the denominator. The identity
$1/(1+tY)=z/(z-Y)$ and the orthogonality of $P$ give

$$
\mathbb E\frac{w(Y)}{1+tY}-R_w(t)
=\mathbb E\frac{w(Y)P(Y)^2}{(1+tY)P(z)^2}\geq0 .
$$

Indeed the difference between the expression on the right and its version with one factor $P(Y)$ replaced by $P(z)$ integrates to zero, since the divided difference of $P$ has degree at most 17 in $Y$. At zero the bound is exact by continuity. The code evaluates both polynomials after clearing the denominator of $z=-n/i$ to degree 18, which also gives the correct limit at $i=0$.

Consequently
$$
R_y(t)\le F(t)\le\frac{8-R_{8-y}(t)}{1+8t}.
$$
The second bound uses $(8-Y)/(1+tY)=8-(1+8t)Y/(1+tY)$.

## Error accounting

The composite Simpson rule with $n=262144$ equal subintervals has positive weights. At each node the program rounds the lower bound down and the upper bound up to the nearest multiple of $10^{-23}$ before summation. Differentiating the true integrand four times gives $|F^{(4)}(t)|\le 24\cdot8^5$ on $[0,1]$. Thus the Simpson error after multiplication by one half is at most $24\cdot8^5/(360n^4)$. Only the derivatives of $F$ are used. The auxiliary rational functions are evaluated solely at the nodes. The linear solves, polynomial evaluations and final integral bounds use integers and exact fractions throughout.
