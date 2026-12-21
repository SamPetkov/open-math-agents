"""Spin-2 periodic antiferromagnetic Heisenberg chain at J=1. Run with python -I run.py.

Author: Samuil Petkov.
Certifies a two-sided rational enclosure for the Haldane gap along even rings:
  Part I  (Lower bound): variance-minimized D=2312 SU(2) MPS, double-double dominant-mode
          certification (ColDD), 24-length bridge to N0=416 (K=4.761248218), and (2, 3/2)
          spacetime purity bootstrap proving delta_L > 1/577 for all even L >= 4.
  Part II (Upper bound): Spatial-Purity Correlation Transfer Theorem, exact MPS-to-ground-state
          overlap + 2x2 PSD bound, Col-ball 3-channel SU(2) 2-copy resolvent variance with exact
          periodic-ring Schatten-Holder remainder, reflection-positivity 1-line Jensen boost,
          and Pure Bijl-Feynman variational bound — completely replacing the 8-site dense SDP.

Apache-2.0 Attribution:
  Part I builds upon the verified periodic-chain architecture, first three trial tensors
  (D=111, 280, 500), 10-site integer Perron check, 6-site heat witness, and (2, 3/2) purity
  grid of PRs #300430, #296578, #281744, and #272952 (Apache-2.0) and the spacetime bootstrap
  framework of Lu (arXiv:2611.11049). See README.md for complete proofs and attribution.
"""
# Angular blocks of the periodic trial transfer. See the note for conventions.
import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
if not __debug__:
    raise RuntimeError("enable assertions")
import time
import sys
import math
import gc
import base64
import json
from math import comb, perm, isqrt
from functools import cache
from fractions import Fraction as F
import numpy as np

assert sys.float_info.radix == 2 and sys.float_info.mant_dig == 53
assert np.finfo(np.float64).eps == 2.0**-52 and sys.float_info.rounds == 1
np.seterr(over="raise", invalid="raise", divide="raise")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def tri(i, j, k):
    return abs(i - j) <= k <= i + j


@cache
def form(i, k):
    t = 2 + k - i
    assert tri(i, k, 2)
    c = {
        (a, b): sum(
            (-1) ** v * comb(t, v) * perm(a, t - v) * perm(4 - a, v) * perm(b, v) * perm(2 * k - b, t - v)
            for v in range(t + 1)
        )
        for a in range(5)
        for b in range(2 * k + 1)
    }
    d = sum(comb(4, a) * comb(2 * k, b) * v * v for (a, b), v in c.items() if a + b == t)
    return c, d


@cache
def hs(i, j, s):
    return sum(
        F(comb(i + j - s, j + q) ** 2, comb(2 * i, i + q + s) * comb(2 * j, j + q)) for q in range(-j, i - s + 1)
    )


@cache
def coeff(s, i, j, k, l):
    # coefficient acting on b_ik X_kl b_jl^T (b is not divided by sqrt(2i+1))
    a, u = form(i, k)
    b, v = form(j, l)
    c = 0
    for m in range(5):
        q = 2 - j - m
        if -l <= q <= k - s:
            c += comb(4, m) * comb(k + l - s, l + q) * a[m, k + q + s] * b[m, l + q]
    r = hs(i, j, s) / hs(k, l, s) / (u * v * (2 * i + 1) * (2 * j + 1))
    return c * abs(c) * r


def root(r, p=90):
    if r < 0:
        return -root(-r, p)
    return isqrt((r.numerator << (2 * p)) // r.denominator)


@cache
def ang(s, i, j, k, l):
    x = coeff(s, i, j, k, l)
    assert x == 0 or F(1, 10**18) <= abs(x) <= 1
    return root(x) * 2.0**-90


def dot(x, y):
    return np.einsum("ij,ij->j", x, y)


class Tensor:
    def __init__(self, d, b, bits):
        self.d = d
        self.z = b
        self.bits = bits
        self.b = {p: a * 2.0 ** (-bits) for p, a in b.items()}
        self.g = {}
        for i, n in d.items():
            t = sum(a.astype(object) @ a.T.astype(object) for (j, k), a in b.items() if j == i)
            self.g[i] = (
                np.array([1 + sum(abs(x) for x in r) * 2**38 // ((2 * i + 1) << (2 * bits)) for r in t]) * 2.0**-38
            )
        assert max(max(v) for v in self.g.values()) < 2
        assert all(
            abs(x).max() <= 2 ** (bits + 3) and np.array_equal(x.T, (-1) ** (i + j) * b[j, i])
            for (i, j), x in b.items()
        )
        assert bits == 19 and all(abs(x).max() <= 2**20 for x in b.values())
        assert len(d) <= 12 and max(d.values()) <= 107
        # Upper bounds on squared singular norms. b b^t is exact.
        self.mu = {}
        for key, x in self.b.items():
            h = x @ x.T
            u = float(np.linalg.eigvalsh(h)[-1] + 0.00002)
            G = u * np.eye(len(h)) - h
            l = np.linalg.cholesky(G)
            assert 0 < u < 32 and np.linalg.norm(l) < 50 and np.linalg.norm(G - l @ l.T) < 1e-7
            self.mu[key] = u + 0.000001
            assert F(self.mu[key]) >= F(u) + F(9, 10**7)
        self.maps = {}

    def get(self, s, e):
        if (s, e) not in self.maps:
            self.maps[s, e] = Channel(self, s, e)
        return self.maps[s, e]


class Channel:
    def __init__(self, t, s, e):
        d = t.d
        self.s, self.e, self.t = s, e, t
        self.loc = {}
        g = []
        a = 0
        for i in d:
            for j in range(i, len(d)):
                if not tri(i, j, s):
                    continue
                u, v = np.indices((d[i], d[j])).reshape(2, -1)
                if i == j:
                    f = u <= v if e == (-1) ** s else u < v
                    u, v = u[f], v[f]
                if not len(u):
                    continue
                off = (u != v) | (i != j)
                self.loc[i, j] = (slice(a, a + len(u)), u, v, off)
                a += len(u)
                g.extend(t.g[i][u] * t.g[j][v])
        self.n = a
        self.D = np.sqrt(g) + 1e-12
        keys = set(self.loc) | {(j, i) for i, j in self.loc}
        self.keys = sorted(keys)
        self.beta = (
            math.sqrt(
                sum(
                    ang(s, i, j, k, l) ** 2 * t.mu[i, k] * t.mu[j, l]
                    for i, j in keys
                    for k, l in keys
                    if (i, k) in t.b and (j, l) in t.b
                )
            )
            + 0.00001
        )
        # Certify the majorant independently of the floating-point square root.
        # coeff returns a signed square. The stored leg bounds are exact dyadics.
        exact_sum = sum(
            abs(coeff(s, i, j, k, l)) * F(t.mu[i, k]) * F(t.mu[j, l])
            for i, j in keys
            for k, l in keys
            if (i, k) in t.b and (j, l) in t.b
        )
        assert 0 < self.beta < 4 and F(self.beta) ** 2 >= exact_sum and self.n <= 65536

    def unpack(self, X):
        r = X.shape[1]
        d = self.t.d
        L = {p: np.empty((r, d[p[0]], d[p[1]])) for p in self.keys}
        for (i, j), (sl, u, v, f) in self.loc.items():
            if i == j:
                L[i, j].fill(0)
            a = X[sl] / np.where(f[:, None], math.sqrt(2.0), 1.0)
            L[i, j][:, u, v] = a.T
            L[j, i][:, v, u] = (self.e * (-1) ** (i + j - self.s)) * a.T
        return L

    def mat(self, X, fine=False):
        def split(a, z):
            if not fine:
                return a @ z
            h = np.ldexp(np.ones((len(z), 1, 1)), 25 - np.frexp(np.max(np.abs(z), axis=(1, 2)))[1][:, None, None])
            assert np.isfinite(h).all()
            y = np.rint(h * z) / h
            return (a @ y) + (a @ (z - y))

        L = self.unpack(X)
        b = self.t.b
        F = {}
        ans = np.empty_like(X)
        r = X.shape[1]
        d = self.t.d
        for (i, j), (sl, u, v, o) in self.loc.items():
            R = np.zeros((r, d[i], d[j]))
            for k in d:
                if (i, k) not in b:
                    continue
                Y = 0
                for l in d:
                    if (k, l) in L and (j, l) in b:
                        key = k, l, j
                        if key not in F:
                            F[key] = split(b[j, l], L[k, l].swapaxes(-2, -1)).swapaxes(-2, -1)
                        p = ang(self.s, i, j, k, l)
                        if p:
                            Y = Y + p * F[key]
                if type(Y) != int:
                    R += split(b[i, k], Y)
            ans[sl] = R[:, u, v].T * np.where(o[:, None], math.sqrt(2.0), 1.0)
        return ans

    def panel(self, indices):
        sel = {}
        for key, (sl, u, v, f) in self.loc.items():
            a = np.searchsorted(indices, [sl.start, sl.stop])
            if a[0] == a[1]:
                continue
            ix = indices[a[0] : a[1]] - sl.start
            sel[key] = (slice(*a), u[ix, None], v[ix, None], np.where(f[ix, None], math.sqrt(2.0), 1.0))
        b = self.t.b
        T = np.zeros((len(indices), self.n))
        for (i, j), (rows, u, v, w) in sel.items():
            for (k, l), (sl, p, q, f) in self.loc.items():
                z = T[rows, sl]
                if (i, k) in b and (j, l) in b:
                    z[:] = ang(self.s, i, j, k, l) * b[i, k][u, p] * b[j, l][v, q]
                if (i, l) in b and (j, k) in b:
                    z += self.e * (-1) ** (k + l - self.s) * ang(self.s, i, j, l, k) * b[i, l][u, q] * b[j, k][v, p] * f
                z *= w / np.where(f, math.sqrt(2.0), 1.0)
        return T


def ten():
    # Positive comparison in the signed ten-site sector after a diagonal similarity.
    def orbit(x):
        r = x
        a = np.minimum(r, 5**10 - 1 - r)
        y = np.zeros_like(x)
        for _ in range(10):
            y = y * 5 + r % 5
            r = r // 5 + 5**9 * (r % 5)
            a = np.minimum(a, np.minimum(r, 5**10 - 1 - r))
        for _ in range(10):
            a = np.minimum(a, np.minimum(y, 5**10 - 1 - y))
            y = y // 5 + 5**9 * (y % 5)
        return a

    x = np.arange(3125, dtype=np.int64)
    w = sum(x // (5**j) % 5 for j in range(5))
    u = np.concatenate([(x[w == i, None] * 3125 + x[w == 20 - i]).ravel() for i in range(21)])
    r = np.sort(u[u == orbit(u)])
    n = len(r)
    assert len(u) == 856945 and n == 22159
    cols = np.empty((n, 21), np.int64)
    a = np.zeros_like(cols)
    cols[:, 0] = np.arange(n)
    a[:, 0] = 80
    for j in range(10):
        h, k = 5**j, 5 ** ((j + 1) % 10)
        x, y = r // h % 5, r // k % 5
        a[:, 0] -= 2 * (x - 2) * (y - 2)
        for i, t, f in [(2 * j + 1, 1, (4 - x) * y), (2 * j + 2, -1, x * (4 - y))]:
            a[:, i] = f
            v = orbit(r + t * (h - k) * (f > 0))
            cols[:, i] = np.searchsorted(r, v)
            assert np.array_equal(r[cols[:, i]], v)
    assert a.min() >= 0 and max(a.sum(1)) <= 480
    # Each integer update rounds down. Only the positive vector and last test matter.
    B = 2**44
    h = np.full(n, 2**27, np.int64)
    l = np.zeros_like(h)
    for step in range(1, 501):
        assert 0 <= h.min() and h.max() < B and 0 <= l.min() and l.max() < B
        a1 = np.einsum("ij,ij->i", a, h[cols])
        a2 = np.einsum("ij,ij->i", a, l[cols])
        if step % 10 == 0 and np.all((h != 0) | (l != 0)):
            if np.all(1759 * h - 10 * a1 + ((1759 * l - 10 * a2) // B) >= 0):
                log("10-site lower bound -47.95 checked at iteration", step)
                return F(-959, 20)
        z = ((a1 % 176) * B + a2) // 176
        h = a1 // 176 + z // B
        l = z % B
    raise ArithmeticError("positive comparison failed")


def ritz(c, tol=0.83, limit=184):
    # Untrusted, fully reorthogonalized Lanczos. Only verified columns are used.
    n = c.n
    h = min(limit, n)
    X = np.empty((h + 1, n))
    H = np.zeros((h, h))
    X[0] = np.random.default_rng(7654).standard_normal(n)
    X[0] /= np.linalg.norm(X[0])
    for k in range(h):
        y = c.mat(X[k, :, None]).ravel()
        if k:
            y -= H[k, k - 1] * X[k - 1]
        H[k, k] = X[k] @ y
        y -= H[k, k] * X[k]
        V = X[: k + 1]
        for _ in range(2):
            y -= (V @ y) @ V
        g = np.linalg.norm(y)
        if (k + 1) % 8 == 0 and k >= 23 or k == h - 1 or g == 0:
            v, Z = np.linalg.eigh(H[: k + 1, : k + 1])
            r = np.abs(Z[-1]) * g
            if k == h - 1 or g == 0 or max(r[np.abs(v) > tol], default=0) < 1e-14:
                I = np.flatnonzero((r < 1e-9) & (abs(v) > tol - 0.035))
                if k == h - 1:
                    assert max(r[np.abs(v) > tol], default=0) < 1e-10
                j = I[np.argsort(-abs(v[I]))]
                return v[j], (V.T @ Z[:, j]), k + 1
        H[k, k + 1] = H[k + 1, k] = g
        X[k + 1] = y / g


# Frobenius balls for the eigenvalue count. Scale inflation covers rounding
# in the scalar radius calculation, including Frobenius norms.
def fn(x):
    return float(np.linalg.norm(x)) * 1.000001 + 1e-100


class Ball:
    def __init__(self, x, e=0.0):
        self.x = x
        self.e = float(e) * 1.000001 + 1e-100
        self.n = fn(x)
        assert x.dtype == np.float64 and x.size <= 2**27 and max(x.shape) <= 65536
        assert self.n < 1e6 and self.e < 10

    @property
    def T(self):
        return Ball(self.x.T, self.e)

    def __neg__(self):
        return Ball(-self.x, self.e)

    def __add__(self, y):
        assert self.x.shape == y.x.shape
        return Ball(self.x + y.x, self.e + y.e + 2e-16 * (self.n + y.n))

    def __sub__(self, y):
        return self + (-y)

    def __matmul__(self, y):
        k = self.x.shape[1]
        return Ball(self.x @ y.x, self.e * (y.n + y.e) + self.n * (y.e + 3e-16 * k * y.n))

    def times(self, v):
        # Exact reference scale within 1e-13 of v, acting on rows
        return Ball(self.x * v[:, None], (max(abs(v)) + 0.00001) * self.e + 2e-13 * self.n)


def positive(M, r):
    # Count negative directions by adding a positive matrix of rank <=r.
    if r:
        w, U = np.linalg.eigh(M.x)
        assert w[0] > -5
        U = Ball(3 * U[:, :r])
        M = M + U @ U.T
    margin = max(4 * M.e, 0.00001)
    N = M - Ball(margin * np.eye(len(M.x)))
    U = Ball(np.linalg.cholesky(N.x))
    E = N - U @ U.T
    assert E.n + E.e < margin, (r, margin, E.n, E.e)
    return margin


def count(c, X, v, q, p):
    # q is the exact real number represented by this floating-point value.
    if max(c.D, default=0) < q:
        return 0
    lo = np.flatnonzero(c.D > p)
    hi = np.flatnonzero(c.D <= p)
    m = len(lo)
    Y = c.panel(lo)
    A = Ball(Y[:, lo], 2e-14 * m)
    I = Ball(q * np.eye(m))
    if len(hi):
        B = Ball(np.take(Y, hi, axis=1), 2e-14 * math.sqrt(Y.size))
        del Y
        d = q - c.D[hi]
        assert min(d) > 0.081
        Z = Ball(B.x / np.sqrt(d), 4 * B.e + 1e-13 * B.n)
        I = I - Z @ Z.T
        del Z
    for sign in [1, -1]:
        r = int(sum(sign * v > q))
        M = I - A if sign == 1 else I + A
        if len(hi):
            a, U = np.linalg.eigh(M.x)
            if len(a) > r and a[r] < 0.0002:
                # Any V and L are allowed. Construct proposals in ordinary precision.
                R = sign * (B.x.T @ U[:, a < 0.009])

                def hop(z):
                    full = np.zeros((c.n, z.shape[1]))
                    full[hi] = z
                    return sign * c.mat(full)[hi]

                V = R / q
                for _ in range(9):
                    V = (R + hop(V)) / q
                V = Ball(V)
                E = V.times(c.D[hi]) - Ball(hop(V.x), 5e-12 * V.n)
                Y = E.times(1 / d)
                G = V.T @ E + E.T @ Y
                W = B @ Y
                L = Ball(np.linalg.solve(G.x, W.x.T))
                H = W @ L
                M = M + H + H.T - L.T @ (G @ L)
        positive(M, r)
    return m


def polish(c, v, X, steps=16):
    import math
    # Power iteration only in the final, simple leading block.
    if c.s!=0 or c.e!=1 or c.n<3000 or not len(v): return
    j=abs(v).argmax()
    x=X[:,j:j+1].copy()
    dot=lambda a,b: math.fsum(float(u)*float(w) for u,w in zip(a.ravel(),b.ravel()))
    for _ in range(steps):
        x=c.mat(x,True)
        x/=math.sqrt(dot(x,x))
    X[:,j:j+1]=x
    v[j]=dot(x,c.mat(x,True))/dot(x,x)

def find(c, q, p):
    if not c.n or max(c.D) < q:
        return np.empty(0), np.zeros((c.n, 0)), 0
    if p == 0:
        val, X = np.linalg.eigh(c.panel(np.arange(c.n)))
        J = np.argsort(-abs(val))
        v, X = val[J], X[:, J]
    else:
        v, X, _ = ritz(c, q - 0.008, 342)
        polish(c, v, X)
    m = count(c, X, v, q, p)
    keep = abs(v) > q
    return v[keep], np.ascontiguousarray(X[:, keep]), m



K = F(4761248218, 1000000000)

# Columnwise Euclidean balls. A row of scalars is represented by a 1-d array.
def norm(x):
    if x.ndim == 1:
        return np.abs(x)
    return np.sqrt(dot(x, x)) * 1.000001 + 1e-100


class Col:
    def __init__(self, x, e=0.0):
        self.x = x
        self.n = norm(x)
        self.e = e * 1.000001 + 1e-100
        assert np.max(self.n + self.e) < 1e20

    def __neg__(self):
        return Col(-self.x, self.e)

    def __add__(self, y):
        if type(y) == int and y == 0:
            return self
        assert self.x.shape == y.x.shape
        return Col(self.x + y.x, self.e + y.e + 1.2e-16 * (self.n + y.n))

    __radd__ = __add__

    def __sub__(self, y):
        return self + (-y)

    def scale(self, z, a=0.0):
        return Col(self.x * z, self.e * (abs(z) + a) + self.n * (a + 1.2e-16 * abs(z)))

    def take(self, j):
        return Col(self.x[..., j], np.broadcast_to(self.e, self.n.shape)[j])

    def ip(self, y):
        assert self.x.shape == y.x.shape
        z = self.x * y.x
        # Explicit short reductions, at most ceil(log2(n)) additions per path.
        while len(z) > 1:
            m = (len(z) + 1) // 2
            z[: len(z) - m] += z[m:]
            z = z[:m]
        return Col(z[0], self.e * (y.n + y.e) + self.n * (y.e + 2.1e-15 * y.n))


def act(c, X, fine):
    # Used subject to the separately checked bound ||T|| < 1.01.
    a = c.beta * (3.2e-15 if fine else 1.12e-12)
    return Col(c.mat(X.x, fine), 1.01 * X.e + a * X.n)


def factor(s, t):
    return s * (s + 1) if s == t else (s + 1) * (2 * s + 3) if t > s else s * (2 * s - 1)


@cache
def jamp(s, t, i, j):
    # forward map s -> t, with magnetic factor absorbed
    if s == t:
        x = i * (i + 1) - j * (j + 1)
        z = F(x * abs(x), 4 * s * (s + 1))
    else:
        u = max(s, t)
        z = -F(
            factor(s, t) * ((i + j + 1) ** 2 - u * u) * (u * u - (i - j) ** 2),
            4 * u * u * (4 * u * u - 1),
        )
    return root(z) * 2.0**-90


def z2(i, j, m):
    if abs(m) > min(i, j):
        return 0
    return m * abs(m) if i == j else max(i, j) ** 2 - m * m


def p2(i, j, m):
    if abs(m) > j or abs(m + 1) > i:
        return 0
    if i == j:
        return (i - m) * (i + m + 1)
    if i > j:
        return -(j + 1 + m) * (j + 2 + m)
    return (j - m) * (j - m - 1)


@cache
def cross(s, t, l, u):
    m = s if s == t else 0
    r = F(factor(s, t), z2(s, t, m) * factor(t, u) * factor(s, l) * factor(l, u))
    a = z2(s, l, m) * z2(l, u, m) * z2(u, t, m)
    b = p2(s, l, m - 1) * z2(l, u, m - 1) * p2(t, u, m - 1)
    d = p2(l, s, m) * z2(l, u, m + 1) * p2(u, t, m)
    z = (root(a * r) + root(b * r / 4) + root(d * r / 4)) * 2.0**-90
    assert abs(z) < 1.001
    return z


@cache
def links(c):
    out = {}
    for t in range(max(0, c.s - 1), c.s + 2):
        if c.s == t == 0:
            continue
        h = c.t.get(t, -c.e)
        ix = []
        jx = []
        wt = []
        for (i, j), (sl, u, v, f) in c.loc.items():
            if (i, j) not in h.loc:
                continue
            a = jamp(c.s, t, i, j)
            if a == 0:
                continue
            r, x, y, g = h.loc[i, j]
            k = np.arange(sl.start, sl.stop)
            l = np.arange(r.start, r.stop)
            if len(k) > len(l):
                k = k[f]
            elif len(l) > len(k):
                l = l[g]
            assert len(k) == len(l)
            ix.extend(k)
            jx.extend(l)
            wt.extend([a] * len(l))
        if wt:
            out[h] = (np.array(ix), np.array(jx), np.array(wt)[:, None])
    return out


def spin(c, h, X, back=False):
    i, j, a = links(c)[h]
    n = h.n
    if back:
        i, j, n = j, i, c.n
    z = np.zeros((n, X.x.shape[1]))
    z[j] = a * X.x[i]
    return Col(z, (np.max(np.abs(a)) + 0.000001) * X.e + 3e-16 * norm(z[j]))


def cas(c):
    v = np.empty((c.n, 1))
    for (i, j), (sl, *_) in c.loc.items():
        v[sl] = (i * (i + 1) + j * (j + 1)) / 2 - c.s * (c.s + 1) / 4 - 6
    return v


def insert(c, X, TX, fine):
    # Arbitrary input columns, not assumed to be exact eigenvectors.
    A = lambda c, x: act(c, x, fine)
    k = float(K)
    Y = {}
    Z = {}
    TZ = {}
    TY = {}
    for h in links(c):
        Y[h] = spin(c, h, X)
        TY[h] = A(h, Y[h])
        Z[h] = spin(c, h, TX) - TY[h]
        TZ[h] = A(h, Z[h])
    D = sum(spin(c, h, z, True) for h, z in Z.items())
    H = sum(spin(c, h, z, True) for h, z in TZ.items()) - A(c, D)
    w = -D.ip(H)
    C = cas(c)
    v = Col(C * X.x, max(abs(C[:, 0])) * X.e + 1.2e-16 * norm(C * X.x)).ip(H)
    for h in Y:
        for u in links(h):
            a = spin(h, u, TY[h]) - A(u, spin(h, u, Y[h]))
            v = v + a.ip(a)
            r = spin(h, u, TZ[h]) - A(u, spin(h, u, Z[h]))
            for l in Y:
                if u in links(l):
                    b = cross(c.s, h.s, l.s, u.s)
                    w = w - spin(l, u, Z[l]).ip(r).scale(b, 2e-16)
    Q = A(c, TX)
    B = H + Q.scale(k, 1e-15)
    V = v + X.ip(H).scale(2 * k, 2e-15) + TX.ip(TX).scale(k * k, 2e-14)
    W = w.scale(2) + TX.ip(H).scale(4 * k, 4e-15) + TX.ip(Q).scale(2 * k * k, 4e-14)
    return B, V, W


def angular_check(top):
    # Signed squares avoid all roundoff in the magnetic identities.
    def sq(x):
        return x * abs(x)

    for i in range(top + 1):
        for j in range(top + 1):
            if tri(i, j, 2):
                a, d = form(i, j)
                b, e = form(j, i)
                for m in range(5):
                    for c in range(2 * j + 1):
                        k = i + c - j + m - 2
                        if not 0 <= k <= 2 * i:
                            assert not a[m, c]
                            continue
                        x = sq(a[m, c] * comb(2 * j, c)) * (2 * j + 1) * e
                        y = sq(b[4 - m, k] * comb(2 * i, k)) * (2 * i + 1) * d
                        assert x == (-1) ** (i + j + m) * y
            # Unnormalized highest weight, then ordinary lowering.
            A = {}
            for s in range(abs(i - j), i + j + 1):
                raw = {q: comb(i + j - s, j + q) for q in range(-j, i - s + 1)}
                for m in range(s, -s - 1, -1):
                    a = hs(i, j, s) * math.factorial(2 * s) * math.factorial(s - m) / math.factorial(s + m)
                    A[s, m] = raw, a
                    raw = {
                        q: (i + q + m) * raw.get(q, 0) - (j - q + 1) * raw.get(q - 1, 0)
                        for q in range(-j, j + 1)
                        if abs(q + m - 1) <= i
                    }
                assert not any(raw.values())
            assert len(A) == (2 * i + 1) * (2 * j + 1)
            for (s, m), (v, a) in A.items():

                def inner(y):
                    return sum(F(x * y.get(q, 0), comb(2 * i, i + q + m) * comb(2 * j, j + q)) for q, x in v.items())

                for t in range(abs(i - j), i + j + 1):
                    if s == t and s:
                        coef = sq(F(i * (i + 1) - j * (j + 1), 2 * s * (s + 1)))
                    elif abs(s - t) == 1:
                        r = max(s, t)
                        coef = -F(
                            ((i + j + 1) ** 2 - r * r) * (r * r - (i - j) ** 2),
                            4 * r * r * (4 * r * r - 1),
                        )
                    else:
                        coef = 0
                    if (t, m) in A:
                        y, b = A[t, m]
                        assert inner(y) == (a if s == t else 0)
                        z = {q: (m + 2 * q) * y.get(q, 0) for q in v}
                        assert sq(inner(z) / 2) == a * b * coef * z2(s, t, m)
                    if (t, m - 1) in A:
                        y, b = A[t, m - 1]
                        z = {q: (i - m - q + 1) * y.get(q, 0) + (j + q + 1) * y.get(q + 1, 0) for q in v}
                        assert sq(inner(z) / 2) == a * b * coef * p2(s, t, m - 1)
                    if abs(s - t) <= 1 and s + t:
                        assert 2 * factor(s, t) == 2 * abs(z2(s, t, m)) + abs(p2(s, t, m - 1)) + abs(p2(t, s, m))
    log("Magnetic coefficients verified up to virtual spin", top)


def solve(c, X, v, B, n, allX):
    # Proposals for the off-diagonal resolvent quadratic forms.
    Y = X.T @ B
    L = v[None, :] - v[:, None]
    np.fill_diagonal(L, 1.0)
    R = Y / L
    np.fill_diagonal(R, 0.0)
    Z = X @ R
    b = B - X @ Y
    if allX is not None:
        w, U = allX
        if len(w):
            Z += U @ ((U.T @ b) / (v[None, :] - w[:, None]))
        return Z
    # Project the other measured vectors out of the iteration.
    d = b.copy()
    a = dot(b, b)
    tol = np.minimum(1e-5, 1e-22 / (abs(v) ** (n - 4) + 1e-30))
    for _ in range(128):
        i = np.flatnonzero(a > tol)
        if not len(i):
            break
        u = d[:, i]
        p = np.sign(v[i])
        y = (v[i] * u - c.mat(u) + X @ (v[:, None] * (X.T @ u))) * p
        z = a[i] / dot(u, y)
        Z[:, i] += u * (p * z)
        h = b[:, i] - y * z
        b[:, i] = h
        a0 = dot(h, h)
        d[:, i] = h + u * (a0 / a[i])
        a[i] = a0
    return Z


def block(c, v, X, q, n, allX=None):
    # The separation and inverse here are confined to ONE reduced block.
    # Neither a gap between magnetic copies nor a physical gap is needed.
    # The only high precision needed is on modes whose powers still matter.
    cut = np.count_nonzero(abs(v) ** (n - 4) > 1e-5)
    inds = [slice(0, cut), slice(cut, len(v))]

    def join(L):
        return Col(np.concatenate([a.x for a in L], axis=-1), np.concatenate([a.e for a in L]))

    work = []
    for i in inds:
        if not len(v[i]):
            continue
        x = Col(X[:, i])
        y = act(c, x, i.start == 0)
        u = y - x.scale(v[i])
        r = u.n + u.e
        B, V, W = insert(c, x, y, i.start == 0)
        work.append((r, B, V, W))
    res = np.concatenate([a[0] for a in work])
    B, V, W = [join([a[j] for a in work]) for j in (1, 2, 3)]
    x = Col(X)
    U = x.ip(x)
    assert np.max(abs(U.x - 1) + U.e) < 1e-6
    err = res * 1.00001
    a = abs(v[:, None] - v[None, :])
    np.fill_diagonal(a, 5.0)
    gap = np.minimum(abs(v) - q, np.min(a, axis=1)) - 2 * max(err) - 1e-13
    assert max(err) < 1e-8 and min(gap) > 1e-7 and max(err / gap) < 1e-4
    assert max(abs(v) + err) < 1.005 and min(abs(v)) > q
    # Eigenspace orientation chosen to make the inner product positive.
    dx = 1.02 * err / gap + abs(U.x - 1) + U.e + 1e-16
    Z = solve(c, X, v, B.x, n, allX)
    z = Col(Z)
    tz = join([act(c, Col(Z[:, i]), i.start == 0) for i in inds if len(v[i])])
    az = z.scale(v) - tz
    b = x.ip(B)
    response = z.ip(B).scale(2) - z.ip(az)
    f = abs(b.x) + b.e + 19 * dx
    orth = x.ip(z)
    off = abs(orth.x) + orth.e + dx * z.n
    # (I-P) b x - (lambda-T) z, with P the exact rank-one projector
    rhs = B - az - x.scale(b.x)
    dr = rhs.n + rhs.e + 9 * dx + err * z.n + (b.e + 19 * dx) + abs(b.x) * dx
    dc = response.e + 18 * z.n * dx + err * z.n**2 + 2 * f * off + dr**2 / gap
    return (
        (v, err),
        (b.x, b.e + 19 * dx),
        (V.x, V.e + 163 * dx),
        (W.x, W.e + 325 * dx),
        (response.x, dc),
    )


# Outward rounding for the scalar moments. All interval endpoints are
# Python integers in units 2^-112, including the energy shifts.
M = 1 << 112


class I:
    def __init__(self, l, r=None):
        self.l = int(l)
        self.r = int(l if r is None else r)
        assert self.l <= self.r

    @staticmethod
    def point(a):
        x = M * F(a)
        return I(x // 1, -((-x) // 1))

    @staticmethod
    def ball(a, b):
        y = F(float(a))
        d = F(float(b)) * F(1001, 1000) + F(1, 10**75)
        return I(((y - d) * M) // 1, -((-(y + d) * M) // 1))

    def __add__(self, b):
        if type(b) == int:
            b = I(b * M)
        return I(self.l + b.l, self.r + b.r)

    __radd__ = __add__

    def __mul__(self, b):
        if type(b) == int:
            b = I(b * M)
        z = (self.l * b.l, self.l * b.r, self.r * b.l, self.r * b.r)
        return I(min(z) // M, -((-max(z)) // M))

    __rmul__ = __mul__

    def __pow__(self, n):
        if n == 0:
            return I(M)
        if n == 1:
            return self
        z = self ** (n // 2)
        u = z * z
        return u * self if n % 2 else u

    def __repr__(self):
        return f"{(self.l + self.r) / (2 * M):.11g}+-{(self.r - self.l) / (2 * M):.3g}"


# --- Double-Double Dominant-Mode Certification (Knuth TwoSum / Veltkamp-Dekker TwoProd) ---
SPLIT = float((1 << 27) + 1)


def twosum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def twoprod(a, b):
    p = a * b
    ca = SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def dd_add(ah, al, bh, bl):
    sh, sl = twosum(ah, bh)
    th, tl = twosum(al, bl)
    c = sl + th
    vh, vl = twosum(sh, c)
    w = tl + vl
    return twosum(vh, w)


def dd_mul(ah, al, bh, bl):
    ph, pl = twoprod(ah, bh)
    pl = pl + (ah * bl + al * bh)
    return twosum(ph, pl)


def frac_to_dd(r):
    hi = float(r)
    lo = float(r - F(hi))
    return twosum(hi, lo)


def sqrt_frac_to_dd(r):
    if r == 0:
        return 0.0, 0.0
    sgn = -1 if r < 0 else 1
    p = 110
    iv = isqrt((abs(r).numerator << (2 * p)) // abs(r).denominator)
    return frac_to_dd(F(sgn * iv, 1 << p))


SQ2_H, SQ2_L = sqrt_frac_to_dd(F(2))
ISQ2_H, ISQ2_L = sqrt_frac_to_dd(F(1, 2))


def dd_norm(xh, xl):
    return float(np.linalg.norm(xh) + np.linalg.norm(xl)) * (1.0 + 1e-13) + 1e-100


class ColDD:
    """Certified double-double Euclidean ball for the single dominant eigenmode."""

    def __init__(self, xh, xl=None, e=0.0):
        self.xh = np.asarray(xh, dtype=np.float64)
        self.xl = np.zeros_like(self.xh) if xl is None else np.asarray(xl, dtype=np.float64)
        self.e = float(e) * 1.000001 + 1e-100
        if self.xh.ndim > 0:
            self.n = dd_norm(self.xh, self.xl)
        else:
            self.n = float(abs(self.xh) + abs(self.xl)) * (1.0 + 1e-15) + 1e-100
        assert self.n + self.e < 1e20

    def __neg__(self):
        return ColDD(-self.xh, -self.xl, self.e)

    def __add__(self, y):
        if type(y) == int and y == 0:
            return self
        sh, sl = dd_add(self.xh, self.xl, y.xh, y.xl)
        return ColDD(sh, sl, self.e + y.e + 1e-30 * (self.n + y.n))

    __radd__ = __add__

    def __sub__(self, y):
        return self + (-y)

    def scale(self, zh, zl=0.0, a=0.0):
        ph, pl = dd_mul(self.xh, self.xl, zh, zl)
        zmag = abs(zh) + abs(zl)
        return ColDD(ph, pl, self.e * (zmag + a) + self.n * (a + 1e-30 * zmag))

    def ip(self, y):
        ph, pl = dd_mul(self.xh, self.xl, y.xh, y.xl)
        while len(ph) > 1:
            m = (len(ph) + 1) // 2
            k = len(ph) - m
            sh, sl = dd_add(ph[:k], pl[:k], ph[m:], pl[m:])
            ph = np.concatenate([sh, ph[k:m]])
            pl = np.concatenate([sl, pl[k:m]])
        err = self.e * (y.n + y.e) + self.n * (y.e + 1e-28 * y.n)
        return ColDD(float(ph[0]), float(pl[0]), err)


def mat_dd_raw(c, xh, xl):
    """Apply exact transfer channel T_c to a 1D double-double vector (xh, xl)."""
    xh, xl = twosum(xh, xl)
    d = c.t.d
    b = c.t.b
    Lh = {p: np.zeros((d[p[0]], d[p[1]])) for p in c.keys}
    Ll = {p: np.zeros((d[p[0]], d[p[1]])) for p in c.keys}
    for (i, j), (sl, u, v, f) in c.loc.items():
        sh, sl_ = xh[sl], xl[sl]
        fh = np.where(f, ISQ2_H, 1.0)
        fl = np.where(f, ISQ2_L, 0.0)
        ah, al = dd_mul(sh, sl_, fh, fl)
        Lh[i, j][u, v] = ah
        Ll[i, j][u, v] = al
        sgn = c.e * ((-1) ** (i + j - c.s))
        if i != j:
            Lh[j, i][v, u] = sgn * ah
            Ll[j, i][v, u] = sgn * al
        else:
            Lh[i, i][v[f], u[f]] = sgn * ah[f]
            Ll[i, i][v[f], u[f]] = sgn * al[f]

    def split_mm_dd(a, zh, zl):
        zh, zl = twosum(zh, zl)
        mx = float(np.max(np.abs(zh)))
        if mx == 0.0:
            sh_out = (a.shape[0], zh.shape[1])
            return np.zeros(sh_out), np.zeros(sh_out)
        assert mx < 1e100
        if mx < 1e-100:
            return a @ zh, np.zeros((a.shape[0], zh.shape[1]))
        e1 = math.frexp(mx)[1]
        h1 = math.ldexp(1.0, 25 - e1)
        assert math.isfinite(h1)
        y1 = np.rint(h1 * zh) / h1
        p1 = a @ y1
        s1h, s1l = twosum(zh - y1, zl)
        mx2 = float(np.max(np.abs(s1h)))
        if mx2 > 1e-100:
            e2 = math.frexp(mx2)[1]
            h2 = math.ldexp(1.0, 25 - e2)
            assert math.isfinite(h2)
            y2 = np.rint(h2 * s1h) / h2
            p2 = a @ y2
            r2 = (s1h - y2) + s1l
            p3 = a @ r2
            rh, rl = dd_add(p1, np.zeros_like(p1), p2, np.zeros_like(p2))
            return dd_add(rh, rl, p3, np.zeros_like(p3))
        p3 = a @ (s1h + s1l)
        return dd_add(p1, np.zeros_like(p1), p3, np.zeros_like(p3))

    F_cache = {}
    anh = np.empty_like(xh)
    anl = np.empty_like(xl)
    for (i, j), (sl, u, v, o) in c.loc.items():
        Rh = np.zeros((d[i], d[j]))
        Rl = np.zeros((d[i], d[j]))
        for k in d:
            if (i, k) not in b:
                continue
            Yh = Yl = None
            for l in d:
                if (k, l) in Lh and (j, l) in b:
                    key = (k, l, j)
                    if key not in F_cache:
                        fh, fl = split_mm_dd(b[j, l], Lh[k, l].T, Ll[k, l].T)
                        F_cache[key] = (fh.T, fl.T)
                    cf = coeff(c.s, i, j, k, l)
                    if cf:
                        ph, pl = sqrt_frac_to_dd(cf)
                        th, tl = dd_mul(F_cache[key][0], F_cache[key][1], ph, pl)
                        if Yh is None:
                            Yh, Yl = th, tl
                        else:
                            Yh, Yl = dd_add(Yh, Yl, th, tl)
            if Yh is not None:
                th, tl = split_mm_dd(b[i, k], Yh, Yl)
                Rh, Rl = dd_add(Rh, Rl, th, tl)
        fh = np.where(o, SQ2_H, 1.0)
        fl = np.where(o, SQ2_L, 0.0)
        oh, ol = dd_mul(Rh[u, v], Rl[u, v], fh, fl)
        anh[sl] = oh
        anl[sl] = ol
    return anh, anl


def act_dd(c, X):
    yh, yl = mat_dd_raw(c, X.xh, X.xl)
    return ColDD(yh, yl, 1.01 * X.e + 1e-24 * c.beta * X.n + 1e-90)


def spin_dd(c, h, X, back=False):
    if not hasattr(spin_dd, "_cache"):
        spin_dd._cache = {}
    key = (id(c), id(h))
    if key not in spin_dd._cache:
        ix, jx, _ = links(c)[h]
        ah_l = []
        al_l = []
        amax = 0.0
        for (i, j), (sl, u, v, f) in c.loc.items():
            if (i, j) not in h.loc:
                continue
            if c.s == h.s:
                x = i * (i + 1) - j * (j + 1)
                z = F(x * abs(x), 4 * c.s * (c.s + 1))
            else:
                um = max(c.s, h.s)
                z = -F(
                    factor(c.s, h.s) * ((i + j + 1) ** 2 - um * um) * (um * um - (i - j) ** 2),
                    4 * um * um * (4 * um * um - 1),
                )
            if z == 0:
                continue
            zh, zl = sqrt_frac_to_dd(z)
            r_sl, _, _, _ = h.loc[i, j]
            ln = min(sl.stop - sl.start, r_sl.stop - r_sl.start)
            ah_l.extend([zh] * ln)
            al_l.extend([zl] * ln)
            amax = max(amax, abs(zh) + abs(zl))
        assert len(ah_l) == len(ix)
        spin_dd._cache[key] = (ix, jx, np.array(ah_l), np.array(al_l), amax)
    ix, jx, ah, al, amax = spin_dd._cache[key]
    n = h.n
    if back:
        ix, jx, n = jx, ix, c.n
    zh = np.zeros(n)
    zl = np.zeros(n)
    ph, pl = dd_mul(ah, al, X.xh[ix], X.xl[ix])
    zh[jx] = ph
    zl[jx] = pl
    return ColDD(zh, zl, (amax + 1e-12) * X.e + 1e-28 * dd_norm(ph, pl))


@cache
def cross_dd(s, t, l, u):
    m = s if s == t else 0
    r = F(factor(s, t), z2(s, t, m) * factor(t, u) * factor(s, l) * factor(l, u))
    a = z2(s, l, m) * z2(l, u, m) * z2(u, t, m)
    b = p2(s, l, m - 1) * z2(l, u, m - 1) * p2(t, u, m - 1)
    d = p2(l, s, m) * z2(l, u, m + 1) * p2(u, t, m)
    h1, l1 = sqrt_frac_to_dd(a * r)
    h2, l2 = sqrt_frac_to_dd(b * r / 4)
    h3, l3 = sqrt_frac_to_dd(d * r / 4)
    sh, sl = dd_add(h1, l1, h2, l2)
    return dd_add(sh, sl, h3, l3)


def dd_ball(hi, lo, rad):
    mid = F(float(hi)) + F(float(lo))
    rr = F(float(rad)) * F(1001, 1000) + F(1, 1 << 95)
    return I(((mid - rr) * M) // 1, -((-(mid + rr) * M) // 1))


def dominant_dd_cert(c, x_init, gap0):
    """Certify the single dominant (s=0, e=1, idx=0) eigenpair and moments in double-double."""
    assert gap0 > 1e-4
    xh = x_init.copy()
    xl = np.zeros_like(xh)
    for _ in range(16):
        yh, yl = mat_dd_raw(c, xh, xl)
        n2 = ColDD(yh, yl).ip(ColDD(yh, yl))
        ih, il = 1.0 / math.sqrt(n2.xh), 0.0
        for _ in range(2):
            y2h, y2l = dd_mul(ih, il, ih, il)
            ph, pl = dd_mul(n2.xh, n2.xl, y2h, y2l)
            dh, dl = dd_add(1.5, 0.0, -0.5 * ph, -0.5 * pl)
            ih, il = dd_mul(ih, il, dh, dl)
        xh, xl = dd_mul(yh, yl, ih, il)
    X0 = ColDD(xh, xl, 0.0)
    Y0 = act_dd(c, X0)
    lam_dd = X0.ip(Y0)
    res_dd = Y0 - X0.scale(lam_dd.xh, lam_dd.xl)
    U0 = X0.ip(X0)
    u_def = abs(U0.xh - 1.0) + abs(U0.xl) + U0.e
    assert u_def < 1e-12
    err_lam = (res_dd.n + res_dd.e) * 1.00001
    assert err_lam < 1e-14 and err_lam / gap0 < 1e-10 and lam_dd.xh + err_lam < 1.005
    dx0 = 1.02 * err_lam / gap0 + u_def + 1e-29
    kh, kl = frac_to_dd(K)
    k2h, k2l = frac_to_dd(K * K)
    Y = {}
    Z = {}
    TZ = {}
    TY = {}
    for h_ch in links(c):
        Y[h_ch] = spin_dd(c, h_ch, X0)
        TY[h_ch] = act_dd(h_ch, Y[h_ch])
        Z[h_ch] = spin_dd(c, h_ch, Y0) - TY[h_ch]
        TZ[h_ch] = act_dd(h_ch, Z[h_ch])
    D_v = sum(spin_dd(c, h_ch, z_v, True) for h_ch, z_v in Z.items())
    H_v = sum(spin_dd(c, h_ch, z_v, True) for h_ch, z_v in TZ.items()) - act_dd(c, D_v)
    w_dd = -D_v.ip(H_v)
    C_cas = cas(c)[:, 0]
    cxh, cxl = dd_mul(X0.xh, X0.xl, C_cas, np.zeros_like(C_cas))
    CX = ColDD(cxh, cxl, float(np.max(np.abs(C_cas))) * X0.e + 1e-30 * dd_norm(cxh, cxl))
    v_dd = CX.ip(H_v)
    for h_ch in Y:
        for u_ch in links(h_ch):
            a_v = spin_dd(h_ch, u_ch, TY[h_ch]) - act_dd(u_ch, spin_dd(h_ch, u_ch, Y[h_ch]))
            v_dd = v_dd + a_v.ip(a_v)
            r_v = spin_dd(h_ch, u_ch, TZ[h_ch]) - act_dd(u_ch, spin_dd(h_ch, u_ch, Z[h_ch]))
            for l_ch in Y:
                if u_ch in links(l_ch):
                    bh, bl = cross_dd(c.s, h_ch.s, l_ch.s, u_ch.s)
                    w_dd = w_dd - spin_dd(l_ch, u_ch, Z[l_ch]).ip(r_v).scale(bh, bl, 1e-29)
    Q_v = act_dd(c, Y0)
    B_dd = H_v + Q_v.scale(kh, kl, 1e-29)
    V_dd = v_dd + X0.ip(H_v).scale(2.0 * kh, 2.0 * kl, 2e-29) + Y0.ip(Y0).scale(k2h, k2l, 1e-29)
    W_dd = w_dd.scale(2.0) + Y0.ip(H_v).scale(4.0 * kh, 4.0 * kl, 4e-29) + Y0.ip(Q_v).scale(2.0 * k2h, 2.0 * k2l, 2e-29)
    b_dd = X0.ip(B_dd)

    def cg_f64(rhs, tol=1e-13, maxit=120):
        xv = np.zeros_like(rhs)
        rv = rhs - float(xh @ rhs) * xh
        pv = rv.copy()
        rr = float(rv @ rv)
        bn = math.sqrt(rr)
        if bn == 0.0:
            return xv
        for _ in range(maxit):
            Ap = lam_dd.xh * pv - c.mat(pv[:, None], False)[:, 0]
            Ap -= float(xh @ Ap) * xh
            den = float(pv @ Ap)
            if den <= 0.0:
                break
            a_cg = rr / den
            xv += a_cg * pv
            rv -= a_cg * Ap
            rrn = float(rv @ rv)
            if math.sqrt(rrn) <= tol * bn:
                break
            pv = rv + (rrn / rr) * pv
            rr = rrn
        xv -= float(xh @ xv) * xh
        return xv

    rhs0 = B_dd - X0.scale(b_dd.xh, b_dd.xl)
    Z_dd = ColDD(cg_f64(rhs0.xh), np.zeros_like(xh), 0.0)
    for _ in range(2):
        TZ_dd = act_dd(c, Z_dd)
        R_dd = rhs0 - (Z_dd.scale(lam_dd.xh, lam_dd.xl) - TZ_dd)
        dz = cg_f64(R_dd.xh, tol=1e-12, maxit=100)
        znh, znl = dd_add(Z_dd.xh, Z_dd.xl, dz, np.zeros_like(dz))
        proj = ColDD(znh, znl).ip(X0)
        Z_dd = ColDD(znh, znl) - X0.scale(proj.xh, proj.xl)
        Z_dd = ColDD(Z_dd.xh, Z_dd.xl, 0.0)
    TZ_dd = act_dd(c, Z_dd)
    AZ_dd = Z_dd.scale(lam_dd.xh, lam_dd.xl) - TZ_dd
    resp_dd = Z_dd.ip(B_dd).scale(2.0) - Z_dd.ip(AZ_dd)
    f_ub = abs(b_dd.xh + b_dd.xl) + b_dd.e + 19.0 * dx0
    orth_dd = X0.ip(Z_dd)
    off_ub = abs(orth_dd.xh + orth_dd.xl) + orth_dd.e + dx0 * Z_dd.n
    rhs_chk = B_dd - AZ_dd - X0.scale(b_dd.xh, b_dd.xl)
    dr_dd = rhs_chk.n + rhs_chk.e + 9.0 * dx0 + err_lam * Z_dd.n + (b_dd.e + 19.0 * dx0) + abs(b_dd.xh) * dx0
    dc_dd = resp_dd.e + 18.0 * Z_dd.n * dx0 + err_lam * Z_dd.n**2 + 2.0 * f_ub * off_ub + dr_dd**2 / gap0
    balls = [
        dd_ball(lam_dd.xh, lam_dd.xl, err_lam),
        dd_ball(b_dd.xh, b_dd.xl, b_dd.e + 19.0 * dx0),
        dd_ball(V_dd.xh, V_dd.xl, V_dd.e + 163.0 * dx0),
        dd_ball(W_dd.xh, W_dd.xl, W_dd.e + 325.0 * dx0),
        dd_ball(resp_dd.xh, resp_dd.xl, dc_dd),
    ]
    dx0_f64 = dx0 + float(np.linalg.norm(X0.xl)) * 1.000001 + 1e-30
    log(
        "Dominant mode (DD):",
        f"lam0={lam_dd.xh:.15f}+-{err_lam:.2e}",
        f"f={b_dd.xh + b_dd.xl:+.4e}",
        f"var_rad={(V_dd.e + 163.0 * dx0) + (W_dd.e + 325.0 * dx0) + 2.0 * dc_dd:.2e}",
    )
    return balls, xh.reshape(-1, 1).copy(), dx0_f64


def eval_moments(records, q, p, ns):
    """Exact 112-bit outward interval enclosures for (Z_n, Y_n, U_n) from certified spectral records."""
    result = {}
    Q_i = I.point(q)
    P_i = I.point(p)
    for n in ns:
        assert n >= 6 and n % 2 == 0
        a = Q_i ** (n - 4)
        b = P_i ** (n - 4)
        z = y = u = I(0)
        for d, k, r, data in records:
            m = r * a.r + (k - r) * b.r
            h = I(-m, m)
            z += d * h * Q_i * Q_i
            y += d * n * 9 * h
            u += d * n * 81 * n * h
            for val, f, V, W, C in data:
                scale = d * (val ** (n - 4))
                x2 = val * val
                z += scale * x2 * x2
                y += scale * n * x2 * f
                u += scale * n * (x2 * V + val * (W + 2 * C) + (n - 3) * f * f)
                dist = min(abs(val.l), abs(val.r)) - Q_i.r
                assert dist > 0
                mixed = 1 + (2 * 81 * d * n * a.r * Q_i.r) // dist
                u += I(-mixed, mixed)
        assert z.l > 0
        result[n] = (z, y, u)
    return result


def measure(t, ns, q, p, verbose=False, limit=False):
    assert 0 <= p < q < 0.99 and all(n >= 6 and n % 2 == 0 for n in ns)
    heads = 0
    start = time.perf_counter()
    records = []
    count0 = count1 = 0
    largest = 0
    dom_x0 = None
    dom_dx0_f64 = None
    lam0_I = None
    chan_max = {}
    n_mid = 0
    n_low = 0
    keep_upper = {(0, 1), (1, -1), (1, 1), (2, 1)}
    for s in range(2 * max(t.d) + 1):
        for e in (1, -1):
            c = t.get(s, e)
            if not c.n:
                continue
            d = 2 * s + 1
            count0 += d * c.n
            if max(c.D) <= q:
                v = np.empty(0)
                X = None
                m = 0
                allX = None
            elif not p:
                L, Y = np.linalg.eigh(c.panel(np.arange(c.n)))
                a = np.argsort(-abs(L))
                k = np.count_nonzero(abs(L) > q)
                v = L[a[:k]]
                X = np.ascontiguousarray(Y[:, a[:k]])
                allX = L[a[k:]], Y[:, a[k:]]
                m = count(c, X, v, q, p)
            else:
                v, X, m = find(c, q, p)
                allX = None
            largest = max(largest, m)
            count1 += d * len(v)
            data = []
            if len(v):
                parts = block(c, v, X, q, min(ns), allX)
                for i in range(len(v)):
                    data.append([I.ball(a[i], b[i]) for a, b in parts])
                if limit and s == 0 and e == 1:
                    gap0 = min(abs(v[0]) - q, *(abs(v[0] - v[j]) for j in range(1, len(v)))) - 2 * max(parts[0][1]) - 1e-13
                    data[0], dom_x0, dom_dx0_f64 = dominant_dd_cert(c, X[:, 0], gap0)
                    lam0_I = data[0][0]
                if limit:
                    for v0, b0, *_ in data:
                        if max(abs(v0.l), abs(v0.r)) * 100 >= 99 * M:
                            assert 10000 * v0.l > 9999 * M and 10**10 * b0.r < -M and d == 1
                            log("Dominant mode: lambda > 9999/10000, f < -1/10^10")
                            heads += 1
                if verbose:
                    log(s, e, "d,m,k", c.n, m, len(v), "first", data[0], "time", round(time.perf_counter() - start, 2))
            if limit:
                mx_c = F(q)
                for idx_m, (val_b, *_) in enumerate(data):
                    if s == 0 and e == 1 and idx_m == 0:
                        continue
                    mx_c = max(mx_c, F(max(abs(val_b.l), abs(val_b.r)), M))
                chan_max[s, e] = mx_c
            r = min(c.n - len(v), 2 * int(np.count_nonzero(c.D > p)))
            n_mid += d * r
            n_low += d * (c.n - len(v) - r)
            records.append((d, c.n - len(v), r, data))
        # Evict channels no longer needed by links() to keep RSS low
        for key_old in list(t.maps):
            if key_old[0] <= s - 2 and not (limit and key_old in keep_upper):
                del t.maps[key_old]
    D = sum(n * (2 * i + 1) for i, n in t.d.items())
    assert count0 == D * D and (not limit or heads == 1)
    log("D, dimension, represented, maximum panel height", D, count0, count1, largest)
    result = eval_moments(records, q, p, ns)
    log("Elapsed", round(time.perf_counter() - start, 3))
    if limit:
        lam0_l_Q = F(lam0_I.l, M)
        lam0_r_Q = F(lam0_I.r, M)
        n_ret = count1 - 1
        assert 1 + n_ret + n_mid + n_low == D * D
        rho_T_Q = max(chan_max.values()) / lam0_l_Q
        assert rho_T_Q < 1
        G_ub_Q = max(F(float(val)) for arr in t.g.values() for val in arr)
        cert = {
            "t": t,
            "records": records,
            "q": q,
            "p": p,
            "x0_col": dom_x0,
            "dx0_f64": dom_dx0_f64,
            "lam0_l_Q": lam0_l_Q,
            "lam0_r_Q": lam0_r_Q,
            "rho_0p_Q": chan_max[0, 1] / lam0_l_Q,
            "rho_1m_Q": chan_max[1, -1] / lam0_l_Q,
            "rho_2p_Q": chan_max[2, 1] / lam0_l_Q,
            "rho_T_Q": rho_T_Q,
            "G_ub_Q": G_ub_Q,
            "n_ret": n_ret,
            "n_mid": n_mid,
            "n_low": n_low,
        }
        return result, cert
    return result
def heat():
    """Six-site and two-boundary heat traces at beta = 23/4, K = 4.76124."""
    from functools import cache
    from math import isqrt, comb
    from fractions import Fraction as F
    from itertools import product
    import numpy as np

    if not __debug__:
        raise RuntimeError("verification requires assertions")
    B, W, S = 2**39, 2**80, 2**110
    K = F(476124, 100000)
    beta = F(23, 4)

    def weight(e, up):
        # W times an outward bound on exp(-beta*e).
        x = -beta * e
        if x < -64:
            return int(up)
        assert x < 64
        t = 1 + (-x if up else x) / 2**45
        if up:
            z = -((-W * t.denominator) // t.numerator)
            for _ in range(45):
                z = -((-z * z) // W)
        else:
            z = (W * t.numerator) // t.denominator
            for _ in range(45):
                z = z * z // W
        return z

    def trace(A, shift, up, pair=False):
        # Integer matrix A/B. Use only exact integer products after the proposal.
        n = len(A)
        assert 1 <= n <= 1024 and A.dtype == np.int64 and np.array_equal(A, A.T)
        assert np.max(np.abs(A)) <= 128 * B and np.max(np.abs(A).sum(1)) <= 256 * B
        if pair:
            k = n // 2
            e, V = np.linalg.eigh((A[:k, :k] + 1j * A[k:, :k]) / B)
            V = np.vstack((V.real, V.imag))
        else:
            e, V = np.linalg.eigh(A / B)

        def split(a, m):
            assert np.max(np.abs(a)) <= m * B
            h = np.rint(a / 2**21)
            l = a - h * 2**21
            assert np.max(np.abs(l)) <= 2**20
            return h, l

        h, r = split(A.astype(float), 128)
        d, g = split(np.rint(e * B), 128)
        U, L = split(np.rint(V * B), 2)
        G = np.hstack((U, np.vstack((-U[k:], U[:k])))) if pair else U
        assert np.max(np.abs(U.T @ G - 2**36 * np.eye(len(e), n))) < 2**23
        R = h @ U - U * d
        assert np.max(np.abs(R)) < 2**29
        R = R * 2**21 + (h @ L - L * d) + (r @ U - U * g)
        assert np.max(np.abs(R)) < 2**29
        R = R * 2**21 + (r @ L - L * g)
        assert np.max(np.abs(R)) < 2**46
        off = shift + (1 - 2 * int(up)) * F(1, 2**21)
        return sum(weight(F(int(a), B) + off, up) for a in d * 2**21 + g)

    def rt(p, q=1):
        return isqrt(p * S * S // q)

    @cache
    def phase(i):
        pi = 314159265358979323846 * S // 10**20
        a = 2 * pi * (i % 180) // 180
        t = S
        x = y = 0
        for j in range(54):
            if j % 2:
                y += t
            else:
                x += t
            t = (-1 if j % 2 else 1) * t * a // ((j + 1) * S)
        return x, y

    # The real pair v, i*v needs just one residual.
    words = [[] for _ in range(13)]
    pos = {}
    for u in product(range(5), repeat=6):
        m = sum(u) - 12
        if m < 0 or u in pos:
            continue
        v = u
        l = 0
        while v not in pos:
            pos[v] = (u, l)
            l += 1
            v = v[-1:] + v[:-1]
        assert v == u and 6 % l == 0
        words[m].append((u, l))

    @cache
    def hop(p, q, i):
        return tuple((-v * rt(p, q) * B + S * S // 2) // (S * S) for v in phase(i))

    A6 = 0
    for h, w in [(0, 1), (6, 12), (10, 20), (12, 12), (15, 15)]:
        dim = 0
        for m, orbit in enumerate(words):
            for k in range(4 if not m or not h else 6):
                take = {u: l for u, l in orbit if l * k % 6 == 0}
                n = len(take)
                if not n:
                    continue
                idx = {u: i for i, u in enumerate(take)}
                X = np.zeros((n, n), np.int64)
                Y = np.zeros_like(X)
                for i, u in enumerate(take):
                    for a in range(6):
                        X[i, i] += (u[a] - 2) * (u[a - 1] - 2) * B
                        for s in (-1, 1):
                            b = (a + s) % 6
                            p, q = u[a], u[b]
                            if p == 4 or q == 0:
                                continue
                            z = list(u)
                            z[a] += 1
                            z[b] -= 1
                            v, l = pos[tuple(z)]
                            if v not in take:
                                continue
                            x, y = hop(
                                (4 - p) * (p + 1) * q * (5 - q) * take[u],
                                4 * take[v],
                                s * h + 30 * k * l,
                            )
                            X[i, idx[v]] += x
                            Y[i, idx[v]] += y
                X = np.tril(X) + np.tril(X, -1).T
                Y = np.tril(Y, -1) - np.tril(Y, -1).T
                H = np.block([[X, -Y], [Y, X]])
                mult = (1 + (m > 0)) * (1 + int((not m or not h) and k in (1, 2)))
                dim += n * mult
                A6 += w * mult * trace(H, 6 * K, True, True)
        assert dim == 5**6
    assert A6 * 100 < 187 * 60 * W

    # Auxiliary scalar and vector reduced matrices, one entry per allowed pair i<=j.
    spins = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4]
    Q = {}
    C = {}
    q = iter(
        [
            -1864026,
            -465952,
            18971837,
            -17065534,
            -1009742,
            -3001740,
            5646099,
            3053137,
            22048054,
            -6972126,
            675175,
            535940,
            21908918,
            -1299972,
            26718799,
            15193253,
            -507106,
            42701692,
            38191498,
        ]
    )
    c = iter(
        [
            -5710372,
            -11921022,
            -4157742,
            -785631,
            768245,
            -5715287,
            13231493,
            -3738175,
            -862479,
            3678205,
            -2166317,
            408138,
            6834761,
            -273776,
            2758600,
            599724,
            -4654448,
            2181599,
            -368508,
            -2464855,
            -1456846,
            7031559,
            715187,
            1932397,
            -2526634,
            770983,
            8758190,
            -169795,
            246270,
            -1281982,
            6234698,
            1934558,
            1461448,
            4700222,
            -851408,
            -1744441,
            5690159,
            -389923,
            3912231,
        ]
    )
    for a, i in enumerate(spins):
        for b, j in enumerate(spins):
            if b < a:
                continue
            if i == j:
                Q[a, b] = Q[b, a] = next(q) * S // 10**7
            if abs(i - j) <= 1 <= i + j:
                C[a, b] = C[b, a] = next(c) * S // 10**7
    assert next(q, None) == next(c, None) == None

    def mul(*args):
        x = S
        for v in args:
            x = x * v // S
        return x

    @cache
    def cg(i, j, J, M):
        # |J,M> at left magnetic m, right M-m, normalized by a common positive factor.
        u = i + j - J
        d = {2 * i - b: (-1) ** b * comb(u, b) for b in range(u + 1)}
        for t in range(J, M, -1):
            a = {}
            for r, w in d.items():
                l = i + j + t - r
                if r:
                    a[r - 1] = a.get(r - 1, 0) + w * r
                if l:
                    a[r] = a.get(r, 0) + w * l
            d = a
        z = {r: F(w * w, comb(2 * i, r) * comb(2 * j, M + i + j - r)) for r, w in d.items()}
        v = sum(z.values())
        return {r - i: (-1 if d[r] < 0 else 1) * isqrt(int(x * S * S / v)) for r, x in z.items()}

    def Z(i, k, m):
        if abs(m) > min(i, k):
            return 0
        return m * S if i == k else rt(max(i, k) ** 2 - m * m)

    def P(i, k, m):
        if abs(m) > k or abs(m + 1) > i:
            return 0
        return mul(rt((k - m) * (k + m + 1)), Z(i, k, m + 1)) - mul(rt((i - m) * (i + m + 1)), Z(i, k, m))

    @cache
    def dot(i, j, k, l, J):
        a = cg(i, j, J, J)
        t = 0
        for m, w in cg(k, l, J, J).items():
            n = J - m
            t += 2 * mul(w, a.get(m, 0), Z(i, k, m), Z(j, l, n))
            t += mul(w, a.get(m + 1, 0), P(i, k, m), P(l, j, n - 1))
            t += mul(w, a.get(m - 1, 0), P(k, i, m - 1), P(j, l, n))
        return t // 2

    @cache
    def end(i, j, k):
        if not abs(j - k) <= 1 <= j + k:
            return 0
        m = j if j == k else 0
        a = cg(i, 2, k, m)
        return sum(mul(w, a.get(r, 0)) * (m - r) for r, w in cg(i, 2, j, m).items()) // (Z(j, k, m) // S)

    def side(grow):
        labels = [(j, a) for a, i in enumerate(spins) for j in (range(abs(i - 2), i + 3) if grow else [i])]
        ham = {}
        vec = {}
        for j, a in labels:
            h = []
            v = []
            for k, b in labels:
                if j == k:
                    u = Q.get((a, b), 0)
                    if grow and (a, b) in C:
                        u += mul(C[a, b], dot(spins[a], 2, spins[b], 2, j))
                    if u:
                        h.append(((k, b), u))
                t = (end(spins[a], j, k) if a == b else 0) if grow else C.get((a, b), 0)
                if t:
                    v.append(((k, b), t))
            ham[j, a] = h
            vec[j, a] = v
        return labels, ham, vec

    def moment(r):
        A, ha, va = side(r == 2)
        Bside, hb, vb = side(r > 0)
        total = dim = 0
        for J in range(13):
            for p in (1, -1) if r != 1 else (0,):
                idx = {}
                base = []
                for a in A:
                    for b in Bside:
                        if not abs(a[0] - b[0]) <= J <= a[0] + b[0]:
                            continue
                        z = p * (-1) ** (a[0] + b[0] - J)
                        if p and (a > b or (a == b and z < 0)):
                            continue
                        d = 2 if p and a != b else 1
                        idx[a, b] = len(base), 1, d
                        if d == 2:
                            idx[b, a] = len(base), z, d
                        base.append((a, b, d))
                n = len(base)
                if not n:
                    continue
                H = np.zeros((n, n), np.int64)
                for row, (a, b, d) in enumerate(base):
                    sums = {}

                    def add(x, y, v):
                        if (x, y) in idx:
                            col, s, l = idx[x, y]
                            if col <= row:
                                sums[col] = sums.get(col, 0) + s * mul(v, rt(d, l))

                    for x, u in ha[a]:
                        add(x, b, u)
                    for y, v in hb[b]:
                        add(a, y, v)
                    for x, u in va[a]:
                        for y, v in vb[b]:
                            if (x, y) in idx:
                                add(x, y, mul(u, v, dot(a[0], b[0], x[0], y[0], J)))
                    for col, w in sums.items():
                        H[row, col] = H[col, row] = (w * B + S // 2) // S
                total += (2 * J + 1) * trace(H, 3 + (1 + r) * K, r != 1)
                dim += n * (2 * J + 1)
        assert dim == 49**2 * 5**r
        return total

    m0, m1, m2 = map(moment, range(3))
    y, H = F(94, 100), F(1029, 1000)
    defect = F(m2 - (H + y) * m1 + H * y * m0, W)
    assert defect < -F(1, 100000)
    log(
        "A6 upper in millionths",
        -((-A6 * 10**6) // (60 * W)),
        "auxiliary negative margin in millionths",
        (-defect * 10**6) // 1,
    )
    assert H**6 + F(939, 1000) ** 6 > F(187, 100)
    return H, F(939, 1000)


Q = F


# Bounds on positive powers. Unit = 2^-104, exponent mesh = 2^-52.
def rp(x, j, up=True):
    assert x > 0 and j >= 0
    M = 1 << 104
    d = 1 if up else -1
    e = d if x >= 1 else -d
    a = -d * ((-d * M * x) // 1)
    b = -e * ((-e * (1 << 52) * j) // 1)
    y = M
    for k in range(52, -1, -1):
        while b >= 1 << k:
            y = -d * ((-d * y * a) // M)
            b -= 1 << k
        a = isqrt(a * M) + up
    return Q(y, M)


def eu(x):
    # exp(x) <= (1-x/2^64)^(-2^64).
    M = 1 << 128
    assert abs(x) < 1 << 64
    y = -((-M) // (1 - Q(x, 1 << 64)))
    for _ in range(64):
        y = -((-y * y) // M)
    return Q(y, M)


def purity(p, j, h=None, r=None):
    assert 0 < p < 1 and 1 <= j <= 2
    if h is None:
        assert p > Q(1, 4)
        u = (1 - p) / (p + rp((4 * p - 1) / 3, Q(1, 2), False))
        h = u / 3
    else:
        u = (h - 2 * p + rp(h * h + 4 * p * (1 - h), Q(1, 2))) / (2 * p)
    assert 0 < h <= 1 and u >= 0 and p * (1 + u) ** 2 >= 1 + u * h
    f = 1 + u * rp(h, 2 * j - 1, False)
    g = rp((1 + u * h) / r, j) if r is not None else (1 + u * rp(h, j - 1)) ** 2
    return Q((f * (1 << 64)) // g, 1 << 64)


# (even length, upper bound on n*a_n in millionths, transport time in 1/10000 units)
BRIDGE = [
    (136, 868200, 0),
    (148, 667800, 423),
    (160, 528500, 10438),
    (172, 426200, 14686),
    (184, 350900, 17644),
    (196, 296200, 19910),
    (208, 257500, 21705),
    (220, 149400, 20453),
    (232, 115300, 24321),
    (244, 92300, 25794),
    (256, 74300, 26505),
    (268, 59900, 27036),
    (280, 48400, 27496),
    (292, 39100, 27860),
    (304, 31720, 28243),
    (316, 25850, 28582),
    (328, 21220, 28921),
    (340, 17580, 29248),
    (352, 14730, 29567),
    (364, 12530, 29911),
    (380, 10380, 30461),
    (392, 9230, 30740),
    (404, 8390, 31126),
    (416, 7800, 31538),
]
N0 = BRIDGE[-1][0]
A0 = Q(BRIDGE[-1][1], 10**6)
def million(x):
    return Q(-((-10**6*x)//1), 10**6)


def cap_check(H, q):
    n, aa, zero = BRIDGE[0]
    assert zero == 0 and K >= Q(476124, 100000)
    A = Q(aa, 10**6)
    u = Q(37, 1000)
    assert u - Q(23, 4) * Q(4691, 1000) * (1 / (1 - u * u / 2) - 1) > Q(1849, 100000)
    r = eu(-Q(1849 * n, 100000))
    s = eu(-u * n)
    assert 0 < r < 1 and 0 < s < 1
    bound = (H**n + q**n) * (1 + 2 * r / (1 - s)) / (1 - r)
    first = Q(23, 4 * n)
    bound *= eu(-Q(23, 4) * n * (K - Q(476124, 100000)))
    v = million((bound * eu(-first*A)-1) * eu(2*first))
    assert v >= 0
    log("initial", n, float(A), float(bound), float(v))
    for m, b, units in BRIDGE[1:]:
        B, t, j = Q(b, 10**6), Q(units, 10000), Q(m, n)
        assert 1 < j <= 2 and m % 2 == 0 and t >= first and 0 < B < j*j*A
        z = eu(t*(j*A-B/j)) * rp(1+v*eu(-2*t), j)
        v = million(eu(2*t/j) * (z-1))
        assert v >= 0
        n, A, first = m, B, t/j
        log("bridge", n, float(A), float(v), float(first))
    assert n == N0 and A == A0
    return v, first


def inv_bound(a):
    assert Q(1, 4) < a < 1
    return (1 - a) / (a + rp((4 * a - 1) / 3, Q(1, 2), False))


def both(p, j, h=None, r=None):
    """Lower bound on A_j(p), or r^j C_j(p) when r is supplied."""
    if p > Q(1, 4) and (h is None or inv_bound(p) <= 3 * h):
        return purity(p, j, None, r)
    return purity(p, j, Q(1) if h is None else h, r)


TESTS = [(1064700, 33800), (0, 36000)]
# Executable lower scalar block. Uses only rational enclosures inherited from Part I.
def lower(x):
    G = 1 << 80
    return Q(min(G-1, (G*x)//1), G)


def root3(s):
    # Upper bound z in [0,1] such that (1+3 z^3)/(1+3 z^2)^(3/2) <= s.
    G = 1 << 60
    l, r = 0, G
    b, a = s.numerator**2, s.denominator**2
    while r-l > 1:
        m = (l+r)//2
        if a*(G**3+3*m**3)**2 <= b*(G**2+3*m*m)**3:
            r = m
        else:
            l = m
    assert a*(G**3+3*r**3)**2 <= b*(G**2+3*r*r)**3
    return Q(r,G)


def across(p, s, j, finish=False):
    # S is the spatial moment of order 3/2. Keep time order 2.
    assert 1 <= j <= Q(3,2)
    if not s:
        return Q(0), Q(0)
    if 2*s <= 1:
        # Largest probability at least s^2. Here u=s^(-2)-1 and h=1.
        if finish:
            assert j == Q(4,3)
        x = lower(rp(p,j,False)*rp(s,2*j-2,False)) if p else Q(0)
        return x, lower(s*s) if finish else s
    z = root3(s)
    t = 1 + 3*rp(z,3*j,False)
    base = 1 + 3*z**3
    x = lower(t*rp(p/base,j,False)) if p else Q(0)
    if finish:
        assert j == Q(4,3)
        return x, lower(t*rp(s/base,j,False))
    y = lower(t/rp(1+3*rp(z,2*j),Q(3,2)))
    return x,y


def advance(p, s, w, B, j):
    # A larger time at the same base width.
    if not p:
        return Q(0), Q(0)
    h = eu(-Q(4,3)*B/w)
    return both(p,j,h), both(p,j,h,s) if s else Q(0)


# Width interpolation for uniform coverage below the asymptotic regime.
def cover(row, times, j, goal):
    assert 1 < j <= Q(3,2)
    for h, (p,s) in enumerate(row):
        if p <= Q(1,4):
            continue
        r = across(p,s,j)[0]
        if r > Q(1,4):
            u = inv_bound(r)
            if u*eu(times[h]/goal) < 3:
                assert 0 < u < 3 and 1+u*u/3 <= r*(1+u)**2
                return h
    return -1


def mesh(n, v, d, tau, V, goal):
    assert n % 4 == 0 and 3 * n <= 4 * goal
    ratio = Q(17, 16)
    step = Q(17, 16)
    assert 1 < ratio <= Q(3, 2) and 1 < step <= 2
    times = [n * tau * step**i for i in range(80)]
    last = None
    w = n
    count = 0
    part1_ok = False
    grid_rows = []
    U_tail = None
    for i in range(90):
        assert w % 4 == 0
        W = 4 * ((ratio * w + 2) // 4)
        assert w < W
        row = []
        row_U_min = None
        for h, B in enumerate(times):
            if not i:
                b = B / n
                p = lower(1 / (1 + V * eu(-Q(4, 3) * b)) ** 2)
                s = lower(1 / (eu(2 * b * d) * rp(1 + v * eu(-4 * b), Q(3, 2))))
            else:
                p, s = across(*last[h], j)
            if h:
                r, t = advance(*row[-1], w, times[h - 1], step)
                p, s = max(p, r), max(s, t)
            assert 0 <= p < 1 and 0 <= s < 1
            row.append((p, s))
            if w >= 2000 and min(p, s) > Q(99, 100):
                r, t = across(p, s, Q(4, 3), True)
                assert min(r, t) > Q(1, 4)
                a, b_v = inv_bound(r), inv_bound(t)
                U = max(a, 100 * b_v * b_v)
                if 0 < U <= Q(1, 10**6):
                    assert a > 0 and 1 + a * a / 3 <= r * (1 + a) ** 2
                    assert b_v > 0 and 1 + b_v * b_v / 3 <= t * (1 + b_v) ** 2
                    if row_U_min is None or U < row_U_min:
                        row_U_min = U
                    if not part1_ok and U * eu(B / goal) < 1:
                        index = cover(row, times, Q(4, 3), goal)
                        if index >= 0:
                            log("terminal", i, h, w, float(B), float(U), float(U * eu(B / goal)), count, index)
                            part1_ok = True
        grid_rows.append((w, row))
        if part1_ok and row_U_min is not None and (row_U_min <= Q(1, 10**10) or i >= 44):
            U_tail = row_U_min
            log("staircase_tail", i, w, float(U_tail))
            return True, grid_rows, times, U_tail
        j = Q(W, w)
        assert 1 < j <= Q(3, 2)
        if not part1_ok and 3 * W >= 4 * goal:
            index = cover(row, times, j, goal)
            assert index >= 0
            count += 1
            log("range", 3 * w // 2, 3 * W // 2, index)
        last, w = row, W
    return False, [], [], None


def tail(goal, v, first):
    n, A = N0, A0
    j = Q(3, 2)
    branches = []
    for a, b in TESTS:
        d, t = Q(a, 10**8) or j * A, Q(b, 10000)
        assert first <= t and 0 < d <= j * A and n % 4 == 0
        V = million(eu(2 * t / j) * (eu(t * d) * rp(1 + v * eu(-2 * t), j) - 1))
        log("start", n, A, v, first, d, t, V)
        ok, grid_rows, times, U_tail = mesh(n, v, d, t, V, goal)
        assert ok and U_tail is not None and 0 < U_tail <= Q(1, 10**6)
        branches.append((n, grid_rows, times, U_tail))
        n, A, v, first = 3 * n // 2, j * (j * A - d), V, t / j
    assert n == 936 and A == 0

    # The two asymmetric purity caps of Section I.6.
    c, z = Q(2147, 2000), Q(1, 10000)
    assert c < 3 and c**107 < 3**7
    assert (1 + Q(2142, 1000) * z + 2 * z * z) * (1 + Q(1071, 1000) * z / 300 + (z / 300) ** 2) * (1 + c * c * z * z / 3) < 1 + 2 * c * z
    return Q(1, goal), branches
def unpack(bits, n, stride, data):
    """Base85/XZ, least significant bit plane first, signed zigzag codes."""
    import lzma

    assert 1 <= bits <= 60 and 0 < n <= 150000 and 1 <= stride <= 16
    stream = lzma.LZMADecompressor(memlimit=32 << 20)
    size = (n * bits + 7) // 8
    raw = stream.decompress(base64.b85decode(data), max_length=size + 1)
    assert len(raw) == size and stream.eof and not stream.unused_data
    planes = np.unpackbits(np.frombuffer(raw, dtype="u1"))[: n * bits].reshape(bits, n)
    codes = np.zeros(n, dtype=np.int64)
    for plane in reversed(planes):
        codes = 2 * codes + plane
    return stride * ((codes >> 1) ^ -(codes & 1))


def table(keys, values, rank=True):
    out = {}
    i = 0
    for j, r, n in keys:
        v = values[i : i + n]
        out[j] = (r, v) if rank else v
        i += n
    assert i == len(values)
    return out

PACK = {
    111: (
        [3, 7, 6, 4, 2, 1],
        unpack(
            21,
            201,
            1,
            (
                b"{Wp48S^xk9=GL@E0stWa761SMbT8$j-~tZ;`v3qikdfG6!1X?%W|I!z7|byRU$yJ?#u999gc7l#7t!RT8l`^QAqWWDC^wG?l+WZtycDr9?(~Dk;E-SZcd#g*3iL-IdRXkgiF~76$MBgS9jPUNxB2p(Qv7S4!DxQqnXsH?acQ#f!r#v~5x$`hI3#?^@H}wg|D@gTCq>hF=sB%*VuEiWWdFRx4LKRaGt!P}g*_XQiLR`7Ws<g6lgtE-h0n4|eO~4IgpB1pc;D)muf2D#fF<HWK{SX)@*{h=w7Xre#AiOh0XSv%Wdzl7L6@GZhZBx%^-vj|WoH>Bck!kj*$k~jZ<HFSMq(|<zuzVNaPetR%NJq-RWbX&{r)*SH?~8>VNKBCM=LBRfc`8Ux3Q#sfc(%7r*5U{E9o1kPUA}cTw0U&RrxoK=VoQ}87i#=J$gYArM464&?$&*@`+MtHX_eMC(d6LvQVCq_f<s;Wy+W|i*1<4x5A7F#g`mxB4UKyM^I_fN)&&7qH5{(<#-r|A_(}w%2|-$W_XFa)ZHPvkWOyB>4tc?vKZ*t7wCIG-VaGIjn#cP=#2JRgoK>4!1rue`Rf<m!y#@SL3mHSqpx%g>9#e5Y)?Glzrkr`{9}^-CZQGipL1dXIL(}dqg;AXLEn*^6CiCfjXQBOCsTTi#X=$s000001@lf73yREX00EZ-kOTk#o*n;;vBYQl0ssI200dcD"
            ),
        ),
    ),
    280: (
        [7, 16, 17, 12, 5, 1],
        unpack(
            21,
            1332,
            1,
            (
                b"{Wp48S^xk9=GL@E0stWa761SMbT8$j;0>q?^Z)>RE7zDvaNG1mqDD%E7Uo?<Kel1P&E5tQeY=u#{NU|pHONnH7KKt)FM><&yP=h^eL;+p_y+%wBQzl@Za<ygcAiq_dR)d%Q@bL7C@L;*NcgnV<041Q7IMLE9CqC&zM*$aHf_+>llhmx;rjN`tXzEd;R9Ly?N#Z3)>X|a#y||wuHTO(08N+^n=lbLub>?)f<i4nOk%QO0`a=w8;qp`$P`LX^e9)m*2+6*xQYEYHDi+wCrwu@uV7f1!B}27nsZR-=a+o6AJnp<?GJFk-R^fr?Vr`||3Byeo`zX0<c%*6Y9Ni2`mx5gH<*A!*zjEnG}K%ikC4FFZ|+pV+jmt{%GQr%8l}bn3tRG0x3UUPr_0zg%{8jJsEG(LHlq3k))196Mu%&C{lo)2)jfhaP6XS3I<8+=xoUvb0S&yf8?RJI7U<C3Q$EFpWoEP5LUw1@X*puB%EM9oWd@%Gog+|<K)Ni^;GaVPl@$@1m%$CR%c=LTDD&sF9V^}O*nhJ1EqsokK>su22If~9S|@qyNpm~|%k;<RQm^*F9@Kb=^bIzQ7EY7=Q|Jh69IdcJ$kd?I?t`sDi{V53Uhlf{pJ6;Z>HLphswQXQt+sA`ac!3u%@`RPI92G9SR6dsC<rQBDCbGU9ux6SQCPQ#vkBW_y^nyAhdI4JK`b5ZuU!c@GGwDPS0&EvapYU()W02ja*nD-5!}I`_Izsa-ZNvN9d<m+Ky@jzB4$=@YZTre)1P-G^#fo!530ByA<D1kOOh`zWbzdbvWNyg?z3N3vf5CTpjwO|1Hs-d^x~u_Wxabh#1J1*MbHNlEwaP;q#=0~9=yhE%uB9Ve`DsbMejpuO@t5YRRklkmcdcfdv}F*T@_W)^o|yJ5>NS|AY<b<hd8>Ts`Sz|38zI+F}n<BxIzwJcCybv&TDb|P#famKZ!bb#7(*b65!lqK3O%!+l1PUID;Y8ju;j7KJ9irix}%5t^e5ugd_2h>0)Fk2z1xE&OqXdf|(v)`e*KE%znBGjpiqlv;n78AotepY{aRS<dB$Q5t^<xMPPqUA?Au**HD=Y&^y0T;CU{^xK=p-#a3ZXt0jSSpSvFsDAg2JN*7JFwM;lt?mtNUG&grO-Fi1}6wStMi1&0}zh~>ZvK7?ksn$T}U5r@(eY=RQ@JF=pzlP=l$4sUYzl-aLifpPEhS=Ba9TVQ}=Fp}BShdhTZ5XCE*&(LE;djYpjHq#QDDPGxIs1*XAvBSh$>#Ju+zwiy*4L%{sTrqq@tk!3RY3oJ9Ryv^#_Sb~;zMXk@@DtaxYil&04;{ZkKy$m-n?g?jRkHNxaN)pcFST#|E+Py|M<kut|TqNV;$dOQ<9dC&<4piNKA^tRPcGdqhBU%DAySofGD@0g9UD~>g<w8-FE-YHi*EObiR9xmTQ4D9@%F^i#eJa;Vd1ew!M-}XN1HBU@=F>m}mM)mC+m6BJ2N@eN7T8t^H&AKr6jlv<8DLP^r4BG&CtJfo!c*"
                b"kC<MX$*|%OM3C>>a~+%r5vD`yu-4xzMX1itP_L%rMI8ewD~dclT$rd5WEK4WfVeu@SfP6`^frVl1@Lx2V2VA7(wYFSI@7|ebRObodQ2ZyP>jL?aI1r!nDycJ4mj5@I%QVp6+q{VN8|QYJBU5aMN2IVeT89U3bbdqjzuLwv@AIVb3ZS`3Gw`n^TQDo8WTaC(jXgu{%wxIa`eu9Y{>W&^V})>g_Qf~i~c*6;{Tjwe68Z6jl!X-3-RC~1ExAp6uT5|5!%+Pj@yn2{eWC?YEm#gZr(&Fc=CPb700$tzLeo+UZFGZ%2WX@1g5KlPy$!29$qFcx}MpRNcL9P6Jk;6Z1PE1<n8*r^qYq)DsUnlk;A-qE)@)3;U<q_JZN%;pY0r)Xj1<`eJTP~<VUqtQ;o+1Dcd`SFhC&2-Sc57*hdF>;WoIQhKj^1uC}a}jNQl*<{ljknbsoo*uJunf0qEWT^5QTnjq|^kSF6-U@0}EvJjmn2yDE9152@PBVLB1z1}$vSB#V*11ycW%F^;l)ieO1JJ;vX+#2MBAd?m*X;{q|-E`-O)ZfX}VTGudz?coT(d00OfBQ9DRkg`Yjl@jBwUoKuM7_R_je1ci%^BtLBr1E<h}?OSw9@(eZ_IOFx<RBM<Jk!1xH>Q(r+%Obte+DFJSx%vlD!I<lU{)471Y$=V;?oC-ga%V%<jY5TevY$85NAMMtxp`FS#*L*|LGR5BpBjiGGNT50>7U8ouXAZHo&i?0cp0=>WOUcl^b>Ws*6SVU@Dll*on1j63P7l|Z}#H#0xe|KpY_WI*Z5JPBoA(p<jxZT49onKO9ez@{%e@GmrMgJ}-K3SeI$7fqV_CCHcf6USQM`6*1lwg!bU1V&z+yK15Y=-1E1PlR~<Jfsakb&f0!QRcxj)hQj!;FVTHi*+7@LQmN(Oj62%bz7jm;~q2#d{r<zo$cqNgYB$_skT?I=Dlw<nEK6eIlKnH^zSIod>ArM6>ID7-b_ehCp8ax^WgMB0ew@U<H3QUDhi^Lg{5OmfvWonV%iIS6cDm@KJzDEVz?5?O*PxP_It<&_tK8Q^<=>KK50GmClJDH>bHCU0~Y(N&=Y&4$KhZTj)V7HWMm(>m)&vW*hp^u>GK3=6)P03@~UK0xLzIJfkU+Xgu90~N7ywod3}TJ=!Rd{@Wa1XAZvXw8+n)Kv~UB^<iD@F9DBw3?mv6LrFBJ8x_OTYS4cj~wM7Q=2@-0V&~yuzqBrZ+J9x~hWNC0O&SUhvL+PE*{B22TGn&@>dzE&MYg5fRb0$JOnahTXLVUhzwU|)>N>51E^H75qgw#H@Vgj&}IH45h9NQ|Wk9syS9nZQVHbtv5`RWNEE`=&*8LN(jl|_g5s&NXF>r}9id})i3=7>a{B|qs%>WsADIL=;~FG@DM6BR_~)h|Za5b$W7t0sw^X!fwuwFCBxkM1uSFw&1lm=&09TrO;Lb@E@ORy^_*ke<2Y#r2ux`2Yng8H`=(wB-PDtI7l*HwFnCtLNJcnkIIaJ6$#Y_Qbpd"
                b"`0qzh8UG!y;_4hB_}iq;soS!ZX`P|Ku==*7hh0#(zi%k|5_F&U_QEEihD2rX_lKHdL&M;l!|(jYJIWE!G9mZ)?NhONHK3_p{+U-hl(%-Rn(f>{23=^(*HdNy?w~BK#yVV2WO3U`n0rlEVdl&%222p?c{0JBH%`V3RhtMfybcu=alU1MoE9qYBQ1kA{_D5|Os@p3H`ciSrYh74Avs6D0~Nmxx{c|Twb=TQ39wPlr`P+Jnq`((c5`KM<C^=*h(H+2FU`>y-a7m_@%)BXXYHvej|K-#^$V`(G;`;W$I{Ml?`nRe7+?L9FgxGNU&`XDa)!7%lLiQ;l-UfM5tZJ)Y%7Dwl1MIW4%V0MPi?JOh%7jCi~m9WV5y6;4QUPkCXPE}KuGRy*}xHsnfmSwQ!ck1o$s*oihvSM0gx5_d>%E<c-_X+ot_NAbeh(uz2CgP6#`7NWq-vlPsuhre^$V{s4bzHv5zyL4#diX15==-A|*?ZSLrJvCLohF@2!~h7b)+cCnCWHl(-T@;j|bty~@5F<-Av#CX1ue5g-B1=3PsRfA#DEwRa_b=o>9C#>sl0Ib7vDpm6)s^(~IhA#;(Yb-?oB>*;`kURgQsRrl$>buo$<`Ajd?8LnE!zg=tCGYnL+#6!gS%^@>=EJkWT`93Y=VrdUYav(x4kTcMB<w@m|7B|vjDuYZ;9p?X!j!WC3Br?E{q>p1Me!hpGc6pUo&fX|`F!II7L_nDi+xw=$K*}^lD}L32HN*}%te`?sZa@GOCFFz4$G7fT?8W_%mOl=)k|EiIlsQrgO=?q8xe3wX3Dpsi3lJb|cyx({l$O3zxovMo!tkt?VOq~ORnWJ$3~n859h4MOwwFIH+5t@~z9g=5OGN+x7c6lrU1jmJ00EE~sT%+Q!vwRgvBYQl0ssI200dcD"
            ),
        ),
    ),
    500: (
        [13, 30, 29, 20, 10, 2],
        unpack(
            21,
            4145,
            1,
            (
                b"{Wp48S^xk9=GL@E0stWa761SMbT8$j;3|M4dH?_qw#KJtax>`w&0wFX5r(gNg;~0;16H<ndJp0QHa&qGJfc8rf1e=7gS`f^Q_C3{bsjk<4mrH+!NP<2y7&m2IB}@dd39#D4X-eF_|mnxs+g4i>d!%RbDulbam>R#^7EX)TONd(Tp+aY9z!1D?xN{r@h}9`n~-`rHS{F1k<qyFa}ba>Ba?&sNo<?3Ib0h{5J_Z62rE384#oH=dK;|y8oR+PCL(`v5wm52C5m5Yr|UtWHf#f^z|D1f2MMxTFv`u=o!PN?nk4->MHH{hf+Q@iMndBfvK)#lKET|Z<2%>@bM&0r_cP0d*OCkv9c|Iwj&s4P!N$&;+n8UAJvMQG6rZQRkl-s{J9tk*qsJ6Bk@L*C2$&<6kK7Z$yJ#XO-HPCC8-n&HYzeG*?}W;7z;2u@kv^nnrR`SpU9A%y8ry+hV(H6Dq^dF==m4E#Sl)y$Dlevd0aAVWeUj@Cy)_x$ea+h<X<}7dl}%py8!0&WYI#e*|2u2c0|(Xj-*^qIBpvsD<-HLkT&$-~XdKr_a89scsV|v@Exp7K>F6Al*X#xC<4=qJfCBbxU!3nJJ0Hm8fHcC8VM?GcFUxT-HS6+ts@k;_x3yGGogpK4yNvLhfQN92?J)Hb(Cj=>bwbGI+9I0p@HV{W@e^A-7wF)*HT*q?M$wJN>vqxF-L|`=sf;syi>}EiH6)!J4`5`z*uXciwaddHF%HmM+5urry3jKvNfog1_{c&W{t!<MbX@^6GuS!v64cpWi`vKN?LvrptrvIKw5a};t1W8xN#;K6Z>O+NQCOKU8+O?8dn!mEvq-xVoIHO3sw)AOCySu~`@D9Z^{;B*4EdmA&Dco<qCj;DQsK{bHrI*IJUm*CffT99vWs76e(Ttptsdz&h-?LtFH<kO9*qcZ1^s1B>RWb>75Q4AsCB`GrnnjThAlv$4+06*^*DYDanAXtZR;~U2vJ=g*#7(mypPvD9bGaG1)ach`4goqs3H3Ob*P1%pU82CbJb5blg<HBWr-_}#^0~BK~aM-EKjUetZ{!=(8r|69*8ReA;tN2xpY(am+J%0bha3IMDrq7U&#6<8{>W9c&LE6V23$il(+w+koq(g#q6D)q!7HQ3@G_KC~tY@uZ1*L3cX0OVl7gOTBa<#^o6n;bSRz9O0BuJVoVm=l4U_DAgIoo_#$A~{BwzUV`pO!lfUml|C%y3yHh#;z!2JmhMZx|w0rnFoxk436hXyn(5f%!_Q0yIrWG<Su^}MR>0Km^W_*sJs414}?5vYoF^t(mk1*62MQ2Rmg$eg(PpL8B?GNC$a^I5NwV>GN6QnIdgqFG+M_bpm$cS^kf#(a9tD6-op=<FPYTRb=a-2wuKA$E%*==3XnXq@Z-AJMDlm)?kU)*8m&F_4nd=@#L_n2?W4dYl7?v+zBO!dt-Mmpo<)Y(Op$hs(VXiIU(9Eu^~SEZA)7Fp0L64*U9Oi}SW8GvK3J7PrJLHQ3A02=NLo{o`n?6Svr"
                b"{OQ9SD`I;U-QiC~p{D;Gfs0x!mhLt5M&V36oIkuk(B&z;m*Docom{U6;)aDWn&E$va_$wjJ*u;C0g)9>Hdc*3$H}m*s@&KBc&6ik*KNI${18OGkF9^$3~Tl@ow9a9p29T{9Bm$1?C=wewd&GH=s3h6t*%7marH_{75eCpHwGTS;(kP}iHCMSow*~%L<pX@ACE$*<}6UpJV`u_%x()uS41H?as+_;L;-l_AD?Jn_TXZAk|bEKRIfl+a=!*7lxn(XX-y3mtM&<OaVrP0|Kfzg-qpTHU<B;9>`SbFb&mmW8CQz@FhGeQOL&va&0m?k1;$p<+`Ic)OcY(vCbyKt6VLo$x{KceOMgid=sIQ^$txs~+69Ky0vo^A5%TMwGZ~`!w1PRFx)vqZW7Tb-O&|f4Q|XhgwYG$}_*ti@q$mmBL*pY&&vcJ#$WiTQS8o8#eg;qXD)K&}#km}<*w^Dr;a|M|8NoqKw;8p9>9kr=v*=lFs}No?#2?JE?+Ncqd(F+<M996ql)nguXaH4#)Wnh1@C--yT6Hb7Wv(u){@9<(brUyXL@v|E7YPG_@jhUXFv6!vapcPWc6*6g(9G2E8lM&Ce>$&q7b}6IG8ldd)Imf_e^3KbD-!~Z$WQEKmfqz>H>+*}gaEDZTQOh6lX^PU@0DTRC|XM!(YZLfXlI}T!#9=iu>4$koZ}yRb({H=X*?f)7<jv@C*U^wn5k46JyhvWuP_nQOEDz8036}z>{Gktxw60Ug1eWXztqDW6*6utGZQQVVW8Ydhi#ODjrF87Jy`9YMT7g=P4VmK0~yy%0w;(K-th}bqkp`N`W=ar{cCuviswVRq`|^9+~${Cn^*<6CgJX`6fV+OEgTpu^!GH>M?9l$ykoZ%(8ocls{C6th-GJjYaz=sBf#okraSI2y5su|I?pz0IuVJ7YuHhZScX$1_Lf=pivRGckx5c0241A%QTTNh<$p6s$7%u%eehLXYq>BSE7l+^u^I?l*d<>pEujv6<PK*R{i*p9*7Lio)Ug(tOFSoug~PEGv6PR!&}9CnOY;gkK!&EITKrg|bx5$~JW%n05f00@uE2#*Lad#|CPxoJ-e9eo))h|WUg=%%+k$_-{{7dbG7@b4Ji5RnsqKUfayXyF`p>K-b^s+Hz&v3y1RVpNq-Ea3t|d3bAK&`xpZwD_OnBi@CN#&M^9eGKKKS>J(1W-;biPiC_;+CZ8c9Y@;)RJ%8K8#LDbZUqdI?3ROmQ~Y3O1HhzlbgU{pu7v1UN5(DH>G<0w_tW`Ljp1*H%kxO2yEdH~dU6tG<7px-yh9?wD+}Y7XTgKt%2lDXU8D|LTC@x;qj#wIS@)XP+e^HwuM)oFE<jhW)alwiAcTqcku%F7bsr9-n~Fqj1k(6v6{+pL6BcT4TKLhF`ImMh+u?=S0b)$9t1c8)66S0y|Uz&n?!N^5p!s2)=FGOUt5v?15q84ikb3S`T>UI+cgZm16f7&oCPNFKRHwA{=8vkIitA8llmXP)#+hIG=r-tJf$^)RcB*"
                b"ml|^h%hW*;+YXF`>UBjVwMkBu64spP0}N;|O1TS%vM~a(zs|(<3*kO0Z?l2}*GmemCfNp`4ye5wso~a6y~9~Hfb`*ZtyN9v={V&WU-RDYvgJ@RRNH3~)Z|vJb5*zM7fD%tMv+g$b5r*&8|x>IbGu2kN_?u;;cH9tSf1=*1J9It?}<_;r;ZES2=i*U<fS>XFz)Kk|GflUP1Wkm(6v(~Z$1tVu5>QhIhYHTGEvGD;Z%ndh<g1Muy3jq*<ix&m}UEcE?G-<6mXxEI$7$iId8=6*|!K~dv+`>&yD&o!#CsSAP=yWUs!g45q?ZmUnSy|Bugr391c#H$88J!iPBwnFagox_2U{oOJpF`#=MmiohkvnEDfA{11TSXIa@2#fxg?ww|sf{l>{@H728UPRs8IY>$MG<$unv*J2R1^no`~uR_WG(`YuNX!VNJ5u1{z|aO%W4k5@1&=CBDd8MOk(^U{Z!3yZUkK}GMuAZph!k5>UZm*x?XvPzLPd~E$aA+AT2u$M7}r=Nk6($}jZrV@64ZCGxq+J4fTb7Vl5-dk;%lScG4dn`<@2*A@cmodj5SwE@8`DR1e-3{+~E3p=#it~_(6rFn2MRj$fLn(!9bq3m`lo6!2Ed~&uNgT*DLs3ZUcGl&1eD=D*3yGOvkYTn<4FVR&`zX!U9+dH@wPVpY<AY;K+JD?jciA!<iPY75z8h{SQ}C(4$W31j=$vh2%e0caQY<JI+fAf-hlU;q=`W@|Y{RLqa%OQH!8JX7u}uhL@wR}I8#M^4I3Fu~*J5z;ZJ9VU{&}a~Z5_sH-YIJSSN58^)LvW-nP?E=SxuI+wm{^0<euqUs+(_D@v_P&|G`pGmJNr}e|fL~KJ&;452*Vn#{>vg%mT1{%v7$jVJ1m+&4*cEwu$CBIC%2dod$rat~ezxp$YxE)oUQzmu>o#)wBL$--s^3Z6!DdO1D~UIDLk(eP+^gQDFP`%nQ3WE}dR*F}<*4t1ULpEO|fd$!LQtD-bBkxHvY&N5$;Hxi{LY^69+y(^bKveDuuXN1IRldX#fItI}OCQNXf?jK=bYrQ#mJ&poE>5+dUQFyW!kF^#!?XS<brj_N*X<YHmzinJ?LVLIFcJ@|9{UwAm2bEwV1H%>v;y}hmPkKlH{?&j01J}RbdLPuD`7Y`ggU#Sm;fLX9rC)FX-!>+Fn-Nq^+J)+tun|xaz-7maiW=fK+!SuB!FFDTf*BkqLTpkC9+(H>ixV}?Yt+7*p3}~_~R8t3EN(gawR9ybHuaQFxKaM|{Rs5gx{3#KQ+@-U!<M^$ityM<+ZU5{kgm{=llKT&Zdt;4AIOC}_i9f-ILQ2}EkJ0M)caWBn`m=OY(^t7+wvdSqgyafE!fjaZRaOENPyS*EMM@aq9ewr-m?%vZrhC8Ox%KGj%q>zH#?;dWnzU^ghhyI}h9HA_t*FFSrhIR(%0VZX>nnoKzZ$t33)oDE&ZxA9P)>S_$h3)C(9r6HzY?XHG8A*G<52DQ<(-ES_#gYXhx;jbce9@?Rz6LJ"
                b"VQbk@r#W!M2m9LU*p3QqT`^)43uga_=Y+hkNKfTQ`6RzUlZ{RmEv0-n;pSw~nRLk7sBMy11gd<$L4mSU#W%GXt}Vta>*t%LM{&#7#feF4KyK@ktz)~r_e)bhPIlZQJ?S12Bts^-U6wh1S61fOk(qEgCj#$@>L=myh7fDrj5L*}&I1yDtcbXyc}4<Zu&cA#efee57*gK6m}w1!riTG0!CRCJyz!+U1U$D)<*mPeAAvBRgq8-0;5t$by!#^;vK5<6<D3Zvl&IioXXXB~>U5h|Sw1D*K<#|n?lM~env3)Xv{A=;W9*F0;+{QyC`N*+N%=v4L2+=lp#!iKel~QO8D~P-I3lw*A=v}9GDYEq#@*iIeCJzW`Dau5ny6bdWRae;+uxMNfDN}^<Wyl)Kv>xxL0m`(MU<IfXMLK{`|wpK9-iECBXtIQ>yVBZGIe0}_E5#sODcNt?r&s1JzjxKGxVVss--$a5{+2k-;Hbf)NTHQeg?hkOTP>fob<4uqU6o`!WO;Be)=WB0$muF3->RkJh{a`#5Tk);FA_B!Y68>8qtcJL!id<E5L0R@64&Jy{QHImiyfQInUB7v#e}CbxP2xp>fr@Fa?MsC^}MuqtHbCSp+r)*8bi<#eER0dmV<*LE7m!q&;7Ew4`r0yB~=Fz9n!fZ?iW+@%3-N@=H6{U+i>uG7lh$2_ycyodL3sa)NOyh^_G-#4I_a<jvhkvjl2p=*_LapsGXfJuWTsvko?xQ>=osFLs1Wq;^O6bu&QU<Av?|73)zsqrL&AO-#l;2^0&Ur9STx%)wuBd>Hs;o(jnq<<xcwR`6*K`au+QAqkLwj$%~2tH1t1ge&_6W>fBw<q^@~amk|Lm3v=8kPvL=PA1QFdJG+;)6pO85#k?f!uKZM+RX-i8uFtNcTZKAI%bZR;qN$XNbe|-39(Z==!ky8<}dGK-ZQCQk{Waj?H^+GfYePfgAl7krkf=_LVxy7diy$Zeg;6({XK$6k0p$}u~s|)eH3BGKTdy1JdajMvCFe+75s_vT1Yp@_80s?Dt!%W#&0SP0@y%|P=*O)%EZ$%ol*^0W-C7n6;Ah6RCIo}i0XdtNI?Ib*eBbe(tHvhzJJSil@&nd=EWN{IG*m4#m?q0n|I>rADir_-bCDeX-12&%RhQhOdM2_PwyzVuN!v5l47PKxFA#j=snx6*WeG1jydduD$Momt4L1oOZgd-!s%0z7f0O*2CV}P0~1`iu93q_T+qt-4RAWbq#FkbP)}R&gZENua-g6P>3>xun0?WRF>QnfGZ&w_XW!OqQC^Y%ebChG)MNHO={%5d91E+SsUVh{38EAb8LxF<{~X{%Rzcy)arrY)RTSe!c-3?XY1AO_nZl1O!E}?mgg#VRb7<#5LlNz|e?)0K8y+;$h{oC?-COdvL<c-XTqF@@!b_I(ML-)4;Ciz?)9H***c~8Yb33<?dC>#>Xo@GXGwa2^@g?)GF*Gr}XbDLwlpCjnv^qEIHOx@35BJt{uU-40?%oK}ZaqY)00?J$"
                b"1w#U~ZraFK?^hGK2a>%>dzySXi+7)l>S^_jVe-5-yz4|YHtc*_B4mfF{{bkY)}HPK3~^eWP9fkCl!j^-;0{PM2x?WU(2kspH8Bu+Hb0*1ucR#O=Lt67Q)Wkw-jOjE!`Ju3G26#i!X`|k?}4c$Hqk5+&%ttz=8NN9p`Q;fW!sYE$$#}G0``JQx=~y52?jItNDc2jK~@HT1Z>fWlYOEO$*z4d_gVMxIfD}FvEDE)SN>fkp)bC^o6)Bhp6;?hr1J4Mmj15HMcq?mb7+zvA1pOV2pQzm;tg);PfuZ)N$OV`H_0Lkx4c+eifLD)t8>&&<0cA?RK2Sz`HM~$#t~Rpsv1pk7)jOxmED6az{A)9uPZFDv&98ytV5g1Ht>fumg}Q!Q|-?MCJORT{YBpRInnYe+?>2mRfvx`NG8wanXiS_vqveT5M)Hkq55y<^S2Mo0bh}oyDzKJ<8riW*x=exg(tQn&s6{^iJav&^=8{H$Vahr^Bx=`)&txpHNwwLls{`x#mYW+-YPXtnPabZ&&y)C1Ttpb3NNqEI33fG)*=}W+5ECOlEOQ$1^UE3h*sMg=MwxzMv1~OThs~-oqlwMLDKP>=uDh(VLp^K)&IUVfzY3?o|FIrrgekpn@(i8KaJqXDelD<M+6hh5%R#9OS9+>SMMX6!|o4lRFPh#R@p919K4g}yL4!4y<aR~N{kEHcE@i(@=|)N^|O!<priCOCBN1JvJVcs`$^vQ%?L}?0iS_del5nWVTH>+MKFils$x+h$9V!vh+aiZ2Kz*=bqi26U6u(}k@=SeurJ`d3^|ZhB>^?z>WS7@QHa0<Q}0b_Pcdp7*5U^xV`Oc2YIhE)pLAHTN55FG=ab5a#`i=lw5nS<bL63#a;XcfJ1*3cIKq4z5zxbz|8;o@x(GH7NfFtOG}PN8O2<xk?hx6o&|F-JjTlx6>uqkXd5TwHIZvY_^QaR9)l=_cx(-2f8I4M85zRq+YP%9v;Y7?vkX6G0RxBKno1KBYiddN99wq#WP?2lhst;F7$9rt;O-R~_n_u-QMmSQ>Gr{jRuEVKyM2&u>kfnZ$mKhCr#~gYUKENw?LF#0omx?5{ttR8y-|;OzwHP5ND|ye_{;W>XM58&pg99CPKpXCb0B0I0q(b*46vt{`ozopu%)hR&$uIsI%>;d8c}Toa)f5SejIERRg<kRbI=_Zk*k|mL{bTOnkIHJiE?@3*x}7I=V$5&xII|+xt{ZiOKiWkE$uo!}G@ooGr6vh_oJ!4@ammbV{23j|G0(kv_$)0)asZ9mVPI=95Z+`Id&#{UiOasN<Qs}<BW0pC+?@SvT|d%}Zx&ng#9jf~O&eC2ZgXX`|E~Vl(%!^z@$w%)Eb1{FzX?G`qQoKXIiN8`Be(Imp%Ti^;`AoPS2*NYPigl;RCX2wF>!lrLL2zfgV_ZYbSIzBXRwXi$57ohmMSa8JeMlrfyZw!vx#5&g%6QfKg~o!P<5K<Frk|^N2N-!$?pRLJe)rVI_cP+?^&jF6keOrGKt%~szJ{l"
                b"t=g#luyx+or{O>ULTCxsNMmWko7ORK)3L>3b1)a0zcL4KeQUwRkZ5~MMEKWhp)OTpDdf;mhAd#{)veR$5{CUoC7Qw>Zz2mRqG*UNjhUtEfoC=j1+2>ho;5sx{ss%0Gg%I#ND$|OiqsdAXW(_Ab0U_!-WFeRai^#z1lb)2Iba7m59FPZeK{x_>d|cJ2La2b^J3i9hFACv1D>L>f@o6+0KOTe%yf%-#F0#K$xB`wvn81`>`o`>5vop}Q;bs)@qPO>^;GlRt|ccK)KSn<wmK1XLq0c4qWHmH8Z2fJ*%gFLjfX|KgpjwK-SOrJ!AWL0)>~ZJ3U+V{YSo1%eBNr9=mh@Nego8^nG;SorKcd`Tj5^nA&!+L;ewkQ%NB-5P2v($XN>y6Z0N6xM6n6+p6&6!+^Kp0G&OjrUCcu`Rw@iUmLm3uZSGxn%CZi=sOz!LRvQ|~f<7JkBwUYFbD2<l-o0af>sj?e`)HM9yfdy~FLp;aD2+)Kk|Sl{PbMlgLw&I@xr^^n518T(Wbx4Y)p+_^4uxlfj6DdxSiCuwASLPQaxO@_DegP)Uniseyt`>T*ZPdacdjwAOv9#<uY)@<(C!wX*~IM(OP{y95dk_ovi=F^g^w^2R$U_}PbvhXeYHc>GuI>{BPQK5vfCyr4{~8bg-4~~szEc&J0}}P-QG5T4D^V!P9K}vZLmRb$e749DUKx!GT%wK5{aXL1u4#9F;{R0rxZW%eT_I-MKmYzBu_v8^=kEY!3}iB)4E+z$v@0Rwy7o=cK|}~SDo#5j((wwnU^H~*>5Z+)!JC5D$z?R^8M7i29V%j+dPsl^l9+3xPKPVcH6g<ggN%l%zGe)gOp45@^;r^uh8h_eV<)Tt?H1N0^05b!TpQ31Fc)KXBx&@ih{^8Ni++<;SWfq$fu)KzaUYQ6eT>s--tEk@UrZRU{vR&j#GVj^aR;Gpdvt*6BdB@QbZo>xoe?1f*yiRoth8%Qcep72T*NqJyT1I^57*vgXbAfC(1<fWuCoZES2WmMYMlHFmj3<I;o8}&SG97-lWsEnax?RrhUn5)%)T!k<4lq4;~dcJkxE)qj&Ugnu7)Cai}JJwvvX^={H(T>k?Vo8?5V|7Im_Zw=mYegHP+sQBJ*`%;oZ#J+<$Q`ekU3FyrM3tTN7M?zC%zU3?pT#R$T_72l31I(J`)yJh4{$`{~OSZ<C_2BfhDJQkkEM)RoF&5Jj|GYa5T_J@I4U1IRjtLsC2N(=I<PU62`|0K#jnbElzj&J@*i#~2>k@-wG%ft(~uzCq)K<}(X<hVg<EqL7W!!##ybR<{EH_8%~JIJPOb+#|N1=W@Q0(Ob;c4%+>_6I!XxQL+%?WC8tqXOjBXf-cuuIM}gTti112l@;URhguwWu$`&DHrT{(w~!&{XjUpS9J(*5iLaVs#o&f_gK^Cm`4ioLE|oCwe#Mx`RA5JFZX4O8x-oH-hK1a%HXu=-&o2%-_bYZi3O(59AM~pgM<*HY@mW$pbSD1MM;qyMK7D25elBuHkX-w"
                b"5j7rmYxI3`%$%yrK{#ipL_Iq<$-2?X{KRrS=dC@r5HAX(Pa8AA_aK1JILd}7*eyrvoczok3x9nJk-+?}iDXoEOfym6CIy3JIDwNg%aFg^vtKj5X~#T5mjxG#f?w_?3XbayVkZ&gc?ZG4N15n7V4zK&Lu4@0-<qlKYdwy4-x}f55?yRILW;i#49L#nX0lLS3(Pf+KN>WrX=KOf1Ae=chzA)CaL`XgR)CM(C7a|u=0Sx08>d2k>Xd1jPyJo>k{y&TjQduY@X{f#(lmF02;G3Pcs(qxA13i<f2Zby_*}w?S4RF2(3YonkpVJ#CJ9cGOw&<uwYXuT7aM~iTS><Lth-ba@O#jt`1Wmw<vzaj7{8wJiPv_3km+v-Jp9dykUU?>s;|X=3zzy#q&+f+@}mi*Z0|L0HOtiJKy9A=mT~$!plSO6aIpMVD;ro>!N`bk6QO1nIjRa^Vq;%rurvG4&vM<6=HZ@s_>EAFd2Lh&X?9e`Fm>Oi{gS7$K!>Fp0fY8^?3w#xvJu3@>Xeqdckxp|Xyc#O%<x27qf6d?lwk!eC2A5OEfct{)B^mpK}gP=?*<38<w1PeN>zh#5!l>d%)^F_IOLLY7dmfLg8_B?2suIJuhejObqL;+ME=~(b_wb7P1t;J);!>sa@oWq&EhxZCC!`G5RmJef?b~Z8R(&>ZiHp#f0VFHE==^-`+lvRBe7drVM?n@>{BEN+Mj9B#e~^UtvEKHP|LNTi^i1>@Pb0qgYXHCJ~@9r#D`@=(Y@L{?DukN8;L`KQF7mi{0p-v8*YcuhfR?lOOMs9{3}I6c46k&;98ZkSeHeBH?b7=xos&_GAtZpdF|hc%>wZ(1G`0X2;5+vB`TjuD%;vAxzS-9X+mPRG5@mQ`ZLMtq>fQS_-AmG>GK;<qH=^bydK@;5v}x2=I(q(@^gH!l@XHz>0E?o&M!Hbpltu>Y8XSXS(K6GFEr(O`WOm)`2A%tF25m8`p`P8R;yby_&yaxLn(&c(CWm;7WZIWpMb{#%yBIB*WEQ4=}JktabhxgVS{@Z+$c<a$;Zp5lE?(OByHy14<>LKTP7?LnNqS3veqC}#mj=*61JwI)o%TY3Id+OO)eoW^QKHpy;Q@v^Vya>v4_N=ds8^P`Az9)EjhMDAem|2G*~WtWiG2wdy-LZjN#ZtTiok+-+ClA7i8b|i^Knx$5(K0w7pL_Q}sY|j`y#&L%=6Ly)~aN8Mg}F9^Ba_8x9M#Uc|yNbyZel^oHS36&SMXvpS>ZkN7Z%5L6=18cm`SDN5MgS71OR0cLGauPUi#g9jvmZhDIfjo#Q2`=MQjV+a@Z!Jl>QIG{WB%4SRuz*26p_JGa73$LQG;FH2Bl#NRFr087l`p(fTCcU9>wf#GN0aU^gKPe#85bR}0XPtd!PiAYFs2d<okyIGdya=K5#cp^yT32S~f>K*<3x8#7AJh#%S!hns12YQlC;4~CoJRxl6gCReU)1R?^?Vw+f^t=^*s~U{7Gl9E%~?7yGDT0*7Bs|?hvt%Rl*2Z^"
                b"luKy1bk6M-=(8mgr5=TBG32o=k+mck>Zn|i{;E{ubi^fa6p$jvEuvHznvF~3?mX%wAfDElie^%p$j8wwkrO9M*Elj$2fnxGgUBBE6FjO1xK4Pz1$x8tuttIV0f|L8MWhTs%ZY7az<qxb-9NF8xQKA9L~Qmn-|RShze4Pq_E6%<2GM+H%mwSrOg;L&_bBpE^apkFRS`IoxUdA&+sJZp`V2Hh5`ODbyoE$O$Us`ldvj_pelY0;bl2HpY4;KEVV0~poD(;nmRq59npu_Pk&bg%67QX(#V@BHn5WzHjNL6F+U;v1NC{yU883SWXsq2tWdMV}1#>7h$b>{L5*GFS0%2T7jYl$uTED-}0XcfBB>N$sG-tKDtr@?uiw9qC($J+@bCLg#^`kaDRTLbZ|D0(U=onc;lzzY%2;Jp(eXJQ#TDp+E=LbBALyz)wuhnI|+)v_Vkj--WLKQ1QL*ykqch%@g4Wty^a_>s5;`Ci=P@zP*owWm<(JqDybpKVRYp|0SK_2fxc^$nIBK)}{RV8(A)F2%aRAXK4CS*tW%G;`{8;ZKa8D9ioHJ<`n|L~&6*(K{4kXh$zWB`3P#y<Ij{GfAa9reWNjtu;5Z1wKn4wU5b`V7Je;-3viL-`H^_=8J1wS$lNmkNS<L5xg9t(~=TaL^TA_m6?M5|(vr+%(04{AF}p&SPr1q5_8Nq{e)d2)o6#)R`BYHN!BZ2>hezIX27UD^dY1b;p=T*x|U-j~t3z6uVC4g{8?@(Eytzv5a^Sr39ylW><V~*Gx9X%G0x#<~09MF^))3-m1Zz(y<t-aOWQ-+>;aDP{*q+U6eO1Y3VhH4jULWhOG3rsH6s~oOLNRjRL?K@T<*pjXg#{U~e7Cv?J<*QQP>Q6g}9&CDDw>P_Gxl4+3(WJpcdz{<F!s2uL(Y00EXqfmHwi-<T`ivBYQl0ssI200dcD"
            ),
        ),
    ),
    2312: unpack(24, 61820, 1, (
        b'{Wp48S^xk9=GL@E0stWa761SMbT8$j0q%7G000000000000000000000000000000000000000000000000000000000000006D0O_gF%d+^y|Y$9_bqoavF0Tx|IpOewz(N51xJDwZT-!33mAHg340&`5~ve825*AVH{AOHZgbG2T06(c@YuP0u%vGgNi(m<#V<LI?#lTHSg#3L;Yh{q>T`gfLHV<jQ_g_7bzMIqEEUtn}0jYzIdEP||38Oyu1H4UMH5l87>!0}pA>vBigJDQ{EzFHk%qm`x8f_7-Srpoo7i!q!v>%p)T>1<v>c`@DPldrXrGdz<Bajb1x08Kwc#_q2(H~bixQ=V4dbJGaQs~sZ&XOg>fRm~+KOqEbA3;+NC7+f15u{g@SP0(^x1D_dSbc9~14_m>G%KZn<7t=QV><R-xspk$aj*3xAhZAhVAOHXi37PhoLycj0(8lfhHh6ymeShR+@Ql0^8!ws7`i>DPHf=6d_bPX(s1anv-*Dv1i5SDf8u3!LaIGxzvhWSZ5-2B5`~<3Ovf;fsk!HH2mD<{i<8qr8ZQ>u*t&*j!87kT+7yy735C8x+m|`lpIjPc;XZ4;956MGpnN{9W?boZo0D$v{IkTxk9dP?l2os{dGR6oSB66O#%;ksgXEQde8f#JFT0WJbxv<RIMp{^%5JC_rHIo0o<Y3E1qZ|@5=gFn-AWWGXppv|hi68WbB^#ILbuV+-43!usJ}+4&f9i|5MYCv`zd%(P4HX{uCAJnbh~6o{X0TWeact=Q@Y-|rI7Q;YRcH6&`+Br9jZbKgg`G}%mFw;%YJ>B@))^w=0_?m+D@z(QA=%IklxB_H@zpaX5r8>PirO7#Z35=-{bcwqC>^oiDmt>P;WtBrSw7|N_zcL&j11#Bh~-rCt=_#coQ$z=^TaQ@Veg;w!(~*4W8n(4lEI%pID{Y!HKV~pTeAe{L%IRcRJrckA^(K)!44C|8Pk0?MR^WChePClhO{i|kQQOf4(zA6'
        b'rt|c0P}aJ&@;H-U(yT3viT=L+LU-ZHtzpPMzdvQW2eeAC$@cF5f`zh(yfXU(x$HFvWWn&B*X-pYXxNN;OTd`Q0xt7uH@l^Bb4~8VpCrhCAo6*fF312lZ$7*g%`AQR>!64j+%jnnGGXuls?N1R%0q_oSRqvCtg;&8?@ONX?c<4^CB*ct><W;jQq;<7->$rBiivABGe#F|C`KaIB65M7b|>9dtg2MooOb{i&X^?2XM{AGA?!Q9fJSGFUdz^rj{hulos~3ElYVlnN*HRhO-mXxg6e88w9gi-zfOGLJP(MV=G^(>n?2?gdte5yT`)FDy*<Fa<J_q?p7-3EYDcDe*Zn=Qb5PX$atfu!oF!!@1{d<LDhh`{sb_nA#8dzTnAuUe@b7XbUZntqJbWny7a1CW9YSUWZk%;-Im?7o>N?|<uN$B8Q_%Ua0cb#{*YPn0`;yNs-}v$&gt?eDcnWeH!=CCkCut%CiX+DcQyEa95F@5mFBX|Hxx2lbLEk-b<MEe7&I_t0SA|!nN-ET<49YcAR_gFqE<x_5DOByy!%Su#8*odgj8-KHD;to(ct;^`Yc)pFvJxL5xX4w#hY>o2wE%F~vCV_yks7Q)N(34*alDTq)`!|HVb45V21fq;-vFFMf=}&)4+T@-6cN_y&ZP6-sQ;QOJyzi^tLb<QKZf%N6#u^__%a#9iO)g(;VCxG=`TCcON^5_O7$ykf)>puUX%K94rVn7oQYhlV7q_G;#kdnp_$A%Y2HKvMsS9vcUQKs2mBy)f_C@4fX&<dT{3Rq%m3*ma{nU`vdc3IA_X*LC@gMj5TrkCCq_hx;O5S=&Zwr_CLmg7;DOy=EHb47mGz5^-6~P}mbPq#p6YDT_(DmFB`PhK0aSfv750NQ!cQy}Fr&}->w{|%VfPz9wvHgM!1(bxl}y;_O_=5Y{2tK%vu!?lAo`G*TrvyLCO0}I6}xWy@BP7$#`$r{`TujU`qDwtkZC}LZCe4C@>9>X?(P@BK*ANN6A2ZeD{Pei'
        b'&pbrnIn|UNFKYreK|CuCwE0N1*?^RJ_}6maBI~B#ELXq1yrT~eT_&Cug9hBVA>fyLLetlR0NVTg1IN(dfM9J0oDGvIE-JMa#EVF9$(ku4)XTcHie<Mq@Nojmj_4K^iJ;~3?qsz7E#0hmsDCCPKmXe#2yR~!duuq%TpV_5w^C#aD~PgSrl2~W4VMCugqIqQLBc|Lul-REOBn1?MWeo!Ct+X&V14dnb!#y66&rXJOe1JD_D*nXwY#6MEex(WZ4{BiC`IA1Q-R1&XE??X8DAbx!%E)iy3!qbL_$CUI1ynw=W-8E13<dqpGDDNM>Y2_dUXK5WUleNV=0Q8kyWTb>D^n<PEq6F!m;}tA~Euk(-qZ5!O)qY>gIihI!A?z+A$CRDLeo5U61;!K=8idLYxO|3ev&ur4-DgTCQ{~@C_o`W3k2j0aN1TYc5C#us5BGz-k~9#wZFqheKcbNEF=Z!;H6;2aO@;()hr+xYd6*PJsW8{rGunD@}IJ*T0O>*x4)-weL+`7wp{ZnX?d%3iL}qg=T7JL-dQ#4$@`m4qv6}4G&x<w}`w^mq#(9JD1(*4^SYphQC=apFo;8&-+CKUo$h^%C&}n?(<PW^wO35);hoOuwCpX&NpF4s==?7?>VgVhVCySlC2Lg0QjDQ{I*R4q1doY9S;)IO{0bwdTwVwxt@E0)`*Dj<PJx11m$YzyWyJda3MOx&TM=~U!6GglA3d8>_kqe-tOK|PXk1le`CZ`Q+#Y5`6T4dN7$Na>%x(DvDhmldHfL;6IUCk<i)h5K0Nxt5}&fGK*@9TIkBZZ{I}r_J)Hm~VYYF|<Mwn3`sp!U103Jh(Q}R4|Cos|E1I`Y)9F<sh@ht(tgbM2PGoR`Uzs66wI5v<Z3XW6@y1v-{H35Dv22TmcBrh<^J^Y@X*SV@#dB64xY=ctQ<otpzj)WaHU?1K+Ip@fjgoV*wrbbxB_hJ-S@i7vnu~qB9gEraqWq#adf}4;L*W%+Q|8ZEa(1E82zuY-m3WfU'
        b'up7vJ0aiDeK6PI=JWP25X6+3mJ*P5yAQv}EIDdHAe^?^U!uVV944)-gxR=_{y!7AA_Egh#`)##uXt^P;CK;Bz$Pjk5Vl@V?V{|7ampgJPLOk>&8$nBhDYbl$;^T=eNOYlI0M{`>yR+5r2(vktk3KVj0kjWfT{{Fyg~Ho2V@AA~M~rqq+pl&?h&v%@{XmdL-%1y?lr~BJz9LQBUGjBrWmtm{c*`hGLKn7nn-clV|M=J<zV}@$M<AnUN0DJI1vAvTsZSJAkRx~je$R)bxQFF56l8De17jB%gs88g+`XyFQ^5D0&|xr^7lVV4H#P`-LVm-!Nd|~<Y_N4wJ{d9Vr6jdAnLn9*^%|zG5X10L5ftVC5$c!l0C?~3;yo$n(7iY63na>I_h%xZX{&59z~qI1<}kVv-H*ee`4uTNGwXwX$Oaw?B)wW#icszezb7gsU-A!#iMcDYN@24QU9|r>FIUvvU1bZijYyJ7w&apf-Q&o2X*#9~_hYwcPZ*s^o<9)O)rvqaR3f8_^yqndqMMRMj)37AIL~3Hkw1^e=Gpa^jTV<L6PC*LiIHCPi+R(pl%WwEf|Tmr5G081z>s)#2e2KDJFVGzGg&~|krJPqz++C|%zvAW0&kq5CHi+2f=Q2rc%{})TKQg9iYWa;7~1kH2kQRZPVo6~w}%OQ8EX(CKP1uMY?pyjr1;cVUO|0l;ZyX8rY3K!9Z$(+@Ul^o8o@^T-zt90&VJ-g|H2|Vv}IB{+cJ9V6~jT6I6bK1y9ACg2Vo#PNN$qTHoDy>NWCLE*Yd2i4@4q_C0v0rQIHAHFs65~-f~Zh+=oRh8V)yNvXh*L6Guc=>%*YUPN9V#)6H*-Y{^`fYR~c4hCklN?7Y7)lB@JcAIvUgJ#c81QS5)~aJ5@%hc6`(9A&j_$L>b`HvoYO$R81u0~Af(`Y^1`m|iQzw4_Z!tLj!jtwiupFIIyuEGAN#pohH_Fkqy`qj7(Yb<Fqy*ccfd^5`^rAT6D~E;Q3@1p?qwTAkkN'
        b'^wFp_)~STLZua_=@}Rz)h0`M;L`nEH{eurz+RUB>r9ylw07$HzZ_YqMnHQp?c=7yWxnc?*yrBH`HGs<Z%8j@h(bF9shpfAkP$cARmLv0T1RI=$QhOYs)L-=Z*Z-D!8uv-k5&N}Dd@U)MAF6c*hHuptunf0W6t!ZNU?r-He4@y3!J91GSG=uL7On6;Rh%)HSD^M`rs8!1AoI=1)~gA#-27=>y${jzW__Ohw0Q|bS0AB6r}bd4N^^c*@GK~HnN^0_ac#$w7~4u3GnNSrbKe$x#j<M%QhXe$F7b+$UcIXcZ$ve{RNn-?La_u-X)+deSG)T<WK9G3HiEfb%Gk>9Ckeky{yI%Ds2l@N->Pcl@n$bRuGwHrye}2JjN~OT{fsYojr4cm#1v_@N4H^&HpFuHhs!8XEL-S#Y51t6qlT-cKK9a&-CQ;%Z-%#@122<zD`$_Sq%F;d?z>K_+!hYe-vtw+0=_nR$qc7}!HY8p5~1T%v6k6I_9NGZ0L2E<RoR9~0gP{ILhOtd2ii>$e>l9?C!)*%1!yBYgR)-v13b>+s(aeTk1@QqqAC>%186i-Oy$vJ7Q4lb2%YM|v?>hKh3j3)wqoPwQP(CUuH0iLt&LR5Qz1|0ijjljn6vX;EvJ`+FQLAqaP&dB@i4nK+|IeK2r!PnuZmU&%c~-yHK7?J+7Z(Z@`LVPy+$hGNJRM=>PK9{BsYf#wXHLoV-S}~ZBF&H8)=>%!PJW<v*E(#9n=AE@k}J^;OjpbIgRBW(tzuHV3z%8(Zz6aHANn{++zwPUpR+@L1A2A-^HZ7zhTVnp~>FYtKZJQEsZ7b^EF79G})n$LIp+j?*G~Cg+UB;Y<jns(L3R_|1#RR_t8how=$|}Oo+RuEOUlPH{|!%*in88mTyC@)~A0w+m`x&d}h;-IQEJtN)H_qp#!)4MZg%U0UyPD`VpK{wD;QTH!TZ*k_{h#_MOn59B;aPad$&ReE_aVmDYCD#!x^A=XD}^RN=_8Jf>mI^Y%7;E_j1<'
        b'PK9*uHdDv<V4fVu_CcVSRRCULGZa6rdI*jRL&?ZKs%BEOGESJ;a^QL{7gHk#dA6&iFHzDzbF)}S9D+@sA_mhHi*T7~(m@o;`Omw4%fb>xx$9zUMggr%!%VzA(LNVDF)OA8u`9w=GdjV+|Nnr0kp&0_nE8KraaPi`IRVk`%+{apg1LQbJY-p1(dYU!hWZiuQz*x6XXm`Nn}9oxtA}&mU`yWZ-31~O9J2um3a=rx1lA40D7W>lC}ev*Oa@2gt=9nYCG-327_V*-=I+uwFAZ^Z^L@l%Sap-vsd3~q+L9YdOtuxG=Efnd_nidCc-arcU}H$mneROEGt4~0_3$jjJV1hh(PKKpDSet=!wktf=jGWP^jfojS1u>mwy{43o+Vb$V8S8-V6Z@BCJl3x!^?`W00MlpT(f_z>hqfPI=DPvGK7w~e@H$c=Dsf`>CAR&ZD2j7VNB8F#^v&OCen7joEhHKm(g6fs+MUir(L6E5CU}iAE^cs&;6J=48qO~tu?@)a=SlR*Qxpl43F=s(X>p=xOE{%s!B+y4zI=xTVg7q6~1PtS^HlVW9N<*vc=7u;J3Hm+5INnFPD9@EYiEX_{PPludIw1CuOEr9?fE;AlpSr>NZg_$i=k?5<=8EWV@glkn=R4%<!uGw!rd&sgVCez5YtfXb*hU9)<~EXRnM_mCNwDKCb&)XW|Nu%Am%3dS#hG0*J0rBq4$>7K*rRhXh4Rbkg$icc9SANac)t>?h%h9t?a#2xeO3nM_gc`%N}*(-XR%=b^7^Tt=g_1^8wT`ZZk55(J7XVV4J@7sA{=Zd%~xKqU}J+Tf#_Y@tW`)FK@JVER&RW=6nKNQm_1O*z3g_v1#KWiQ6>Owmw78|4FbMD&~}j8>J;wr7Zz3QKwJMGb7CzDS{U{}|P&MiFroAQZ>hG~8&MePrL!u6q1+Pr%j<mbpo<#?Cg|RIiI=7Jq#6TEQDgb`g4&kIF#K)+hb*#7;K#bfvwK-W6z(U;;oZzASO*+<?4IVGQW@'
        b'F?gKv1;BCirfTf+57(8+Z+@DzPvU0mb9phk@g^oRpv$cbH0x9v7=HA>G$+v>!!W3e3UF=@pmf&y0kyX<DPbj$DQhreR?NR9D#IkBj?3>h-x<0g|7^_}UeAQeGQf+!mp9QRCOY4g^QRhtK%}vhC>!+J#@Iay%*^%kBU-f<5q>CY{@9zPO|k?uqkDTR*5<}yVbK}ZmSh9X4Et9b8_Cqg0RY+bhSH4NkC0*O2wrw}Y+<jwSq`8n@#({;Q?8Piv*NdEYcEM>4QdSLmyb|ZzO1e_-GGrB1plC{K~?ONr~`+2s<LL@Diw>>n|tqJoGA>1zrY$19vC4bBlsw3<br)phvyU+0bHmy2MGPMi0`Q-2L9WKpz%|=eernhsYOYGMX3Cbg=V|GK&6%SwqVz`$b=ePEsan4fzo6k#WWNIt3vA0e9(nZUJ^Jzs>vF_pfX<2{AU}XDO7;`^(_Bs(uIpbvV!OvRi*HQWTPVKse>k9zD{4;F4cLPC1~$Ey9Q`)1N=Lw+`)$^-Tc39(mMH^44^FC-;dxJ9R#xy2tYh+Jw$jEKPZGpsWOh0$8GPFtE~-*4;7?s;(bgqk(zG^+wOU66|L%AB4(NQ?tdLPd|#g}QSrG%i6lHpWZoq;-ypXkj1st6EV%-gRX>uqo2O%vlXWGEJ0KLJR{4a3XWD*y#KTb?Y(L^sp5q-uR+bmIGMRElweFUzbOBkwf&Jl`XKda;P`Z6#=*b<48wSO~+e)-hr14oh=y*iSX~DTV(~@d4`&QaRH0S3wPNz%n<tcY?UT*y4c)`{+VNVbcZPJgw^1GhFOG3L$R#qQl)N(K3&=ve0yx=EIUtj&_ai^hs#?3J2PizlZ_)g^sho)Kfb0yvnMqCq7N;C>yiljj4-(+qheMrmIg1=dyi}!!keKe{C!b`<t>!xDx#QV{PdxJ}-H0rs%8qxifx+4r@y312h-^+{($xeefTmKO?`u}X4P<Eh9Kp1q1ivyEW2Y#?=+uaE`#q%Vero@;kT^Rpd<*5wG'
        b'$L(Dy{C|&JH#0EMj6#D}?Uwk~&1B!(Z4q{$w(;Q<r$=6<raI&zdUu3D+;Y8i)PlcXE^AP#yimd#nW^YtQsY+e3LV=&u8pijcj*Hf$uq1qxQosDmW3F;`5710xKw7`^i`KkugR7kxoIy&RNq&OVP{uW3Jgt3^rpk`A_fi6!p?F#+Ca_pB_f4!r%-+|Oc0X;xm=l-LZKY%tSUepXf*J*L<7V*0Ekb|t8ls_C9)f)ifbAW2Yv1z$E}P^-(O7w-plb$Ne`0-mn@Pkz?W;#V5mn(c*Lee_a<W<4u*kbtp(4}Y!;JSp{qrtBf@ZTlVTl`-{A}D+dz*0CG4A%56F7*r9GW)DlG^75!^s<-~lVG_)ciE5GYwXUsLv0SE9>x?VoZ?w6(f;z$xDWQIgmgN-+9bPe|SlUw=I2Y=p3Z0PunZ?O3IceDW7O;*g^a=0uNjzZ=fUf~6s|g{wOQ7?&W_=m)|u&IqIFJRE%Qmllw&Yp^bwz(I4IvRuP3nip-F5GgGZO9&|2HDwP3)HQO$C%N3rt>_iH!VF4^ID_r;QP<0DJkr~PBux?*lZBo2aoP3dg6^jATbs8+J~fYcv1p7iqPsDIbRUfddV++dwVV|u2h{+@iUE_}<6_NFNPC2S;xu!QNWxsLIfG}&rz!WliA1X5nC;3vl%YKkd$E;n^<=`@(Fj~7t;9_$iG$PAXW#^zeuxr`(BKz^(lr)7{gm>D!Wo)!xFonYrGtY{_#*~?_+t~eb`Ez85rzLiguho)7>gYhJ(jI$b?t1_EeueT@2{N~0S&@Y$@T<4I)-Y1bJq?KICDJy5>Lml0b_0Qr$c6wt#bl~tg8^7qBqCn$b8xmvCeDEMwKs__+C>2o}f+9Jk~;kMMmKj-p^4ukre0Y?{@F5POV!%21GXN=5b(Ym|tZsyrIUE?wUA#T24WMRuD9Z1S!yuAA35rI@{}aeL*TvDD?&Xr*lgZ$HA^P%`bAOPIhCnDQ~<?+HNwpe@0B6!e+L5zRG8Ay8TR?9F!<&'
        b'15yd@4j6Ie@qbb*>l%y+6?&J$*7oIyml2+{4gmD!&RSYMB3f}fG2QIlaM7YnfTV}f5A$gvSPT0aNAEn<<4?gbxrt)BJHT!3eKzXDEc7A@sUm2S2fmHf3^!-&%^7a_-D$a~hz*LN-QCtw(_@pMV7cQUotX_*DZTzXRbZ@WApm~w2a=^In)EUKY-!_0BeA8#0SBY)D^rqYmDpi<m>(u%9X<!+H6JI;^23|u_(yQ(KDrFkyH%`8#EuW|%Ir{teA+VKM4Nh}7&<ZkSfjr<7!+Gqs{V6YctxH1$llIdSZWQGfVvuj#<uRLBnbzb?-$uucU+vv3{$kpRBl{I4ukOf=`#MhbvP{ike^F}0L!M&*T#4WM3bz$!lE!6HloIZt7k?piefRJ3#kEXs$N7e#Dv}07N_<k#XB1)QN~T4pF115w)F|{wWkr%?wH>HmTnp!-E~Zk9~$6;p;<3fiTl;%z9L7sP0v52o{662W`lP6;HXfLdrVk7hvAc1Wp6X$Mu>0Qz*a7!^737OYX^3x{iBO0<}Ls#3?9!^L2P#G4w}c0Td}aF7CN30yu;oTv%o(8D?C*+BfnLU#CPHC{jhAOHq7|Ii}Pm?5;tOY6T~Z{PMox)Y#v7%iGX9W?O`%N<e7Ne#m`kMPUl4!f5Iz@*`L+b*AUG~FVjs#^!Aod!%BHH6l$z(iv;*C*`iXa#<&L+g@h%}zw8nFxXxKdwTEP5@Hg1gDSFU}WkW=#ZQ%{Vh1YpAtlfn=0Sl;DfYj%H2F1L1B$eA}D%PGY7+y&!`Q5y@t#wM=mflv<wo@wC>@m|B1ui0Y(OWY_e7K@QAqueJdbsL}2{xdvBv3M%T>fPx|MfoNq-{PhRY=s%FVU&Irc@I*$R647P_&XO{@B7anPJHYOoq&)0y`Zi4@f>o0F_~0&m~Fm2}pDJ21&6Jcc7^)1{b{F`i|fe^B>=)8)eO^cJ#m2UhJO*2yiD7#Owj+rKAr6P0T-?KX`g%*a~)9AS9{a1oN<O3nX-0LeeEX'
        b'Dy}&0;{7L-Mr=|+L<-?|l7yK(z9ghK3eMNQm)F?M3IagOO!j;Aq^&du%GFzKD*7qvkQ<zVgt-q4>Yy~rFYHtR;kp5)wZ3c<UF>q+{islwx?c5aKd*q@vwYrjZ1R1I4hLZ1h`$l9W0Ovo9$6n85=`ffAWYOT?Aai?=cM)VuUc}S6{M}t)lWt<t?PoHDx!rd;}y=L)kA(P9@s(D@Q==2%L7T0qXO2D()}fP0EPYfh?wDleYB6&(|dn8VCc%zq=sf~75nD=Lul3a?|R%34+zK&VQUfIS`2+`vrGOV#)$Gu!ZvOWodfxtFp_Pxi@ZhC`*S>%y_#8JA1M~%Dx>%<6EWqWTYBhDZx-h=K#bcyk*{yL7*IKvbo$^@`ru%p{AG$OdNS{uuPjYM!j%1-Z1KDmZ9-Q87knvgfAmK*k3k-XZa<IJyjsblEFrBuqw(Irf%2!vh||n`xeDe5eB%abF^X<4gtD9LPr1sCK-%bR_p(Ta<6CPjuGoj&Uh<d}Z0)N(>ddhtR*aHK8Mlp=qJ-#c&$H;LIdKK|D%f3MPSMgbaG^WgUV~{5_Gs6KUK7p3l>XjDSwA!IC+z}?M+hL}9cZZGz7*@iYp`YN(?(tB=@-H3D>f6*Tj#{CrH8z<xV8)_ZhavoP$2V`84Tc4+@zWzYd^?(@y=ur)AcSKj5dRV)@$U0JmJ)F$F+axHc~+xr38CE0snwc0RQj+1ONa0000r-KmGs!5C8xFzyJUM;r{>t|Ns90000Mk0sr^_0DgP{{QkMS3_aVZu~o+<37nHPb850H$@GG{5w;hjTO^J+<9qM>c&$8&DZ=!9N;3f^Un$o(8%CbMr~n8YZt%M#RQz#m9G8?%js}z@s{p{j_#tfJ^D$kS@@Dd8+Wv;XT-m|}(Yg`gx*pGDnq7E&LNALVU$~9hKE)5xS#0)z@>)U!R!n(lvE12LUkhHm?eC>bG?Jg3QfD*eV}ll7Q?nmvzi?2LCuL9-f(sr8MA$HREFF^QWRL2|?-fu^iUBe#'
        b'KqyD7d|8Y(;sPq^ukSD50m+4Cw+Or(<}5&5kJLqoKmY&$HGw&i@@yowo*cbwJ0#vT{0O48RcmYkxJjbJ$@X#?g)7m;YVDl(-VzW7KR;(-0004y)anS8;_{~K?&GpV7`lgp_S~*(OCUR@s>|c`Cm1jS2YZR}zRrmg>-g^Xl>;LVlFlcV-4;|W1{Zn~jI@}_c7j;9pr-+dcrhF<UDW{7BUQCiQ)2hz7bY@|Nz*U^j^V-(06+mE2>_t3++aLa$5ysdMD{d23dp9i;u%&Cu%vw5l`8?ZzGwaf)=jJli)xrvyzl>DI>TI`Bx>cA2waEvp7ts|E78SFlt<l-g63T?BjynS9A9O^{k=VuaxkSHuXlr*gfab~uC5qVtM}CCza<SfvO~!|BFO0QN7s-rb_b5owQrh{VKfj402!Ym_(2^Lt^@LA0>;jfSR4v#%B*k)=r!Mx*YW(XGKisylE;nFZQ{IQA|0im{2{rF<zk_au}FMaZWoA-KQNA2sQCjAw^{im0JKaE&i2<1qcy(Rvf(O7u&8;38_^+vMv#%-y|a}2I9a0=0EA~o1v$K}MW{rvLHnaMgt$iUSv_!Y_qq*$OQ>);pHQC_mw{L_iztJ%hXQ6!>#ZN1`jNF1GK2wAz5nJ}e}b~nM&J;AbB-Xet-UXxZD*hDvL7k>iv}A)W530R`dKp69rEK9*+yJHQ!E}4c21vP3IwVGevIYTAOQokAb=KRp9a^(l@1luaXG;a3XF$|4z=hUfIy;Rk4dp29Z++7c7G<znClRyQ)9`8n-F$i4O;KRmpCCLj{>MD;Z;0}l#Lc{$2^siHxR<F_uyZEj_-2pCXCS$oh~AulrYthI~IXWK`{GWH-!O%b)%_{KB2t_M&U@ULZxx|1m|{>pqzFk8`u2%sTxu`=y^@wL)S1{J=rfFbD17n({_Y7ojB-og#+mm^WABnkDy{Vpk}Ysx`{<mNr%J!TEKn{j+|Nv28@K(a#GFK@eF4yHva#q*2Ro<`b5Flq`QrFJ)xaR'
        b'@1@6lLHerQa!6(Ih#CThvS?9)i7heS=iv70j-#xGT_LSp<Q*A~Q)!N5sW>N0?^ejp%OA1DJ0+bZ7#vPFk``Jw65dd%rx_RsNwcfAC#<zk%m5NsqkvI@rwOb^@&cYS;dAM<hD3$0y2150NIA25)PngJmc(<Fj#ruNa$rivj&iB=dHS^MxB|DqT9ABhO27|Cuz_e!Aw!9=pRvYgiPZ%=dS}gU*-|ZSQ3~8m;e3qAZ?@#J8dXGjKU%^fcwrSX=eu#iPMRz7l*nH6RUj1#rOyjoVx}{eD#$8MysvINBGFTfk``18esslGxvo6OHkhvPX3TuH;$Hb@1eoHMpfCoQ9dF@r?Ff9hIB0=N1As@3+a^OQ8gPB3eAyI|QAr&osZ~$}WwS%-ixinOWoNi<do1a#y^06aIY-$R<6^K$btvpWI9PCX%?P15B7VXr>xJ2q4i&CkmjmI<7IGOiz*BUMgFZ5^VB5{Ah(I7bBv%xp>o~~(@b6ZMX+*5?a{XEEHVe}n`-yfnNSQdv^snUnr`y=fK3oC-67CV&kN9Pt^S}W6x?~+C`jHNhu7NWe7>awU$n?I>nBNk`pBh~lrVvI*rfo7Sf>5o{r8;9yd-n+G2l9KMum{W`^-DkaLv-KNA~xV3E~wLY+}*ft(j1BbiARp!C<%!6;U9xa17)UX#w=WiXG4)B!{RZ43`RDQ`gI{JCs78v@}2+yBd1L#Julv0qC4IU7#e>35wi*XV2D<^lz+pyb5dDE{M(x>vLBeh1qyLt6Qz#n)DUjOIx^WI2-FZ~Rk|;k!B$OnZrFN106>O_OgBfw6(B!-BOAPuThNM}Rp{<=`q&)-MK1{KtGttS_oH*hucLJR3eVnQxmqTK_>`=uOl|3qnN}+ruj1?d0?QV@fgKxmf~iUfAStNlyk)*8zjf5>(3C%*I><^7Y3(lUCBu1#Ss*<d{vMbwGS!BCMw1{q<s~?rn#j6Ze!eketH-W<f)VY>GWy``V}d+;@IhdIvXZZkimL5o^A&c_'
        b'Q>B2cQ_Ltq@`4KxZoL<LsBLvm_dX+^@TB|H)aVmS49Y#9Y7Z6h=;>~p1~=<MY;`^5ML}lgD2*KK@tzs*#6Rn=990kG?8QW8w9-0VCZN7cRlCZhz>Ld+uO}O`o=jE{iSn@r$D!u{0TMxcE9lyu<zl_3l&nyZHQvR4i`WVV`DCraLJ&cC>T^}OJ)AvxU)?JvvfLrjabR>6bf=Cm88=J`-CO3TmtEEzAk53Sg6>-H?l9CranS3~S~v@KtVSS@mX11GAw^jk42*-K%y-`8jX#>~VzLxU3Yd+x1*71?brxP%OuvFP*cR?L#?HX^BA1?A?Hro9$yUX8ywT)ARmYKfTI+ps(kytv#u7(tc?l$}--!El?hDA+RW9^JTdG}ZE!YSAArGWr0GBJm7d)-Sd)k^uV<JNa7z7++MH%tV<>jZttEwjZcFS`4m-h=&lD}+#um4pR6**L9YveSz2=xG0floMPOuZ}X@dofAA%Bkxu7(@f0*K#T@)82~6Pbd%5_TOa8{@`DBo{F=uPZ>M!}hp2C+Rf=E9<D%(flD9C>L?xzJ&UT$9w<#Zuu|0do5RcxNl1Y0qbyJ<8ey1OZy_O%GbpuE*$YSWZ>EaEZ$0+qnuLNVf!FlzKqXeJ3cMN-GirSIzaRM<rS)^S>96&R@L$CPx<ZpU=zm77O-RwMq;Y@cSBI~%Pj&J8`Qjv#HeIa<FOGZBptJ^n2@jsymf;2w~_A@`^|RdgELjg2Gi-1Su`psMO@%7x3a|$o&{o3m**+?>>_mmI9c3X`qxO1d|wMyYdmbqi*Jul0z5V0=t#_{aoWwA^fz}Xe>aYgb%@yFVyZU6Ku*R*(o$k2V2KTST^1MyUdDYfZZ0Y=_|)S^EU+<_b&N~QiKs+VnQC?#rWDK%X}B|MM!#RoVT`d#{+r<7<*n&dX{0^f3F0_xz$yhg6E<L+b)>E7MtFuaRaV!|%;(0{9FK&2#dGRI<u)gt`JKl^$8?=*aee<G%}F6l7H1vYqmevI>I9k}^jLG9'
        b'#<S2`53w>WD*e^QuY0X+<7p*Ks*#={XEt%cH|yeqshpA6vZm&N8SsY%$EF%^T)rm&-*xUUj?j7~(tt$bUK4mw)dRm{Xk}=9*jNFCIzlM!@Ai!&n`xV**d+=KWRo(>SGc-S)+mXoMlo?O)4S%1+`ZY>8)UC&Z0^AC<n%#F^iZ7&^ce%}!5&!E!nhU^riHlJ6dFAY+-zKse535%=gtmeM@^g=y}NGl;U_l(d6s)n^13S#39)<&YQCWApDTahvQk|)$4(|~^?Y=qXT&6^31WJyw66XF1y+HdWg==g&a(rp$fUYw2xFGO?M4MNX|*(W+ZFVL8R6uOi<eZwk6$Fg75`8>k-_<^kU|ww)jDB?&+QEfVTBMl8rf+Lr2kj73W4|fel0x$m+c;9)P4%1v+#`*E^K*a5#H&*OlvPrsI2CdRBMUYXs;P2Y$hZQ<Sx!%bXP!ERffpXww=(Gu`suBeL8zAUZ0Ws@|IMv<-B6XCBc&W&|7F-rPv?p%e0;6kvU3<znh`%?S`8K)N)NgLxaW8YU@o9PXc5YG|yke3jiGn*zK}u-+6M;(eD&7?%u@>uzh+M(%^-$cfJG5Ss~GPBXGiQW(Qsc^oBq*`nb@UfzL=}v1=QNG8ofrsFDxk&I|_ie`Pe8rR28k+!`B1A$_IAjDafIT;Y$E%yFePN6Nga?TrUUZVxREK>~lN1*go8wv8)9^{gVyJhth-t6>U{6-=mRus-(%{g)uEqXTVsj05g?4;a*hdUv3o$ldm`uZSe@90=L7gGV-942dH9x1U|UFXe``@e33~UvWKqk(=o6IsV=<!%foO=>=XiF;3h@%UNgkBbDC&HAN@9ZNE%Qtuce8AN{I+FC6%Sq+vdnoTqYA@dIVt7>X{d%A9{x^>)Y;HRo*h<?`QzNnzM5So2wjvD9grMP<nAd4;fB51le#Q(4aGCzxemZ%4kC>JSHqQj7GpOAY?r5aP}s7!LJA@)FJMB3Y&GiV~Md((~<WBP$w`xmPNYR)y<6yr?u5'
        b'?bdm{5Dt_;`J?JGyyUzGwXU1B9vv9*dKY4HTmx?1HC64{gXfOIDgMT2mq9X%QNEMYS<FnH9skBSyR1R9aF#}GsF%xrV>f8!D^uIJTVOoaXe5@Sz~u97Lb&!jK2cd=@$6Kw+?H%B2^wX|-ITZ|oqnDID#h+*y4E7Cco#5#-&>bsn`Du^r$&{26~%w$0pWz|y%(7K6y{OS2gXw0;#Y*r`*s%aDQWYv;SLw?p;yNZ27`Jh^#3F0Gu-S9mfk*pG7^I0i6GH%5(<{)&v)9~fkE-%*$g31{v&L=)ujTme9yUe#uMF;4AJj>S@Io3ATsB+xVH86zwC3o2TbhM>~YD)7TT9&jXRZa?xPIS(U4ra?AierNzD#LyW<YpQZO<No`EB2Kl{65>qny&Lj^&%CxE&FS-`!s74{Vd9TKYiM|Z!)fme>LLthW{W?%ul5Ub26kmptLn>P@W=${T>;87Bl9-Q)~num{`l7wU%LgGM@4XHv_x<_WH2JRN>U-YX5nPGV{AV>uU^f;x7v0WC^qN!L^9&{ia<$wqFi}4uY-#x3ZFIk>r$Ld{6rF}U9&$9df%l9Tb+;ggT24%35{!6}9Li3T-HZ#D9?D(LbzOBM^M)19%TnzzxA%9d{c*uB9uvIw=RgqoEt1e;n(qT)3Ixiw38>%9Lsl?sl*cnh4oJd;pHD>@A78gGO8`1wd_DnWmoEjh1{B~bdZIa*$jBo0xiv{4|>E;^bv^V<o*sZsZNbhLI+r)J>5R@e{dn*faRz+GJLzaL%S3z~(3h=VvCjOfc;cLEclE#xO`wW}}g<yBrigRwx<#ulU9k^W_4>V}yzCdT<X7eR#(iHzq221~a09|>#eS>6UY}0TE5Y~+ks2F&lkFx>it&E811w&uzHK}jAy0ugt*X$gQcm))I?SKE(T(Ob-^Fz+sG75k8tIl%~t1I;*JsOmfyVi9q!MHXGevgaKHKs;pLI38Cn8Y0G=+iH%$?pi{hgu)Dzrvj96w%>|bDuZTX+AVtMFXL@'
        b'%e3lWvGjK@&oACBTQpi|CWBU8DR5G8<DH9O?7b=OE%p6~G$>0>GxZ9eo(*E>Ut0#WUzySyosFX`Myi6&Dr`W^QPvkTLzU&HGPQ>Il-A1Rvu=&x3KPp+AuvJ)kjH56UtXE5KVoS4p&P3|_&WNEPhs^MV~3Shk3vmCmc@1yIHfGprMDCahf8^E;E^_B!WKmB4~8o1tIX5vW_);L1r%8pY$S;QH4cfbAmW%KSo6w?*Yqa^gu@)I=)M)kIh!6&^@jFgKE*|gL0Zbi<n3HOK=BUUur*ppos|d1E^3iCw<e=a+?6MaFJ&m@lny?eY1Q*9Zpb}WqH-iUKQMr9;rWRD3<Lrni<6=*{kqAZcc-YZ1s)0WdC-f!#@<;vk6c<re|_t+Axt}R{c8-iNA3cl`E@L>ffz(-o(?h~P9lXvq#DJ`4=|~><%cF^6p~S<3D#lIMI@+yAp^fq@I)_sxppo)^-;#5v)Z}Zy!TwT*agCiLczwowu|1ywz$(2$QODp6WSM|gL33PIUPBW9On6qC_@lp5HLQZ-RcEL$9ZD;)C<W?p*n4#-NbijG%wOa#VW~fksFRu9v%l!t!#w_v@Zg>srlx2X#?q^+eg<=HsSq=H^52X%~`obf^!b3rY}wbN`fCr{m+0azGqbQ!yC{YRDJsI_WB(#nn8Qb2ZJJYcDLfa+Z<~!k#oNTj11VASf9c+xSnEmJlXjAk_C&dPDK0PA~T_{L;p<f`F>8)efG0xWzSH@0|t*-F45;E6CSYkQL>q@f~)B6Mp{%Y$W}UCz}eA6K*I)jKqhdzNl>VbIGc??vU1svhhJqRG198?I;8q<a@q8?6FE<^-x)fFGut|8*$#Q*m27D<7i{S6-%*%F{e}7<0UNO$3I0b&ZI_y+siF^g64a;q)N*S7GBqv~<@gNspr+6ukmwaC021<SF$~aSu|y2U1#h;bu0XJ;e6nm*=e&fE#g$qJg`ROu*h1(-z6-lGM9;OqC5@dN<CSk|O=HG=W>h{#s`@sVp|zV('
        b'D9wY?WWKYvW(4HQI}xG6plP}cIZ_rqdq+4U{IJK_9^is1BW4}4d*fuLO`jI2nj=%BAk%+eiAyZYH}>PA&wkC~zqPtfOfVaVaMMb6UUmU?Fk?2bW8%Kw%GWpn>H(cl3f$1Q27%=na2RWX{mj2LjQSeCC<*yyja`0~jj;c-Ry4242dr_>JBdl3Vijbp3KX1My{Hvff_XRnc8qUER^&W5Z(_I&qNHe8J@^H$X~e=V(8?8Z2^m7;NdK(pnT*yH-GX9eG?fkwqE`Oef9y?wk<+_>wo8_+YFp8CV;dJbFTS-U?pjbtkyKkO1^0MIyt>i-nHH;Lg-uSDAO@ttLhVoWnt0qP>q-a3e!+9l*L5k<oJ3Ov)jNv26Op-|Sq{G+7leLC@+gv|Xr$J<bBD+ZoGjJTgAwW2>^a_BZ?VScHai6Ou1-S_<!RlZ)fVoM*>|aTg3%WRq!yVs>f#N2<6F|WPSon!<GsTWx>>y{R)N8!*Bmg^{Fhw7T!$qV`O7^`i(>-pj1x+(r2GI~y8S7XNte%yEpfpZpR@bH9vw)R>YpcNSA}Ct)Y7tLDS#WKu>_BAK{AoS(l+?%3gT+<bEnr8M9YnrdoL$F=S17D93$Dfa*9Z#YRebxaNWm0v29^5l(at?L=RJJ!I!+|Mne=rlxVn}JkSxZUfMC#t;qUarD};r06nZ^MaeZ%%)wFk(g27gsK|DAFkNRk-#B0NOw6B@zbMbYnb4yDgdD}4*H@1Wi0NlC9HB%MMys*x5IVx1&mo3KW}xx}?cNV=YxTPc)|fq=@|1hw<pO<0oC^tz#WTF__w=hCN`8};*jiA@1j;@!h+_UoUcgEmG6Q0%a1E^=6iZ3<{>!XtzWrB$(~>Qo$(dfORWjT0Pkc^hoBcdT<7@_Qpl~$rTQeWcZ%)jIvNaR;C5;;YJm6v|;o*XU<A@*EBpaA|2QBA6!DgU4s2*?K2y<SJ0yjoj)W2eYi>sZ|0#d528iJ`ZAhTeGW-yC)VIUNh%xmBjI>%PbMt(WP'
        b'JwW#Il-AIey(is9w>=?0)E_p~Myn=jgDbBxs`Ae&j}ai)d??a!VYUQIw$ir#of#)a2BQ~_VmMd0H&Ztx5PSWc(=+3jej;ih!q}+5XxB{<;qkU5m30D3LMlFy`{*<9P31+iX(E+p5Y`0UAM4VTxrh{aQ@q=cZhuAKJgdC$&=99~6f>~#|Kc$Yv9jvX2RxAJ0wL@xWItO|4VOvOalh&+!&(T=Rp8t6=z>6`<%rz-*n}#YC9<dl6C_pF)WhCpdAwIB6QXm>la-bgabf%tZ8{n$)p2lqN6SRPMIr$G{&Yv1_`^NbAiXanRhuA0w;nTR-ZeI!n505FM-oIS2q>lc(kXnQPn+fbq--0nfZ0W@8{D(EAnkEae6B%@g4N;Kus@Ln<K|E3KX~Hba!I^gBRLt=%1XVk(ejKFJTUj`BHA>N(cpHPJwj%i3nFpWer<Y(Kfs~)`!sA)I_mYXj2^Q8q&+c0Sk}w_<w+&E0tv;4+OziVhp*KO^i>Sg5zhbe{2)_=LS5<IcSMbLhjVha6)nKOs1;*rrOQ|77=~XN1c+yq>5-Q8udu8u;=}~f55x-KELe^#6vO0YrMYkbA3)0Wx_GdU=rTi>l-IdO@p~SdppH&3S+ctC1)b?J#g6qM_@)Cp7K-<6yd-ks=5JY-cOv`#e|DG%86$VQWVQ>}azsZw17p>W8L706CDVs@!p2WH`GJ@iz+wUldr7>=?rI(GGYi~t0WjdKe~x9+&Uc`C=#tS`ea9Gh_Ia|>i$tdp*JoyU=oPnlsDEc0^q~xoVFoo#H#1s!GB=-L%ZfuxdBOqraZkgt@}x%Pb9YJ#S-&}->ndcdZXI7<qf-Xv{tB3u!p@W2`2lw>{lcWiHsu^3i8yK;3n|)6P$}-9O|+0h;IkmT1Z>V{!FJ3in4^G<6l7Klu7HFdYvV5Y8NVz#*tn(4u|7g!>UF5vb>6@8UGwv;A(!%R>2dg%m`zv|m{DC!4B`Kwb=0@fBf1hvzrL<QMWz(A53yqIcA0Z82?a#K'
        b'6I>aO_SJM~>7%f<S^b?T1<%%-2zR2J<n1BJ>caog2K|QcPM0&o$RW$YJTnerjTUSUUKrN%8fBWV8N;O)pkjQHlr{6eL_Eq$z<AKCD9P=CX~QS{?!MAL-QG>g`VUJ|V4vud2AVk3?jx(m`o;_DJ44N1)>4x{dS0Gy!F4Uem!(`08ED*MLP`XVPcVO-$=b(cpaIdFo>H!LE1;fM%?@QxR?znaWRdlhxL)&&pttwAgK%#R!Lw+>pIM>nF?pnLt<&Zw`bz@BlrOCtqM!luC|7@MfxNzd1W$o=fXIgU%Dv3Gyjx0IC<^eHG|_w295xof;)kj4?E9a`7@^2KUrk=RJ~BcFO**yk@2l<;enLV`JMwB7=<DvEh&|$vN){Z6XffnD4^k3L>@Hn5yrsAA^pRv*qjIYSJIHN7IQrtZhrSjBa6P<ja5LEK7~VNP5vgb>n6#d5Cx&xS3Tcld_1}7K88tas;&G#<3u&(zXC_CVM#L@Fdy9RpCw@09u+1d+THy!O$Khi?Xi8q)5!xJl3Ogh<dgnXIzy)@D(9a3+dIUC`b*6YK7drC2L`gvut?sZlyicS}XMQgtm|0$dLLT${?;a>bOTL>Z`PHS)?rMJtz219;BAB`m$eXA@wc7Y5-U8~6Tf@y`F>nG>>1r-SD0k;u#}Crw=(JsVBy=}yPvPj?2J|f7+lqc9YS(!Ad=}isbASKqpE;|_FmvgXS-BIpM`X!`@K3NVPUhOh*=upr4=nucAwLME<v@<MH)UL{9P^Gy6z3J%&WBU`fUP(UEx;_I_R!?OH^OELaY<<&!e8;h9PtF~ax4My8a+3Dg<P>MF-9SN%RDooVK}Ep)AGMJsLz7K8ht`8RQH`6c&Bod2U5?y=Y~qRLigxNb!Vxy88Ws!jmNZp2SZl1jesHo-xkVNiwvugO^s0<8OHV^p1G)!?Qg)`r}$gj0#9A~E!xT9E|9{Hfx!s;fr_O$8~6vk8+<#4Ye_n`*$?b`^Uw2wnkTWS=%}S5iA4wf9b3ic'
        b'azDRhQKkw1W)kUpYrYU4{>v()_2yw1W-gny@5w7N%jQql61&H;u&{G%)vm&7PKP3_N^}9JOH{Z#xVW;0H9e^S`H!FZ+4O`e1Yxh!+$q#zIPHB(JXyCBq5FppYfo;wODTA^yA*US2WH(`vY(W7vJ<T_X@Dav{_jE5%zruJ#&*FBku?F@ai80VZdnA^4Wb7f{NWV96I{fLeJV-r1WMF>oJJI^*ElZEgZa>y1l>z0y)#R*yS~H|7&bTAJN%J3Sl4rLLL!1_AL`M%ST{V<l~0Lj3v-?*lRYXnlY@&szr9-8XdeB_Q^@o4=K;88Vz!#}ct6fZ0KSIN?xB!M@)>t@3WDXKNB45u-#gLyd`FMq00;aJ|Nj600000#|NjC1|KI=s00003|NsBN|L_0+000mF|Nrm6004jg|KLCWKdHHPWMxNgC`6umiuDD43B1t$y&$>~c;XA|yqjm%9&o-9wDjMsdqtgNBTYgm#<0Vj2ylP^006kw{|LMRGU`N^cb#;w&`B5N2mk_#eVI-6dBwkBh2cZxvwp#!S-g={48#Pa`<L=ct1FQv9K7b)4z6ZYp;$2SI#DVX<zogPYZ@;R{|yI63~hKB(Tn)$jJJ-e!tUue|0qo`EzvHa1R@5WJBsWtaupo1+`cJJYXdbTf;UtEK=gQYF6yEhKqCG{X2yukDbH!J8NL!x@52+6W*gJXXmfo?$pq9K0000JQK<wakVCiA#Rz}(y}h8`l=EIy0ZeT*muliI+kL3<X6L8lOuRva)i&KB9cJJF000r#WxE=rm6jK=y+2jIK(LgPpc3-vl1+8}BR72<7y>G~;%WS$g33z3G=JsXsU-&G8OR-0qCy)L2}dWKK?2YDTA`2__2+}C+?5VaQu^AoTB4-)mKg%@vOFiRvI&!bGZ6up00000002<u#|tWV3JCc@hR29ozKv8jlS`N}#;$2;MabvdpW~keAaDAJI0m?>Yb`g24xVrV$EpV76%|Z@=$fQ8@m^Ki&IPc___qLoWdHyn'
        b'Ma<MmcoYD_r^Dxl)k~}B>tY0&)nx83|726Qdn+i%Lr15&<0Y~5=nHK3&&km|T*rotFH#_Y3Ss7+7;1PWToMp3{m~jvql%q_q?zR&teBmFq_{TAAO!b1We>R(2NC9)o|L~W5@L{f57?$^WM5QX!(<@TB2Q&1VO-Xc$zK2pOxqzRg;{4_Lq8}`KC6Li#XjDBKNiW*<62eK%1d}L!^oni(7rW&{J_ax&bP5l?AqPkaVct4l}zau#&OWKT*$31wJ&OzS~h3HD;R-PP&c{l8QU6(LSRn#<+_HB=Gc+7?b5+FH?A{`xk&^?7IfL79cLi#WZ5SyDku5l02pigfhPmMBzOHs>N!Wg;wOk#`gu^-Jc{=?Kjw<BY)=s8#sqvwF_M1d29ftcp2(*5qHtn5yzwggTB<U^9Z)nHud8(FMPLJx&PmM0jpkdlxs?9>Zln<ctmDpH<rOzHn|Dy7|1C-YR%JD$IdXl2DLSeco(PMPqAC*}O=0R#N5^7uzTL(7x9QexhBs!F0|;XVEB7JTs!i9bBZg!Cgqw$L>O2UWYYSnCRtO7xI6pq|jPGbHSTCx89K;&yp?ZPSS?sUi>EsaDo=iJUf?B^|mgPerbTb7`Z6(RB%b@~xD6I!SC)B|Y2{0*j*(!r>O_f{=Di5fg3#KLu$Ie+fWpdGqV4d%@8M73^MTu?#*)r@4O$|5qfP2gddu*D@OIu!Ul;;jTC}*4A>i5LY-%{eThf{*<s_7xQ!#W}}$jBR02qQ;%hht{CYuYXey%NY~b;ObV2xw%cN4lQA9bACAti@;$4aprEgbHV;i!cmPFBc1o(M6mjALlk<3C`vVSC~p}vEW#ZkYco+EU@SfuJT+lm;HLEwcFnCdAUf7v0MbdAFx4DuGl%+c1Gj&5^JnhaG}@<z7Ngfc+BOU;es>zmA-nnWNNC_F0V^@iJ5JPTtE$NS(`FV)odIbh7Fd+GXOIGrgpG-Mk@!Db4<F9XuJ+>hoMfxF;-0lSqY?%EB!ZItZxG&R#D&_'
        b'dCrgPmOEgq$UIK;sLMc@K&7sVAPnlE-K#QkR?={iLu4`PR|ho3q^D60{Cf_*zdf`cI?i(RD}0U}978}zAY+Su0~@XhBZBp8LjJ!`Wg_P6B_3d>aa2>70~>%B(`4a|$~OGmN7B_}1AcsGMTkJXs2oJU6eVFfPD)ItOc8OKejMaK{Pn)x;(5dnj*?RV5h>s(|FfkWX{s9Iby@wn42Vo%<I|hNF5>0&MRagCxPu)O9tnd5>1rEEUK^}d^r9QeyNr{-TbUs^AX+f+m#MUJLr$&n2N}cF2hHPBie#`t3|IhfsW-JHQ!omny9hv-=-Y>dn_;TjBf>fQyM6Ji<`FqdV{XO3Y5Bz-K&&@o-~FbLHwJ$GF_EPka|1??{vX0;iHnQH^jeropE>iSn?oI7h8<8Wnh?MI1cak>ph7^U#38SCsU%R*Ivh3O9af!Z%4LLsR<*nXbo$8DHeeJhrA`p3u>w&wMBxpeA1?P}k=*TtR)xdT)!UNp#rnU?GQ{2a`kgqUHIM$2Bv2`f8Zn1I?EkFZCUjWGk4c)rA1zkG+6;x>E*{?rG^O^}u0BtC--NBy*h9Y;#-C-1h}^VgE9`IZLC$Zr(ArSL_FI^*{5t&a&2eN0?CvMOAerrkT*2f2TO9VygrSvH5MWKUXpU-UrMztYaBl!2kJO^m64zzqXKWG$VN`$<3v0WlhgshY=xp|Gktxffg|;yftk#(JCd<G@+ihDeP%GS;u^YrB0brg|%sZvPF3=9`3<0?;`b!~RnOJ{kJr1Ro5s4KT5g;f_xUUkiN$CRj@y(mtW#{u)TC5hOkyWQYuEZ7enMHg{<C~Dp8@xhgH$&K%g)dJ4!FO}wJ^~@D_fS06JG;|D4YMxDi!>umAumXL6e6wE*g+{c?<Uksnc2fdf-F=CxlGZVk`0qFM_GDqbTgy__t2e9Zy~aVhxSm#TrCNP4;8o<+)zXL51zcFksT?M3Pp7E;|S19XN}-FV|TM6wop*6J-r{y+DUbV)%Hmq2huQ!frKsq'
        b'sUe)TTG64kQy3tPx)wdJf&Ul11?|&e(?e}%^fas~^;nm$Ux3z@vX(yj%nn>l{?d33TXm7!22K^LC|WAJq!P-zUB^~S+cxh#qm;=K;|QPSmch{}Bv}GFK;GD(CbD?~t=EHw2gWq=>B2&y0i>STXoZBDY-wp7RKOqus1(Gs#ZwCu!3IF5AcJx?;D5{UtIk7ZLNnKk$kvH%oYm-k_<YP*8_Y&q3R=m>O(`UYqu$3X)A(-Ba%TFt_CS_jssJmyqSruu8k2I0R<`4M6JA_tSFC^m``BN~p2lAN!*8szYC`s?I;gm9q?E;O`Svj2f4HSB#T+zY^N)*&T0D05eyRh%XHh>e$q`tnlJ2KsPsHE__h)<RTaY@eZnvlf)k@Pi0cU36>qGUAoe1RBvF50KYk7}zoq>u+Mg)K?e>*JiW-r`7pthZUc=7#w6ExM`;stk1CI;1G%O{c~U6_kqvph4S=$_!s1+C=S@v}^9!R$Y;&_vmpHz;7l&DeqQdrh#wf+{SKCCF=qf_4lD{gzv~B!S~v=L4dXn8AKNl*Guhsnvfi5VpX^N~+TDM&Nk(`Dvs!he!E72$>D8hwFGy(n2|fRGOw{3}!A>81(*8CH|vlj!6cf&Komo!W>Xq&f><-6)so=FtDzGHtJHK!TzKg)l-vc1%ajyo@>{xo|)LAR?TeksnF4$bJgVqPZaXsP%SzH%8FNrTOdgz7f-IlUEvchlqJb)C`A9>@maD!lg`n8A&Gs6ZcZgaPLwRmekV5J`TP<}9~L803=n=<<urrZ*NxSH+*&*ucqCqC0ijeA<*XTuJ|RJZn74o#piGNjCKigm9P-t+BbhRy%2PdA{Zb1(`;4@+Blj(ABUt#)A(MXn&<T|}3^uydC2wX+(oiOkRL>;qhLE7W`Lj>(Sk82*ZlZ*qfjuvEisg!E*B2A&^JB^kOAJ%4Mllov6aZngOsJZ1s(Sh?+Axey80)rBmC2`42!ZaURot@d3$k$f3@S++FIJLCpgBc3i?rV<kzV8{'
        b'`?EJi{XJ~4yiUn;lb#-;mN>w)A}uYz#Wt!&;i@(sa&Tk--#RquOX~L&g=yIE^O0zw1d$YIQEj3VD@Av{+_a0|x*}cQ>e1G5tm#Q)f1}uCK;zmU08qfNTghJX%E+qqp?|}Qg?iuR@3>k8`w>koIiAE-2+D_n<(BiaB}tN3ajYX!SNB`<;O+ZFe4D^JPDRfe_!0aIsjJ8-3pC@PMo4V3e&aV(*(JEE;Pq4Suzwvi2tctj9pAJ<oLHeBbYgb$j5}_9{>%>J_lKf2gPWBI@6<Z0m_UEYDxja=35h>AtWZWFT94O$AK(UOfamN3Y-3J&F_K5Yi(qs?C1no14xekhWog}9hb!EL5fA$D8&$WmN(pnxa-4XWY4UxB%q2760=JR`V1{=7Bd!B4J8r%i+zMBCltsZ@_xLCv6JCH_Sq&QMOo4gWZYP+o20ROgWXQS#XE^#lu&I9GYvv3zpcTd0<dD$FYCt`2`5vME3A;~;Z;Ri*7I?ZHliORZsGKV=g3b#AJYVFn5|tGbRrrb{a#c!(L&%59J9z2s_GA9X+ItNUQY{24cw})aez<nFpY4{<dh`xM2G^`Nu(*Bx%qt)nFV=n6@=ZDpnaZnPH2dAo&$%I2AU>*orK5DyPaM8bS@subiZB9zYi!hqMsd3rR$F7`;b^|2<JZLy!NB;yfG}3H{f2Uf09K*L|7=OVbyk{+d@j+5%yH+Ed04$2sO&}%Two8;0K}x@WmU=}`j$N?l5quo8Wz(-ja!Qrw`#QBW(q*3KYV^pOOcxNJ4d_kFOn45d<^fYY=;Kb0ro>;(vW{Q=c@J~v@wul<fI`~({iTcp}Mok*iOnDecWJmh>0b-0iq~!(X)Q#ZaB0yTwmARd8u=okmG;!Y=cGsQn*R3)n^qzQqwUV?@&Ozk>4CpXH>`!&>jbDS^++%y8mr-CZ^rUhbN67h}uYY-p$=rrPcF=xxv==(t_MuD}4fPOn8%LOH7^K>vA8?bWvTqjH@mBV?<-3Vlhcd`YVzVPDFcU'
        b'iRzF|8_@eigG5M)r!9~4boqy$y(@E_)=)Sm*jX|=_8p~%fYlTG2-ic%ERl4WhSnz@pz7er%VnwenOx@4l-Ois#w_Ux_2L|;rPX^#0G`s%v-xvN{P^Nd$C;lB$_-@PeyP?th7EcU@#%qZy&lGlyG$&YaPhr`9V<h^LRQ<OdgO`=iG!0-RUcTskj|-FnULPoCc}K%r0)_}_mvZIfHlWHeQj+1zzpj_f8IbFo0RuzP)vIDS1JNu8!ng{PLI+@0ghxE{|4iWOgive1BDR`sL<KLr7`@60lA>ABFVW6S2{3^e1UGK_TbvSIVE=N6!w^4%j392#_}u7fNM_7>(kZd;80=KIj;hU8u%0%NrE44Cn^-1`uy)|6{!ek-&xxtUDh7Su~8aKC7#~)!yuj5RNeL(uGkih*9;ux_gte8@Bd_Mmz5gtNSRq3qr(0|DWFcxuP+t<1X#e4GE0YSzR<9Ii?aL34a6;V4qk?y8&yr0-dXn~pOjE|pB(`5P8V$wIi=CCpGC*ieUAq?!}?p6VPm(NFE+I~X^30wT1qc=awih3hO&XL5i9|<8m9-3!G%Q!lRpick6maK;62G-sib8Kx0vqSR(`+F#ZYL<lvzmKQx<ui3iY4}%>(hnR^*6lqz&}qU9hkv%PZ%^0njG=g9aZg5Zfi)FN+BVk?wz|^wyWai_2pBr*xQn%|Oa5rJXHwWa6i+{Z0e0y0|P(5aL(Vq{LTqJ9oxfDsbT2b6>8ER6HnPdO<rx9cX^c&1%)YCnqZa$?G~?zI$wotTu`W>`K=1jnH5gF(}3KC2u>@eGt!y9Vat<(Y)5bJ${b@#*1BOB@$H9ou3UM%H}ixUJ~KwpIJx9gi`Q=d9%(he!{2OW4_xQ`vNGd+A-SGVT5dLUWI36Zt4KdFvm&SiTV00rfx)UcK8{1$tOf>qBq1T1&z@N=5*5LtsO>lEXw(Q<~WiqjfGwaZe{rw5FV&5uxYoIRw(9Ap)$mfsuRh=1%fYEDPn0F$`|T=5-X;uUcFHQ'
        b'SA4xvRo(U=v}F<v==;RpWIVOLy-`<vq>ymaLErt|DA})Jdn`aF?R@STv4x5FA{(A2E@W5d1=C_wk8<ce3jUq#S^?Mr5_9kJg&f&{z`nL%R9u(BKPvwWJN!i!_v`1FBQI-n`-0r|3zuL}gIt5VK$mrTh~3AOtFEJO0bTIf`VLRIdYRrzK$IriB?6`p|7KnywDE-S(lc!-i9eaMpE%#NO6;IZ5(5mQD*m3B9k5EYoRrJe3wnT~AbIf-jZGdtEh_eTk$VL(EZWImZ&e`2u@-F_^`%Z8vtf8eeD9)g3te4FD;rRi{K`!g@{W!{6cxfQ40|a{N;*9QaU}J%Ch3d<KY~2>XmCW0!(#qF7g!3n1ktDRgoJwzlm#IvVP3tuRKI}Lcw;+aXC~22Fbailqvpa{DF?O4r&GB0HTg|+_%RI*zuWjH9^4M{PtH8y{wYNS_zo5S$4AGiVOA720!-CC6n-+)G33;b_uMxUVCpdlQAxv7@xJSXHI5S)Ha(%0yc7*I@~!yq2Ml1v4Bqr#n9HMmZlaI!D3s*u2a@pfm!DSYJbM(e#glga1arnVcV&9hXMWJh5~gcTiJa?L`d?s-vsD}h5w1$EQ}aewuK<j%R2YL=f7CSNE(LJNk8P$Yx=c?jR6AC=z`@`mEb4@)Y(-3s4#MM<VqkHij;|);?v72N(l{L~4w|rdi7zbM<2T77VZw-d3=9iw(=1Xode@)`s0;nRoteo->$q*>Az4d+ZYN;U>>H5fC^D8QC@eS8O1`}tkvU6npaWE17wHt&Va^2=e9iHL?DyZ1Jo*T2d9>qLmINTxfF;pxLgBDetY!}py*(C^27ZHiUxl^6P=6>Yx8F*OGm}&k^znjO{K?>|CBz&1;jV6tofO+CX&pT>`B4Sr=CrEf^bhU;a&6B-?SWc@m}s_jkiVZ0X|D2afx_G8H}b!iyk3^d=8XnH)@vWe&e8uF<ZE_ABDgEnxh0E8xlt884@NM@1r#{rcn^F+i`1BV2Je0Nbbpa#d|!yY'
        b'gfPc~{G|g5M@SsYX{gB=jaAON^RO57KJa7;vfmWuo68o3rGLGOQh0SY-Svg5*<zVC56CqIaLZQCh}T>@9%}){g*5_Ef5IC4=EL7jnrTg=gXKAPPq|ViIZlP8EafOvsriZpflk^K2S*_$N%#}KvK!nHhNGTBLq<YFG0K*x6N`vK{rmCc&!Ys>exWp2$oeC{v{uF-+9KS9nk9=c+&H1d3zGYl?C*Vm8rpheI0mCL+J`XI8H81#d^}rE2nSRw`ns<vQ$^>;FL|eBBi|z&{eBs>ZN8KcRPoq`y(V&03xY2$Ufx(1QMKzY_aGAZ*oPmF(Khnpr}}<!q%R5b*s?UD(8r;~3+QN#q46oG2#2S(0XJB}bmRA+6Uyfx&*qbo>DRxXax17t0B&wzWh84UTGlF^Z;IimrC{hbL@T80<@or%F0d|La&f*3XDV-`*{_OLD$)x=Fj4QSXQilh-=rAgS>8fBeW%`Frg-d(F4A{<3E_QGnOmMuO|H9>CJk=l&|V#iPDt9+0y+Ztk8F<?M&O^Y>hnBjGO(T3dkDO8Fx=mw5;NC7&Jh-Tqb8nnP^H1U;7Oh+iT`R0#j4FRvqG0qdzSnHKX$MAX|fT9fFn{WA1TdVr^2c5Jhta?P9P&Yy2U!dFYCbZo2)mUZ86qjqxX$g?canz<W(7Y9b=T1n+VV4Ux|D7Bfs40pgYu5vqAt92XBP`eL&ANF%xXKyr4c?RbxIB;wspHrEGa3lm-U5%N<Krk2lpxFgK!k!UBT1Kifa0;=hiu2#1MsrdD-KF;Ti7szv&_#(Hp}Q&&yFqw?*wzrYYdo6p1Vw`71Rd=1yAxE|?O>{LB>0+#u=V%hch4QCm8#4|d278tLh(FOQN>bpwgptA&OK>N<&At#i)4;k5EEf#uw`0R_lErkP(P=zc9T*6|6&m`5EyrbvmsLMG;{rh3s{5wj18AglTvz-wgVM<(#IMs4xImaFem)IDZc=db0Qp&#992(Dx#V~fj620yLBD)K1%Tg-rPv9~w'
        b'8Db~($bX3*B6~_-wy;xn+hr%JK5QFRV2<anP8sq{8{sv^vsS{LOauS497uFLPb~9U;^V9sxViEEmc@=jPc-1bbh+?3cu3Xm@Kj-6VbPlA`LoTnzuTTET$d1Pm6Z}1WwD#tGn(uw?>;r=r~l2Qx7Mes3l2Zr1kZKx1Znl7uc@9rc2!;rc1??r|LWt27Y1m7v@%$`q6~dk$^t?zL<KY3=hq!I7pkWjJeu&RhERUw(qJjM3rFeWsu$*#!hO3mG5M-Moz;5rB~PBraSr;A;ufSdZCUNt1%qrT?#a)667Wkmi}KIpP+8*Z!l$*DE80AMCFas7!QMTJsBHK>K~zlgH>sPw@XmlZm01kC=<H8yy4f|3bhr}_BqG2V`o!WI@xvjJg?F|7N=;E|NA+JEsvrk7BFHxdNiZv1olOeVy{nj{8kK`K=wzg?zlvwLpw8mMp`8$jl1;Mqj6+WK@UI<0N${EAY6xYz2qm^fDKX^Hk`?s`+Hzecf`^OsjX6XX=<w>;)X}N&d=LKq+`@rc?K>PAz3$UOBs}<QYqtnVlLA*B`T<5pXZ8I(oMU5@p3Y4_jYZ}+M7Ktu&pe(7UJcBgl_(7x6$fi4kQFEi{%*Vt;YP83{Up3|ywr=|k_iNF-<_T}aF@l3Op(_(N3V6wa+Y~BLfLUAryhTi0G4c+fp%Sn2O0J`Dc!*xD4`3v?Y4=0r})f`+%)FZ0d0GR0#U9CVLKT8KPvOw#>Myho|Rm~#t42<4$DsuUrfZwwdBy4^-fw-WP!ndr=jZj%P_;76#=uaKuu&kSa;1Ten-80m%Hp(uw36D4bYO%TVG9G4QH`BvJ6GSZoPidVws$}frRjy_+I$fs8S`$yFB$@9p5hzu%K??uT$a2-2NrCdB%$PicEda9)LO~VgbHVu?p*^;;O>x8JNhCCR0VWRVfNzb`tg1#vwNJ@Ej=H+VWF!e&g$tJ`^Fy)!GyI{}L1JI8(o>h>5N~6<Q*k>qD5$RC&X=G`C%KKaal-iVB8XuM6AT'
        b'sN5~BSEJs#_!jZ(#@;9=`tfIrQ@B9NXy&#Fq~gZ<yR>DX3RPH}@8X6n)WxMr?X2YMts^4{I#|j;BCn;7(K2da_kNUkS{TkJNS<0_O2=Io=IL@Ee=uNjtp^zTq-8Qy4-0_+6*A!3D{r=O>C-<0*q7y;pfp#(N>dYiXU2cP_7~bL{dt^YWXDbOgN~NInFH^;?M52;z+q@N*=72}IXyL~d0~CHaJ3?SX}fq=0m?#x*GmN;xv)U*Bg8z3aZuK;K?Pt^eh{3r4@cs_puFI^%_~5WVg1yUGa`pcm`8|OD*8>GM}%5w68gLe?r>DS>0f<hGY7sfCl|CNSZmezB8?1#9)#%B9>{RtKm_q%R3`#gfW@PNUWg{{QqawC6R~=<@o3)<3_>ojBH5sqMF)bui%o;xd+<UXULZrEUPj((uMzs`l?=`DtKNk<Qxri({SH0bB4U1juu-lO5mZIw09hFPatA0rEH$XkVyoadL#2L$;g?^Zbj(Ishg}T5-2OW-wSR-f;M|sow!MlD;xr_Z4Ycn;VcPV@@xc)8vh4FQ5fia(H0DmjWCzb!#ucX*ONHlH7g#J_8>x0UjthY-s~Q5Og8Hv4gP*2CZ9Q6U<DydQGOqb{0+M18flDs3FA3B{NSm5d*AJQjgVJi@H5P6T)sg#4&XoMx7L6Rgn}Hj>gIj~JT%2O(v3?zsrCb7zF_nc|xRu!}3=`zEx1<~z%s|MeKBb|CaMjvf3(?c-u@sYMVjt)*dNlxlV*D1U?lh)b(m_9<-RcPbojkRhqJssGV-FPC`zM@MM3)baAr6u^9)A{<l&x4Z!cn*N_Dea4?NMP`Roz~mJm5*MA3s+hD5(qbpaA|WoxK<46}Nq$u*LPjC3DQ`aLbZW)!}M$lpgWg30HznU%12nWpm6p+C_o<lSQAeY$Vt1+_AD65L$jXfcs*my^?*p%oXK36m@V#NiTw)38$T$ZHCMC)FF21j#RLzj;bov_{58o=W>Yk+C)S;=63`N6;Qqq_-24At*Ovp'
        b'<JQ-BI|#CBNeBV||Np=M01yBF|NsC0|L_0+0ssI1|NsC0|Nr~|0RR90|NsC0|NaC2|NsC0`Tzg_{ziAbPv9Pm*4%YvGQjKS=oUJ<=$~rhC%kovH-&n|4Jxz<!|VlbtC%;MH)u*^oIYC#tq=eJ00K1=q?|_!rn8f<=pUojcs8j3004PRF)b4NkXOG4ru>ZwQ}2d7z&n@N>BU))I^V_Fs$m2nJ|6x_O%Jbfc_M@D{%Y;#RHu`?@*%A(D}o*bSL4;{GPGW-q<e{PuN#4*hW~D&?Z5>-RMPOD2XW%von%J(&VR)6>jX=}Ngmt)2j{svgG#AWd|CsN;|Qer+T97F=0!1p0tJ|lrxhx`MeW!~$Us<t0008QrNjyV38Qm-GH~3^;4Whn7d*A2lJD^BpCq0dF!KlulIz`kidZ&TG%IT@{0txf00APe?NNn<0BaY@f-$T14P_`es%H2z<QL!I`+k81FMp9XJ2<kvvq;^BHC>*o%Wh_x*ZY~6_CpjGvyGh!YU=f!%%(eeup>tte?GP2sKqs=KhXs~h{#%+Y6-EDo0}4%iW!@L00000008wC`6sf39QzS@zQ!AbLv1cx6KQEV=<uhC@sIjMq3VUK=A(SA@t}X~3?>l$kIAyN%TG>!JVzlAek_M`j>o$XXM{&jUH||90001f>Roo6QdC8&>`fI}Xz>>je;ZaV28VCY$Qx*F1*M8<66vupSXhJfA%-ta&tmJ%|0(^(;y?fZ7G>6S4@pZ$jA+13zA?E!5o@6$f5WpYnc1Z2!h5jqR;CVPd|-XW&{>QwN#L0#C}a@s%Ld-eyd$*_5-ba}zYCK9=Fn#aCU^iEMg@VezWZ>LlxB^p9#}PNI@7um3^u^<$qOQR38O&NoS1NJnHUW3>sP?cq6vZGEhR5dj*r_N^J_Q$PEf-}>@WDnl7!W(znp{f@hw=5z+Utl;YXwZ@P3!*%?YBp%e~m{E?>fT0CI4Qz?9U&65ZgLC>gzA#{vjP^WNZC3S~hFE+|+F$DoXN'
        b'y>u=^Z^@4)4;HyV?%+t`Ue@BT2dIur5K|+>00s*<s4}{e9W=p^Kxs465NToBhnclYw|wU;-I~g@ku7!JloJa$xgVIl-`cJ_+peC%v5I^4sZB!ffgqT#%!ahGZ|S}QOz~{~+-Q~hDhoiJS7FDaOQCH+f>yf&*c{}{Wdo)fE;k-mDoY4RK&0tc?$ut(6a=`mb62^Ogm!>AmsmH`6BQ);bRPE45T+)89HCBZ)XUI|XtO|U9dUdE>t2mq^Vmk6Ea~_qHBRw!dRWOe>>(~@+`Wq+*xg|kuNf+*;oSQzETJB~Iyh#im!w9#AM%VpZd1Di$_;_mIm&`z6%X!?R3RJkUV%kRdwj|ZlnLrj_5wfo{E#C_iG=_fS5~}9`Ze5UW-Rq=--oc0wMvQ$1SVRtik%d8)Fv#PM>zKRvL1VnDfQ-m_n}@`$SLJeBx=8av8YU8`GS-XB>6PpiJv+VN%n0?jut_}&{SzI&mF`tt(%H5uMQ#HNpXL`4}=6{aOXjf-yJ~zKagYfc>NVjgmrG2!Zdla`y{gTY~lo8sd?p~sILQ(!~*VYIe(dJt!=SUC}r4A@48C3!E9`(kSC(2l;|wY{iX)HhltRLgpVn}J$wV5SzMK=8p_`0wJQ}|SsJ5sYu#F1DmxjIcf_WGl|0H~fX<d{%h9x^7>ngWP`Q<zgylGZRETFlTtkc}T7+5w0!Xersn~Xk9X(0S;o^ZJ$cqy%(Qy=u?+h@vB~#qyN633~Dnd$!Hv_utIZ?aF;^tp^tWbV+<&XDHhQfhRr{C~t(2a}5Hl=46et`K-{+1Z@sy&m(2enf%w0plc-}%tfNphX!fM6!(z44MO6770mm_%1XIL^hbE=LG&2w`QcLPKDbZkSpZDeTw8Nx7Vus`Vw3QcW8-e*`aetRS|r>o3*YasSt({$XA9LSwnh#Tep#v~S~9BuWYKaNU5=6{4BE)+*^R+9U|YVzmx36ZV+IPYG4T_?MQa;Z$z<2O>xfv}Wxm<oHmMm&Tokw-c_t(w15W'
        b'I(%DF%Z^@U@_pqA+eKp$brKF7KU#$>r}ifb@I!!jjnFjuxe?^7s|Vi2TK#z6>I73O$QV4F0YWIAqJ&;53^9N>6ihpSMhFrpjQ~8sSsa)1AC4-j&>T8Yv0R`QC)qj?ZAi!niM`q(XNJr3*^jS4f}Tq5m&-(e{Re298}jQ-NA|oe+O*%YM0)N9MREJQ@lzBpGhxLzrwU?*u+nReKp+B<7A6Dz@YaJeD4+3T^qpUw*Fb1<d<MR1#lrNy{0EqbglFg&*Ia){4!20?(?TsZ8p3N`sqVLbQCM*%^impw#uOTgw66Lb$gcw~>0rbbaA8ccRe6U6jcBaQ8-Z%7(N9&4T>M&14y5tt-K%H@Z?CkJ#-li?QR?<3MrZD77(Dfg-7Jdcq5KwH&W&=)l{G9(c=kZ`s~xf~k_2s$QPlx)o0Pok1dm}4NDKCl-EGmqmapIw*K!L0n9K@-qwJbwR*-BBNHn?w_&T3=^}BBSxq9)LJMSp2ZZL326iNB>pG|ud;l@Wl!R7xk`2xL2q@aXhidyG>3DhuvTTW-3gh#)#ng7-+OGy*401-TsPs~67US}f(Ha6*)hx$$QiG$BYq+c6{6Q*9A+<F>N`4v9f>P<?tzTDEv66DkQ^QjRei9gjG8UJuH;6k+DsCy~sghhc(7>+Euk@|)&rq6P_3tqQ5X;EXgfuH+7lv3h%C6c>${t!yHs`K9jdS2IP;2%1biGa~DtWXLPYJrd~3PaLWSBg1F1;kw_t74O~+IDywP`SaLc%g89@2XYIoxUu~yid&+H+wdJ!r2le^q{AcaoSz7D)0U(o`e?H)I$f?yH+I)--l=2>~h+Z!QdB~_gv~DS&1UgFLzwi@N?qpezt%Z6Jr7V(m>sQEW`v1aB9?llG05s7L*$gXCo+os>F<TReQ|o8x)E}^hFEk$e^l9;XYFod2HS8^^1$=KA26LV|+gSgN);w9S_MlKYXK}RNOC)2x=7AD8ss9rqpJSGePRO-n-qfye{b6GtGPnD7(i$Oe)<#'
        b'TdL5uDWfAwdfZd|r?UyefUYq#@S0QslQ4qWiBt#76$q-AWM^Kr+j)DRR&KR%NhFU{fuqO&>f~k3A!GS+^{%X>Y!05|a9LBlvnlT*fYwl?q@TblN>J-~$tNyXkS;7CqHLjbS$Cn5T|R(I2PuBE*X!91rM+HwF)d>i#AFBDOG#kK;44X1Tgb`ZYtE~2z>Qsdr#suKD&(2up{L_Cf#>g3z+0^vMqwz`0%75~gzw|4-_HBnD@N<YyNRPq=$St2qq*!s92h-&0RztU0f|qDhOAN$y#E?{xMG34jhUty;s}_-F^zSiuu<i70An7wtg4JSmXvD1I{QfUxnw{UVP`HD==HW`F04HL!qjNp<X<meUbzTJ;j)ZJzq-*p?3h5}SibX>ot;f+f)7p=W50<pb)AV=ozoA-q8nMb1xQfq4$o;0A^J67z+iHTG{6(SpIms?53Mp5EV%h%^Sla}-)*{GlNu;cR!V~Mkql2BfG!c9dyiXyy?P~Kq&w^=Ie1#$|4~TsjU?c%Qt^95v6Qi9Kyh_h=5NMm!u~!R4fauH1EHBu-a3ca`0Rr@NPoq{jep2-pe&5)7UW>V&&y|@|G>*9)28KEE~$(<yY;zW#0mHp?H>C(A$<dD0Xgw;b1iHK9L=4w<y5~mJ_4Y^0ymJXmuq_=eSbs)hB7cS+dK4XH|IS}z&I2AAzlP)71agIN%Nv~3tzX-cCp;$qni^*T8HPTT`_cx#nOnP{c-O}%otkuhS3ze(cS4XCfYQ~UjfuK?g4@H^VbZNrSITMq9m<WJ{C<^>|(_Dx_jj}T?j@KuW`U8NXVK)-@+ibP{MV@g2D+R{+Fu3MGQbg+0GTQesmd%+cLp1CdEZ^3V41mB6eSyqQ`DV$U*{RK?qXE1*I1GAQ^Zug?$iMYAfR)p#tT5s{^|3FSv9(t(+k{+mdiz-9k^dfDVF+dTNe;F02$6`_UfJ-Zkm2uXcB#Hf-z&Q`oBcrFsRJ0~9vRL%!~h_AV2%{MZD?t}^x-AOpukHgN1Y'
        b'+oVYSGfVQ>kC*Cf%q)C&*97sx5;LyRT1jeX1MgZf6GDwLES9w`&7b5iGYfpGStoY*wa9EL9nX{{w*oe-J+7~}J>HBfh+q(Qpp@)8P!!I?q-VNB6WYj>pAAye&uQ%HgN|_`4uZz778Cyv9^hp=cAwHR+<)97%3klqMuEx_!prMey_pGQAqpu{_D%459Rxus*YM!6%&C<rcb9KimYLYOp>MWr?SW*Bz!Z>~#NfYK{SurUbJS%G<LV^1N;~~a(z6Qt;EWEWfKpIs7Z`)0Q;uxII_O;sJrJXLBT$}g<l<eYuGvC!)S;s&Iw&mCPwwcYx25F~v=aOzfVYOag7UU&(F{XC)Yl^K1A34v6^|F8TbKDJ<H^j<SfJEPRPQpT@ZHD+l^#0DtSFsbJ3R9NX-t&M!|0sYV-k`yzB|#!GGH_d3!d9Y;GpiAw)YJXU=(R)*I}vxc1X+vI8-yZ@U;fPBxbSB%oQ;MC!Hu8dUiNao|Ez4^fo6td*8{Q?pjE<l_yo6{rBAb>bAW-!tHjIip0OCo#CFQd~Ii?B`UeUMO+J25TYQ7c0VJ`v%9KxzIWiN9Rj5YljDLYUwAXwvTl)WVp+1srco@Hx+snFuBDRNE9=B2dN|;fpnQB)4>Z2nefZR=6ZK{@>PY7eexJnXTwWF7Av>3cn|d3Kyz9GUPza7GHXGy*kk>_5=nxRKwnLWCDJb?qIeMZB&Kz=Deh`fa7tt5r0LJ4VAFyI_AEMU?n_8+|hRH7wp|KFlHHBk|VyFe~8<;Q{5j!8we61iS7?SHrVli_&EdBPx()Oqe7^FUeqqgsrJ5`z@QYl3HhbIf>&>vt7H$UW-WK>m_JUgZ_L<4=9Cc^KHY!=T5YJAMc?lRf(MGm4t_z#;U>gP7Mc_J`Z*$XWgl|}YXmi$IB7P&TSrvVavc#habGh6rRequeq+mtP~vy1q#cMv2r>Tj|?^uM7bz*i)tuD}_><FWD`y5Jl`Y+}Jcn_Bd;3#-PTc~|S}zy#ikys=}>WoL9~'
        b'+YyC#m?&jkxk(?n>Y*B^S-)XH0JaOGiMw$B`u&B(XA1cJOLI!{9*((GIYSWqjws->=?`t%QBQ}&lJtKfO+EPS)s$;DcqK)J{Hq>Fy0k&%Mh*eP4XaEzkXtb(cPw7#3{nU0pooQmXZN5pT25}s8z%3u{B*_6DPp8ANw1;rKrC@aJ+-zD#aPb<CO45rzAoqjpY9`<b^N_vy6;PGNh-p2@M4&E1Ssmf0DJv#Vh0iz5A;IWPZwQc<0uX4>V2V(8kj;vf>=?i-R(Tsu8O62p@Pn)?(RZ;ZN(<mmLF-M%$r-wP#=W$Ja?PyGNRZtnPS+o$}<gfRyZiEE^rR97~3Ph5o1%BprU}qWX9a_^(k3jL006&^4W2tg};%m^aK2C>ED_{NUKOXmTXgG+qf7!3A%seKDLI~St`vKyzR@}KnwBcu6PS}LcM=D8{`Z0;H3IxcEW2Vkc&Pasfxfk=k4u>b=lSQ()=Wr-6)L6{-Fw|F2klWTro=aIw6QRpt9YvNuI_9ksHfL_tp0hR;kHjY(cK0JP3lVc=OX12kKF@LU#_LPM8p!2`X3ochs7KR`u{y?FT7BW=a6!rP4aU{8Sujl^ttQRIxQbgGjARgi`9HKy5RJEL<uj$V>@LDM%8n##`lyz}PrJ_Wu8U`}^PTn<x7pmNA$4;q$cD<^tyB2Lu2OEHM5xws-sAMP-LDNG_I$M~wpbA0I7@FKku6Tqm6kSsC3FKTT^WYSLx;CJkBNws1-zV)S_GvkTG9A#4ax-l)XXwn~2VesRE1z&-l4u+R`m`P~W9vHh_-qIWE_Z27yBL!6iUMQ7m^0I@F6u2XJv)Y7h2Xjhpc8(Ic<{q)c_h%}XvRE9ZZEeg*ZggBKolknh#z};}OPsQ(6G~o7jnQ*#vmJ|gk<<cO*9i2}s-g1UOsS9r*Fz9!IxoDH;pt20HN<1COKBB5p;3LARUD#k_kSud%!mLY+D5jcoYBCP0!!AHH_;==s^Uo*00z0d-&CSIu5_n=2IIS3I#V5Ee'
        b'LuJz*nz&C^dun^dk|DCbZ%;4J+LD+COlBgyYKEgjB~yC1<RJz_g4){xquh?7W4E;p#%H<;C~p#8*vT~BuCV!4VNUYGY)e-+)9ui<qJy=-CH3kIH5M&pg8}9vAMzUkE^qKC<N}2oOPbweid3GHbJ4=c^HH!BMKcyKUwPKiD>Gi8agkW9QzDO+n)T`Ay$7*JW@u7`@rKu;G<Y$fw&Ev0oPP{<A&0A7pUctkrXC1H9KX94Mch+G;XTG&Mvl47t0StF`jU5@X84eg{s2cRzA?;D{b)~;*rDDtWLrIj^;Tw_z_8*xtj_5vvTRmoS^rzW9rq3c9I_S9!5Uf(R!08ESBZ*%uoLmiXNWg+qT0Qoh^Az9u+jIeT<-Wzvd?72Z$bl&1?CIrIkZQ9mg@QpPU-uje}rbYF?Fq<s)kp<A3?0`8@4${2f&moAyC12;ou#EJFMh4tBb)j$gn->8!|H@{GS&)jVvCzDIk#wq2MWJ|Bu_C!X}(jpG$X<kBP;XBzpVvoflnQ-lnQ`cMSOrK^q^@9v13!3KBLN?XiBtcTVTf3i7wSl5rRl&F|wDOHfrR+*MMW+l<(y#O-(Pruo0tO~%5Yy4Dx8%h8%V?b%0U6ePLsfo#$XYO%7+gZpVsq<_J5uc4mq;G?K0ppk_oVblypt1Jt6_LdU8@lT6?-%c$6co$cH%ZHi8O?3B?%CZ-?oF`5$TeThJ|A%Xc74Nku28N|Y0R?Hk;`uAyL$$9AFLTYh_JYvD4H;RSInt1WmntnQrGtMoW9h1<yGIzu!39awDy#aZFvMw2ftm!mZT4&g!O%@)4~OLMeegfve1on03U?e&cccYI#p+YlY-gA4Hjm@=CBz7G(##5ZD{b~&!{>9$k{shBnJR6fG<U*cO=j;Oz4)t*y`}oWzHDiX<RNniSnD8YCDLMFEA4NWEKmtN`d&{ue*090d>sM$LfK277RtPpD{m-8Iy+mvFQD_eYe+}H$B<*)R~Ffib1kePO25%OeqV!rb#=AWp}iqL'
        b'6oSk6bQ*BDTeM{jwBjlcd7HrtS)E3bwH-a+ukkMNzX+e{4?8Im=&ooUDlBXns~n<E<(cP>YjkpPp4IsCrHf0vOZeWQe910c-K_ydME1n@jGfrHuL?^+*~C&FQudj%_OivL_nNU;N(-aLsP^b-KUX8}(cNs6Dns8GQ0<U|9Z)TS`tY&QON<n(RRPcWoXnfmcUS$Hj}04|z!$*~b`Y_BJH1Ed@5SE+*W|-Rn&6eKQ}HfzvZ;UCSibF?-_4C0gNnvstXbhDi{3ThEV{#2G63ai)QtTHY-UflBAF&`THv$-+Sv_a)&P8gNMd^>K`7u%90P2IVi2%Hkn2Y(=ElnT=3x|Xq4PFa39WBQia?YSqfe9ZoaUC#<)fbi;=C?=ZlJGL99&EHeJ2TSpZbOat-MxwWg*5PB+M52_wi{FLxX-5V$AQM13H_}rcrg}Fvjim6#WyMy{t!ykjwJW)MeWaU3bR=f8}&2016!l0hzL>b(Rshf8i?Atzdyn6Re_cnB0(-x+6{@m#Vs@bA6vg_*9uKAfgg7&{=QdRLvr?bIXl<zE_eExkF;T6DrpQBtjU=Jx5=>qya(~ZBXi>m2_~Gr=J`ZnCfy1{co$9gIMo^8OwFs+o!htKnp%%(;%1(W*86prL|s1@(S!acUQ$bef=fDb)gu9d6})R^TA^+ogACV4&JMrr3_NKIsh|@$mz89i?B`LeK1p_Eu)7;Q+ZKpW`7f3LtmWLXxpz76T20wb8}b%gosW+BFs`twhN|W@+3(lO=0QDTcsHtp8rkdp~NwOK&3~jyfmU#1^X^lB#!0i*p#?yq{LWg<Q-55$3A<1U1)<~?1Dv{h3uJ7nzSNBzDWaId)K%F@<VZh@}mFJVyw5!*oB0dagoyHLl%qV0LG}RiX7am;E}HrM)-d)C&D#)>*EcdJ-D44vZQ+b5?i;|7y)~D`Sy1L|IWNsgf6X@mJCNqr6&6L=V&WuCAJ}2lE^PYgtc|DPud`xS1Gd>U#1L!mQUAS-3XipC>w_S'
        b'^<@;Tks?YRY67U1g(L7iQ+0w0J~}-9JA`mZn$6%xJxoxf*X3<Z!PvHbAh`G3+XKlg83e8FE%?vlMboyUxPU7YD6h;iS6^;y=7&eUOWTBQP%ID)p>Q_nU$I$8@6u(z{SD?DJcvM=aHj#pJJ6$c1BW1e^3FqX%QmkShoV=ao`m@0x68V-&vs`>R;Gi$2Z<~CtX9+WiBs=EQLH9*uT~vpK|KS46G<`e(a~U)_N^82bc(_wv|DR<4g2UhddtRh4$KTryFM6juAT{{f^nOd&OKV?H;XVjApNf`ZDYZ6&0!GbXG1A<*c;<IeS_+Xxv2kNkq~ESaqH%2{EWuDCX$>6tK)Ws4mcX|&&gjNfV3-$zR==mgMhH>!$RkpUJL#<1s^x0GOT!;k<$tav#I0lCtAwhsG>)`HjoW*D-|2P4RPDG>QPBQ^tF*{M=UvWU4E{>jEGrKFPrYq;TnPW3w8aFI<@{7&2iX$NCVZE3|}igKd7)nfzP(Pm%Ce6=NHC8Y35C-@ciO4G&0r5F8dWQSS<#s5v#^Fyl}aqGd6hmuC6~OA^*^a?e>IQIgPZGC5X(3e0}L>B?hLgCJ@JXDA}g3YdVAJh8Uv^gk;wT3J{jho=7P?lr;;tTyY+0^Q;)=O)qCk*OOHU;XcH8c&6j07`W;Nep&qzA!gG(_I|tf)8t0^_<i)#-G)Og2qJOPTqq(7PSrVuw$Xh}<z5sShkZL$X+|s%=g0H_g^|!q+BmR7KG}~HqZ7L7Bqmrhpmo$_>~}EH_?GgpHL9RD;}h5KmBGB0w5c%Fp8z!B-*bn*lYRiwSHFZ({u)_z?%)W#xh#$NiO+T1WdocZ{sJ!SSoV&8-@hI??YA=`w8$WqS(+a}bBUHo!=GX7m#jTB;Y^km$K4u%Bh~%-vRqOz_`*)m-?1Lc-=?mdcSfu_9vYjkOoFx4Jn$GlF#tM*(KygoH1AK_%|)lBN=*ARsAsA)hsT8j7u6j$wYMXZDb7wR<s~Xi$a46wAu0D7bHn@u-}heL'
        b'PTgV>U_r+1suGnuLLI*wHgYH#T&TZKb;BY+mL3B5-X6BH0VJQB2_f=cDY}(#cVrhxi*;LPLsui|?e}a5Bsd~8vNHm8Mg`)G!4!KQHL9|Gkib?lHqO)7Zkp{bxnn->Vf^+Q=(m5RheyOSo7Z*+4aY`V*%G6d%xrV~kO37p+YT_3hR#bZ>bkCTf!hM&a!#Z+_wJlUVyGul+!lOQzN{?1^c@Li#jFw+H3oOWu7_a_H9WPHU_UcAxjfHPeGZRJ8WQryipeXp{pfE4uzAnK`x2EB4b>vQx^PsgN&o5Q_<5>3Zr6}hM@f^o;=loYDp0zH_Vfc?K?BQ1jNCgPtgKDGIZE?YX2}oXdb!MGZH(yiK8TkY5Is}C`>Z`y;66sx`?6|qmkQB&QtKo>{<QJ8sWtBbI@QOj$5m`yh(M!E<$;d8Gs`J0e4gdw2-tIVh8`({IP;t7#CUWu?^Mv<@q$X^7w2%=v-ovMEi(0&Xu=syIJ<E>!)wKx3<e{xOeNk}Nl40$FC(c-64FGU=f>5`<wAbZIi~kfVXQ$?671%Z#e08_;MXj8<eF_*zPcYNs;DVa^!}M;G6;1n-~Gzall=2#(}jxw2NhZ3LTac-8d5QQy*or|KT!r)_^j&nIGY2IvKo>L#;@VlM1uaYi}BGmMjo>OlO!$;PF8}kHDI-+nftC5Tz~)n|MUO<|NsC0|NsC0{{R2~|NsC0|NsC0|NsC0|NsC0|NsC0|NsC0|NsC0|NsC0vPYmTFE<6(3A&DS+s4b|SkM1*8wH5nmpK8%)fwru7etiT;sG6^@GYI5SEuyfEx@4w0000008|%(Nx;)$pVLxDmX>4}7$pDz019v_|2CRuAT2193Cc3iWG`Ah#>>$5(AyGO*Iu51bOAE}4jLL};(doE^cJ7vW~rVDr;HUx;E0vW4=|c<-;Co>3r6#ER<lTO?7i?;7~H6ZNdaW`53Aqpk1asR1=)5eq1)U`fitfJEsy{JVf6p?^UX1#dY}-U_m?xl{^@5nOe)E-'
        b'jw1UPe@^e(5&_v5$N&HU001e%f&c&jBH0s==zeY26yTH73(oX^#s$Zv|2lX~XljjO_{;K(o{OW?RK;#6bmjm603KBV0jI(O27PpfF%WGTUf799DNX}m_pZ<uL+>4*yO0^A!RZTOwdCTwAniRZB;zw3xPK%&R>K9*aXaPO{|)M(;HY#?!HR)WLuAsX==gy1xiYS1Dc(V{i-59$34<8`q8JbW00000019z{C;|Wgx;T#*d5?fv%(~d#<}V5pA#URP6oKf4e;CIt3?WX={sZGu;82CHm#&-O@zm;liZdFRW>)rav<Sn=z(x_U00000001VQuC`i;AyMuX)8fS56$IlDcfm2+Rl&diD@BtwfiU>4j-jb&5jwmF3NaNE%@&72?8HVR00000osSXp2~^=+loyUmXRcwV%`yZ>IU-g_y@W5Z>-y>?pPs2@YXYsFsK%KEki6_zPILTETs+lQapbA=n3cETm#}3u!?(vPzyJUS(q(mVqugY8-)o*2$`|V`m-pCPjCRF0!wd;mR8HwS6_8>$dW;?R1q{wZt@p{CiQH2z$jzjmnTFPHepdgjN1r1U8qtQnor_Koft&zfcuWuz9iM?S#))!D3>VKQXx)$#7T$V?^!taPmPG<j#xS$=*&i-g){p~>FzVR38+>Q~tG@M{un?pRDRzCpR={7R^7%WSef2R_?uEeAq!I#v9uNdTB?3StWD+pa6lwt4i4_=>In2@sPk&uL0*SOdYayFg+id9s2n*Y7lpbW#8d56kV9XRfpe`MHSNsqDW=k<^moC|rdfXETd-(NJf^p(j2sk^ymNG5HW260Av^vH%>hfQ|+)BO&?srg9;0Py`Eugvc*PSKdnjdauBc5S2fpe7d%0ZwXse2y?e?t(ZguLc9Tl|>!`G#2Jkv?4N;8AZTP*jbB%X;fZLaD|0TN2)NjG&C;)0cXNR((pHtr7QX#g!I8t>#OE1kQm>h_B#-@Ml$+Ctl;3mvexFLbDQVRoBuZyWF@B;eg+Y%uazF'
        b'IXN8~A6d(HwHQFc*CDKM+K7gfPM1j*dt{_Ri`TzNuSna=Cr_+;H<*Kj-5+!WqTaW(Y$G6wS10jYF;^aJLn#@3MktX%BxqkoHDVoXa1b&C69ir~VR0zQhY%D=QUdIY1qnk&1%RNT3n*<CVR7A|Eq7k#_Qfmd{LUaeiG#Y_!{`fIb$o1WeJ(kua^Aw!ZppM;msPCbh&N^0x$+O}L{!+MNXR1Yo~N^`Aj`&vX7&L1{Qt>lZCaC~!2siI1aF`yl$000DqPCoQLvHL6z89bp35#L7^UHs6qnFec`ugZ8O-#;j9O2<kiBG3-a6*wun>?o=v9a{JyD4p%mE!DI#{(BByvDD82|tP5+VTs-B5t6)i9<}0T+q2qzMr!<Ec%l6C4)iSdk1^ciXD(>sA<yPf>@%8lq0~u7pD$a-g%8v}>?wou&yru2T=7c>660nmHXG;Lyuq4gzpv$AmNTndx9)M#8e`%aJXNIi2+<!%_CdrspM_>V9kmFXdUfAo42}K>Fe=A^{6jEC?|<@HprtvV%BJXraY>!m6~a63a&8gW*SKF(~rxlpYYe4Q4-<^5?xcH#ayd?7PhdDXe6{WbE@-G>2#_;mhFLWcaxHcvc*iCesSBVmD-+Z)Awv-`NG*&mxK1q)9XSSkmNOxHu^e0UQ<Fu!CDeD4?CKNNS+l`Mi>aA(}D61Wzke&bPVo12P)tbBJ&-k{ouB+Et8TUUl+w>Ja4v>fD1+!8s}pQq}w_*hZ9MIaI&_W&%JXW)Y^+KndJ~<Hh<CB64Nx&uQpyB1W>A@`q$mMh?yiuG&XuwLiFeLrAZ7Z-Fa!2K9XjaC6~@08tby&rRhm!6PP<=b^&;c*JgrRi9p8h=GF)hG=Yk9mh!w^jd4cKmauF@@}L+ztz8pW>ee6e&9_dbt$>kO3TDD8KsT9C&`+jWDWGY8gkK+BjK?za)-psF`>Pyy@q!`$wj2t<2{snJX;6}2go=Q3n^s)vNew`!8lR#hwCfTu|rDPkS`;>kTwl`D}BP9'
        b'S|fRG@HaC>DuJ^w$zYM87AD=H9J;BCk#oAHv#|i}r|t&%;}ZV9U96P)x~C|y*59tyuW=d4Gta4iJA|@--%fq!S%<ZGxB^H_i<RBVpAKY#pXmn%oE{1`Q!x;Gcl5rx?9Xm^LEh>U#r}0lH?s;mDnjlwu2YU?Ml0{$1McEK0Ols03NkSJN6`ZN(*HJr>VA)Tqfsgu&eRJV@6Y;Pc=o{96X+MpwzXu~BX6Z=Z!E<UG8c2<8t_ZVz5|L&u=oyrhKE~7j1?StfGPdzwe!Y^$LIjEtGLnuq}b8nFN+rI^^Na5Evm+!O@u+;7*j9^^UuHx?+rp@uMpK6J$^Kb+)%-TP{Nm4{FYqlSBF<-rv#P9!q*XDHq$2s;Hg8*+zJ3?!SMG%_?trSZ#hn=rD81ws}e(r`0I*wFoH9ZU=G|vBknNJfx%9TRcVRggqJ0Bbu}amMLwnig&K0d9<G^G?A3?5_P>_5{}uikM=&2=JN=uRZ`E`jhgv8;dXbwel8@g!x4#v@{sNgWOoK7v6*pz?p0Oij=&m7xRL(wsj6Q_k0eRK=(fheQE^Eqgpa1`N=#24S<4OIp1IxohS|xNFH_k<xxN5c`VqEt5*F^M!G1Ro0k8tFoz3#>>hbjtTa0_M8#XBDE!#L8@Fa!~Xgt9$0bGLKW+A0qDEZ+d}wt;`LkTp5BVu|Q2bsNd)Uxo^BsLWlg0cD=jRq7i{5k(Hu3Z-u<?4~1@HPW$ZvvxkpBWLE$=qD@tET)5N&5b%N71Mmz$5>}GSNXP2)gShLxZMJg-AojY!59=rYCJgkJ6}@fJXYRWYrP+Fy%7MBg-1k9pTKhNn>+OG_DcOpGs2nF3-nE=Ho<qfj`8(6?NP$@YH($FWt*1zv;Z8JGyJUwvORv$w?AmVCP=k$ZsHR3wLT@8avL0gFjc$vxX4(fwosz5p}AcMsrwi`5eoZIKt}_doO`{X76j_udk$i$>G^s4_;>U}k{e;XABdM-l^8aR346#%$DBzfsD9{dBp~#W1>H#('
        b'+G;@&1nod!)bE!QD2-&Ri|dCDL%XB;!1x{hF`)=E7N;0W{n>4XS<23UWOZgpXm;C4A?e`98<*3puV5K2)PJr1M~TJN%E(1;n|B~9)E{~<s~M-SZk4aGy`UoY5U1SPRK!rH91{$*N^m=wX?9$pFlHk{L=C_SNB*$x<*aB0pF4HH@W^-K1Os!PE8A#F=^2mN=Ar#8+pM-j6q8dt+l;R_bwrC<*kNzLIqAh8o!*7Jib@a|Ea9cVc@tkpG~XB?;god@R!!LMpYKb(KxEtd+zNS;-S~K?@2pFMgtAqh@RW=YRRcSAk6nnJFw<N~uuUyXz%V6P@V3=4e~lyWpw0e*JM@}I5Es)|Vo`o+gDGd2X77O&PzQwCoIx3o!LFd}8^6zLT@qT%eAP_p#i2et>m=w$+2<&3MFVsy=}Kx{!bSGN5F2RI*$HsPO6MKtC&hoxY=mlNcIlXr+aYJp%??O{my_QAQf)f*A%>kNRzq*dIcg~IclB17n4;Q9;5jl@#|R?Pdf-2;t6cvqKN1y$#m_tbhD;(#WD)m{=U@mL9t0KbIDLs2BrPZQ6rdPuSHlc)WhsS{?^n15WjA*PzxJpZE|Z+9VU9cNx7J8~H9V9pjGB=;mqk}@p|Ik2?ycHJpne-if?l45#N{pGqA0$WkPS!eFQwy{Y{~KTS>W5Nas|FYA#_Gx3FyzJ&clp?_TztuDA^VN#~{q(-&HIcdIB&b&-YhHLaL^Y^L|&R=y!;alio#WEMVL1hYC2H*kgY!aBWsDpJhDtpLC+&Wb%gKPkjnz>oF2Cdrh+)%fZk}!C?Z_l&>#bI~eK5C7?RDmQysOQ%E%hY053QRm*FFmuxA&U^es@hRS24>huE^FJB=k&xcsTFf`ZwV4mDpUZiSz*;(GJ@y0YUcv-z@O6lsNaHQO#alVFBM5ydRxh^-PE?rhOV<VWdqT~y?#o}I-#MPOO$3c>TWUa{#3U;Vi_WT$2jfx$6QhDPPV7O}@cjq@d-6ZV~RVo5wA)ssC4zY*3'
        b'0QI9lfYE6r-Km@1bc9@s$w8A@Fp|QxVRE*I<S~Lk>usAjeqvy#XR#FUVKh)nqNzE(UCFqw_zOf@zZaz@i-MspZABAt7>Skq<Z#^8?m&7Pge?zpxw8hb!TA&IYlX?Mp11qA;N(8F(?iT#f1iO%R@E=14Ld*pNwD2J(gitNrMeu_AAe+cb=tE96N#dTOVS?b<V5daZ1r$FoaiOrTFgP2tKP%ePYLU4``WOFD;24$&O94Z4?pzdLkiQ&+;&+E8-Sx;s$IMXeRjGQp|ZQU?&m_1roqZi1+?dT7Me`hS-62XOwWK<e4<#dBY)N;6W0WO$YUflDNi_ycZ;td$HaewM1hvC%#HKwRSJpz4`R7rEEytpo{HvM)9I=QEa`C|6!@nP7LGao`DY8<nl;5E!62=g3cn2zdO@_~OYvV(Z?$iY4OIyb8lCzpyyrH1VGAK4NOQ<%{8D|vNH5Z97S61YsrqM{Gk(R;0F%E@&;wm3s=~mFba^>2z6oh^qUvfI=8;A2_-MTpu?n&EHAy~@pZ`5k7<y&HKvP42x6e;4d+2upCP+bOX?tw>$r#%XK--5JI~XQR(R%b>@H34$dk}Q+_O*-WDYD#)x+o=94E`=!qSR>6wo>qu%M`w*F-92@Poqv{^OKxIBcl#&dF+wMlomSF6nx<B!ek!KGEzFZRDDv_r4^i<608Al_NM*QW0xl-T20$0Zca|;s3Kt$5q<9q`}W3(GF_;K>zk%}UB;B{t}X~b(K{*#X9uPN7!4Z)a|<|28AzQyTuA};IvQ!vvXcp)zBDn4+2td{Y}U6;KNVVZ3{VjkWu!5bIPM!EqSNZP>8-DJ!ZDrYdn6J?uNCGVBMtB%Uo5(*`E2kvB}&mWD);BhAnb<Cz~(d)>6E<Y6GQS-3oW!Y6xuQmWX@OVB@}V&?GrpK+=Ov=P@w@F(jE|;sS`~Oa5cB|5j1gRY@g4kOD_!@l7CDggHzApsLu2=0o+V3ee!?5p=zChZ;LeS>;}uw#ypx7JWJjAT<C_E'
        b'l&lwy44*ybT#wja2tSkf`V$w`oiKVgd_^R5#ro;Vix(on#}L>gO#!Z^i*bRq!=h>m6B)~$fx+l5T=?K@L+4XX+~0DF_5?;Ci8&oIRCl_R`tHu<Rfrb7fC{rDGS4*PpF}1QV^`+#e4A^cqAXrsL?OBQD7|bPGr}y7eoq{Z?JxKO73F%b<)Em1{5Tp=raMbKZ7i!uK-B%W)Rsye3LJ>xKwipP!amDPO!bq&4^}zi#FYm;i!kkdSAs@@o<$$Y-=H;xOjh#)8^@j2C_!)!Z#<YMSaI;}G1|OZFpRECiuJ0TkuA!-JK7>w15$CnAsh`G?_=<}6JEw7cOKT+6vfY#lMqY|uFx*_m}HCUgc+SmK>y6O9w^y~`FemsO%Ys>OJprix57+JNN?H|y}`di6`3?%Fj*Hbh9DA&`h5wq^STK0p@SS@n)nIo(VfV1YoD4TSUo6}WcI&3(<F<(>8)hq=R_TJ(co}2RhC6b42L}n>So0FMNzQ6PJBAMo52?g2yat223ck27aW@G9|wiJn@A!=w{H~X)N19ugM{#F`5(tzr#h1foDAN>bEGgn2I%wtBdFeA2FjoZ#+8)-ZJ%N&^NytXL#pvvk3nP49hrwiofyz7d288r7hWTekO35TI^qf--#>%y8rCA)Y^vO|iM6p>&ubQL{oF6fH4Rl3@*@rn=(2Zg1m5$<baTDqHq9mkv6L}Grj)aCCY@l|YFA_4dA9dYAmsy1eUL~sT1WtKk=EhO>n}D^&^<gZ-cZWnNGSSZ^m79-(Lf1<mQnz_emj9Wm8TWB_*`$CeKnMBQ;OkO?U$UlY(HL<)j-)lPS{mOsP0DvIGt|R&p}ldKcqoWCSg@kBYAPINuJK*ZHRNW8Q>y)p%6#bc8LKLG}c36@fFjjL}y(q?FeApKBGzb>pPHb_>9He|13y7?P<g#$1jFs+=jGJo}D)R>yemUD!4Y~EfHG-v%+M4mMok)nmT2Gz+(1WKa564BRc7d3^XJO2qH>z(86Q>>b9w-8@UtW'
        b'S8glWPZFCYjzYvEF2O47G-*1IZ=Fq`@s?y9r)R*c)owUB`>7W=%x$_TQJD@Y1`C_W2uPb-96S(#^KX5vJF6+tN2?$_zeO(qq<r*R7sq<>kvjzmNLmMHoD|1pl(b!G^}qlw+xM!J7x@0i)9o21eoGK&vqM)Hjqd#jFwW)hLZ0{0T-o#rgpX*l4c4^2#8AFO@1aRD839`pS<bq>N6bd*uQV<N+zV(*qb=J8n1<vcW2th@ET!Yr6X)Q$*ox7@{vD-&ZAoD_nocl0op(~WV~&pzDS6kwhy48zs24<Sqjw27vEj@m`yMbK-r)^Kqp^;Jtw0WgkE_mx`|~OZO%Fw6R-wvq%c2Uh!sbJ|6RYeBJ>C(L{9MSL^yhZIvv9^vW873DABrTWCCUNJK3I4R4QA4xH3vSNsRIR&QRco$8g&rS0J2N_>ue*=2&ovV!;0(XG!55uBh+9iCv8KV9rrgyxer;*MidgvkTF@hF;{SNCMO4K1S?4U=-JB8*H_GAvx*gCfa9R5kX63h5&)ecb6y!^CDFH<z)Rk4BmZn)9<~UPdp@2-PYg6Yr3<o53^a+A5qY1inQV**0>?hG%z_jPgSfJNVtKnw^u!y_s=<F~%H}0>AOp2*4Gnp2a*q)QJxNDrQt?&Xr})dF&D_vkCUS%{wF$tFpE@Ly5L5hf9ms175jm!*YvbnveBGwi-Wr+ZLUAVf45kqHaC^z4jfvb~M*Ai(BlkIio}<k7?G&6RcXfI?xL=vRgAYq&cs-Gqmy1b&8}vg_=-64l$>CCuuA8A&yJGn8>n7eM-TIjkmzCjUxRLSY!^hLA6edkMyUYH6f49lxFu{wcQNHt#D^joV($CaolRW3(8v<Z*@E-$FW$L9(g90XEJ+$D=IS_D53MZ~h4LOL+K7srIUjDYl#hv6vd%eGfxWerFUvBs(?F3J4Vd@;?=-`n;f9|;08vKWrilVtz%q5O&uSZ$~cy*?~IuVnBG1Xe}oqgW+d%Y&q6KXM_lml+Ky?T%D=A}Es'
        b'OtO`<mG#Nq+(#Kvwy(CX$0>J`7Ioib%6#KkJ{!CEg0sYZ_QpO6E$1f|nyE73|LGNo;OMBMDy%O_M^T_xUHzM+g?<hwjOEENFdivoc&qf%tOG2LX>q@3sl10{dGojblAIBLI~sKUb$!vCX_%YrDV!^>_{VR!5vG@6M)5@FrLD@m!rO~g$Av9Pu0vE=9-o^u+x2G?u1?Y2h5o?RJs2-b`+mrAvYFPanR*LD<6$)ZJe7gfT9~PQ+o?Q+YrQf~_<zIcW>NH6AfMo4QLy?z!^^O4K5CW0SNY>`bB9mu?b9_u>W<{5<V826p7ot;{pX9yt49jg?mlT}!+mwh|N9q-T)*>COlg|VAAe+XD&a!=g@3>{PWUBCk~`ihYfe(;QOmX^%(XOziDlmwhLd=Wmg-=*YnULptUKp2e-mb5iT4_#@_xk6QchB;7rP~>X<8?GQ1Q9PS6;k|>jK=fCwSCa@8qj8Kv!~Px6GE;So_3Jd2|*7Zt7kAVX*_)eANUU`b5rDlZ7@JLF#<2aY3wvTi|NfASL=uEvYp}?JNAn5jex+LR()LB4E%sX;;Cn%@5jYG`UOhLO0zB>LU*+V6!sW2iBOJ`#>q46XjW$@i7TFcn}+sXl0Ke-v2MRO-4#9iPf46q9Xw<Q<>+=m<f<J8640wH6FjkadCn(O=CD1ReJH^;#dg1t{a!)pYbIgxShzI;iK-oD^q0h^Fw+~3vanC`8I%~c?iEJN=BYyuYK35;!!LhcEOV6iW*|0qp5(NN+yzTL`$|CL8_@tfl)ZlEh^k?*Z$Bjbk)Gl%hnet?WC!eaUhx^A$fCUxGlH(uM`1PMVep)BoMz-m1$dQdru;h>{2QQ=pGU`nk32XHKSvQj~l83=vums<I}KH5@*i0-&PwwzS3x^q(4fI^*<tmR;3S84^?fQQxDGY^Mf$?niujqO0eO9XJ$qNgRpQKvpjL%2w6eji(<lb7pjrQG1cEFYLhm@fO{<s*8!Ay+;Vv*5l*wDCQ%3M`qr*`^&Po7'
        b'(HFd_;u5P0X0YiPs<T{|dMXb83OTf7>C(^^^HL0=`8+nTGmvj-c30%9;a@t6NXIy8!TrJlv*J1$LHP$jvH`20<Ti?!ljQFAht%6>a`@!%UG27)zM+QI9uk(D#kM@&=gC)sxH6W$UaKXrO(EEDo?T%Uyj=!63<~U~$!l5bd+da+0M8_;JXW$LlLz>SV1|W_l+l#?ooC(&LvQryUb&FVP}x*4VxhdH1cZwF5*LMQ!ifEa$}F57gNGCjqcEx(sP*3!Xw8nN7CGMZphu-PAP!B@G>qABO0@X)%c!K$*z|)!uGtVPBmIPS3FTc^ak(g#gQAo998j8U(x4S8Pe3ldURE)1YB6tOX!>CHis%BaP&!us>eSjt*bsJ57xAV3GQ+qYa=H0KX)Xszee7F`SjpkzL&q_DX5Jlhv8^ikiEG2J${Bj^b_bUv-)5n0L<9BPIvau@Gt>w<&yUduBk^Hjs#%yC&97|+h(GK*KryAVS`bIV&)zH5S)u%8Dqt1sTdx7u3aFU$!Im2#rUHP&?aUF2s3+->&D_%&HiLmuW(f9d6|pP-fX{f(<mI5HQLUrN#YB|nuoNCnm^T8ln*m_Ur-o3Jd?-Mn?vUx<7tGy_&k4M&7&PmJYz9@G60pm30}t)B+A96CZD~n$<-m4O{#?lkV6GBAVT+pZn5hscv|780Uy!$(tA{N*Oi)f0afCDZNua1;7zd8$uuxfpCBr3(5}b$nOIB|^vD2Hu?l(YKQ@hEcMRZ4Y5&`dh5e>3wbvdCvr>0oZ1a8b92;8(^c{qs!<jUQkqMgdw0mcOcLVJkYBGJEoeJ_k7miE}j)bvd<#jS6`oX^rI%4<UZQK0lr6U8ELNNr$xC}{98ox<{RJ4kIuoStz&**<!TMAyVhd1rS4?)?J(&kuQ#nUXfS_~;rVM{2}DnbF7F>PT>;UP58l)Yz;ei?b*c0SNiJ*E-Pt+u%miT;Tov(euMK?9;%a3i`f*gY;a75<>k!MAPed31Z@&dY{ZDn6TPl?-9h4'
        b'!Wt-TgkC)TL>10zn?DhRpL59bF=&G7s?R|i%HkAa-1ZL?%cb&ioAMrr)(q}Q9{MM`=h_w21dTbV5`LJH^IJ88Enuzvkrkb{s%R>{soV!-KI+W8w><U@0tRMVMo^vLIJ5!4P`uD4O_>uiPy-(~r<L`A1B1LWLL)1yipza!;VlD|;B7jfm>q|=H`qYwy)%VD1poXQ$X7I?7Mt<`U<?$|n=1;upv}CnP8Fg9HJOjy!<$3%ClXBa???i?2J~b|YNu>MVu$|)7=N<4tmu&=I03kXjpW!6i+!pBWOxhElf02rClxSeEx&%4w+hz%G>vOa2U!h{!&a4eT{cnH00000000000000000000000000000000000000000000000000000000000000008R%1|I)OeiU9+V*m%YS^f%z^O6m|2Mv$jcFaZPMhl0Etu}zt(@R0lyxRWl_~}`t<|=000004YQrN5hmciPVD#~CZVH}000000XKNq4ccHh&0)TD(s|MmX94g7x&hm``OZ;VltBPMhy?%xoFd6(-)YK$ejOEgp~1KBF%A*C9E(q-f|-|zpHo=O2N&0C&1k);Sgs<9O7AP_C1nSt%=J$TTefTzFpH=xGd!2Rq5uH^00002hrR9yT><niX2N>7YPs3syeLW*N01=kfnDq&p;Zu{3_whTK+FID00D{s0000O2aPtfQ%yly*nr9hxmklf6+SWk0+_}uZX#<bjJbEju}U+wS@DuXDS!X~00g&)2Fd^cdnO?R1#V{xq%LnzO^D2b!*$;s7@Pez4?BmtWL3ib+|+N63j+_*5q#fOvXD2&X3oM9pA;UJPeK*aE|p;HRSN*W^C90j%u%<gFYK32f4Q=#f+2t*H~@)=2mk;800000018rs1^@sA{6tV=r5esPe?n8)SA$&#aFXLaW(?v({05mHkrg?n1iyoA=GkGpqA6r{d40d;%=Ey|bOkGv3mJq3Q9(=q0000000Gd!nzAZDN}i4JY3Gp(W!q+Y'
        b'Dd&XGmH<;iRt04zQeRP8U!y~N9EEAIfdq-ZpTgTFxF7&T00004n?LwW+*Gk$M%!d0PJX*|kF=`3)v13Ep!A^H8R<ZMdD0CcR0~6NT*7IdtK}_?BPAd3W=go9mND?o-p-OabNIDb00lrOPyhtC3Wy?ozapFE^I)4+_Bx{G)vj;yQ<aZ~aQ+bA*$^kFN^^*P2*jK_L0GCY3ky}@N<Qj{zAqv_;<n;*?5dR6&LL?}VrDIRby9Biup$5efI}V%4GZz;sVPJR+qHE_To$k=m#bS^)L|p-M(Gle2Agnxs8?g@RXL$ib-!)Yt6B;G)PitGy$Og5%y9k6(X~q~>-%i+5ELRw9K&&eax5r7fTBPE0FVGwf)BumQV*-)Sp1cq#Lu};z++{TTaItxXZ@Ic&b|cj$jDuHocs$ioD)7g!z5X&t9%7~Rq<QJZZ8x1En&=vz###=)|OL)Vk5(F<>hgy<NZD!!w)+M)eb9T?kT{u*&y<i%c2pOAV9#`1PRv@XBoHb_G`1nUmqeM?--`hwi(2YMlizos_b?*%C)j24vVKt28VN~8o#w#_XKKBa9)-F+wgHLBKXqlee^L^3g)l53hex-vR0y(P;C9~G!lpL-JeD#zM-{Du&lszac41S*vfh^j8&9{W7UQ++a)|*QmygH%Ls96e^t``twu!ls`f`B1fh$v88nWOkn($n0dx`6W{@4*LoyAHbdx?|XnriS@iOwL`-CRgAi>#)+u>o4XYKF9c(aLRrC<pO<|%h@aEX=MIfK#RiwPDm2!db$3L;=w03id07y$qw0xrrzr9NXtw4u=u#Lkhj=w$gb_rRluMrMs=|AyaacT2{T$;f!h-#}fCJF)9N*|pme9y4xQTHL>=zBV$XV9a{p@9EqD@Ek>7Gi?rED0S>a2j9v7N|bMuzcfG|Ay~AYiA!IoBv_KBUft4@y+o>%=P8P9hlo2pPBZ#^_Yd`NXH(Uk+lYmBe$3n++dxJ_JIo^l1-I#Q8;14`MgR(86oDzo0Dyrh'
        b'fB*mh;*bCw!wCwb0n$cTemgL;t&Q-$zz`AmZfEH&%9pWJeTMr|JlU4BW)1kpPvf9sAZU|mhd9R0Z0?`Wfsog00U5{Yk^#-h0FyfC%3l;2oK<-b4VyFey6Klr=pt8M?U1Mc%<Rp$Hb&5)sX?9$Iox~@=9M-3PD!%oX_5dS000W$Fac9Qa0U;dCj_e;T$hz)h&v*Va&r|Smxd~=+*zr5T~-Z5tVF$)Ud<|*R;`fTw*S=sFzp~57z);nZTXJxN<t4bGpxsqPw`8xMWNclwp|y8yV-4iCfK^xkQL<6wtD?p?Exe{994lpJm&M)*<&$^WUYMWym_$T@spy>bOtK;qm={>jA*D9O5pn&x696A#vo}8`GV7Q$?R+M0jB{XHL>PNz#$+8N`Pj)DL4pZfJQMwa)bha05`lQ0SZecTc)DpODAxHa!jdMCG)-pZ`CjORD(4;kMKL~IY)^6c_JM4HH4t|+WI9h$ZRo>GTj%oeMxKQtx*meWh~v^7}1rJ^%X4K&-Tgp*Bh=aDcsGXk$@lo00L%7Nri0O1QheSN+c%Tx`%bXe=ogNoj>~<DU8t+Ro-3nS^K2zoc`&#F5{|bG;^k#@~d>xJ~SV53-|*2M$g+{L_h#aRsO=a8Q?8Dh}0<RZQx$J$#&d7=j!OTa)!3f^%d-jZ^JyWu&<gjwSrqtW^%Ov0){jJb{$)+NyiJnI?^BjL*WMmI?e&h#xYi2QZpT|xgd5k8$gg$8+Yv{cJ8)MbYU`6rD}KbQb=ninmho5+^VL!<)46^liA6Um3;6Y%q08)9@yog!cg#)W7hL`inswMx3cWw0#KE1trM>#Xw_Pq*h79Y-PoraLxjb>4^UiBmBZI~C#KeTyQmzxZDTeC3sl>g%UO5;xmSsE*WC^rnrDnJ0&!#K=VDFt6;DdW5Z-innCZkUvEloh@{BA#Y;il7v6h$DRd$9{qgb=&nzlC`h30~swIXv{#Xjb;-~_giDh0qn;tZn4Kn3n;LiGT`@hWCDo^AjbQ$Ro3'
        b'D>u%4SCSCRnlTl&Mg;Hj$Xc30D-<DHr9^s=j{Nw)id}_amn^F(f?q`=qN*LoTF-n-Moz~~HT2^(TIt$RghD3I4Xo_<wJdul|I0B(j+M)E49$k!KI=X&(&daYj2&T^x;~if#H$7|aA{Ys1W6Fe=jhr!1EXhx_R5Lf<Ys0lcR!({2ZKgE4>8eHU#DIJ`znJHVBB-<gGF?Jqc{|g3q1g;0eEriSQc~xDy|q~QiW?Bzcoc&+vES*IVUUG_H)yWw7fR2kRhh_yB!3i&u0mAobSyanL`ngieU#r4i&VkSY0=zu~Mf`(eKNM&%B9x%5U00U)9r-EOzu^6@K7BN*AfY<47N0{gP+alU-bM(V&4eWJCI3yF?wK3=<}1AQa0r;x%ycLv>j%RD3T`se&XYo@t%XRv&ig=bw6Y1D8~ZTn~R9a&|%UTv++WLU$B~1!6#BB-j~(Bag*|*Ci>;QsHA*u(FszgQp58@Z|`L0&J#>d$)6jmivBTqjSJu_Rt<+C`T8{UUvJG!P10^y<q7(%O>Ud`A4IHU2}5e6n)3ePB4atX{~Yrv83r%R5XzVT6d%NB37a@XLY9xV}ahc57SsleOX#$Ywuv2*3+}IJ!v-dzh+j33KW)?jF7H}7?51OhcSghYE_ZoPiFU5uBaqXfCAZ<n+QeP|DyuGXZHB=O`rj+^#9cg2%*h!HbLB?xFZTd#zKa~SI6$`Q9duWFqEa2jepn9^K`9`gM5-R=Y3kW3cvrW2~T=iLo!JF*kGnwG{DEDZI)}QAl`va`+3>pcRN~HV~U&3#L*Q<tMl*}lwJxvebC`tRO0_Z!G}f<b7@TQ=&mferFUmsR38W4d+t#$;|v;RQxN59p5t|Kp4iE?$i$~|fef9!!pd+23o(g|#$a889c(VWMS@XnEzi^k0#;wH&cj37An0Vhu6VW|IUPq3Q}!dPOB5u8GhaCHBwZph2^Lh@yI~v)<@G}rUNxY#p+r2xx&Dr(IU_&DbMPHghB-(snYF_XtBA{;NaGn#'
        b'<pF?@$sVvS*288dQca+nrJ;aC%1rT1N5c@bSRd?S=}ZIm0t9@hpG2_fj^${=M@g()z&(koBs4z@w$)(9-jpnH;5TX%8WqIjkVpAStuT0~rO!1&hMNSKAYwM=7sgMQM$|5m*~c@ABP+e$jCnEps+{0_gF;!}&e{*ds%rBzHM_i`ToCxw!>B}MM>;7>#{{9G@Ix~!?@@%^8Ct(eu1QF?e!dkVgR1ZMsUAp162a$3Ls%VEdH1v{76%>F>*=Ch*LCqI2uy0=Mgh{ab(hP1wMpk+X&s98oX3S6E8Y|V?<Bdu3%_oInG~&R4t)Z^`0E%r!VS#Ter3ej06!Obt?o$-tLQn^ZrdcS8EEf*M8=D~e@0t6&9QjZba=!6!KXn}RSb0*r~#oZlRdd$t6V83HN5NDpP9#^faC(-d1NPMmkoiF96TcAEmyckTr}jdCmdp%D1(r+Lns%A;Me8p6IN{~mz_Dk@I&;SCK5wJgbt|J1VLiv-5`xxbyHU#|230aY2v+)V`pak)nrf!IoN1=PyDPP*nW?;HCLL-k)Teito#F<K#E->6zW$+xIf7PcB31<xFxnjh-faEKQQ*9e12Iz*I5qUD>=q}?iwPPIvwrU$MuTyZx@WTLXG$u{7ncPB)Zt2)F(z=kT|3$-kQU)tU|etMb5Iz{dLa^^%eU7Jj%Ju$)!Typ_%GB<A9T0Vs)r1y#SwNMjVZ~WE>t?0OH*@Ho0enlZPzm>L~EtoDxw6At(Q6EG0`4WZiFlZd0+v#vs>_`sWa3v}_yvEo1!Git0j-7u=W|a_Pwq9M}o7VRj9X?7%4BtzP$iPSOHeVqPbE|0D?gWA>2lbg}~;|7BAkUzn-3D7XIy>2hrvLK5jM)=IS{SbMQn!~{yur7Uo}{wUSn+NjrqM@;LxoP#t{O$vl3M`=7xI%kz-J<j}<sw_x4f%=-k%WHc6#kpdCgRrPeXWqx5Fjdm32HNsSU<~S)HhPvuv4%G@U?AY@VJ-4%;mn~20mPB|R&zN1aRK9{'
        b'D=IKHy}JHT58^kF?zTRSM3b?5<F_PyA$$Oe&<GLRAHM|`UOWOzZVu%<&|LxJ<8KgAJ89F1ED|XPon8WynMoiJz;{wlUqR;Us%SKPUU*G#9TITn_OzJWo{q!EOlQ%g@A$))s|7ardL=gRYCJ`eWAW!)H4$j<idnuOS!1{gJJBib;6nV(E2)5IgT2G4Hes0Z%SjGy-fFUSMBo(S#|tN*<8w})EI5o+9_yN(!2FOB^U1pj<dd8KsE$*q()~Pr*VWn>(dn^4Y^7!AwMk-+;@JZ+1B3O!s!0h=#a#3@O=H%Yq5+3NP$!Ra>okKE5)b0AzoC~&y*|nf%@06n>k#cPs3EDADK2myN`$r<Ni_knl5HYb;J!&EL2=FE%)ha2O34Qk`Pq~A64#m(TqGZwiC;fF$c{z(oUoW4hmKRflFya)b0JMJe;d!*3ABj*>B?I2J*Ar2<Q#gqFkay8PjVH6^Ch%u*0dXD`oEHgO$W#gqmw^anhsLDz5T#B^wV8on#YKxo`kym&wYugzD=2A@di#H%lp7Ernc8RmvzaGi~<B%_%g(sv|b>R%VKx>O7x6oOV#C*xUS*xAdSZ!>yk`RXj$`2ez&XQpAN2}R_$_+&bO(5j-1{LULcO*$7Hgk+b6eb(M_;jNgARA&St9iauqn*fGDuNJ9|g~Ukt-{d&)5W9JLBw`i}{uy7=R|hb(!q#jp|2hp++?@&K^9a3oAM!<S`8omI*dI~hXVQ4mUpbrQNIvM0lJB|?d26duVI38zXMG`(XwQ3fr~vZX3({#9WgEap<80e&inOR$46RhSQvwPihnP^^v({KXUF$&yo6ZSfnOPKK9AAd8i_`ALjZ3d$W8qazEwO25}!4x(54r<M9>hjB!aQBaI6S_skupbXZR8<`7+DLrCXtPZ#V#HE5gYhXJ}fm@~nt`*qUU;1ggkHl^x%zuy3S4;=Pw0bdi2Cy^ncee*xbYHviz4^leI4>24C6V9zWK4y@Or-7&%}nVf25Ah}%w?-u6n<z>'
        b'SZ-C;U=;At?<WHYUI}7s4Wn5EM9gt_p=H(k0n66;o~2)QGtCE}6*M$OCc~R6k3R8%CEx<deY{t|9BmkwMpv(99A4a@mtyXi*Tf5~_H}*%Y_$rLEC*s5BDCA~Y3SGSMtXq<9NxwTGxpzF-B=`7Kbv{ibNC5gG7;1Ki;jznBW`70^M8h4>$#QQa9^(nM~VIV^4W|q@kJp2%(&mQskKGLGsoXeQ|r%^9n`i`Ou|d*wh~a6=LKuL7*WTz%!bH&6n5b&g1jn=2%Mg3M;dsb<P@Ii*bk0!&9@6m;0*HYsYK*}a#XMQwjQG%+nR{PmRopTQ#wBYj-%@DvMmodWT;1%nNertG&nfiCuHU<;TSED9?F9wk)Ceqs|Q(@fd}>`)a6lRfcn*&{O5S(9%r5veV8%yy>(|aTSH%hduUgY_gIB?$XBHK1x$-{K>7$}>TxDpE^5Sxd>8UnP-=iEo0?3SptI9x#C%CG12nx|$S#&7x`ws{jp76O5JvlKC)pAMa00^L1xcc?0YW`H%f_DLs+oXV|1B48cag}w%xpQs8NtZZ^Hgu;wm}Uh#2_r}ePe~ceZlnjsJZ}X!-B$WmW-L!5t*~zQjqo$hW{qo!w1M9iIh1g>(I7NL>qn|M@;|`k_x_Y%qZg~w&LEUVyH}1f>ri0vpGAs4!)EhX5lR}zAGg4wrU4cI1)x{##gb@_=TRxf{h;0eRljsHw_3#%WA_Q;1V0n{wD2TT#uT5`FtGg_htsc3ciZ%nPRE$PS%2iDgXFSFfU;+qvjamD*12uxi@~~unwQ}w%G($w%4A1XBD;^!pp^Go(=vzU1!HJZ*;z0BOVJu$xE&26`9mjk2aXb97EZB{3z{o@ZqQrkFrAOdGUIJ%PTA>`%<(sfS~kegg6<$cf*Q`B?8hPN)A?1>bH&VMY+DV(IKAVy&2wSO6l~RI(t*ad1$~p{#Xtg;>OENcl4R}^}oayOa8DE*@6eJDc?H&fvmIKg|zwttjsFhEY6x`)SjOXR@8Zy&eH|6'
        b'H6!LwSASThh!qW+yV|HhbTNXDSBt`NKinG#{9DPAg0T)jtog4A{sjX6(57_JXBts_TO13m584Lpy=kdms(Nhj-HyKSrB^f$T}X3`>kR(aQ)r<~P6LJSEQX0^0xrQ8%E1}$$qC_?lRx5*-BL)${j`kW=X)d3!dtJfue*ml;&SN==Gb4^zC6*|<#(RmzrvaHioZU}TB<g<`3UZL_Uyhm4r;&g)<@!PwWlk1zlFqU2GY4N6H^0gI{9c9dFNbw<IOH#%i7e!lY8-)I^@#|rmlWJ=4YKbIbecKKSm>K`X!V_Qa$;JZ0DyS@ZBB;5b#=#=-K{LgBn9aL#4mx=ynTRi~svDay$-{9_V)GcL)k|K@Uj-&c-;aPepOo)(5<6mrOW2eUnu-t88D-%FCEq2_>0FWP1EV-({(I=U#nrLO7M*DNsZ><YsIyO2b~GJ_U3egq2>pDw1nqnKxa&ZeGYNY3~n9LHAK)3GhBw9Yjg#Ii9OMUOie9`Q?{oV^;2tRRpmju{vyc;3olCa6*V5fN@X{1{FiZG&p(lgLf7zup8hQ$nu(%rz)WM#0*XcDmEql3*ImCkSa3=`RIdIYM`B`I*eXyoSO(W)s}30@j_IrU>nzbLmmc0`=XY`iiT9a>83g%>1yC0cGd>Hd(GKk-W2+>kTQ=ZrcNFU%jCA}j2o4V-?&XAO-ZAdtAMosb?GiF#+uw=vWvL%U1w24qKU!^BN?r;c|RbeQ(a+*8`+wAJ^x(I({+*9%*FE!nErT6UmANnN&k(ExkLJ~oRhU_xNNX&a%{5)HOR484z&@u|5ya79l;fPq)N;oz~fkLw;p0MJFWLo^KN^*x*!I6+~dH)|F-UHv8jI|h(l(~MC(4+YN^7<5^r5)CiZthx4cJQBd1r!wTPEN=ejfAbZwdwNF7UWP;W9F+#E$ju;BDQD6?E$5shsrkrMhO<@>5Pzb}7)5ExkC8L!uYCvg~d_kR6lNfU}5Afmps`m%CZI*WjEV`|fJsiEJ4pB5`XY7C1l'
        b'%uKF7{L9C1)6n75wPfps!Jh0aygtSx_<d9@YmuTwm}C6z2%MQ30r|J35Dx}9?^1bGY8M7cIQy6)IDab!E}|8_2>Rq~IH`tl^QKh9`fpw~YRu?u3WdPOi+>1Pn9G!&_oj&atK5ngLyb3goUK0M5~~Qv3m6Qp**HCkSZcnX!j<}b+D4U-iR3yI?p@s6E<)RHLvlIe#XdPfRg%-RxEmSODV-a%&6DZefte|T`{lDBc{yMUhTw7{%+{fXQ;L&_CV&jQtL!2+ZiKMQ|0Out#kC^PlpOVi^tJbr3yO7x=0Sa>sZ{J}Btm-G)CB|UC)EAc)xUh*KqJ}Kw&i#3X$vW+B^Y{ppR>jrM?{g~Q}ju8v_W(@l<rlFGt1=x-Bjg;G8Ev&99z-0+$6~53K;k@O#4^O#N?eY9y>PIMI36}R#AIWaCkLt;Bb7c`5Ac!)AXR2<c$67VxAeguu`gYk~y%0$6C+teG0G_ll`fEF)WFSXb$n3wuwo(gVv=8A92kAJvePQLL-8@RtbMSKpO<3?tC(6&&T`!u57FReNSEIhnOecULdvf*Y=yfObpAXmp~X*|Ga~FhK^=^0GK2?(p?-8C}`=OHq-5E-zZ`;W8(b}w;o=uG@MHoOmsJ}F_;t|-~WU^o)PS!eo*b7;}gy)s9I=$J7g0DxLY+4+!vE?dj2Oc=kwOB+AMe@PH;=!#olUqYYN3LRWBpxp41L13@Qvpqdo{eUQM4PEdy%ro4m{z>DH8#_`qRO76z6%*B}HZOfeC_20-Y}orIr=NPtZ~%IoEdAdhHcDD!8{Hb4u4JIHH!3bP&&RbCYCbB(6M>Bq_rW{e-ljyk6HXi^X`vt?+ax53r(GcPfUJ(XjwDZCGfV@NyO`ftQzb!w`AP235X0mN@BWzTA-v<NsTl=VjjsQtMEJ6-tG)P(q@v=3ZwbKxSNR7aoy`?w_Nc4vJrzS;h1`>KdB&_Y|2rg?C_5)1v*qoaJvj_1apOa;sAQ+R;%@CZlQn}!SkOm+MhWymm@'
        b'P3g=_6a~@+DhRhApq3_9*xS6PlWpXzD*wO0$WqWAW`H!s9ud!>i)IcgFokbxE$3~J*}i1lP2|y6ZyT0ORZrD7(u@so(mg{X6}6)(shtgREd`kV8U7WauA>`j0421(+kf*lb5%&1NVD8Sb=d>yXi(h>0mgzDO+=zh3HPg_sxaLUC592V<g5_<c=mZ;dmsskw97(FFC&Nd0Ugugr`WkZICI`+M!20*3y<kUd~B*+fGYK>Nmd}OSd++rj;Sus>dI<r#;!-p2ci6sQI_!%fjp0m>W9FxUZJ5V8yb)<&2p+y^4Q~(o)aDvg>L->&PY~du$5$PuJ2|1*qErvnMTyni+PJYiG(FWk@xE1O1>fwXPFoXC{@lU4tE)v{EUv|cNb`y)V<2p`HYe>3~RR-?TijmhSfrAe<8ErRbksX<&qwlF+s5N?ty$$sK;K>E`%D4T5sU3mHSh74HSGvlUCS3n+`j#!e!0;;ONLlfJNkXWH9k$zHQdPz(^Am3Jx;oZbX;EwOx*PKt)oLwv8P0KTI5uz(oFmHRUp1bp$<Tp5@)cxtDAjh0)lk#VL0esH$ilJBk<Y;2(EgTQ3xW4vuD*%1s>XK7!CuiJYh%_Sh^Pof$c3%byt;s>(aE=7nRwrC^dkRA?^N>u91m%^sbb%lxKIxi>yoWX&(=zrBY~8gI-upx}qEl;=Z_eT|bg4u%9CA0NqkLmI9!B;DY`?*8txpVW7ykiliCSVr|@Mno5;U0!oye{Z3%&LUG$GKXhTM(K@JXBH9hsK!K|kF;1nC*<WXxeIR$k!+hrtdU_E@F6{mZYLamOYQP;R`3T#*gom!7mM(*igr)gFH}OiS)N5l(~)bL&~Lbr3xls;?b;xjaD*)jqX9ct5U@%*w6&#6Mi(?@K_wWc#a9}j)htCCo~g8!;1Li0id`YVP;X_q3*H%uSe0$@BWscyg{d#>=DsM1KhW!M9>eG6R`ZQ2MRhI+^HNpTv6{5mC9>FGgk^(#-EC2PQ-T@T0000000000'
        b'000000000000000000000000000000000000000000000000000000>-bXld+?V<Zguo7n0iyRpLLTN9|AQDQ^qWA5DiLrhL3_)AL5hLMrk`voG1Cl%j!*yq00000yqRb`v9%>JV%qjV(*3{y000001fOtiFgx9i4Eg|i(g2R(OpO1exn4UM8<iTI5Fi=F00;mK^^o58P}eZ8$)b<ENn}CHn{ul#;tDaUI0EOL?k??z6>uI%Oo##JWPx%S7e1t)wA$m7KNO~)v0Ce9K7^x!*!W%WfZzlG0000ILpQGRA>Y_a&5|BChy~cJOJm6wpATz=DRcgInvLQFI7~nQ1V8`)05AXm00033cz6&1Tj@wIcGVg8E6Bi451UFkv98NCX1Ms?35+t+5rVSsZ5y+~*Z=?k9C82v00000RByf+=}Y7~xS;M8ve*_dO<aZDnBiFu?Chjs#?tqGt$YF?k|Jq=EpjgwyUw0nM?@0hz_H`(4_g6QwfqE$YZNrMj6jGHPzIbYH})$a@amv}nUR430RaFRfQSG900000GoTHC0009dG@tfGg3+F9TIra?ixXZ;z)}vo_p1v$34AA?Agj5nrLRVSfCmX%>=+s*5_AQHDDz6Kpksj@7(fINKmY&$0000005&x_#{>fcl$Pg;AYg_F5<V92OQXpFFUK2RQO>llN8xrCTD8IGhAkfF>cBoDWj#(#V6XrH0005GS+UC>36)@AIMc{e9;Qr1DOOpFl9*v+9B2S8%;v}{<;b;#07KQ`?5b{30MG)JQ@kK8V0%i$xkd{LMLb9gy43&y5fC7N001*8Vp3oLBnh6?1m&cf{aJr+9@3UO)>S;70$<XQ0zYoMJ?OP?Ul+ku1=)Si6e#Z2v{B=rA_0yG0H-{f>T#uKIfI|XjAmiUPxyBVfB*mhOakn900$0r*l1c&G;kWx9=gJw_%=JYtx2y>vsrL-y<!%FQzH#kcH0L+*a}S<s&m=Yb5Y0>1g$jf82KC_i%yt;fP4a)-lgPk'
        b'awDBDl|lgv1PA~C000sI0H@|63da+hGYs^Cj)eIa3$gU|HqrttnJz2x$|(BN(h9V<+?Pmrqzq2C+2KH8((Q-_Tc%<?);%Fd&+7%&h8)BQ{6a3u>4EhVgOqhvHQ~@p+Hu3!p?@X@KKqK(f2gddwckKQ00t5ez@OQ%J6QezgJ~E%5aykt<dae>qLQL4*Y|?JEF7_<NCk=r!5j`Hmmf%3sfNLq4$s|Wyrecyj$TMbrY*G6K{&kSX%`yNb$(BFi$3-aJa?zOmUXJnO$nM3X9PI^W8-$~zRapLWO#c9_Yb{ihD*D5=k=Uw#Gxafv8O1zy^X+AkZBrbw{>$E<pGcD$)+MYm%Z5aWgD6RzS)Ip5x!z|`H+)imP#y)Or|zUK%|`R`)c-K@;IR{3#)o~TF!4E&lSviDm2Lm#lR+n3PTno2#}+OfdnWZV8OzG6d*u=Vc-A&1;`)<85pvQQy2il;OCfNfZ$*f|9I6@go;2}+SFAn(1h_~nUoH*`2zRI1+Z%9OuRFi!)Kj=EnhIFQ>f(f)OTJ%oUV|xv?}6U_DZPyvfV}*oz7MauoVvMR8?~x=cp?9p=s8=mULRS(Tg1@7{wqv34%r$b^ToOGd)AIE3WMo*HzcijSv)&<iqG9v9S*=wh#nQp?;z%a#R6EVHm&xLNEXV0RjU60000GPyhjAh!8n8SrN5r5}xt{s*lvl3%;GD)d2-6_hF-}B@jEYMcy;Zs&vy4SCid&!CWGrB2lq$M@24XaL!dLH~mf(F&O4<NLuGRq>j_6&1U(vO8A_~SK(8mWpOuFE0Clam7B|@kkBaY+-BTpMt5sNkQSC?Xpe1_v_Jp=00AgK01;X!O%X*94FW0v659<K4*~)Ter#$qYfwA4BvRx)rX2nV{Sh}P3EyaQ9EA+);4W&atVkK4O~KgpjpBNiRq4+A6{;i;&3mx1E@&Visi4w)3Gvoh%!22lw(Yz<BBY~Ot!0bbj80}*jEh~Xu9w!#mcUK&@w|Jy02SquFf)A%<F<Rw'
        b'Eo<eUc+Sd(7J%pfxB=(F#(@cj)21Z+-!gGIwjPtLi4aUetOps65rn}Qjv$yIIfFm|00DpjU?KrTS7w1(9J(U^@BbSWT##WCdDG*1%sJ6l!WSOSr166H<OIS|T;2PQA*pG}58LvhfS2=Geq4DS+K4HeRpvbO^xFsZI+ADjDa{<uRGfmd^U{M*0000001-h*06_bLj-Y)6Yz$rne4wy<Kk5U9D=9pgx@ykz@Yz2T;9cH;_qO2G5tw@Ec+IbvPX5Xo?+lABj)2Q?)dx86*nj{6`+x&>OikEB>+xY-KhxUZJd7wx5Y%Z4iq}Sj2qf&GF6FLjnd#tGku|eNH0KU({ED@yVe|eF8y_zNcnXj#DWHp*M0g0XdneMQ^qo<#_0rID3HlJhNeGAZ;>_L-P9XVblcgqSQRmL-OvrgJc__|W=m3Ml^WfHP#yLi~ekikStP-H{vBsQ*D$`tJh6@n|>1@qpvWBbmyNFW{ZLA$2we!s_IW3}BydYkbe!806TXsC((eoZqY9joZu>$;e{5^I0oyN;KomH)l2+(pkgiaU2^XMF7JeD$Pq7;0PO>-n3{~FUVRu;vLQcW)};ZPNoy<oIcL-p<;MfM~nV6kLCK%w&mLXcYVC^Jr&%W%6Y_S~-1O&eqh%MS{SyI{c)w%h#U+WVZ|G_8Te6A!3`i||2EyDLY+?I^U1;%EVU5ZO-mmU`yJLia=i-!?6Uf8W})0(T*k(0>_05De=HP7~7EeIY3`+VKLxVGmi0d-4jGc8RCke;>kdC!|OHr$(f15X(4?&OzVJjgZ@TEe@n2ie9dQs+2t{D%fEO?zphUG?C=|o-oqT87ahmGw8u-BP?u6cx)s3QfD-991$QDqYYKX_}lIb8D^(we?x?YdOoNwCu$b65IHI`;6atQ>f}O1*A{=Yju#~0CnWKh0i<hEQ%YNt%t7Jz#St>Pph*9A6_8NC7lKM^!a@5xN;4xiZELD9LVpE*?<oBA3A=!+(WlTBE!o=p%uvH3Fv&)ou!rp('
        b'>!W~E;y><ys)<@HHaBYy<ZiDL9|dsFgW3R|FAh%nz+%?ICwU=f9;GzD!^EhJv0ka!?-j;7B<GGj!74)m%svv{`F=X7dt3<gs3Q0_h|`8_kJQQ-Nt6jsUf37`2Oq~WP~QG0OR(D?0jDQIc2Ri{qR`QZBF9$eVJ)VExv`5*mcKp!H5lWqZ##LRCQ+yX>{iTT)QW^0iL)n+j)(Vi-2->6;{FDt?TMU7Z?Qx_XJnH3D{l6)YztJFy)s!tGAeH`<~S()XE#jDME_2XiAZu%uGO9_ht~7e47j0mFhJA*HVBDvJII<PrLQ6^PGIy5@#n~ZKEx)hn$>N@!dD7}7vwe57(%xq2<-*&F6zb_r}T)LJrpMGaQ@sg1~dY%(1u9@P0H=)4YYinxv!mBZ>L?DYtQH~3^o&Mr=n5vVsT)emSgzuvn;{j_Y0LNGU)S?q1#%Y3E=mU`1cP?+KQ5~_5#YzfFSGTuTp^TP;cT(X<kO`yiPdMUTi%ClEuI%xI2XU&s~_|p#X|hjivO0gJ$D87dRW3#uz7l){?Z1FKY#yXq>|}t##Dm!C|>JBJ(0j&S|=s(tYMFy<CY+`8xz!!-)z2(Y#hF_A_Lq3NRgJDlbeiRdh`lLHXb-mL82jC&qr@s2u--t^B=Iwz7pynP?mmk}NUPGEtN8Pn*Q58RmFK-LkVy_3h_MU^pxmpYnaKqMV1sdItfb4M%qX%@k@4M46Ns4Rv+<_(o-LlP&z0Q$X7)xboarqKGhc+#X6@5h_|%<XDqAN*MKj2UXT7JGBD^e9?}bO}4I7(u~i}O5mu{OO*H7t5_qL(?3?=ci|m@WeS(-%2<Ukp&B=pNpU69#z?-p%5wQr?ttW)MKw@b2WH}jsOvJ$D=oPymU1Ayn1;lHy9g>iWoDYMc`zOb9Rx<G9*$Gg;PESnM`hMxhitrH?Znf}_lyF%_?X5x)?b!hL?f1X?WelYDrJbu_VgA&sx<s!3f8xl3aA>E(8k6Yr@nU`nGpEFpk(z=PV^_y4zg;V'
        b'^hwxIJ;xDcNaa<wDcy75iB;uFk&=^Mfz#r7%URH~LXC7x;$WL_D+%{pR~>B3y~COGdWfk!KmjTuc&HE#72Z2R5{DVDPi*MyCLXhpf!aKrDygXPhHyc{npy1|y|X)$MO_E!MHglX-&a$hkV~{{dDHxnPm6X$A1_`F_#s2aos`0qezwF<X<xyR6wHKA?ypAF<2eIrs!=+_=uv*<(hiq*H!Ze@Y-Nus;X;*g!nJ!nZDtaCwVdwcT+3NVf{C{siH?W!yRGFzbTvb?s-!-~`=@-}3(d`OA7jT1IPCF>a`bSwX?RM?7O6Rd^MyoB;1i@ny05F>(zO!)tdA8S*K%p!MHJ2QW97LV1mWCI38UlpG|<P&LcaV($h!#8JXy8MXoBb&mz?|Ep*}QMZXg%ul{!jOTnt3*W(t6VS+Fqp4;W(riUxz#S$tpyQ48Kb5(+F;;H-rhMalqS&D^gB*C`E7Y-6OEN)aW1-`8<V<5QVg^wFxky!_p`=A}+>0%vi>9f2v;2pa1(r24I2o9<9{84yYHs_H<z@!z1KR0>(aQBURA?qRc04d9q88oeJ}`YzUd${ZE`;KXr_)nR4gt5OCfIM}%+XhsIv0nhr^9TNl?TBco!n|cRhU`RcFYL#Q<&fzW(*nLU-a)TN?Cz-`e_hX&&Yl8mph8jJ8u0t`_vl48^(&4fM0pkGpdjM>=EzOs-&@&7##+CWqK?UQX$A1`EPbEdN^@gESpi6C3O8+V;O_~_FZOP>z%DiuD)%WG#5CScub-rYWdMF4wM8n2xjLPOPMOACd8F!55=aIn*z?XJa!C&>Pxb;+E1!$^qIb=6_e1f|)6p4T*9HGH=Tu&yjM}2c|wYIBYQa2cnH@vZz2o6hHc<XOYL&(Dbg{pS#@%tR|R`DOo(nbPb{)sB(weN9WLGBJrd%p1dR+FV*<^o7CO<(Xn(^UDuOU*4sk}AnQ$f<x2)j0939rYq?o>OrMRtDh=ENA~I2_>o`Re-u$PH%po-V!HrrV1fKrZ-iC'
        b'pYVXG-QSgD)zgR~fbK%)T3#=WYUv5X$mxuR_dw%nXx3SNM^+8D-wr!_{F7iiJ2aKoGMB&P_#f*Uu;z>&hj5&i_FBE9;EpZix0vaAR<)&5`I2W4uf6j2<_^yg;EE`*^Q;k88A4)lLar3S5hKCV8M*|8rAK-o>c4k0e{oQ0sMCR~v!2g41|zZyV8<kqWG!Cvq?%hEZg8NX8%^I4q-gt}f->zMkSce3i&*Ckd4SI9=aYoax~yGAeAMdM$pyvwjrhG0?MkZbiB0Xv%jl1WtV|vF%;36)csmnHe2GxTUL+)4W;}6MRr}2huVV%wC6LmBk^y5rUkx^tTy{qhZ1c5^NYeaGkE8+Ug72`-V;lg~Y5Y3;DT40^d9NkzLG$pUQ0R@AQQt{?!@giwjWGgCFvQo%R4vm9QA3-*4k_k$=ZS2$k8~bfmm>Y#rYZ42;4^n3SwAnR5OGo+Wh7uZD>Vt%Lh`rwq_szRLnlqL?!{zMu|#j17mRt+;|H22YD9}4(&#9wo`-f=kRCFywuOfSpu0Zr=F<1SEQnpKdSuEBO{9S~E6ssn6nN4i3%8bnC}ctSOpZzhG>Gly_Gw`#V;{S6)*#r`PaX*9?rCy;QHUN%5LvqVHQ^)P>B@Qll6KMKA-!wWOwu_%O6j|sLK9;=4mdcv%|}u{xWYx7Jrss2vUTxgs8wb`T$fFmtF&e`p>aBQ_wUDMDrT&<o<6$DD2sXw9$~bO4$aDwgc=a+=FZPb+w%aOOg5L$I<2LnqId5mzI5hJ1I_C>S+I)Tbt-81P?6zrCj`A;8P}YlgjQi#GV&sS)~g@55=Z*ASd*XzEzWc5ql6nGXSb(uWDY@W*tG>5V1<Rd*fuGK^*H6eYn&Vmd7IF<;;oZa3F$lBQYjR4YVm;ckXwnN0u^n?OD^Z!*0}>9PNO%pE~6BCvi35JL5yMXc5v53VRdmXmS8<8En^2b9_x>j-%1D19`J~Bg1FM8>zF__)n3|1;rtD7+yQ%SPo8SZB0=MYb1>$(tUcll'
        b'T=`-cSCAiug$_=#do2ai6hkE^+PFsmgmDK+OgoCpa8`y~+$#+obx6tF<ek0JXm)#7c+89+Xpo)#b7p@lQP5eP7KX@8?uOCT)>@Vo3}LvFZ7QKe`z30iUnC$nOR?^C%5b9BT3Is6`x#S8Ti81k&5<R|^xT+9u$1Waf-1S!*SL+EFXT)MJO#ov8^5DeM~(&R8-N^xHV%AcEpj-gSLAoU(qPv;8OU(m?U<o*Kv6(=Mtj+?Q-QLY_d}@HcA$-S?SN*&@l`<^;?YS2x+Ws4Wnk;j4)Qq#=@%WY@k}^PiPgm!-`izVgl9a)b2q9njInPb&x5U&1GoiWdXX!;VnbH$u^M-{;eQK`&DK{)%)77hvpj7pftAl8!0lEMxq$ZJbPS5@#uwEayf%u&0z#!)hZvHV#?JxDsNS>oE(@$+>C^W8XzXQnl8VQUE!rj%&xi4%Zr&OVBn3}oL4AuziIOLkk#XMpJd4YdFC)Lb-F7;x{cDBq)i0D<d=;bE21CxYx^zUE@m&^^-Y3oh#8gwF1Pibup_=cl-$uBo?^0|UBY;+<^NS|^2_b-DkbY8vEj{AS*}BIUqhJ5W&cU(sbJ5@WNzeWzOF`9xnykSe95VatRSPum97f|2O`um;^wj(h{HtX)s1drc8o3OHt`rx4HhEPIDMmU1(TChRRbdJfi$m{S(xgQf)T9&S;FmO8fFDc68l*|bI4{tK8c(KMgS%pFYi+kz?1hbp6Z-xP@cQMD=(1Z-c5{REfm5(XrAH&XNr^;ct{2Tq(7zC0=)kTHNwF8Nv*Kho*e_V1{7{%enTzBWN>$K(jd|ouYmkD6T{=y=u4FVrU6W&!T%59ueerE0Y1#<3(b(eoUitw#j&Z9XB2`hM`tqO_4vNKDwlAyE+tytkAt)$;`+;bAQJDBmm~$01sec5hK7HY;4?niE(i>AtAMn|+8$fV0r^<$=$(1oy!KXI`YvH{_)CP@i*k=rI`|_~)5XulZ8!F5<J_o%_bEwxv^F(%fb*xvyQmWxF'
        b'd1HgHRQke`uMB?&p(dt29Og#I?n4F+MKA1V%s45V{<!lo8PqqSE;_~QW6`+Y(_mQetQtJ*P8=VFn_l%F^l#h|Vz)$`<rTX5iJ*9zb2u`MdtfG#s-GCXStT26aztBkmr%)rct(`_!YkeSMob@CPoqP=o)vYy<wx232ihImyF8ZHhlw-%oRl%WhSKXNm))SDa++SF<V{Iwr<{XcYOt|ADHN~txt<YmSzlrzghX-SC|AA=EpDpBFSafm_g8X8ba@1Jq05zA1pq{wyp_2fjuf>eqIS4Q+p}X(Srd2xpO~}?w&pHwqv36Y#fQpvlMk&0Fr}#y*}ZKB8-ESV5e6(za5ls^mnvBKI)j!~uV`wY2*lwK2mqA@s_XF{$9ZQ)$~iwhztvS=ddsiar`@dSeK#$*y{^s~FLibitZlIYKoiG3pNQwge)RgH*L~5zn0`1XQQfPpz0ZjL?SEiYn8hznaJ@hc(L@;Q+`c8P!`fGQ9&*G65!{_!?)rK}qDpIe*QHC`6{XR6;8$}2m!)X9Sv9AZ+|`(t*kG_Cv}>f2?rudaD7GAo4uW071>e}Iua#t6zrD{ShE(3N*l{v-{Y{E~g51+r>xs0PIcemsqu%+(7SYgM*?z#v9h%tz&=!*K+(zF}5DO<Je0~}Ld`wJg9CYUYGNkq>v}ubPlY7U}7#g#Ce639HsRg*vt{sjDzl3>>3hSO`*vcr!QY(9%=k}NK1^HJ0;52R<|L2L=-1R1~+JYyTrg-IQX<H?tT%dT@7-8CQVC6H|Dzs_RAs2NT5mW07(aDIEFmHow@d*E&|CcPUqr+?CZHVnxLBxNX0!QoOsrf#wA@k!?*Ee$|pw~YzS|*KeGBhY8pqr_Q)Ba-ecncK#WSfz}=DON`d{uCm8;59|p?!|?brreaNMT&m7zVv(U4Dn~vBDpG$*&E0Nh28ys9h@C1((Aiq8Ip)@4MCAK!%>$*DwlJ9L7#4*3Sb>PmjThI|yq=1rLN?a8`It0<BoT9z!T&a(1HW%tgu^'
        b'&`$CZyef@j6&{k7a$F=17fkeviz;|fQo~%@k_kec<b3t55KAs#hT1l<1g7djWCA`zc>Qc~4^4p6#&~NH96H36(_;;et+XvtUyyLj5tyxp1~U>%*7i~lI$5Hoar-(fDb&gZt5HF^<G3B3ewtq&al|lZMK@v?y`&TgJE$bXG$#ZWOFwq{P`{j>4)OuP=Oth!*2oOC{YlZ3?YHNX`-V%y524+e6iF+1IRCLsCnaNmxp%%YoQ9<u$KcqW0ptj+x>n=^r#h9)r9H+cLg`ZR{pd4a)SH0XTibMM;Qp1<s$TNru$~CY9e6%%O?8s(z13DWTV!_`;daeBL}NwxDT;_brgaCPU<Xsf!;O&utA}bpP`~heJ>rxBln{srB$Wt4ck1XY2=F-I+tT#5Q&CjVsxw%00>vRRH^Y&knmF@F{aiojmijRe-A(6<)SZ8HZS&PCcwMvavnEkhRHf)Xi@)_bUW&B+BCi1SuVK+LM}CW_-e=>6Jx^zz8}u%UiDfS9=E(%diqv4-)y+B;WC#%X?woz)&(<i@rbt0COCcixxCLc0N3IFIvr*y%bUbEf0G!8a&WM6cd*1md4P^t>^dZQeUEE~T+hvu-F3jzU-2#MxxtWNMQ14|GR9OMeB5G4C;=Y4N>btjyhP2o&5Dg9J)Cj4yXe>!%nPD_Rv%z~rix-UTGuCCIEn+W)QkO97=}?fL7hE2@VefGfq2$R0j;(0Yln92u(HlhIK-L2!k)SP=S;e{uhncgaObT5Pvo2|+nYVy_K-{5sKG5)h@Nq?;7bqvq@G*~$;#zPS$q6nDn!aEeN@#Z>Bt)rhDP+m-g^r0-+7UrN&ETvM%47~R87`$GI=-fBzDk(;Z>N_9T@yytk6@_dc+YMvN-Ja@CgR@xv4D;)SY8;`+*q5xEuY6=9Ktqx`dgTEp*lX^8VTxcb)0x}6PoMbTHV(e62Y5LbPiG_MA7v2;MK^q5!`8g^`&=QK;<5ba>#U+kXwXSy^_oudTkY+#hc_0Hn*4Ym+Y~#'
        b'2I-GlJsC9!GZ{|Cl@<+TuZIRt-GUjXLSlG=h(aSva|9R()LV=kD|SlC#-_vv{c5}h+tiB^3$}f@d{fBoI#jX@TnBzuW7$O=(ws5@hD@~38oOTgG}wB?Jd5{&w{LO#(`d(~oNz5<85@v6PJN4!+AlO=mk;AmG$xiTSqu4F#vCR$bYtU;#mXtE5yfA19!Ssa;;L^#I%J9K9g0Zt`KOyfd9=JTcQ}f9mYD9(3Z4RE224q9Sbywpo7`3IX96wrlj2vL7`3Chw2M~D#^J{7(<t+SC*6Lr0G@UO6rb%%Xik^)2B&^|Iz=lX_Y?C*sEKT?;WRGia+9O;DcC~#zMqIq8Cyv~gbTHwXi2CtP~_Ks*PhhYmhU-l00i6yRhsOwKaoN}v7|6ZxaH^+l&(ZFi#hRvFpnM&%g!7=N+9-w;3viC7mw4?Rt6_os*4ERDH$rN5L;%07qlR1AuD(npR5rTW=GEZ6x@_x1&Z>pNqR#!$1J`}p}YZKBv}{b2REdxh0>p~y4Ccs_D{A#%S??CEZ_k=0}ZJ#oa<t2ClSvhf_&KFt1zXeZDQX-%`sahTPf+6aufh7OJxu=u^(x9XP!&M6JfiRxpR(EzXJ4?ma;kRqPL+q7-vaj5gvRqn!XM{V6Hr1Z0Auz0RXu+&k80q<?|2l000000000000000000000000000000000000000000000000000000000000000S}SNyTM?TE@SB>{f4Lp~uK;L!2J=(Pw?)d3ix{f)xF-ay5kPpE~HpGRF9HGkw>kiY-{000094A>K>f)KY#zkuZ+C9nVh00001!_i<Ca_=PQ<*ySNuC(!cdMdja13qeU&0@8%fC1P500058d@>z;Of6WSu9fVHH`ZFtgoXIP1Wt$Hn?Wn3U0}WtVCPf|lghEW_i&SVKie?;?W`v5(q4xEDfmF+>r<wCi_t3Z0000000061_GYqR!TpXG<tIgYJva9;jFdix!Kyd%ateDCL_;EBzyJUM00000'
        b'000000019M)Pw*9AmDyOa9*{(;VT>k8Zn}Z2*30A+rgTj^#tqB3IbH~W|76Q-~a#s&`<&Z0000Zr;stUN=BGBCx9TjiOf+~;V4OTyXo|_c1_00Ml`L`PWo<~4hyGb#OMhb1KB29ID5d**NoeGPyorkaGvO%;fe)s4C4MTu+vF!hyYj68<>EI7#IKm000O80000000004U;qdJ001Mpo}oBlN5S}_9!bVV0jQhe6)F=q6uOJ<98KZc25}B`KEC!*9XD&ha_<MmsYlStI|2qE)pZDj5CKpC00000000000I|Sv0RRAM(K{_g1PYDsVA}x*;yWQx3&iS0jB9F&vwd}}$Ns{G8QTC5EyK3Lfd`f_00000000q6p^{7-?jlVIbMO&_;8vSqBVIa>2Dv-@BG_{qa>%)Y8avsfI=R5m-m3~3;hAI-#w@zH1^y<gp2gYSJ<!}0RZ#&I5D)+W01dhf24(hh3muebBp03C0SYJolM4R4=e;3Z4EDkx0xHRcp<z$XIr!RhzTm^sscDL?;y#+@F?I}BRFh$j#T9+`Xs>QfeFu78|5AK_0002+6tco35P_N0Q7B9hAs>*fQY@zIgIvAk1ppU@pG@^7wKeQ#>`NK-T;4`lNGPWwtEsq{Xv+<=`dgAj;%?gfzi)TY4qQEe3C15|)ychpU;qFSKmY&$000000E1YIgb?R05+NWDz#U;?z*c4?UIGBuB}ZYJ+oOaYuciKG!PVta4v*-)zX(+6n?jivWSM#eOw5XDDGbp#$P#XDj=EpBRbY`eEv@F4`oE_=k+*yLr^sW)Wy>=1NboPn#i0NI0AK(B2`tc=C<*`qU(kv(P)GnE2hd`?$!;oBLP@eElmaHx+zW9q(FIdHVg&=dq&bN4e?i=j70U(`c|?O%>ykES;f59gO_qT9SPG@oVF0vPzMt{_6#QOd=nmRIC9?3drY-v;ta~A+>Y4g>XgfE4GC+k?p8R;|93&yu5{nUQT=Y$pWVYiJ15wX|u34pdb^G-E'
        b'{v!FhK}MT!4v$hX=8BV>6G1p_57b85nmOEROBKdeSruf(=tV{kogU&u0AZA%P>{RYX*XajA7#uk5+DEs02C+)5a2+95C8yxA^`#bVE_OC&>=7ZOY|{VhyVkj27{{+BwRsSTortH;PHSA9EkIIDgose7lVjPrm@Veh3^ij-$@Qv4HJg3Lc`heT=ttUpYp9kr@L7MR_$y^Q)8q8p#5CYFdQ-TppE5nu+Un|1CrZSBWHk=Rq*$5A_3>OH>)8SApT576_am{CpUHf(G+(4tMmPVYIb>@8(p(DBrUzUd$M6nC)d0?fZ`BB7(xJuAOMIEfB*;p000000000000F_p?^&<}g0K~+5eAR|D!8p(#k?tBPxsGQjsqqSs5Kvd2H19VW)Cyla8(W~R$i6-0W?+W6Ns_PK|ne_#y|^qjM;Iny7R2LrrXAnJkB<ZDuv)6{j_7Hsl-1bNyHV{H+vRq+y%!LQ&$hGQO@B4@z-Bwpa1{>06+i$000000V&C~6NmF(ShMn{%0P2<0twiJ(Jwb(rY$%ZPCa733FBno2tqKDkI$K?o`9#h@D44Z{L%J^1B5u~7or2J(qU(SOqu+C%jj62QN~vpWip{Rq&C1GFP;sV$xpm0uh0GgnlM&b#);r|9{xR55x#=DF#KdoQUxgmC>Rmx?^$_T4^dZ~x(p{C7;iuqL%y^4J-?f%`lEnQBva$yL)hH_Q4nVd1|yWlAOZmZ1qcEWfCK;lAOHX+PyioKV88{~F6AN)l0&<J<Yt@#p-aa1LFghO|IKWw=~aW+!2v5j2!rn&xAD)njK+OeBYk_EWa64^CL)5z)4fx7t9nkHemYMSU+3bAw1gGtASeg`000000|5X40>;QRDM*YF1%c^jI+S5HQR2yh3&6>Um)WRaY*w()XGHx2lUO?2FX^~LIEe^iTu@h>8=qvMiLyQH1{gWg0000<AP5=D!F5?OSC<;Bh1eKGcWN;6#(AU$BB0Hi*G~j_bM5EoTGHAsX-JlGDL1=5BdM7o'
        b'6)JF{jEhlb5YR{f009Iqr;9ssj*$9WH3D!r<;D#yFi8!iL1=T1$fq3Bxd+bXmD*57s$XBCf{tfGSEN^PZ0hf`)v|6T68$e<gQT9zj$d7GjC?Hn<^Uw{q&1E#E|xac<BcS$dK=|Ixaj^?6%U4_1<G7`#1|%FQFoKvY*|c%^583*W=at;ZqctBRY$&b?-C0SPO^V4_0{=D3N{2=n%7ZC!yUl7&GG}-e|1B)Dhq@e@%WOp7klLM#-b5ndh!|=xCvt*Bjdz~2rH@>O*-iR^CAT&1<O!b)8QlP;6SdQCPQ;$lshTdJ*2rzU|~twsbdCyIhRA2{0B*oZn+*ICBcA_9pto9;E8#cHo5DY_HPX_1@R9|b>%h)=~IQw1HhqZ$77x7!eAN4<$S5u$q~HZ(mLk=s(^#QGNKi!T~L79#-tSqGIJ||BC#eeJ-sv|qa||t_KlIziN}7bLU4H;vg&-Z$211N41icbfx_Ktve7aMC{gmnH4On|?|j5EIECa%Hp<c$6lNJCU#^<q>`)@{6YzH+Rz%5-0N*05TKgi*5=s!X#=}9c-63tdhdJsRLP@gkFn7z@TFE|*MO)c5XnWc&`GkLQ){qBbeEt#g8^IYW9}#Y-v8*4LVy`M3y<rD(x#iZO%Bg8`#t6piixNUhhs{-7oA;inl2lEncLQ~O)Njo(rFX94{Z5ar(Fpd*Kiw8anATF&blt}e=SPM@G{RBE{zT!iFlhX)G2jP<>tx!mLY2J0>Ln!_?y*j!_vHYPsU#)`5E4kMNvMHxVN>)FD?zLFe;E#wakdGs-CHhwKVWvl*)9MCycU}*v!B!$)3-agnezH6Km>0mD9c9*_IhbK5a`f53<@)IjLZ^@8!h^%reTz&<<UmVSiPatU9xMErw1aP$DJLUeSyID2LyyFiAZfsEj43+^i(KLaG{$uZF9`<qC3c~-ore29`6hpC+a+UGcpv|8YBQ1qLUFYcdD)+O66en0HI_bJp8z234Oszs$3nsvytcVRijl$f+}X0'
        b'-(o3&{Q?7BMBnzEn^7scXMXS$p=+rcmcN?BjFdnSe9ka%b%ca2SFyt<C|g=JfR6iE{iWq%6-Wp$SizO{fCEOS#wzjP%_kQ(@_X?j$akK>*29$D9O_a1b#qd|Zb4rA&Sgjx1ql5i*Np_MQ0u?<r0Oy+SqcMLYwiNn)hgq$Q<ZH5l?rv?B<9ivOg>hZ>YXKU?E6Fvn(QX(aqzw@7M;cqnX#N_y+1bdvJqMj=*~b^=uiw^NFh5q^ZeN}tE_O-)y;D+%~=%08#YkhDN9z20@#DNa;)sT$^k&Arhzw)u>5BL;Krfe7S#y>9Df70c*U$sGC2ypkO0m70|CL5MZHT>hWrD-i-99hC!s8tGA=$~_L4{}+ZZBl*s?@<3HZq_oxVLn2r#8<Q8=oZrDzSFA+hpqUQANa2K6JVyk;Dm1QoD^!BZ@(wVm#<mG-eq?4mYLO>SHi1iqNH+|#w)`WFXJusVAG2wgl=?J(R0J5|?Z4ewCo%5xtK6|c=-0T!#$ZB2Do7#Vsg0?(ulM0&(Yqq<}bQDw?B>Y{I$+7r=p0B>~aqcg#YPuQPNSmdi?MZM$`3Ys}=1p{szG17$4@zqkh+qz^R*+OzF{H4@928zwIe(qec#gnR($VTXp53m5z7+L^j8kedRk<dvB>ljMXBOw$E@GZf1#IOp%!Fn^jO}mC?pVUz4$4EC<9=*|6xEtc-h)LF2Kh}khr*hE!A6d!f(AY)VOd=#zbz3InEgGAIqk?hRc+zj^K1FZ?2CviVTnAP+(r|%F9p&POR$1Fm`6skq3x=j{kG9*`hz#rR0gYm@1NLA9W2lG$1{Zh;mlao>+Sxa=N$k1`uP@Bs^y~@AH9r=c(KL;7KIb84YrFhWYl<rTwIZX}U@B8H+mP)mCp|wZ{H!XeDD1qT-;i>MDoFE3o>}fcr$+J0a{U9{fWUY~^lQTXm=R_=<=-<$YQs!HjI0&muTIa|OM81Kpix66n!#mA{@c_0?RxvF0Beh!V#gPkW-4vomY@PL^i6Nh'
        b'W;yc(t7P%x@*>)4EZb2J!v(2>_+6qrM}mkb1PIhrzhr9}NCAMN!XG*bX?|JTIfY54mCpdrG@-0XI*{5xG08-dry!epvW65V0tn)ND1DMgxX4(|)D-Cs93nyuBoR)EH!qu>ls^}<i-p`}%gQA0>Y&;2bs|7;U)@Nd%J~9>w(GN&!k(IIwFb^x5WdCxDyW3K@JFw5s&{zCk{2_NS|v>8g2Qx}6irU6+F9e~o&eGJIspApAP?`-qiNgYM5Om=H^qu8)?i_Zf;+tMZhA_mwwsELNfzdZSLqbVSB3C?+p@kK|M*<n43Pw7RFw3v_*XrcP^9eo|4=a@w9w-!`2q|%LFut0B%eF#I*fa!V`Cpi9&;J>1^wchSto#a5faHB@WZXJ<zk~tw}K}u9BlBPDP5~^hQd?U5iy&YUJZVf*Y^iz-V>CR1Vz__92tgELOcSS1*6Nz(!k~>gU*&&NSebB*<mMxjXhnxx(95|!r#dGmI)YMz75}G1*|hOa`8;UA)}v2tNq`EnWGkvCK4p;REN3&VcFUS>UiNUV$_|5U!ZTDGcU;Z(aV;q^@20zY>+UHcUEOW!j#9-udD70isfD3Yq7I7(yi3lg{E>>tBtU{!eGuF9dve{0y>Z~qldPJ4cDXXhbfW4@j+)?HlFIa#8H7hNcBJiKBcot&0sm@MJ#pam<-qDL<bp@4@CAV^&A2e7iOUm>RaH@^%5*ckXV>_k)(h*QHw_k@>M&>KD_~MMQ-l}oTq@XeJI4`XmEB^5bzigYs7LP_`HAUO2RDB<7RJ7Dt=}?0LY{qU?ixEPRHa|tqD{tbEqbjcSTMs<D3T-{+M3;iVct2r{@%WmL<Owu=O5=e*o*r$>4t-junmz<x`J<Yz3jg_djCp3gaj5#$)zD0GW<F|Cn(JI`<HOC<O_YX{MdN6fq%W&;^!;VP017{)<RRCo*TW%Fvvr$PF(Q>Av{b#9w*OhiCT*)ihnyPhq$Mte=T`B_jDk-*2;^^lJ%+0m8l|te!86K{yE7'
        b'PP8!133e{%Gmi8+xWH;d$Edu#M1wTdWOZ3fRr^>8*K6SH?PeU8-Cs&KEB3=}FYgXGb`q;AC7N2|K{omDutg-M21qGkSPN2cjWda3D|X~|I8^%M*E?6^3xu7Ctea6pRzc-)u$dTEq&YG0Mz0I6kn?}$dc_Y+T&I}Wm`dPOupa0Gy0pI6n8{jZyY-EXe)#hhRte6nNom!`qYQU4F+%|y=u)!;6GX!XYcR@fN%W=abWBhj-O*0}Zs6hp?)(B;1lHy!=3%e53G!gTkn2890C5m-(?F1%eD=mj=pC9!+5%&J2)2XU+m$1}pp6JgG{co*dEUdZcg_b3gN`yHuFQ)gt7yf#RdeeH7bAfB@5UHGE+~d?%QKW6K`&GgjhEtOTxGV5b)XGJK2wgh)SHciMj6@xxDYT|uLF&<7G6V{VRRut4?NO;8>QZoC}Cq#(BTSlPKJQt#<8`54B5J$VkWtdl|(QIxsM%#m^ctJkZtFwP?|gP6;Ed$rICXi>8rx>hW-eE)0ovw)Asn~7BRei*tHI^yWuiIkFXf-s4(>L__HGmWD%<<7S|5%@_tSVydq5BP@Z?u@S6wX-eAsF3e<8e-jWWn#(VE*c-rPz78O5m1pp*Je0KFeOdVdZ(4-qFD@6)(!xBltP*x*4A`^_hGcH;Q#UzcFq2sa`qEHD1Fh1);`SL(0nn-Lkgve$5&zrN*b+%A6;348NU6dAVtPmw0t?iECvsif4vqdN$J7csh60Erl24nRmZg;7(*mri2iDE*yrZWF|Kra?Nc3emX$^GhxMn#t5Gus21$%c~u%)l~ac@3CQTFc{@L!d9@u(%M`V%3EOKFCTa(i^8Nc%%U(Fv^Az8LXX5^AOvQ7#C2l_?Ao`C=;Z$OZP2Rp@Ov_vAHa-5C#c7^2hBlaq7X`RUH6YM#=h*Q|T;jv+~|KdQ5!KLqfiE!2TCoIo0U><P#K^;ca4%&t@>9Vc_sqEko#CtNJ_pYX9lQW9X(}$%NtVL(5iEw2B8wV7gUeYIWS2'
        b'{FWjo3506y06T26CY0sd*k4c8dz1t5qmo?Xe36IZK;(It#YRG)+S8qaPc2}1wmsRox6L`_0xP-BrlHfr%F_|_?Sbs+I;izG4!O5uLnDo>kQSPLLTP^!1>6dxEV=<Fmm-+WykVh9?kCs+&2W3R&7k_k<$<Qj0BzI3aN0IB1%Fp3UC`v&*AzJilcT;%Nfk;>VRn5<sj4bNltl_hM+Q$|kw_c`#M#(X`w*=t9WW+u7L5^NBe+9`@s=ql!1#PDdPXwpgxtX!$uYd-qhP26tp4exY))v}i9U$XUnU2MGv>kfk>(Ou#{>UCj#Db%Uoj>3XQ~>IuJ1SxhS2>{(7PR3hNsB{+C6kj>T>HEC6MX%2K*`(*rUvipP7T8*-P3IM&IpE?h?i6GW#G^E==CQgjkn^V}eeiZ}bM3!|_!CJ2T(>OU{i5ri{kNIp`TH5p6NoFmU<#x@Y3C&8=%GS?mg=EuHz9$*QC19J%_d-R`323Sb9xoT9&$M3lfzI0G!RjOj!vYwE5Qcl^Y+TMrj?aQPsIEM~f7ivuw=TL9)Y`xdEQ!D>*Y|J|!Ir!qy6Yrd?emvRIJh{4=?t4NmP0STu%{Olnmc~~a;ws;LzsV0!h4!aG0>EuaR5Pv4+V^V>K2C=2~dY+F>6vHDg5#Yh!9%Sm*m64w1c8k?r<Q1+APXdW1%-I?}FffgV$`zjL16Ym2X0h1sM!i@oU>Ewzx)Vv|Fja%PKgEJdJl#P_NcVbzF_9?8g-~HYo}{qHO<E?@kcUY!MJ}c=JSSn$<Ul^~AOT5JFDVerz{L+hpu5rR1ud9eMgRI~PqJbyd*7VDgT5|`8CODDV~6^!^Fiv+c%oLbgh_|=TUD;ZjDS;g^-9_@a|BvX{5LWl0bd}3&xg$=@n&^4x4IlOZo99DCxBG?wn_wPn?R9yJUf?lS>O*FOOHm|(uUllrmdY4x)CXojFz5&O^WWcHvbcv6-G#%tj&0Hl;gqabyx#W69~1BdM7<Pzr7NzTanK_^b_9wKIIgv'
        b'X;YUEa%$4fp~=B281tJ1vj~lpmmGC#8gpOfU~Nk$Y#}k!Jwrpzc(~M7KSsJ?ItvmpRzDFIfQasdAc-Z_y!s+CFOu)pCbJ+V&LbnI>RQ>yP#c*^g;+I7%bz0a@iF}+P7{E%cCl!HXX2U`@R77y!CQxalQHJfDVv4}RLy%vYPWjrFNmq*TLD1iev<SEIpo|oIX*%elGlT~^jXo>Rz5adooJv6*04r52(Mn!a-e*|;(A%Z*w)(?ek9>+2u6Mq4NIin3v^#TYceyMpSC1?n@JGz#Pd^WVA3_9wS&Q3WZ@Qa@@i-k`z>Z7!i_tH!MBRoLeEqHfn_IsNcu)lTp)}S!1L7!_6Vx7TTo4t-HOP3sflogSy>LF8DCFMfVCn!JzM}Rt-^dAwo`G7gA>{85r}zh5l(V+O6Gana<<9>8mxt(1pk$>-;RfryFZ)<n~VrM`S#_5Lc_zU>`_3-e~8UAJL{RGJMJ!sje;bO3o`{t_arvRORH#*n#d3Qu#~BaOA~L~%pXB_k%%K*bZ)OoQ<i5|RWsyL>33Qa%1?0>5>P`|Es_omqdDnb28jxcwgc*79kRwQFH?EAmE5(9GG(A4y-bg+F5@lc@y9%6p@f_oSoq6vV`*E-fAL{-M`~TD!vESWXN0vDld7AWbDg$>0;|m+&QZsGVY%e5gd<iOC+6@blr+O5T50rnMfxW0er_=E0&b&4^Y(vYpV9(6VCf~C=}Bzh9*L}zBu28FI*6vS-h(x_Kt|tKxE{Pj`2}{%v5C=G@aQ~m+BdRG3l*>i&{qCp-)a_uP9{pCq>$LZ*M`tGgbMT{yH<t4#EMo98!I?4lL3SmV5~Es1Q$~R_BZ#U^o{8cMr~kIsQdv4>|v<JU2D}+CWP&fG{m-HN~xKO-qT*l!~0Cmz_0*y<||zlEU?2D<dxQg?iG~8JwX7iP(-iLv?3FUX(N%)zZ<<n;1oVYcoS00Az^Q$XxWr7mHHVkV<*2_CRHIxfgGflGeVRX{U<y@BLaLh*aGW`dh=lv'
        b'*4c3>Z1^$>@<yy@H_q(RIAqBy+$9)KW}~26``!UN?)B5MSA>V?1DN_~UD+IHo;6+`k1xIN70|9qtEOXO6{9&4nK(qP6xC}*frR&Z{BmpxR#+?-z~RBMe)>FeCrfy+ZI>7G$=rnr23GuXlD>zTblHyYi=w$7Z&d|RQJPdpmBXJhZ0}t0JJ_0tMw{2VmHrZCf?Y08)!p5NX*|_+(G$Uij2uV@NYb6@5h|n!^T_p&_-h8-<`j>WH;hIfNBoguh@Y&!0#zJ0t;h}ULx?a4g%#=tdWv8k#(?&%iw|uG+qj--!&f@7_6p@~0I8`<|K({?;DzhVoK6;Zmk#~%<Dkd);;d0!cfsZTl<Hjod5H%ofcM$WSl>_D8WEzlRFo3XEW2Nfc$ON_Do^r^n5+PWItTpGW#DI(V?l*N-G8~<!`cn75j!@MEiCk~PP^fuORL08XeAqUa&E1IxZuvTKYdWnI1FZE2eL~Vd76I5m*X;4UlH$~uXBcp4<?}-9Y`S;%r=&PYHpiL6#}_x5W{}+sQ|(_Bj8yRiFq;93jLL`9H+t{8IV?(o)=S!dqG}t0|e&4Gn$R=oGj&~5aPjO>fan%-c%4|vBxO8<L5lHPVvwAdwC=<|3-+uCF&xY6nH-Hn|R~s%~4Z^!<%l<@N-cg0{|&{pnd1h?#yj-sey;(ogN_p@@YZZjLSZS<}>e50U1P}uP9PccX`k#8Oe?LmKF&eh*lChfGM7Dt4OD5h2~-lO$&v#22k2|PO-;P21#<972-&nH_NUSSJ53@E72p{<Q{2bCj&(hE&~a{6zFn5Taln?qpoFP!hN&ObXO9C7TYO#BmYj;)lvSR0n5H~%K2iHy~!eV((}3!+yL%Ta9z%k2sD=OIH+CPEWYKdycLz^cb&WGIu26gkp-eh(_0jx0-t30hR2-ltx=zW1{CNVy?T^29YQJ(Atw_|dk0m1sCq8}o!<MaV?)@+`=;$#No@R=yx2B$EGbg&g<f$aD`yWoZ2DBeiE!X6B{O<T^>t9m'
        b'v(S=}>4I}jL+lL$K6X|cn6Mg=I#J?$K^g*a@}(M*lNk$+1)6Y7)@b!ntyns%b|PXcUE}$M_cB<iwJwpA_kO)~qur-!GzF(6EO;R|VEraOsNz$egShxJ6QNb`HrY*dtTwa&<O&)7GPv`ekYn%!M7$b(F2xg<bC(n>;jKtg)eXOO6Ms)XpVKIC=+kaQp9vg{5@^ATT6Xaqvq=F>Z5h17d8!RE(!|Q22&4~z<~$N*uwr6cp^nwmIkblOXv@>#0}e2v*ti7;sLo^;5hF~I057d;uKxvbG8Z-kygAd$FQJ+W)tBx@MY|7`U69)?+H|BjtY9jzc#)%}XJ@8!`U6#7w7O2wW8<Zzn&vuPU`0Jg#OM&DnL}H>RQ+9%Oc4yDPyzylv_lj7*^17g+XF^GxNE*j59QoDVOw6}^BUGIh=PS79@GsQig#0Pl>Qff)5Q6**)PyI!7ABHcN95iC4>323{?Fo3c=TGvG7`o4tH`H5e-pWh!t>Tak-dZ5@543^j-k^^&u?%6PN`lWwdpkASL;ZS?k`1bAPF5JK`9xjLEF9O9ez4-gj0HLd>C&6=!w8)l^Jwwiy3@=rtXAL(Jkn<clyc`j?$nnQIXd7i2Svqn>e0J**D;LJ;f%{~n{GnPggf#C(sn>#xPXylGrh-oROVSAd|F=vVCds+CH}E?^6&rJx^ba;GOE#iEB>;TEo3jPzZ2iyRWCJ*T1l7}S;FhrDl&I2S?i2&?Q)Vak(j&IbuqvgHanz@#fO6rY!&50PvI4e}7km(o3_Yt+}fK{n~Kl#X^LzGhcl0jyv85)O-+l<N>HDmJ`9k1xZbwfpC)6i<X$Bm#jg8yvuII6D6<Ut%{@&-aW{11j__df}z~&8%=h!prXc{BhIfJ)<@(`5QKsZp%`rB|YTjLQ$Dbq^jDED)a&G8DV?{l-;`?Iuc{QMk*jI;a#mDtJB+{j+vYhWV%uxEhj$CY1<`m-}O8AD2{RXJWh(rYfWyK6G9=TAT$p`M)Wuvf>D%Gp0;a$'
        b'IF*r%qKCQPR+{CaNRe{KwQfrZ4OP^%!?XN*PS@XfN<v)#@=tT!+_v)^zfPYJZsc!jiKNY>8*uAE$s;gJE9tWQ7;0cYguD8~mD-q6EUCsYouROhP$+cG1dxIQxsoNJ)AxtR4w}9pK){6(f~9r0RO00U$FwGY&t1ORkcwG~*9!v=^&Dj`y0<!_AbG0F?AOYn$jFk>94h4#kT|_?4?Ni~9RRf=|E?e7hz7$t-gqe@>@^cJA%vPH$bLrSrYYwDuk!EFKdjjCR<SpdPFZAs?Q|b`ke~2TiWx@cJA70Y@ks|0VqW4K9HLb-(MqN?*Y&ZNg!ozvsaAylnns%*zF2=bPr#W~UnCBmp$s}7mLM$o9Qt)h!Zil~>4M8^X1D3$JegAkdd%Pcw|YdDl)b5gncHJ#+(Fa7I!@1y^mc$3E%8|uo&zsoF}xo{M87ht#>8$VEk;2m<z{|5NbUr`pkoYrTlUx>@_9ISu!(Hp9;_TuiiHGAxsSoN1)==v7w7Ej(L;l%M+}Ak$BYql6D?Eu*JVQ6rT64O86MdGz?k1@uOo>&s9>P~%4cFqb5r!Z79m5GPxCn_Lwy6|d=fW}45Qq3g+x*P%%iC5HNiFktb?lns0L}u7`j)g{5=>Cjt9?c7>e$9v(<N_hsvZYS<7#4Te4<-Koh&TaW3S!93n<Sedn-yN{5al6o$pw`!1fU<2X;kn<*7u;XWo)dD({1N9s~w`zQ}J_LI?cT0180oG8NN7ido+R?V3s&ibafNoy@3-_@%C2*Glb@DwV<e~9yW?~O~6X)3q$aH^ZX%&2XiA+!x-_Ia>hTf1Qjrdd<zTZ@|pP6<R47hq02tYzYTZu(jBij~qfEverxvi^S6mW!`-Rc>iU?QdoEPVXr0=_gM@3-h-Tr8oSw$Qs{zutC@o0&2mE`TPIrVw-Z=-pZ4cgzy8!U^m~mXoGy1T#s^)4gLft#6;+*d(W=p>ML2p%iFmnjvn*>(h}(@6vhb5DK4eX*y~DVEkM*xz_1zN+dOPg'
        b'dI4_hrztjXK1o`Dj{y`kff;{Lr;Rx)h2ef=%1d4v1g@xSD^1tb;tKHwMKlO=C1I`5^^%4WZIkjf@pZ4(q4X`n5!1kpIQIfRY<RSbx_AObzC9mfG08S``IbN63q5e!0<N^t8q6kg2WJt_d0xDe=zsn<<vk&HSwq#r(>*Y~4U1hb)=Tu|KKz%p!*iQnt4~he-IKHPC6x5z2-^q=<XYa{bz?PtqSI6y5^>w~9@QQ3HW1uI`uKr(`tvZ}i&#<SG}OjFsU+p>My)oLRIT_uNuiF6ST_ZNX=MVe3-)y)&`86=v>4X?cL_UXtn-g_A`(jtebDevjSMSJh;(mUb&n;pB{jD)DUdT}`b;;#q805A2#Fix@Gzyr@Xqi|ih{KRpuVR1Pr}2J_v}5#w76w01}Ntls&V;s?R|L}BP*H3%}4<)+Prkc=)dI{VR{cf{C$42w-BiOWc@7;ZhwBN0x6cqDh6h#`ViqEx^B%&puIK(mp-rM)NT|GuLYw7M4d>-Wcg`-GYzgwv@%Z3P~<Uy#hjc(T>*P$Z1qX&i_IFwB7QuKZFHsEksAZ9RagCa0Z-yj{TT?vMi1Ne*_Uq@$QM!TJ^X1SXYBl_*DSBO#MIgN%@>O4jp`kj1?G~e%;z7;Xlozq%b{n}bVA;tgJ4Dt9?4pc^Oog{=7PKN*xmlvUjjiyQb=_!D2P{a?CJKr2Y+#HFVQs1Zk`l(?KoqvPD<5HZbJxFo+pCJ{1_8N>&z_|xG$!Hf~Uvjw4LC2cYpG<e;#v)yTWDFI=5@#j4)`7>`wg82}nzirQi@yZF#Vs?bJ@RO0U+}Kv6lk8Bdzo+d)&_OogQ>(5qOJzFM0;{TU>WwOI?z9OHZ`{oW2FPbf;yM;N0<a6%VZW*!t}=(f&k&kUsglLFtgCvH1In*Ge#{?w7irpIs+Zr@#feVc^Qe4+<ur7VzJApadesT`mk|3S?RoVQ%=Ic%|K3P@wulR%+^0o!gaflbTm$;?5y$jk}SMJaU}>t^HE_`!s5&%0Xq'
        b'P>=>;HPt?{<Y(orN3FB;MDqXs=)adCTK$}@4?C=yM+G&ebLvG#X7@d<dQFzltr`>VeznL*d%VapeT_W2#qqv?yP#5Ixn-7@sW>XFwSb1%(E{gBgcft(@b)f{O8Q;4vf?6Bh-uq$l2PYr6lO;2H#U_gY-u)szu+1v?gAQNZ1gBa{7`f<OYy|{i1*@SpO!9cu-CCy{b0Lp5c<ux#ueV+FVl1h<lU8!2BWmbw~ok1+`URr4C26<ddyW?e$?Fk&@twc^7p>vjP3`s?1<D3GBV3*)xvK$aDmU)paH33b4wlXb`;@nE^!0?@_c{1&^Z5Ud*vfrK;Ai$2b}R{+Vkp16D6#jjCu6HM4X!eu@<5$kdtFiW>2W0u|A;gqsHBoj*6MFv!=M$C3y20KQkXe6D*)-N<7sFuZ46^@OXJ{%yGfd8@kZ(S*jyf1FE>+LZ9F)ENkchYkJViB-nNV!e)Wnk68?r@s`dBqFm`IMAkYtosKsnsnKo&jI*!u5Pcer9cRpaHQaNQG%R!m!j@Xp7k-Y9<+_?xZQmEI1C##Cp+0*+eO{MvNvu)JIYo>B(01739@u3%{V&A-){Z{LK=GsNCUy|>;bav9mYZI)gx!hd=&!jL;9Ka^RBFhbSu0bZI`)@ccBLlSHx4e|h=bgLW^%$;>-?Z$zJfN|u(N`rTKCcr7==sD4Pv-ROJ&A!_%VP6H4;-s<OR5%fjguy5t^3jgPmzn=z__~wvY^N-nw5(otWEWi2-2GPBqW0^>^70;KpeQ!Y)+IAH=kx%iG2HL&un6xv}^@(p{$UF<U|f;jb#}@#82-9xq>F1MR_|O)qAwHq>B}%Wa=|oY8uRQ~=DT`67}Zgvb6_8QuPGNQ9rD<IGqFqE?aV4e)^qw1443RjwPlk*=@G1vKoD6S9!;VHmWWX@Cag!psAP8c8)C@q0Oy@rV#Gjcw*Il+6w!2Q>uyI>q$%UiV$oU2XiQI5xi#nfF8?)@YS7eB3m8I)HmP#nF_81?s{jVE;vRbB(a5'
        b'BWGs@s#a+%RtE0I#Uw}ijAehMH&C4IP!q<cMA6eadva|Foq$WPii@@zP93`|xgy6ff#SV5nFumNY-m5FHY@r(i6;~?CZC&59OC;EadqA?lJ%Np=Rgz^XgN<9R|@j`<p>9EGCXg<0z%15aECD>N07C+q1dmPMkO^yT&hru;3v8&^ZBiVc>XgkY_X;)_k&VXvD6gf#{{~jh1I&_Dnsg#pnbyjzp4e3TTcm<MAAp{fgLn&*h>Q><yKE8WEc>_ERO+L8za9i^!A;YVZtjnxR}!UUEj>EKRNH2FAS=1FyW^B3zXrg&>?aMIuu<+8M;GaDSBm&js@<x9fWOpt4wn|-??YjX9-cSZUOy14QA#PcH&{I84Ym+u5pRQYTczvh$+V|<APZe-)=krK`Xd_z3?OgM?ch**$~BzSE@!Ei`WAq)v^OgRgm&@DaR9w=4#`8c^up^huTfLzRy<*4P|0DJ{`89e|t8U{2=%zOoqL_lc*gHqX#6m!3Eh1`!Q$fV54I(+ctJod!$@=ZA*o{vh(zj>0<wXvZG874dJF0eLJ12{#=X7kO(IOQomTuG<o;PU{KVW04c2im@dHC&Z01IJ-)@o{rw0Nfae*Guc4k}frvtZ0$k~A5j$QVm*ls5Jh)}q4BIzwYWY!^v}PC%f&cmKB0Vz3VC=f%QhYk4Xa#<?=ci;$@-}serjmCpbo}=_hB1towL)OWs+`8%M5)#93nH>Rp|D_K&LBZqXGs#-o-72FM*+q$b+zPw62FqT$ntJ<2bo;!gXC|n@_7EY@~F6$UMCAFm=?9~@9=atukVBiGk0hb(Yb9tvW<@8Gt1tPnQ*l!isjJ|b4bJ|Kn06XUg0Uu;xFi_?rJL`A9MQ<gp#+}E09Y7J|&hcA+)mckwEWc?p%lLT62=f<f&Hn+;_R2RVRYFX~+pXlY(bkc=@}dv9Erm4EN}j5ts+z89d3=sIXcBhi9jNZrpp6`zbL4E$c}oJ8r?}$@`^;PxJ2idK%Z@Q@!NMY8UDYZ|e5q'
        b'lzRvKF~D(pHiES=ndM^fWHOQ%SJFg4!@4ei&onu4X%!9r6Q;HX{mae2LAM`>ZmO>Ah2568Uv#}@co-_n-Y_({*Q0e^O=jWeP`Qdv=Dk(UYBXrPKQykdNvjqVwGx#cKxXKa)i@o!^B(J_AUw^;zHtXq0P6`CRoFVuP;uy6)I^8$LwPTCCsn0I8~SSwZxeKO5rCL9=~F&{gC^j7>8Jad6n9|y9Ta-RZ*#KMRteY~V=N~wUoU)=X`If;96WBpCc4`O;NA<}pJ)1NfkV1lSF*#z!+d${-R)1~5CoQPcqZq=o$wTVP!ro{a^?71G?O|Ug^q#SyW0qF$w_6df*e1C1KAd$sJk%;;TfE2gsthcuYLo$N(XZ^T5x$@;cQ^2jmuTd*s}o@<ZT)^XQDWfsR5L^#jkOqFM!|sY78zj#H$1eXvFU2q67AcR~w!9j4-MW)V6gyj6YCpv}0vX>$;4qe248?=E5eBsl8VAE7QGkD7;sTl2m9*-Hj_#RwIozV;=1$H)G^G;RTSdZ!v!A64Z`hm9ZV3kg09Zy9;eC;0|27gg-=UamhQJl`^dB9+$*<>$5PBG0sx}t(V=MG<oD#Fdq=`Ld6l$NfhhAZlxPfR(ux(`>Hmvg|RqUww0V7+&ID@!6&1D_4TmB>hYwbRhBg|T6*C{Ye|}b#-64cM<OvVa#OApd+)0G)0LM`o1zMC6vteN0{Rjz9zlKLxc#Wl2Lj%Q!<9GC$mO2q5zCA@Cjw<9Tgm$QD0HAeLtZOZcW=wLl4enp=h?{Ms8@-Vh=O!}6s3#1k+*o)2xp0de&aPk-Z1s7%*Nzd=f<HF4J<AcK1?e;%?VsXQ!N699fqU{ajGRmy_+uRvO9wShUt8@ob*eL@>~r(WAe5r3S5*-u@qk1;KE=$E<p6;*Uf}jp%QuB5Y7J8u)uST$ITgstFSjk=3G7hwQ*mdT?(Odj0ZhWIXu_;J{It}7762nE%GaVj3bb2*tvByDPt(^8dOp1^>oAB1^Seq!x9T#=9y^p'
        b'=S<3-Som_bOQfr%F#zYl2?@4swYe9|9!^{kyv}0L9g5&*OIU@8H>hHDKgq^CoNR=o?g!OQBP<$^^BJU_QGxl!f%>3mscJ?(czR?&pXfpq6CV&7%gTs*C0{Y6|1vLAa3m=Hg`h%Rg83UPMML-1;E)-h&g6EogVRMrqzdE+1>({X)0f_c5`zfUW&VCdy)4Oc%@2LxT)jbK%V(mS?%jBo^nQVCwIsgf#0O;6A?2!S#`_Trxe4>Tz8ZF2gTd$5CG<~+U8HF8=cf+^o58>SLv*}*)1ND>TmEA&HtjM78dvxhuu%&|LNlEUIKCY5WC@Cl^#l><@ccf?VMf`>z>37H2&32M7)2#)P?5UJ@EGRvUV&_Y+UfI^k;WFP0O5T6Gn5dY?A1xij-CEs`Fd_J4cj6cBPt<_o^}C8qlR1fL8KmH&-`!UI-lXp9750uS|!5Y6qey3x16q!tL&@B>KSiEf~Ed>3gDT%S3R&!MM-6<@X2#j$}me@N0=D~`R8h%TqhsWODMDX1D)B!m#F;KHSOih8~1wy|C6c3$;|v~i0l9t<=O>j=iN%`J^|>P<3}T@mXr#{kgE+99B}{Q%|$0f?TK(m@5_W!+|pHB_OTS_1i*0|paSV&4>|%t;(MrJIt~e~dYzRj6W8^Aa^AtW1tI#*LrH6SL`=)irY_T+;r)}A1252{e1@Jcy=$%10C9vGTA4owUZW>);raDd#OmKYEcE9B!tiOtXGPC?*?39N`W3KXO>m%X9cLinM6oR3y9I{%WG;dB0^@<gWt^<;K*_wW!Y_(DUFr&rA9WMj;EN6XjdQid*>N})qO}c!%U>QeXq*>oc8J-z!D~^dgoR=cqDKXBehZa&pr8=JumJL(SZ6haR<LetiFj(kXTsWXLiqf~5CPo|j%JT~lRk<F?5V#<`$&ekB_QEQOB~Z6lAmQ9u-T7dQ#xnV;`F-Rwp=2G2@9}Wg?~w2GLRT)u|WT!Swn(poYD8)fkoB<mDpHB$R|H&3$+}l7<-aOfztWr'
        b'M9Y~i8SfR>>l3Kv7Pr=8N$4-~-`WaYf>om6!8;)z4bWuvKRmuPiEo0P!PqBNaR>Zm!7aoL;jaX^puwYXfX-ZpL}fcZnIi=2M`n=lns#fpYFR@@P{s%fu>b{>OUg9ZR&@UJ##`m@InOy}0Cyi{`q8t6Gv44lxDZ7~90$ce0u<|Q=?E?H|4wh16&xN^#$ibWrLE4lok`U~pB!<4d5FO8Gm3Po5n{@RE9@z$-r(ABswqTx79eOy1}VT^lE5Rm<YitXw-0sk3Wgw%SM1OOZi}15Vr;(O-x9|Fvc)*`T@t%EAG3{)>}Svlbr6QOIlA@8^qBsu$QsCt1%^_uxS}^tr>^H-<E+H%<=)p|YSbw;`>{**9HsD0^Y1%}oO=l)REU%PGTGDxXPD_vMW-tQKFd?g5#P`C;e^Cq7)^0O8-9URsk4zc_-^^IhUq=AH-aiQ3vL_a7SpXJ`hh;Te@yqv&f%Q()Lt;G{*6WG7ebIobxfn5F8E$dW?P32AZv8j6(jeR+puSXWxV@dG~*h(kU7)1Bo?D9H$rGKGT2FN#FyP_QfOaI?sHBr9V#7lUn<|Ql9^fUgh6w<o6eOwwO=yqaD`0bVA1?NqXM~^`__856=D})scPg9p!yddfvS1@BD-3qT>}5|vsxfAwnCQUWpufInZe?{1K23d%G{g>$XeYi{EL|FGNtIJ!s1}G+}AGMU3a9B`_MEoQU%jYlGS>a^R4#*-*L#D^vV|@fp#b~8<7n{;x<16X`&(3idweZB35teLiACP0jZk{H@14tMig14ybX;t-a11*8RY7^<+MPEf-v+{ocCt)*pDY=GBBlqgUf~jo=)T*?lAf!?-xrl{++8LLFs$Tk(}7|SLJL0LkYiKn4Rs*uy`prD(J_fGlqJPzMf#EjKza6ZWym~mKg|pVXii4+GI9rR(a1|YY2NxXo>1=rDG%dYAUF7&V>|&2r8YXanZ_%uvQ{pEG50S*{swb96zivTI99EB@_A!NMS<RF#E@dGgwi}?_Ze;'
        b';7cuDW;3`nH$Ltf3ek*kSrAwosPzx!+Jv%Vj-3ueW8Vuuo@#}2^TsR%5bwC=jZtXV_I5g!p3_V}Uvz*a71zxOSZt~p1j`)mz#2Ol!W4D@gC??pH3v8fT>x?<m70-eSwf=yO*zhhJxL}I!`%6nFLn1UpI$SHBwCu!5g3mwI8rml3mxr)uzryiU}Fx!aA_!66iBsBuWPfe9@ES+WcoW$5{abL;Sk~_Hy;Lw4DT-5;VzUu$^>%#b+b!VD<6m;xA$E2vC0(SYWkFB6Aj$W=RnY9(ed3zGXAlXHBwdAP5T+_rJ+38Y7-jVe-O<01A+vzg=T1x?@N3Z!(P)UofoQ44cgy;4Y)~^O@mii5s{YXcRU?oGLld`1{M3*MFj7E#{wY~+NY^+N&H?hM9U4<fFx8Cv^i|12S8`}O-?p+@R4wZO`>>@Qa~%I4o*^5Qd!!<%ZXR^j%c{(=b+1+ga;thU3iVvTrlN+TKU)|4ROw1xU3?5(+JI);q-QDPO1yuK45!&+*7*cuQ|q3_dSX*cDdBE{@TC=M+d-!crfIrWSA<R?qlV9j$C~GYx2mXBGq2xSyvZ$e%Oyu$K&NbAe%t|uq_$v(;WY|-dGxiAHzJKi5+j*1riuHs5dUk5_VaM7VbncX$PeeP2=7PH91fO#A9NxceEhi3G+27Y&RU$8U=U6pUSzNx<GR~y5R$d|AuMB`dwO}-yzE;|G2DI;gl!HGrG$Iw%MhJuD1(tE(n?Qv&pC44|(oJ{b?G)<g=~bWBy`@TT$(ss9#H-b3EK=cuvRlDCACr(N;rh7yagT^4=TWZY2-7mq3xMb9{fjFg6X}CSOPPILDrXN$TIcr`tH!3V7TZll1g`d<Pep5GpJH9}P+9(Q-s$3Gp$0<^cyASpYObp*xGxQyv+P`F>Cqbk6{KA*r`U>W*-!OKhu&wgB$&92@4AbO68)Px!RyaIlNdRv5N)K$_7Q2x<a-tBK2Vah`ZL+>YZ#g~zL7AhTW3VL9d#%q*h~F8S@3v6f(K'
        b'r#x=Pv+#THFRZ*|k^0rk#2zN*E~J3^potEV9o9;MCVv5fU}US<SG3`CA8Lt9y7QS@*;og<-v=x!GmhPYa+~{2s9SrGpLJ#<440FzqCfVdieFiC7+j93YJ@7>1k7nSC}f?e&qT7wtX&yRvx}q@>+0mcHxcpQzE&{@%pGFs@@vgI0Oa%615!B2jEkFGHky8c%Hw@~GR)i+p__G4wlHBJlAxfIq|6D5WMKvGgS~@HYG%@BX~ZN(^@q+rH+4f(OT^keZ9ESr@vMAq#DkYnuNm>X^HAp2^tat*KB<aTP@=2inDOFRtn9du4y%|i|HK@9MA~XB3vn0C+DVJYxgUOP=U;q{ptERhvDQcU;0am|P&eAsyvjM+@tmG~l@;Y3FM0N1VFZFfeP8Z=8Yz?rIO<C7!u8Q;o++}#r}<||s5mQUVH)frOrDLXv-ouVnsK9*^-Y5s0>9Pk{YWP<r0UM*(xWg+Zd`{Dy{#fmX;Knpuy#O|ANRHK9jziZBlO-CB)8YrOK}a3TpUuAtEm2^b>92G0l7=DfdvYC=S-GeckzfZpa7uRM=<2)xSVwKfy!nXZLKg|pS{C*lCyqYQ6X+5Yd<Db{(=~ZJfu#NrupU2t1bzcrLLN`V&fo*_>L@wt-|UQ@zx@X);N(eIXXA#ks#12_xaMoGFoBp^jP?NhoLCVn0UOigahHo)tM_?Oqzyobl$RRv}<VDpRQngP%;Ly=fNLqv#b*{Z^ce)^-s}*fK(HSE6$aC*1^Yt|6F)9O&pDkY|TYjj|A16=+iFHyY+)}9UsYT)pMK4eb(yn%T3DgZm4|>-;A0e$t{W>%j`O-#uDRkN3a))apJgqZ%*~8vEezv-Isy^Eq2Exf$gQeZwVLClOqnAi5w|$0R0dn`Jk*OZXZ-th{2QDl#g-A1Pt_S7o<w#Bj=<UXljV=+tIbXGmJ2^M<9}+E@UY<$LXn(3!ros6Xs|V?0u~0KrApc2$rs1_L0QBPu&alox?i9&Vu^-@(vvo#{~gOXf~2d'
        b'gV0vDt!Vo_wVc=Y8xPJIe~<_Y;a!>+yf((?N2zE%OoOP>cR+7NUf1oy2^?*`w<}7jA?}+YOE&XSVjaA)9bG>b)a)8bl?%`T&$d^iW>r8Kh^fHT<StB8OH?o(n2qoy_aQj<{^b_iuT;)8IG}{BTcngmX2M`sXMTp*qH4|#@ykU+fW)J`l~QB@J0*GZ_s-@*K9HAsjaA7)vMM6d&oqBUFU{Q#y>jD~0iC#HwMb_+6JZ2$J*22R_$cnVZTwDFgSN2wW@>tr9#*qBBNOSv7qHEJIZqS<Eq;tU7iW;9sPF>Wp4>Y&i~gc-VM_E&&BwT|Ye7oSi(5w!>`QCTP=F5fpRJt%>(ZW?(!)RL38|ACPl59t@XPi5?WkDvPNC3wP3$B?8OS8DDqFGO$;K%syt6h1fk=w+MV4RzT*cd0Wf;7*Oye?UOF{laFf?Q!CBPd(#AOm79*JF+L|J4EttsNos{hSUM#C!z?^yb?0TBDZYBjqflk~j6H6g4XH)G6`>ZgY$RF-fvgJL}Oaw!8HRkB=U+lM2|=XJp|92R?<VGUkl`W{yc;0F5eyF!jLGA2Z(3NFBNy-MmqomEpxw2S&DNp(%*-U(m`;4#xf4}$KPSi2^bcYT37rdd0Fn-$t378aV2`v5UVExL6<<<%6|P*eQ+D=N<K_ymbH)y~|`N&QisI0_Et-{DzjD)Q-28~EW?rX!CvlnSCOO{*_Y{vf=ymzR!6NcJGW11?F8FdQ22upo>?L7}IrfwH>8)I#Oaeb#W$0=ua;<H}<6)lhFPMdpEc-PVAgaY_!}IB>UXZU9?`Q2<FPv;24yX^^kP4A0N?g!TgDTPX!JCTHdr1JgK=86$M3b;Hz-9N~<A07ky%{X6YVk+DK#V-h7;NE$I!%%pdzH-j;2WNohj;U`G>K%O!elf5OFz&n+DFRiy>KsxNPXJ_oKT@t;rMip9AjuHP?p>`$5gLB!v<IBeM-d)=#M%y#dq!SU{F)X;#s<!b-f{tIMhLA7~d&k;&eQp*3'
        b'A4`FR%SN7X%%jkrATsck;<LOV6sbf+t70QYO8g@i`@^GCP<9&&UM~qM(bBD6&9&@2XDG_ur94E3Fj`Lk3`t0UxpY$;jzm}uHu-rNqk7;YIr3Al0+P|{ZHWx=#Fu@v4wOCBS=^Xx+xe_yCp^DR*St02TghLx!|p>)QSrnF4kuq0Mc>eXA{$ClMrco5OJ_5jd!1Ti(*#Nkc=iMl3NQiq^V(&iLcatJRJf<l2jrEmb5+#0MVI-$f-8rxkj^{fqQN2pdL{A~Rj2c_=;tS<e5$lH0}Fr-WPnHvjUK?#aTN%Y)jpLdn3t1(3so?CN<U#7K)8O(f5!t)TwN3r37Kl+dM!+c>V>Reh7OQ@9%ST}MC!)vogmGGl@3=9d#-Kvm!QJrnv9Rz9}91x*D6|V%Peda(hp$mN!|A1K67V!dOW;E#0<9!z7uyz9d!)7LO)+-F6wmCw0tjs+I7PSB26L@$#<#9PX3hk)C8eu+j8iQ0Ob|7E(2=E8;?o)XwAeV=ez>}=QkD*ME-1u-EnGzoqsamw);r19X7)ABW_O+kcT_b@32dSf_wjhI5dc{_xJIp_(QEU@Gp0a1eJFxof1tSKqa>Ax?RBElI+Kb^y#G^KeE})HD%3T0^zEfnp~FeQ(O7K<BPZ~_xv`Ihw!9!k#R9O{#PJ$7?-4hu+nFCFH!%}#M7Dh1wqjSo2FqBn4#3@#l*=x#w9CW_JT)hnpCYmqOgzfh#)zDZ!qR$>0b>cdW8GAO00c7-fyzruXGB}C|);2<`^@B5ih6=xcp586Ax_yz8s5uB6uST=pvM1+9BC<Hh(0fmZUv{hmQ)sdEQ8V*DJ&0ZaN0-kROJjd_<%LBSNdw(R${mH=YS@aogr>1&m=pUv{k`rxr9_Gj^Kz#I%;ezc8MG6EBwj`iBtiGspeM^PwJwTvC^c^(SQiuyo=@7&K+wFMqA%OE~j@r_QNmwaQh&h|}HDdLN=`A6~1$ca!NLry4yxfkc{A6*%%PT~h<Tb=p)!u`GoMDasav'
        b'({=^+gK1oq5?vzh?h#qHRBN(Svm>e^ke<HMy7(j~JI%xl@>1qQTU>m59aW4R`_?i{Rqt{pe=keT$85SZu>71QLgpJ1982{VpSB2M;CxL47c%0pLDZ)UQ+W(g2X@L}?#wH^=1uKuiMtu&iGc8PpwaIp00>jwv=nA}PRiQ2_|M2#Om2}}81(?CHlQokG$SYJ_J=bHv6K7F&(%MXN2cz1(rV!z_6ok3SS=U}yBlTiysxHQ%};0eFe$%El`^WJD#_)8-8M6sMs<9pW$ORi5h_q-I|Flvc2I$E(}E10fqr0JwI>5`fGw-lRekv|Hy671y{H<GMoNO%d+~PTk_qS#wM)7KJWv|GNkjcma<}=Ho?*#$RSp&>LMsJ)_&0eHKDi#uL=_@*V+fF_E~ef*Y7Bo$g6aSt3a<w4Wec)-)ua@s5M52MC`a*K@iusF&F$6wY3s;0%7)*36sgKr)h456_sYQGR()6EVCt$tI&3v=hsz$jK7BI57}+o{?C7xMJWGVZHKyU^h}&G|>W<%k<m1FeN7TIHn{9#V>L3hPd)stK9_+qmeGvZ!bDsmIzA-gvkgg0I@D8PB@=RAWO#CKgG$tJr$F-QVMpaZ(GS}(P8Wce@ZuA(2fB;<AomxCiG2e54*+(r-3k4Z)#Q#BHEa&4Y5n~RP2ba;RW#=G-&fniVt3vm4HU~~2nnfj$a7^RCQ_D*$R>NYnV8Y@^3Vn4P0c4>ZtYyQgj#%K-tWmh6*;bS?-0KF1UP;*O;Ev3{WP|uXfa+f5(FT&p%n>KaMtu`RlX&8fJPdzquw7JmQFs+dmu1f_PDGjy6px+5cq1A{jh|P62d13A&;T1ddVpIfHAnSy+FOYJ#+#$u@49Su^#VyXaIQ-e?TKFN#U^&h8Gzou@Tco7&&zq3U@MjqI)NpjnfcL7z?w3kA8j!GG=np#GMD$A1G}pa#gI_B$&3qX!8b?0#CeC-X_f3>DB>?|=&^bE2@ZnirFa?x9M7xQNDHbxm;;9TVCh3C(%(+T'
        b'lG^oS(Xi<)K=ps0$NwCT|22W%k#_qu{W7R6V_}{9&`;JOlHR!pnJBvq^^uuToc4i(UA&09&0wZN)Os1x_*(7k;N*W9ifqA*^Pz7LjuZIqQ|D7`O&xYjR~}5x7m7?Q+O}_b#Qs*33kL!&wtl;6-eq9z>l;w<rEDgg=hTEnd*rFmU%7jxMq79np$*sPPrA3x4HA-!jjoPbKWoazKubXM4CeCTD|{_2D%%lj<v4u`x_tQZq2{Zm^*QQ9Q_}iy3?EAtOu6q2`IDoFroMAqMxCbCNS)m%@oJny8;Z5n{q*(<5;)fi;@$u>mn&>_EU%J0!W^A$rGT9eW~2rG8-+yh?OUTdd~6TFhpej%`z#?Q(qe-aQY%IB=5>+Jnl4Ef!@!;{D89giNm{y*q2%Rpgg?Trz5gyd<m|K``NmhCkT-SKt^6Lf>yD=~eIM@ov{no6*w(p60)w4LwZJpO1_h!>UCApId({iIvLZGsgKSSdg)YR*J{<c0EM{BmBr1%{|NUTGF2SpkYQM7SHJ(uGAfVM}i82K1+a{ro%L~A%BTSt)QKV)V5m#Tp8)9Cw@$o!RUqq?DK}j8qozeMag0g8nlC2d3!~PEVHQbqXeNUl5pb#mLN_4zz75B$@>jxUS2Ni>SrP{jo%>i}4w0A$wM{ZQ@BAQAm?!_%Yt>rYEc~ww}prAF3)1d(6jnfq?2ohG08(yQjcg5$j;=0s@NZYXhwynFVwts^DmckTDK03d%PdyT=UC68-j2@|a)!UA1c7b6fS6nFz>YM6vfQNg7)|IylM@Qjhz%H{0zq82@kQfG>!hxzi8axs9;DMSbXP1hC?2a9(E136$O=3yJnwGFC@R~w$r=h)J<-MOPay=e**d4OWF0p#C#r$am)>L5qlQ^lh7h?B(epenG;xxTEq;*IXs*uYzc5-=EJ-?{Z_Wek?lcSPn{}ZAsOE^}=Zy4CAc!QI-aKP;UfKq4c>+Oto1YJkbIVg$3`el1wj$Uz$mIPH){@Z8tvvzG~zAsyX'
        b'O!mWiBEruMQsl>#D4)h(lA&dc3+i;3nV0nf_rOyMod_+fkl4JoSqRE{suej<hOMqCFmU(f^D52!sCAoyROoZ?vN&>09Z!maO~*CsHxVVoMnp3;dkQx{m+qiL{+R}f?$@sn5hmnGAR#ljDeQ?<9%<Z}*mN0Xj!hcTE@yyFSoRtHZCc~Deu3q_#hJypcT8(gZImFlPB={V!3RPsuoz<RW~*USy}W>i3TQGqT>$VkD)jOL4_*Rjdj)6DJ@t&!Hcg@L4|Y7-P;96TV){iW<Y#=Ij4iGg#ql^>tvE?tjt(0wU0OBCZw`Ka+Kal-v2iVDBfLs&$S$;WzEc~tNCPoEZD9{T2UFo&+Lu&<B<MIbcdZI5C{CZWDCi9CFMzuEpi{=|f=_%KK@0@@#8XP_$3lu$BrU-;DQ6v}@Bb~9xN7Vu4g6(*WRpXh_|{q$_N*$k_(=-7cUGw)Umk3-0}Yp!NK@)ApGZC_?Pt;GYbZKlRM2NcKIYPh1S*LE7N-gLU{J4=F>j8zotV8>tRA6HhyG8Z1;M;-F?k0pPDz4^ucpx0A0rL!M*o^A*>Gp~Ahx)Qs#dd-2GELroukgARsVu8o)96Gn-vS8_@W`4Gk_a(9f(%>q*L24p(f<AD>?r5?F9z}q3D15{U>h)Ig2ll_{?lc!#9-Y2V|}3{>qXxYnh}YkV$*RK1o2a^_$#A1B)>CUpvj`lFIV^O8**$+H+Ofb^88<*~leJe~pjsZwW#$;FtWp1L+j8Qt7tBqJ>fR#xVBmua`sDm5Q@<B^&2UhczeznW(q=^oH*~73o0Wmb&RY%=n<+XGYYUdZ}PYR*F`ai?MJc@R9q~5TtF-9No9!3hq?iy4@>>xYkY`Asr}V)2+f^rSq0%PBHH_F|Qjvo@-?TVdHsP;aIyuZx>w-p*7Vi%4(YedciycnRXw40rn-`m02vxB`t&#a@_G2DW#hd3R3BVSL^tKu-(@4c$A3qn2)X<p$zVT*HXO%H*FZM)LU)?B?425j02+j4lWIu'
        b'5w6Kplb8dv!LA)dX(++Krl~$$Pdb^1VenjI8yd`=q56ACw0qms?S>WKQH@Hmn_!iU_F$?yPutuAE>oEltC7u#38(>Msw{hEgfu|>6V)1{yP9V<i3)bDi}#B&%an{>B+E-28(F!}XGDWZ8{pOpnphTshpNqwcZBSyUfBq0l@c*lIns#*#qsN2Q=t~P?p8?eun=<CIZ=r12PblSvjhE(+rqg^)&0LxUT6#Lf@Yr~;)6InQ%h^b>?PC2gJ7?Oo;69)1?IIXYKJeIi{7w3!7ve%{d4s6EpxHw<|{)z<aKkfs&W-T(D?d;nzYmH$atjfI{2nHmM<j9Cj0gpE&c18G~UmFearswYyR~QFyxS4wF(?0o|u=hB{wkSQwwLCN*l<h48n`MNz@Z7z)5DRKZ8&F@&P_Lg&2Ubx{Lbzee%m((H@U?>T$PmgDx7hsG)D7=M*~*_m2jnfa6I6Y?k|^Z)z>rTR$)A?&QI=ZmVJH((4?Ae;#+7s&&DVi#TtQt+{KexpqKq8z43802n0*nso;tg3P0oE4(NPp~)el+-Z)M6@7xBv(=kv_E0KLfI=Vd6TC<%C)NZC2XHg!jBeV>+>nxVgiVziXZKv2+ma@nUim9DEj~hMpuf5#YGYFDcVTHL&a)PC<UVe8)dhY;hhO^qbi=jH1fVo64KmHSWRftEP9u>;gE`aqdl&r)TZKU-qGW&|8>Wvz5iSdaIcOG&P0QoPP~aV*K)(X2G!RK!;hDXei+vCHCpcYt8G74qMcie4ItR872rKD3RSu^{E-cA(k(h<=^h`rcP?NZ9STA%|ZMzPZ*et&Tz5~K*BS$<dbxn#zPbo?Kh*=5@6L3p6cv}>$2V%1!iBr!Hz^9yhB`^TVhQt?QpXg`Z%`n=E6nv|Vn;W2%BFV~#p;%qHiD<!Axela<q^^3qKQD-B@pCYo=)#)`__JydnMyL4QP`wY3jJecZNAJyk?s<~_LXoH^6iApWhGbv)e)p)r5SgjYi#jnR*nQgCTC_B0V~gp'
        b'&3o*mjwAw2LA057#jtoP><wCFpH`9_c3KAAM=9jZDc%@Svt}Gd*rhAwQQH3S!%XvNjdFH|(BOqeI;BiU&($oa#n5btf`^x*&vUF5_5_c@Ny)CG@!KXdK-w8HfmHo|ymm`i0K<Qgw)bcrxBr?kPu0ND#P<q|qPDCnSrD~*?i)CxYkZx>rq5jfu?z>M2agu?2?4(GmXH~Q<2}x;qNq%|Rq{$x=r5Ya{w;uMCC<<xI+tp9l{MjbP?**>$8iyE0&BaKmKX$0J|SJL=+@z)L-A^SqiyFrofVvjKjd3ZjDRPWt>(gBplK1*cQT{(JnVJ$Pb%jjcm$k0jLg)KR3s`U@-bxc?PE6y!lq*)$AcINkto94r^3}v_6#cbjsSEfAcC1iZSX>-FY#33FPB>(mOiMO8bPJAh3r$FnC=s2n-}QDVy1w0`8@}tu$<oTr@MN)`8+i%uC+D5<opMyZ_^Pn5338CcC_tax12OQY61+W;g6xhV=mpU!38o(l@%6u63`?lB7K{TruL2&4P-@5*l2^N2-p107X*=1Wp5Ok0HRsGyF#m!Ir3xrDzDt+0F+LTcqYZHO)W<U>qZv-KNos2mi(15A*djg3O_DoWK0zK+H&DPdJEhKyybGKfB_w%tH@!>Y2fch_K}_2;%}g{`b@%5hzR8gvz^2k3u~htc{gdWr)`LZ>Vxeron^TV4q`mAY42AW&9T7JkR~*x3EgheF#0%N_^O=(HfrC|fC()?_x=_)E{0sda#c0G2=@NXSGyCmLM5_hRWzftlwN#m3@18%*B0I^7)uWK{@~R1)~N7K4)bgODg`r6H@!yR>)mFeQ*4}Lf>sx6rXtJIpywU50`^+7%@1tr5ruRR(fY-`mcV_@xz74dlM5z!-+cxJ`)=T)#s%S>l&o%CTvh1WP~r$0w3Vb%(#;R7fykvj0q|c2`(g#$betlN&80Mty88T_nJ1eY?@ihx`*f7H-N!d0L-9)I8CGlIBMvmOu?1gV^CSkVT~Ww^YA^d-b8MQc'
        b'M#5}xEX&eAJyDyXaW|`*8Ff4W{blJjylVr9PLZMasZ7sL0*dD?B?`o36RZBIfQ24+5xo=Pmp38gW)<1f6-z~D^Z#s2cgqhYHUpOS!v;fg;><h2FBmBCWT3r9j1b@ecm(!e2WDx*BWU@|$)Enz-tXNyYwMn=K(%clrmHcWEe7x&VH2+CD#^skjW~o>IB$vW&8`ae+W6$27UmLh_wvvHmp8|XkBzw`z7=j~<hp3OiKJOc_*By1rIKn&!Yp^EZdm!8YZM^yO{L3)&HkrawJO5N0|*f=$~?yL6@>&x3!byMq?lXiT?DKIo9TofNvasLOoVQ}cLi^~%MdH{szjJh6V=XW-70Hb<pwn<C`oWDXV+;<4I#!g?>PGk+uzK1?zq2+uAw}(_$~(s|A)y3qprsN!sZ7ua+}S*a7A!fGwUv5yh}NOrXD6f^ChHCR~JLv$4HW;+6*u)w%u}qzio9k+#Iq_RM)?YRzVV@n*m$khiZ;Iri^Sb0_-IfPstOyZN80i{a4XBqh3*-)GT8JJ!qF}cc8cySaaUrssb|u(rN95Q8vWSgI4P+u*Yw`1MtT@$V_dGYP^#6+2(L6anYIpgJp3dpUNIR5M;C4pmdEXNlv7FgB45j`EJvqLE)GBwGR6uW<k1*lh<b8wWGYb>SDFtr4kIULWo{PVA7MspS`eNxnRNlIE_)f_l)P{dkLpMjr!yP)C1&()AnY3nVxDV90Imx11fRdmi3amt3aW&VIql9Yw1O}+tkr%rt|;P$Rp%tZxlO;Wq=`l5O0K0XG&NAqHJ0$SM~=is57i3j-{YX@m?@Prg-C@OZd~O=PE!=>{U+-@tH^6XWiz^!wy>3!Wnu6XJevesXM`>nYW+w&$|<PkXL0zipCcBK_~EBVgA@`%#Wy$X>laas4A8G96+l6=H3V77zO9ik&{bsB95o>e5hEW?eR<iuCkJVSLpeqDwj#r_dVe-AEMOU@=i#j@o!c}2=*8UEg}ZFB@X{~K}*TLx(bf^uw$K2F#_FT'
        b'6X0rewCZ{9Q9sCrkBUw^ud@PRY;Jz(1FaA?BE2DCg+{%?+4Kq}EM>0pufb=j{7F`OEI@o;vFy@6#s*01P@DdcliDeOY#^bCvW#x?rYGbbWG{wr=f${hbpDbM1Duu&^>sTz7U(vSRaHd972_t`3FM5wH|>&r|Dq$C=Q~drz}&Y>Src(ZoUd=TG8^5_lkqXfa4-6@QfwRh&2`99Dnngj#52+uMGj7>7zV2_ob};+n)<7s5mo*#hbz`LPD08Dm0Nxex#@K;_(=1}VLr-JjG0$*94m-gjm*Hl4t9UF@wRTT5EJQ%^OtNfFq2Murqeoq*5$L2M2eVC>yd!E%e>?<!qofc6Sy#KJ;^}KOS|_HSL-GZL!ueFdX|fCggdH+^e<f~-)i)t(ZeO@!)G2Q3~S@~5rB?61?O2en|5NFTVs`j+*A&aEMUs%tA6`(4xp`Ah6d6@Nf#8Rt!Bs&0SgISeD~3-xbrB;=>Ci7nZ18ccRoM%I5X(exrU{Tz9mh4=*sSHj(&9JArMn)NypI$lz9><m@-sePsJ53zpSH#C#60ZFH4ql!mSh!;;MR-Dx#?LB1ETPJoT)_j>qORR3-h;#6@EkICOp}vBKUV8D(TBBcA((`e*%Q9Ru2RQ=C?<my=0VamsB=Hb)JmEf?xi$+u`op8`$S%@Q`#&if7dxbVWvf$P5iMV*Zz{pi9!45Yi@s-(5DkB6t{#f3w=7~WtYyzAaxH#1CW33r2EyaW?we_i-LJdiZsQ;21ch{*dGG@B8q97IVPitGh(0;{t?Gv-X2+)w+Qs|bY$tWLX5pi*$J?Aj!z;&1?OTdtW4G<qRn^nDJEXMn*T#%t1Tq{@Ay+Z2pik*<B!hp*6eDbtjT$8|LY^FsR59dvnWR!Oh8B>KgoX-N^EI3oa49h{CiWMsHRx;rgbGE+h=rFz#FPG11ok7ULcx5MO8&Ycu3k0QTzNG(JHc~Xc{K!L+KHMl>5487dF<)t4eV*RO5$xU3$K>EjK59Bd10Z^#Yg;p4|'
        b'^4Mtp)DkdM<0Ou)v?Hd2g|PTrPP${m&w}^z;OVu6cqNmva=yi};Hl^hE#3e+s!MAuG-k$(`mZCPfWI9)W$%p-rP05QRN$Aa%5hrv-~s$clkJ>~vN9tr8w{SYHp^*-8lf589!r1x?t0a@>+B0z9-(fy5O&U*MgC_%ra9R*ZbcZQd_iLEM(Kf7z$}t6J#E2hXNfBB$SD5htJyTL;IGfjT1v%y*GpSLzASvm0qsjS3LU;uT0Aiz^<JG+I~R>XHMWTg-jV59)mUR?h#B)rg$MxsWG4v0(V`<qByWI-vF>(4Al%FoCPJYx%4+(LL;T`0?tdWjf{;-1RRIhir@9DfSp!y;%9=r*IGM`cTo(p~_%ob4D~A~sir<*poFeS<30KaIB(wu2dx|>Yp;=fp5qly0^Ln}`^>A2!v=>g<fDgFJ$Mj}O;_YV3@@5kjb>}{90O05~bx}Qr`cb^u=CIE5f*|0fTBGAVVNZ74YGBZM)Y>lA%>u)jVD@~hWswW6u3=P)I%U-c>hfpz(L#9nbREhUp1ah2lDUN%{Iw`Lyy&$tu~XjQ3o!ZW{d1<-6>sPQS}DiQLJncloqj0OG^4DOeZ`V#y_74}lV(Gi6pweb1&JX*GPY6O&n=q3+feb`4DI~l@{3KMFqc4}M8VE>jYKXHi-|oIpJ*Vc4c@2XxLOPU6CM%=O@aozS!vwE8d@QZDVbq4O(`)=>s0@1+#O7;Mn76x8W?a3o`+P@OfypX(sFf2k*9A=*cN)<G^q`@dW2Jl@G2@$iGYt0;c?r)YQ*i4yD*k_R^PX`6_)k@O-5|$^t^lN(zlc#3E4X(6sy5i{pgh_s^B*aNhPPJ&&NqTZVNYR=QJ&aAQJp$ZlJb$qzM?s<i*ZU)L}v6xc6i!Uu**fg7ty?8+=$xNgz|V$rX!&hRchVENJ-ys&3KtiBcT1aY1MszzlCBoJK<@@Ept{t%|ymtc0N$Rb|~Ex{V&o6qSIH!zO`R&3)Ct&REDwJQXQGvw(x6{4~UQysyuM'
        b'D5F)S!ERjYUq!MpiaWS)q26I;rPEx(LAFni1@2fGhUICw9zhy^T1*r8_)7t_3H?T_<z08M1u;vk3da_U?u{(Q{PLnwjJ*~RH{6sOTn)X>1&RvGDL{L8Gdrd&(qffO@UVV*JM_nhzczkY7lU<C6l`EF?59e`h(MeoM7B6Fw7{#e*{}zdgMd^2f5%08M86IYHyKuFtEd!e-&M&ZuAeGJY2QjAoRiE0X(8r1{$y%7g<<roNDGsaEj{!CU>s1e4!X_7c0!{r{V6BAP5MwpK4)9jO?#6^{jZa{fDJ9!P9Ia3aLss)#bZN!!5x{EPO(4K_t?-Si!e6`Ag4dtsoxs-EU_MuOgKQ{l~}LC;zhzNHx-)kHj6BnBlyWM0eBk@@msdmX>xD!w$N&15=L1InjzARqI<x&0z|Vxh(l|npOwug*8IIR0CjJ}&+~g{{gxkfk5{VMWQVrf2qKbuo?~n6TK{;y6E-g*$#<>-`6Ce^r;ZQwsPgzES2JtzXV&YyRS&qt#YWx&OSGXoeH-daovo+{d%xCg*?H4Y<hqgV8LKiquDlNF8#})FzPtr?{PZ-vETE?AC%vaewrHNI{2BlPQXlo2S>`9Fy?K6jz8<Fh3)mQI@e$S9V|tW{Eb!2T#sZUIxgE{zl^ptIT{n<MXX*r5@aRO?#&FnIZc#k?k2EhmdY2FYFPyYlvnOIbOL$>V&eWMPj%@-V)T1?cy3-X@9)oP=@1S~dD)HnF^T_de5d^YO@^_`IX6~@gxSF4PR|k&aE?Jhos5Df$<q%SKQ3-<ma6%Jlc=IeW(@2<9I$cgejaVaX$)`K{K?yPy$3YX%!NLb2VaH_7Z8{vnE~MCQ<3A!f6grF>?hAa8;1RDf$;ZuB%}p-y{tVA)1jme$*s-}|_wtur-`q`5v{3{a@CW3y42#Y*^`6U)S&LIf0;7!iTD6JaBUk7(^3fEl_3f-v={{yz5Ou#G4+EMAn!ufUtfxzQYq~~>8Ob#NO^P9{WaFi#ylkj+EeQt88XvP$'
        b'B0-q~eb(Xmbh&RIP0#U;f`Lw!XnoBxf=C^}gfkKQVHB|Rr0Ba9a3H92j1zS6$h0=V)QQ*nc&n6|eV>~4^*hgs(loXYEd~T_5B3je(se1XjRO%XaMY~IR8~wEp7<^Ok}2E}d4!fLC@`Cg6@up+e)(210!4E<wuMJJ`~9mH=-lTGy@1$fWRn&0Csn-ShbP71qJV?GXAA5suP`B@W|YvFu?bVnJv;)Y-F^t2{Wp+qWKi*FJrQsYS;lAJ-pfDhQ*R!y<!o6KUF!p(zZ+&Iz&TDW<)Z86!sENv)#KOnrd+gQ?#xfU{#;xpSfE5FNZ4Zn)fXp>7Nt_(`hDW5d=WP`WSA>Nr~O2;OSBut?Upb^#5<nL2|i7i7sKKSOSLBIpQjnlvUQ=v&E6mVC6kno26GYU(7~n}>ztK=_lCDwb0Xl((`agk8np(e_Y2d&ofO_B@Pv;TkxZ7sA3)9*=ByM*%@)7wf6lQJG=>vNgk0Yj7IIK)IgWLqeyq>GC%kCGDXlx?Tvpld6=lntX!DaV)3_z-L+YyW&KuI6DJW%7c*y6Y4>2-n-0Mn*(jUCF&^1j0cP+dOA5l)2O=C(WA7>JiafPU*{LU}ehKo@3BSO`gA-;^AG720~`l8uj2%vwJt62zom2T|H?n_wq)zUhn+yEx~QR5>magBdG=qw1EKCZppH$#4B>TZTa9}a><L$d^O{Z1t4D9tW)(k2`wz-<$<7E(%_-SL(HR045={OiOcGPv*jh06uqyBo4q8A9dk%bb`AJ!p*|Xg`_%4+15C0=3r+jP|-JHGJP-aoNaRPmzvg7}Oq@y}S8vRT5B*m}${;?mG~(Z@X|aF<o8<1DH&;?8*aIIl1wHvh&MNP<hgo;dsIlbcQbqPSi#|Fj)@iVNy=9R-wU^Axg_#yvPkxCkk7}KvgaH{hL1jFcfq6hMR2us@Z_burTOVt@AFftVj%0Y;l-kdRM|S+SNSN-mmG)%kDh#fg-a(LHKUC1gW<Xqo}c^+5eqP#sS=mAfEP6'
        b'{!xJ?LX1%){dPjp;&Ai88&RJgVB*TZaO4}KaBkZ#e-|FKT_BOtE)pMNBp*BY_MEX@!GHgI943oZd5o&f7TsOCpW_xZVVENWusq6{Co1S3Nv+g>M@_Sum@^@Iq=n@nvzCJb|LXP?HOS@#_?vwcRez`{%oM(Mgf$=CMf~Puxz~9u?rR5|=+xzO_VLz^V#FD!3r+abCvPf71l}0B6G_o_^Pp5&ok;fxI49r)WC?2_+gFFLi`~FanzWuU9=TBm`$Bh|fz-D*#je}efP;bh47)Mor=!d}LHk1{p5Q7!dx?YuZ424vRYhIk0i{8DjV<l2;~W~Z8Nf02v3&s)|9;q}|8W+6Bq4f;3QM94zqq<F2Pej{SldOhrUDL{>YiMrQ2(Q}m*1bEB>UQRc6u(@i>U&_)&x}@_|p<pH}j-%<0zPAEvpT=57GXQdV=ia<t?P%(sr*feV{f6MeJ4tZX$q(=pEn3%Z=nxL5ROu5Gj7xn|$BaPy`KnPqNv=gfI}laUX1vJD0xDta5LI=0?N|2!zbC?8%Gb7&9{UB@^+wUJRTI)y>j_VD7VVWZ4gxuK+@}hi{w56#)lwT`;;}y|5RSiWK7zdU6T^40cOFWQyCJ*Sh0&b3cv(_`Sy9wz%4$`ek_ToDh_FCl%Me-);v@6Q~q$wqN4`FANqUm^HfMT0wXKcTapM2jx{B6s`7%7ugZ^PfGlu-SNxcYuK(mn5{G1Amf7sIG-_v>(OImL8~5deUnOLuC5qC^#uLPjkO}cZ<1PhA5Iv2o@*={9XGlo6qaJBRj+N|Ikh1<DeN^77Ak2_MK=VI1_rpdY~0ee6tVIgwl)#TXOYXf*YE4oX}(3uR1vAl&_+H42k=rz#5rpGF<Hn53@$Om>e|9q@(ouUOJx<lx%BG&upis2#)oMCcMO2vF_Ah$^#!&OyDobbvrJ?l6BKb?%@ooJhL2+gP?69(PSCsIItv{B$qC@`t_dhMIWF|93`z}m_on1jt?9K;zWD?#AvC|;3=N|#rN;5t'
        b'j9L++;pwuhAbrf_LPd_xMi9vZ<sv)}?a>J@P>D|gB~?fP%TRWGVfxPOzuF=s5GL^jnY2B8Je%)UMIYC0cYB(Aew}iILtm*XiQTX0X7c1Q14`VLnpy98>kt3`3{8GIshbDkJCPm*W2w8p=CkVJ#zHI=`6WWA;l?pW(4^5X-=9Ws9dyFYUFJSaR%w$xa%qIaBn#qQE%jWPRFks00`#((DFQ=W*ZiAy#%W=l_!ngx5ddB-A$O+dkDk%!zK#lEr+R=fgg|OI6kbhad*M-ub4`{FRu{ZCYqpPFs5!1{U8$S?4Lm8<&;OBl9bv|-pONNEflq!H10A*%)$gkPT=Pic^W9P^o(}!CKNn`gH|f+q)$NCyUuN7gMUPD^S5|qD8IVr;0R>sy2tiHQ4{AavL|Be|mF|Nei*@&yT$W7~`O5*PWvQ3Xjv|+$dGX)<+S)8#<MRZ?Ezs;OEZ={aa2b20ZC_oa$~}2BYX*^SicrBysjQS|9FaIWdigrEE{)cROfno=Cl792ijgTbCiZ`pdp3F>UZesDR{D3UlkK2H%YimXdnIP~o8K0cIvqVXBP%{DHp0Q?5G=<ps|TX0<K|5dU3kK?GH;WpkzX0{ctIThO~a?Lm#dccG4bCpay{4;ojW5RBV>$@L7IO)*a7jJcN*YEJ9x-PB$B&obxbHJlQjf`WdqB9TnFh=Bt1DNxeU4j)Lc)WEZYu3{qdR;l972uM(OhpM4HdUk#I=0StIe`*?pb=LTk~t*XPib^KVIDbyeXDEMYbP2>y%xvk5jN11#o$`v9IsEkEJfZbp>31DMlmZp@6uy)KQ}^FIGRLPr+-9sLW<k-X)m0Ba#Sn)^!UI7)Ip)#zr(eKz)2$zh;0(8)#-xIEMr`iEb;KvY}W=W>ddu*_zSun6B!8~tJJSsWI|nP7?&TQ6o{wLM2<LwS|FKmdC;KG|aIEW!x`*=u`?QMQVYK4J#WzfNTi(cl~SW3hhom}E~Z<{k}s=kSf_>|1x;cb%eb`!KRjuY5Jf'
        b'l|)ICU`XVFQ4-J$?Lig%gMc$JI4)I4M1|i4?M|n3E72BSWJzmWEr`6bDW*>orI}zsSma44+8pKBBGsD=0fu9`GZ{82F;Gzj*!sRvd|gU+D4ziK)>#-rRh3U*JcC#rd#Fj=&fB)?$$R|Lb3A)HX7E-FZZW~67y?VtxV_e7_mNY<{>MS^2(0n|k?;*~6w^>W8lu{s$O)#(ctQ>H<hLM_1)uB&3brU>e4`V-W*iy~3Amp`>UzB(k0po3e8!Z;M-jr_u3N^X@v@)W$w9*kZ_6f~r~E{B!d|!XA-%`3y;L{=!k>gBfqs)OBXXT#QHj~qS^`CCaBT3&#C+B}*xKj3qhzyJN85o;QVjf-FD4us-;nVTLy?MDH!ctCvK8<#@vQu_(&J8aE-`*Q3;hw?a4))s(|}Q=%9RG(!I=qSfUSE5OHVR*xGD-p<RR6tpLwy^3ES!^hike7=eX-;pw?f*c2cv_j-yr*J1_bu>KKhU{i)`fNlm4XPW>IwTPzG=*RS2>1$<$broO2)1cIDavS``I*6ff^4vOh{;~v^Rnh$#HUX~XQ$urZidmoSAsrv;%L7GH(ZhcL=gyO(F({o_9ijn2DkAXC7@slD~R(~diM78Tt)a-1mDvh-CHq6n#z^Mle!kX_xr!QVJ&?KX#twr8UGq@9!jDbeOG6VAu#<q`DRZwd}2uRtY-H>Uh#i1n0#S6=F1%9OYSElaE<6;%?33(R}6|oO)@YZ<S8_@AL*x5PoS>UnNq8?>RiW4ju8`kW*VdXa}S(Jin=_u$&gsFw>u7k>@y&QdGcP1XUF~`WAYl=ndZsTJ7VP5-n6v(km`5JMz>L(WOvNt}@dM8SSnnJajrGOa|<GkpWErUAV{#2q#aj0v~YdTX)&RI-n5KFc4l6e=QULXtWncu3jAf9u9;2X%WRV+ckWE+dgf(N05*HG&zxJKu>613oGG>p`nAxV%<o`PMvCs*s}S~XxcBRl3X$BjY22ck5tMwbABXrq_1wFyttF|eWCFp>Hm'
        b'3`O}~>R*YgZP~CndBYDs8?SN2G}o+@|0Q<IO(Mmvr?-6jDh{WRmap=VzJGvV2U{KL3&XVPXf~TX2g2-Sr@+JD&3(d;R$ft8{nJ|tRc7V$Y61F5lXkDQ%E}yBBdt=f@I^ST3XR8*UWc5;Zv-8?q5WYGy&%=9^Lyx|=Ax-~ee<rc@93xXM0OEuij3JYUV@V>;DC0d|3>3AFP2n3=(wfId{hOr!{qxr)!Vi~{iPIJ&(Qg+nHdwh^=8^jja*G}&c!x=Zj|Hp;(nDM`99E(@Cg-tD?&0G!+N9GL%d2zWZ;H)+JxC}I#0a{bfUsXD4t$u7ktU(--8V+6ViHi81~@jZ9{~&ms4W*aeo_~ugHTX-Mv^D!Q&}EO!?hx_cK$puBNNfMJxR<OwtR|wi`k_n<KH0a+e`pG$8lT!cnMlngZ#7bycn@iD8?%v9#WYp7-_<n@<2C26<X_Q)MNx(W~Ci@n!+qqD=r7#yM`#OaWOkl&J=L>QPoepDAbDGdbe^R;CLHYX&y{W=CqcjJU_tAXX0-Hd{<Dfu_gu!4QOXCD(CgySO2A>h(I%7vh$d2zpab5*^eP06C8Z*6YSb&$#`m%eKgH8y#5D@eGg6H}H1gr*1%bvlPC(XYt>Ob+j)VZ+uQkP)vHKbi_!at7D_MEkS+xD@EE`(wKq`PbWsTeE(s{^hLp<23;vx{DKb>>y>39U1<7>tO<xqJ|TKQtfodMHLOtrF>(?u??lg1?Fu_{e&xUlW32FdQRgrY5)l@Q1zQr@aE-&KuaM%n9-#*^@DN|a6wUA^RAQ&I-q??3EMX}7Op@S^TF)t1IpBRg(Pp^k)O=w6sg&gN4l;d{W8tl-@y2+9;;|iimw?aFQx@QPjP+t{cuK(hL6yYU`;o@?r5{wsAdmbsYXaE^+MJIL!WqO6dkyFEAjdOmb<2WIYk830MY7bU^q(Clb5A4hrq}*y+oXtjGF#eXwrt(=SyAgn7LS?3hV6u$QCnrSjFHutkl-pUfvJ81N%Gl;t;<SZ'
        b'pM3lr&+DqZWRB$M*B+t|9EWM}JP9`3o+@<A*opVspVAJ_yic%W!q+_S?DcBJyGu571*16A#K0sNOh01YoN{s1%}-MA7@zS#qf`52nw07DKR@jne7%dax85EOy(7`0Z5r{?VRHFgcF@7@oRa5@Twc!MbP~%(jS<6Y#fqJ#1lBo3SDK59QmidHb!w_Kgp3Tg&|pq|{-h(>zvp4Jw{N$Axg;|(u;xOk%7HUm0goKhyR+Fh>*hH&rvSX&jC&IGMOF=yraYhScWrPZ|1GGBbv#?o;mq4Ag~38*tg2WB@2rL{rs=h*p^ybH9$<gs%?OIVP8oEs*48hXFunIHTs)~3VwItZmN?31T=V(OuG<`cYuu&rV(-O)n8nDhRFYeVQJT#8mHiNYRxDEufh1F^L_J0-Tip)>a$BP^kf%bj5nv{XQm-GlQPh#@j<vlt;Z66~5z_#E?|e*u%eym7Z4d>CM5{8a*|b@b6!}jush@PI!n1nRLV{&nwM_toj)EC-+w+2-Z{{;Tn64BRK|U{C9I0h^721{b*_+c0!Lt;BJ0Q-jiGT0HHqU2t?z1U^I?K|h4w1pKYo{UY`qW>|r=7SV?y|KMqE@ObZqGIoF(Eg0BJvC((%v1J8WkXL0C!OD_PNARU5F+r_Ub0fQ}0>nUaK}r)?T6}EU)tdYWNZ@$S_*A9PcQE`pl~MQVM9bTM^N7dr-Bt){*iLFzYceIzSyv#83?<4UWA44WV<k0RP0fwMA+Eh2m5sv~k>joSh=vmaCI|+^iRMZ7)`btb|;#`sC|9$kyub-m%I4r?jzU1VsS1SM+gva7`4BV@lXn97A#Tprd2vAo3hFN#-wn#)!GXw0e7Z7T#~Y^;j1VR}D3@MH%E@4x)nRE#fAfeUUG`ybkj0XrGf1E<fPugE;W6J_?r@Jaw3kAzV&}DoGLT0<NM-&K~T4zTc~Jiifk|`r=9!Cq@vr3{hMv;`<dR@4la@jaQ&!{WG#oQd$<{e+R&)Rd<!gx^;#xtC``6M1Mu)'
        b'd(RZ^!K$cyA_W8JMNvdkF3MKC(MTCXRFqMm4GF*HA83zj?Wv0*uDSF%%_(`(8z>^!NzOP|D{*zu=}wwV7aIY#6Qt<rbrKxuTb3Xjqb0>8=7v359DJs}VY(^BX38V{3hY7}m~Yi~m*-wSZ(J`0)XCmIG%Hq8GJj-nYJgUQ7-G@UuSs<`@S^N?S};JeR}ObVW4p1)42Mbeb}w*;#Rrn2eZb*zBw?S|Alm@!+ATr60f$ucqCmbMg3h6iyp9guh|S<___(0g*H_Fi!g+kMR0Ell?O7{P5i>&>gj|pE^G(6-;x9(E$AE+jk^=M;%-G^HyhN};gQB+kvR*SaXG!GM&HZ9JZ{{PsHc4x`z)_OoamMv6dp|V0F}))d&p1)iCj5NgH>AUXs@dw`oB}=*7@Uyoy&N)T5*SmFA%5^S<6P?{{(<h$QCia2s5rn%F9MN|FNzDT{m~!!6?mDdM^x(f9IAde+YEe-d83<6+s|NwdM$oZaB|TOV(PVu&KzJOrm!!fPg8|-o%IJp;df$|Z^kqSiRw^@0~DD&?2>kt2&IS1U_-t->Sy4sFD+7Ad)c!$8jPUi=4$+NvLE~cX`6m+2uQmpu}m>_9^wt}0T$_|_;w-)wM=J%)WbgcGn_bp*SZ=_5Jo;#{U!~$02|Gr#@A<13U`kfD`tCRe8EzmKh>PtKf544cvH9Hr#QuKbhMk20Z|pQIdx}8ukAFzI-QjogpP~2|G+!^>p(V<KDCA#p?U(ND91gDl%c5U(!dlPPjocy4u3dU+wv?v;rUZ?>B0{!{d=`aqkI@90)fTD&kS_~`P!^(_Ov=k;vRO1m)c&qTG?ckS#+_>>GW%DZ1*)9l9>5q)&FhJqS{WWO-u4}H~Hq-L<!kIu?_hvv4xmA?Xe={GdbgA^b@i=E6dlh@($dpJ%^D<d31E*8ECEJ#2iHWm&Y3VQ8}mwS;$gj(=%2`b_Gwz<pK-z8Z=ll3ps)zG6D^yMK?c0;4M{VvxASycLSwl#mn*hZN71sDdlbv'
        b')xOMaM2N?*jdmsFOE(tBm>6<&);k|mI%@k7J7+8hX{pwEm}HG@+C*=BmYO;(_u{+?N~H!6xTb)4+Q+YHx{)piTo#q2)oMkDi!P4N8AYW?l!VbazM^*$a|ERei>%mT$T8~Jc$PU5AjGNtcT1|={CNY?Ea|KnOFK9>L6xBwDlYGSnNryG7!E@IxP&*g__Ai^+@m!i+>fk5HfUK_D$2dNEN|!C=PVR^IWZV$D<!RhCrjtoSuRzlX-5TnvdO~LITud3Yhx94F++S71=ecknAk_3J5%x90tfgr&IC0MC~-g%U?Q_FzT_(?b`ym$2X^jdMw9IL%wi}#<I4Mqh6#h3z)vAvEd`!v(7y%E;J*t@qqgw3*Rj?ZQ|tb-?=GjopczOxgxzn@8Ob;Haz6nB;7@g>5$-_nT^Tk<9u|O~xgemMcXdYH<v^UYV{kbqM-4L^HO}QD51~;$4YGY^^(KD^=YZt~?mjB@hxE!NG~fSt?>CqCla@D!;V^@yFDnWXP}6}_i#hh1{vAGQ{_!&e{@gmK^NU5TwTV4nrl|+`?il8A`5ej}TCG<oR%z}yA*X8%Na7mzpPh|KWRpE==0s>x+!Iz>9|!U=arKCHI4ud_y{O3~o12F3gy5(An8lRI3(o>x#-X?HAg%?CL)UJhtzbX937yS=TWEK^DDgzl>Rc~$_cm@E2Ca@rX4fj`CZy^Pty!~;Ro-j%K1=+5!|iLZt=W`gceOLJ1(%B4k>4USoVz6y6E<j@`ij+fIKNeR)G$#x5~<tIVWEFWU;K8Q=r=zAHzf>RjoVy2%gFU~grK4Yq^H&AX^LpKfAXdUGVZ$N8mNxB@>bgp29(jCI+;nIMzQ*4E*Dws&FyU`{?o_MGseoxOf`cY=0H~)W4;%k3;~2EHfuZ@z^>Po2^1uMQs#-sJwD@3h?vQ#=?j@?NO^*=QcxRl<q_~PU#L#=mx>bT6=AND^0it;n2p8!`hL~IIPZksj|?L@J^VUX%5I1Zv8RFFzkqeB2U#^j6r$zO'
        b'77C8LWUn&z!FjuC(%-}?hSF=}tYusuDp49L%Fx<Dp)4x6xr&*z9z>OtYzq^v)9t>qxzTXr`!A;TX9{kC1;L|)0Da+i8s198`Fy0upCZx_HpMjmTmVV;DxXPdF^K2@i|TM?xz59vR3F?M&eZmps0Oe~6dsCagLPCE$s{6^qObG9=;7a4c(d0l^++r;DN1c9O5^UT8bJX!j>Z2Ey8DM<dGA<_Iw(Q%R^v-?piwW7+6P1bVY*l&fmr`wk2)OB2~mmuY+j?|o@z*YSw-@1!U1WxjGh(e18SmX-kF$OEF#DEtf;cf{f$5-TW`w5q*UbREhybSXi8`m6e1cbqjcNx@vn?LSJ0Nh86Dm|qYUE#iW4#zh;x|sd(%_$(#Urv8^M~CFcHP9C>3s_EJ_ieN-g$BKbpl>N3XYIlva)(W})0R4`OrMAiqcJG(@!ny&i~tTdiwUg&+wzT;K>cJ|6Ln%j%@ytEs@&8UD0v`5DC0$X$DWw*>YAepqpWOIAfCw&!%0B9$?ew9C@C%Ifs5J`%&MMoZQTeyKc?w}N^bHKe(%P6yd6nKnhN*vt*kg90wXiaXOBdbJWBX19kl?8abCv26iYni^bk)s4A<Ui6D;N7DDg&+}I1Bwz>5FwURBDbY0l)vt=QLapK)$p3|S&8PrRsmcs6%jjM|a;u=TGikmzlL}j&5O|qB9-2bGvK2Dpeuna1QdLL_n%*jA(>-UK=xNPBoLpjPTP<GNpiM<$q?hJdgX&0!?RP!|E+u-?q~<bB<*=C#rs}%%o^~rHllhp&H<-gdpTxj;#9(OBjmU$$v%TVkG$v$y{k@e|MNt_!Jr=ApT~b)fVI;9}JE;K4(BV?OFd*|fV$yH{_T1d}!Xg0I7L>HSxQmWfWFv8w&Mv*<?S5u<-r&X9Zr5<Oo&<X#?pE)}SuqmXkB{VckPlLG2q6?#GApPZlyfIMHvpM#Z4N=<BTC}6C<i>M*!KZXK?;JAX<5ozPw|ht_N*2?P>}FD-=R0vBHO!`^mfv_'
        b'J(vDg47{>=Kzsy1bAqpxQo3Zdj`g@`GkT@achAjd78O#cNn$cTS`xO$i>~#O>2cexP;%s#&jkyDJxm9bmkQA^XIh=}k`zkh_t-cz6m{|=YliQC)937`#7b>PLe=DEnApp+Oe}Pz;3TwAJu-lp1$^({Iu%7;_+Ln&M8^kQom~Ge5!m|_F6T$fyp>Q^8(7agHpK$Jn4i~(KpHdIADWI)IBJ6Mwf$<P`971OEsz!0@S8VTrg&hb)bdP5<}@E_l`wJE^-x{PM;}08JN}&|nEW#6pSAAojseOf_40#k2_)(ap@`c6$8bM6?p2H7M_+r<rr1%9vHt&txO~KN?CrrAbQcynZ1UTO>4TwO+FC%SZ1zGm96vKAM`rID6Xdw5PRzOTUOxsWe~87KgS-d5rubh98&v)aBrt`%#!rJ^{=r$Y56ach1kt$d(lJ5!r08m38oHb0Ig6P1lx+?7ET0&Gb|V75h^3!9K_>&m`;P@$!Zrl{E`n*&0tT%g-8aVhT4~LvAJ^9a1TDlv1Ee0e07Rh=zA2}2kGdW3P$U}GGG^oLsL*aU%^r`2z_|XW-X~JOd1b0ql_9zTh+78>%N80=Rmx>7RtLi|Z%df<*ut`^m)H*MKK9Y$tM=30zB#sO&hhg*di&evC+(I4p0avle5kM9{?EFL33V$B$n>tweGQ^vfXo*Xb_S-aBuS8evI~55<boqC(9iBWp=~I56@2rzPIBOInQ5K<*Vz$B<56G#dC9W0HX8QiFt>T6P*8c2i*idwG0%S}i9)Go4&R*?&mOyvkr(rSG<F@x2;w=FWZAZ?kEBiRkb<cAz(;;lonW9@0ffqg2_@vi;)<TBlZV?f3Pa(twb!O0cuDC~x5rq`6`uG2WC8}EmaaS1l_~;KKK#(7<kR3kp<-SbMelV&7Be+LAO~2GT~^5K=<m@Yl92>Xh6xcedC-Op;LZC=O_Ye26*`9&N|uthE1!DxoG#AC%RiE5u8Y^yRFBlv+u>bIhfIqof8Mv(2EFoL1a{Jm'
        b'2oPGL^0NOAyji#>O2?_;ksDq7GrV7CoOP68oyKc*2M**@;&d`~Q+o#4ej~qD8pHO@E~0S<_nP)}>7QZQC@(z_Ua%gu)R^L<jJ^3`%iNNBj_(Y2aWCdE*d+9s%qBcG6HL)SUp#G5zhKtT{yQ*ZSq?cU!&6eVa=7t9C`kGIRLX@B`hi&={m>pvNeh3yV#KJI*q_cGSLTN`o0ojQWJz=4|GXz8F5GTZJs`V)Q41NlGs6ZN;lG-aY8a>2{&cosLho`Bpg=fS_Aa*lr*+9dVmI1F`Sw`4fcv{4p%X;^Y@(RNp%Sz$`N8um9|Y)1TLKCb68I%FzMuBDGcC9rWusk`M)?o$D|R=?P=o>|c*fOgo?+ib`yKLVFED&}XZJf7{YEiZ@DsZCGB19)t%wE7F7}7Rj=o7fOeAy!@2BshiOCnMxBbv7qJSft{)p_s$J6zjEFN#I)N&vl7kZeXAR@bJA2^k(|A}$6*nPU1$IQ%UeMe$55s4Wwh-Sc3!P5-ce~Qk(eC6G#UK`1}pj%Chp~^x?MxO}LY&(Psx0AY5B3=P^gf%#1-Ty`_?C!s*x@IhcEg{?kA-fj^eOCwi8WDJz<xfFkKnClvV@6NL=*U;4`n7UGz>a_+h##A-X8B~OlfB8kQIh9^!&b=gNl4GiD>yP<^|nPg1lnpPR&Q<-az2cZ!lgD`*o@>uqbj-?nC{+8s5oU=R*{7rPVh3}ol`|ipmKyAPh892c#%1)Q(llAl~^{&lXlrq7vXz7GTOiep-|7!ijlWWQ@WqlyZ@N=>*ihNF8v`$#75O6*)I#mh&6eKzKeIe>gpzzEf$ihM+3O04*mzvTf?1SJR8&fm?^NnA_9BspGoZY23H}2V?lpInFZu%%xZs>sqXZp@Y!wDjs`}O+8d?4DAYJ1Dk;Q2KzN|q&79A##>O5U>JQU6Yu-cjzI~jW9;PTau%8vYswlZmXBKV2MY%wHoa$p-@K~A~Dh4v#O?fKKQ+yffN6)5ZV8?!^;>iy6V?l<q7a2!B'
        b'jJ_zAs7P0E`d4m+-rQ<7SrFJVpAcRWGsOC-bl%(rSpBi@n%*ZRpMbV^jjcX^eAo``(%siuvrT@!fllDYt9RmH9TXAolR<A@%A=IE(__n-fVi2RJ9Qu)xe^$LMT02R9frX^bA%2Qb_pJg(6o682380vtHP0{1VV<m(j?<`*Z$aD$5X*5>y|IkqF*^|G=}K7WUr_i*>saCOj*L5n^K#{$#2igb#g(*l<+eK2PEIAqqhK}T}U^%%+9Sulb5KH?<OqRM{nq8Jiz@K<!d4*g{W~t=!zRq6M^}S<VnS=XFNY%9In*)1oldGmAL9D;o(#s)=IIH_%rS2PK?h)EGMoeq-Fex?BPwBybTJ1)jB|o%qg&}i|m)Eg)gQ^?3~m^H^LZ2x6LidPWauner4NN(qlH;oS#@Q0b!$SKXE%gzT7sBU4wyKNDx4`p?B_>BA87!{^fC9N1YbsB$CM4crC`1>Nm?j&t+If7OO)$&X1-2OX_YsDameDNS2Ji)1dN+4Mn`p-8j_yTr%X4bZ(<(RT}_1FIRNziqb2|abFl5`m0ND1W1e4(%?+0n1^#n(FO1=qO&b2LlZHGto@>qzS>e4P+^tIqtp_26=fp%HKpY2D*Tj2^0VM0Jo~d*8_><3ig@Dmdd+?p5x<HQ(^>DjTw7QaUphrlM^&&&&6G)*0pJd^p}#SjKf<4UUCYs-v~fHK`9|%KqF`u?Oj|fs4q8{^F{_=BeT8WWKI9(4eNMHnZ0!N`EiXSMU0#qP&)?`O8r1qqF5wS}Xrb@<xx=n*q*N`nEdEB;5wk^)0I0XXEkhsl7T?HO2YkvKHq%fZRD4!d2FX`#iCIo$BASxcHkYrqn*>L(j;WVGUD~~yYSWJWE~?qhS0K%F92te0xDtMKOV+Kq&ifhkh9p3;Dphm`t8U}^k1B+v7qb{Iww4QS1_D6wfQdaeQ4O2HIqytLtBT^EWq1HUTGFf?^rwL-3II0K;6y%rs33L+7+w1gNBCwfnz4fdkYEff`>-RL44<L`'
        b'!{Q@N*`CndqUl|L-S{QOcZ}9sR=vZp^@B><f}3k75+h+e0GLEww$@@?L+)8$faXxKhSwD<z6vi3pWUEe`LhdyXwMXTZsZsz<F%@bq>+NYL_(3LUaLZ|CoF)GON>0gQ);TTflmXh>LE+cF|BiCYRD9_cWo<k794glXWW9EIK2nbY`c<)=f>I`)rn;?&84KdB5vi%;=uvez%to5y<3#z+g?Nxc?L7z{`6jrM9bP+f7Azqzj^NXPTGguklAx!^poysB65ME!se5`8WdbWA9;&n0h!fO{xG3H^~2CL_=$V0lOWD=zXw;vi@F}FR*~p>8l;^OuRdJ`c~p*3Ujqu=JhsEe;w*ssJT$!5D*(#k;w`JQ$qaMMOu4eepa^GMv#?iqeZw!^6VX#dev247j;y)Qie@jgzONYzq+pkoriGB6io=y?BGgpi$r!&S$j=zYmCk@2>3@h2f8+E(F>jXU5Xj+}P^VY9Cns!qVuWhKxhnI+QldLkjzD;)u~>i$IQlTD#H%Kz8%vDwkG~JZ7UdE02}7v{yq2z*{_Xx&)bD>hgQPR*G@u}R-jH3`Pnu32E*q5nkIBp?&fQyEd=6-+`(A5Ma;HEj-s<z^G-HbBEwZ?#wOesxl?U9vAx|b*0CTKN^RtG8%5r`eFz%BcVu%o>j4%{b#)q0-4ASZI@!SfX&@6W;2mZ*Lg>IS4%3M_}-K~+~N|x`!E7edraEP`wlVCN4L-Nv;{(>a+kLGslrE7<FdC$?6@bS(gce|)8+r>@1LW5(hwjBrPWXC)Rc{KLU*%*LN;ryP^>#2rT3?OcE4<VE+M7AR4@Y481GhvGVl60o&GOQR~8tV$l9F5jyp0PkKfCY3+O_keJ!S>>csWDPxlp1$_NnrZmUl^V=q8g#%0Okz?3!Au`C1cu8<p^N!S8<o@+d|L4?W`Q4gR_(uU*vqoqtM=2lIe!f8ZIXhrd(bZz`OT>I6R|lt+dN6^vH=nFe~Z<YN!JCXq|)sB>GCy|2GRpDn!Br+gbtU'
        b'HBnEiAH4%rA8(*h_$;|9@PHi`W^W3k2DCU_odqZ>&Ftjkb8^N!;ONr~?8<TH>bmJjtq)I^AOGQ(1SbppEE1k7TOengw83_o?voj5xs|mCkf@CF_j=6b(KVW22`LmcG$-+r5VX}aG63)Bb;}XPd7eda_!6KOkQ^HZIXJb_ng@ekCQ|ip9AgNcxwTmJ%M<W{r5jnco+oHeZc=N&(R50(?$v=QxeQS8L`xS^Vf2Q%Uni#*mLxtyN5%|<?|BIW$m;Tu!^e|Uek62~(02d`0}be`_U~Yp(HrH=;XJWw(T>DVl$mSPwu6s?x>NV#M2A2fIfWj1u$+3TrXq4F45wA5ox<~Yk&8H1IdfGdJYTAnS>7}lx!8hd`OM3={nl2SER!kTKT@gwZ*eO-Ad5)hMdnh*0%Xw)dYcu6S11`*xPX-7uelY`ZV)0#@eolZ9Sm+3p>C-h5Zx+1DraO-yw5_rq4(w1j7^g}v1<t8=i6b3V_#dqL_=7%MR+RqfsIc&K)(t>-5DqZ4|2?%e$)g~KS34bPoxO6?5M?jR`lx5LaRe2$@LcUg1out+fQ@k-(RoZ)+<&gKd+w{LOnntf9j4RnmZcoj@E=9{YT3#7QA3&RGL(aj%R{0Q8Hs(i+yP8Tv=r-7-@6}&G3H@_oF2kSlYaN@#$%PgZ0|QFyX8S_^1#c7_P*2v>c&tGJEzg5+pl!MUToM^chQwInJbf^6Sv60LLxnUnKSHt;v;FS2A|t#N$9~`qKLZf+<H(DL>sz3(pn|%0vGbvY`ytO!<DuyGhL-e^5RGPs*w*1hD)3JqPC_SSkUGX;M{ypgPE+9u+$Nfbn3udS@-maVyI$<FF-4b4Q*ry<HR4L4+dtwpJocxK2i!7-KedffujR_qGrbiTB9(roe;%v)tu^c}<q0DFs}|(@drQla&E*29my+i;p(!31Sa!lrp_V1<Djhcajn<4LdIE%{<ON0~Xx0=TAmfadU5OrDFwM)z}vWH4doKpAEv#9IpePq5S5Oi#vT9'
        b'^X%JxneQ}Qr!uAToTa&z(*Cb7BLidJ*YkbIlrRLET@tc8)V4DWzr9TxNsiS398G?qxqp$u6xsQtRp^BZ?bj8qEGKxHA7Pd<L4Z_mQ*7m_53Ta<PE2hk`V2>Z0`l^_Hb0mPlT)Fzvm3&yre3D?Kq}v{FuWQpkM#&X!cH*{XDV{e0jUoS4mnMJV|89Kf`!y^Gcn<ZpUExjcG9vwR+nw`@2oI3)Mess93TS}IUvnPK+I03iFNLw&FmtU7Q}NfxQ>(w%xd-*HQ$px<W)a=g0kiom`4+2SRsM{Y4siXRmi!Z0AwB=lCu44@V3!7BDy4yD4vVKEhhAA3-}~DlI4i;EvixFjQ42!Fy^`lT70GFBjex0q}COX4)Y#JunslJ!ZdS;9a(jK^1AtS;MaO?r;!NvQ<a3BaHJ4w{sZTL4*PBRPf1EF8Lf1=W5NnO<S!kZHA4r|LA7W=AEhWo1*;rrM~zUH=^T}KB8(?W#RD;RdFqIa&z=l_IH?SR0P3(jT^1%zpfmC-|6W5!L$jo9_MVl@R`!>f(9d7Ij6z?3gfP$&l)OFW`z5KM68@LNn=MBGg_4~@T>lm%8YM)6bk?H!N%HZ_?!o=}2aCuN->RWOYxcvIdL1jOw;2PldWK^pRTarTkV!*IaEt%{3%1FH9xpBBlLD*1;ChK}P*Hs{O#Fz`1VsQO!wOGXH3xt5X6P>n+-)ld(-gtL^df7lrYir}xLQfkr{i15XP7vt5jt?bA&Nq6`M&Q##f9{7$zs+SYZgX%1JbD%%|m|yDIYW6hrCAQ<`Q=a*EEmCAZD(>yr%;cVT&_tVKBCY``2;^VQ2ZKm@`ARrk^^2e4K+^GFZcTEPJ5;T!m3d@zhq{J7EEmIu@H+t^99V%Y+iS&{?Yx$?Bab7`C1Mq4t<n*^+rqN_kM$G4!YNgR^NLAzV(Tw>Dz8i(=~$kHDS*&y%U=bf?{DJ+B5deQa*-3GgJ%UBgU&l+RdDZ8WSy2Y~t1K9OT>>WGx7C1pk#>7^ekK3swI'
        b'jzjg15eb_aa_e?c`C4|1W?$J?3$#_btrbtpCnrzDg5AWO;rfM1j#vT7p=OXN`fE@<nkdT8Sl{yG0m%9HLun!L@TJ5mGS%*=qAbe;B3p@XB8L_m*%-n}^F!3nAAytsSZo%a3Ay$ZR#LX{<{fa)kY<>|PBgdki?Ns6YW>wPsnsF*gmfLG)(a(ea!<zm@b~MqU#Qa)b{NaNqwj@@`L!?=H4_Zp%eAw_F2{`5K(`}(ZadfCdfu9h(wQ~h-`uK2`#})(BcqBchoR;$hmAvCEXe!Av-5NyaLVXlh?6k&EYV+>sA3q7XEFpabZ#ayYdhxVcJ6r3`h%*>cB>ji<7A+D!njEeQA{W<Ueid!kN(ZkAr0PF%K0|hw9I{<XZAo#sYdq}A3X%4oWw?Yjjn|<3_>tA)Y~uV`SG?sQCq-lb!uW(!8%cy{g?u}nS_eQbc%uW$VE7*2|3NN(Rt;6=0i_J`|9vf3T#;YUF;)CvpA-?Jt&z&R+U|W-%3Y{=k}x?Ho1`VFW%-*tSk(rdmy|%#9BAtHqWh*@|+6%!(8LANQA<CQQdie;9aT(5ne|vV)K`cA|8KJ&U+iOzy{`M(6YX0UI-A9jYm_F#MCaQ;KDSVicDAJ2upy9r=^Rs-F0rz$f0khLnqsz&T03}_kl=aYWJNc6vUS=nk74TCh#_lo-)!u>naY+vA_RzoZ)D>Ozc-%c)u%nnSlgYA4VA^PY}mQk1<;X1(uil3pggduZud|H;rXXFK*D105)MpNu$<ehWSPogOJfd(v+wKYu0w95HdpjEjOYN|Cz6!?x17<xm7JHBK9Ezl01s)uxlUf)Sr(`=g+ymmF7OtGO*Q=wG#l1+V&dE?tFytR;GG`w9T8akYBrjoq;)|mSkbDJ?=)bxj0;6Y5CC6vURlZrdf&CP`IQXHIm}M7mSgPn90xd=0oXxdAyLOntQGETQvlnGWuG~=(KIPJTId&`vczp>Mcj5aabsW-(x<RIxGgE%mn##(4?Uw+H8nCKo4~ij0mxx'
        b'p%3}>IdU>XHsMt@F$8M=sRYP(Gsb~!XW9p$B}#__T|P{zu9SG$Y?b+>J7o@*gzsW%1RjJ{NFOi4BUzWeLZOy^bzl}q%tW24sN^PeopcFHA2o0h*u6e0ZUL5)0M8ycwWofrUNk@EzP@7Bs5E5)AghyW{O!<W2Fx8z2Gs7VSMnES7B^vQCk|5M<4E}|(4u9#a}4Uz;Lp##Q{?`@$Ix`Gw+sC~m0*;v0I1=Fe{~6pFg(VuzKuTO38^&90kBXu+KK<riS1d|bvddy=ILMa2PMOrnhpN!zo4M;NckJr<VYSLG<wiH*CXVXK0n|o!?o^?_Uk>nUZC1IHp^BLI@%!BS$$F_BW~vz*HoS~4ZNN$6fBEv+V-la@8bQ(Vsnhhoin;k^AU9!YGx~@fRA4<pfHhO1U*99DMdFo#k4IQJP7_h$=M8Kc7O_uq>QPP_QmOO!)12hUe$X|=+-v>6zP!%NsNBIBJF<lJkQ?gP#S@JPOBL%LH&y|$4OxoPNLDdYoW0T;$6M|V_w(M{EA^X(#tU{qsSDHGmwv#S*tf$wMZAO@|p^fV_5;#l|`L=I~*QoioQgnW$5%MUyCcGcwT$^(ot(7m(Uf&C#U)vO+u#A+FnT8$60eC$YNdcBRX?GT*?W(kCx~NqQRTRc;3Ylqa5(@M60N+bn~U5PkH844$P%(+06z~Nv-akW6?IA3}1Z6&*jL=;Ci;<@qB{VI3y~dP30dc<EUpb9PUCm{xoGvc^p?0*N5InmJSjcl*2<^#7Y#?_(CK%AaqK<*Ii)-93*?Z+!KGVe4rjbLbHI(<O{++qq|y#sE;NS{3(@7nCwl+<p$O$ts=HlZ!@OR-bp=gh$vn*O8hgfwH1=ax_t~PB^*J_&5`X$@PLsh&ireXQuHSa&0SQl9_YuK7-w)<7`X}*y&-zT8#=j*D~k(uUS^p{P3<me(^XfU$TO*Xrcz0-l$-9&S$}c6oHLm|8h6z>?vD9NNYNw8A5#?xfH(GNzOQ8sYvWy38*b)S5X_3y'
        b'*FDrW-9;SK{EiG!`DeWq<nv`N7O$Z?z~y2#W*lShh1_21oPFR8kErQ5gmjFWVeAV~N$`<hmTyndw07LW-&}892XOL2Swj4d!sKYmz}98>zA%|~374@<VA%yC842ymu32v}_)jpjVJs7`JE&C}4LgnUUN2wbugo3m%9#f1-!=;k=(DshygUm&qdK3&zg;SOtoVznSVLMx9C(Uz$5U0cO1*w&VXgX9qT_T3$g<S{Jc)fdX2-}X&r17<?>K#J$B7v$;LZNMwx=&WiODv=#^SzT4t71C?HV`8joyoM$KXMm1^vDUxI>JHcFss1_<D3v93n5JmUOvGU=w$8$wNjy>8GTy083x<v?!Bx&I7ogJK?t0G9u^L8`~WfqTpcqXAd2*#`E(ro*@yH5P}IY^$wBwd!W7=@#)H|-m9*=pU_;aHu7mKN8i^Nq_0je5CY$>y9VdBn4XBbC~@8Aw}dA%eIFfTH%8Z(oVh#VoN`^pk1r3I|1VB>oBoBfW3{v)(_qNkQ3+>)6BW8VA0RL=8JZTE{)y?t(3u{O^6S+m9%3CLF~Z9S)w4Czsx`mqGUf$S0Wv5-3<_2lHrCo4wC&44grgC~7p=UP+%g$NQmp>B;2IfYW$YztBoHM|sR!>{iKT6@2yUIa^@E-062;o0xdCoBstS;0gB>T}xO+d0N6)Z&FR&sJ0jSIdYh@S%hYF{HbKR5LS)mj?(o5?q%^?(+L)P^w#ARuM*W()wtFN*jt^w;Do_^c1<@UA7;tuj92f61SngU2@y{<h@8$;J&2<8{(#i`nd|A0n4<q$})9EB2p6Vmyz0`0Uw+Z4z%Wppe<e{R*OjJL^}ZeJezuWlC3Kmj1W%1lXHi<CGidk<9(kX+DsmI$!+)c*0hN4@r?tAE}LZO3I$O>=>8?C`5w;k#DdjC=_c31GQNF_{3jQ<Re8Zmb9WqmjX{qO(ij$4jOYv-xZ~o?KfuV$<n{EKnT;3aiIE-#(>6w)ZJa!M*@@e`mx8E1`#@hsYurmu<A1'
        b'_OV}OSX<43;7tJfFO@wx*~#aX8`pJ;N*yD2jol%TMl3jo6LmSG<MjR;HAjP3R7J^T!|?hHGJp$M&k!{Rm-;a{$1wg6Og7f(1OeUD-ai<E49`|G!}Om+-3>u>eB30Qq&JjS9+g-J$CgHHHgIa*Imv}cfm*d}OL;e<%!s-+-7lKv89N_QH>zetXET3|?V<c2FbKM<fC=h_p9t_7ICam+8`s9REu<U$P39KT+{{Qx>e7MQpncwI!=D^dL-5rXRM~T&FKMjxSk2tF?3x_f5*}N&P<c*@Y1=uYc~oLn8+QVVp@@0y$pcIL|D|EYHLX9mw06gctE)vYkI+nEMu#9As-7or^y0?}a6j*XAqs~n>h?#g=oR3t*Al#TOP26$pNPV#nA;3k9PBlH@lvfbn}`97x$~nH`fv=yX53<3)gX;jv!zIIaVp?V`?1A;J+bkaoEX|Eq`H4IIyZ1@o0Os=J*<$qsDP2iY7vFtc|3$bPDkY<W57|U%SW$6Pzq}UrqFHdFg}QHLuJM^(zc}8#KU3lnihql#;Wr@{4g*D+g%wN)r})ZCcVDJJk-k)o%!}3X});h5!SHdcV=1IEkf`?v31}n!PvHq?-uZ6S-f~rH(<R5*Pu7LE<3J>laHv<>neV$=#o9-`H=22>m&#dHw+L0ZZR6LB>7N-)2Ge3{lNhX{PIuB8ITw8-HF<_#uF?zMdq1168-Lo6QTB1bzt~W=ntWKfvjq|RVeywM=pOE`64J;YZnkJVB~33V5#b{10`i$slbQn7N!vbh(L2)A2g(iE(aIWey`bhSPmGd;VJ%j52i;7(pF7F-zvqgxBpx<n7`f1V#pBNrkO_B`!rHLI+y#fGvVdw*Lb{e6Hf5=e<SPlZ<;ok!lVj|#h%-4H1jwPZ5vBQ#g{GY{fQLmr9&VPep7L^kd(S}xooVb39LrwVUU*X4G*Lg66sfSVqpid04vvY-o?rwP|tS|B;aerXN`aL8T@0NTh&5hGbOqzrlzm%3+*CHG-VM#3%S@@'
        b'@5-)41%&Gq5jP>j{N6nIeLCQA14vXQz?ZWgY2yG|tU}ag$aXpbu@maLp+rTbhTLv`svT=mN_I=0q+a0PL3b>~Lyp$P7KO10*DRZOkBJg628L=BvG3;`Kl=;Ljm1yD6HrPh_{vsuK|pmM7yC-EWxpU_hO3tEb17e69=F|`<pWOX3e?9$s;Oh~zi*$mePeUfCv0ke;~_n_!UD6XA?#mb{v+nE4M{VQ2SoGA`7?gs4gv)DSNdSx)t7vt?Pv8T*u3k3w{D;`+&wA5FA5tQJGk(6Ji*hY24F+!$yVWTc&YwGeB$M7@!#T-wXai+srx*fB&;v-QQMJJovy>!RdsJp?)}_-<%|-3`wH+%%q{R=Ov;U=+8&y~t6oU~EC?pb_;*`ccx*ddA7;A;)nTLrswjeDj~rl@0An*<`c#mvV3ky}%#r|IUZoU2;GO2yOQh~lYCNn5&iGzPHlBtpEMwdBA`!ZLU@_^jOcfMQ?3?)S!NcpDFb6{rc$9!%ixWKB&AkXP0I)~A!V~m1<|4VMPyCfQbW#6<td>~(fdtY$JSOQDe@4^}Sq;$)@|mEW$w4sf4SBn}m`6P5UiZvX;_xJY*CWv^jm@s=w_u_ObnmWWVjHY2dl?(*s`bX31(b`9Q}+BCVvXeYke0b3c0=%40X7IhFZ(D8v3e!BNC}f<G9|x*I}oGTOa|k=A+f}E_E~}g<!JqPRP+!V0Bu-Bgw+$M%C^@p=*HU7`6ap~Nwf<6-XU_wcr<=%LT<VFlZX=-(0`~Fz@3lqz!TutQW)Q1a<2^hpxjub@0NL#ae8k9d$ou~x=(}?b+@==s8IF>%L}_l0-?c^8qy!lv~y$%cgs+U8f=svmDq2C1H^z!Cj;L7I>^qoED>9B|1Jnm-LkSF%V`I&0H~TTk}O?$Br@%G=?49#hZtJTI?_35InW@?HoV(6Zye$@Wgb|o{e%)T{l6-OvdBG>BRSvCxH8VNT=H4_xK*NuM&a!2x1#_ie9G!4{d-=zF6H<PRK6O;*GAM+'
        b';A2*+M<`|_!xFxRHsYB-(O|gWUH|9n-e`~YVNmSYA?h8#JP}f8l-M-eLKbudpZf;*K;854GD9CCv6mv~jO)#x8An;h=N=tI|Ff4uipj~ly!dqxa0U3TK;yWSC|h4jd#PYmyr^!tHJ*dpI10oGhW%Sf`v_gTd>o<Vsr2A^15kR3+ggkI0-TYtcL7$%<R7NZMFYE?16Rcwx9)7#>oBsAeUTb@!FN#x1$5b&M*(K@C}1}r@jT|}{N+Nbsw8@<mb}j4EGQztYWsvp(OKbFau^|*jq!0c1A~Z`uZ-J4IR`eV1l38SaKj!|T2m>Z(|dkQ^xm<&9bL22Jh!~SU-6gJ#sLGy&k99Hv>bKdzyWih`z51mHj2n~C03?tU@C{s4HiekPR6;8jq>O*`mgt7P=8S_Om-vTi`wEzJ$Qu{y5F_?RaSD#LM}ODyzUU?xMc6qg{OsCC*FrD;5}KEa!6u9c_8p@V!M2oN_o`eSA<Quiep|vo*YEGQu}cs4<I@XyHu#WiaeT89}doj(jT;^$A3DnE|#(N_YhdjY*>5LXCjAChf%cMyhRHvCsg&|__q$MCn~@W?eT-xkcp~L4={s<)goc~Um4DrOHR4o>-kH@3QZdOgVm4E#FkJC6g3F5D-2@hF3FmF1zl+CG?~0av*aR>1f0f}_~2TO<mLoNUi}VLc&>qG-4k(wDK?9ClsxgW<fB6zi&=#Sp0Wfg1Ozx%awQ{g3hMr8LHbsA6r38mN8cI#Ke_ubEjtquvU>YD$-^OtgJbdTrzZ`*-JWNSch&3f142E_-vscn57xXaXi~}(?0V5Hqa&L4N}Ao@!)cbR8ZuYdl6oRLNJN3_MX{tEFsc=M4AaGv9qsC|EEd!#n8o#6j@zjM0{sOL>)9SH#|E*TX)948J<lzN&HXOXUk^zobQ$$nQgo=XmG$(t@jJv^?T$z1Ur6bZ<jaA)j#jEsz7M#@-rf{uPi>F%)SQTtOE0hG2XUbE!6Edm*NpQC7)DH^-S51F1Zz1Ny!}$%'
        b'O*dIE)OU5y@(qTc?*ja&uM)B)$MQ4Sd$)CcPvuC7Mz#3H&Wib)_^qn>8A<Jhon@agotLE}T=^$<k^ND*kkoIEy&0jjy&Ac#?Ko8h>I9-41@N(S+K%35jnGod)5K#0nWoQ_T4UE+du##k;lXJ21KCQy1`ZoGcYYh4xCIyxwEEwL6TF65si?pt;C$?Lu}%uaIXi71!%-dM4G(h6X1~tp=GChtX}>oyY~5Ap;n@hCdpYEtrNz@YeszQiGea2s4yg=@G*X~*jgWah?^W5pZfurf(Z&Z446riiF7N@2b#2@`dAnTXp*+5D9w=8F8{n^q3$%4G&MgF)(Qswxg(H|Jg@X_?Ay(YT+0%f;9~2FX3EMUtI~`T^p4yuU88^h_syR+i2ba#7FnDUbVbH&!<2Xe#c@-&0YXa75%bZb6T!0A3<I-RYN?mfujPHfN-lkeHCQJY#S~x5q#>}0XkdDW)N)H{}LWFJBbTac(dnV6fms6m~xgZ}Zg=%))$p|%>xpaUNVIaf&2zC3>J`}Cp76TZjCWua-i(Xjkaje=o%{M<Kz~I3*;ha=h%j!)pv2xdT9k!F?iV)rujVp)GHkatEIrCZ_fN`qb_QI0m)r+wEl8XY!US*d<VMUBr<x_erh(vsMEA9(h&Z4`Ex3h9Rv>Bn$AJ}xg#3#{UdVG;!)?D!dbP`wf*AKCjt=Y~|X8ibdB!+;&93vFty2UII-Ki#s?~c;l-D(%0GMWGFNa%O1ZvC9s+eLq7F};WP9W11wQD})sI$2DnfVg<M!{Huyrz`PjDgvjH26%-gw1a!@%pj8KcVVTJyW^B+Z2YS!Dx0b4b!P1IFGEzJM*BEo?<7>c0xN@E*I_aO9SB?<uX1dGp-NtnO@ehbtBw!a-jT2F5*pM@WS};x(UN8{ngH4N#IgXTX>krdkNbNtinfaM@cV!FWh$@}2bs!wMp>dm8^-*ilI?pDk>j9oTVw2aO>GVbTs{gqKaTLMN|lmTsoc`f!(7T#pgW63TWh(xjqA5c'
        b'-)Pj@fo$Q1a*%dF*I`s0q2JdUmhGDpC}>v(YHJ^m*zXlFU%+fg4RS=B0=_FV$T#r6=E(&@f6smL{I6W8<TtT7ZxJgeN7SCaJ6*~uvoW33_`;U-WgjV>D7%q_0+PpsT(%f!%K^F&=`eCQ&<+*|J#u-{QvLHAStaF3J;<r-K-=>M?@s*AAux>gd?o&V3CsEMQCq=qw@B(+Nru+nEV&Auua)eif>R>s%BjaeTm5juKp~Zq@~77{r-Aw7h|e`*wlo(gBfPTntn_BvJf}6eAM2Z}MiL&L8d|i<?6dx5`K{047QtOpUbI;z4npXoONQFYIZYGD7-&Fiv^yHRqX5>h{qtEx$LSDBB(Ui{F^lP+R9R7Dq+AEPMrw18D0~u*Am&2fm8KFbB?XO?mvUcsgA-UmwX?01x68K|&^Y4@f<wNGov{5%Z*#Koxq%65B!ykIASP*ZbUf69T0J*KSxBtTbQv_u{e9=@1>{lWooB7N1c>`Vg-XI8{Sxx)PA&5~q(fkyT433%H^xLAkWuVSY@!|)>7y19U<YBkTuf6m_(y5elA5()0QU9?lKdli13d(Sy8~O&P$&mc55pGO&3eSQT$LW4`A_cMZaF4-^3Sc|V^wBv`f-?fT({<yIrd)UI5bJOq$=W{8WN1~{sqjU=#PX~oRhYh1YJ35&f3Ywjp>+!q7G4Grf^*MU}7zvdf`O%!z_2as}}H7<n!qQ;J(Wn2l+-rL*C<YEalMaVTHYkO&P5(h})HIEpVEhl97f}wHR>GtC=@sBYnR&GB)n1+;1KDi{2H#+IQT7yddeETHm<#LdKr2>y$rM#-t+ula4fnVOobA4y32H80WGxFhsd2aR5+%JSpcuK!cj!u%(cJ*v1rR2qB+QL92ym!(@jtR)-Ro#&vYM&NQrs!yN5AQ}xjECpwUxLAq&*c|P*8MR?HuJCv(ck|$&Iea!}Y5ZU$*v|daM6A+o)iN}N>NU{R_Vheg%UU=|`rfWMB{%dM;g*gC~#zz^pS-&^<)#7sy'
        b'53Pdcj?w@zu+T?&YYukIP6P&_J2kEJ{P^B_q&MrzeSgDjw3(YwUFVqo=k?R-8g%=cn_5C>YN=(CDC}&IkI*n!7CtRt*I|_a{AAgbtz{nuY=@cyw}s+@%Z8Q<%R3G(8&A@T$rL8HZC}MBz|EVZ@YHOM&n<8QHE)A*i7Tv6PU+HO_Z4MsLr8s`B7^4%#|A`$S(Fr0o47BpQ5b_a!H<onZdExMW@4%2Ea)>D%vJ5hgF=8|6P9DDv$qC%5BVJg7&WueJ|gnK=YBaZ+R<a-UByz;%?K1n(THrIfS}WIG2o+__|z4mU>crtSX{ABb>5;(@$1RDjiQIoQpbJA8>3$+XLk3wNRZ!U;+!CCq#)#YMbB5Do;-+_b9RdkdL$xJj*QRogS-cX3vbouAcPIFC%M!l<dli@LZE(f8vm@qd&y|&=Oqr|t#rB?gHM0~Bj`8EKNK0@&H+2~J;6}A`NYt;2J6yyy9|2?;gNsvtOGSt99VR)*k73qON$bai-5$$hNm_8DzU8fxHgC&jVUmMFyCUE)IjxUdY=)K-)6Z0&_44PJ<GGff^s=I-F$OAPQmt>{jjDogqu}hyw!fm$0fKk>S*Lyq?4zKP)@*@1rqSL;i~DO-vm%jiX3)0r$#cs4I|<*Dc3tBT(Tr4J<{-<p=BL0Djsh85fI&&^io+O{p<L*K<#VhrW?p+30sh^3lDNo-<xk{otMIMd@E^F8*@Ui+BI~)xN##8QS4orJw(pQzZt%?TCkXQPZGaFwFAQ1FPd%ZL0voX!^MC2Cw>%1m8Jv&S=JtJgnJt~SS9kz(H&*bL!L2{Tq^8bKMXsBJPy2~qg8>PgrYOn55~O=+`}C+Tma|YRM|HXvmgR>7Jxqo7Q!xUne`^vs7>hrj!%C6&5~GFpbLy{{MncJ!%T)_RENw3Otc)o%0FYjqFS+O5Tq%0Law^5+U<-BE|i^Juz(X?Bi=Yw$mGTP8967MU9rs?w)=zvLu~WgJ%!tgU4cD~5$|*3%#&2NJW4i?ZQJ4D'
        b'O6MFG-fBOa-;t>1WzV5x|7eCU#74uipCO|K@Yb!Jn)yaZab0Y4_$3Z^wSpJks>8~+CI`=AA`Mp5z{iy;f{PQCykmeW3#B;4G3BK+2tV&lgh&Lbv>W2=Tu@2`n2AxEv2%9Sm}}tAOjw@CMc`l5DGw5bU3o!?sjNCN-dWHDcdvBXXwRA*#5;pCeI_h>F$PozCh>Q}f#puC#**`t#F|he*C;tZHO*KlCCNjw)ERb+roFVy3(ddC*Q4M#EbC{Bp0hJ|v)Pu-@|e)#lKgXU+u!L}UO~eAD0>gT{2Q3xAQ{f;_>@H*?iEO08$aO2rG5EF?Q=OiaPHZ=HqO{__m7J0EFo`XSVah<>U7bH$^kwT3YT0Yfc5XZ1lavl(k}i_X{(+#S%MMp$E|0(RP`8DF$}#k$3<b&ez}#kI-S&0Q3VtZYHmH^31@9c8=d?79%%ED0Kmwv#C#VbY}U2BWZD%!MZ@QhK>Kmr@%T1rAK4%BdR2=v;jqs4Q4TZCGwpPyrR!W%Dm+#?XK$D&P&-NsO3^w=U4x<DXd8u;vYI3TNJOW&YvY^A+Ta#BXu57e3q!6K*8t4T4T?`A&spzyNuj;P?SE4d{I6~UkA?U3r+?1#^SUlLL&o_qbWJq4_bgEi(fK?b=7M`K*(!5g1s^ezJZ{MPP%|TzHZg@(Uvyi6{8*6#4-B-*GFRsukZurJr9+!sL3p_tyIo1ha<q~!DY-IDjS37g)YY?_(rQKo3<eS`g(sxKeZ48Vp-^mV8Zf3wl(}A`{^(K`dt8{E;%5}g)65YoVFG`WdQ2b%4^Isi7<+V=yR={iUId$&nci7y9su#R+6jcD=MgokFs@{*%dMHFv1c_7lUvr#OFBHG>JjJV_rVnEVJ7s!oW*Ul+9cXt;;FnMe7j$r7l^!ej3B`ASxk9CuUY0Qvsn<<c60~nwJ>%Cc>zhzfa4DRLIcK#2(=E8I*BPP<?>1z5C0{<gzc3f4BBUj+N^A*BFlJnPJq?q!JM;iL1hC2(5Oo~3e=cb'
        b'f4v4+eX(U)yI@Q8m<M=dne3-LG77~%`_CvS?k;|W^E$+MhSbW7X11@a@Iup7(-(}7O<j^-`2gd@T5NrD?s1{XJ<=$J&2yFDx77K~YdXjk#rUK<Rr+mxrUWpl*B+q9?!J9rNAoLO&X<PQ`O=?ad3rP3qno^ueV<1VCJNa$U4tG{GqsjjS_5`7HagzXzQbkz9m+uMgW(0@yvV44^i_Pzdmcm&`kp1{*tK@iG@{#4x@0n?xz2B8yUmV_{O3}Ab$Z-xzlwDQL|%$$?yUbn8q@c=kUzSoSWi?r+5jB&WOnShXtj@$T_X9doTj4fkqVZW1&F|SiFn8`trMr`!hmo64#D+aP=iz)_))!P(fw}!O);Ezw+UpCrOVjryN<UnAQ~7g?K!>w#<6H(WkA;tognx!NZ%`-ebd$Cpkc&9_IL7dFw?Sds`;{p{(@48(4QBGL>>54TkJ7B5OjlT0ddUCE?SonYJ+c-fc~zlupqgR*G6od0*FWgv>UwnhwL->B1K9#tVXiwse0%otw*){%kTZyd1{f{nq{Fr(+T<MBekj%s@DEY(!Bz^ckV=)=9*$gJ#Bl~DpcXY^P^~-uNv|<dG71zrTcO31B3?rqR8H#WvN}Ku@tul@K^qn<0;l@gDB{fjuPv_aWrGGHPaP@^-czMwMNW0%wY2UQj1~D8P_(RvD>E!G-R(ZfN6Hl8n(&M=)*0vTXeEbIs_fDk(faH=H{IjyngA-6^6J;jYx-#tZtaU^YvoEtETcIN5F2HOZ21E89i})XS!m_L4?->&vjxkK=wc@kKNyuqH;+W$gvTOmc1Mwi^qlw%3r^BYgN<~UIa#ZLuQVDDi$aLORm*m{Trm}hD}TuEo_pAx5j00DQZB4?mH_xC<c`wz2wXY!~|rg)hJ7hOwvcU5a-d~w3D9sl<?bB90&iMj%qcV_yDxJ2e+`?he8eX$>gIbT2;MnFLk`x1FlDQOg6hWstX06$;pU}j%B@%m5S<U{Wr1Q%I#r$9a$;ZGY0fhX!*U?'
        b'lK=n!5MO$0IR?BB00IAo2K1;4no*s9vBYQl0ssI200dcD'
    )),
}
def expanded(D):
    # A proposal only. Compress the coefficients at variable precision.
    shape = (36,91,107,89,54,23,7,1)
    sizes = shape if D == 2312 else (18,47,54,44,27,11,3,1)
    d = dict(enumerate(sizes))
    assert D == sum((2*i+1)*n for i,n in d.items())
    raw = PACK[2312]
    s = np.split(raw[:sum(shape)], np.cumsum(shape)[:-1])
    loc = {}
    shifts = []
    for i in d:
        for j in range(i, len(d)):
            if not tri(i,j,2):
                continue
            m,n = shape[i],shape[j]
            u,v = np.triu_indices(m) if i==j else np.indices((m,n)).reshape(2,-1)
            loc[i,j] = u,v
            shifts.extend((s[i][u]+s[j][v])//2)
    perm = np.argsort(shifts,kind='stable')
    codes = np.empty(len(perm),np.int64)
    codes[perm] = raw[sum(shape):]
    y = np.ldexp(codes, -np.maximum(0,28-np.array(shifts)))
    b = {}
    a = 0
    for (i,j),(u,v) in loc.items():
        z = np.zeros((shape[i],shape[j]))
        z[u,v] = y[a:a+len(u)]
        if i==j:
            z[v,u] = z[u,v]
        z = z[:d[i],:d[j]]
        b[i,j],b[j,i] = z,(-1)**(i+j)*z.T
        a += len(u)
    assert a==len(y)
    U = {}
    for i in d:
        G = sum(z@z.T for (j,k),z in b.items() if j==i)/(2*i+1)
        h,V = np.linalg.eigh(G)
        V = V[:,::-1]
        U[i] = V*np.sign(V[np.argmax(abs(V),axis=0),np.arange(d[i])])
    out = {}
    for i,j in loc:
        z = np.rint((U[i].T@b[i,j]@U[j])*2**19).astype(np.int64)
        if i==j:
            z = np.triu(z)+np.triu(z,1).T
        out[i,j],out[j,i] = z,(-1)**(i+j)*z.T
    return Tensor(d,out,19)


def trial(D):
    dims, data = PACK[D]
    d = dict(enumerate(dims))
    assert sum((2 * j + 1) * k for j, k in d.items()) == D
    u = data
    b = {}
    pos = 0
    for i, m in d.items():
        for j, n in d.items():
            if i > j or not tri(i, j, 2):
                continue
            if i == j:
                y = np.zeros((m, m), np.int64)
                k = m * (m + 1) // 2
                y[np.triu_indices(m)] = u[pos : pos + k]
                y += np.triu(y, 1).T
            else:
                k = m * n
                y = u[pos : pos + k].reshape(m, n)
            pos += k
            b[i, j] = y
            b[j, i] = (-1) ** (i + j) * y.T
    assert pos == len(u)
    return Tensor(d, b, 19)


def energies():
    # The entries specify outgoing upper bounds on -x_n/n in millionths.
    angular_check(7)
    a = -ten() / 10 - K
    last = 10
    comparisons = 0
    cert = None
    for D, q, p, rows in [
        (
            111,
            0.014,
            0,
            [
                (12, 23200),
                (14, 16700),
                (16, 12570),
                (18, 9740),
                (20, 7750),
                (24, 5300),
                (28, 3880),
                (32, 2900),
                (36, 2280),
            ],
        ),
        (280, 0.39, 0.2, [(42, 1500), (48, 1060), (56, 710), (64, 510), (74, 363), (80, 310)]),
        (500, 0.646, 0.36, [(96, 136), (120, 66)]),
        (1155, 0.73965, 0.45, [(n, Q(b, n * n)) for n, b, _ in BRIDGE if n < 220]),
        (2312, 0.8240, 0.56, [(n, Q(b, n * n)) for n, b, _ in BRIDGE if n >= 220]),
    ]:
        t = trial(D) if D <= 500 else expanded(D)
        assert max(t.d) <= 7
        if D == 2312:
            result, cert = measure(t, [n for n, _ in rows], q, p, limit=True)
        else:
            result = measure(t, [n for n, _ in rows], q, p, limit=False)
        for n, amount in rows:
            z, y, u = result[n]
            b = F(amount, 1000000)
            assert last < n and a > b > 0

            def test(d_val):
                m = n * d_val
                return (u + y * I.point(2 * m - F(2, n)) + z * I.point(m * (m - F(2, n)))).r

            l, r = test(a), test(b)
            log(
                "N",
                n,
                "outgoing deficit",
                n * b,
                "sign margins x 10^12",
                (-l) * 10**12 // M,
                (-r) * 10**12 // M,
            )
            assert 10**12 * max(l, r) < -M
            comparisons += 2
            last, a = n, b
        if D != 2312:
            links.cache_clear()
            if hasattr(spin_dd, "_cache"):
                spin_dd._cache.clear()
            del t, result
            gc.collect()
    assert last == N0 and a * last**2 == A0 and comparisons == 82 and cert is not None
    log("Verified sign comparisons", comparisons, "with margins above 1/10^12")
    return cert

# ==============================================================================
# Part II. Certified Upper Bound via Spatial-Purity Correlation Transfer,
# Exact MPS Overlap + 2x2 PSD, 3-Channel SU(2) 2-Copy Resolvent Variance,
# Reflection-Positivity 1-Line Jensen Boost, and Pure Bijl-Feynman Trial State.
# ==============================================================================


def q_up(x, bits=120):
    S = 1 << bits
    return Q(-((-S * x) // 1), S)


def q_dn(x, bits=120):
    S = 1 << bits
    return Q((S * x) // 1, S)


def q_pow(x, n, up=True, bits=120):
    assert x >= 0 and n >= 0
    if n == 0:
        return Q(1)
    rnd = q_up if up else q_dn
    base = rnd(x, bits)
    acc = Q(1)
    while n:
        if n & 1:
            acc = rnd(acc * base, bits)
        n >>= 1
        if n:
            base = rnd(base * base, bits)
    return acc


def recouple_2copy_check():
    """Exact algebraic verification (in Q(i, sqrt(2), sqrt(3), sqrt(5)), zero floats) of all 11
    SU(2) 2-copy recoupling constants and the spin-2 commutator contraction factor."""
    SF = (1, 2, 3, 5, 6, 10, 15, 30)
    SF_IDX = {v: idx for idx, v in enumerate(SF)}

    def sqfree_split(n):
        assert n > 0
        k = sf = 1
        rem = n
        for p in (2, 3, 5):
            cnt = 0
            while rem % p == 0:
                rem //= p
                cnt += 1
            k *= p ** (cnt // 2)
            if cnt % 2:
                sf *= p
        assert rem == 1
        return k, sf

    class QRad:
        __slots__ = ("re", "im")

        def __init__(self, re=None, im=None):
            self.re = list(re) if re is not None else [F(0)] * 8
            self.im = list(im) if im is not None else [F(0)] * 8

        @staticmethod
        def rat(r):
            a = [F(0)] * 8
            a[0] = F(r)
            return QRad(a, [F(0)] * 8)

        @staticmethod
        def srat(r, imag=False):
            r = F(r)
            if r == 0:
                return QRad()
            assert r > 0
            k, sf = sqfree_split(r.numerator * r.denominator)
            arr = [F(0)] * 8
            arr[SF_IDX[sf]] = F(k, r.denominator)
            return QRad([F(0)] * 8, arr) if imag else QRad(arr, [F(0)] * 8)

        def __neg__(self):
            return QRad([-x for x in self.re], [-x for x in self.im])

        def conj(self):
            return QRad(list(self.re), [-x for x in self.im])

        def __add__(self, o):
            return QRad([a + b for a, b in zip(self.re, o.re)], [a + b for a, b in zip(self.im, o.im)])

        def __sub__(self, o):
            return QRad([a - b for a, b in zip(self.re, o.re)], [a - b for a, b in zip(self.im, o.im)])

        def __mul__(self, o):
            def mr(u, v):
                out = [F(0)] * 8
                for i, a in enumerate(u):
                    if not a:
                        continue
                    si = SF[i]
                    for j, b in enumerate(v):
                        if not b:
                            continue
                        g = math.gcd(si, SF[j])
                        out[SF_IDX[(si // g) * (SF[j] // g)]] += a * b * g
                return out

            rr, ii, ri, ir = mr(self.re, o.re), mr(self.im, o.im), mr(self.re, o.im), mr(self.im, o.re)
            return QRad([a - b for a, b in zip(rr, ii)], [a + b for a, b in zip(ri, ir)])

        def __eq__(self, o):
            return self.re == o.re and self.im == o.im

    ZERO = QRad()
    INV_SQ2 = QRad.srat(F(1, 2))
    I_INV_SQ2 = QRad.srat(F(1, 2), imag=True)

    def cg_s1(s, t, ms, q):
        mt = ms + q
        if abs(mt) > t or abs(ms) > s or abs(q) > 1 or abs(t - s) > 1 or (s == 0 and t == 0):
            return ZERO
        if t == s + 1:
            if q == 1:
                return QRad.srat(F((s + ms + 1) * (s + ms + 2), (2 * s + 1) * (2 * s + 2)))
            if q == 0:
                return QRad.srat(F((s - ms + 1) * (s + ms + 1), (2 * s + 1) * (s + 1)))
            return QRad.srat(F((s - ms + 1) * (s - ms + 2), (2 * s + 1) * (2 * s + 2)))
        if t == s:
            if q == 1:
                return -QRad.srat(F((s - ms) * (s + ms + 1), 2 * s * (s + 1)))
            if q == 0:
                val = QRad.srat(F(ms * ms, s * (s + 1)))
                return -val if ms < 0 else val
            return QRad.srat(F((s + ms) * (s - ms + 1), 2 * s * (s + 1)))
        if q == 1:
            return QRad.srat(F((s - ms) * (s - ms - 1), 2 * s * (2 * s + 1)))
        if q == 0:
            return -QRad.srat(F((s - ms) * (s + ms), s * (2 * s + 1)))
        return QRad.srat(F((s + ms) * (s + ms - 1), 2 * s * (2 * s + 1)))

    def we_mat(s, t):
        m0 = s if s == t else 0
        num = F(abs(z2(s, t, m0)))
        if t == s + 1:
            den = F((s - m0 + 1) * (s + m0 + 1), (2 * s + 1) * (s + 1))
        elif t == s:
            den = F(m0 * m0, s * (s + 1))
        else:
            den = F((s - m0) * (s + m0), s * (2 * s + 1))
        alpha = QRad.srat(num / den)
        if t < s:
            alpha = -alpha
        Mq = {}
        for q in (-1, 0, 1):
            M_q = [[ZERO for _ in range(2 * s + 1)] for _ in range(2 * t + 1)]
            for ms in range(-s, s + 1):
                mt = ms + q
                if -t <= mt <= t:
                    M_q[mt + t][ms + s] = alpha * cg_s1(s, t, ms, q)
            Mq[q] = M_q
        Ax = [[(-Mq[1][r][c] + Mq[-1][r][c]) * INV_SQ2 for c in range(2 * s + 1)] for r in range(2 * t + 1)]
        Ay = [[(Mq[1][r][c] + Mq[-1][r][c]) * I_INV_SQ2 for c in range(2 * s + 1)] for r in range(2 * t + 1)]
        return [Ax, Ay, Mq[0]]

    def mm(X, Y):
        m, k, n = len(X), len(Y), len(Y[0])
        out = [[ZERO for _ in range(n)] for _ in range(m)]
        for i in range(m):
            for j in range(n):
                acc = ZERO
                for t in range(k):
                    acc = acc + X[i][t] * Y[t][j]
                out[i][j] = acc
        return out

    def dag(X):
        return [[X[r][c].conj() for r in range(len(X))] for c in range(len(X[0]))]

    def eye_q(n, val):
        v = QRad.rat(val)
        return [[v if i == j else ZERO for j in range(n)] for i in range(n)]

    A = {(s, t): we_mat(s, t) for s in range(3) for t in range(3) if abs(s - t) <= 1 and not (s == 0 and t == 0)}
    for (s, t), mat_list in A.items():
        for a in range(3):
            assert A[t, s][a] == dag(mat_list[a])
    V01 = [[A[0, 1][a][r][0] for a in range(3)] for r in range(3)]
    assert mm(dag(V01), V01) == eye_q(3, 1)
    tr01 = ZERO
    for a in range(3):
        tr01 = tr01 + mm(A[1, 0][a], [[V01[r][a]] for r in range(3)])[0][0]
    assert tr01 == QRad.rat(3)
    for J, lam_exp, k1_exp, c22_exp in [(0, 3, 1, 3), (2, 6, 10, 30)]:
        cols = []
        for a in range(3):
            for b in range(3):
                pr = mm(A[1, J][a], [[V01[r][b]] for r in range(3)])
                cols.append([pr[r][0] for r in range(2 * J + 1)])
        MJ = [[cols[c][r] for c in range(9)] for r in range(2 * J + 1)]
        assert mm(MJ, dag(MJ)) == eye_q(2 * J + 1, lam_exp)
        K1 = [[ZERO for _ in range(3)] for _ in range(3)]
        for ci in range(3):
            rc = [[V01[r][ci].conj() for r in range(3)]]
            for ai in range(3):
                acc = ZERO
                for bi in range(3):
                    cb = [[V01[r][bi]] for r in range(3)]
                    acc = acc + mm(rc, mm(A[J, 1][bi], mm(A[1, J][ai], cb)))[0][0]
                K1[ci][ai] = acc
        assert K1 == eye_q(3, k1_exp)
        C22 = ZERO
        for ai in range(3):
            for bi in range(3):
                rb = [[V01[r][bi].conj() for r in range(3)]]
                cb = [[V01[r][bi]] for r in range(3)]
                C22 = C22 + mm(rb, mm(A[J, 1][ai], mm(A[1, J][ai], cb)))[0][0]
        assert C22 == QRad.rat(c22_exp)
    for sm, df_exp, fd_exp in [(0, 6, 2), (1, 0, -4), (2, 0, 20)]:
        M_ab = [[ZERO for _ in range(3)] for _ in range(3)]
        M_ba = [[ZERO for _ in range(3)] for _ in range(3)]
        for ci in range(3):
            rc = [[V01[r][ci].conj() for r in range(3)]]
            for ai in range(3):
                acc_ab = acc_ba = ZERO
                for bi in range(3):
                    cb = [[V01[r][bi]] for r in range(3)]
                    acc_ab = acc_ab + mm(rc, mm(A[sm, 1][bi], mm(A[1, sm][ai], cb)))[0][0]
                    acc_ba = acc_ba + mm(rc, mm(A[sm, 1][ai], mm(A[1, sm][bi], cb)))[0][0]
                M_ab[ci][ai] = acc_ab * QRad.rat(2)
                M_ba[ci][ai] = acc_ba * QRad.rat(2)
        assert M_ba == eye_q(3, df_exp) and M_ab == eye_q(3, fd_exp)
    Sp = [[ZERO for _ in range(5)] for _ in range(5)]
    for a in range(4):
        Sp[a + 1][a] = QRad.srat(F((4 - a) * (a + 1)))
    Sm = dag(Sp)
    HALF = QRad.rat(F(1, 2))
    MIHALF = QRad([F(0)] * 8, [-F(1, 2)] + [F(0)] * 7)
    Sx = [[(Sp[r][c] + Sm[r][c]) * HALF for c in range(5)] for r in range(5)]
    Sy = [[(Sp[r][c] - Sm[r][c]) * MIHALF for c in range(5)] for r in range(5)]
    Sz = [[QRad.rat(r - 2) if r == c else ZERO for c in range(5)] for r in range(5)]
    S_ops = [Sx, Sy, Sz]
    comm_sq = [[ZERO for _ in range(5)] for _ in range(5)]
    s_sq = [[ZERO for _ in range(5)] for _ in range(5)]
    for a in range(3):
        p_s = mm(S_ops[a], S_ops[a])
        for r in range(5):
            for c in range(5):
                s_sq[r][c] = s_sq[r][c] + p_s[r][c]
        for b in range(3):
            ab, ba = mm(S_ops[a], S_ops[b]), mm(S_ops[b], S_ops[a])
            cm = [[ab[r][c] - ba[r][c] for c in range(5)] for r in range(5)]
            pr = mm(cm, dag(cm))
            for r in range(5):
                for c in range(5):
                    comm_sq[r][c] = comm_sq[r][c] + pr[r][c]
    assert s_sq == eye_q(5, 6) and comm_sq == eye_q(5, 12)
    log("SU(2) 2-copy recoupling constants (11 constants + commutator) verified exactly in Q(i,sqrt(2),sqrt(3),sqrt(5))")


def cert_su2_resolvent(cert, gam_frac, trace=None):
    """100% Col-ball certified evaluation of infinite-chain mu1 and V_inf(gam) on the D=2312 SU(2) MPS."""
    t_start = time.perf_counter()
    t = cert["t"]
    c0, c1m, c1p, c2p = t.get(0, 1), t.get(1, -1), t.get(1, 1), t.get(2, 1)
    x0_col = cert["x0_col"]
    dx0 = cert["dx0_f64"]
    lam0_l_Q, lam0_r_Q = cert["lam0_l_Q"], cert["lam0_r_Q"]
    assert lam0_l_Q > Q(9999, 10000) and lam0_l_Q <= lam0_r_Q

    gam = float(gam_frac)
    g = -gam
    g_err = float(abs(gam_frac - F(gam))) + 1e-16
    assert F(g) - F(g_err) <= -gam_frac <= F(g) + F(g_err)
    g2_frac = gam_frac * gam_frac
    g2 = float(g2_frac)
    g2_err = float(abs(g2_frac - F(g2))) + 1e-16
    assert F(g2) - F(g2_err) <= g2_frac <= F(g2) + F(g2_err)

    lam0_mid = 0.5 * (float(lam0_l_Q) + float(lam0_r_Q))
    lam0_err = float(max(abs(lam0_l_Q - F(lam0_mid)), abs(lam0_r_Q - F(lam0_mid)))) * 1.000001 + 1e-16
    assert F(lam0_mid) - F(lam0_err) <= lam0_l_Q and lam0_r_Q <= F(lam0_mid) + F(lam0_err)
    inv_l_Q, inv_r_Q = 1 / lam0_r_Q, 1 / lam0_l_Q
    inv_lam_mid = 0.5 * (float(inv_l_Q) + float(inv_r_Q))
    inv_lam_err = float(max(abs(inv_l_Q - F(inv_lam_mid)), abs(inv_r_Q - F(inv_lam_mid)))) * 1.000001 + 1e-16
    assert F(inv_lam_mid) - F(inv_lam_err) <= inv_l_Q and inv_r_Q <= F(inv_lam_mid) + F(inv_lam_err)

    def sroot(r):
        v = root(r) * 2.0**-90
        ev = 2e-15 * max(1.0, abs(v))
        fv, fe = F(v), F(ev)
        if r >= 0:
            assert fv - fe >= 0 and (fv - fe) ** 2 <= r <= (fv + fe) ** 2
        else:
            assert fv + fe <= 0 and (fv + fe) ** 2 <= -r <= (fv - fe) ** 2
        return v, ev

    c01_02, e01_02 = 3.0, 0.0
    c01_11 = {0: sroot(F(12)), 2: sroot(F(24))}
    c00_11 = {0: sroot(F(3)), 2: sroot(F(6))}
    c11_12 = {0: sroot(F(4, 3)), 2: sroot(F(200, 3))}
    c11_22 = {0: sroot(F(3)), 2: sroot(F(150))}
    c01_12_DF = {0: 6.0, 1: 0.0, 2: 0.0}
    c01_12_FD = {0: 2.0, 1: -4.0, 2: 20.0}
    s2r3, e2r3 = sroot(F(12))

    U0 = Col(x0_col, dx0)

    def D_ball(c_in, c_out, X):
        v, ev = sroot(F(1, factor(c_in.s, c_out.s)))
        return spin(c_in, c_out, X).scale(v, ev)

    def F_ball(c_in, c_out, X, TX=None):
        if TX is None:
            TX = act(c_in, X, True)
        return D_ball(c_in, c_out, TX) - act(c_out, D_ball(c_in, c_out, X), True)

    def mul_c(a, ea, b, eb):
        p = a * b
        err = abs(a) * eb + abs(b) * ea + ea * eb + 2e-16 * abs(p) + 1e-100
        fa, fea, fb, feb, fp, ferr = F(a), F(ea), F(b), F(eb), F(p), F(err)
        corners = [(fa + sa * fea) * (fb + sb * feb) for sa in (-1, 1) for sb in (-1, 1)]
        assert fp - ferr <= min(corners) and max(corners) <= fp + ferr
        return p, err

    def cg_f64(c, alpha, rhs_x, perp_x0=False, tol=1e-13, maxit=300):
        x = np.zeros_like(rhs_x)
        r = rhs_x.copy()
        if perp_x0:
            r -= float((x0_col.T @ r)[0, 0]) * x0_col
        p_v = r.copy()
        rr = float((r.T @ r)[0, 0])
        bn = math.sqrt(rr)
        if bn == 0.0:
            return x
        fac = alpha * inv_lam_mid
        for _ in range(maxit):
            Ap = p_v - fac * c.mat(p_v, False)
            if perp_x0:
                Ap -= float((x0_col.T @ Ap)[0, 0]) * x0_col
            den = float((p_v.T @ Ap)[0, 0])
            if den <= 0.0:
                break
            a_cg = rr / den
            x += a_cg * p_v
            r -= a_cg * Ap
            rrn = float((r.T @ r)[0, 0])
            if math.sqrt(rrn) <= tol * bn:
                break
            p_v = r + (rrn / rr) * p_v
            rr = rrn
        if perp_x0:
            x -= float((x0_col.T @ x)[0, 0]) * x0_col
        return x

    def cert_solve(c, alpha, e_alpha, B_ball, mu_min_Q, perp_x0=False, label=None):
        mu_min = float(q_dn(mu_min_Q, 80)) * (1.0 - 1e-12)
        assert mu_min > 1e-6 and F(mu_min) <= mu_min_Q
        w_hat = cg_f64(c, alpha, B_ball.x, perp_x0=perp_x0)
        W_try = Col(w_hat, 0.0)
        if perp_x0:
            pr = U0.ip(W_try)
            W_try = W_try - U0.scale(float(np.ravel(pr.x)[0]), float(np.ravel(pr.e)[0]))
        sc, e_sc = mul_c(alpha, e_alpha, inv_lam_mid, inv_lam_err)
        AW = W_try - act(c, W_try, True).scale(sc, e_sc)
        R = AW - B_ball
        res_ub_Q = F(float(np.ravel(R.n)[0])) + F(float(np.ravel(R.e)[0]))
        new_e_Q = F(float(np.ravel(W_try.e)[0])) + res_ub_Q / mu_min_Q
        new_e = float(q_up(new_e_Q, 80)) * (1.0 + 1e-12) + 1e-100
        assert F(new_e) >= new_e_Q
        if trace is not None and label is not None:
            trace.setdefault("solves", []).append(
                {
                    "label": label,
                    "channel": [int(c.s), int(c.e)],
                    "perp_x0": bool(perp_x0),
                    "mu_min_Q": str(mu_min_Q),
                    "w_try_e_Q": str(F(float(np.ravel(W_try.e)[0]))),
                    "res_ub_Q": str(res_ub_Q),
                    "new_e_Q": str(F(new_e)),
                }
            )
        return Col(W_try.x, new_e)

    TU0 = U0.scale(lam0_mid, lam0_err)
    F01_U0 = F_ball(c0, c1m, U0, TX=TU0)
    D01_U0 = D_ball(c0, c1m, U0)
    v2_base = D_ball(c1m, c2p, F01_U0) - F_ball(c1m, c2p, D01_U0)
    VEC_00_11_2 = v2_base.scale(*c00_11[2])

    sc_g, e_sc_g = mul_c(g, g_err, inv_lam_mid, inv_lam_err)
    W01 = cert_solve(c1m, g, g_err, F01_U0.scale(sc_g, e_sc_g), 1 - gam_frac * cert["rho_1m_Q"], label="W01")

    TW01 = act(c1m, W01, True)
    F10_W01 = F_ball(c1m, c0, W01, TX=TW01)
    sc_02, e_sc_02 = mul_c(c01_02, e01_02, inv_lam_mid, inv_lam_err)
    RHS_02 = F10_W01.scale(sc_02, e_sc_02)
    MU1 = U0.ip(RHS_02)
    mu1_x, mu1_e = float(np.ravel(MU1.x)[0]), float(np.ravel(MU1.e)[0])
    W02 = cert_solve(c0, 1.0, 0.0, RHS_02 - U0.scale(mu1_x, mu1_e), 1 - cert["rho_0p_Q"], perp_x0=True, label="W02")

    sc_11_0, e_sc_11_0 = mul_c(*c01_11[0], inv_lam_mid, inv_lam_err)
    W11_0 = cert_solve(
        c0, g2, g2_err, (U0.scale(s2r3, e2r3) + F10_W01.scale(sc_11_0, e_sc_11_0)).scale(g2, g2_err), 1 - g2_frac, label="W11_0"
    )

    F12_W01 = F_ball(c1m, c2p, W01, TX=TW01)
    sc_11_2, e_sc_11_2 = mul_c(*c01_11[2], inv_lam_mid, inv_lam_err)
    W11_2 = cert_solve(
        c2p,
        g2,
        g2_err,
        (VEC_00_11_2.scale(inv_lam_mid, inv_lam_err) + F12_W01.scale(sc_11_2, e_sc_11_2)).scale(g2, g2_err),
        1 - g2_frac * cert["rho_2p_Q"],
        label="W11_2",
    )

    PHI2 = Col(np.zeros_like(W01.x), 0.0)
    for sm, cm in [(0, c0), (1, c1p), (2, c2p)]:
        if cm.n and (c01_12_DF[sm] != 0.0 or c01_12_FD[sm] != 0.0):
            F_1m = F10_W01 if sm == 0 else (F12_W01 if sm == 2 else F_ball(c1m, cm, W01, TX=TW01))
            D_1m = D_ball(c1m, cm, W01)
            term = Col(np.zeros_like(W01.x), 0.0)
            if c01_12_DF[sm] != 0.0:
                term = term + D_ball(cm, c1m, F_1m).scale(c01_12_DF[sm], 0.0)
            if c01_12_FD[sm] != 0.0:
                term = term - F_ball(cm, c1m, D_1m).scale(c01_12_FD[sm], 0.0)
            PHI2 = PHI2 + term.scale(inv_lam_mid, inv_lam_err)

    sc_2g, e_sc_2g = mul_c(2.0 * g, 2.0 * g_err, inv_lam_mid, inv_lam_err)
    sc_g12_0, e_sc_g12_0 = mul_c(*mul_c(g, g_err, *c11_12[0]), inv_lam_mid, inv_lam_err)
    sc_g12_2, e_sc_g12_2 = mul_c(*mul_c(g, g_err, *c11_12[2]), inv_lam_mid, inv_lam_err)
    RHS_12 = (
        W01.scale(-2.0 * mu1_x, 2.0 * mu1_e)
        + F_ball(c0, c1m, W02).scale(sc_2g, e_sc_2g)
        + F_ball(c0, c1m, W11_0).scale(sc_g12_0, e_sc_g12_0)
        + F_ball(c2p, c1m, W11_2).scale(sc_g12_2, e_sc_g12_2)
        + PHI2.scale(g, g_err)
    )
    W12 = cert_solve(c1m, g, g_err, RHS_12, 1 - gam_frac * cert["rho_1m_Q"], label="W12")

    W_COMM = cert_solve(c1m, g2, g2_err, F01_U0, 1 - g2_frac * cert["rho_1m_Q"], label="W_COMM")

    T_12 = U0.ip(F_ball(c1m, c0, W12)).scale(sc_02, e_sc_02)
    T_11_0 = U0.ip(act(c0, W11_0, True).scale(inv_lam_mid, inv_lam_err)).scale(s2r3, e2r3)
    F21_W11 = F_ball(c2p, c1m, W11_2)
    D21_W11 = D_ball(c2p, c1m, W11_2)
    sc_11_22, e_sc_11_22 = mul_c(*c11_22[2], inv_lam_mid, inv_lam_err)
    T_11_2 = U0.ip(D_ball(c1m, c0, F21_W11) - F_ball(c1m, c0, D21_W11)).scale(sc_11_22, e_sc_11_22)
    sc_comm_1, e_sc_comm_1 = mul_c(1.5 * g2, 1.5 * g2_err, inv_lam_mid, inv_lam_err)
    sc_comm, e_sc_comm = mul_c(sc_comm_1, e_sc_comm_1, inv_lam_mid, inv_lam_err)
    T_COMM = F01_U0.ip(W_COMM).scale(sc_comm, e_sc_comm)

    MU1_SQ = MU1.scale(mu1_x, mu1_e)
    V_INF = (T_12 + T_11_0 + T_11_2 - MU1_SQ + T_COMM).scale(4.0, 0.0)
    if trace is not None:
        def _ball(b_obj):
            return [str(F(float(np.ravel(b_obj.x)[0]))), str(F(float(np.ravel(b_obj.e)[0])))]
        trace["terms"] = {
            "MU1": _ball(MU1),
            "MU1_SQ": _ball(MU1_SQ),
            "T_12": _ball(T_12),
            "T_11_0": _ball(T_11_0),
            "T_11_2": _ball(T_11_2),
            "T_COMM": _ball(T_COMM),
            "V_INF": _ball(V_INF),
        }

    mu1_rad = F(mu1_e) * F(1001, 1000)
    V_rad = F(float(np.ravel(V_INF.e)[0])) * F(1001, 1000)
    mu1_I = (F(mu1_x) - mu1_rad, F(mu1_x) + mu1_rad)
    V_I = (F(float(np.ravel(V_INF.x)[0])) - V_rad, F(float(np.ravel(V_INF.x)[0])) + V_rad)
    O_inf_l = 6 + 2 * mu1_I[0]
    O_inf_r = 6 + 2 * mu1_I[1]
    log(
        f"SU(2) 2-copy resolvent gam={gam_frac} ({round(time.perf_counter() - t_start, 2)}s):",
        f"<O_inf> in [{((O_inf_l * 10**9) // 1) / 10**9:.9f}, {-((-O_inf_r * 10**9) // 1) / 10**9:.9f}]",
        f"V_inf in [{((V_I[0] * 10**3) // 1) / 10**3:.3f}, {-((-V_I[1] * 10**3) // 1) / 10**3:.3f}]",
    )
    return mu1_I, V_I


def upper(lo, branches, cert):
    """Exact directed-rational Part II upper bound via Pure Bijl-Feynman + Jensen RP."""
    recouple_2copy_check()
    gam = Q(992, 1000)
    mu1_I, V_I = cert_su2_resolvent(cert, gam)
    # Release MPS channel references now that resolvent certification is complete
    cert["t"].maps.clear()
    links.cache_clear()
    gc.collect()

    rho_T = q_up(cert["rho_T_Q"])
    assert 0 < rho_T < gam < 1
    q_rat = q_up(Q(cert["q"]) / cert["lam0_l_Q"])
    p_rat = q_up(Q(cert["p"]) / cert["lam0_l_Q"])
    kap1 = q_up(2 * cert["G_ub_Q"] / cert["lam0_l_Q"])
    kap2 = q_up(4 * cert["G_ub_Q"] / cert["lam0_l_Q"])
    assert kap1 >= 2 and kap1 * kap1 >= kap2
    sig = q_up(gam * rho_T)
    assert sig < 1

    mu1_l, mu1_r = q_dn(mu1_I[0]), q_up(mu1_I[1])
    mu1_ub = max(abs(mu1_l), abs(mu1_r))
    V_inf_ub = q_up(V_I[1])
    t_max = K + A0 / (N0 * N0)
    c_inf = Q(2147, 2000)
    n_ret, n_mid, n_low = cert["n_ret"], cert["n_mid"], cert["n_low"]
    records = cert["records"]
    q_cut, p_cut = cert["q"], cert["p"]

    def tau_E(k):
        return q_up(n_ret * q_pow(rho_T, k, True) + n_mid * q_pow(q_rat, k, True) + n_low * q_pow(p_rat, k, True))

    branch_his = []
    for br_idx, (n_start, grid_rows, times, U_tail) in enumerate(branches):
        # 1. Exact rational centered staircase cumulative errors from grid_rows + exact infinite tail
        chosen = []
        started = False
        for i in range(len(grid_rows) - 1):
            w_i, row_i = grid_rows[i]
            w_n, row_n = grid_rows[i + 1]
            if w_i < 800:
                continue
            started = True
            best_se = None
            for h in range(len(times)):
                p_v, s_v = row_i[h]
                pn, sn = row_n[h]
                if min(p_v, s_v, pn, sn) <= Q(1, 2):
                    continue
                r2_i, t2_i = across(p_v, s_v, Q(4, 3), True)
                r2_n, t2_n = across(pn, sn, Q(4, 3), True)
                if min(r2_i, t2_i, r2_n, t2_n) <= Q(1, 4):
                    continue
                a2_i, b2_i = inv_bound(r2_i), inv_bound(t2_i)
                a2_n, b2_n = inv_bound(r2_n), inv_bound(t2_n)
                ds_i = q_up(b2_i * b2_i / 3)
                ds_n = q_up(b2_n * b2_n / 3)
                se = q_up(
                    Q(1, 2) * (rp(ds_i, Q(1, 2), True) + ds_i + rp(ds_n, Q(1, 2), True) + ds_n)
                    + (a2_i * a2_i + a2_n * a2_n) / 3
                )
                if best_se is None or se < best_se:
                    best_se = se
            assert best_se is not None, f"No valid staircase step at w={w_i}"
            chosen.append((w_i, best_se))
        assert started and len(chosen) > 0

        # Exact 3-step + geometric majorant for the infinite iteration tail starting at U_tail <= 10^-6
        assert 0 < U_tail <= Q(1, 10**6)
        U_seq = [q_up(U_tail)]
        for _ in range(3):
            U_seq.append(q_up(rp(U_seq[-1], Q(107, 100), True)))
        tail_sum = Q(0)
        for u_m in U_seq[:3]:
            tail_sum = q_up(tail_sum + rp(u_m / 300, Q(1, 2), True) + u_m / 300 + (1 + c_inf * c_inf) * u_m * u_m / 3)
        U3 = U_seq[3]
        q3 = q_up(rp(U3, Q(7, 200), True))
        assert 0 < q3 < 1
        tail_sum = q_up(
            tail_sum
            + rp(U3 / 300, Q(1, 2), True) / (1 - q3)
            + (U3 / 300) / (1 - q3 * q3)
            + ((1 + c_inf * c_inf) * U3 * U3 / 3) / (1 - q_pow(q3, 4, True))
        )

        cum = {}
        run_s = tail_sum
        for w_i, se in reversed(chosen):
            run_s = q_up(run_s + se)
            cum[w_i] = run_s

        # 2. Scan candidate grid widths w in exact directed rational arithmetic
        best_bf = None
        best_meta = None
        for w, cerr in cum.items():
            assert w % 2 == 0
            L = 2 * w
            if L < 1600 or L > 5000:
                continue
            R = w  # R is even and R <= w (satisfies Theorem 1: R = 2m <= w!)
            eta_Z = tau_E(L)
            if eta_Z >= Q(1, 100):
                continue

            # Exact periodic-ring MPS energy deficit and variance from certified spectral records
            z_L, y_L, u_L = eval_moments(records, q_cut, p_cut, [L])[L]
            assert z_L.l > 0 and u_L.r > 0
            y_over_z_ub = Q(y_L.r, z_L.l if y_L.r >= 0 else z_L.r)
            mu_H_ub = q_up(y_over_z_ub + Q(L) * A0 / (N0 * N0))
            v_ub = q_up(Q(u_L.r, z_L.l))
            assert mu_H_ub > 0 and v_ub > 0
            q_lin = q_up(mu_H_ub / lo)
            if q_lin >= Q(1, 2):
                continue
            disc_arg = 1 - 4 * v_ub / (lo * lo)
            if disc_arg <= 0:
                continue
            q_quad = q_up((2 * v_ub / (lo * lo)) / (1 + rp(disc_arg, Q(1, 2), False)))
            q_ub = min(q_lin, q_quad)
            p0_lb = 1 - q_ub
            assert 0 < q_ub < Q(1, 2) and p0_lb > Q(1, 2)

            # Exact sharp periodic-ring remainder 4 * Delta_fin(L, gam) (all terms monotone increasing in rho_T)
            gam_L = q_pow(gam, L, True)
            gam_Lm1 = q_pow(gam, L - 1, True)
            gam_Lm2 = q_pow(gam, L - 2, True)
            gam_2L = q_pow(gam, 2 * L, True)
            gam_2Lm2 = q_pow(gam, 2 * L - 2, True)
            rho_T_Lm1 = q_pow(rho_T, L - 1, True)
            rho_T_Lm3 = q_pow(rho_T, L - 3, True)
            sig_Lm2 = q_pow(sig, L - 2, True)
            sig_Lm3 = q_pow(sig, L - 3, True)
            g_over_1mg = gam / (1 - gam)
            inv_1ms = 1 / (1 - sig)
            inv_gmrt = 1 / (gam - rho_T)
            inv_1mrtg = 1 / (1 - rho_T / gam)
            kap1_2 = q_up(kap1 * kap1)
            kap1_4 = q_up(kap1_2 * kap1_2)

            eps_mu = q_up(
                (
                    mu1_ub * eta_Z
                    + 3 * kap1_2 * (gam_L * rho_T_Lm1 * inv_1ms + (L - 1) * gam_Lm1 + g_over_1mg * tau_E(L - 2))
                )
                / (1 - eta_Z)
            )
            e_p0 = q_up(9 * kap1_4 * L * g_over_1mg * g_over_1mg * tau_E(L - 4))
            e_p2_m2 = q_up(12 * gam_2L / (1 - gam * gam) + 12 * (L - 1) * gam_L)
            e_p2_5a = q_up(
                9 * kap1_4 * gam * gam * sig_Lm3 * ((L - 1) ** 2 * inv_1ms + 2 * (L - 1) * inv_1ms**2 + 2 * inv_1ms**3)
            )
            e_p2_5b = q_up(
                9 * kap1_4 * L * (2 * gam * inv_1ms * gam_L * inv_gmrt + (gam_L * inv_gmrt) ** 2)
            )
            e_p2_5c_m = q_up(
                (12 * kap1_4 / (1 - gam * gam))
                * (gam_2Lm2 * inv_1mrtg**2 + gam**4 * sig_Lm2 * (L * inv_1ms + inv_1ms**2))
            )
            e_p2_5c_w = q_up(24 * kap1_4 * L * gam_Lm2 * inv_1mrtg**2)
            # Explicit verification of the corrected 3-site double-insertion count allowance
            C_dbl = q_up(2 + 2 * kap1_2 * inv_gmrt)
            e_p2_5c_double = q_up(3 * C_dbl * C_dbl * gam_L * (L + gam_L / (1 - gam * gam)))
            assert e_p2_5c_double <= e_p2_5c_w
            e_p1_m = q_up(
                18
                * kap1_4
                * (
                    g_over_1mg**2 * rho_T_Lm3 / (1 - rho_T)
                    + g_over_1mg * gam**3 * sig_Lm3 * (L * inv_1ms + inv_1ms**2)
                )
            )
            e_p1_w = q_up(54 * kap1_4 * L * g_over_1mg * gam_Lm2 * (inv_gmrt + 2))
            E_sum = q_up(e_p0 + e_p2_m2 + e_p2_5a + e_p2_5b + e_p2_5c_m + e_p2_5c_w + e_p1_m + e_p1_w)
            dfin = q_up(
                (E_sum + (V_inf_ub / 4 + L * mu1_ub * mu1_ub) * eta_Z) / (1 - eta_Z)
                + L * (2 * mu1_ub * eps_mu + eps_mu * eps_mu)
            )
            denom_per = 1 - gam_L
            assert denom_per > 0
            V_L_ub = q_up((V_inf_ub + 4 * dfin) / (denom_per * denom_per))

            # Finite-R operator O_{gam, R}: exact mean lower bound, std upper bound, exact operator norm
            gam_R_up = q_pow(gam, R, True)
            gam_R_dn = q_pow(gam, R, False)
            gam_2R_up = q_pow(gam, 2 * R, True)
            gam_2R_dn = q_pow(gam, 2 * R, False)
            assert mu1_l - eps_mu > 0
            mu_R_lb = q_dn(6 + 2 * (mu1_l - eps_mu) - 6 * gam_2R_up - 12 * (1 + gam) * gam_R_up / (1 - gam))
            if mu_R_lb <= 6:
                continue
            sig_R_ub = q_up(rp(V_L_ub / L, Q(1, 2), True) + 10 * (1 + gam) * gam_R_up / (1 - gam))
            M_op = q_up(
                8 * (1 + gam * gam) * (1 - gam_R_dn) * (1 - gam_R_dn) / (1 - gam * gam) + 4 * (1 - gam_2R_dn)
            )

            # Exact 2x2 PSD overlap lower bound on <Omega_L | O_{gam, R} | Omega_L>
            fac_lb = q_dn(rp(p0_lb, Q(1, 2), False) - (sig_R_ub / mu_R_lb) * rp(q_ub, Q(1, 2), True))
            if fac_lb <= 0:
                continue
            Phi_L_lb = q_dn(mu_R_lb * fac_lb * fac_lb)

            # Spatial-Purity Correlation Transfer staircase to thermodynamic limit omega(O_{gam, R})
            Phi_inf_lb = q_dn(Phi_L_lb - M_op * cerr)
            trunc_err = q_up(6 * gam_2R_up + 2 * t_max * (1 + gam) * gam_R_up / (1 - gam))
            Phi_full_lb = q_dn(Phi_inf_lb - trunc_err)
            if Phi_full_lb <= 6:
                continue

            # 1-Line Jensen Reflection-Positivity boost + Pure Bijl-Feynman variational bound
            ybar = q_dn((Phi_full_lb - 6) / (2 * gam * t_max))
            if ybar <= 0 or (1 - gam) * ybar >= 1:
                continue
            D_inf_lb = q_dn(6 + 2 * t_max * (gam * ybar) / (1 - (1 - gam) * ybar))
            bf_ub = q_up(4 * t_max / D_inf_lb)
            if best_bf is None or bf_ub < best_bf:
                best_bf = bf_ub
                best_meta = (L, R, p0_lb, 4 * dfin, M_op * cerr, trunc_err, D_inf_lb, bf_ub)

        assert best_bf is not None
        p0_fl = ((best_meta[2] * 10**4) // 1) / 10**4
        dfin_cl = (-((-best_meta[3] * 10) // 1)) / 10
        stair_cl = (-((-best_meta[4] * 10**3) // 1)) / 10**3
        trunc_cl = (-((-best_meta[5] * 10**3) // 1)) / 10**3
        D_fl = ((best_meta[6] * 10**3) // 1) / 10**3
        bf_cl = (-((-best_meta[7] * 10**6) // 1)) / 10**6
        log(
            f"Upper branch {br_idx + 1} (n0={n_start}): BF<={bf_cl:.6f} @ L={best_meta[0]}, R={best_meta[1]},",
            f"p0>={p0_fl:.4f}, 4*dfin<={dfin_cl:.1f}, stair<={stair_cl:.3f}, trunc<={trunc_cl:.3f}, D_inf>={D_fl:.3f}",
        )
        branch_his.append(best_bf)

    worst_hi = max(branch_his)
    hi = Q(-((-10**5 * worst_hi) // 1), 10**5)
    assert hi >= worst_hi and lo < hi
    worst_cl = (-((-worst_hi * 10**6) // 1)) / 10**6
    log(f"Certified exact rational upper bound: {hi} = {float(hi):.6f} (directed worst-branch ceil {worst_cl:.6f})")
    return hi


if __name__ == "__main__":
    cert = energies()
    lo, branches = tail(577, *cap_check(*heat()))
    gc.collect()
    hi = upper(lo, branches, cert)
    assert lo < hi
    print(json.dumps({"interval": [str(lo), str(hi)]}))
