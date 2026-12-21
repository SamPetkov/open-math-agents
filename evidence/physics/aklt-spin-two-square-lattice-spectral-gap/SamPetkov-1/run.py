"""Certified spectral gap enclosure for the spin-2 AKLT model on the square lattice.

Author: Samuil Petkov

Self-contained exact-arithmetic verifier (Python 3.12 + NumPy, zero network, zero disk I/O).
All certification checks are fail-closed via `check()` and execute even under `python3 -O`.
Prints {"interval": [lo, hi]} as exact rational/decimal strings on the final stdout line.
"""

import gc
import json
import math
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, pairwise, product
from math import ceil, comb, factorial, floor, gcd, lcm

import numpy as np


def check(cond, msg=""):
    """Fail-closed runtime verification gate (never bypassed by -O)."""
    if not cond:
        raise RuntimeError(f"Certification check failed: {msg}")


# =============================================================================
# 1. Exact rational series helpers & elementary bounds
# =============================================================================

E_UP = F(2718282, 10**6)  # verified e < E_UP below


def series_lo(x, n=28):
    """Strict lower bound on exp(x) for x >= 0 via truncated Taylor series."""
    x = F(x)
    check(x >= 0, "series_lo requires x >= 0")
    return sum(x**j / factorial(j) for j in range(n + 1))


def series_hi(x, n=20):
    """Strict upper bound on exp(x) for 0 <= x < 1 via Taylor series + geometric tail."""
    x = F(x)
    check(0 <= x < 1, "series_hi requires 0 <= x < 1")
    return sum(x**j / factorial(j) for j in range(n + 1)) + F(n + 2, (n + 1) * factorial(n + 1)) * (x ** (n + 1))


def mean_bound(a, b, c):
    """Exact aligned three-factor mean-norm upper bound m(a, b, c)."""
    a, b, c = map(F, (a, b, c))
    return ((a + b + c) / 3 + a * b * c / 5) / (1 + (a * b + b * c + c * a) / 3)


def certify_log_ratio(hi, lo, digits=10000):
    """Certify a rational upper bound r on log(hi / lo) via hi < lo * series_lo(r)."""
    hi, lo = F(hi), F(lo)
    check(hi >= lo > 0, "certify_log_ratio domain")
    if hi == lo:
        return F(0)
    est = ceil(math.log(float(hi / lo)) * digits)
    for k in range(est, est + 20):
        r = F(k, digits)
        if hi < lo * series_lo(r, 28):
            return r
    raise RuntimeError(f"Failed to certify log({hi}/{lo})")


# =============================================================================
# 2. Five-spin quantum star spectral gap (exact Bareiss PSD on Sz = 0)
# =============================================================================


def bareiss_psd(m):
    """Exact integer Bareiss elimination certifying positive semidefiniteness."""
    a = m.tolist()
    last, rank = 1, 0
    for i, row in enumerate(a):
        b = row[i]
        check(b >= 0, f"Bareiss negative pivot {b} at row {i}")
        if b == 0:
            check(not any(row[i:]), f"Bareiss zero pivot with nonzero row {i}")
            continue
        rank += 1
        for j in range(i + 1, len(a)):
            r = a[j]
            off = row[j]
            for k in range(j, len(a)):
                u, v = divmod(b * r[k] - off * row[k], last)
                check(v == 0, "Bareiss non-exact integer division")
                r[k] = u
        last = b
    return rank


def star():
    """Certify 5-spin star spectral gap s >= 13/280 on the 381-dim Sz = 0 subspace."""
    states = [t for t in product(range(5), repeat=5) if sum(t) == 10]
    ind = {s: i for i, s in enumerate(states)}
    n = len(states)
    check(n == 381, "star state count")
    a = np.ones(n, dtype=np.int64)
    B = np.zeros((n, n), dtype=np.int64)
    for i, s in enumerate(states):
        for r in s:
            a[i] *= comb(4, r)
        for j in range(1, 5):
            k = s[0] + s[j]
            v, rem = divmod(280 * comb(4, s[0]) * comb(4, s[j]), comb(8, k))
            check(rem == 0, "star matrix divisibility")
            for d in range(max(0, k - 4), min(4, k) + 1):
                t = list(s)
                t[0], t[j] = d, k - d
                B[ind[tuple(t)], i] += v
    check(int(B.min()) >= 0 and bool((B.sum(axis=1) == 1120).all()), "star B bounds")
    check(bool((a[:, None] * B == a * B.T).all()), "star detailed balance")
    check((1120**2 + 13 * 1120) * (6**5) * n * n < (1 << 63), "star int64 range")
    mat = a[:, None] * (B @ B - 13 * B)
    check(bool((mat.T == mat).all()), "star symmetry")
    sw1 = np.array([ind[x, z, y, t, w] for x, y, z, t, w in states])
    sw2 = np.array([ind[x, y, z, w, t] for x, y, z, t, w in states])
    for p in (sw1, sw2):
        check(bool((mat[p][:, p] == mat).all()), "star C2xC2 invariance")
    total, rank = 0, 0
    for s_ch, t_ch in product((-1, 1), repeat=2):
        rows = []
        for i in range(n):
            ids = [i, sw1[i], sw2[i], sw2[sw1[i]]]
            if min(ids) != i:
                continue
            v = np.zeros(n, dtype=np.int64)
            for j, w in zip(ids, (1, s_ch, t_ch, s_ch * t_ch)):
                v[j] += w
            if v.any():
                rows.append(v)
        L = np.asarray(rows, dtype=np.int64)
        # Entry magnitude check before sector matmul:
        check(int(np.abs(L).sum(axis=1).max()) <= 4, "star char row L1")
        sub = L @ mat @ L.T
        check(bool((sub == sub.T).all()), "star sector symmetry")
        r = bareiss_psd(sub)
        total += len(L)
        rank += r
    check(total == 381 and rank == 337, f"star total={total}, rank={rank}")
    print("star certified: s >= 13/280, dim=381, rank=337", flush=True)


# =============================================================================
# 3. Exact sphere integration & certified PSD tests (int64 + 40-bit split-BLAS)
# =============================================================================

CONJ = (0, 1, 3, 2)
DENOM = (1, 1, 2, 2)


def peak(x):
    return int(np.max(np.abs(x)))


@lru_cache(None)
def sphere(status, z, u, v):
    if u != v or z % 2:
        return F(0)
    if z == u == 0:
        return F(1)
    check(status in (1, 2) and z + u + v <= 4, "sphere moment domain")
    return (1 if status == 1 else F(3, 5)) * sum(
        F((-1) ** i * comb(u, i), z + 2 * i + 1) for i in range(u + 1)
    )


def chain(A, B):
    check(A.shape[-1] == B.shape[-2], "chain shape")
    check(peak(A) * peak(B) * A.shape[-1] < (1 << 63), "chain int64 overflow")
    return (A[:, None] @ B[None, :]).reshape(-1, A.shape[-2], B.shape[-1])


def positive_30(matrix):
    """Exact int64 Gershgorin PD certificate on symmetric int64 matrix (30-bit rounded)."""
    d = len(matrix)
    check(matrix.shape == (d, d) and bool((matrix == matrix.T).all()), "pos30 sym")
    h = peak(matrix)
    check(h > 0, "pos30 nonzero")
    scale = h // (1 << 30) + 1
    q, r = np.divmod(matrix, scale)
    a = (q + (2 * r > scale)).astype(np.int64)
    check(peak(a) <= (1 << 30), "pos30 a bound")
    if d == 1:
        check(int(matrix[0, 0]) > 0, "pos30 dim1")
        return True
    mat = matrix.astype(np.float64) / h
    try:
        trial = np.linalg.inv(np.linalg.cholesky(mat)).T
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(trial).all():
        return False
    t = np.rint(trial * (56000.0 / np.abs(trial).sum(axis=0).max())).astype(np.int64)
    check(int(t.min()) >= -60000 and int(t.max()) <= 60000, "pos30 t range")
    norms = np.abs(t).sum(axis=0)
    check(int(norms.max()) <= 60000, "pos30 t norm")
    check(60000**2 * (1 << 30) < (1 << 63), "pos30 int64 matmul")
    g = t.T @ (a @ t)
    check(bool((g == g.T).all()), "pos30 g sym")
    allnorms = int(norms.sum())
    for i, row in enumerate(g.tolist()):
        margin = 2 * row[i] - sum(map(abs, row))
        cost = int(norms[i]) * allnorms
        if 2 * margin <= cost:
            return False
    return True


def exact_matmul_split_blas(A, B):
    """Exact int64 matrix product A @ B via base-2^16 split IEEE-754 float64 DGEMM.
    Proves every intermediate partial sum has absolute value < 2^52 regardless of summation order,
    hence every operation is bit-for-bit exact in IEEE-754 binary64."""
    base = 1 << 16
    check(peak(B) < (1 << 20), "split_blas B peak")
    max_b_l1 = int(np.abs(B).sum(axis=0).max())
    A0 = A & (base - 1)
    rem = A >> 16
    A1 = rem & (base - 1)
    A2 = rem >> 16
    check(bool((A == A0 + (A1 << 16) + (A2 << 32)).all()), "split_blas A recon")
    Bf = B.astype(np.float64)
    res = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
    acc_bound = 0
    for shift, Ak in ((0, A0), (16, A1), (32, A2)):
        pk = peak(Ak)
        if pk == 0:
            continue
        check(pk * max_b_l1 < (1 << 52), "split_blas IEEE-754 exactness bound")
        acc_bound += (pk * max_b_l1) << shift
        check(acc_bound < (1 << 62), "split_blas int64 accumulation bound")
        pf = Ak.astype(np.float64) @ Bf
        pi = pf.astype(np.int64)
        check(bool((pf == pi.astype(np.float64)).all()), "split_blas integrality")
        res += pi << shift
    return res


def positive_40_from_rounded(a, d):
    """Exact certified PD test on symmetric int64 matrix `a` with |a| <= 2^40 and |a - M/scale| <= 1/2."""
    check(a.shape == (d, d) and bool((a == a.T).all()), "pos40 sym")
    h = peak(a)
    check(0 < h <= (1 << 40), "pos40 peak")
    mat = a.astype(np.float64) / h
    try:
        trial = np.linalg.inv(np.linalg.cholesky(mat)).T
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(trial).all():
        return False
    scale_t = min(500000.0 / np.abs(trial).sum(axis=0).max(), 200000.0 / np.abs(trial).max())
    t = np.rint(trial * scale_t).astype(np.int64)
    norms = np.abs(t).sum(axis=0)
    max_t_l1 = int(norms.max())
    check(max_t_l1 <= 520000 and peak(t) <= 210000, "pos40 T bounds")
    check(h * max_t_l1 < (1 << 62), "pos40 C bound")
    C = exact_matmul_split_blas(a, t)
    # Split C (|C| < 2^62) into four 16-bit limbs for exact T^T @ C:
    base = 1 << 16
    C0 = C & (base - 1)
    r1 = C >> 16
    C1 = r1 & (base - 1)
    r2 = r1 >> 16
    C2 = r2 & (base - 1)
    C3 = r2 >> 16
    check(bool((C == C0 + (C1 << 16) + (C2 << 32) + (C3 << 48)).all()), "pos40 C recon")
    Tf = t.T.astype(np.float64)
    parts = []
    for shift, Ck in ((0, C0), (16, C1), (32, C2), (48, C3)):
        pk = peak(Ck)
        if pk == 0:
            continue
        check(max_t_l1 * pk < (1 << 52), "pos40 IEEE-754 exactness bound2")
        pf = Tf @ Ck.astype(np.float64)
        pi = pf.astype(np.int64)
        check(bool((pf == pi.astype(np.float64)).all()), "pos40 integrality2")
        parts.append((shift, pi))
    allnorms = int(norms.sum())
    # Exact Python-int Gershgorin check (with symmetry check against diagonal/row):
    for i in range(d):
        row = [0] * d
        for shift, pi in parts:
            prow = pi[i].tolist()
            if shift == 0:
                for j in range(d):
                    row[j] += prow[j]
            else:
                for j in range(d):
                    row[j] += prow[j] << shift
        margin = 2 * row[i] - sum(map(abs, row))
        cost = int(norms[i]) * allnorms
        if 2 * margin <= cost:
            return False
    return True


def round_3limb_pow2(c2, c1, c0, base_bits=21, target_bits=39):
    """Carry-propagate exact M = c2*B^2 + c1*B + c0 (B = 2^base_bits) and round M / 2^shift
    to int64 `a` with |a| <= 2^(target_bits+1) and exact error |a - M / 2^shift| <= 1/2."""
    B = 1 << base_bits
    q0, r0 = np.divmod(c0, B)
    c1 = c1 + q0
    c0 = r0
    q1, r1 = np.divmod(c1, B)
    c2 = c2 + q1
    c1 = r1
    check(int(c0.min()) >= 0 and int(c0.max()) < B, "3limb c0")
    check(int(c1.min()) >= 0 and int(c1.max()) < B, "3limb c1")
    max_c2 = peak(c2)
    peak_hi = (max_c2 + 1) * (B * B)
    shift = max(0, peak_hi.bit_length() - target_bits)
    if shift == 0:
        a = c2 * (B * B) + c1 * B + c0
    elif shift < base_bits:
        half = 1 << (shift - 1)
        a = (c2 << (2 * base_bits - shift)) + (c1 << (base_bits - shift)) + ((c0 + half) >> shift)
    elif shift < 2 * base_bits:
        s1 = shift - base_bits
        if s1 == 0:
            a = (c2 << base_bits) + c1 + (c0 >= (B >> 1)).astype(np.int64)
        else:
            half1 = 1 << (s1 - 1)
            a = (c2 << (2 * base_bits - shift)) + ((c1 + half1) >> s1)
    else:
        s2 = shift - 2 * base_bits
        if s2 == 0:
            a = c2 + (c1 >= (B >> 1)).astype(np.int64)
        else:
            half2 = 1 << (s2 - 1)
            a = (c2 + half2) >> s2
    check(peak(a) <= (1 << (target_bits + 1)), "3limb rounded peak")
    return a.astype(np.int64), shift


# =============================================================================
# 4. Local (H1) verification (7,962 templates at c_s = 961/1000, c_t = 187/200)
# =============================================================================


def mirror(pattern):
    exit_id, status, ring, tip = pattern
    return (
        (4 - exit_id) % 8,
        tuple(status[(4 - i) % 8] for i in range(8)),
        tuple(ring[(3 - i) % 8] for i in range(8)),
        tuple(tip[(4 - i) % 8] for i in range(8)),
    )


def patterns():
    possible = (0, 1, 2, 4, 7)
    answer = set()
    for east, north, west, south in product(possible, possible, possible, (0, 3, 5, 6)):
        live = [east, 0, north, 0, west, 0, south, 0]
        tip = tuple(int(bool(r & 4)) for r in live)
        fixed = [0 if r == 0 else 1 if r == 7 else 2 for r in live]
        choices = []
        for i in (1, 3, 5, 7):
            a, b = live[i - 1], live[(i + 1) % 8]
            pair = (int(bool(a & 2)), int(bool(b & 1)))
            opts = [(0, 0, 0)]
            if any(pair):
                opts.append((2, *pair))
                if (not a or pair[0]) and (not b or pair[1]):
                    opts.append((1, *pair))
            choices.append(opts)
        for decisions in product(*choices):
            kinds = fixed[::]
            links = [0] * 8
            for i, (s, a, b) in zip((1, 3, 5, 7), decisions):
                kinds[i] = s
                links[i - 1], links[i] = a, b
            if not (links[5] or links[6] or tip[6]):
                kinds[6] = 0
            for j in (0, 2, 4):
                if kinds[j]:
                    rec = (j, tuple(kinds), tuple(links), tip)
                    answer.add(min(rec, mirror(rec)))
    check(len(answer) == 7962 and sum(p[0] == 2 for p in answer) == 2696, "H1 pattern count")
    return sorted(answer)


def incoming(status, left, right, center, external, amp):
    prodlist = [
        [(0, F(1)), (1, (1 - 2 * a) * amp)] if a == b else [(2 if a else 3, amp)]
        for a, b in external
    ]
    result = F(0)
    for terms in product(*prodlist):
        d = [CONJ[left], right, center]
        val = F(1, DENOM[left])
        for x, weight in terms:
            d.append(x)
            val *= weight
        result += val * sphere(status, d.count(1), d.count(2), d.count(3))
    return result


def terminal_site(status, left, right, a, b, sign):
    r = sign * F(1, 2 if status == 1 else 3)
    if left == right == 0:
        return F(int(a == b))
    d = CONJ[left] if left else right
    if d == 1:
        return (1 - 2 * a) * r * int(a == b)
    return 2 * r * int((a, b) == ((0, 1) if d == 2 else (1, 0))) / DENOM[left]


@lru_cache(None)
def factor(status, dl, dr, axial, center, tip, sign, reduce):
    leaf = bool(status and not axial and dl + dr == 1 and reduce)
    count = tip if axial else (1 if leaf else 2) if status else 0
    basis = list(product((0, 1), repeat=count))
    if count == 2 and status == 1:
        basis.remove((1, 0))
    dim = len(basis)
    vals = []
    for h in range(4 if center else 1):
        for a, b in product(basis, repeat=2):
            for l, r in product(range(1 + 3 * dl), range(1 + 3 * dr)):
                if leaf:
                    val = terminal_site(status, l, r, a[0], b[0], sign)
                else:
                    amp = sign * (F(3, 5) if tip else 1)
                    val = incoming(status, l, r, h, zip(a, b), amp)
                vals.append(val)
    scale = lcm(*(v.denominator for v in vals))
    scaled = [scale * x for x in vals]
    check(all(v.denominator == 1 and abs(v) <= 200 for v in scaled), "factor int range")
    arr = np.array([int(v) for v in scaled], dtype=np.int64)
    return (tuple(sum(a) for a in basis), count, arr.reshape((-1, dim * dim, 1 + 3 * dl, 1 + 3 * dr)))


@lru_cache(None)
def block_indices(rows, split_k=4):
    dims = [len(x) for x in rows]
    n = sum(max(x) for x in rows)
    reps = [
        z for z in product(*[range(d) for d in dims])
        if sum(row[i] for row, i in zip(rows, z)) == n // 2
    ]
    t = np.array(reps, dtype=np.int32).T

    def encode(lo, hi):
        code = np.zeros((len(reps), len(reps)), np.int32)
        cap = 1
        for k in range(lo, hi):
            code = code * (dims[k] ** 2) + t[k, :, None] * dims[k] + t[k, None, :]
            cap *= dims[k] ** 2
        check(cap < (1 << 31), "block_indices int32 range")
        return code.ravel()

    return encode(0, split_k), encode(split_k, len(rows)), len(reps)


def integral(pat, inversions, reduce):
    out, status, links, tips = pat
    pieces = [
        factor(
            a, links[i - 1], links[i], i % 2 == 0, bool(a and i in (0, 2, 4)),
            tips[i], -1 if (inversions >> i) & 1 else 1, reduce,
        )
        for i, a in enumerate(status)
    ]
    check(sum(item[1] for item in pieces) <= 11, "H1 qubit cap")
    ix, iy, d = block_indices(tuple(item[0] for item in pieces), 4)
    t = [item[2] for item in pieces]
    pp, qq = (961, 1000) if out == 2 else (187, 200)
    terms = [((0, 0, 0), 30 * (qq - pp))]
    for i, j in ((0, 2), (0, 4), (2, 4)):
        if not (status[i] and status[j]):
            continue
        wt = 5 * qq - (0 if out in (i, j) else 3 * pp)
        for c in (1, 2, 3):
            h = [0, 0, 0]
            h[i // 2], h[j // 2] = c, CONJ[c]
            terms.append((tuple(h), wt * (2 // DENOM[c])))
    pairs = [[chain(m, t[i + 1][0]) for m in t[i]] for i in range(0, 8, 2)]
    ls, upper = {}, {}
    for (a, b, c), w in terms:
        left = chain(pairs[0][a], pairs[1][b])
        upper[c] = upper.get(c, 0) + peak(left) * w
        check(upper[c] < (1 << 63), "H1 left sum int64")
        ls[c] = left * w if c not in ls else ls[c] + left * w
    parts, mag = [], 0
    for c, m in ls.items():
        right = chain(pairs[2][c], pairs[3][0])
        left = m.reshape(len(m), -1)
        right = right.transpose(0, 2, 1).reshape(len(right), -1)
        check(left.shape[1] == right.shape[1], "H1 join dim")
        mag += peak(left) * peak(right) * left.shape[1]
        parts.append((left, right))
    check(mag < (1 << 63), "H1 total mag int64")
    result = np.zeros((d * d,), dtype=np.int64)
    for left, right in parts:
        for k in range(0, len(ix), 32768):
            sl = slice(k, k + 32768)
            result[sl] += (left[ix[sl]] * right[iy[sl]]).sum(axis=1)
    result = result.reshape(d, d)
    check(bool((result == result.T).all()), "H1 sym")
    return result


def ring_check():
    choices = (15, 60, 4, 17, 14, 12, 6, 19, 49, 51, 56)
    pats = patterns()
    for k, pat in enumerate(pats):
        for reduce, mask in product((True, False), choices):
            if positive_30(integral(pat, mask, reduce)):
                break
        else:
            raise RuntimeError(f"H1 local inequality failed on pattern {k}: {pat}")
    factor.cache_clear()
    block_indices.cache_clear()
    gc.collect()
    print("H1 local rings certified:", len(pats), flush=True)


# =============================================================================
# 5. Local bridge-deletion patches (14-site, 8-site, 5-site, 4-neighbor ring)
# =============================================================================


def site_value(a, b, arcs, scale):
    alts = [
        [(0, F(1)), (1, (1 - 2 * i) * r)] if i == j else [(2 if i else 3, r)]
        for i, j, r in zip(a, b, scale)
    ]
    w = F(0)
    for terms in product(*alts):
        t = list(arcs)
        val = F(1)
        for z, r in terms:
            t.append(z)
            val *= r
        w += val * sphere(1, t.count(1), t.count(2), t.count(3))
    return w


@lru_cache(None)
def site_tensor_ud(t, left, right, up, down, mark):
    """Exact integer site tensor with separate up/down axes and singlet drop on (1, 1) corners."""
    basis = list(product((0, 1), repeat=len(t)))
    if len(t) == 2 and t[0] == t[1] and abs(t[0]) == 1:
        basis.remove((1, 0))
    shape = (len(basis) ** 2, 4**left, 4**right, 4**up, 4**down, 4**mark)
    vals = []
    for a, b in product(basis, repeat=2):
        for l, r, u_i, d_i, h in product(*(range(z) for z in shape[1:])):
            v = site_value(a, b, (CONJ[l], r, u_i, CONJ[d_i], h), t)
            vals.append(v / (DENOM[l] * DENOM[d_i]))
    D = lcm(*(v.denominator for v in vals))
    scaled = [v * D for v in vals]
    check(all(x.denominator == 1 and abs(x) < 1000000 for x in scaled), "site_tensor range")
    arr = np.array([int(x) for x in scaled], dtype=np.int64).reshape(shape)
    g = int(np.gcd.reduce(arr.ravel()))
    if g > 1:
        arr //= g
    return tuple(sum(a) for a in basis), arr


def certify_14site(name, s_L, r_02, r_21, lo_f, hi_f):
    """Certify lo_f <= A <= hi_f on the 14-site (5x3 minus center) patch via 3-limb exact int64
    + 40-bit order-independent split-BLAS Gershgorin PD test."""
    b_bits = 21
    B = 1 << b_bits
    for label, flip_left, bf, sgn_test in (("lo", True, lo_f, 1), ("hi", False, hi_f, -1)):
        sl = -1 if flip_left else 1
        specs = [
            ((sl * F(1), sl * F(1)), 0, 1, 1, 0, 0),
            ((sl * r_21,),           0, 1, 1, 1, 0),
            ((sl * F(1), sl * F(1)), 0, 1, 0, 1, 0),
            ((sl * s_L,),            1, 0, 1, 0, 1),
            ((),                     1, 1, 1, 1, 0),
            ((sl * F(1),),           1, 1, 0, 1, 0),
            ((),                     1, 1, 1, 0, 1),
            ((r_02,),                1, 1, 0, 1, 0),
            ((s_L,),                 0, 1, 1, 0, 1),
            ((),                     1, 1, 1, 1, 0),
            ((F(1),),                1, 1, 0, 1, 0),
            ((F(1), F(1)),           1, 0, 1, 0, 0),
            ((r_21,),                1, 0, 1, 1, 0),
            ((F(1), F(1)),           1, 0, 0, 1, 0),
        ]
        sides = [site_tensor_ud(*sp) for sp in specs]
        rows, planes = zip(*sides)

        def col3(b, m, t):
            b0, m0, t0 = b[:, :, :, :, 0, :], m[:, :, :, :, :, 0], t[:, :, :, 0, :, 0]
            check(peak(m0) * peak(t0) * 4 < (1 << 63), "col3 mt")
            mt = np.einsum("alruv,bxyu->ablxryv", m0, t0)
            check(peak(b0) * peak(mt) * 4 < (1 << 63), "col3 bmt")
            res = np.einsum("alrvh,bcijxyv->habclijrxy", b0, mt).reshape(
                b0.shape[-1],
                b0.shape[0] * m0.shape[0] * t0.shape[0],
                b0.shape[1] * m0.shape[1] * t0.shape[1],
                b0.shape[2] * m0.shape[2] * t0.shape[2],
            )
            g = int(np.gcd.reduce(res.ravel()))
            return res // g if g > 1 else res

        def col2(b, t):
            b0, t0 = b[:, :, :, :, 0, :], t[:, :, :, 0, :, 0]
            check(peak(b0) * peak(t0) * 4 < (1 << 63), "col2 bt")
            res = np.einsum("alruh,bxyu->hablxry", b0, t0).reshape(
                b0.shape[-1],
                b0.shape[0] * t0.shape[0],
                b0.shape[1] * t0.shape[1],
                b0.shape[2] * t0.shape[2],
            )
            g = int(np.gcd.reduce(res.ravel()))
            return res // g if g > 1 else res

        Cm2 = col3(planes[0], planes[1], planes[2])[0]
        Cm1 = col3(planes[3], planes[4], planes[5])
        C0 = col2(planes[6], planes[7])
        Cp1 = col3(planes[8], planes[9], planes[10])
        Cp2 = col3(planes[11], planes[12], planes[13])[0]

        tL, tR = [], []
        for m in Cm1:
            check(peak(Cm2) * peak(m) * 64 < (1 << 63), "14site tL")
            tL.append((Cm2[:, 0, :] @ m.transpose(1, 0, 2).reshape(64, -1)).reshape(-1, 16))
        for m in Cp1:
            check(peak(m) * peak(Cp2) * 64 < (1 << 63), "14site tR")
            tR.append((m.reshape(-1, 64) @ Cp2[:, :, 0].T).reshape(m.shape[0], 16, Cp2.shape[0]).transpose(0, 2, 1).reshape(-1, 16))
        gL = gcd(*(int(np.gcd.reduce(x.ravel())) for x in tL))
        if gL > 1:
            tL = [x // gL for x in tL]
        gR = gcd(*(int(np.gcd.reduce(x.ravel())) for x in tR))
        if gR > 1:
            tR = [x // gR for x in tR]

        ix, iy, w = block_indices(rows, 6)
        check(w == 1874, f"14site dim {w}")
        pairs = {(0, 0, 0): 1}
        for f0, g0 in ((0, 1), (1, 2), (0, 2)):
            for k in (1, 2, 3):
                j = [0, 0, 0]
                j[f0], j[g0] = k, CONJ[k]
                pairs[tuple(j)] = 2 // DENOM[k]

        a_coef = 6 * (bf.denominator - bf.numerator)
        b_coef = bf.denominator
        c2 = np.zeros(w * w, dtype=np.int64)
        c1 = np.zeros(w * w, dtype=np.int64)
        c0 = np.zeros(w * w, dtype=np.int64)
        mag2 = mag1 = mag0 = 0
        for (x, y, z), wgt in pairs.items():
            l = tL[x]
            check(peak(C0[y]) * peak(tR[z]) * 16 < (1 << 63), "14site pm")
            pm = np.einsum("aij,bj->abi", C0[y], tR[z]).reshape(-1, 16)
            mult = sgn_test * (a_coef if (x == y == z == 0) else b_coef) * wgt
            if mult == 0:
                continue
            l1, l0 = np.divmod(l, B)
            p1, p0 = np.divmod(pm, B)
            pl1, pl0, pp1, pp0 = peak(l1), peak(l0), peak(p1), peak(p0)
            mag2 += abs(mult) * pl1 * pp1 * 16
            mag1 += abs(mult) * (pl1 * pp0 + pl0 * pp1) * 16
            mag0 += abs(mult) * pl0 * pp0 * 16
            check(max(mag2, mag1, mag0) < (1 << 62), "14site 3limb overflow")
            for st in range(0, w * w, 65536):
                slc = slice(st, st + 65536)
                ixs, iys = ix[slc], iy[slc]
                L1, L0 = l1[ixs], l0[ixs]
                P1, P0 = p1[iys], p0[iys]
                c2[slc] += mult * (L1 * P1).sum(axis=1)
                c1[slc] += mult * ((L1 * P0).sum(axis=1) + (L0 * P1).sum(axis=1))
                c0[slc] += mult * (L0 * P0).sum(axis=1)

        a_mat, _ = round_3limb_pow2(c2.reshape(w, w), c1.reshape(w, w), c0.reshape(w, w), b_bits, 39)
        check(positive_40_from_rounded(a_mat, w), f"14site {name} {label} PD failed")
    r_osc = certify_log_ratio(hi_f, lo_f)
    print(f"patch 14-site {name}: [{lo_f}, {hi_f}], osc <= {r_osc}", flush=True)
    return lo_f, hi_f, r_osc


def certify_8site(name, s_L, r_ct, r_tm, lo_f, hi_f):
    """Certify lo_f <= A <= hi_f on the 8-site (3x3 minus center) patch."""
    p = F(3, 5)
    for label, mask, bf, sgn_test in (("lo", 15, lo_f, 1), ("hi", 0, hi_f, -1)):
        a, b, c, d, e, f, g, h, i = tuple((-1) ** ((mask >> k) & 1) for k in range(9))
        specs = [
            ((a * s_L, b * p), 0, 1, 0, 0, 1),
            ((c * F(1),),      1, 1, 1, 0, 0),
            ((d * p, d * r_ct), 0, 1, 0, 1, 0),
            ((),               1, 1, 1, 0, 1),
            ((e * r_tm,),      1, 1, 0, 1, 0),
            ((f * F(1),),      1, 1, 1, 0, 0),
            ((g * p, g * r_ct), 1, 0, 0, 1, 0),
            ((h * p, i * s_L), 1, 0, 0, 0, 1),
        ]
        sides = [site_tensor_ud(*sp) for sp in specs]
        rows, planes = zip(*sides)

        def ends(t):
            return t[:, :, :, 0, 0, :].transpose(3, 0, 1, 2)

        def join(x, y):
            x0, y0 = x[:, :, :, :, 0, :], y[:, :, :, 0, :, 0]
            check(peak(x0) * peak(y0) * 4 < (1 << 63), "8site join")
            u = np.einsum("alruh,bxyu->hablxry", x0, y0)
            return u.reshape(x0.shape[-1], x0.shape[0] * y0.shape[0], x0.shape[1] * y0.shape[1], x0.shape[2] * y0.shape[2])

        L = ends(planes[0])
        X = join(planes[1], planes[2])[0]
        C = join(planes[3], planes[4])
        Y = join(planes[5], planes[6])[0]
        R = ends(planes[7])
        ix, iy, w = block_indices(rows, 4)
        check(w == 462, f"8site dim {w}")
        tL = [chain(l, X)[:, 0, :] for l in L]
        tR = [chain(Y, z) for z in R]
        pairs = {(0, 0, 0): 1}
        for f0, g0 in ((0, 1), (1, 2), (0, 2)):
            for k in (1, 2, 3):
                j = [0, 0, 0]
                j[f0], j[g0] = k, CONJ[k]
                pairs[tuple(j)] = 2 // DENOM[k]
        Z = np.zeros(w * w, dtype=np.int64)
        V = np.zeros_like(Z)
        mag = 0
        for (x, y, z), wgt in pairs.items():
            l = tL[x]
            pm = chain(C[y], tR[z])[:, :, 0]
            mag += peak(l) * peak(pm) * l.shape[1] * wgt
            check(mag < (1 << 63), "8site int64")
            u = ((l[ix] * pm[iy]).sum(axis=1)) * wgt
            if x == y == z == 0:
                Z += u
            else:
                V += u
        Z, V = Z.reshape(w, w), V.reshape(w, w)
        div = gcd(int(np.gcd.reduce(Z.ravel())), int(np.gcd.reduce(V.ravel())))
        check(div > 0, "8site gcd")
        Z //= div
        V //= div
        ac = 6 * (bf.denominator - bf.numerator)
        bc = bf.denominator
        check(abs(ac) * peak(Z) + bc * peak(V) < (1 << 63), "8site M int64")
        check(positive_30(sgn_test * (ac * Z + bc * V)), f"8site {name} {label} PD failed")
    r_osc = certify_log_ratio(hi_f, lo_f)
    print(f"patch 8-site {name}: [{lo_f}, {hi_f}], osc <= {r_osc}", flush=True)
    return lo_f, hi_f, r_osc


def certify_5site_row2(lo_f, hi_f):
    """Certify lo_f <= A <= hi_f on the 5-site Row 2 patch (s = 2/5, dim = 66)."""
    p = F(3, 5)
    for label, sgn, bf, sgn_test in (("lo", (-1, -1, -1, -1, 1, 1, 1, 1, 1), lo_f, 1), ("hi", (1,) * 9, hi_f, -1)):
        specs = [
            ((sgn[0] * F(2, 5), sgn[1] * p), 0, 1, 0, 0, 1),
            ((sgn[2] * F(1), sgn[2] * F(1)), 1, 1, 0, 0, 0),
            ((sgn[4] * F(1),),               1, 1, 0, 0, 1),
            ((sgn[5] * F(1), sgn[5] * F(1)), 1, 1, 0, 0, 0),
            ((sgn[7] * p, sgn[8] * F(2, 5)), 1, 0, 0, 0, 1),
        ]
        sides = [site_tensor_ud(*sp) for sp in specs]
        rows = tuple(x[0] for x in sides)
        pl = [x[1][:, :, :, 0, 0, :].transpose(3, 0, 1, 2) for x in sides]
        ix, iy, w = block_indices(rows, 2)
        check(w == 66, f"5site dim {w}")
        tL = [chain(m, pl[1][0])[:, 0, :] for m in pl[0]]
        tR = [chain(pl[3][0], m) for m in pl[4]]
        pairs = {(0, 0, 0): 1}
        for f0, g0 in ((0, 1), (1, 2), (0, 2)):
            for k in (1, 2, 3):
                j = [0, 0, 0]
                j[f0], j[g0] = k, CONJ[k]
                pairs[tuple(j)] = 2 // DENOM[k]
        Z = np.zeros(w * w, dtype=np.int64)
        V = np.zeros_like(Z)
        mag = 0
        for (x, y, z), wgt in pairs.items():
            l = tL[x]
            pm = chain(pl[2][y], tR[z])[:, :, 0]
            mag += peak(l) * peak(pm) * l.shape[1] * wgt
            check(mag < (1 << 63), "5site int64")
            u = ((l[ix] * pm[iy]).sum(axis=1)) * wgt
            if x == y == z == 0:
                Z += u
            else:
                V += u
        Z, V = Z.reshape(w, w), V.reshape(w, w)
        div = gcd(int(np.gcd.reduce(Z.ravel())), int(np.gcd.reduce(V.ravel())))
        Z //= div
        V //= div
        ac = 6 * (bf.denominator - bf.numerator)
        bc = bf.denominator
        check(abs(ac) * peak(Z) + bc * peak(V) < (1 << 63), "5site M int64")
        check(positive_30(sgn_test * (ac * Z + bc * V)), f"5site {label} PD failed")
    r_osc = certify_log_ratio(hi_f, lo_f)
    print(f"patch 5-site Row 2: [{lo_f}, {hi_f}], osc <= {r_osc}", flush=True)
    return lo_f, hi_f, r_osc


def certify_4nbr_ring(lo_q, hi_q):
    """Certify quadratic part lo_q <= 1 + (1/3) sum_{i<j} n_i.n_j <= hi_q on the 8-site 4-nbr ring (dim = 262)."""
    p = F(3, 5)
    for label, signs, bf, sgn_test in (("lo", (1, 1, 1, -1, -1, -1, -1, 1), lo_q, 1), ("hi", (1,) * 8, hi_q, -1)):
        pieces = []
        for i in range(8):
            sp = ((signs[i] * p,), 1, 1, 0, 0, 1) if i % 2 == 0 else ((signs[i] * F(1), signs[i] * F(1)), 1, 1, 0, 0, 0)
            r, arr = site_tensor_ud(*sp)
            pieces.append((r, arr[:, :, :, 0, 0, :].transpose(3, 0, 1, 2)))
        rows = tuple(x[0] for x in pieces)
        t = [x[1] for x in pieces]
        ix, iy, w = block_indices(rows, 4)
        check(w == 262, f"4nbr dim {w}")
        pairs_r = [[chain(m, t[i + 1][0]) for m in t[i]] for i in range(0, 8, 2)]
        terms = [((0, 0, 0, 0), 1)]
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            for c in (1, 2, 3):
                h_t = [0, 0, 0, 0]
                h_t[a], h_t[b] = c, CONJ[c]
                terms.append((tuple(h_t), 2 // DENOM[c]))
        Z = np.zeros(w * w, dtype=np.int64)
        V = np.zeros_like(Z)
        mag = 0
        for (h0, h1, h2, h3), wgt in terms:
            left = chain(pairs_r[0][h0], pairs_r[1][h1])
            right = chain(pairs_r[2][h2], pairs_r[3][h3])
            lm = left.reshape(len(left), -1)
            rm = right.transpose(0, 2, 1).reshape(len(right), -1)
            mag += peak(lm) * peak(rm) * lm.shape[1] * wgt
            check(mag < (1 << 63), "4nbr int64")
            u = ((lm[ix] * rm[iy]).sum(axis=1)) * wgt
            if h0 == h1 == h2 == h3 == 0:
                Z += u
            else:
                V += u
        Z, V = Z.reshape(w, w), V.reshape(w, w)
        div = gcd(int(np.gcd.reduce(Z.ravel())), int(np.gcd.reduce(V.ravel())))
        Z //= div
        V //= div
        ac = 6 * (bf.denominator - bf.numerator)
        bc = bf.denominator
        check(abs(ac) * peak(Z) + bc * peak(V) < (1 << 63), "4nbr M int64")
        check(positive_30(sgn_test * (ac * Z + bc * V)), f"4nbr {label} PD failed")
    q4 = F(3, 5) ** 4 / 5
    lo_full, hi_full = lo_q - q4, hi_q + q4
    r_osc = certify_log_ratio(hi_full, lo_full)
    print(f"patch 4-nbr ring: [{lo_full}, {hi_full}], osc <= {r_osc}", flush=True)
    return lo_full, hi_full, r_osc


# =============================================================================
# 6. Exact integer walk barriers (terminal, return_mass, ray_upper, bare_walk)
# =============================================================================

D = ((1, 0), (-1, 0), (0, 1), (0, -1))
Z_GRID = 1 << 26


def up(a):
    return ceil(a * Z_GRID)


@lru_cache(None)
def histories(m):
    keys = [((0, 0),)]
    index = {keys[0]: 0}
    table, flags = [], []
    for path in keys:
        r = (0, 0) in path[1:]
        block = set()
        for i, j in pairwise(path):
            if i == (0, 0):
                block.add(j)
            if j == (0, 0):
                block.add(i)
        to, ty = [], []
        for dx, dy in D:
            if (dx, dy) in block:
                to.append(0)
                ty.append(3)
                continue
            nxt = [(0, 0)]
            for k, (x, y) in enumerate(path, 1):
                x -= dx
                y -= dy
                if k + abs(x) + abs(y) > m:
                    break
                nxt.append((x, y))
            h = tuple(nxt)
            if h not in index:
                index[h] = len(keys)
                keys.append(h)
            to.append(index[h])
            ty.append(2 if r else 0 if len(path) > 1 and path[1] == (-dx, -dy) else 1)
        table.append(to)
        flags.append(ty)
    start = tuple(table[0])
    table[0] = [0] * 4
    flags[0] = [3] * 4
    return keys, start, np.asarray(table, dtype=np.int32), np.asarray(flags, dtype=np.int32)


@lru_cache(None)
def boxes(R):
    points = list(product(range(-R, R + 1), repeat=2))
    idx = {p: i for i, p in enumerate(points)}
    n = len(points)
    dest = np.empty((4, n), np.int32)
    wall = np.empty((4, n), bool)
    miss = np.full(n, 4, np.int32)
    for i, (x, y) in enumerate(points):
        for j, (dx, dy) in enumerate(D):
            b, c = x + dx, y + dy
            dest[j, i] = idx[max(-R, min(R, b)), max(-R, min(R, c))]
            wall[j, i] = x * dx + y * dy == -R
            if b == c == 0:
                miss[i] = j
    return points, idx, dest, [np.flatnonzero(row) for row in wall], miss


def terminal(m, t, w_s, w_t, label=""):
    """Exact int64 terminal barrier verifying a_i >= sum_e w(i,e) t^{dx(e)} a_{i'}."""
    paths, start, succ, kind = histories(m)
    w = [w_s, w_t, F(1, 5), F(0)]
    n = len(paths)
    coef = np.array([[up(a * t**dx) for dx, _ in D] for a in w], dtype=np.int64)
    check(0 <= int(coef.min()) and int(coef.max()) <= Z_GRID, "terminal coef range")
    check(4 * 32 * Z_GRID**2 + Z_GRID < (1 << 63), "terminal int64 range")
    c = coef[kind, np.arange(4)]
    end = [i for i, p in enumerate(paths) if i and all(x < 0 for x, _ in p[1:])]
    a = np.full(n, Z_GRID, dtype=np.int64)
    a[0] = 0
    for j in range(201):
        check(0 <= int(a.min()) and int(a.max()) <= 32 * Z_GRID, "terminal state range")
        b = ((c * a[succ]).sum(axis=1) + Z_GRID - 1) // Z_GRID
        if bool((b <= a).all()):
            break
        a = b
    else:
        raise RuntimeError(f"terminal barrier failed: {label}")
    lo = int(min(a[end]))
    hi = int(max(a[list(start)]))
    check(lo > 0 and int(a[0]) == 0, "terminal lo > 0")
    D_val = t * F(hi, lo)
    print(f"terminal {label} (m={m}, t={t}): {n} states, {j} iters, D={float(D_val):.6f}", flush=True)
    return D_val


def marks(paths, kind, h, alpha, beta, mscale=100000):
    k = np.zeros((5, len(paths), 4), dtype=np.int64)
    for i, path in enumerate(paths[1:], 1):
        back = D.index(path[1])
        for j in range(4):
            if kind[i, j] >= 2:
                continue
            for mask in range(5):
                for b, c in combinations(range(4), 2):
                    if back in (b, c) or mask in (b, c):
                        continue
                    wt = (beta if j in (b, c) else alpha) * (1 if b ^ c == 1 else h)
                    check((wt * mscale).denominator == 1, "marks integrality")
                    k[mask, i, j] += int(wt * mscale)
    return k


def solve_supersol_p(nt, ns, layers, blk, v_id, pv):
    """Propose p via Collatz-accelerated float64, then verify exact int64 supersolution."""
    slack = 1.5 / Z_GRID
    pvf = pv / Z_GRID
    layers_f = [(r, c, bd, aa / Z_GRID) for r, c, bd, aa in layers]
    pf = np.zeros((nt, ns), dtype=np.float64)
    pf[v_id, 1:] = pvf
    prev_d = None
    for it in range(220):
        zf = np.full_like(pf, slack)
        zf[:, 0] = 0.0
        for rows, cols, bd, aaf in layers_f:
            x = pf[rows, cols]
            x[bd] = np.maximum(x[bd], pf[bd[:, None], cols])
            zf += aaf * x
        zf[blk, :] = 0.0
        zf[v_id, 1:] = pvf
        d = zf - pf
        pf = zf
        if it >= 25 and prev_d is not None:
            mask = prev_d > 1e-13
            if not mask.any():
                break
            rho = float(np.max(d[mask] / prev_d[mask]))
            if rho < 0.995 and float(d.max()) < 1e-4:
                pf = pf + np.maximum(d, 0.0) * (1.05 / (1.0 - rho))
                pf[blk, :] = 0.0
                pf[v_id, 1:] = pvf
                break
        prev_d = d
    p = np.ceil(pf * Z_GRID).astype(np.int64)
    p[:, 0] = 0
    p[blk, :] = 0
    p[v_id, 1:] = pv
    for _ in range(120):
        check(int(p.min()) >= 0 and int(p.max()) <= 32 * Z_GRID, "p range")
        z = np.zeros_like(p)
        for rows, cols, bd, aa in layers:
            x = p[rows, cols]
            x[bd] = np.maximum(x[bd], p[bd[:, None], cols])
            z += aa * x
        z = (z + Z_GRID - 1) // Z_GRID
        z[blk, :] = 0
        z[v_id, 1:] = pv
        if bool((z <= p).all()):
            break
        p = np.maximum(p, z)
    else:
        raise RuntimeError("p supersolution failed")
    check(bool(np.all(p[:, 0] == 0)), "p sentinel")
    return p


def return_mass(R=13, q=F(33, 25), m=8, h=F(33, 20), cs=F(495, 499), alpha=F(67, 500), beta=F(67, 200)):
    """Exact int64 certified marked-return contraction constant K."""
    mscale = 100000
    paths, start, succ, kind = histories(m)
    points, idx, dest, wall, miss = boxes(R)
    nt, ns = len(points), len(paths)
    ks = marks(paths, kind, h, alpha, beta, mscale)
    w = [1 / (3 * cs), 1 / (3 * cs), F(1, 5), F(0)]
    c0, v = idx[0, 0], idx[1, 0]
    a0 = (idx[-1, 0], start[1])
    a1 = (idx[0, 1], start[2])
    check(8 * 32 * Z_GRID**2 + Z_GRID < (1 << 63), "return_mass int64 range")
    opposite, perpendicular = {}, {}
    slack = 1.5 / Z_GRID

    for ai in range(4):
        tx, ty = D[ai]
        pv = up(q**tx)
        layers_p, layers_all = [], []
        for j, (dx, dy) in enumerate(D):
            s = q ** (-tx * dx - ty * dy)
            raw = np.array([up(z * s) for z in w], dtype=np.int64)[kind[:, j]]
            aa = np.array([up(z * s) for z in [F(1, 3), F(1, 3), F(1, 5), F(0)]], dtype=np.int64)[kind[:, j]]
            bb = np.array([up(z) for z in w], dtype=np.int64)[kind[:, j]]
            kk = ks[miss, :, j]
            check(0 <= int(kk.min()) and int(kk.max()) <= 2 * mscale, "marks bound")
            check(2 * mscale * Z_GRID < (1 << 63), "cc product range")
            cc = (kk * raw + mscale - 1) // mscale
            check(all(0 <= int(arr.min()) and int(arr.max()) <= Z_GRID for arr in (aa, bb, cc, raw)), "coef range")
            rows_j, cols_j, bd_j = dest[j, :, None], succ[:, j], wall[j]
            layers_p.append((rows_j, cols_j, bd_j, aa))
            layers_all.append((rows_j, cols_j, bd_j, aa, bb, cc))

        p = solve_supersol_p(nt, ns, layers_p, [c0], v, pv)
        su_int = np.zeros_like(p)
        for rows, cols, bd, aa, bb, cc in layers_all:
            x = p[rows, cols]
            x[bd] = np.maximum(x[bd], p[bd[:, None], cols])
            su_int += cc * x
        su_f = su_int.astype(np.float64) / (Z_GRID * Z_GRID) + slack
        su_f[:, 0] = 0.0
        bbf_list = [(r, c, bd, bb / Z_GRID) for r, c, bd, _, bb, _ in layers_all]

        uf = np.zeros((nt, ns), dtype=np.float64)
        prev_d = None
        for it in range(300):
            yf = su_f.copy()
            for rows, cols, bd, bbf in bbf_list:
                b = uf[rows, cols]
                b[bd] = np.maximum(b[bd], uf[bd[:, None], cols])
                yf += bbf * b
            yf[[c0, v], :] = 0.0
            d = yf - uf
            uf = yf
            if it >= 40 and prev_d is not None:
                mask = prev_d > 1e-13
                if not mask.any():
                    break
                rho = float(np.max(d[mask] / prev_d[mask]))
                if rho < 0.995 and float(d.max()) < 1e-4:
                    uf = uf + np.maximum(d, 0.0) * (1.05 / (1.0 - rho))
                    uf[[c0, v], :] = 0.0
                    break
            prev_d = d
        u = np.ceil(uf * Z_GRID).astype(np.int64)
        u[:, 0] = 0
        u[[c0, v], :] = 0
        for _ in range(120):
            check(int(u.min()) >= 0 and int(u.max()) <= 32 * Z_GRID, "u range")
            y = su_int.copy()
            for rows, cols, bd, aa, bb, cc in layers_all:
                b = u[rows, cols]
                b[bd] = np.maximum(b[bd], u[bd[:, None], cols])
                y += bb * b
            y = (y + Z_GRID - 1) // Z_GRID
            y[[c0, v], :] = 0
            if bool((y <= u).all()):
                break
            u = np.maximum(u, y)
        else:
            raise RuntimeError("u supersolution failed")

        # Independent simultaneous exact int64 check of BOTH barriers together:
        check(int(p.min()) >= 0 and int(u.min()) >= 0 and max(int(p.max()), int(u.max())) <= 32 * Z_GRID, "final pu range")
        z_chk = np.zeros_like(p)
        y_chk = np.zeros_like(u)
        for rows, cols, bd, aa, bb, cc in layers_all:
            x = p[rows, cols]
            b = u[rows, cols]
            x[bd] = np.maximum(x[bd], p[bd[:, None], cols])
            b[bd] = np.maximum(b[bd], u[bd[:, None], cols])
            z_chk += aa * x
            y_chk += bb * b + cc * x
        z_chk = (z_chk + Z_GRID - 1) // Z_GRID
        y_chk = (y_chk + Z_GRID - 1) // Z_GRID
        z_chk[c0, :] = 0
        z_chk[v, 1:] = pv
        y_chk[[c0, v], :] = 0
        check(bool((z_chk <= p).all()) and bool((y_chk <= u).all()), "final simultaneous barrier failed")
        check(bool(np.all(p[:, 0] == 0)) and bool(np.all(u[:, 0] == 0)), "final sentinel")
        opposite[ai] = F(int(u[a0]), Z_GRID)
        perpendicular[ai] = F(int(u[a1]), Z_GRID) / h

    K = max(
        max((opposite[a] + opposite[b]) / 2 for a, b in ((0, 1), (2, 2), (3, 3))),
        max((perpendicular[a] + perpendicular[b]) / 2 for a, b in ((0, 2), (1, 3))),
    )
    print(f"return_mass (q={q}, h={h}): K = {K} ({float(K):.6f})", flush=True)
    return K


def ray_upper(ws, wt, k_del, m=8, r_box=10, label=""):
    """Exact int64 clipped walk upper bound on C_LR and C_LD with {(0, -j) : 0 <= j <= k_del} deleted.
    Only strictly interior deleted vertices (0 <= j <= min(k_del, r_box - 1)) have singleton
    clipping preimages in [-r_box, r_box]^2 and may be zeroed in blk."""
    check(r_box >= 2, "ray_upper r_box >= 2")
    paths, start, succ, kind = histories(m)
    points, idx, dest, wall, _ = boxes(r_box)
    nt, ns = len(points), len(paths)
    k_eff = min(k_del, r_box - 1)
    blk_pts = [(0, -j) for j in range(0, k_eff + 1)]
    check(all(abs(px) < r_box and abs(py) < r_box for px, py in blk_pts), "strictly interior ray blk")
    blk = [idx[pt] for pt in blk_pts]
    w = [ws, wt, F(1, 5), F(0)]
    layers = []
    for j in range(4):
        aa = np.array([up(val) for val in w], dtype=np.int64)[kind[:, j]]
        check(0 <= int(aa.min()) and int(aa.max()) <= Z_GRID, "ray aa")
        layers.append((dest[j, :, None], succ[:, j], wall[j], aa))
    res = {}
    for key, u_pt, v_pt, st_dir in (("LR", (-1, 0), (1, 0), 1), ("LD", (-1, 0), (0, 1), 1), ("DL", (0, 1), (-1, 0), 2)):
        p = solve_supersol_p(nt, ns, layers, blk, idx[v_pt], Z_GRID)
        res[key] = F(int(p[idx[u_pt], start[st_dir]]), Z_GRID)
    c_opp = res["LR"]
    c_perp = min(res["LD"], res["DL"])
    a_hi = 1 + (2 * c_perp + c_opp) / 3
    print(f"ray_upper {label} (k_del={k_del}, blk=0..{k_eff}, r_box={r_box}): C_opp<={float(c_opp):.5f}, C_perp<={float(c_perp):.5f}, A_hi<={float(a_hi):.5f}", flush=True)
    return c_opp, c_perp, a_hi


def bridge_lower_trails_exact(l_max, w_s, w_t, r_box=8):
    """Exact rational lower bound on A = 1 + (2 C_LD + C_LR)/3 from intact trails of length <= l_max
    staying inside [-r_box, r_box]^2 and avoiding the deleted ray {(0, y) : y <= 0}."""
    w_grid = 2 * r_box + 5
    off = r_box + 2

    def enc(x, y):
        return (x + off) * w_grid + (y + off)

    blocked = {enc(0, y) for y in range(-r_box - 2, 1)}
    for i in range(w_grid):
        blocked.add(i)
        blocked.add((w_grid - 1) * w_grid + i)
        blocked.add(i * w_grid)
        blocked.add(i * w_grid + w_grid - 1)
    moves = (1, -1, w_grid, -w_grid)
    c0 = enc(0, 0)
    scale = 10**6
    ws_i = floor(w_s * scale)
    wt_i = floor(w_t * scale)
    wr_i = scale // 5
    check(ws_i > 0 and wt_i > 0, "bridge_lower weights")

    def count_pair(u, v):
        u0, v0 = enc(*u), enc(*v)
        vx, vy = divmod(v0, w_grid)
        vis = [0] * (w_grid * w_grid)
        vis[u0] = 1
        used_e = set()
        by_len = [0] * (l_max + 1)
        init_dir = u0 - c0

        def dfs(curr, prev_dir, length, wt):
            if curr == v0:
                by_len[length] += wt
                return
            if length == l_max:
                return
            rem = l_max - length
            cx, cy = divmod(curr, w_grid)
            if abs(cx - vx) + abs(cy - vy) > rem:
                return
            revisit = vis[curr] > 1
            for d in moves:
                nxt = curr + d
                if nxt in blocked:
                    continue
                ek = (curr, nxt) if curr < nxt else (nxt, curr)
                if ek in used_e:
                    continue
                sw = wr_i if revisit else (ws_i if d == prev_dir else wt_i)
                used_e.add(ek)
                vis[nxt] += 1
                dfs(nxt, d, length + 1, wt * sw)
                vis[nxt] -= 1
                used_e.remove(ek)

        dfs(u0, init_dir, 0, 1)
        return sum(F(by_len[k], scale**k) for k in range(1, l_max + 1))

    c_ld = count_pair((-1, 0), (0, 1))
    c_lr = count_pair((-1, 0), (1, 0))
    return 1 + (2 * c_ld + c_lr) / 3


# =============================================================================
# 7. Exact lower-bound assembly (all heights H >= 1, Passes 1-5, Base 2x2)
# =============================================================================


def certify_lower_bound():
    # Step 1: 3-tier terminal barriers
    T0 = F(119, 100)
    T_MID = F(130, 100)
    T_INT = F(136, 100)
    Q = F(33, 25)
    H_PERP = F(33, 20)
    D0 = terminal(14, T0, F(1000, 2883), F(200, 561), "H1")
    histories.cache_clear()
    gc.collect()
    D_MID = terminal(12, T_MID, F(497, 1455), F(497, 1455), "mid(eps=0.03)")
    D_INT = terminal(12, T_INT, F(499, 1485), F(499, 1485), "int(eps=0.01)")
    histories.cache_clear()
    gc.collect()

    # Verify E_UP > e via Taylor series through degree 12 + geometric tail:
    check(series_lo(1, 12) + F(14, 13 * factorial(13)) < E_UP, "E_UP")
    check(E_UP < 3, "E_UP < 3")

    # Verify depth d1 = 24 gives C^tau >= -1/100 at all 4 faces:
    D1 = 24
    EPS = F(1, 100)
    check(16 * F(9, 25) * D0**2 * T0 ** (6 - 2 * D1) < EPS, "d1=24 eps=0.01")
    check(1 + F(4, 5) * EPS / (1 - EPS) == F(499, 495), "rho_int exact")
    check(F(2, 15) / (1 - EPS / 5) < F(67, 500), "alpha exact")
    check(F(1, 3) / (1 - EPS / 5) < F(67, 200), "beta exact")

    # Verify asymmetric & two-close-face depth conditions for mid (eps=0.03) and int (eps=0.01) on wide bridges (r_min = 52):
    R_MIN = 52
    EPS_MID = F(3, 100)
    check(1 + F(4, 5) * EPS_MID / (1 - EPS_MID) == F(497, 485), "rho_mid exact")
    # 1 close face at d=15, 3 far faces at d=25 => eps_mid:
    check(F(9, 25) * D0**2 * (T0 ** (3 - 15) + 3 * T0 ** (3 - 25)) ** 2 < EPS_MID, "mid 1-face")
    # 2 close faces at d=18, 2 far faces at d=25 => eps_mid:
    check(F(9, 25) * D0**2 * (2 * T0 ** (3 - 18) + 2 * T0 ** (3 - 25)) ** 2 < EPS_MID, "mid 2-face")
    # 1 close face at d=18, 3 far faces at d=28 => eps_int:
    check(F(9, 25) * D0**2 * (T0 ** (3 - 18) + 3 * T0 ** (3 - 28)) ** 2 < EPS, "int 1-face")
    # 2 close faces at d=21, 2 far faces at d=28 => eps_int:
    check(F(9, 25) * D0**2 * (2 * T0 ** (3 - 21) + 2 * T0 ** (3 - 28)) ** 2 < EPS, "int 2-face")

    # Step 2: Marked return contraction K and response bound (1) constant M
    K = return_mass(R=13, q=Q, m=8, h=H_PERP, cs=F(495, 499), alpha=F(67, 500), beta=F(67, 200))
    check(T0 < Q < T_INT * T0 and K < 1, "q, K range")
    # Exact S_2(F_0) second-trail boundary error:
    # - Pinned law: first trail stops at b1=D1 (Tier INT, no defect), second trail stops at S_2(F_0) (Tier H1).
    # - Free law: no pins, so Tier INT holds on both trails stopped at b1=D1 and S_2(F_0).
    p_pin_bd = F(9, 25) * D_INT * D0 * (T0**2 + 3 * T0 ** (-22))
    p_free_bd = F(9, 25) * D_INT * D_INT * (T_INT**2 + 3 * T_INT ** (-22))
    M_val = None
    for dsw in range(D1 + 1, D1 + 25):
        bd = p_pin_bd * (Q / (T_INT * T0)) ** (dsw - D1) + p_free_bd * (Q / (T_INT * T_INT)) ** (dsw - D1)
        m_req = max(F(2), F(37, 100) * Q ** (dsw - 1 - D1), bd / (1 - K))
        m_cand = F(ceil(m_req * 100), 100)
        if M_val is None or m_cand < M_val:
            M_val = m_cand
            best_dsw = dsw
    check(F(37, 100) * Q ** (best_dsw - 1 - D1) <= M_val, "M shallow")
    bd_best = p_pin_bd * (Q / (T_INT * T0)) ** (best_dsw - D1) + p_free_bd * (Q / (T_INT * T_INT)) ** (best_dsw - D1)
    check(bd_best <= M_val * (1 - K), "M deep")
    print(f"response bound (1): d_switch={best_dsw}, M={M_val} ({float(M_val):.2f})", flush=True)

    # Step 3: Local patches (14-site P1 & P2, 8-site Row 3/5/6, 5-site Row 2, 8-site 4-nbr ring)
    p = F(3, 5)
    check(mean_bound(1, p, 0) == F(4, 9), "s=4/9")
    check(mean_bound(p, F(1, 2), 0) == F(1, 3) and mean_bound(1, F(1, 3), 0) == F(2, 5), "s=2/5")
    check(mean_bound(1, p, F(2, 5)) == F(134, 265), "row1 mean bound")
    lo_p1, hi_p1, osc_p1 = certify_14site("P1_wide", F(2, 5), p, p, F(513, 500), F(297, 250))
    lo_p2, hi_p2, osc_p2 = certify_14site("P2_w5",   F(2, 5), p, F(1), F(1023, 1000), F(1191, 1000))
    lo_r3, hi_r3, osc_r3 = certify_8site("Row3", F(2, 5), F(1), F(1), F(993, 1000), F(1215, 1000))
    lo_r5, hi_r5, osc_r5 = certify_8site("Row5", F(1, 2), p, F(1), F(988, 1000), F(1222, 1000))
    lo_r6, hi_r6, osc_r6 = certify_8site("Row6", F(4, 9), F(1), p, F(996, 1000), F(1215, 1000))
    lo_r2, hi_r2, osc_r2 = certify_5site_row2(F(936, 1000), F(1243, 1000))
    lo_4n, hi_4n, osc_4n = certify_4nbr_ring(F(955, 1000), F(1485, 1000))
    site_tensor_ud.cache_clear()
    block_indices.cache_clear()
    gc.collect()

    # Row 1 / Row H analytic bound (p' = 134/265):
    p1 = F(134, 265)
    osc_r1 = certify_log_ratio(1 + (2 * p1 + p1 * p1) / 3, 1 - (1 + 2 * p1 * p1) / 6)
    # 4-point oscillation at deep y0 using lo_4n:
    osc_4pt = certify_log_ratio(lo_4n + 2 * (p**4 / 5), lo_4n)
    # Uniform short-height bounds (H <= 6) and Pass 3 / short-row fallbacks:
    check(E_UP**4 < 5 * series_lo(F(24, 10)), "4-unit-nbr 2.4")
    check((1 + (p * p + 2 * p) / 3) / (1 - (1 + 2 * p * p) / 6) < series_lo(F(8, 10)), "pin-3nbr 0.8")
    check((1 + p * p) / (1 - p * p / 2) < series_lo(F(51, 100)), "int-3nbr 0.51")

    # Response prefactors B (3-nbr) and B4 (4-nbr at y0):
    A_min = min(lo_p1, lo_p2, lo_r3, lo_r5, lo_r6)
    check(A_min >= F(988, 1000), "A_min")
    B = ceil(F(2, 3) * (1 + 2 * H_PERP) * M_val * Q ** (D1 - 2) / A_min)
    B4 = ceil(F(2, 3) * (2 + 4 * H_PERP) * M_val * Q ** (D1 - 2) / lo_4n)
    check(B4 <= 3 * B, "B4 <= 3B so longitudinal budget <= 2*B*H*q^(1-r)")
    print(f"B = {B}, B4 = {B4} (osc_r1={osc_r1}, osc_4pt={osc_4pt})", flush=True)

    # Step 4: Ray-blocked walk upper bounds & intact short-trail lower bounds (all 3 tiers)
    c_h1_o, c_h1_p, _ = ray_upper(F(1000, 2883), F(200, 561), 0, m=8, r_box=10, label="H1-plane")
    _, _, a_hi_h1 = ray_upper(F(1000, 2883), F(200, 561), 11, m=8, r_box=10, label="H1-ray")
    c_mid_o, c_mid_p, _ = ray_upper(F(497, 1455), F(497, 1455), 0, m=8, r_box=10, label="mid-plane")
    _, _, a_hi_mid = ray_upper(F(497, 1455), F(497, 1455), 11, m=8, r_box=10, label="mid-ray")
    c_int_o, c_int_p, _ = ray_upper(F(499, 1485), F(499, 1485), 0, m=8, r_box=10, label="int-plane")
    _, _, a_hi_int = ray_upper(F(499, 1485), F(499, 1485), 11, m=8, r_box=10, label="int-ray")

    def make_alo(L, co_u, cp_u):
        # Monotonicity check: B/A is decreasing in C_fg, C_fo, C_go when A < 5/3 (and A > 0).
        check(1 + (co_u + 2 * cp_u) / 3 < F(5, 3), "make_alo A < 5/3")
        ws = (1 + co_u / 5) / (3 * (1 + (co_u + 2 * cp_u) / 3))
        wt = (1 + cp_u / 5) / (3 * (1 + (co_u + 2 * cp_u) / 3))
        return bridge_lower_trails_exact(L, ws, wt, r_box=8)

    # Precomputed exact rational A_lo values for fixed conservative error caps:
    a_lo_h1_6 = make_alo(6, c_h1_o + F(6, 100), c_h1_p + F(6, 100))
    a_lo_h1_6b = make_alo(6, c_h1_o + F(15, 1000), c_h1_p + F(15, 1000))
    a_lo_mid_6 = make_alo(6, c_mid_o + F(3, 100), c_mid_p + F(3, 100))
    a_lo_mid_10 = make_alo(10, c_mid_o + F(3, 100), c_mid_p + F(3, 100))
    a_lo_int_6 = make_alo(6, c_mid_o + F(15, 1000), c_mid_p + F(15, 1000))
    a_lo_int_10 = make_alo(10, c_int_o + F(15, 1000), c_int_p + F(15, 1000))
    a_lo_int_14 = make_alo(14, c_int_o + F(15, 1000), c_int_p + F(15, 1000))
    print(f"exact bridge A_lo: h1_6={float(a_lo_h1_6):.5f}, mid_10={float(a_lo_mid_10):.5f}, int_14={float(a_lo_int_14):.5f}", flush=True)

    def s2_err(D_tier, T_tier, bs, ds):
        """Exact S_2(F_0) two-end stopping boundary error: first trail at bs (Tier D_tier/T_tier,
        no defect), second trail at S_2(F_0) = {d_{F_0}<=b_{F_0}+2 or d_F<=2 for F!=F_0} (Tier H1)."""
        tot = F(0)
        for i in range(4):
            s_sec = T0 ** (bs[i] + 2 - ds[i])
            for j in range(4):
                if j != i:
                    s_sec += T0 ** (2 - ds[j])
            tot += (T_tier ** (bs[i] - ds[i])) * s_sec
        return F(9, 25) * D_tier * D0 * tot

    def ray_row_cost_strict(db, dt):
        """Exact rational ray-blocked row cost checking BOTH outer boundary error (via S_2(F_0))
        AND exact step-vertex upper-bound error at depth - L//2."""
        best = osc_p1
        dm = min(db, dt)
        dmax = max(db, dt)
        # Tier 1 (H1, b=2 on all faces):
        if dm >= 8:
            eb = F(9, 25) * D0**2 * (T0 ** (3 - db) + T0 ** (3 - dt) + 2 * T0 ** (3 - R_MIN)) ** 2
            es = F(9, 25) * D0**2 * (T0 ** (3 - (db - 3)) + T0 ** (3 - (dt - 3)) + 2 * T0 ** (3 - (R_MIN - 3))) ** 2
            if es <= F(15, 1000) and a_lo_h1_6b - eb > F(1, 2):
                best = min(best, certify_log_ratio(a_hi_h1 + eb, a_lo_h1_6b - eb))
            elif es <= F(6, 100) and a_lo_h1_6 - eb > F(1, 2):
                best = min(best, certify_log_ratio(a_hi_h1 + eb, a_lo_h1_6 - eb))
        # Tier 2 (mid, eps=0.03), asymmetric (b_close=14, b_far=24) when dm >= 18, dmax >= 28:
        if dm >= 18 and dmax >= 28:
            em = s2_err(D_MID, T_MID, (14, 24, 24, 24), (dm, dmax, R_MIN, R_MIN))
            if a_lo_h1_6 - em > F(1, 2):
                best = min(best, certify_log_ratio(a_hi_mid + em, a_lo_h1_6 - em))
            if dm >= 25 and dmax >= 31:
                es_m = s2_err(D_MID, T_MID, (14, 24, 24, 24), (dm - 3, dmax - 3, R_MIN - 3, R_MIN - 3))
                if es_m <= F(3, 100) and a_lo_mid_6 - em > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_mid + em, a_lo_mid_6 - em))
            if dm >= 27 and dmax >= 33:
                es_m10 = s2_err(D_MID, T_MID, (14, 24, 24, 24), (dm - 5, dmax - 5, R_MIN - 5, R_MIN - 5))
                if es_m10 <= F(3, 100) and a_lo_mid_10 - em > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_mid + em, a_lo_mid_10 - em))
        # Tier 2 (mid), symmetric (b_v=17, b_h=24) when dm >= 21:
        if dm >= 21:
            em = s2_err(D_MID, T_MID, (17, 17, 24, 24), (db, dt, R_MIN, R_MIN))
            if a_lo_h1_6 - em > F(1, 2):
                best = min(best, certify_log_ratio(a_hi_mid + em, a_lo_h1_6 - em))
            if dm >= 28:
                es_m = s2_err(D_MID, T_MID, (17, 17, 24, 24), (db - 5, dt - 5, R_MIN - 5, R_MIN - 5))
                if es_m <= F(3, 100) and a_lo_mid_10 - em > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_mid + em, a_lo_mid_10 - em))
        # Tier 3 (int, eps=0.01), asymmetric (b_close=17, b_far=27) when dm >= 21, dmax >= 31:
        if dm >= 21 and dmax >= 31:
            ei = s2_err(D_INT, T_INT, (17, 27, 27, 27), (dm, dmax, R_MIN, R_MIN))
            if a_lo_h1_6b - ei > F(1, 2):
                best = min(best, certify_log_ratio(a_hi_int + ei, a_lo_h1_6b - ei))
            if dm >= 26 and dmax >= 31:
                es_m = s2_err(D_MID, T_MID, (14, 24, 24, 24), (dm - 3, dmax - 3, R_MIN - 3, R_MIN - 3))
                if es_m <= F(15, 1000) and a_lo_int_6 - ei > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_int + ei, a_lo_int_6 - ei))
            if dm >= 29 and dmax >= 36:
                es_i10 = s2_err(D_INT, T_INT, (17, 27, 27, 27), (dm - 5, dmax - 5, R_MIN - 5, R_MIN - 5))
                if es_i10 <= F(15, 1000) and a_lo_int_10 - ei > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_int + ei, a_lo_int_10 - ei))
            if dm >= 31 and dmax >= 38:
                es_i14 = s2_err(D_INT, T_INT, (17, 27, 27, 27), (dm - 7, dmax - 7, R_MIN - 7, R_MIN - 7))
                if es_i14 <= F(15, 1000) and a_lo_int_14 - ei > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_int + ei, a_lo_int_14 - ei))
        # Tier 3 (int), symmetric (b_v=20, b_h=27) when dm >= 24:
        if dm >= 24:
            ei = s2_err(D_INT, T_INT, (20, 20, 27, 27), (db, dt, R_MIN, R_MIN))
            if a_lo_h1_6b - ei > F(1, 2):
                best = min(best, certify_log_ratio(a_hi_int + ei, a_lo_h1_6b - ei))
            if dm >= 32:
                es_i10 = s2_err(D_INT, T_INT, (20, 20, 27, 27), (db - 5, dt - 5, R_MIN - 5, R_MIN - 5))
                if es_i10 <= F(15, 1000) and a_lo_int_10 - ei > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_int + ei, a_lo_int_10 - ei))
            if dm >= 34:
                es_i14 = s2_err(D_INT, T_INT, (20, 20, 27, 27), (db - 7, dt - 7, R_MIN - 7, R_MIN - 7))
                if es_i14 <= F(15, 1000) and a_lo_int_14 - ei > F(1, 2):
                    best = min(best, certify_log_ratio(a_hi_int + ei, a_lo_int_14 - ei))
        return best

    # Step 5: Compute uniform W0 across ALL heights H >= 1 for wide bridges (r >= R_MIN)!
    ends6 = 2 * (osc_r3 + osc_r2 + osc_r1)
    H_CUT = 112
    Y0 = H_CUT // 2  # = 56
    # H >= H_CUT (middle-out starting at y0 = 56):
    s_bot = sum(min(osc_r3 if y == 4 else ray_row_cost_strict(y - 1, H_CUT + 1 - y), B * Q ** (-(y - 3))) for y in range(4, Y0))
    opp_bot = sum(B * Q ** (-(H_CUT - 1 - y)) for y in range(4, Y0))
    # Top half y = Y0+11 .. H-3, indexed by k = H - 2 - y >= 1 (dt = k + 3, H - 1 - y = k + 1):
    K_TAIL = 60
    s_top = sum(min(ray_row_cost_strict(Y0 + 10, k + 3), B * Q ** (-(k + 1))) for k in range(1, K_TAIL))
    s_top += B * Q ** (-(K_TAIL + 1)) / (1 - 1 / Q)
    opp_top = B * Q ** (-(Y0 + 11 - 3)) / (1 - 1 / Q)
    w_y0 = osc_4pt + B4 * (Q ** (-(Y0 - 3)) + Q ** (-(H_CUT - 1 - Y0)))
    w_trans = sum(
        min(osc_r5 if j == 1 else (osc_r6 if j == 2 else osc_p1), B * (Q ** (-(Y0 + j - 3)) + Q ** (-(H_CUT - 1 - Y0 - j))))
        for j in range(1, 11)
    )
    W_large = ends6 + w_y0 + w_trans + s_bot + opp_bot + s_top + opp_top

    # Check EVERY integer H in 1..H_CUT-1!
    W_short = F(24 + 5 * 8, 10)  # H <= 6: 2.4 + 5*0.8 = 6.4
    W_max_med = W_short
    for H in range(7, H_CUT):
        if H <= 8:
            wh = osc_4n + 4 * F(51, 100) + 2 * osc_r1 + (osc_r5 if H == 8 else F(0))
        else:
            # Option A: sweep straight up from y=4
            wh_a = ends6 + osc_4n
            for y in range(5, H - 2):
                rc = osc_r5 if y == 5 else (osc_r6 if y == 6 else (osc_p1 if y < 15 else ray_row_cost_strict(y - 1, H + 1 - y)))
                wh_a += min(rc, B * (Q ** (-(y - 3)) + Q ** (-(H - 1 - y))))
            wh = wh_a
            # Option B (for H >= 64): middle-out starting at ym = H // 2!
            if H >= 64:
                ym = H // 2
                wh_b = ends6 + osc_4pt + B4 * (Q ** (-(ym - 3)) + Q ** (-(H - 1 - ym)))
                for y in range(4, ym):
                    rc = osc_r3 if y == 4 else ray_row_cost_strict(y - 1, H + 1 - y)
                    wh_b += min(rc, B * (Q ** (-(y - 3)) + Q ** (-(H - 1 - y))))
                for y in range(ym + 1, H - 2):
                    j = y - ym
                    rc = osc_r5 if j == 1 else (osc_r6 if j == 2 else (osc_p1 if j < 11 else ray_row_cost_strict(y - 1, H + 1 - y)))
                    wh_b += min(rc, B * (Q ** (-(y - 3)) + Q ** (-(H - 1 - y))))
                wh = min(wh, wh_b)
        if wh > W_max_med:
            W_max_med = wh

    W0 = max(W_large, W_max_med)
    print(f"W_large={float(W_large):.4f}, W_max_med={float(W_max_med):.4f} => uniform W0={float(W0):.4f}", flush=True)

    # Exact rational C1, C2 to 1/100 precision (with J1 = 1/2, J2 = 2):
    C1 = F(ceil(2 * (W0 + F(1, 2)) * 100), 100)
    C2 = F(ceil(2 * (W0 + 2) * 100), 100)
    check(2 * (W0 + F(1, 2)) <= C1 and 2 * (W0 + 2) <= C2, "C1, C2 bounds")
    N_EXP = 21
    logq_lo = F(277, 1000)
    check(E_UP**277 < Q**1000, "log Q > 277/1000")
    L4B = 11
    check(4 * B < series_lo(L4B, 48), "log(4B) < 11")
    ALPHA_B = F(23, 2)
    check(6 + (2 * L4B + 2 * N_EXP) / logq_lo <= ALPHA_B * N_EXP, "b+1 <= ALPHA_B * log l")
    check(C1 >= 20, "C1 >= 20")
    C0_REC = F(3)
    check((C0_REC + 1) + N_EXP < (C0_REC + 1) * N_EXP, "t_*/l decreasing for x >= 0")
    delta_exp = N_EXP - C1 / 2
    check(delta_exp > 0, "delta_exp > 0")
    exp_delta_lo = series_lo(delta_exp, 48)
    check(F(1, 2) * ALPHA_B * (C0_REC + 1) * N_EXP / exp_delta_lo < F(1, 6), "t_*/l < 1/6")
    check(F(3, 2) < series_lo(F(1, 2)), "log(3/2) < 1/2")
    check(series_lo(C0_REC, 28) > 2, "e^(-c0) < 1/2")
    a0 = (C0_REC + 1) * N_EXP
    a1 = F(1, 2) * (C0_REC + 1 + N_EXP)
    a2 = F(1, 4)
    rec_loss = 7 * ALPHA_B * (3 * a0 + 6 * a1 + 30 * a2) / exp_delta_lo + 12 / series_lo(C0_REC, 28)
    R_LOSS = F(ceil(rec_loss * 100), 100)
    check(rec_loss <= R_LOSS, "rec_loss bound")

    L0_EXP = 23
    K_COEF = ceil((C1 + 3) / 2) + 1
    check(series_lo(3) > 4, "e^-3 < 1/4")
    check(2 * K_COEF * ALPHA_B * L0_EXP / series_lo(L0_EXP - C1 / 2, 48) < F(3, 4), "torus gaps < 3/4")

    N_UP = E_UP**N_EXP
    r1 = R_MIN
    while not (2 * B * N_UP <= F(1, 2) * Q ** (r1 - 1)):
        r1 += 1
    b1 = 2 * r1 + 1
    h1 = max(1, b1 // 3)
    P_SIDE = b1 + h1
    r2 = R_MIN
    while not (2 * B * P_SIDE <= 2 * Q ** (r2 - 1)):
        r2 += 1
    b2 = 2 * r2 + 1
    h2 = 4
    Q_SIDE = b2 + h2
    check(r1 >= R_MIN and r2 >= R_MIN, "r1, r2 >= R_MIN")

    W_p3_max = max(W_short, osc_4n + 4 * F(51, 100) + 2 * osc_r1 + osc_r5, ends6 + osc_4n + osc_r5 + osc_r6 + osc_p2 * max(0, Q_SIDE - 9))
    C3 = F(ceil(2 * W_p3_max * 100), 100)
    check(2 * W_p3_max <= C3, "C3 bound")

    u5 = F(431, 200)
    check(3 * (u5 - 1) ** 2 > 4, "u5 > 1 + 2/sqrt(3)")
    c_end_w1 = certify_log_ratio(u5 * u5, F(1))
    c_mid1 = 2 * certify_log_ratio(1 + (1 + 2 * p) / 3, 1 - (2 + p * p) / 6)
    p_w1 = mean_bound(1, 1, p)
    check(p_w1 == F(37, 65), "m(1,1,3/5) = 37/65")
    c_mid2 = 2 * certify_log_ratio(1 + (1 + 2 * p_w1) / 3, 1 - (2 + p_w1 * p_w1) / 6)
    c_bond6 = 2 * certify_log_ratio(1 + p_w1 * p_w1, 1 - p_w1 * p_w1)
    c_bond2 = 2 * certify_log_ratio(1 + p * p, 1 - p * p)
    C4 = F(ceil((2 * c_end_w1 + 2 * c_mid1 + 2 * c_mid2 + c_bond6) * 100), 100)
    check(2 * c_end_w1 + 2 * c_mid1 + 2 * c_mid2 + c_bond6 <= C4 and 2 * F(24, 10) <= C4, "C4 bounds")
    C5 = max(F(ceil((2 * c_end_w1 + c_bond2) * 100), 100), F(48, 10))
    check(2 * F(24, 10) <= C5 and 2 * c_end_w1 + c_bond2 <= C5, "C5 covers H=1 and H=2")

    for k in range(3):
        second = F((k + 1) * (k + 2), 20)
        elog = -sum(F(1, j) for j in range(k + 1, 4))
        check(elog >= 3 * second - F(32, 15), "base2x2 hull")
    check(E_UP**53 < 6**30 and F(64, 15) - 1 - F(53, 30) == F(3, 2), "base2x2 3/2")
    C_BASE = F(6)

    scale = (
        F(560, 13)
        * 16
        * (F(2, h1) * ceil(F(b1 + h1, h1)))
        * (F(2, h2) * ceil(F(b2 + h2, h2)))
        * (12 * P_SIDE)
        * (4 * Q_SIDE)
        * 24
        * 2
    )
    power = 2 * N_EXP + R_LOSS + C1 + C2 + C3 + C4 + C5 + C_BASE
    p_int = floor(power)
    p_frac = power - p_int
    inv_gap_hi = scale * (E_UP**p_int) * series_hi(p_frac, 20)
    exp10 = ceil(math.log10(float(inv_gap_hi)))
    while inv_gap_hi > 10**exp10:
        exp10 += 1
    mant = 1
    for m_try in range(9, 0, -1):
        if m_try * inv_gap_hi <= 10**exp10:
            mant = m_try
            break
    lo_exact = F(mant, 10**exp10)
    check(lo_exact * inv_gap_hi <= 1, "final lower bound check")
    histories.cache_clear()
    boxes.cache_clear()
    gc.collect()
    print(
        f"LOWER BOUND CERTIFIED: C1={float(C1):.2f}, C2={float(C2):.2f}, N=e^{N_EXP} (R_LOSS={float(R_LOSS):.2f}), "
        f"P={P_SIDE}, Q={Q_SIDE}, C3={float(C3):.2f}, C4={float(C4):.2f}, C5={float(C5):.2f}, "
        f"power={float(power):.2f} => gamma >= {mant}e-{exp10}",
        flush=True,
    )
    return lo_exact, f"{mant}e-{exp10}"


# =============================================================================
# 8. Upper bound: m=10 bare walks, 3x3 endpoint-blocked (U4), diagrammatic F_q,
#    exact step-1..4 + 2-tier forward-clean unrolling, and floor-rescaled layers(20)
# =============================================================================


def solve_bare_walk(m=10, R=11, block_edges=()):
    paths, start, succ, kind = histories(m)
    points, idx, dest, wall, _ = boxes(R)
    nt, ns = len(points), len(paths)
    c0, v = idx[0, 0], idx[1, 0]
    w_bare = [F(1, 3), F(1, 3), F(1, 5), F(0)]
    check(R >= 2, "bare R >= 2")
    blk_by_j = {j: [] for j in range(4)}
    for pt, dj in block_edges:
        check(abs(pt[0]) < R and abs(pt[1]) < R, "strictly interior bare block_edge")
        blk_by_j[dj].append(idx[pt])
    layers = []
    for j in range(4):
        aa = np.array([up(z) for z in w_bare], dtype=np.int64)[kind[:, j]]
        check(0 <= int(aa.min()) and int(aa.max()) <= Z_GRID, "bare aa")
        if blk_by_j[j]:
            aa_2d = np.broadcast_to(aa[None, :], (nt, ns)).copy()
            for row_id in blk_by_j[j]:
                aa_2d[row_id, :] = 0
            layers.append((dest[j, :, None], succ[:, j], wall[j], aa_2d))
        else:
            layers.append((dest[j, :, None], succ[:, j], wall[j], aa))
    p = solve_supersol_p(nt, ns, layers, [c0], v, Z_GRID)
    return p, idx, start, succ


def intact_trails_lower_exact(u, v, l_max, w_s, w_t, forb_set):
    """Exact rational lower bound on C_{uv} from trails of length <= l_max avoiding (0,0) and forb_set."""
    vis = {u: 1}
    used_e = set()
    total = F(0)

    def dfs(curr, prev_dir, length, wt):
        nonlocal total
        if curr == v:
            total += wt
            return
        if length == l_max:
            return
        if abs(curr[0] - v[0]) + abs(curr[1] - v[1]) > l_max - length:
            return
        revisit = vis.get(curr, 0) > 1
        for d in D:
            nxt = (curr[0] + d[0], curr[1] + d[1])
            if nxt in forb_set or nxt == (0, 0):
                continue
            ek = (curr, nxt) if curr < nxt else (nxt, curr)
            if ek in used_e:
                continue
            sw = F(1, 5) if revisit else (w_s if d == prev_dir else w_t)
            used_e.add(ek)
            vis[nxt] = vis.get(nxt, 0) + 1
            dfs(nxt, d, length + 1, wt * sw)
            vis[nxt] -= 1
            used_e.remove(ek)

    dfs(u, u, 0, F(1))
    return total


def certify_upper_bound():
    # Torus tail for L >= 2304 (and hence all L >= e^23):
    tail = F(1, 10000)
    check(162 * F(79, 81) ** 575 < tail, "torus bare-walk tail")

    # 1. Universal bare walk (m=10, R=11) + 3x3 endpoint-blocked (U4) walks:
    p_bare, idx, start, succ = solve_bare_walk(m=10, R=11)
    c_u = F(int(p_bare[idx[-1, 0], start[1]]), Z_GRID) + tail
    d_u = F(int(p_bare[idx[0, 1], start[2]]), Z_GRID) + tail
    print(f"UB bare m=10 R=11: c_u <= {float(c_u):.6f}, d_u <= {float(d_u):.6f}", flush=True)

    # Exact closed-loop factor l_loop from target (1,0) back to (1,0) avoiding (0,0) with first step 1/5:
    l_loop = F(1, 5) * (
        F(int(p_bare[idx[2, 0], start[0]]), Z_GRID)
        + F(int(p_bare[idx[1, 1], start[2]]), Z_GRID)
        + F(int(p_bare[idx[1, -1], start[3]]), Z_GRID)
    ) + 3 * tail
    check(l_loop < F(1, 10), "l_loop < 0.1")
    # Diagrammatic root quartic bound: F_q <= (1 + l_loop) * (c_u^2 + 2 d_u^2) / 9
    F_q = (1 + l_loop) * (c_u * c_u + 2 * d_u * d_u) / 9
    print(f"UB l_loop <= {float(l_loop):.6f} => F_q <= {float(F_q):.6f}", flush=True)

    # 3x3 endpoint-blocked (U4) at m=10, R=11 (3 runs; avoiding Sy is mirror of avoiding Ny):
    p_ey, _, _, _ = solve_bare_walk(m=10, R=11, block_edges=[((2, 0), 1)])
    p_ny, _, _, _ = solve_bare_walk(m=10, R=11, block_edges=[((1, 1), 3)])
    p_only_ey, _, _, _ = solve_bare_walk(m=10, R=11, block_edges=[((1, 1), 3), ((1, -1), 2)])
    w_no_ey = F(int(p_ey[idx[-1, 0], start[1]]), Z_GRID) + tail
    n_no_ey = F(int(p_ey[idx[0, 1], start[2]]), Z_GRID) + tail
    w_no_ny = F(int(p_ny[idx[-1, 0], start[1]]), Z_GRID) + tail
    n_no_ny = F(int(p_ny[idx[0, 1], start[2]]), Z_GRID) + tail
    s_no_ny = F(int(p_ny[idx[0, -1], start[3]]), Z_GRID) + tail
    a_wey_max = F(int(p_only_ey[idx[-1, 0], start[1]]), Z_GRID) + tail
    s_main = max(w_no_ny + s_no_ny, n_no_ny + s_no_ny, w_no_ey + n_no_ey, w_no_ny + n_no_ny)
    s_wey = 2 * n_no_ey
    check(s_wey >= s_main and (3 - s_main) / 5 <= 1, "(U4) monotonicity")
    print(f"UB 3x3 (U4): s_main<={float(s_main):.6f}, s_wey<={float(s_wey):.6f}, a_wey<={float(a_wey_max):.6f}", flush=True)

    # 2. Universal step weights and exact rational unrolling for Root, Step 2, Step 3, and FWD-d2:
    def initial(nonexit, exitcost, quartic=F(0)):
        check(1 + (nonexit + exitcost) / 3 + quartic < F(5, 3), "initial A < 5/3")
        return (1 + nonexit / 5) / (3 * (1 + (nonexit + exitcost) / 3 + quartic))

    w_lu_f = initial(c_u, 2 * d_u)
    w_tu_f = initial(d_u, c_u + d_u)
    # Round universal lower weights down slightly to clean rationals so exact intact-trail sums have small denominators:
    scale = 10**6
    w_lu = floor(scale * w_lu_f)
    w_tu = floor(scale * w_tu_f)
    w_s_gen = F(w_lu, scale)
    w_t_gen = F(w_tu, scale)

    # Exact rational unroller recording every queried unvisited site (guaranteeing mask soundness by construction!):
    def unroll_exact(pos, vis_set, back_dir, h_idx, depth_rem, target, extra_forb, l_hi, l_lo, record_set=None, forbid_yneg=False):
        if pos == target:
            return F(1)
        if pos == (0, 0):
            return F(0)
        if depth_rem == 0:
            return F(int(p_bare[idx[pos], h_idx]), Z_GRID)
        revisit = pos in vis_set
        nvis = vis_set | {pos}
        forb = nvis | {(0, 0)} | extra_forb
        straight = (-back_dir[0], -back_dir[1])
        sides = [d for d in D if d != back_dir and d != straight]
        c_p = [F(0), F(0)]
        c_opp = F(0)
        if not revisit:
            ll = l_hi if depth_rem >= 4 else l_lo
            if forbid_yneg:
                # Only use sites with y >= 0; explicitly record every site used in intact corner paths!
                for si, s in enumerate(sides):
                    p1 = (pos[0] + straight[0], pos[1] + straight[1])
                    q1 = (pos[0] + straight[0] + s[0], pos[1] + straight[1] + s[1])
                    p2 = (pos[0] + s[0], pos[1] + s[1])
                    if all(pt[1] >= 0 and pt not in forb for pt in (p1, q1, p2)):
                        val = w_t_gen * w_t_gen
                        if record_set is not None:
                            record_set.update((p1, q1, p2))
                        if ll >= 4:
                            a1 = (p1[0] + straight[0], p1[1] + straight[1])
                            a2 = (a1[0] + s[0], a1[1] + s[1])
                            if a1[1] >= 0 and a2[1] >= 0 and a1 not in forb and a2 not in forb:
                                val += w_s_gen * w_s_gen * w_t_gen * w_t_gen
                                if record_set is not None:
                                    record_set.update((a1, a2))
                            b1 = (q1[0] + s[0], q1[1] + s[1])
                            b2 = (p2[0] + s[0], p2[1] + s[1])
                            if b1[1] >= 0 and b2[1] >= 0 and b1 not in forb and b2 not in forb:
                                val += w_s_gen * (w_t_gen**3)
                                if record_set is not None:
                                    record_set.update((b1, b2))
                        c_p[si] = val
            else:
                rel_forb = frozenset((x - pos[0], y - pos[1]) for x, y in forb)
                for si, s in enumerate(sides):
                    if straight not in rel_forb and s not in rel_forb:
                        c_p[si] = intact_trails_lower_exact(straight, s, ll, w_s_gen, w_t_gen, rel_forb)
                if sides[0] not in rel_forb and sides[1] not in rel_forb and ll >= 4:
                    c_opp = intact_trails_lower_exact(sides[0], sides[1], ll, w_s_gen, w_t_gen, rel_forb)
        tot = F(0)
        for j_d, d in enumerate(D):
            if d == back_dir:
                continue
            nxt = (pos[0] + d[0], pos[1] + d[1])
            if nxt == (0, 0):
                continue
            nh = int(succ[h_idx, j_d])
            if nh == 0:
                continue
            if revisit:
                sw = F(1, 5)
            else:
                if d == straight:
                    rmax = (1 + c_opp / 5) / (1 + (c_opp + c_p[0] + c_p[1]) / 3)
                else:
                    si = sides.index(d)
                    ce, cn = c_p[si], c_p[1 - si]
                    rmax = (1 + cn / 5) / (1 + (ce + cn + c_opp) / 3)
                # Round rmax UP cleanly to 1/100000 to prevent Fraction denominator explosion across depth 5!
                rmax_up = F(ceil(rmax * 100000), 100000)
                check(rmax <= rmax_up <= 1, "rmax_up")
                sw = rmax_up / 3
            tot += sw * unroll_exact(nxt, nvis, (-d[0], -d[1]), nh, depth_rem - 1, target, extra_forb, l_hi, l_lo, record_set, forbid_yneg)
        return tot

    # Root (depth 5, L<=6 corners at top levels, L<=2 below) — ONLY (0,0) deleted!
    c_r = unroll_exact((-1, 0), frozenset(), (1, 0), start[1], 5, (1, 0), frozenset(), 6, 2) + tail
    d_r = unroll_exact((0, 1), frozenset(), (0, -1), start[2], 5, (1, 0), frozenset(), 6, 2) + tail
    # Step 2 (at (1,0), ONLY arrival (0,-1) in local frame visited!):
    c_s2 = unroll_exact((-1, 0), frozenset(), (1, 0), start[1], 5, (1, 0), frozenset({(0, -1)}), 6, 2) + tail
    d_s2 = unroll_exact((0, 1), frozenset(), (0, -1), start[2], 5, (1, 0), frozenset({(0, -1)}), 6, 2) + tail
    # Step 3 (max over all 3 possible 2-vertex prefix geometries {(0,-1),(0,-2)}, {(0,-1),(1,-1)}, {(0,-1),(-1,-1)}):
    s3_geoms = (frozenset({(0, -1), (0, -2)}), frozenset({(0, -1), (1, -1)}), frozenset({(0, -1), (-1, -1)}))
    c_s3 = max(unroll_exact((-1, 0), frozenset(), (1, 0), start[1], 5, (1, 0), ef, 6, 2) for ef in s3_geoms) + tail
    d_s3 = max(unroll_exact((0, 1), frozenset(), (0, -1), start[2], 5, (1, 0), ef, 6, 2) for ef in s3_geoms) + tail
    # Step 4 (max over all 9 possible 3-vertex self-avoiding prefix geometries ending at (0,0) from (0,-1)):
    s4_geoms = []
    v2 = (0, -1)
    for d1_s in D:
        v1 = (v2[0] + d1_s[0], v2[1] + d1_s[1])
        if v1 == (0, 0):
            continue
        for d0_s in D:
            v0 = (v1[0] + d0_s[0], v1[1] + d0_s[1])
            if v0 == v2 or v0 == (0, 0):
                continue
            s4_geoms.append(frozenset({v0, v1, v2}))
    check(len(s4_geoms) == 9, "Step 4 geom count")
    c_s4 = max(unroll_exact((-1, 0), frozenset(), (1, 0), start[1], 4, (1, 0), ef, 4, 2) for ef in s4_geoms) + tail
    d_s4 = max(unroll_exact((0, 1), frozenset(), (0, -1), start[2], 4, (1, 0), ef, 4, 2) for ef in s4_geoms) + tail
    # Forward-clean depth 2 (ONLY sites in y >= 0 assumed unvisited, recording EXACT queried mask!):
    fwd_mask_set = {(-1, 0), (0, 1), (1, 0)}
    c_fc = unroll_exact((-1, 0), frozenset(), (1, 0), start[1], 2, (1, 0), frozenset(), 2, 2, fwd_mask_set, forbid_yneg=True) + tail
    d_fc = unroll_exact((0, 1), frozenset(), (0, -1), start[2], 2, (1, 0), frozenset(), 2, 2, fwd_mask_set, forbid_yneg=True) + tail
    fwd_mask_set |= {(-x, y) for x, y in list(fwd_mask_set)}
    fwd_mask_set.discard((0, 0))
    check(all(y >= 0 for _, y in fwd_mask_set), "fwd_mask_set strictly y >= 0")
    for u_p in ((-1, 0), (0, 1), (1, 0)):
        for dx, dy in D:
            np_u = (u_p[0] + dx, u_p[1] + dy)
            if np_u != (0, 0) and np_u[1] >= 0:
                fwd_mask_set.add(np_u)
    d2_pts = sorted(fwd_mask_set)

    # Forward-clean depth 1 fallback (smaller 12-pt mask in y >= 0!):
    fwd1_mask_set = {(-1, 0), (0, 1), (1, 0)}
    c_fc1 = unroll_exact((-1, 0), frozenset(), (1, 0), start[1], 1, (1, 0), frozenset(), 2, 2, fwd1_mask_set, forbid_yneg=True) + tail
    d_fc1 = unroll_exact((0, 1), frozenset(), (0, -1), start[2], 1, (1, 0), frozenset(), 2, 2, fwd1_mask_set, forbid_yneg=True) + tail
    fwd1_mask_set |= {(-x, y) for x, y in list(fwd1_mask_set)}
    fwd1_mask_set.discard((0, 0))
    check(all(y >= 0 for _, y in fwd1_mask_set), "fwd1_mask_set strictly y >= 0")
    d1_pts = sorted(fwd1_mask_set)
    # Free large bare-walk arrays before layers():
    del p_bare, p_ey, p_ny, p_only_ey
    histories.cache_clear()
    boxes.cache_clear()
    gc.collect()

    # Integer step weights in units of 1 / scale (rounded DOWN -> exact lower bound!):
    wr = floor(scale * initial(c_r + 2 * d_r, c_r + 2 * d_r, F_q))
    w_cav_l = floor(scale * initial(c_r, 2 * d_r))
    w_cav_t = floor(scale * initial(d_r, c_r + d_r))
    w_l2 = floor(scale * initial(c_s2, 2 * d_s2))
    w_t2 = floor(scale * initial(d_s2, c_s2 + d_s2))
    w_l3 = floor(scale * initial(c_s3, 2 * d_s3))
    w_t3 = floor(scale * initial(d_s3, c_s3 + d_s3))
    w_l4 = floor(scale * initial(c_s4, 2 * d_s4))
    w_t4 = floor(scale * initial(d_s4, c_s4 + d_s4))
    w_lc = floor(scale * initial(c_fc, 2 * d_fc))
    w_tc = floor(scale * initial(d_fc, c_fc + d_fc))
    w_lc1 = floor(scale * initial(c_fc1, 2 * d_fc1))
    w_tc1 = floor(scale * initial(d_fc1, c_fc1 + d_fc1))
    wa = floor(scale / (5 + d_u))
    wo = scale // 5
    print(
        f"UB weights (1e-6): root={wr}, cav=({w_cav_l},{w_cav_t}), s2=({w_l2},{w_t2}), s3=({w_l3},{w_t3}), "
        f"s4=({w_l4},{w_t4}), fwd2({len(d2_pts)}pts)=({w_lc},{w_tc}), fwd1({len(d1_pts)}pts)=({w_lc1},{w_tc1}), u=({w_lu},{w_tu})",
        flush=True,
    )

    # 3. Exact 3-direction half-space walk tail factor V_E (truncated at M = 100 steps => finite length <= limit + 101!):
    # In state E (just stepped East into a brand-new column x'), EVERY site in {x'' >= x'} is unvisited => FWD-d2 clean!
    wl_c_f, wt_c_f = F(w_lc, scale), F(w_tc, scale)
    wl_u_f, wt_u_f = F(w_lu, scale), F(w_tu, scale)
    ve_m, vn_m = F(1), F(1)
    for _ in range(100):
        ve_m, vn_m = 1 + wl_c_f * ve_m + 2 * wt_c_f * vn_m, 1 + wl_u_f * vn_m + wt_u_f * ve_m
    v_e_int = floor(scale * ve_m)
    check(v_e_int > scale, "v_e_int > 1")

    # 4. Floor-rescaled exact-integer inlined layers(limit) with vertical reflection symmetry:
    limit = 20
    W_INIT = 10**12
    W = 4 * limit + 7
    center = (W * W) // 2
    fwd_right = [(1, -W), (-1, W), (W, 1), (-W, -1)]
    masks = [tuple(rx * rgt + fy * fwd for rx, fy in d2_pts) for fwd, rgt in fwd_right]
    masks1 = [tuple(rx * rgt + fy * fwd for rx, fy in d1_pts) for fwd, rgt in fwd_right]
    # Verify every mask offset stays safely inside the grid for any point within distance limit of center!
    max_off = max(abs(rx) + abs(fy) for rx, fy in d2_pts)
    check(2 * (limit + max_off + 2) < W, "grid padding for clean masks")

    # Fast unrolled clean checkers (zero loop overhead, pure local indexing):
    def make_chks(ms):
        out = []
        for m_tup in ms:
            expr = " or ".join(f"v[p+({off})]" for off in m_tup)
            ns = {}
            exec(f"def chk(v, p): return not ({expr})", ns)
            out.append(ns["chk"])
        return tuple(out)

    chks = make_chks(masks)
    chks1 = make_chks(masks1)

    vertices = [0] * (W * W)
    edges = [0] * (2 * W * W)
    vertices[center] = 1
    edges[2 * center + 1] = 1

    dist_acc = 0
    cav_acc = 0
    tail_acc = 0
    penult = limit - 1
    wr4 = 4 * wr
    wr8 = 8 * wr
    wcavl2, wcavt2 = 2 * w_cav_l, 2 * w_cav_t

    def dfs_asym(j, pos, x, y, a_idx, w, min_x, max_x, min_y, max_y):
        nonlocal dist_acc, cav_acc, tail_acc
        first = vertices[pos] == 0
        if first:
            if abs(x) + abs(y) > 1:
                dist_acc += w * wr8
            elif j > 1:
                if not ((a_idx == 0 and x == 1) or (a_idx == 1 and x == -1) or (a_idx == 2 and y == 1) or (a_idx == 3 and y == -1)):
                    cav_acc += w * (wcavl2 if x == -1 else wcavt2)
        if j == limit:
            if x >= max_x:
                tail_acc += w * wr8 * ((w_lu if a_idx == 0 else w_tu) if first else wo)
            elif x < 0 and x <= min_x:
                tail_acc += w * wr8 * ((w_lu if a_idx == 1 else w_tu) if first else wo)
            elif y > 0 and y >= max_y:
                tail_acc += w * wr8 * ((w_lu if a_idx == 2 else w_tu) if first else wo)
            elif y < 0 and y <= min_y:
                tail_acc += w * wr8 * ((w_lu if a_idx == 3 else w_tu) if first else wo)
            return
        if not first:
            ws = wa if pos == center else wo
            wt = ws
        elif j == 2:
            ws, wt = w_l3, w_t3
        elif j == 3:
            ws, wt = w_l4, w_t4
        elif chks[a_idx](vertices, pos):
            ws, wt = w_lc, w_tc
        elif chks1[a_idx](vertices, pos):
            ws, wt = w_lc1, w_tc1
        else:
            ws, wt = w_lu, w_tu
        nmin_x = x if x < min_x else min_x
        nmax_x = x if x > max_x else max_x
        nmin_y = y if y < min_y else min_y
        nmax_y = y if y > max_y else max_y
        vertices[pos] += 1
        p2 = pos + pos
        if j == penult:
            if not edges[p2 + 1]:
                nw = (w * (ws if a_idx == 0 else wt)) // scale
                nx = x + 1
                nf = vertices[pos + 1] == 0
                if nf:
                    if abs(nx) + abs(y) > 1:
                        dist_acc += nw * wr8
                    elif not (nx == 1 and y == 0):
                        cav_acc += nw * (wcavl2 if nx == -1 else wcavt2)
                if nx >= nmax_x:
                    tail_acc += nw * wr8 * (w_lu if nf else wo)
                elif nx < 0 and nx <= nmin_x:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif y > 0 and y >= nmax_y:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif y < 0 and y <= nmin_y:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
            if not edges[p2 - 1]:
                nw = (w * (ws if a_idx == 1 else wt)) // scale
                nx = x - 1
                nf = vertices[pos - 1] == 0
                if nf:
                    if abs(nx) + abs(y) > 1:
                        dist_acc += nw * wr8
                    elif not (nx == -1 and y == 0):
                        cav_acc += nw * (wcavl2 if nx == -1 else wcavt2)
                if nx >= nmax_x:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif nx < 0 and nx <= nmin_x:
                    tail_acc += nw * wr8 * (w_lu if nf else wo)
                elif y > 0 and y >= nmax_y:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif y < 0 and y <= nmin_y:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
            if not edges[p2 + W]:
                nw = (w * (ws if a_idx == 2 else wt)) // scale
                ny = y + 1
                nf = vertices[pos + W] == 0
                if nf:
                    if abs(x) + abs(ny) > 1:
                        dist_acc += nw * wr8
                    elif not (x == 0 and ny == 1):
                        cav_acc += nw * (wcavl2 if x == -1 else wcavt2)
                if x >= nmax_x:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif x < 0 and x <= nmin_x:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif ny > 0 and ny >= nmax_y:
                    tail_acc += nw * wr8 * (w_lu if nf else wo)
                elif ny < 0 and ny <= nmin_y:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
            if not edges[p2 - W]:
                nw = (w * (ws if a_idx == 3 else wt)) // scale
                ny = y - 1
                nf = vertices[pos - W] == 0
                if nf:
                    if abs(x) + abs(ny) > 1:
                        dist_acc += nw * wr8
                    elif not (x == 0 and ny == -1):
                        cav_acc += nw * (wcavl2 if x == -1 else wcavt2)
                if x >= nmax_x:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif x < 0 and x <= nmin_x:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif ny > 0 and ny >= nmax_y:
                    tail_acc += nw * wr8 * (w_tu if nf else wo)
                elif ny < 0 and ny <= nmin_y:
                    tail_acc += nw * wr8 * (w_lu if nf else wo)
        else:
            nj = j + 1
            ek = p2 + 1
            if not edges[ek]:
                edges[ek] = 1
                dfs_asym(nj, pos + 1, x + 1, y, 0, (w * (ws if a_idx == 0 else wt)) // scale, nmin_x, nmax_x, nmin_y, nmax_y)
                edges[ek] = 0
            ek = p2 - 1
            if not edges[ek]:
                edges[ek] = 1
                dfs_asym(nj, pos - 1, x - 1, y, 1, (w * (ws if a_idx == 1 else wt)) // scale, nmin_x, nmax_x, nmin_y, nmax_y)
                edges[ek] = 0
            ek = p2 + W
            if not edges[ek]:
                edges[ek] = 1
                dfs_asym(nj, pos + W, x, y + 1, 2, (w * (ws if a_idx == 2 else wt)) // scale, nmin_x, nmax_x, nmin_y, nmax_y)
                edges[ek] = 0
            ek = p2 - W
            if not edges[ek]:
                edges[ek] = 1
                dfs_asym(nj, pos - W, x, y - 1, 3, (w * (ws if a_idx == 3 else wt)) // scale, nmin_x, nmax_x, nmin_y, nmax_y)
                edges[ek] = 0
        vertices[pos] -= 1

    def dfs_axis(j, pos, x, a_idx, w, min_x, max_x):
        nonlocal dist_acc, cav_acc, tail_acc
        first = vertices[pos] == 0
        if first:
            if abs(x) > 1:
                dist_acc += w * wr4
            elif j > 1 and not ((a_idx == 0 and x == 1) or (a_idx == 1 and x == -1)):
                cav_acc += w * (w_cav_l if x == -1 else w_cav_t)
        if j == limit:
            if x >= max_x:
                tail_acc += w * wr4 * ((w_lu if a_idx == 0 else w_tu) if first else wo)
            elif x < 0 and x <= min_x:
                tail_acc += w * wr4 * ((w_lu if a_idx == 1 else w_tu) if first else wo)
            return
        if not first:
            ws = wa if pos == center else wo
            wt = ws
        elif j == 1:
            ws, wt = w_l2, w_t2
        elif j == 2:
            ws, wt = w_l3, w_t3
        elif j == 3:
            ws, wt = w_l4, w_t4
        elif chks[a_idx](vertices, pos):
            ws, wt = w_lc, w_tc
        elif chks1[a_idx](vertices, pos):
            ws, wt = w_lc1, w_tc1
        else:
            ws, wt = w_lu, w_tu
        nmin_x = x if x < min_x else min_x
        nmax_x = x if x > max_x else max_x
        vertices[pos] += 1
        nj = j + 1
        p2 = pos + pos
        if not edges[p2 + 1]:
            edges[p2 + 1] = 1
            dfs_axis(nj, pos + 1, x + 1, 0, (w * (ws if a_idx == 0 else wt)) // scale, nmin_x, nmax_x)
            edges[p2 + 1] = 0
        if not edges[p2 - 1]:
            edges[p2 - 1] = 1
            dfs_axis(nj, pos - 1, x - 1, 1, (w * (ws if a_idx == 1 else wt)) // scale, nmin_x, nmax_x)
            edges[p2 - 1] = 0
        if not edges[p2 + W]:
            edges[p2 + W] = 1
            dfs_asym(nj, pos + W, x, 1, 2, (w * wt) // scale, nmin_x, nmax_x, 0, 0)
            edges[p2 + W] = 0
        vertices[pos] -= 1

    dfs_axis(1, center + 1, 1, 0, W_INIT, 0, 0)
    m_val = F(cav_acc, W_INIT * scale)
    r_enum = F(dist_acc, W_INIT * scale)
    r_tail = F(tail_acc * v_e_int, W_INIT * scale * scale * scale)
    r_tot = r_enum + r_tail
    near = (m_val + F(1, 3)) / (1 + m_val)
    chi = 4 * near + r_tot
    p3 = F(7, 25) * (1 - (3 - s_main) * m_val + (s_wey - s_main) * a_wey_max / 3) / (1 + m_val)
    check(p3 > 0, "p3 > 0")
    val = F(72, 7) * p3 / (6 + 9 * chi)
    hi_exact = F(ceil(val * 10**6), 10**6)
    check(val <= hi_exact, "upper rounding")
    print(
        f"UPPER BOUND CERTIFIED (limit={limit}): m>={float(m_val):.6f}, R_enum>={float(r_enum):.5f}, "
        f"R_tail>={float(r_tail):.5f}, R_tot>={float(r_tot):.5f} => gamma <= {hi_exact} ({float(hi_exact):.6f})",
        flush=True,
    )
    return hi_exact


def main():
    star()
    ring_check()
    lo, lo_str = certify_lower_bound()
    hi = certify_upper_bound()
    check(0 < lo <= hi, f"interval validity: {lo} <= {hi}")
    # Print final JSON interval on the last line:
    print(json.dumps({"interval": [lo_str, str(hi)]}))


if __name__ == "__main__":
    main()
