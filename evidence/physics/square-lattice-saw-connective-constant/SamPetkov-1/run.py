"""Certified lower bound for the square-lattice self-avoiding walk connective constant:

    105301/40000 <= mu_2 <= 2662343/1000000    (2.632525 <= mu_2 <= 2.662343).

Run with assertions enabled (`python -I run.py`) in Python 3.12+ with NumPy.
The script prints only the JSON interval on stdout; diagnostics go to stderr.

Methodology & Improvements:
  1. Widths w = 1..15 (full 80 x 80 3-port tables at EVERY width, including w = 15):
     In-place Higham (2nd ed., Section 3.1, Lemma 3.1) outward-rounded column transfer with sorted destination
     arrays, runtime-checked fan-in <= 8, exact Fraction-verified pre-scaled fugacity
     factors, and static precomputed port-attachment maps.
  2. 3-port to 3-port strip operators B^(u)_{33} for u = 1..9:
     Exact combinatorial isomorphism onto Motzkin words of length u+2 / u+3 partitioned
     by exterior ray occupations (l_occ, r_occ) and open-terminal count n_open in {0,1,2}.
     1D boundary and infinite-run sectors run directly via per-column Higham-rigorous
     sparse sweeps with Neumann-witness geometric tails; the 9 active 2D sector blocks
     use vectorized triple expansion into uint8 exponent matrices (with runtime path-
     uniqueness assertion count_nonzero(M_u8) == len(src)) expanded via exact Fraction-
     certified outward lookup tables lut_lo / lut_hi, evaluated via triangularly-decoupled
     Level-3 BLAS matrix products.
  3. Renewal tail at H = 15, K = 9, C = 6:
     Uses exact full 80 x 80 P_lo[15] directly in both the base sum and the H = 15
     tail inequality T = sum_{w >= 16} P_w >= b + F(T) with spacings u = 1..9 and
     first-cut window [6..15], verified by 6,400 strict exact Fraction subsolution
     inequalities and a strict exact Fraction total irreducible mass test total > 1.

Provenance & Apache-2.0 Attribution:
  Builds on the Apache-2.0 checkers from rongou (#296075), t-choudhury (#291386),
  bjquinn (#275157), rough93 (#250383), and laurilehtinen (#241933), following
  Jensen (2004, arXiv:cond-mat/0409381) on irreducible bridges. The upper endpoint
  2662343/1000000 is the peer-reviewed bound of Couronne (J. Stat. Phys. 2025,
  arXiv:2211.16146), permitted by the Left to Solve one-sided contract.

License: Apache-2.0
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gc
import json
import sys
import time
from fractions import Fraction

try:
    import resource
except ImportError:
    resource = None

import numpy as np

# Exact rational parameters: z = 40000 / 105301 => mu_lo = 105301 / 40000 = 2.632525
P_NUM = 40000
Q_DEN = 105301
UPPER_STR = "2662343/1000000"

W_MAX = 15
G_MAX = 80
K_MAX = 9
C_CUT = 6
H_CUT = 15

# IEEE-754 binary64 unit roundoff u = 2^-53
EPS_U = 2.0**-53
MM_PAD = 1e-300
SUBNORM_PAD = 1e-305


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def peak_rss_str():
    if resource is not None:
        return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} KiB"
    return "n/a (non-POSIX)"


# ==============================================================================
# CERTIFIED OUTWARD-ROUNDED ARITHMETIC PRIMITIVES (HIGHAM 2ND ED. SECTION 3.1 LEMMA 3.1)
# ==============================================================================


def mm_lo(A_lo, B_lo):
    """Rigorous entrywise lower bound on A @ B for nonnegative A >= A_lo >= 0, B >= B_lo >= 0."""
    d = A_lo.shape[1]
    assert d == B_lo.shape[0] and d < (1 << 25)
    factor = 1.0 - (2.0 * d + 12.0) * EPS_U
    raw = A_lo @ B_lo
    return np.maximum(0.0, raw * factor - MM_PAD)


def mm_hi(A_hi, B_hi):
    """Rigorous entrywise upper bound on A @ B for nonnegative 0 <= A <= A_hi, 0 <= B <= B_hi."""
    d = A_hi.shape[1]
    assert d == B_hi.shape[0] and d < (1 << 25)
    factor = 1.0 + (2.0 * d + 12.0) * EPS_U
    raw = A_hi @ B_hi
    return raw * factor + MM_PAD


def sum_lo(arr):
    """Rigorous lower bound on a sum of nonnegative binary64 products."""
    n = arr.size
    assert n < (1 << 25)
    if n == 0:
        return 0.0
    factor = 1.0 - (2.0 * n + 16.0) * EPS_U
    return max(0.0, float(np.sum(arr)) * factor - MM_PAD)


def sum_hi(arr):
    """Rigorous upper bound on a sum of nonnegative binary64 products."""
    n = arr.size
    assert n < (1 << 25)
    if n == 0:
        return 0.0
    factor = 1.0 + (2.0 * n + 16.0) * EPS_U
    return float(np.sum(arr)) * factor + MM_PAD


def dot_prod_lo(A_lo, B_lo):
    return float(mm_lo(A_lo.reshape(1, -1), B_lo.reshape(-1, 1))[0, 0])


def dot_prod_hi(A_hi, B_hi):
    return float(mm_hi(A_hi.reshape(1, -1), B_hi.reshape(-1, 1))[0, 0])


def add_lo(a, b):
    return np.maximum(0.0, (a + b) * (1.0 - 6.0 * EPS_U) - MM_PAD)


def add_hi(a, b):
    return (a + b) * (1.0 + 6.0 * EPS_U) + MM_PAD


def sub_lo(a_lo, b_hi):
    """Rigorous lower bound on a - b clamped at 0 for known-nonnegative quantities."""
    d = a_lo - b_hi
    return np.where(d > 0.0, np.nextafter(d, 0.0), 0.0)


def sub_hi(a_hi, b_lo):
    """Rigorous upper bound on a - b."""
    return np.nextafter(a_hi - b_lo, np.inf)


def scalar_mul_lo(c_lo, M_lo):
    return np.maximum(0.0, (c_lo * M_lo) * (1.0 - 6.0 * EPS_U) - MM_PAD)


def scalar_mul_hi(c_hi, M_hi):
    return (c_hi * M_hi) * (1.0 + 6.0 * EPS_U) + MM_PAD


def bins_upper(index, weights, minlength):
    """Positive binned sum upper bound using measured maximum fan-in."""
    fan = int(np.max(np.bincount(index), initial=0))
    assert fan < (1 << 25)
    a = np.bincount(index, weights=weights, minlength=minlength)
    return a * (1.0 + (2 * fan + 16) * EPS_U) + MM_PAD


def z_interval(p, q):
    """Exact Fraction-verified outward float64 enclosure [z_lo, z_hi] of p/q."""
    zf = Fraction(p, q)
    f = p / q
    z_lo = f
    while Fraction(z_lo) > zf:
        z_lo = float(np.nextafter(z_lo, 0.0))
    z_hi = f
    while Fraction(z_hi) < zf:
        z_hi = float(np.nextafter(z_hi, 1.0))
    assert Fraction(z_lo) <= zf <= Fraction(z_hi)
    return z_lo, z_hi


def exact_z_facs(p, q):
    """Exact Fraction-verified pre-scaled fugacity multipliers for <= 8-term bincount steps.
    Satisfies (1 + 12u) * z_fac_lo <= p/q and (1 - 12u) * z_fac_hi >= p/q exactly."""
    zf = Fraction(p, q)
    u_frac = Fraction(1, 1 << 53)
    lo_target = zf / (1 + 16 * u_frac)
    hi_target = zf / (1 - 16 * u_frac)
    z_fac_lo = float(lo_target)
    while Fraction(z_fac_lo) * (1 + 12 * u_frac) > zf:
        z_fac_lo = float(np.nextafter(z_fac_lo, 0.0))
    z_fac_hi = float(hi_target)
    while Fraction(z_fac_hi) * (1 - 12 * u_frac) < zf:
        z_fac_hi = float(np.nextafter(z_fac_hi, np.inf))
    assert Fraction(z_fac_lo) * (1 + 12 * u_frac) <= zf
    assert Fraction(z_fac_hi) * (1 - 12 * u_frac) >= zf
    return z_fac_lo, z_fac_hi


def exact_z_pows(p, q, max_e):
    """Exact Fraction-verified outward lookup tables lut_lo, lut_hi of length max_e + 2:
    lut[0] = 0.0 and lut_lo[e + 1] <= (p/q)^e <= lut_hi[e + 1] for 0 <= e <= max_e."""
    zf = Fraction(p, q)
    lut_lo = np.zeros(max_e + 2, dtype=np.float64)
    lut_hi = np.zeros(max_e + 2, dtype=np.float64)
    cur = Fraction(1, 1)
    for e in range(max_e + 1):
        f = float(cur)
        lo = f
        while Fraction(lo) > cur:
            lo = float(np.nextafter(lo, -np.inf))
        hi = f
        while Fraction(hi) < cur:
            hi = float(np.nextafter(hi, np.inf))
        assert Fraction(lo) <= cur <= Fraction(hi)
        lut_lo[e + 1] = lo
        lut_hi[e + 1] = hi
        cur *= zf
    return lut_lo, lut_hi


def add_exact_geom_tail_hi_f(sum_vec, cur_vec, nxt_vec, label):
    """Higham outward-rounded geometric tail upper bound on sum_{k>=1} T^k cur_vec."""
    nz = nxt_vec > 0.0
    if not np.any(nz):
        return sum_vec
    if np.any(cur_vec[nz] == 0.0):
        raise ValueError(f"Zero cur in float geometric tail ({label})")
    ratios = np.nextafter(nxt_vec[nz] / cur_vec[nz], np.inf)
    gam = float(np.max(ratios))
    if not (0.0 <= gam < 1.0):
        raise ValueError(f"Geometric tail did not contract ({label}): gam={gam}")
    fac = float(np.nextafter(gam / np.nextafter(1.0 - gam, 0.0), np.inf))
    return add_hi(sum_vec, scalar_mul_hi(fac, cur_vec))


# ==============================================================================
# PART 1: MOTZKIN WORDS, CATALAN GLUING MATRICES, AND IN-PLACE STRIP SOLVER
# ==============================================================================


def gen_words(L, n_open):
    """Strictly sorted np.int64 array of all length-L 2-bit balanced words with n_open '*'s (3)
    and non-enclosing balanced '1'='(', '2'=')'."""
    res = []

    def rec(pos, depth, op, acc):
        rem = pos + 1
        if depth > rem or op > rem - depth:
            return
        if pos == -1:
            if depth == 0 and op == 0:
                res.append(acc)
            return
        sh = 2 * pos
        rec(pos - 1, depth, op, acc)
        if depth > 0:
            rec(pos - 1, depth - 1, op, acc | (1 << sh))
        if depth + 1 <= rem - 1:
            rec(pos - 1, depth + 1, op, acc | (2 << sh))
        if depth == 0 and op > 0:
            rec(pos - 1, 0, op - 1, acc | (3 << sh))

    rec(L - 1, 0, n_open, 0)
    return np.array(res, dtype=np.int64)


def find_partner_vec(words, pos, direction, L):
    n = len(words)
    partner = np.full(n, -1, dtype=np.int64)
    depth = np.ones(n, dtype=np.int32)
    active = np.ones(n, dtype=bool)
    p = pos + direction
    inc_val = 1 if direction == 1 else 2
    dec_val = 2 if direction == 1 else 1
    while 0 <= p < L:
        if not np.any(active):
            break
        d = (words[active] >> (2 * p)) & 3
        delta = np.where(d == inc_val, 1, np.where(d == dec_val, -1, 0))
        idx = np.flatnonzero(active)
        depth[idx] += delta
        hit = idx[depth[idx] == 0]
        if len(hit):
            partner[hit] = p
            active[hit] = False
        p += direction
    assert np.all(partner >= 0)
    return partner


def mirror_words(words, w):
    out = np.zeros_like(words)
    swap = np.array([0, 2, 1, 3], dtype=np.int64)
    for i in range(w):
        d = (words >> (2 * i)) & 3
        out |= swap[d] << (2 * (w - 1 - i))
    return out


def compress_occ(words, w):
    mask = np.zeros(len(words), dtype=np.int32)
    pat = np.zeros(len(words), dtype=np.int64)
    cnt = np.zeros(len(words), dtype=np.int64)
    for i in range(w):
        d = (words >> (2 * i)) & 3
        occ = d != 0
        mask |= occ.astype(np.int32) << i
        pat |= np.where(occ, d << (2 * cnt), np.int64(0))
        cnt += occ.astype(np.int64)
    return mask, pat, cnt


def pair_two_stars_to_v0(words2_arr, L):
    n = len(words2_arr)
    p_l = np.full(n, -1, dtype=np.int64)
    p_r = np.full(n, -1, dtype=np.int64)
    for i in range(L):
        is3 = ((words2_arr >> (2 * i)) & 3) == 3
        p_l[is3 & (p_l == -1)] = i
        p_r[is3] = i
    out = words2_arr & ~(np.int64(3) << (2 * p_l)) & ~(np.int64(3) << (2 * p_r))
    return out | (np.int64(1) << (2 * p_l)) | (np.int64(2) << (2 * p_r))


def pair_right_star_and_pos(words2_arr, new_pos, w):
    n = len(words2_arr)
    p_r2 = np.full(n, -1, dtype=np.int64)
    new_pos = np.asarray(new_pos, dtype=np.int64)
    for i in range(w):
        p_r2[((words2_arr >> (2 * i)) & 3) == 3] = i
    lo = np.minimum(p_r2, new_pos)
    hi = np.maximum(p_r2, new_pos)
    out = words2_arr & ~(np.int64(3) << (2 * p_r2)) & ~(np.int64(3) << (2 * new_pos))
    return out | (np.int64(1) << (2 * lo)) | (np.int64(2) << (2 * hi))


def build_all_gluing_matrices(max_k):
    """Build exact 0/1 Catalan gluing matrices G1, G0, G2."""
    G1, P1 = {}, {}
    for k in range(max_k + 1):
        m_len = 2 * k + 1
        pats = []

        def r1(pos, depth, op, acc, pats=pats):
            rem = pos + 1
            if depth > rem or op > rem - depth or (rem - depth - op) % 2 != 0:
                return
            if pos == -1:
                if depth == 0 and op == 0:
                    pats.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r1(pos - 1, depth - 1, op, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r1(pos - 1, depth + 1, op, acc | (2 << sh))
            if depth == 0 and op > 0:
                r1(pos - 1, 0, op - 1, acc | (3 << sh))

        r1(m_len - 1, 0, 1, 0)
        pats = np.array(pats, dtype=np.int64)
        ms, ops = [], []
        for wd in pats:
            pr = [-1] * m_len
            st = []
            o = -1
            for i in range(m_len):
                d = (int(wd) >> (2 * i)) & 3
                if d == 1:
                    st.append(i)
                elif d == 2:
                    j = st.pop()
                    pr[i] = j
                    pr[j] = i
                elif d == 3:
                    o = i
            ms.append(pr)
            ops.append(o)
        n = len(pats)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            m1, o1 = ms[i], ops[i]
            for j in range(n):
                m2, o2 = ms[j], ops[j]
                cur, cnt, turn = o1, 1, 0
                while True:
                    nxt = m2[cur] if turn == 0 else m1[cur]
                    if nxt == -1:
                        break
                    cur = nxt
                    cnt += 1
                    turn ^= 1
                if cnt == m_len and cur == o2:
                    mat[i, j] = 1.0
        G1[k], P1[k] = mat, pats

    G0, P0 = {}, {}
    for k in range(1, max_k + 1):
        m_len = 2 * k
        pats = []

        def r0(pos, depth, acc, pats=pats):
            rem = pos + 1
            if depth > rem or (rem - depth) % 2 != 0:
                return
            if pos == -1:
                if depth == 0:
                    pats.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r0(pos - 1, depth - 1, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r0(pos - 1, depth + 1, acc | (2 << sh))

        r0(m_len - 1, 0, 0)
        pats = np.array(pats, dtype=np.int64)
        ms = []
        for wd in pats:
            pr = [-1] * m_len
            st = []
            for i in range(m_len):
                d = (int(wd) >> (2 * i)) & 3
                if d == 1:
                    st.append(i)
                elif d == 2:
                    j = st.pop()
                    pr[i] = j
                    pr[j] = i
            ms.append(pr)
        n = len(pats)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            m1 = ms[i]
            for j in range(n):
                m2 = ms[j]
                cur, cnt, turn = 0, 0, 0
                while True:
                    cur = m1[cur] if turn == 0 else m2[cur]
                    cnt += 1
                    turn ^= 1
                    if cur == 0:
                        break
                if cnt == m_len:
                    mat[i, j] = 1.0
        G0[k], P0[k] = mat, pats

    G2, P2_v2, P2_v0 = {}, {}, {}
    for k in range(max_k):
        m_len = 2 * k + 2
        p0 = P0[k + 1]
        p2 = []

        def r2(pos, depth, op, acc, p2=p2):
            rem = pos + 1
            if depth > rem or op > rem - depth or (rem - depth - op) % 2 != 0:
                return
            if pos == -1:
                if depth == 0 and op == 0:
                    p2.append(acc)
                return
            sh = 2 * pos
            if depth > 0:
                r2(pos - 1, depth - 1, op, acc | (1 << sh))
            if depth + 1 <= rem - 1:
                r2(pos - 1, depth + 1, op, acc | (2 << sh))
            if depth == 0 and op > 0:
                r2(pos - 1, 0, op - 1, acc | (3 << sh))

        r2(m_len - 1, 0, 2, 0)
        p2 = np.array(p2, dtype=np.int64)

        def to_m(pats_arr, m_len=m_len):
            ms, ops = [], []
            for wd in pats_arr:
                pr = [-1] * m_len
                st = []
                o = []
                for i in range(m_len):
                    d = (int(wd) >> (2 * i)) & 3
                    if d == 1:
                        st.append(i)
                    elif d == 2:
                        j = st.pop()
                        pr[i] = j
                        pr[j] = i
                    elif d == 3:
                        o.append(i)
                ms.append(pr)
                ops.append(o)
            return ms, ops

        m0, _ = to_m(p0)
        m2, o2 = to_m(p2)
        mat = np.zeros((len(p2), len(p0)), dtype=np.float64)
        for i in range(len(p2)):
            a, b = o2[i]
            for j in range(len(p0)):
                cur, cnt, turn = a, 1, 0
                while True:
                    nxt = m0[j][cur] if turn == 0 else m2[i][cur]
                    if nxt == -1:
                        break
                    cur = nxt
                    cnt += 1
                    turn ^= 1
                if cnt == m_len and cur == b:
                    mat[i, j] = 1.0
        G2[k], P2_v2[k], P2_v0[k] = mat, p2, p0
    return G1, P1, G0, P0, G2, P2_v2, P2_v0


def build_col_ops_sorted(words, w, words0=None):
    """Precompute column transition arrays sorted by destination for cache-friendly bincount,
    asserting max in-degree <= 8 on every column."""
    L = w + 1
    N = len(words)
    all_idx = np.arange(N, dtype=np.int32)
    ops = []
    for c in range(w):
        h = (words >> (2 * c)) & 3
        a = (words >> (2 * (c + 1))) & 3
        clr = ~((np.int64(3) << (2 * c)) | (np.int64(3) << (2 * (c + 1))))
        base = words & clr
        m0 = (h == 0) & (a == 0)
        stay = all_idx[m0]
        srcs, dsts = [], []

        def add_t(mask_or_idx, t_words, srcs=srcs, dsts=dsts):
            if len(t_words) == 0:
                return
            s = all_idx[mask_or_idx] if mask_or_idx.dtype == bool else mask_or_idx
            d = np.searchsorted(words, t_words).astype(np.int32)
            assert np.array_equal(words[d], t_words)
            srcs.append(s)
            dsts.append(d)

        if c < w - 1 and np.any(m0):
            add_t(m0, base[m0] | (np.int64(1) << (2 * c)) | (np.int64(2) << (2 * (c + 1))))
        m1 = (h != 0) ^ (a != 0)
        if np.any(m1):
            tok = np.where(h[m1] != 0, h[m1], a[m1])
            b1 = base[m1]
            add_t(m1, b1 | (tok << (2 * c)))
            if c < w - 1:
                add_t(m1, b1 | (tok << (2 * (c + 1))))

        mrg_s = np.empty(0, np.int32)
        mrg_d0 = np.empty(0, np.int32)
        m2 = (h != 0) & (a != 0)
        if np.any(m2):
            idx2 = all_idx[m2]
            h2, a2, w2, b2 = h[m2], a[m2], words[m2], base[m2]
            s21 = (h2 == 2) & (a2 == 1)
            if np.any(s21):
                add_t(idx2[s21], b2[s21])
            s11 = (h2 == 1) & (a2 == 1)
            if np.any(s11):
                p = find_partner_vec(w2[s11], c + 1, +1, L)
                add_t(idx2[s11], (b2[s11] & ~(np.int64(3) << (2 * p))) | (np.int64(1) << (2 * p)))
            s22 = (h2 == 2) & (a2 == 2)
            if np.any(s22):
                p = find_partner_vec(w2[s22], c, -1, L)
                add_t(idx2[s22], (b2[s22] & ~(np.int64(3) << (2 * p))) | (np.int64(2) << (2 * p)))
            s31 = (h2 == 3) & (a2 == 1)
            if np.any(s31):
                p = find_partner_vec(w2[s31], c + 1, +1, L)
                add_t(idx2[s31], (b2[s31] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
            s23 = (h2 == 2) & (a2 == 3)
            if np.any(s23):
                p = find_partner_vec(w2[s23], c, -1, L)
                add_t(idx2[s23], (b2[s23] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
            if words0 is not None:
                s33 = (h2 == 3) & (a2 == 3)
                if np.any(s33):
                    mrg_s = idx2[s33]
                    mrg_d0 = np.searchsorted(words0, b2[s33]).astype(np.int32)
                    assert np.array_equal(words0[mrg_d0], b2[s33])

        z_src = np.concatenate(srcs) if srcs else np.empty(0, np.int32)
        z_dst = np.concatenate(dsts) if dsts else np.empty(0, np.int32)
        if len(z_dst):
            assert int(np.max(np.bincount(z_dst, minlength=N))) <= 8
            ord_ = np.argsort(z_dst, kind="mergesort")
            z_src, z_dst = z_src[ord_], z_dst[ord_]
        if words0 is not None:
            if len(mrg_d0):
                assert int(np.max(np.bincount(mrg_d0, minlength=len(words0)))) <= 8
                ord_ = np.argsort(mrg_d0, kind="mergesort")
                mrg_s, mrg_d0 = mrg_s[ord_], mrg_d0[ord_]
            ops.append((stay, z_src, z_dst, mrg_s, mrg_d0))
        else:
            ops.append((stay, z_src, z_dst))
    return ops


def precompute_attach_L(rb_words, W_target, w, forbid_star_merge=False, pair_stars_to_v0=False, W0_target=None):
    """Precompute static sorted (src, dst, fan, N_out) arrays for left-port attachment at column 0."""
    L = w + 1
    N_in = len(rb_words)
    all_i = np.arange(N_in, dtype=np.int32)
    ws = rb_words << 2
    a0 = (ws >> 2) & 3
    base0 = ws & ~(np.int64(3) << 2)
    t_srcs, t_dsts, m0_srcs, m0_dsts = [], [], [], []

    def emit(idx_sub, tw_raw):
        if len(tw_raw) == 0:
            return
        if pair_stars_to_v0:
            tw0 = pair_two_stars_to_v0(tw_raw, L)
            d = np.searchsorted(W0_target, tw0).astype(np.int32)
            assert np.array_equal(W0_target[d], tw0)
            m0_srcs.append(idx_sub)
            m0_dsts.append(d)
        else:
            d = np.searchsorted(W_target, tw_raw).astype(np.int32)
            assert np.array_equal(W_target[d], tw_raw)
            t_srcs.append(idx_sub)
            t_dsts.append(d)

    m0 = a0 == 0
    if np.any(m0):
        idx = all_i[m0]
        emit(idx, base0[m0] | np.int64(3))
        if w > 1:
            emit(idx, base0[m0] | (np.int64(3) << 2))
    m1 = a0 == 1
    if np.any(m1):
        idx = all_i[m1]
        pp = find_partner_vec(ws[m1], 1, +1, L)
        tw = (base0[m1] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
        emit(idx, tw)
    m3 = a0 == 3
    if np.any(m3) and not forbid_star_merge:
        idx = all_i[m3]
        d = np.searchsorted(W0_target, base0[m3]).astype(np.int32)
        assert np.array_equal(W0_target[d], base0[m3])
        m0_srcs.append(idx)
        m0_dsts.append(d)

    def pack(srcs, dsts, N_out):
        if not srcs:
            return np.empty(0, np.int32), np.empty(0, np.int32), 0, N_out
        s = np.concatenate(srcs)
        d = np.concatenate(dsts)
        ord_ = np.argsort(d, kind="mergesort")
        s, d = s[ord_], d[ord_]
        fan = int(np.max(np.bincount(d, minlength=N_out), initial=0))
        assert fan <= 16
        return s, d, fan, N_out

    res_t = pack(t_srcs, t_dsts, len(W_target)) if W_target is not None else None
    res_m0 = pack(m0_srcs, m0_dsts, len(W0_target)) if W0_target is not None else None
    return res_t, res_m0


def precompute_attach_R(W_in, w, mode, W_out):
    """Precompute static sorted (src, dst, fan, N_out) arrays for right-port attachment at column w-1."""
    L = w + 1
    N_in = len(W_in)
    all_i = np.arange(N_in, dtype=np.int32)
    hr = (W_in >> (2 * (w - 1))) & 3
    ar = (W_in >> (2 * w)) & 3
    clr = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
    base = W_in & clr

    def pack(srcs, dsts, N_out):
        if not srcs:
            return np.empty(0, np.int32), np.empty(0, np.int32), 0, N_out
        s = np.concatenate(srcs)
        d = np.concatenate(dsts)
        ord_ = np.argsort(d, kind="mergesort")
        s, d = s[ord_], d[ord_]
        fan = int(np.max(np.bincount(d, minlength=N_out), initial=0))
        assert fan <= 16
        return s, d, fan, N_out

    if mode == "v1_to_v2_and_mrg0":
        rb2_w, rb0_w = W_out
        s2, d2, s0, d0 = [], [], [], []
        m = (hr == 0) & (ar == 0)
        if np.any(m):
            tw = base[m] | (np.int64(3) << (2 * (w - 1)))
            d = np.searchsorted(rb2_w, tw).astype(np.int32)
            assert np.array_equal(rb2_w[d], tw)
            s2.append(all_i[m])
            d2.append(d)
        m = (hr == 2) & (ar == 0)
        if np.any(m):
            pp = find_partner_vec(W_in[m], w - 1, -1, L)
            tw = (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
            d = np.searchsorted(rb2_w, tw).astype(np.int32)
            assert np.array_equal(rb2_w[d], tw)
            s2.append(all_i[m])
            d2.append(d)
        m = (hr == 0) & (ar == 2)
        if np.any(m):
            pp = find_partner_vec(W_in[m], w, -1, L)
            tw = (base[m] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp))
            d = np.searchsorted(rb2_w, tw).astype(np.int32)
            assert np.array_equal(rb2_w[d], tw)
            s2.append(all_i[m])
            d2.append(d)
        m = ((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))
        if np.any(m):
            d = np.searchsorted(rb0_w, base[m]).astype(np.int32)
            assert np.array_equal(rb0_w[d], base[m])
            s0.append(all_i[m])
            d0.append(d)
        return pack(s2, d2, len(rb2_w)), pack(s0, d0, len(rb0_w))

    srcs, dsts = [], []

    def emit_pos(idx_sub, sub_b, new_p):
        if len(idx_sub) == 0:
            return
        if mode == "v0_to_v1":
            tw = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
        elif mode == "v1_pair_to_v0":
            tw2 = (sub_b & ~(np.int64(3) << (2 * new_p))) | (np.int64(3) << (2 * new_p))
            tw = pair_two_stars_to_v0(tw2, w)
        elif mode == "v2_pair_r_to_v1":
            tw = pair_right_star_and_pos(sub_b, new_p, w)
        d = np.searchsorted(W_out, tw).astype(np.int32)
        assert np.array_equal(W_out[d], tw)
        srcs.append(idx_sub)
        dsts.append(d)

    m = (hr == 0) & (ar == 0)
    if np.any(m):
        emit_pos(all_i[m], base[m], np.full(int(np.sum(m)), w - 1, dtype=np.int32))
    m = (hr == 2) & (ar == 0)
    if np.any(m):
        emit_pos(all_i[m], base[m], find_partner_vec(W_in[m], w - 1, -1, L))
    m = (hr == 0) & (ar == 2)
    if np.any(m):
        emit_pos(all_i[m], base[m], find_partner_vec(W_in[m], w, -1, L))
    return pack(srcs, dsts, len(W_out))


def apply_packed(vec_f, packed, z_b, up):
    """Higham-rigorous zero-preserving port attachment via precomputed static map."""
    s, d, fan, N_out = packed
    if len(s) == 0:
        return np.zeros(N_out, dtype=np.float64)
    res = np.bincount(d, weights=vec_f[s], minlength=N_out)
    fac = (1.0 + (2.0 * fan + 12.0) * EPS_U) if up else (1.0 - (2.0 * fan + 12.0) * EPS_U)
    if up:
        nz = res > 0.0
        res *= z_b
        res *= fac
        res[nz] += SUBNORM_PAD
        return res
    res *= z_b
    res *= fac
    res -= SUBNORM_PAD
    np.maximum(0.0, res, out=res)
    return res


def bincount_step_inplace(vec, stay, zs, zd, N, z_fac, fac_add, up):
    """Single-allocation in-place column step with exact Higham (2nd ed., Section 3.1, Lemma 3.1) bounds
    (max fan-in <= 8 verified at operator build time; z_fac verified via Fraction)."""
    if len(zs):
        nxt = np.bincount(zd, weights=vec[zs], minlength=N)
        if up:
            nz = nxt > 0.0
            nxt *= z_fac
            if len(stay):
                nxt[stay] += vec[stay]
            nxt *= fac_add
            nxt[nz] += SUBNORM_PAD
        else:
            nxt *= z_fac
            if len(stay):
                nxt[stay] += vec[stay]
            nxt *= fac_add
            nxt -= SUBNORM_PAD
            np.maximum(0.0, nxt, out=nxt)
        return nxt
    nxt = np.zeros(N, dtype=np.float64)
    if len(stay):
        nxt[stay] = vec[stay]
    return nxt


def solve_bw_and_3port_certified(
    w, G, p, q, need_upper, G1, P1, G0, P0, G2, P2_v2, P2_v0, need_A_lo=True, need_A_hi=True
):
    """Compute certified [lo, hi] enclosures for B_w(z) and A_w(a, b) at exact z = p/q."""
    t0 = time.time()
    if w == 1:
        zf = Fraction(p, q)
        bw_ex = zf * (1 + zf) / (1 - zf)
        bl = float(bw_ex)
        while Fraction(bl) > bw_ex:
            bl = float(np.nextafter(bl, 0.0))
        bh = float(bw_ex)
        while Fraction(bh) < bw_ex:
            bh = float(np.nextafter(bh, np.inf))
        A_lo = np.zeros((G, G), dtype=np.float64)
        A_hi = np.zeros((G, G), dtype=np.float64)
        for a in range(1, G + 1):
            za2 = zf ** (a + 2)
            for b in range(1, G + 1):
                val = za2 * (1 + zf - (zf**b)) / (1 - zf)
                fl = float(val)
                while Fraction(fl) > val:
                    fl = float(np.nextafter(fl, 0.0))
                fh = float(val)
                while Fraction(fh) < val:
                    fh = float(np.nextafter(fh, np.inf))
                A_lo[a - 1, b - 1] = fl
                A_hi[a - 1, b - 1] = fh
        return (
            bl,
            (bh if need_upper else None),
            (A_lo if need_A_lo else None),
            (A_hi if (need_upper and need_A_hi) else None),
            time.time() - t0,
        )

    assert G >= 2
    L = w + 1
    z_lo, z_hi = z_interval(p, q)
    z_fac_lo, z_fac_hi = exact_z_facs(p, q)
    fac_add_lo = 1.0 - 6.0 * EPS_U
    fac_add_hi = 1.0 + 6.0 * EPS_U
    M0 = min(60, 20 + 2 * w)
    M1 = min(135, 35 + 6 * w)

    W0 = gen_words(L, 0)
    N0 = len(W0)
    rb0_mask = ((W0 >> (2 * w)) & 3) == 0
    rb0_w = W0[rb0_mask]
    rb0_idx = np.flatnonzero(rb0_mask).astype(np.int32)
    sh0_idx = np.searchsorted(W0, rb0_w << 2).astype(np.int32)
    ops0 = build_col_ops_sorted(W0, w)

    W1 = gen_words(L, 1)
    N1 = len(W1)
    rb1_mask = ((W1 >> (2 * w)) & 3) == 0
    rb1_w = W1[rb1_mask]
    rb1_idx = np.flatnonzero(rb1_mask).astype(np.int32)
    sh1_idx = np.searchsorted(W1, rb1_w << 2).astype(np.int32)
    ops1 = build_col_ops_sorted(W1, w)
    mir1_idx = np.searchsorted(rb1_w, mirror_words(rb1_w, w)).astype(np.int32)

    W2 = gen_words(L, 2) if (need_A_lo or need_A_hi) else None
    N2 = len(W2) if W2 is not None else 0
    if W2 is not None:
        rb2_mask = ((W2 >> (2 * w)) & 3) == 0
        rb2_w = W2[rb2_mask]
        rb2_idx = np.flatnonzero(rb2_mask).astype(np.int32)
        sh2_idx = np.searchsorted(W2, rb2_w << 2).astype(np.int32)
        ops2 = build_col_ops_sorted(W2, w, words0=W0) if (w < 15 or need_upper) else None
    else:
        rb2_w = rb2_idx = sh2_idx = ops2 = None

    m0_arr, p0_arr, cnt0 = compress_occ(rb0_w, w)
    m1_arr, p1_arr, cnt1 = compress_occ(rb1_w, w)

    attL_0_to_1, _ = precompute_attach_L(rb0_w, W1, w)
    if need_A_lo or need_A_hi:
        _, attL_1_pair_0 = precompute_attach_L(
            rb1_w, None, w, forbid_star_merge=True, pair_stars_to_v0=True, W0_target=W0
        )
        attL_1_to_2, attL_1_mrg_0 = precompute_attach_L(
            rb1_w, W2, w, forbid_star_merge=False, pair_stars_to_v0=False, W0_target=W0
        )
        attR_1_pair_0 = precompute_attach_R(W1, w, "v1_pair_to_v0", rb0_w)
        attR_1_to_2, attR_1_mrg_0 = precompute_attach_R(W1, w, "v1_to_v2_and_mrg0", (rb2_w, rb0_w))
        attR_0_to_1 = precompute_attach_R(W0, w, "v0_to_v1", rb1_w)
        attR_2_to_1 = precompute_attach_R(W2, w, "v2_pair_r_to_v1", rb1_w)

    # Free rb2_w right away (no longer needed once static maps exist)
    rb2_w = None

    def apply_col_range(vec, ops, N, c0, c1, z_fac, fac_add, up):
        for c in range(c0, c1):
            stay, zs, zd = ops[c]
            vec = bincount_step_inplace(vec, stay, zs, zd, N, z_fac, fac_add, up)
        return vec

    def apply_row(cur_rb, sh_idx, rb_idx, ops, N, z_fac, fac_add, up):
        vec = np.zeros(N, dtype=np.float64)
        vec[sh_idx] = cur_rb
        vec = apply_col_range(vec, ops, N, 0, len(ops), z_fac, fac_add, up)
        return vec[rb_idx]

    def glue_chunked(A_mat, U_arr, D_arr, m_arr, p_arr, cnt_arr, G_dict, P_dict, k_range, m_len_fn, mm, a_fn):
        CHUNK = 256
        for k in k_range:
            m_len = m_len_fn(k)
            idx_k = np.flatnonzero(cnt_arr == m_len)
            if len(idx_k) == 0:
                continue
            u_masks = np.unique(m_arr[idx_k])
            col_all = np.searchsorted(u_masks, m_arr[idx_k])
            row_all = np.searchsorted(P_dict[k], p_arr[idx_k])
            n_p = len(P_dict[k])
            n_m_tot = len(u_masks)
            Gk = G_dict[k]
            for c0 in range(0, n_m_tot, CHUNK):
                c1 = min(c0 + CHUNK, n_m_tot)
                n_m = c1 - c0
                sel = (col_all >= c0) & (col_all < c1)
                if not np.any(sel):
                    continue
                ix = idx_k[sel]
                rr = row_all[sel]
                cc = col_all[sel] - c0
                U_blk = np.zeros((G, n_p * n_m), dtype=np.float64)
                D_blk = np.zeros((n_p, G * n_m), dtype=np.float64)
                U_blk[:, rr * n_m + cc] = U_arr[:, ix]
                for g in range(G):
                    D_blk[rr, g * n_m + cc] = D_arr[g, ix]
                GD = mm(Gk, D_blk)
                GD_mat = GD.reshape(n_p, G, n_m).transpose(1, 0, 2).reshape(G, n_p * n_m)
                A_mat = a_fn(A_mat, mm(U_blk, GD_mat.T))
        return A_mat

    def run_pass(up, need_A):
        nonlocal ops1, ops2, W2
        z_b = z_hi if up else z_lo
        z_fac = z_fac_hi if up else z_fac_lo
        fac_add = fac_add_hi if up else fac_add_lo
        mm = mm_hi if up else mm_lo
        s_fn = sum_hi if up else sum_lo
        a_fn = add_hi if up else add_lo
        smul = scalar_mul_hi if up else scalar_mul_lo

        # 1. u0 = (I - T_0)^{-1} e_empty
        u0_f = np.zeros(len(rb0_w), dtype=np.float64)
        cur0 = np.zeros(len(rb0_w), dtype=np.float64)
        cur0[0] = 1.0
        for _ in range(M0):
            u0_f = a_fn(u0_f, cur0)
            nxt0 = apply_row(cur0, sh0_idx, rb0_idx, ops0, N0, z_fac, fac_add, up)
            nxt0[0] = 0.0
            cur0 = nxt0
        u0_f = a_fn(u0_f, cur0)
        if up:
            nxt0 = apply_row(cur0, sh0_idx, rb0_idx, ops0, N0, z_fac, fac_add, True)
            nxt0[0] = 0.0
            u0_f = add_exact_geom_tail_hi_f(u0_f, cur0, nxt0, f"V0 w={w}")

        # 2. f1, b1, F1
        v1_L = apply_packed(u0_f, attL_0_to_1, z_b, up)
        v1_L_mid = apply_col_range(v1_L, ops1, N1, 1, w - 1, z_fac, fac_add, up)
        f1_f = apply_col_range(v1_L_mid, ops1, N1, w - 1, w, z_fac, fac_add, up)[rb1_idx]
        b1_f = f1_f[mir1_idx]

        F1_f = np.zeros(len(rb1_w), dtype=np.float64)
        cur1 = f1_f.copy()
        for _ in range(M1):
            F1_f = a_fn(F1_f, cur1)
            cur1 = apply_row(cur1, sh1_idx, rb1_idx, ops1, N1, z_fac, fac_add, up)
        F1_f = a_fn(F1_f, cur1)
        if up:
            nxt1 = apply_row(cur1, sh1_idx, rb1_idx, ops1, N1, z_fac, fac_add, True)
            F1_f = add_exact_geom_tail_hi_f(F1_f, cur1, nxt1, f"V1 w={w}")

        # 3. B_w = B_same + 2 * B_lt
        nz_r = np.flatnonzero(v1_L_mid != 0.0)
        ws_r = W1[nz_r]
        vs_r_f = smul(z_b, v1_L_mid[nz_r])
        hr = (ws_r >> (2 * (w - 1))) & 3
        ar = (ws_r >> (2 * w)) & 3
        clr_r = ~((np.int64(3) << (2 * (w - 1))) | (np.int64(3) << (2 * w)))
        base_r = ws_r & clr_r
        m_mrg = (((hr == 3) & (ar == 0)) | ((hr == 0) & (ar == 3))) & (base_r == 0)
        B_same = s_fn(vs_r_f[m_mrg])

        v2_w_l, v2_v_l = [], []
        m_00 = (hr == 0) & (ar == 0)
        if np.any(m_00):
            v2_w_l.append(base_r[m_00] | (np.int64(3) << (2 * (w - 1))))
            v2_v_l.append(vs_r_f[m_00])
        m_20 = (hr == 2) & (ar == 0)
        if np.any(m_20):
            pp = find_partner_vec(ws_r[m_20], w - 1, -1, L)
            v2_w_l.append((base_r[m_20] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_f[m_20])
        m_02 = (hr == 0) & (ar == 2)
        if np.any(m_02):
            pp = find_partner_vec(ws_r[m_02], w, -1, L)
            v2_w_l.append((base_r[m_02] & ~(np.int64(3) << (2 * pp))) | (np.int64(3) << (2 * pp)))
            v2_v_l.append(vs_r_f[m_02])

        if v2_w_l:
            g2_w = np.concatenate(v2_w_l)
            g2_vf = np.concatenate(v2_v_l)
            m2_a, p2_a, cnt2 = compress_occ(g2_w, w)
            for k in range(w // 2):
                m_len = 2 * k + 2
                i2 = np.flatnonzero(cnt2 == m_len)
                i0 = np.flatnonzero(cnt0 == m_len)
                if len(i2) == 0 or len(i0) == 0:
                    continue
                u_masks = np.unique(m0_arr[i0])
                Y = np.zeros((len(P2_v0[k]), len(u_masks)), dtype=np.float64)
                Y[np.searchsorted(P2_v0[k], p0_arr[i0]), np.searchsorted(u_masks, m0_arr[i0])] = u0_f[i0]
                n_p2 = len(P2_v2[k])
                n_m = len(u_masks)
                flat = np.searchsorted(P2_v2[k], p2_a[i2]) * n_m + np.searchsorted(u_masks, m2_a[i2])
                if up:
                    X_g = bins_upper(flat, weights=g2_vf[i2], minlength=n_p2 * n_m).reshape(n_p2, n_m)
                else:
                    fan = int(np.max(np.bincount(flat), initial=0))
                    a_b = np.bincount(flat, weights=g2_vf[i2], minlength=n_p2 * n_m)
                    X_g = np.maximum(0.0, a_b * (1.0 - (2 * fan + 16) * EPS_U) - MM_PAD).reshape(n_p2, n_m)
                B_same = float(a_fn(B_same, s_fn(mm(G2[k], Y) * X_g)))

        B_lt = 0.0
        for k in range((w + 1) // 2):
            m_len = 2 * k + 1
            i1 = np.flatnonzero(cnt1 == m_len)
            if len(i1) == 0:
                continue
            u_masks = np.unique(m1_arr[i1])
            col = np.searchsorted(u_masks, m1_arr[i1])
            row = np.searchsorted(P1[k], p1_arr[i1])
            X_g = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            Y_g = np.zeros((len(P1[k]), len(u_masks)), dtype=np.float64)
            X_g[row, col] = F1_f[i1]
            Y_g[row, col] = b1_f[i1]
            B_lt = float(a_fn(B_lt, s_fn(mm(G1[k], Y_g) * X_g)))
        Bw = float(a_fn(B_same, 2.0 * B_lt))
        del u0_f, nz_r, ws_r, vs_r_f, base_r, v2_w_l, v2_v_l
        if not need_A:
            return Bw, None

        # 4. A_w Case 1 (y_L <= a - 1)
        v1_tmp = np.zeros(N1, dtype=np.float64)
        v1_tmp[sh1_idx] = F1_f
        v1_tmp = apply_col_range(v1_tmp, ops1, N1, 0, w - 1, z_fac, fac_add, up)
        cur_u0 = a_fn(
            apply_packed(v1_tmp, attR_1_pair_0, z_b, up),
            apply_packed(v1_L_mid, attR_1_pair_0, z_b, up),
        )
        cur_u1 = b1_f.copy()
        U0_bot = np.zeros((G, len(rb0_w)), dtype=np.float64)
        U1_bot = np.zeros((G, len(rb1_w)), dtype=np.float64)
        for a in range(1, G + 1):
            U0_bot[a - 1] = cur_u0
            U1_bot[a - 1] = cur_u1
            if a < G:
                nxt_u0 = apply_row(cur_u0, sh0_idx, rb0_idx, ops0, N0, z_fac, fac_add, up)
                inj_v0 = apply_packed(cur_u1, attL_1_pair_0, z_b, up)
                inj_v0 = apply_col_range(inj_v0, ops0, N0, 1, w, z_fac, fac_add, up)[rb0_idx]
                cur_u0 = a_fn(nxt_u0, inj_v0)
                cur_u1 = apply_row(cur_u1, sh1_idx, rb1_idx, ops1, N1, z_fac, fac_add, up)

        D0_top = np.zeros((G, len(rb0_w)), dtype=np.float64)
        for b in range(1, G + 1):
            v1_t = np.zeros(N1, dtype=np.float64)
            v1_t[sh1_idx] = U1_bot[b - 1]
            v1_t = apply_col_range(v1_t, ops1, N1, 0, w - 1, z_fac, fac_add, up)
            D0_top[b - 1] = apply_packed(v1_t, attR_1_pair_0, z_b, up)

        A_mat = np.zeros((G, G), dtype=np.float64)
        A_mat = glue_chunked(
            A_mat, U0_bot, D0_top, m0_arr, p0_arr, cnt0, G0, P0, range(1, w // 2 + 1), lambda k: 2 * k, mm, a_fn
        )
        del U0_bot, D0_top, v1_t, cur_u0, cur_u1

        if ops2 is None:
            assert not need_upper
            ops1 = None
            gc.collect()
            ops2 = build_col_ops_sorted(W2, w, words0=W0)
            W2 = None
            gc.collect()

        # 5. A_w Case 2 (y_L >= a)
        cur2 = a_fn(
            apply_packed(v1_tmp, attR_1_to_2, z_b, up),
            apply_packed(v1_L_mid, attR_1_to_2, z_b, up),
        )
        cur0_c2 = a_fn(
            apply_packed(v1_tmp, attR_1_mrg_0, z_b, up),
            apply_packed(v1_L_mid, attR_1_mrg_0, z_b, up),
        )
        del v1_tmp, v1_L_mid, v1_L, F1_f, b1_f, f1_f

        D1_top = np.zeros((G, len(rb1_w)), dtype=np.float64)
        for b in range(1, G + 1):
            v2_r = np.zeros(N2, dtype=np.float64)
            v2_r[sh2_idx] = cur2
            v0_r = np.zeros(N0, dtype=np.float64)
            v0_r[sh0_idx] = cur0_c2

            s0, zs0, zd0 = ops0[0]
            n0 = bincount_step_inplace(v0_r, s0, zs0, zd0, N0, z_fac, fac_add, up)
            s2, zs2, zd2, ms, md0 = ops2[0]
            n2 = bincount_step_inplace(v2_r, s2, zs2, zd2, N2, z_fac, fac_add, up)
            if len(ms):
                m_add = np.bincount(md0, weights=v2_r[ms], minlength=N0)
                if up:
                    nz_m = m_add > 0.0
                    m_add *= z_fac
                    n0 += m_add
                    n0 *= fac_add
                    n0[nz_m] += SUBNORM_PAD
                else:
                    m_add *= z_fac
                    n0 += m_add
                    n0 *= fac_add
                    n0 -= SUBNORM_PAD
                    np.maximum(0.0, n0, out=n0)

            v2_inj = apply_packed(U1_bot[b - 1], attL_1_to_2, z_b, up)
            v0_inj = apply_packed(U1_bot[b - 1], attL_1_mrg_0, z_b, up)
            v0_tot = a_fn(n0, v0_inj)
            v2_tot = a_fn(n2, v2_inj)
            for c in range(1, w - 1):
                s0, zs0, zd0 = ops0[c]
                n0 = bincount_step_inplace(v0_tot, s0, zs0, zd0, N0, z_fac, fac_add, up)
                s2, zs2, zd2, ms, md0 = ops2[c]
                n2 = bincount_step_inplace(v2_tot, s2, zs2, zd2, N2, z_fac, fac_add, up)
                if len(ms):
                    m_add = np.bincount(md0, weights=v2_tot[ms], minlength=N0)
                    if up:
                        nz_m = m_add > 0.0
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                        n0[nz_m] += SUBNORM_PAD
                    else:
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                        n0 -= SUBNORM_PAD
                        np.maximum(0.0, n0, out=n0)
                v0_tot, v2_tot = n0, n2
            D1_top[b - 1] = a_fn(
                apply_packed(v0_tot, attR_0_to_1, z_b, up),
                apply_packed(v2_tot, attR_2_to_1, z_b, up),
            )
            if b < G:
                s0, zs0, zd0 = ops0[w - 1]
                n0 = bincount_step_inplace(v0_tot, s0, zs0, zd0, N0, z_fac, fac_add, up)
                s2, zs2, zd2, ms, md0 = ops2[w - 1]
                n2 = bincount_step_inplace(v2_tot, s2, zs2, zd2, N2, z_fac, fac_add, up)
                if len(ms):
                    m_add = np.bincount(md0, weights=v2_tot[ms], minlength=N0)
                    if up:
                        nz_m = m_add > 0.0
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                        n0[nz_m] += SUBNORM_PAD
                    else:
                        m_add *= z_fac
                        n0 += m_add
                        n0 *= fac_add
                        n0 -= SUBNORM_PAD
                        np.maximum(0.0, n0, out=n0)
                cur2 = n2[rb2_idx]
                cur0_c2 = n0[rb0_idx]

        if w >= 15 and not need_upper:
            ops2 = None
        del v2_r, v0_r, v2_tot, v0_tot, v2_inj, v0_inj, n0, n2, cur2, cur0_c2
        A_mat = glue_chunked(
            A_mat, U1_bot, D1_top, m1_arr, p1_arr, cnt1, G1, P1, range((w + 1) // 2), lambda k: 2 * k + 1, mm, a_fn
        )
        return Bw, A_mat

    B_lo, A_lo = run_pass(False, need_A_lo)
    B_hi, A_hi = run_pass(True, need_A_hi) if need_upper else (None, None)
    return B_lo, B_hi, A_lo, A_hi, time.time() - t0


# ==============================================================================
# PART 2: MOTZKIN-WORD COLUMN-BY-COLUMN B^(u)_{33} ENGINE (u = 1..9)
# ==============================================================================


def color_layers(src, dst):
    """Partition edges (src, dst) into minimal disjoint-destination layers."""
    if len(dst) == 0:
        return [], 0
    order = np.argsort(dst, kind="mergesort")
    d_s = dst[order]
    s_s = src[order]
    n = len(d_s)
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = d_s[1:] != d_s[:-1]
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, n))
    max_fan = int(counts.max())
    group_start = np.repeat(starts, counts)
    rank = np.arange(n, dtype=np.int32) - group_start
    layers = []
    for r in range(max_fan):
        m = rank == r
        layers.append((s_s[m].astype(np.int32), d_s[m].astype(np.int32)))
    return layers, max_fan


class SparseOp:
    """Disjoint-destination layered sparse transition operator (weight-1 stay + weight-z step)."""

    def __init__(self, N_in, N_out, stay_src=None, stay_dst=None, z_src=None, z_dst=None):
        self.N_in = N_in
        self.N_out = N_out
        if stay_src is None:
            stay_src = np.empty(0, dtype=np.int32)
            stay_dst = np.empty(0, dtype=np.int32)
        if z_src is None:
            z_src = np.empty(0, dtype=np.int32)
            z_dst = np.empty(0, dtype=np.int32)
        self.stay_fwd, self.stay_fwd_fan = color_layers(stay_src, stay_dst)
        self.stay_bwd, self.stay_bwd_fan = color_layers(stay_dst, stay_src)
        self.z_fwd, self.z_fwd_fan = color_layers(z_src, z_dst)
        self.z_bwd, self.z_bwd_fan = color_layers(z_dst, z_src)


def apply_op_rig(op, x, z_b, up, trans=False):
    """Exact per-column Higham outward-rounded application of SparseOp on axis 0 of x >= 0."""
    z_layers = op.z_bwd if trans else op.z_fwd
    s_layers = op.stay_bwd if trans else op.stay_fwd
    n_out = op.N_in if trans else op.N_out
    shape = (n_out,) + x.shape[1:]
    out = np.zeros(shape, dtype=np.float64)
    k_z = len(z_layers)
    k_s = len(s_layers)
    has_tmp = False
    if k_z:
        tmp = np.zeros(shape, dtype=np.float64)
        for s, d in z_layers:
            tmp[d] += x[s]
        out += z_b * tmp
        has_tmp = True
    for s, d in s_layers:
        out[d] += x[s]
    k_tot = k_z + k_s
    if up:
        fac = 1.0 + (2 * k_tot + 8) * EPS_U
        out *= fac
        if has_tmp:
            out += np.where(tmp > 0.0, SUBNORM_PAD, 0.0)
    else:
        fac = 1.0 - (2 * k_tot + 8) * EPS_U
        out *= fac
        if has_tmp:
            out = np.maximum(0.0, out - SUBNORM_PAD)
    return out


class FastB33Engine:
    """Vectorized Motzkin-word column-by-column B^(u)_{33} engine.
    Row-boundary states have length u + 2 (slot 0 = left_wire, 1..u = interior, u+1 = right_wire);
    interior sweep states have length u + 3 (slot 0 = left_wire, 1..u+1 = interior+h, u+2 = right_wire).
    Exterior ray occupations (lo, ro) are invariant across columns 0..u-1."""

    def __init__(self, u):
        self.u = u
        L_rb = u + 2
        L_in = u + 3

        self.rb_words = {}
        self.in_words = {}
        for n_open in (0, 1, 2):
            w_rb = gen_words(L_rb, n_open)
            l_rb = ((w_rb & 3) != 0).astype(np.int32)
            r_rb = (((w_rb >> (2 * (L_rb - 1))) & 3) != 0).astype(np.int32)
            for lo in (0, 1):
                for ro in (0, 1):
                    self.rb_words[n_open, lo, ro] = w_rb[(l_rb == lo) & (r_rb == ro)]

            w_in = gen_words(L_in, n_open)
            l_in = ((w_in & 3) != 0).astype(np.int32)
            r_in = (((w_in >> (2 * (L_in - 1))) & 3) != 0).astype(np.int32)
            for lo in (0, 1):
                for ro in (0, 1):
                    self.in_words[n_open, lo, ro] = w_in[(l_in == lo) & (r_in == ro)]

        self.col_ops = {}
        self.col_mrg_ops = {}
        for lo in (0, 1):
            for ro in (0, 1):
                w0 = self.in_words[0, lo, ro]
                for n_open in (0, 1, 2):
                    words = self.in_words[n_open, lo, ro]
                    N = len(words)
                    all_idx = np.arange(N, dtype=np.int32)
                    for c in range(u):
                        hp, ap = c + 1, c + 2
                        h = (words >> (2 * hp)) & 3
                        a = (words >> (2 * ap)) & 3
                        clr = ~((np.int64(3) << (2 * hp)) | (np.int64(3) << (2 * ap)))
                        base = words & clr

                        rt_modes = (None,) if c < u - 1 else (0, 1)
                        for rt_mode in rt_modes:
                            allow_rt0 = (rt_mode is None) or (rt_mode == 0)
                            allow_rt1 = (rt_mode is None) or (rt_mode == 1)
                            stay_s = np.empty(0, dtype=np.int32)
                            stay_d = np.empty(0, dtype=np.int32)
                            srcs, dsts = [], []
                            mrg_s = np.empty(0, dtype=np.int32)
                            mrg_d = np.empty(0, dtype=np.int32)

                            def add_t(mask_or_idx, tw, srcs=srcs, dsts=dsts, words=words, all_idx=all_idx):
                                if len(tw) == 0:
                                    return
                                s = all_idx[mask_or_idx] if mask_or_idx.dtype == bool else mask_or_idx
                                d = np.searchsorted(words, tw).astype(np.int32)
                                assert np.array_equal(words[d], tw)
                                srcs.append(s)
                                dsts.append(d)

                            m0 = (h == 0) & (a == 0)
                            if allow_rt0 and np.any(m0):
                                stay_s = all_idx[m0]
                                stay_d = stay_s
                            if allow_rt1 and np.any(m0):
                                add_t(m0, base[m0] | (np.int64(1) << (2 * hp)) | (np.int64(2) << (2 * ap)))

                            m1 = (h != 0) ^ (a != 0)
                            if np.any(m1):
                                tok = np.where(h[m1] != 0, h[m1], a[m1])
                                b1 = base[m1]
                                if allow_rt0:
                                    add_t(m1, b1 | (tok << (2 * hp)))
                                if allow_rt1:
                                    add_t(m1, b1 | (tok << (2 * ap)))

                            m2 = (h != 0) & (a != 0)
                            if allow_rt0 and np.any(m2):
                                idx2 = all_idx[m2]
                                h2, a2, w2, b2 = h[m2], a[m2], words[m2], base[m2]
                                s21 = (h2 == 2) & (a2 == 1)
                                if np.any(s21):
                                    add_t(idx2[s21], b2[s21])
                                s11 = (h2 == 1) & (a2 == 1)
                                if np.any(s11):
                                    p = find_partner_vec(w2[s11], ap, +1, L_in)
                                    add_t(idx2[s11], (b2[s11] & ~(np.int64(3) << (2 * p))) | (np.int64(1) << (2 * p)))
                                s22 = (h2 == 2) & (a2 == 2)
                                if np.any(s22):
                                    p = find_partner_vec(w2[s22], hp, -1, L_in)
                                    add_t(idx2[s22], (b2[s22] & ~(np.int64(3) << (2 * p))) | (np.int64(2) << (2 * p)))
                                s31 = (h2 == 3) & (a2 == 1)
                                if np.any(s31):
                                    p = find_partner_vec(w2[s31], ap, +1, L_in)
                                    add_t(idx2[s31], (b2[s31] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
                                s23 = (h2 == 2) & (a2 == 3)
                                if np.any(s23):
                                    p = find_partner_vec(w2[s23], hp, -1, L_in)
                                    add_t(idx2[s23], (b2[s23] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p)))
                                if n_open == 2:
                                    s33 = (h2 == 3) & (a2 == 3)
                                    if np.any(s33):
                                        mrg_s = idx2[s33]
                                        mrg_d = np.searchsorted(w0, b2[s33]).astype(np.int32)
                                        assert np.array_equal(w0[mrg_d], b2[s33])

                            z_src = np.concatenate(srcs) if srcs else np.empty(0, dtype=np.int32)
                            z_dst = np.concatenate(dsts) if dsts else np.empty(0, dtype=np.int32)
                            self.col_ops[n_open, lo, ro, c, rt_mode] = SparseOp(N, N, stay_s, stay_d, z_src, z_dst)
                            if n_open == 2:
                                self.col_mrg_ops[lo, ro, c, rt_mode] = SparseOp(N, len(w0), None, None, mrg_s, mrg_d)

        self.left_ops = {}
        for lo in (0, 1):
            for ro in (0, 1):
                for n_open in (0, 1, 2):
                    w_rb = self.rb_words[n_open, lo, ro]
                    N_rb = len(w_rb)
                    idx_rb = np.arange(N_rb, dtype=np.int32)
                    s0 = w_rb & 3
                    upper = (w_rb & ~np.int64(3)) << 2
                    base_in = upper | s0

                    w_dst = self.in_words[n_open, lo, ro]
                    d = np.searchsorted(w_dst, base_in).astype(np.int32)
                    assert np.array_equal(w_dst[d], base_in)
                    self.left_ops[n_open, lo, ro, "none"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

                    if lo == 0:
                        tw = upper | np.int64(1) | (np.int64(2) << 2)
                        w_dst = self.in_words[n_open, 1, ro]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.left_ops[n_open, 0, ro, "on"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

                    if lo == 1:
                        tw = upper | (s0 << 2)
                        w_dst = self.in_words[n_open, 0, ro]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.left_ops[n_open, 1, ro, "off"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

                    if lo == 0 and n_open in (0, 1):
                        tw = upper | (np.int64(3) << 2)
                        w_dst = self.in_words[n_open + 1, 0, ro]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.left_ops[n_open, 0, ro, "openL"] = SparseOp(N_rb, len(w_dst), idx_rb, d)

        self.right_ops = {}
        self.right_mrg_ops = {}
        hp_r = u + 1
        rp_r = u + 2
        low_mask = (np.int64(1) << (2 * hp_r)) - 1
        for lo in (0, 1):
            for ro in (0, 1):
                for n_open in (0, 1, 2):
                    w_in = self.in_words[n_open, lo, ro]
                    N_in = len(w_in)
                    idx_in = np.arange(N_in, dtype=np.int32)
                    h_out = (w_in >> (2 * hp_r)) & 3
                    r_ray = (w_in >> (2 * rp_r)) & 3
                    low_bits = w_in & low_mask

                    m = h_out == 0
                    tw = low_bits[m] | (r_ray[m] << (2 * hp_r))
                    w_dst = self.rb_words[n_open, lo, ro]
                    d = np.searchsorted(w_dst, tw).astype(np.int32)
                    assert np.array_equal(w_dst[d], tw)
                    self.right_ops[n_open, lo, ro, "none"] = SparseOp(N_in, len(w_dst), idx_in[m], d)

                    if ro == 0:
                        m = h_out != 0
                        tw = low_bits[m] | (h_out[m] << (2 * hp_r))
                        w_dst = self.rb_words[n_open, lo, 1]
                        d = np.searchsorted(w_dst, tw).astype(np.int32)
                        assert np.array_equal(w_dst[d], tw)
                        self.right_ops[n_open, lo, 0, "on"] = SparseOp(N_in, len(w_dst), idx_in[m], d)

                    if ro == 1:
                        w_dst = self.rb_words[n_open, lo, 0]
                        srcs, dsts = [], []
                        m22 = (h_out == 2) & (r_ray == 2)
                        if np.any(m22):
                            p = find_partner_vec(w_in[m22], hp_r, -1, L_in)
                            tw = (low_bits[m22] & ~(np.int64(3) << (2 * p))) | (np.int64(2) << (2 * p))
                            d = np.searchsorted(w_dst, tw).astype(np.int32)
                            assert np.array_equal(w_dst[d], tw)
                            srcs.append(idx_in[m22])
                            dsts.append(d)
                        m23 = (h_out == 2) & (r_ray == 3)
                        if np.any(m23):
                            p = find_partner_vec(w_in[m23], hp_r, -1, L_in)
                            tw = (low_bits[m23] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p))
                            d = np.searchsorted(w_dst, tw).astype(np.int32)
                            assert np.array_equal(w_dst[d], tw)
                            srcs.append(idx_in[m23])
                            dsts.append(d)
                        assert not np.any((h_out == 3) & (r_ray == 2))
                        s_all = np.concatenate(srcs) if srcs else np.empty(0, dtype=np.int32)
                        d_all = np.concatenate(dsts) if dsts else np.empty(0, dtype=np.int32)
                        self.right_ops[n_open, lo, 1, "off"] = SparseOp(N_in, len(w_dst), s_all, d_all)
                        if n_open == 2:
                            m33 = (h_out == 3) & (r_ray == 3)
                            w_dst0 = self.rb_words[0, lo, 0]
                            if np.any(m33):
                                tw = low_bits[m33]
                                d0 = np.searchsorted(w_dst0, tw).astype(np.int32)
                                assert np.array_equal(w_dst0[d0], tw)
                                self.right_mrg_ops[2, lo, 1, "off"] = SparseOp(N_in, len(w_dst0), idx_in[m33], d0)
                            else:
                                self.right_mrg_ops[2, lo, 1, "off"] = SparseOp(N_in, len(w_dst0))

                    if ro == 0 and n_open in (0, 1):
                        w_dst = self.rb_words[n_open + 1, lo, 0]
                        m2 = h_out == 2
                        if np.any(m2):
                            p = find_partner_vec(w_in[m2], hp_r, -1, L_in)
                            tw = (low_bits[m2] & ~(np.int64(3) << (2 * p))) | (np.int64(3) << (2 * p))
                            d = np.searchsorted(w_dst, tw).astype(np.int32)
                            assert np.array_equal(w_dst[d], tw)
                            self.right_ops[n_open, lo, 0, "openR"] = SparseOp(N_in, len(w_dst), idx_in[m2], d)
                        else:
                            self.right_ops[n_open, lo, 0, "openR"] = SparseOp(N_in, len(w_dst))
                        if n_open == 1:
                            w_dst0 = self.rb_words[0, lo, 0]
                            m3 = h_out == 3
                            if np.any(m3):
                                tw = low_bits[m3]
                                d0 = np.searchsorted(w_dst0, tw).astype(np.int32)
                                assert np.array_equal(w_dst0[d0], tw)
                                self.right_mrg_ops[1, lo, 0, "openR"] = SparseOp(N_in, len(w_dst0), idx_in[m3], d0)
                            else:
                                self.right_mrg_ops[1, lo, 0, "openR"] = SparseOp(N_in, len(w_dst0))

    def sector_size(self, label):
        lo, ro, hL, hR = label
        if hL and hR:
            return len(self.rb_words[0, lo, ro]) + len(self.rb_words[2, lo, ro])
        if hL or hR:
            return len(self.rb_words[1, lo, ro])
        return len(self.rb_words[0, lo, ro])


def apply_row_rig(eng, x, lab_in, lab_out, l_op, r_op, z_b, up, transpose=False, suppress_empty=False):
    """Per-column rigorous outward-rounded row transfer on axis 0 of x >= 0."""
    lo_in, ro_in, hL_in, hR_in = lab_in
    lo_out, ro_out, hL_out, hR_out = lab_out
    u = eng.u
    rt_mode = 0 if r_op == "none" else 1
    add = add_hi if up else add_lo
    sub = sub_hi if up else sub_lo

    if not transpose:
        lo_mid = lo_out
        if not hL_in and not hR_in:
            if l_op == "openL":
                v1 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, "openL"], x, z_b, up, False)
                v0, v2 = None, None
            else:
                v0 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], x, z_b, up, False)
                v1, v2 = None, None
        elif hL_in and not hR_in:
            v1 = apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], x, z_b, up, False)
            v0, v2 = None, None
        elif not hL_in and hR_in:
            if l_op == "openL":
                v2 = apply_op_rig(eng.left_ops[1, lo_in, ro_in, "openL"], x, z_b, up, False)
                v0 = np.zeros((len(eng.in_words[0, lo_mid, ro_in]),) + x.shape[1:], dtype=np.float64)
                v1 = None
            else:
                v1 = apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], x, z_b, up, False)
                v0, v2 = None, None
        else:
            n0_in = len(eng.rb_words[0, lo_in, ro_in])
            x0, x2 = x[:n0_in], x[n0_in:]
            v0 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], x0, z_b, up, False)
            v2 = apply_op_rig(eng.left_ops[2, lo_in, ro_in, l_op], x2, z_b, up, False)
            v1 = None

        for c in range(u):
            rm = None if c < u - 1 else rt_mode
            if v0 is not None:
                v0 = apply_op_rig(eng.col_ops[0, lo_mid, ro_in, c, rm], v0, z_b, up, False)
            if v1 is not None:
                v1 = apply_op_rig(eng.col_ops[1, lo_mid, ro_in, c, rm], v1, z_b, up, False)
            if v2 is not None:
                vm = apply_op_rig(eng.col_mrg_ops[lo_mid, ro_in, c, rm], v2, z_b, up, False)
                v0 = add(v0, vm)
                v2 = apply_op_rig(eng.col_ops[2, lo_mid, ro_in, c, rm], v2, z_b, up, False)

        if not hL_out and not hR_out:
            out = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], v0, z_b, up, False)
            if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
                out[0] = sub(out[0], x[0])
            return out
        if hL_out and not hR_out:
            return apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], v1, z_b, up, False)
        if not hL_out and hR_out:
            if r_op == "openR":
                return apply_op_rig(eng.right_ops[0, lo_mid, ro_in, "openR"], v0, z_b, up, False)
            return apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], v1, z_b, up, False)
        if r_op == "openR":
            o0 = apply_op_rig(eng.right_mrg_ops[1, lo_mid, ro_in, "openR"], v1, z_b, up, False)
            o2 = apply_op_rig(eng.right_ops[1, lo_mid, ro_in, "openR"], v1, z_b, up, False)
        else:
            o0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], v0, z_b, up, False)
            if r_op == "off":
                o0 = add(o0, apply_op_rig(eng.right_mrg_ops[2, lo_mid, ro_in, "off"], v2, z_b, up, False))
            o2 = apply_op_rig(eng.right_ops[2, lo_mid, ro_in, r_op], v2, z_b, up, False)
            if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
                o0[0] = sub(o0[0], x[0])
        return np.concatenate([o0, o2], axis=0)

    y = x
    lo_mid = lo_out
    v0, v1, v2 = None, None, None
    if not hL_out and not hR_out:
        v0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], y, z_b, up, True)
    elif hL_out and not hR_out:
        v1 = apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], y, z_b, up, True)
    elif not hL_out and hR_out:
        if r_op == "openR":
            v0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, "openR"], y, z_b, up, True)
        else:
            v1 = apply_op_rig(eng.right_ops[1, lo_mid, ro_in, r_op], y, z_b, up, True)
    else:
        n0_out = len(eng.rb_words[0, lo_out, ro_out])
        y0, y2 = y[:n0_out], y[n0_out:]
        if r_op == "openR":
            v1 = add(
                apply_op_rig(eng.right_mrg_ops[1, lo_mid, ro_in, "openR"], y0, z_b, up, True),
                apply_op_rig(eng.right_ops[1, lo_mid, ro_in, "openR"], y2, z_b, up, True),
            )
        else:
            v0 = apply_op_rig(eng.right_ops[0, lo_mid, ro_in, r_op], y0, z_b, up, True)
            v2 = apply_op_rig(eng.right_ops[2, lo_mid, ro_in, r_op], y2, z_b, up, True)
            if r_op == "off":
                v2 = add(v2, apply_op_rig(eng.right_mrg_ops[2, lo_mid, ro_in, "off"], y0, z_b, up, True))

    for c in range(u - 1, -1, -1):
        rm = None if c < u - 1 else rt_mode
        if v2 is not None:
            v2_new = apply_op_rig(eng.col_ops[2, lo_mid, ro_in, c, rm], v2, z_b, up, True)
            v2 = add(v2_new, apply_op_rig(eng.col_mrg_ops[lo_mid, ro_in, c, rm], v0, z_b, up, True))
        if v0 is not None:
            v0 = apply_op_rig(eng.col_ops[0, lo_mid, ro_in, c, rm], v0, z_b, up, True)
        if v1 is not None:
            v1 = apply_op_rig(eng.col_ops[1, lo_mid, ro_in, c, rm], v1, z_b, up, True)

    if not hL_in and not hR_in:
        if l_op == "openL":
            out = apply_op_rig(eng.left_ops[0, lo_in, ro_in, "openL"], v1, z_b, up, True)
        else:
            out = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], v0, z_b, up, True)
        if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
            out[0] = sub(out[0], y[0])
        return out
    if hL_in and not hR_in:
        return apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], v1, z_b, up, True)
    if not hL_in and hR_in:
        if l_op == "openL":
            return apply_op_rig(eng.left_ops[1, lo_in, ro_in, "openL"], v2, z_b, up, True)
        return apply_op_rig(eng.left_ops[1, lo_in, ro_in, l_op], v1, z_b, up, True)
    o0 = apply_op_rig(eng.left_ops[0, lo_in, ro_in, l_op], v0, z_b, up, True)
    o2 = apply_op_rig(eng.left_ops[2, lo_in, ro_in, l_op], v2, z_b, up, True)
    if suppress_empty and lo_in == 0 and ro_in == 0 and lo_out == 0 and ro_out == 0 and l_op == "none" and r_op == "none":
        o0[0] = sub(o0[0], y[0])
    return np.concatenate([o0, o2], axis=0)


def geom_1d_rig(eng, lab, v0, n_iters, z_b, up, trans=False, suppress_empty=False):
    """Rigorous lower/upper bound on (I - T)^{-1} v0 for 1D sparse T.
    For up=True, constructs strictly positive Neumann witness y >= 1 and certifies
    m = sub_lo(y, T_hi(y)) > 0, giving (I - T)^{-1} cur <= max(cur / m) * y."""
    add = add_hi if up else add_lo
    s = np.zeros_like(v0)
    cur = v0.copy()
    for _ in range(n_iters):
        s = add(s, cur)
        cur = apply_row_rig(eng, cur, lab, lab, "none", "none", z_b, up, transpose=trans, suppress_empty=suppress_empty)
    s = add(s, cur)
    if up:
        y = np.ones_like(v0)
        yk = np.ones_like(v0)
        for _ in range(60):
            yk = apply_row_rig(eng, yk, lab, lab, "none", "none", z_b, False, transpose=trans, suppress_empty=suppress_empty)
            y = y + yk
        Ty_hi = apply_row_rig(eng, y, lab, lab, "none", "none", z_b, True, transpose=trans, suppress_empty=suppress_empty)
        margin = sub_lo(y, Ty_hi)
        assert np.all(margin > 0.0), f"Neumann witness failed: min_margin={float(margin.min())}"
        alpha = float(np.max(np.nextafter(cur / margin, np.inf)))
        s = add_hi(s, scalar_mul_hi(alpha, y))
    return s


def sparse_op_to_out2(op):
    """Convert SparseOp (out-degree <= 2 per state) to (d0, dw0, d1, dw1)."""
    N = op.N_in
    d0 = np.full(N, -1, dtype=np.int32)
    dw0 = np.zeros(N, dtype=np.uint8)
    d1 = np.full(N, -1, dtype=np.int32)
    dw1 = np.zeros(N, dtype=np.uint8)

    def add_bwd(bwd_layers, dw_val):
        for d, s in bwd_layers:
            free0 = d0[s] == -1
            if np.any(free0):
                s0 = s[free0]
                d0[s0] = d[free0]
                dw0[s0] = dw_val
            used0 = ~free0
            if np.any(used0):
                s1 = s[used0]
                assert np.all(d1[s1] == -1)
                d1[s1] = d[used0]
                dw1[s1] = dw_val

    add_bwd(op.stay_bwd, 0)
    add_bwd(op.z_bwd, 1)
    return d0, dw0, d1, dw1


def build_block_u8(eng, n_open, lo_in, ro_in, lo_out, ro_out, l_op, r_op):
    """Build exact uint8 exponent matrix M_u8 (0 = empty, e+1 = z^e) for a pure n_open block.
    Asserts count_nonzero(M_u8) == len(src) to prove every entry is a single monomial z^e."""
    u = eng.u
    N_in = len(eng.rb_words[n_open, lo_in, ro_in])
    N_out = len(eng.rb_words[n_open, lo_out, ro_out])
    lo_mid = lo_out
    rt_mode = 0 if r_op == "none" else 1

    ld0, _, ld1, _ = sparse_op_to_out2(eng.left_ops[n_open, lo_in, ro_in, l_op])
    assert np.all(ld1 == -1)
    m = ld0 >= 0
    src = np.flatnonzero(m).astype(np.int32)
    cur = ld0[m]
    wt = np.zeros(len(src), dtype=np.uint8)

    for c in range(u):
        rm = None if c < u - 1 else rt_mode
        d0, dw0, d1, dw1 = sparse_op_to_out2(eng.col_ops[n_open, lo_mid, ro_in, c, rm])
        cd0 = d0[cur]
        m0 = cd0 >= 0
        cd1 = d1[cur]
        m1 = cd1 >= 0
        if np.any(m1):
            src = np.concatenate([src[m0], src[m1]])
            wt = np.concatenate([wt[m0] + dw0[cur[m0]], wt[m1] + dw1[cur[m1]]])
            cur = np.concatenate([cd0[m0], cd1[m1]])
        else:
            src = src[m0]
            wt = wt[m0] + dw0[cur[m0]]
            cur = cd0[m0]

    rd0, _, rd1, _ = sparse_op_to_out2(eng.right_ops[n_open, lo_mid, ro_in, r_op])
    assert np.all(rd1 == -1)
    rd = rd0[cur]
    mr = rd >= 0
    src = src[mr]
    dst = rd[mr]
    wt = wt[mr]

    M_u8 = np.zeros((N_out, N_in), dtype=np.uint8)
    M_u8[dst, src] = wt + 1
    assert int(np.count_nonzero(M_u8)) == len(src), "Duplicate row-transition path detected!"
    return M_u8


class TriangularB33Strip:
    """Triangularly-decoupled pure-BLAS B^(u)_{33} strip operator.
    - All 1D ops use per-column Higham-rigorous apply_row_rig + Neumann-witness geom_1d_rig.
    - All 9 active 2D blocks use verified single-monomial uint8 tables expanded via exact
      outward-rounded lut_lo / lut_hi and Higham-certified mm_lo / mm_hi."""

    def __init__(self, eng, kind, G, lut_lo, lut_hi, z_lo, z_hi, cache_f64=True):
        self.eng = eng
        self.kind = kind
        self.G = G
        self.lut_lo = lut_lo
        self.lut_hi = lut_hi
        self.z_lo = z_lo
        self.z_hi = z_hi
        self.cache_f64 = cache_f64
        self.left = ["on", "off", "openL"]
        self.right = ["openR", "on", "off"] if kind == "TT" else ["on", "off", "openR"]

        def label(i, j):
            return (int(i == 1), int(j == (2 if kind == "TT" else 1)), i == 3, j >= (1 if kind == "TT" else 3))

        self.label = label
        self.sizes = {(i, j): eng.sector_size(label(i, j)) for i in range(4) for j in range(4)}
        self.u8_blocks = {}
        self.f64_cache = {False: {}, True: {}}
        n_open = 1 if kind == "TT" else 0
        keys_2d = [
            (1, 1, 0, 0), (2, 1, 0, 0), (1, 1, 1, 0),
            (1, 2, 0, 0), (2, 2, 0, 0), (1, 2, 1, 0),
            (1, 1, 0, 1), (2, 1, 0, 1), (1, 1, 1, 1),
        ]
        built = {}
        for i, j, a, b in keys_2d:
            li = label(i, j)
            lo = label(i + a, j + b)
            key = (n_open, li[0], li[1], lo[0], lo[1], self.left[i] if a else "none", self.right[j] if b else "none")
            if key not in built:
                built[key] = build_block_u8(eng, *key)
            self.u8_blocks[i, j, a, b] = built[key]
        self._boundary = {}

    def _get_f64(self, key, up):
        cache = self.f64_cache[up]
        if key in cache:
            return cache[key]
        M = (self.lut_hi if up else self.lut_lo)[self.u8_blocks[key]]
        if self.cache_f64 and M.size <= 16_000_000:
            cache[key] = M
        return M

    def _op_1d(self, i, j, a, b, x, z_b, up, trans=False):
        return apply_row_rig(
            self.eng,
            x,
            self.label(i, j),
            self.label(i + a, j + b),
            self.left[i] if a else "none",
            self.right[j] if b else "none",
            z_b,
            up,
            transpose=trans,
        )

    def _op_2d_sparse(self, i, j, a, b, X_rows, z_b, up, trans=False):
        res = apply_row_rig(
            self.eng,
            np.ascontiguousarray(X_rows.T),
            self.label(i, j),
            self.label(i + a, j + b),
            self.left[i] if a else "none",
            self.right[j] if b else "none",
            z_b,
            up,
            transpose=trans,
        )
        return np.ascontiguousarray(res.T)

    def _get_boundary(self, up):
        if up in self._boundary:
            return self._boundary[up]
        G = self.G
        z_b = self.z_hi if up else self.z_lo
        e0 = np.zeros(self.sizes[0, 0], dtype=np.float64)
        e0[0] = 1.0
        e3 = np.zeros(self.sizes[3, 3], dtype=np.float64)
        e3[0] = 1.0
        start = geom_1d_rig(self.eng, self.label(0, 0), e0, 80, z_b, up, trans=False, suppress_empty=True)
        finish = geom_1d_rig(self.eng, self.label(3, 3), e3, 80, z_b, up, trans=True, suppress_empty=True)
        from_left = np.zeros((G, self.sizes[1, 0]), dtype=np.float64)
        from_right = np.zeros((G, self.sizes[2, 3]), dtype=np.float64)
        from_left[0] = self._op_1d(0, 0, 1, 0, start, z_b, up, trans=False)
        from_right[0] = self._op_1d(2, 3, 1, 0, finish, z_b, up, trans=True)
        for k in range(1, G):
            from_left[k] = self._op_1d(1, 0, 0, 0, from_left[k - 1], z_b, up, trans=False)
            from_right[k] = self._op_1d(2, 3, 0, 0, from_right[k - 1], z_b, up, trans=True)
        low = self._op_2d_sparse(1, 0, 1, 0, from_left, z_b, up, trans=False)
        high = self._op_2d_sparse(1, 3, 1, 0, from_right, z_b, up, trans=True)
        self._boundary[up] = (start, finish, from_left, from_right, low, high)
        return self._boundary[up]

    def apply(self, X, up=False):
        G = self.G
        mm = mm_hi if up else mm_lo
        add = add_hi if up else add_lo
        z_b = self.z_hi if up else self.z_lo
        start, finish, from_left, from_right, low, high = self._get_boundary(up)

        L = mm(X.T, low)
        H = mm(X, high)
        for k in range(G - 2, -1, -1):
            L[k] = add(L[k], self._op_1d(2, 0, 0, 0, L[k + 1], z_b, up, trans=False))
            H[k] = add(H[k], self._op_1d(1, 3, 0, 0, H[k + 1], z_b, up, trans=True))

        post = geom_1d_rig(
            self.eng, self.label(3, 0), self._op_1d(2, 0, 1, 0, L[0], z_b, up, trans=False), 100, z_b, up, trans=False
        )
        pre = geom_1d_rig(
            self.eng, self.label(0, 3), self._op_1d(0, 3, 1, 0, H[0], z_b, up, trans=True), 100, z_b, up, trans=True
        )

        # Initial boundary steps (j=0 -> j=1 forward, j=3 -> j=2 backward)
        a_v0 = self._op_1d(0, 0, 0, 1, start, z_b, up, trans=False)
        d_v0 = np.empty((G, self.sizes[1, 1]), dtype=np.float64)
        d_v0[0] = self._op_1d(0, 0, 1, 1, start, z_b, up, trans=False)
        d_v0[1:] = self._op_2d_sparse(1, 0, 0, 1, from_left[:-1], z_b, up, trans=False)
        e_v0 = mm(X.T, self._op_2d_sparse(1, 0, 1, 1, from_left, z_b, up, trans=False))
        e_v0[:-1] = add(e_v0[:-1], self._op_2d_sparse(2, 0, 0, 1, L[1:], z_b, up, trans=False))
        f_v0 = add(
            self._op_1d(3, 0, 0, 1, post, z_b, up, trans=False),
            self._op_1d(2, 0, 1, 1, L[0], z_b, up, trans=False),
        )

        a_w0 = add(
            self._op_1d(0, 2, 0, 1, pre, z_b, up, trans=True),
            self._op_1d(0, 2, 1, 1, H[0], z_b, up, trans=True),
        )
        d_w0 = self._op_2d_sparse(1, 2, 1, 1, mm(X, from_right), z_b, up, trans=True)
        d_w0[:-1] = add(d_w0[:-1], self._op_2d_sparse(1, 2, 0, 1, H[1:], z_b, up, trans=True))
        e_w0 = np.empty((G, self.sizes[2, 2]), dtype=np.float64)
        e_w0[0] = self._op_1d(2, 2, 1, 1, finish, z_b, up, trans=True)
        e_w0[1:] = self._op_2d_sparse(2, 2, 0, 1, from_right[:-1], z_b, up, trans=True)
        f_w0 = self._op_1d(3, 2, 0, 1, finish, z_b, up, trans=True)

        # Stage 1: Forward sweep (j=1) -> save a_fwd, d_fwd and emit U_a, U_t, U_u
        M1100 = self._get_f64((1, 1, 0, 0), up)
        M1110 = self._get_f64((1, 1, 1, 0), up)
        M2100 = self._get_f64((2, 1, 0, 0), up)
        M1111 = self._get_f64((1, 1, 1, 1), up)
        M2101 = self._get_f64((2, 1, 0, 1), up)
        a_fwd = np.empty((G, self.sizes[0, 1]), dtype=np.float64)
        d_fwd = np.empty((G, G, self.sizes[1, 1]), dtype=np.float64)
        U_a = np.empty((G, self.sizes[0, 2]), dtype=np.float64)
        U_t = np.empty((G, G, self.sizes[2, 2]), dtype=np.float64)
        U_u = np.empty((G, self.sizes[3, 2]), dtype=np.float64)
        a_cur, d_cur, e_cur, f_cur = a_v0, d_v0, e_v0, f_v0
        for k1 in range(G):
            a_fwd[k1] = a_cur
            d_fwd[k1] = d_cur
            U_a[k1] = self._op_1d(0, 1, 0, 1, a_cur, z_b, up, trans=False)
            t = mm(X.T, mm(d_cur, M1111.T))
            t[:-1] = add(t[:-1], mm(e_cur[1:], M2101.T))
            U_t[k1] = t
            U_u[k1] = add(
                self._op_1d(3, 1, 0, 1, f_cur, z_b, up, trans=False),
                self._op_1d(2, 1, 1, 1, e_cur[0], z_b, up, trans=False),
            )
            if k1 + 1 < G:
                a_nxt = self._op_1d(0, 1, 0, 0, a_cur, z_b, up, trans=False)
                d_nxt = np.empty((G, self.sizes[1, 1]), dtype=np.float64)
                d_nxt[0] = self._op_1d(0, 1, 1, 0, a_cur, z_b, up, trans=False)
                d_nxt[1:] = mm(d_cur[:-1], M1100.T)
                e_nxt = mm(X.T, mm(d_cur, M1110.T))
                e_nxt[:-1] = add(e_nxt[:-1], mm(e_cur[1:], M2100.T))
                f_nxt = add(
                    self._op_1d(3, 1, 0, 0, f_cur, z_b, up, trans=False),
                    self._op_1d(2, 1, 1, 0, e_cur[0], z_b, up, trans=False),
                )
                a_cur, d_cur, e_cur, f_cur = a_nxt, d_nxt, e_nxt, f_nxt
        del M1100, M1110, M2100, M1111, M2101, a_cur, d_cur, e_cur, f_cur

        # Stage 2: Backward (e_V, f_V) -> accumulate U_t @ e_V.T + U_u @ f_V.T
        M2200 = self._get_f64((2, 2, 0, 0), up)
        e_V = np.empty((G, G, self.sizes[2, 2]), dtype=np.float64)
        f_V = np.empty((G, self.sizes[3, 2]), dtype=np.float64)
        e_cur, f_cur = e_w0, f_w0
        for k2 in range(G):
            e_V[k2] = e_cur
            f_V[k2] = f_cur
            if k2 + 1 < G:
                e_nxt = np.empty((G, self.sizes[2, 2]), dtype=np.float64)
                e_nxt[0] = self._op_1d(2, 2, 1, 0, f_cur, z_b, up, trans=True)
                e_nxt[1:] = mm(e_cur[:-1], M2200)
                f_nxt = self._op_1d(3, 2, 0, 0, f_cur, z_b, up, trans=True)
                e_cur, f_cur = e_nxt, f_nxt
        del M2200, e_cur, f_cur

        out = add(mm(U_t.reshape(G, -1), e_V.reshape(G, -1).T), mm(U_u, f_V.T))
        del U_t, U_u, f_V

        # Stage 3: Backward d_V, a_V (overwrite S_rhs in-place with d_V)
        M1210 = self._get_f64((1, 2, 1, 0), up)
        d_V = np.empty((G, G, self.sizes[1, 2]), dtype=np.float64)
        for k2 in range(G - 1):
            d_V[k2 + 1] = mm(mm(X, e_V[k2]), M1210)
        del M1210, e_V

        M1200 = self._get_f64((1, 2, 0, 0), up)
        a_V = np.empty((G, self.sizes[0, 2]), dtype=np.float64)
        d_V[0] = d_w0
        a_cur = a_w0
        for k2 in range(G):
            a_V[k2] = a_cur
            if k2 + 1 < G:
                a_cur = add(
                    self._op_1d(0, 2, 0, 0, a_cur, z_b, up, trans=True),
                    self._op_1d(0, 2, 1, 0, d_V[k2, 0], z_b, up, trans=True),
                )
                d_V[k2 + 1, :-1] = add(d_V[k2 + 1, :-1], mm(d_V[k2, 1:], M1200))
        del M1200, a_cur

        out = add(out, mm(U_a, a_V.T))
        del U_a, a_V

        # Stage 4: Blocked U_s @ d_V.T from saved (a_fwd, d_fwd)
        M1101 = self._get_f64((1, 1, 0, 1), up)
        d_V_2d = d_V.reshape(G, -1)
        blk_rows = 16
        U_s_blk = np.empty((blk_rows, G * self.sizes[1, 2]), dtype=np.float64)
        k1 = 0
        while k1 < G:
            b_cnt = min(blk_rows, G - k1)
            for bi in range(b_cnt):
                s = U_s_blk[bi].reshape(G, self.sizes[1, 2])
                s[0] = self._op_1d(0, 1, 1, 1, a_fwd[k1 + bi], z_b, up, trans=False)
                s[1:] = mm(d_fwd[k1 + bi, :-1], M1101.T)
            out[k1 : k1 + b_cnt] = add(out[k1 : k1 + b_cnt], mm(U_s_blk[:b_cnt], d_V_2d.T))
            k1 += b_cnt
        del M1101, d_V, d_V_2d, U_s_blk, a_fwd, d_fwd
        return out


def certify_tail(A_lo, A_hi, P_lo, P_hi, S_small_lo, X):
    """Return certified exact Fraction lower bound on total irreducible bridge mass."""
    assert G_MAX == 80 and W_MAX == 15 and K_MAX == 9 and C_CUT == 6 and H_CUT == 15
    assert X.shape == (G_MAX, G_MAX) and np.isfinite(X).all() and np.min(X) > 0 and X.max() < 1
    t0 = time.monotonic()
    z_lo, z_hi = z_interval(P_NUM, Q_DEN)
    zero = np.zeros_like(X)

    def apply_J_pair(tt, tb, u, x, up):
        assert np.min(x) >= 0 and np.isfinite(x).all()
        if not x.any():
            return zero
        value = (add_hi if up else add_lo)(tt.apply(x, up=up), tb.apply(x, up=up).T)
        if up:
            ps, aa, dot, times, plus, minus = P_lo, A_lo, dot_prod_lo, scalar_mul_lo, add_lo, sub_hi
        else:
            ps, aa, dot, times, plus, minus = P_hi, A_hi, dot_prod_hi, scalar_mul_hi, add_hi, sub_lo
        bad = zero
        for k in range(1, u):
            bad = plus(bad, times(2.0 * dot(ps[k].T, x), aa[u - k]))
        result = minus(value, bad)
        assert np.isfinite(result).all() and np.min(result) >= 0
        return result

    # Precompute nonnegative U[1..K] for H = 15 tail T = sum_{w >= 16} P_w
    U = {}
    v = X
    for u in range(1, K_MAX + 1):
        v = add_lo(v, P_lo[H_CUT + 1 - u])
        U[u] = v

    # Compute the ONLY two u = K_MAX = 9 calls first, then immediately free u = 9 to minimize RAM!
    lut9_lo, lut9_hi = exact_z_pows(P_NUM, Q_DEN, K_MAX + 2)
    eng9 = FastB33Engine(K_MAX)
    tt9 = TriangularB33Strip(eng9, "TT", G_MAX, lut9_lo, lut9_hi, z_lo, z_hi, cache_f64=False)
    tb9 = TriangularB33Strip(eng9, "TB", G_MAX, lut9_lo, lut9_hi, z_lo, z_hi, cache_f64=False)
    j9_rh0_hi = apply_J_pair(tt9, tb9, K_MAX, P_hi[C_CUT], True)
    j9_U9_lo = apply_J_pair(tt9, tb9, K_MAX, U[K_MAX], False)
    del tt9, tb9, eng9
    gc.collect()
    log(f"  completed u={K_MAX} (2 calls) in {time.monotonic() - t0:.2f}s, peak RSS {peak_rss_str()}")

    # Build u = 1..K_MAX-1 engines (total < 180 MB)
    t_b = time.monotonic()
    strips = {}
    for u in range(1, K_MAX):
        lut_lo, lut_hi = exact_z_pows(P_NUM, Q_DEN, u + 2)
        eng = FastB33Engine(u)
        strips[u] = (
            TriangularB33Strip(eng, "TT", G_MAX, lut_lo, lut_hi, z_lo, z_hi, cache_f64=True),
            TriangularB33Strip(eng, "TB", G_MAX, lut_lo, lut_hi, z_lo, z_hi, cache_f64=True),
        )
    log(f"  built B33 engines u=1..{K_MAX - 1} in {time.monotonic() - t_b:.2f}s")

    def J(u, x, up):
        tt, tb = strips[u]
        return apply_J_pair(tt, tb, u, x, up)

    def signed_J(u, x, up):
        pos = J(u, np.maximum(0.0, x), up)
        if np.min(x) >= 0.0:
            return pos
        neg = J(u, np.maximum(0.0, -x), not up)
        return np.nextafter(pos - neg, np.inf if up else -np.inf)

    # First selected 3-port cut in [C_CUT .. W_MAX] = [6 .. 15]
    rl = []
    rh = []
    for j in range(K_MAX + 1):
        lo = P_lo[C_CUT + j]
        hi = P_hi[C_CUT + j] if j < K_MAX else None
        for i in range(j):
            u_step = j - i
            if u_step == K_MAX:
                assert j == K_MAX and i == 0
                lo = sub_lo(lo, j9_rh0_hi)
            else:
                lo = sub_lo(lo, J(u_step, rh[i], True))
                if j < K_MAX:
                    hi = sub_hi(hi, J(u_step, rl[i], False))
        rl.append(lo)
        if j < K_MAX:
            assert np.all(lo <= hi)
            rh.append(hi)
    log(f"  first-cut lower mass at width {W_MAX} = {rl[K_MAX].sum():.10f}, elapsed {time.monotonic() - t0:.2f}s")

    # Descending triangular sweep for y <= b + F(X) = sum_{u=1}^9 F_u(U[u])
    dl = {}
    dh = {}
    y = j9_U9_lo.copy()
    dl[K_MAX] = dh[K_MAX] = U[K_MAX]
    for j in range(K_MAX - 1, 0, -1):
        lo = hi = U[j]
        for k in range(j + 1, K_MAX + 1):
            lo = np.nextafter(lo - signed_J(k - j, dh[k], True), -np.inf)
            hi = np.nextafter(hi - signed_J(k - j, dl[k], False), np.inf)
        assert np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi)
        dl[j] = lo
        dh[j] = hi
        y = np.nextafter(y + signed_J(j, lo, False), -np.inf)
    assert np.isfinite(y).all()

    # Independent strictly positive lower bound b_0 = F_1(P_lo[15]) <= b
    source = J(1, P_lo[H_CUT], False)
    assert np.isfinite(source).all() and np.min(source) > 0.0
    scale = Fraction(1)
    for idx in np.flatnonzero(y <= X):
        a, c, b = map(Fraction, (X.flat[idx], y.flat[idx], source.flat[idx]))
        if b <= 0:
            raise ArithmeticError("missing strict comparison source")
        scale = min(scale, b / (b + a - c))
    scale *= Fraction((1 << 32) - 1, 1 << 32)
    assert 0 < scale < 1
    for a, c, b in zip(X.flat, y.flat, source.flat):
        assert (1 - scale) * Fraction(b) + scale * Fraction(c) > scale * Fraction(a)
    log(f"  checked all {G_MAX**2} strict rational subsolution inequalities")
    log(f"  minimum relative excess {float(np.min(y / X) - 1):.12g}, certified scale {float(scale):.12g}")

    # Disjoint join at first selected cut in [6..15] for complete bridges of width >= 16
    def pair(a, b):
        return 2 * Fraction(dot_prod_lo(a, b.T))

    base = S_small_lo
    tail = Fraction(0)
    for j, r in enumerate(rl):
        for i in range(W_MAX + 1 - C_CUT - j, H_CUT + 1):
            base += pair(r, P_lo[i])
        tail += pair(r, X)
    result = base + scale * tail
    log(f"  short part {float(base):.12g}, long part {float(scale * tail):.12g}, total Part 2 {time.monotonic() - t0:.2f}s")
    log(f"  mass floor in units of 1e-12 = {result * 10**12 // 1}")
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to retain all verification assertions")
    assert np.finfo(np.float64).eps == 2 * EPS_U and np.nextafter(0.0, 1.0) > 0
    t_start = time.time()
    log(
        f"=== Square-Lattice SAW Certified Lower Bound: z = {P_NUM}/{Q_DEN} "
        f"(mu_lo = {Q_DEN / P_NUM:.6f}), W={W_MAX}, K={K_MAX}, C={C_CUT}, H={H_CUT}, G={G_MAX} ==="
    )

    G1, P1, G0, P0, G2, P2_v2, P2_v0 = build_all_gluing_matrices(W_MAX // 2)
    log(f"[Init] Built exact Catalan gluing matrices ({time.time() - t_start:.2f}s)")

    B_lo, B_hi = {}, {}
    A_lo, A_hi = {}, {}
    I_lo_f, I_hi_f = {}, {}
    P_lo, P_hi = {}, {}

    for w in range(1, W_MAX + 1):
        need_hi = w < W_MAX
        bl, bh, al, ah, dt = solve_bw_and_3port_certified(
            w, G_MAX, P_NUM, Q_DEN, need_hi, G1, P1, G0, P0, G2, P2_v2, P2_v0, need_A_lo=True, need_A_hi=need_hi
        )
        B_lo[w] = Fraction(bl)
        if need_hi:
            B_hi[w] = Fraction(bh)
            assert B_lo[w] <= B_hi[w], f"Inverted B enclosure at w={w}"
        A_lo[w] = al
        if need_hi:
            A_hi[w] = ah
            assert np.all(al <= ah), f"Inverted A enclosure at w={w}"

        if need_hi:
            il = B_lo[w] - sum(I_hi_f[k] * B_hi[w - k] for k in range(1, w))
            if il < 0:
                il = Fraction(0, 1)
            ih = B_hi[w] - sum(I_lo_f[k] * B_lo[w - k] for k in range(1, w))
            assert il <= ih
            I_lo_f[w] = il
            I_hi_f[w] = ih

        sub_hi_mat = np.zeros((G_MAX, G_MAX), dtype=np.float64)
        for k in range(1, w):
            ih_f = float(I_hi_f[k])
            while Fraction(ih_f) < I_hi_f[k]:
                ih_f = float(np.nextafter(ih_f, np.inf))
            sub_hi_mat = add_hi(sub_hi_mat, scalar_mul_hi(ih_f, A_hi[w - k]))
        P_lo[w] = sub_lo(A_lo[w], sub_hi_mat)

        if need_hi:
            sub_lo_mat = np.zeros((G_MAX, G_MAX), dtype=np.float64)
            for k in range(1, w):
                il_f = float(I_lo_f[k])
                while Fraction(il_f) > I_lo_f[k]:
                    il_f = float(np.nextafter(il_f, 0.0))
                sub_lo_mat = add_lo(sub_lo_mat, scalar_mul_lo(il_f, A_lo[w - k]))
            P_hi[w] = sub_hi(A_hi[w], sub_lo_mat)
            assert np.all(P_lo[w] <= P_hi[w])

        gap_b = float(B_hi[w] - B_lo[w]) if need_hi else 0.0
        log(f"  [w={w:2d}] ({dt:6.2f}s) B_lo={float(B_lo[w]):.9f} (gap={gap_b:.2e}), sum(P_lo)={np.sum(P_lo[w]):.6f}")
        gc.collect()

    del G1, P1, G0, P0, G2, P2_v2, P2_v0
    gc.collect()

    # Exact closed-form cross-check on I_1 and I_2, plus exact Fraction q-multiplier sum S_small
    z = Fraction(P_NUM, Q_DEN)
    width_one = z * (1 + z) / (1 - z)
    assert I_lo_f[1] <= width_one <= I_hi_f[1]
    edge = z * (1 + z) / (1 - z) ** 2 - z**2 / ((1 - z**2) * (1 - z))
    width_two = 2 * z**4 * edge**2 / (1 - (z**2 / (1 - z)) ** 2)
    assert I_lo_f[2] <= width_two <= I_hi_f[2]

    q_mult = [Fraction(1, 1)]
    for k in range(1, W_MAX):
        qk = Fraction(1, 1) - sum(B_hi[j] * q_mult[k - j] for j in range(1, k + 1))
        if qk <= 0:
            raise ValueError(f"Non-positive multiplier q_{k} = {float(qk)}")
        q_mult.append(qk)
    S_small_lo = sum(q_mult[W_MAX - s] * B_lo[s] for s in range(1, W_MAX + 1))
    log(f"  small mass through width {W_MAX} = {float(S_small_lo):.10f} (peak RSS {peak_rss_str()})")

    assert len(WITNESS) == G_MAX**2 and min(WITNESS) > 0 and max(WITNESS) < (1 << 52)
    trial = np.array(WITNESS, dtype=np.float64).reshape(G_MAX, G_MAX) / float(1 << 52)
    total = certify_tail(A_lo, A_hi, P_lo, P_hi, S_small_lo, trial)
    if total <= 1:
        raise ArithmeticError(f"irreducible mass test failed: total = {float(total):.12f}")
    log(f"Finished in {time.time() - t_start:.2f}s, peak RSS {peak_rss_str()}")
    print(json.dumps({"interval": [str(Fraction(Q_DEN, P_NUM)), UPPER_STR]}))


# Trial weights for T = sum_{w >= 16} P_w in row-major order at scale 2**52.
# Generated offline via Anderson acceleration; every coordinate is certified directly above.
# fmt: off
WITNESS = (
    8567777975391, 11361575005695, 12941833498037, 13976658458560, 14717939608430, 15280583638665, 15725518099057, 16088638551629,
    16392687038621, 16652854098772, 16879707836592, 17080840501888, 17261844699013, 17426917757087, 17579250739469, 17721288313949,
    17854908752892, 17981553032194, 18102320475933, 18218041683374, 18329335485059, 18436654262036, 18540320483408, 18640556400242,
    18737508258581, 18831266028414, 18921879408372, 19009370708017, 19093745100466, 19174998659052, 19253124531353, 19328117555492,
    19399977583001, 19468711737410, 19534335806753, 19596874940543, 19656363797060, 19712846264655, 19766374861101, 19817009897503,
    19864818477899, 19909873392183, 19952251948245, 19992034779068, 20029304651846, 20064145298743, 20096640282639, 20126871905892,
    20154920165695, 20180861755815, 20204769111262, 20226709489602, 20246744079991, 20264927128390, 20281305064672, 20295915614019,
    20308786871020, 20319936309556, 20329369694524, 20337079851748, 20343045239068, 20347228242942, 20349573098525, 20350003293619,
    20348418262387, 20344689094370, 20338652863190, 20330104991969, 20318788773968, 20304380675718, 20286469210977, 20264523678518,
    20237846242459, 20205495165078, 20166154664884, 20117898027656, 20057719851145, 19980537626376, 19876937822255, 19727971497039,
    5674012886664, 8094617609011, 9671012705621, 10799963082919, 11659429966392, 12342653186511, 12903834281650, 13376835399033,
    13783981993634, 14140635718690, 14457740945578, 14743318818764, 15003382037392, 15242516469529, 15464264178128, 15671384355202,
    15866037024941, 16049916516092, 16224351318981, 16390380756368, 16548815140402, 16700283771474, 16845273689915, 16984161181331,
    17117237457666, 17244729563614, 17366817314073, 17483646904361, 17595341720618, 17702010794379, 17803755281083, 17900673290449,
    17992863352832, 18080426767637, 18163469046118, 18242100630704, 18316437045880, 18386598611380, 18452709826803, 18514898517552,
    18573294815131, 18628030030028, 18679235462675, 18727041186903, 18771574830945, 18812960373015, 18851316961771, 18886757766234,
    18919388854906, 18949308099690, 18976604096460, 19001355090729, 19023627893344, 19043476767393, 19060942263022, 19076049971281,
    19088809160800, 19099211251268, 19107228064320, 19112809773998, 19115882453425, 19116345078586, 19114065799623, 19108877217793,
    19100570301219, 19088886416948, 19073506720911, 19054037780167, 19029991712976, 19000758157538, 18965563706901, 18923411444012,
    18872987492915, 18812509770281, 18739468015037, 18650142062426, 18538632597616, 18394766643957, 18199378105642, 17913542948911,
    4359340634162, 6502612990338, 8013351923753, 9157115961250, 10065158877527, 10811517822552, 11441575398707, 11984826499618,
    12461332651778, 12885256469155, 13266909647009, 13613993440071, 13932378971739, 14226615151599, 14500270115750, 14756168013845,
    14996558265097, 15223240103102, 15437656718621, 15640968132258, 15834108725803, 16017833354032, 16192754689756, 16359373646472,
    16518104204017, 16669293625812, 16813238834036, 16950199558411, 17080408768308, 17204080819637, 17321417687054, 17432613602173,
    17537858375915, 17637339645763, 17731244255331, 17819758943627, 17903070494360, 17981365471338, 18054829644371, 18123647190889,
    18187999741614, 18248065323932, 18304017243914, 18356022937023, 18404242808278, 18448829074779, 18489924616854, 18527661838458,
    18562161532578, 18593531743161, 18621866611022, 18647245187310, 18669730193749, 18689366703899, 18706180713426, 18720177559223,
    18731340136348, 18739626846981, 18744969195406, 18747268915179, 18746394475998, 18742176763831, 18734403651477, 18722813067467,
    18707084012051, 18686824732631, 18661556911483, 18630694157144, 18593512188545, 18549106606176, 18496331579393, 18433708170718,
    18359282198202, 18270393248695, 18163275345157, 18032312108835, 17868534735785, 17656408293628, 17366749696323, 16963895838320,
    3618419513401, 5548088858844, 6981572302964, 8111332668142, 9037315523719, 9818332442901, 10491716914361, 11082456843434,
    11607982569228, 12080872800473, 12510465986453, 12903860151749, 13266555482250, 13602880675481, 13916284456057, 14209540789892,
    14484897504829, 14744186894428, 14988910128680, 15220303115867, 15439388835067, 15647019493812, 15843910802210, 16030669972188,
    16207818609715, 16375811380279, 16535051137157, 16685901071916, 16828694354183, 16963741658710, 17091336923214, 17211761635205,
    17325287906762, 17432180561428, 17532698426011, 17627094991663, 17715618582921, 17798512150300, 17876012781375, 17948351007041,
    18015749963599, 18078424457406, 18136579966785, 18190411605680, 18240103064751, 18285825538296, 18327736639055, 18365979297651,
    18400680638678, 18431950821137, 18459881826709, 18484546174864, 18505995538647, 18524259228649, 18539342504456, 18551224661971,
    18559856830313, 18565159391918, 18567018912044, 18565284426070, 18559762880634, 18550213451527, 18536340358016, 18517783645430,
    18494107192549, 18464782880133, 18429169369293, 18386483176279, 18335758506584, 18275790290359, 18205051408913, 18121568922211,
    18022732282736, 17904981982586, 17763272354798, 17590076075467, 17373412653689, 17092760628936, 16719008645341, 16214392330831,
    3141638274686, 4907346579087, 6269808201614, 7376900673631, 8307083194804, 9107653421332, 9809356531995, 10433231712991,
    10994257185114, 11503446844684, 11969121128696, 12397709002166, 12794271535116, 13162854313659, 13506731565194, 13828580057565,
    14130606394730, 14414642663726, 14682220053179, 14934626719628, 15172954055451, 15398134154473, 15610970398880, 15812162528705,
    16002327190891, 16182014726990, 16351722800254, 16511907354417, 16662991318810, 16805371415668, 16939423378331, 17065505849188,
    17183963191195, 17295127415306, 17399319397520, 17496849533144, 17588017952204, 17673114398555, 17752417856201, 17826195989440,
    17894704448711, 17958186081185, 18016870074132, 18070971049737, 18120688122045, 18166203919971, 18207683574574, 18245273663743,
    18279101102965, 18309271966475, 18335870218625, 18358956330259, 18378565748769, 18394707182718, 18407360651622, 18416475237646,
    18421966457236, 18423713145138, 18421553708294, 18415281559113, 18404639471213, 18389312508257, 18368919046097, 18342999221992,
    18310999873320, 18272254624771, 18225957169134, 18171124829395, 18106547960130, 18030718239884, 17941724669251, 17837098589309,
    17713574860518, 17566707519607, 17390216634286, 17174811636470, 16905961035231, 16562737828811, 16114422379012, 15521958041500,
    2812355303106, 4452608819575, 5754930731699, 6838391816165, 7766481868543, 8577948758447, 9298372732354, 9945547282641,
    10532348658263, 11068398095329, 11561078806556, 12016184215645, 12438345387820, 12831321494272, 13198202868063, 13541556907690,
    13863535763249, 14165957881081, 14450371223800, 14718103291884, 14970301354338, 15207965191696, 15431973943284, 15643108191748,
    15842068120954, 16029488389450, 16205950232865, 16371991219988, 16528113023398, 16674787516483, 16812461468714, 16941560076636,
    17062489537350, 17175638843285, 17281380951414, 17380073456563, 17472058876987, 17557664641125, 17637202847086, 17710969851238,
    17779245728869, 17842293638405, 17900359110743, 17953669276873, 18002432039806, 18046835190769, 18087045464365, 18123207522785,
    18155442854760, 18183848570587, 18208496069756, 18229429552031, 18246664335700, 18260184937357, 18269942855108, 18275853980202,
    18277795539227, 18275602437814, 18269062834339, 18257912713887, 18241829152563, 18220421850801, 18193222357696, 18159670184966,
    18119094684729, 18070691084365, 18013488342610, 17946305361676, 17867690305281, 17775834894959, 17668450797912, 17542587035551,
    17394352508945, 17218479601871, 17007611262419, 16751092208979, 16434048507083, 16034720454537, 15521371684170, 14854322952930,
    2575686883431, 4119609327141, 5372431057507, 6433855960603, 7356800423362, 8173693619078, 8906141601561, 9569350074941,
    10174466547868, 10729935668705, 11242330244721, 11716882948873, 12157838536086, 12568694409695, 12952369698818, 13311327430275,
    13647665225162, 13963184386955, 14259443781487, 14537802712165, 14799455587583, 15045460274438, 15276761446749, 15494209867841,
    15698578300066, 15890574580250, 16070852294714, 16240019416073, 16398645211975, 16547265695496, 16686387853357, 16816492858700,
    16938038448576, 17051460621693, 17157174789307, 17255576491159, 17347041769286, 17431927275217, 17510570170670, 17583287868260,
    17650377646843, 17712116165923, 17768758894782, 17820539464554, 17867668945159, 17910335043592, 17948701215337, 17982905676331,
    18013060298663, 18039249368751, 18061528181516, 18079921437749, 18094421403603, 18104985780192, 18111535216556, 18113950379298,
    18112068465201, 18105679006457, 18094518768350, 18078265471270, 18056529975743, 18028846440142, 17994659780234, 17953309503360,
    17904008619707, 17845815787527, 17777598029835, 17697980108760, 17605274708778, 17497384559480, 17371662866090, 17224710809599,
    17052078692860, 16847818667996, 16603809719283, 16309175510848, 15948686416043, 15500128573145, 14931257573674, 14202346996737,
    2400894988644, 3870082636669, 5082253728658, 6123696374418, 7039760078078, 7858199991597, 8597590874923, 9271110120692,
    9888517919433, 10457295563683, 10983341020569, 11471413362365, 11925427168030, 12348653811093, 12743863203709, 13113426498867,
    13459392598777, 13783546673968, 14087456007212, 14372506646270, 14639933179701, 14890843199581, 15126237533793, 15347027022350,
    15554046414698, 15748065837319, 15929800196640, 16099916824325, 16259041629665, 16407763990434, 16546640585462, 16676198347148,
    16796936689078, 16909329142524, 17013824515616, 17110847670478, 17200799996757, 17284059644665, 17360981567038, 17431897407936,
    17497115264864, 17556919342739, 17611569510064, 17661300761269, 17706322583630, 17746818222393, 17782943833417, 17814827508584,
    17842568155095, 17866234205068, 17885862126349, 17901454698244, 17912979006579, 17920364099866, 17923498231413, 17922225589296,
    17916342385112, 17905592130617, 17889659874778, 17868165097014, 17840652847697, 17806582583019, 17765313941181, 17716088424912,
    17658005551863, 17589991447654, 17510756991483, 17418741339862, 17312034751918, 17188271867813, 17044482704889, 16876883680732,
    16680586328154, 16449200835551, 16174481016944, 15845438047732, 15446732411290, 14956019076411, 14340986279642, 13562345781598,
    2268786779894, 3679008863717, 4857314529285, 5880476293091, 6788364496061, 7605268137819, 8347461475452, 9026550231458,
    9651200057361, 10228120497338, 10762661970728, 11259195235201, 11721361843172, 12152244994982, 12554489727674, 12930390012969,
    13281953724258, 13610952441065, 13918960585718, 14207386826931, 14477499691842, 14730448693827, 14967281878907, 15188960436120,
    15396370853415, 15590334995563, 15771618411536, 15940937131476, 16098963178551, 16246328993328, 16383630944584, 16511432079068,
    16630264242835, 16740629688079, 16843002261913, 16937828257325, 17025526991679, 17106491164718, 17181087036110, 17249654452082,
    17312506741598, 17369930494774, 17422185229552, 17469502947005, 17512087570842, 17550114262372, 17583728598309, 17613045594929,
    17638148557933, 17659087732538, 17675878722277, 17688500637073, 17696893920690, 17700957793467, 17700547227175, 17695469343126,
    17685479090088, 17670274012133, 17649487854224, 17622682669315, 17589338977146, 17548843370097, 17500472748663, 17443374073282,
    17376538103468, 17298765005070, 17208618867744, 17104366997397, 16983898261457, 16844612827222, 16683273865015, 16495812037723,
    16277079963444, 16020629287166, 15718218465807, 15358915099228, 14927472612562, 14401690387720, 13749562887222, 12932638010370,
    2166574980033, 3529161257086, 4678494003419, 5684465443337, 6582939066510, 7395627637115, 8137066504455, 8817654709787,
    9445205910809, 10025821779530, 10564417129176, 11065051210865, 11531145057595, 11965629055589, 12371046408654, 12749627966194,
    13103347999263, 13433966981757, 13743065261496, 14032070143715, 14302278046978, 14554872843807, 14790941151041, 15011485115361,
    15217433100709, 15409648595949, 15588937603422, 15756054729504, 15911708169168, 16056563753170, 16191248206231, 16316351746181,
    16432430136695, 16540006289984, 16639571500483, 16731586376385, 16816481522869, 16894658019184, 16966487721338, 17032313413064,
    17092448819865, 17147178494224, 17196757574347, 17241411413901, 17281335076014, 17316692681006, 17347616593705, 17374206432516,
    17396527878196, 17414611255264, 17428449852373, 17437997939415, 17443168427496, 17443830102310, 17439804340475, 17430861190238,
    17416714660412, 17397017011355, 17371351775164, 17339225143455, 17300055242356, 17253158654978, 17197733336422, 17132836774409,
    17057357851242, 16969980325331, 16869135141555, 16752937906240, 16619106967094, 16464857146966, 16286765753071, 16080613862774,
    15841240240362, 15562256670039, 15235548785639, 14850373678079, 14391745411260, 13837837507846, 13157259279056, 12312710347589,
    2085375220195, 3408288942545, 4531947970174, 5521187342564, 6408916168790, 7214929649589, 7952453971982, 8630969379119,
    9257633984034, 9838077335679, 10376873085333, 10877834701945, 11344208069585, 11778801461270, 12184076221191, 12562212111023,
    12915155904932, 13244658623348, 13552304841604, 13839536291884, 14107671210298, 14357920396755, 14591400649878, 14809146047235,
    15012117420489, 15201210298603, 15377261542532, 15541054860855, 15693325370697, 15834763348084, 15966017294328, 16087696428868,
    16200372703913, 16304582421928, 16400827523571, 16489576601327, 16571265682692, 16646298816613, 16715048487891, 16777855876370,
    16835030971005, 16886852543128, 16933567978301, 16975392961963, 17012511010368, 17045072834940, 17073195524800, 17096961528634,
    17116417412805, 17131572367297, 17142396424098, 17148818343304, 17150723109677, 17147948965569, 17140283883547, 17127461352129,
    17109155308346, 17084973998588, 17054452480461, 17017043388145, 16972105465375, 16918889214983, 16856518810958, 16783969155255,
    16700036625279, 16603301647849, 16492080789454, 16364365715892, 16217746554508, 16049318845604, 15855577973151, 15632320408146,
    15374470543685, 15075792560697, 14728391329255, 14321818824488, 13841485252698, 13266124540427, 12565208474798, 11702828977662,
    2018831777218, 3307485672187, 4407487216187, 5379896313958, 6255427333658, 7052446782293, 7783199157253, 8456470445707,
    9078919483663, 9655813398195, 10191461904860, 10689486839224, 11152996417294, 11584702071358, 11986999510722, 12362026866336,
    12711707778041, 13037784329659, 13341842942237, 13625335223546, 13889595075262, 14135852921098, 14365247643808, 14578836646480,
    14777604345325, 14962469332861, 15134290405964, 15293871622959, 15441966531583, 15579281691635, 15706479600517, 15824181115560,
    15932967453657, 16033381836109, 16125930834822, 16211085465120, 16289282060559, 16360922956293, 16426376999772, 16485979900781,
    16540034427066, 16588810446829, 16632544815202, 16671441098163, 16705669124142, 16735364350506, 16760627028944, 16781521150267,
    16798073144797, 16810270308960, 16818058921342, 16821342001556, 16819976652011, 16813770904884, 16802479973109, 16785801773155,
    16763371546900, 16734755357330, 16699442164952, 16656834104808, 16606234473284, 16546832794652, 16477686165578, 16397695872079,
    16305578050747, 16199826970767, 16078669467985, 15940009450529, 15781362776611, 15599785875542, 15391808020692, 15153321623127,
    14879407724401, 14564049385301, 14199640186204, 13776108538155, 13279366881591, 12688855704329, 11975101300487, 11103762313696,
    1962305752326, 3220184196876, 4297543554888, 5252577882518, 6114357431564, 6900182508851, 7621563848897, 8286766235046,
    8902071398009, 9472470725259, 10002071427706, 10494346877230, 10952297402239, 11378557443318, 11775469487721, 12145136842096,
    12489462575090, 12810179185044, 13108871869680, 13386997239515, 13645898670640, 13886819087223, 14110911709777, 14319249145938,
    14512831100574, 14692590918815, 14859401134427, 15014078167922, 15157386298084, 15290041014092, 15412711841159, 15526024719700,
    15630564006046, 15726874151534, 15815461106383, 15896793485253, 15971303522760, 16039387839552, 16101408032870, 16157691099688,
    16208529695618, 16254182228525, 16294872782240, 16330790862618, 16362090955346, 16388891882143, 16411275938996, 16429287796616,
    16442933138898, 16452177009472, 16456941828748, 16457105033611, 16452496278217, 16442894116153, 16428022060443, 16407543886964,
    16381058007220, 16348090686098, 16308087817173, 16260404890382, 16204294693109, 16138892177042, 16063195805776, 15976044590489,
    15876089967408, 15761761766481, 15631227951280, 15482348871269, 15312628644567, 15119168658872, 14898596409375, 14646955640586,
    14359533494145, 14030579682434, 13652827487822, 13216642447232, 12708518920918, 12108714079834, 11388951445959, 10516574084632,
    1912371125605, 3141509686724, 4196484671748, 5133269110703, 5979687340920, 6752240635169, 7461891740118, 8116515660952,
    8722110743173, 9283459554788, 9804514334488, 10288633299518, 10738731643572, 11157381659088, 11546881484994, 11909303949951,
    12246532458969, 12560288227383, 12852151574283, 13123579008779, 13375917232750, 13610414801568, 13828231944242, 14030448893713,
    14218072983112, 14392044703461, 14553242878843, 14702489088135, 14840551442642, 14968147813297, 15085948587830, 15194579026384,
    15294621273202, 15386616071958, 15471064223059, 15548427812853, 15619131237174, 15683562034966, 15742071542000, 15794975369688,
    15842553709814, 15885051462403, 15922678180901, 15955607826124, 15983978317968, 16007890871284, 16027409099544, 16042557866500,
    16053321861646, 16059643869521, 16061422695121, 16058510697339, 16050710868646, 16037773381311, 16019391497341, 15995196709998,
    15964752948138, 15927549629764, 15882993297764, 15830397509504, 15768970586120, 15697800765600, 15615838264840, 15521873777636,
    15414513088478, 15292147881507, 15152923606078, 14994706355188, 14815051200960, 14611155676639, 14379789078284, 14117183992833,
    13818867540982, 13479389093492, 13091857099190, 12647116779749, 12132300900228, 11528561859885, 10808920444529, 9942474392315,
    1866488485823, 3067848062546, 4100143944219, 5017580835648, 5847022214663, 6604364782269, 7300160336869, 7941992025218,
    8535645083396, 9085743564621, 9596120387358, 10070043386496, 10510359236723, 10919588535998, 11299990847902, 11653610731046,
    11982311421886, 12287800295038, 12571648698475, 12835307823891, 13080121688946, 13307337941894, 13518116968416, 13713539634927,
    13894613910406, 14062280549694, 14217417982399, 14360846524901, 14493332013545, 14615588941907, 14728283172332, 14832034280809,
    14927417584234, 15014965890018, 15095170999724, 15168484991004, 15235321295494, 15296055584554, 15351026469778, 15400536020904,
    15444850100206, 15484198509370, 15518774942279, 15548736734789, 15574204400377, 15595260938228, 15611950897678, 15624279179645,
    15632209551362, 15635662845073, 15634514803694, 15628593526431, 15617676454192, 15601486817806, 15579689450910, 15551885843388,
    15517608280268, 15476312875490, 15427371271669, 15370060740240, 15303552389888, 15226897191809, 15139009588448, 15038648617432,
    14924396822579, 14794637784306, 14647533708859, 14481004218876, 14292696109954, 14079937569809, 13839668530563, 13568334960061,
    13261725829914, 12914711186051, 12520797050304, 12071335379136, 11554133897410, 10951291738649, 10237190827838, 9382715008556,
    1822784892889, 2996546528727, 4005485843466, 4902349958391, 5713241471369, 6453591119256, 7133638532454, 7760746088216,
    8340537089564, 8877513650608, 9375415097680, 9837436471730, 10266367360993, 10664683418329, 11034608805739, 11378160254174,
    11697179195020, 11993355957960, 12268248553523, 12523297652779, 12759838811911, 12979112634096, 13182273336278, 13370396045680,
    13544483059684, 13705469243814, 13854226703492, 13991568838468, 14118253869310, 14234987910301, 14342427650758, 14441182696205,
    14531817611500, 14614853699677, 14690770542812, 14760007324632, 14822963948734, 14880001961293, 14931445282807, 14977580749778,
    15018658464190, 15054891946049, 15086458082035, 15113496861344, 15136110887832, 15154364655527, 15168283572107, 15177852711862,
    15183015275587, 15183670729479, 15179672587992, 15170825796342, 15156883656516, 15137544225974, 15112446100474, 15081163471985,
    15043200330338, 14997983655255, 14944855428161, 14883063288583, 14811749682210, 14729939419536, 14636525719130, 14530255084383,
    14409711754153, 14273302778132, 14119244198052, 13945541747794, 13749961423967, 13529984455603, 13282739441669, 13004900400184,
    12692530530044, 12340831787850, 11943719317147, 11493065854081, 10977373893951, 10379718143338, 9675875500940, 8838516246519,
    1779899062535, 2925697608782, 3910358995817, 4785377579395, 5576230629794, 6297978494763, 6960617443287, 7571338836601,
    8135639843823, 8657926055416, 9141860813152, 9590578054663, 10006817461434, 10393013467758, 10751355913043, 11083832753809,
    11392261130458, 11678310688687, 11943521619332, 12189318998632, 12417024460056, 12627865880932, 12822985545785, 13003447106716,
    13170241569939, 13324292478069, 13466460418124, 13597546957796, 13718298092760, 13829407272696, 13931518061553, 14025226477360,
    14111083048114, 14189594612561, 14261225887885, 14326400820423, 14385503730366, 14438880256988, 14486838107245, 14529647607434,
    14567542055010, 14600717865487, 14629334507479, 14653514217259, 14673341482550, 14688862283452, 14700083076245, 14706969503028,
    14709444806528, 14707387924635, 14700631233019, 14688957896328, 14672098778828, 14649728853976, 14621463039854, 14586851374709,
    14545373436278, 14496431904230, 14439345173667, 14373338960421, 14297536912401, 14210950376857, 14112467687523, 14000843601694,
    13874689650142, 13732465547522, 13572467324696, 13392808813321, 13191392724845, 12965866711648, 12713557901232, 12431375380212,
    12115661409268, 11761953181521, 11364577640870, 10915931676133, 10405218599582, 9816498905431, 9126953797479, 8311015917652,
    1736868063889, 2853977589079, 3813307724227, 4665225663749, 5434670059729, 6136393358052, 6780193924791, 7373125054811,
    7920581365831, 8426888419981, 8895644671214, 9329929917121, 9732437718763, 10105562631644, 10451459630087, 10772085913270,
    11069231258197, 11344540747156, 11599532294889, 11835610538262, 12054078110990, 12256144983214, 12442936326430, 12615499222849,
    12774808446427, 12921771482300, 13057232910801, 13181978254064, 13296737363049, 13402187407455, 13498955518986, 13587621128448,
    13668718028790, 13742736188993, 13810123337502, 13871286328514, 13926592299878, 13976369627478, 14020908677731, 14060462357145,
    14095246455698, 14125439778952, 14151184062313, 14172583659439, 14189704995462, 14202575774197, 14211183926712, 14215476286387,
    14215356972584, 14210685461311, 14201274316437, 14186886549327, 14167232568267, 14141966672391, 14110683039134, 14072911151660,
    14028110616664, 13975665339144, 13914877057518, 13844958311400, 13765025027975, 13674089075083, 13571051303853, 13454695632449,
    13323684153609, 13176550341767, 13011687888449, 12827332508435, 12621533628425, 12392111909410, 12136596628033, 11852133019032,
    11535341300456, 11182090937957, 10787116263906, 10343333136762, 9840640665957, 9264080346399, 8592227391638, 7801234009018,
    1693041385460, 2780521750027, 3713424111736, 4541055204346, 5287864941839, 5968335097922, 6592093587108, 7166075522080,
    7695586998464, 8184883048711, 8637503228999, 9056476466595, 9444451361127, 9803782112270, 10136587089908, 10444790032486,
    10730149927738, 10994283344421, 11238681611187, 11464724392758, 11673690681984, 11866767887502, 12045059478516, 12209591506546,
    12361318231174, 12501127015184, 12629842612863, 12748230946333, 12857002444004, 12956814999718, 13048276599068, 13131947649643,
    13208343043858, 13277933976271, 13341149531493, 13398378053960, 13449968306684, 13496230422711, 13537436650171, 13573821889523,
    13605584019733, 13632884008672, 13655845801763, 13674555981880, 13689063192475, 13699377314872, 13705468389367, 13707265268243,
    13704653986797, 13697475836118, 13685525118608, 13668546564395, 13646232384570, 13618218936482, 13584082979201, 13543337506451,
    13495427164451, 13439723299069, 13375518738360, 13302022509099, 13218354805869, 13123542640807, 13016516571783, 12896108414268,
    12761047919421, 12609956582883, 12441336661034, 12253553257944, 12044806837648, 11813092516353, 11556140588946, 11271328955996,
    10955550092704, 10604997884267, 10214804115218, 9778391745692, 9286341973719, 8724660673664, 8073291351991, 7310048999530,
    1648013806887, 2704825529237, 3610229349604, 4412495078605, 5135606350645, 5793792470182, 6396524669790, 6950629778208,
    7461332073014, 7932820189128, 8368576870992, 8771580644236, 9144434343419, 9489450014067, 9808706854017, 10104091989534,
    10377330038567, 10630005177537, 10863578083170, 11079399290071, 11278719980689, 11462700888764, 11632419779983, 11788877831419,
    11933005137510, 12065665507562, 12187660677147, 12299734026053, 12402573874160, 12496816410854, 12583048301436, 12661809004408,
    12733592825654, 12798850729151, 12857991918392, 12911385198307, 12959360123679, 13002207937084, 13040182296869, 13073499793771,
    13102340253241, 13126846819382, 13147125815519, 13163246375735, 13175239841132, 13183098914047, 13186776562894, 13186184669723,
    13181192411934, 13171624369098, 13157258345747, 13137822901918, 13112994586131, 13082394871959, 13045586811727, 13002071442551,
    12951284015159, 12892590169455, 12825282254663, 12748576078743, 12661608435583, 12563435696908, 12453033342769, 12329295006070,
    12191029648748, 12036955447288, 11865688869149, 11675727153453, 11465421861756, 11232940162833, 10976208672075, 10692831038453,
    10379962826724, 10034110798875, 9650790083891, 9223913809210, 8744724914172, 8200167912314, 7571517032563, 6838183178526,
    1601571774745, 2626664773336, 3503577162694, 4279534554501, 4978056782212, 5613124844986, 6194056888809, 6727573898751,
    7218819561952, 7671916246454, 8090289081030, 8476864613406, 8834197711136, 9164555566435, 9469975120692, 9752303516691,
    10013227431554, 10254294956188, 10476932369166, 10682457336701, 10872089553669, 11046959508269, 11208115836361, 11356531589052,
    11493109642375, 11618687414155, 11734041009624, 11839888886922, 11936895111911, 12025672255664, 12106783975841, 12180747313630,
    12248034730351, 12309075901618, 12364259281936, 12413933448442, 12458408229157, 12497955618393, 12532810479828, 12563171036139,
    12589199142871, 12611020343397, 12628723701290, 12642361406185, 12651948149172, 12657460263905, 12658834630007, 12655967336021,
    12648712100226, 12636878449583, 12620229660196, 12598480468055, 12571294567612, 12538281929829, 12498995993206, 12452930813753,
    12399518305462, 12338125761023, 12268053903913, 12188535755577, 12098736525407, 11997754390403, 11884621136026, 11758301602390,
    11617690861419, 11461608017755, 11288785393284, 11097851552485, 10887306064743, 10655482919247, 10400497740031, 10120170496289,
    9811908149645, 9472516119420, 9097875748248, 8682369703451, 8217877415072, 7692249467482, 7088044376136, 6386195167234,
    1553649905044, 2546030629965, 3393574529893, 4142434676227, 4815655514259, 5426963862143, 5985521039027, 6497939232421,
    6969278810879, 7403593134108, 7804246863885, 8174111578382, 8515691047790, 8831204360026, 9122642855648, 9391810288755,
    9640351965112, 9869776470858, 10081472314568, 10276721003937, 10456707569237, 10622529216738, 10775202579923, 10915669893741,
    11044804321790, 11163414601824, 11272249130646, 11371999578501, 11463304100946, 11546750199915, 11622877273499, 11692178884514,
    11755104770514, 11812062611966, 11863419570520, 11909503605481, 11950604573492, 11986975114064, 12018831321725, 12046353204240,
    12069684925494, 12088934831127, 12104175254936, 12115442104295, 12122734223502, 12126012534970, 12125198959743, 12120175121057,
    12110780837888, 12096812420180, 12078020784345, 12054109417835, 12024732236412, 11989491398949, 11947935173920, 11899555990150,
    11843788849689, 11780010323036, 11707538358519, 11625633057474, 11533498287734, 11430283377737, 11315084074058, 11186941934756,
    11044841329958, 10887703164916, 10714374278973, 10523611153375, 10314056003751, 10084202388249, 9832345780384, 9556511285714,
    9254343824111, 8922931419732, 8558502433368, 8155885897197, 7707569024012, 7202270979953, 6623781741722, 5954478301839,
    1504295381931, 2463076072634, 3280516387467, 4001655145502, 4649040449266, 5236132219688, 5771926159211, 6262918981768,
    6714082291570, 7129395749363, 7512159341115, 7865185784039, 8190924076103, 8491541681742, 8768980942983, 9024998933295,
    9261196397973, 9479039337791, 9679875530245, 9864947496650, 10035402922417, 10192303212809, 10336630652703, 10469294496628,
    10591136219701, 10702934095028, 10805407218329, 10899219069118, 10984980675330, 11063253431919, 11134551611686, 11199344597253,
    11258058855819, 11311079672621, 11358752654475, 11401385011182, 11439246619786, 11472570874556, 11501555323972, 11526362095045,
    11547118104686, 11563915057841, 11576809232461, 11585821052269, 11590934449749, 11592096023861, 11589213999985, 11582157003682,
    11570752665590, 11554786082617, 11533998171522, 11508083965850, 11476690927319, 11439417368910, 11395811119040, 11345368591276,
    11287534452229, 11221702078402, 11147214914207, 11063368615529, 10969413410686, 10864556039057, 10747960618853, 10618747808647,
    10475991612809, 10318713101512, 10145870135670, 9956341861763, 9748906200002, 9522207648970, 9274711139601, 9004634586161,
    8709846319057, 8387699774188, 8034749857421, 7646247183366, 7215255769907, 6731322524570, 6179411703761, 5543263782733,
    1453638713700, 2378071928525, 3164831905927, 3857794171611, 4478983877280, 5041577033126, 5554391711718, 6023800096582,
    6454677860580, 6850925069726, 7215772024211, 7551968204100, 7861903923391, 8147691461014, 8411220871349, 8654199481189,
    8878180601863, 9084584950927, 9274717044929, 9449778055135, 9610876126115, 9759034836682, 9895200271044, 10020247026544,
    10134983388801, 10240155839785, 10336453019203, 10424509227920, 10504907539453, 10578182569173, 10644822938531, 10705273462420,
    10759937080637, 10809176548852, 10853315900196, 10892641685221, 10927403995422, 10957817273657, 10984060913546, 11006279649231,
    11024583736715, 11039048928432, 11049716243624, 11056591538794, 11059644884863, 11058809761106, 11053982080493, 11045019067339,
    11031738016493, 11013914974399, 10991283396912, 10963532857525, 10930307902799, 10891207178675, 10845782978270, 10793541379813,
    10733943133109, 10666405379284, 10590304102651, 10504976882372, 10409725438399, 10303817456457, 10186487194266, 10056934377812,
    9914320863916, 9757764448384, 9586329009724, 9399009857638, 9194712637032, 8972223287436, 8730165060882, 8466935699848,
    8180611802296, 7868794441972, 7528343955163, 7154906908821, 6742091840787, 6280230485641, 5755401496783, 5152627633799,
    1401869730825, 2291370823255, 3047040497346, 3711539307577, 4306340100650, 4844315666713, 5334092654863, 5781908343302,
    6192534375951, 6569784713786, 6916814601011, 7236305747216, 7530585874862, 7801708646969, 8051508772572, 8281641074230,
    8493608922522, 8688785463066, 8868429859830, 9033700026452, 9185662835129, 9325302477650, 9453527444201, 9571176445387,
    9679023507815, 9777782408343, 9868110566926, 9950612486117, 10025842802632, 10094308999844, 10156473817904, 10212757388993,
    10263539118265, 10309159325640, 10349920659507, 10386089290280, 10417895889413, 10445536397909, 10469172587408, 10488932416569,
    10504910185794, 10517166494227, 10525728004664, 10530587024493, 10531700914368, 10528991341102, 10522343397737, 10511604622148,
    10496583956542, 10477050704069, 10452733556103, 10423319784159, 10388454712859, 10347741611046, 10300742148955, 10246977554358,
    10185930533412, 10117047870090, 10039743371415, 9953400756107, 9857376072996, 9750999252396, 9633574409407, 9504378510991,
    9362657970678, 9207622627280, 9038436373289, 8854203388888, 8653948446606, 8436588952133, 8200894983060, 7945430865992,
    7668466136830, 7367831597544, 7040671763750, 6683003280929, 6288946383154, 5849573672169, 5352016950167, 4782500609336,
    1349217976353, 2203377803438, 2927716077746, 3563627650174, 4132003204458, 4645392258248, 5112215586299, 5538564697277,
    5929098794943, 6287539070659, 6616960324637, 6919972058305, 7198835683197, 7455543078381, 7691870870572, 7909418985958,
    8109638745795, 8293853855746, 8463276469781, 8619019776255, 8762108082464, 8893485065021, 9014020647923, 9124516831655,
    9225712702494, 9318288786293, 9402870865935, 9480033349902, 9550302256701, 9614157863449, 9672037054796, 9724335399329,
    9771408973763, 9813575950045, 9851117956559, 9884281221747, 9913277506377, 9938284829383, 9959447991583, 9976878901644,
    9990656709454, 10000827753581, 10007405331998, 10010369308743, 10009665573998, 10005205381424, 9996864594913, 9984482887385,
    9967862947436, 9946769765358, 9920930088117, 9890032151615, 9853725814484, 9811623223462, 9763300123124, 9708297862632,
    9646126027913, 9576265440860, 9498171203669, 9411275453659, 9314989508196, 9208705097662, 9091794390124, 8963608491128,
    8823474043498, 8670687440114, 8504505975997, 8324134971404, 8128709436353, 7917268099007, 7688716307648, 7441771769545,
    7174881761678, 6886089116086, 6572801533584, 6231380092116, 5856423964769, 5439702433408, 4969338902877, 4432680266219,
    1295936811506, 2114526628317, 2807458359818, 3414814033792, 3956873502405, 4445843396026, 4889924364203, 5295051426024,
    5665763091493, 6005681314082, 6317795303500, 6604638200474, 6868401709987, 7111013115237, 7334188605418, 7539471218981,
    7728258532732, 7901823364475, 8061329622055, 8207844718447, 8342349512931, 8465746436372, 8578866257023, 8682473807056,
    8777272897009, 8863910581114, 8942980891763, 9015028129768, 9080549774525, 9139999061871, 9193787265419, 9242285708271,
    9285827525323, 9324709191371, 9359191826549, 9389502287891, 9415834054077, 9438347909380, 9457172432575, 9472404297127,
    9484108390267, 9492317760857, 9497033409289, 9498223937236, 9495825081256, 9489739162096, 9479834491540, 9465944790797,
    9447868688732, 9425369384096, 9398174571669, 9365976744529, 9328433987084, 9285171355612, 9235782890020, 9179834198618,
    9116865414191, 9046394262975, 8967918974519, 8880920771360, 8784865695112, 8679205536766, 8563377633884, 8436803267379,
    8298884326314, 8148997797386, 7986487456815, 7810651864989, 7620727333115, 7415863833635, 7195090601417, 6957265794992,
    6700999612685, 6424529694452, 6125506488352, 5800610446622, 5444887458630, 5050759714687, 4607281221760, 4102844499304,
    1242290676829, 2025260883470, 2686870132713, 3265846036890, 3781831377828, 4246671595299, 4668333799988, 5052586416902,
    5403839516358, 5725609801035, 6020796174971, 6291851687312, 6540895359847, 6769787486973, 6980181884445, 7173563129994,
    7351273776204, 7514534714908, 7664460773206, 7802072929099, 7928308087785, 8044027065176, 8150021228124, 8247018107298,
    8335686207178, 8416639174376, 8490439441264, 8557601430667, 8618594385046, 8673844867464, 8723738969799, 8768624254933,
    8808811453166, 8844575928288, 8876158925244, 8903768608899, 8927580901901, 8947740128972, 8964359475102, 8977521266185,
    8987277082559, 8993647718995, 8996623008932, 8996161536521, 8992190267427, 8984604138567, 8973265658175, 8958004580440,
    8938617732891, 8914869088029, 8886490180203, 8853180969069, 8814611233433, 8770422533045, 8720230692149, 8663628646879,
    8600189448796, 8529469202845, 8451009725786, 8364340726628, 8268981323392, 8164440712987, 8050217797243, 7925799532225,
    7790657701729, 7644243707477, 7485980799313, 7315252909422, 7131388853298, 6933640011379, 6721148464802, 6492900342809,
    6247654504223, 5983826846277, 5699290903167, 5391022298841, 5054482304766, 4682703159648, 4265609674708, 3792565923129,
    1188545034175, 1936019190329, 2566539625800, 3117444770342, 3607717395723, 4048825380937, 4448490177628, 4812304465651,
    5144542887433, 5448611520857, 5727314812862, 5983022504593, 6217778438740, 6433373984427, 6631399085639, 6813278707952,
    6980299506636, 7133629801336, 7274334880306, 7403388987231, 7521684910130, 7630041805505, 7729211698871, 7819884972334,
    7902695060253, 7978222511944, 8046998536849, 8109508116855, 8166192748435, 8217452861391, 8263649949365, 8305108438762,
    8342117316435, 8374931531868, 8403773186371, 8428832519590, 8450268702472, 8468210445523, 8482756431811, 8493975585767,
    8501907191479, 8506560878050, 8507916494827, 8505923906107, 8500502743384, 8491542163368, 8478900671518, 8462406083072,
    8441855704798, 8417016828191, 8387627623811, 8353398510026, 8314014029406, 8269135197117, 8218402197686, 8161437263207,
    8097847552141, 8027227852856, 7949162948845, 7863229494910, 7768997259401, 7666029582748, 7553882883104, 7432105001157,
    7300232110823, 7157783819322, 7004255921755, 6839110033978, 6661758955204, 6471546009254, 6267715553452, 6049369782507,
    5815402643736, 5564392550907, 5294417396059, 5002724819455, 4685161289326, 4335327519565, 3943961032651, 3501326571765,
    1134958580181, 1847223881156, 2447027168011, 2970290543673, 3435317696237, 3853184923148, 4231357499026, 4575244389890,
    4888978748197, 5175851413696, 5438568874016, 5679414917339, 5900356226717, 6103113782838, 6289212599988, 6460017293452,
    6616758137871, 6760550602763, 6892410327314, 7013264849510, 7123962985268, 7225282475630, 7317936333515, 7402578194446,
    7479806888239, 7550170387876, 7614169249152, 7672259624522, 7724855912966, 7772333092117, 7815028767543, 7853244965743,
    7887249691404, 7917278265050, 7943534454249, 7966191409657, 7985392416327, 8001251470845, 8013853695972, 8023255606665,
    8029485244716, 8032542203932, 8032397573901, 8028993838029, 8022244770662, 8012035388359, 7998222021082, 7980632578640,
    7959067093643, 7933298620495, 7903074554903, 7868118404074, 7828131980956, 7782797925995, 7731782422480, 7674737958130,
    7611305988247, 7541119365953, 7463804415924, 7378982534887, 7286271201886, 7185284271312, 7075631399209, 6956916414133,
    6828734381020, 6690667009577, 6542275911251, 6383092985159, 6212606868332, 6030243827295, 5835340484224, 5627103856230,
    5404550183412, 5166405556899, 4910934534266, 4635634793549, 4336709146930, 4008286772687, 3641861890576, 3228532478432,
    1081777375047, 1759272589182, 2328855452407, 2825012615674, 3265353799579, 3660552299227, 4017808486076, 4342340966973,
    4638136370883, 4908366518598, 5155637133022, 5382144004114, 5589775202879, 5780180332173, 5954818849703, 6114994678544,
    6261881596043, 6396542284271, 6519942939984, 6632964718714, 6736412882785, 6831024254731, 6917473396807, 6996377813949,
    7068302392493, 7133763227720, 7193230951719, 7247133643532, 7295859382477, 7339758490283, 7379145496647, 7414300854754,
    7445472427516, 7472876761156, 7496700160062, 7517099575295, 7534203318641, 7548111614710, 7558897005208, 7566604622337,
    7571252352355, 7572830915709, 7571303896983, 7566607765995, 7558651940452, 7547318949890, 7532464768789, 7513919391492,
    7491487719474, 7464950818055, 7434067570359, 7398576709485, 7358199153901, 7312640538958, 7261593824746, 7204741861457,
    7141759801180, 7072317254210, 6996080094648, 6912711821896, 6821874379912, 6723228323132, 6616432194364, 6501140941693,
    6377003142184, 6243656709771, 6100722628097, 5947796042113, 5784433723235, 5610136406001, 5424323582671, 5226296566536,
    5015181924029, 4789839539917, 4548704041648, 4289502423107, 4008766441717, 3701115485765, 3358746805854, 2973527783653,
    1029230575673, 1672532272857, 2212502801885, 2682182334488, 3098476059978, 3471645568944, 3808619490073, 4114420819876,
    4392885708642, 4647064042005, 4879458686959, 5092175995073, 5287024496632, 5465581888687, 5629241857835, 5779247665535,
    5916716814305, 6042659571692, 6157993183221, 6263553006336, 6360101407665, 6448335007138, 6528890677910, 6602350591620,
    6669246516085, 6730063514981, 6785243158608, 6835186326119, 6880255659023, 6920777710996, 6957044828279, 6989316787215,
    7017822209943, 7042759775441, 7064299240719, 7082582285772, 7097723195827, 7109809395487, 7118901851589, 7125035364951,
    7128218775935, 7128435114633, 7125641733644, 7119770469366, 7110727885781, 7098395661699, 7082631186258, 7063268425272,
    7040119109199, 7012974268605, 6981606104401, 6945770135017, 6905207535253, 6859647569843, 6808810024356, 6752407541846,
    6690147781002, 6621735317528, 6546873213037, 6465264173833, 6376611214473, 6280617726735, 6176986831130, 6065419851796,
    5945613700209, 5817256869392, 5680023613977, 5533565700429, 5377500817032, 5211396255595, 5034745633318, 4846934779075,
    4647189473743, 4434490491228, 4207427056683, 3963936054588, 3700852314741, 3413249065133, 3093975450259, 2735608102530,
    977527501694, 1587335254442, 2098398908859, 2542309060853, 2935260103825, 3287095955423, 3604468568670, 3892201488426,
    4153977517959, 4392722557071, 4610835233760, 4810331613807, 4992940264187, 5160166887551, 5313339571587, 5453641290844,
    5582133804130, 5699775615762, 5807435763072, 5905904617917, 5995902515661, 6078086776199, 6153057513356, 6221362513764,
    6283501386638, 6339929130139, 6391059220812, 6437266304711, 6478888548866, 6516229697457, 6549560866632, 6579122104569,
    6605123738077, 6627747523614, 6647147618463, 6663451387045, 6676760057705, 6687149246829, 6694669369885, 6699345962891,
    6701179942931, 6700147842496, 6696202059353, 6689271170589, 6679260365423, 6666052054491, 6649506711170, 6629463990210,
    6605744147895, 6578149756126, 6546467666284, 6510471155412, 6469922176579, 6424573634025, 6374171607768, 6318457458126,
    6257169745568, 6190045903943, 6116823604562, 6037241744316, 5951040982189, 5857963733951, 5757753512394, 5650153466363,
    5534903920520, 5411738640378, 5280379430574, 5140528498179, 4991857741024, 4833993680070, 4666495975307, 4488825944430,
    4300298328894, 4100002866582, 3886669032131, 3658425480903, 3412385800170, 3144042645481, 2846848558996, 2514032955782,
    926855798091, 1503976907877, 1986922590980, 2405838348283, 2776205675382, 3107447517999, 3405936090066, 3676293026574,
    3922045978934, 4145995652947, 4350435738502, 4537291735173, 4708212302601, 4864631470669, 5007812256606, 5138878035355,
    5258835629629, 5368592677739, 5468970971352, 5560716905398, 5644509823703, 5720968805066, 5790658272835, 5854092700149,
    5911740606172, 5964027984872, 6011341270013, 6054029913051, 6092408631393, 6126759370592, 6157333014160, 6184350867570,
    6208005938161, 6228464029500, 6245864667042, 6260321871532, 6271924797376, 6280738255214, 6286803141057, 6290136798643,
    6290733346918, 6288564010444, 6283577496531, 6275700467878, 6264838162071, 6250875207269, 6233676674521, 6213089389450,
    6188943499752, 6161054265288, 6129224017795, 6093244227619, 6052897613089, 6007960230896, 5958203490262, 5903396037624,
    5843305460879, 5777699762286, 5706348546514, 5629023864744, 5545500646534, 5455556636987, 5358971735662, 5255526602075,
    5145000345161, 5027167042751, 4901790729708, 4768618331094, 4627369766290, 4477724043428, 4319299444010, 4151624493742,
    3974093485392, 3785894156949, 3585882988431, 3372363576732, 3142705510746, 2892788450793, 2616622535280, 2308037134355,
    877380489430, 1422714679925, 1878401167019, 2273151925885, 2621737393012, 2933158788839, 3213507313953, 3467201559686,
    3697613237082, 3907417451365, 4098802901696, 4273604772399, 4433392315717, 4579528586587, 4713212382813, 4835508446361,
    4947369715143, 5049654072401, 5143137214705, 5228522734405, 5306450169431, 5377501544676, 5442206774221, 5501048187184,
    5554464366136, 5602853435237, 5646575898781, 5685957104808, 5721289389934, 5752833948222, 5780822457412, 5805458489180,
    5826918725532, 5845354000677, 5860890186387, 5873628938828, 5883648326059, 5891003357758, 5895726442160, 5897827799583,
    5897295866889, 5894097732268, 5888179643955, 5879467638538, 5867868332678, 5853269914443, 5835543355569, 5814543844286,
    5790112414169, 5762077727770, 5730257965262, 5694462766234, 5654495174526, 5610153539277, 5561233328398, 5507528812543,
    5448834577873, 5384946824198, 5315664401420, 5240789531120, 5160128151067, 5073489807105, 4980686997201, 4881533843332,
    4775843923097, 4663427027304, 4544084510932, 4417602755531, 4283744030674, 4142233667561, 3992741794699, 3834856590831,
    3668043309155, 3491577653534, 3304430934425, 3105066117949, 2891087574925, 2658731534301, 2402522632386, 2116840922864,
    829243748921, 1343768172551, 1773111112774, 2144569094134, 2472206990170, 2764605921675, 3027576479273, 3265334319467,
    3481095376312, 3677409495697, 3856360932990, 4019695297159, 4168903337593, 4305278171177, 4429955514514, 4543942688582,
    4648140008819, 4743356896679, 4830324262188, 4909704206430, 4982097765696, 5048051200595, 5108061185185, 5162579149225,
    5212014955826, 5256740047107, 5297090155373, 5333367652395, 5365843591546, 5394759484840, 5420328847864, 5442738539352,
    5462149917981, 5478699836575, 5492501492929, 5503645156833, 5512198794412, 5518208613489, 5521699557198, 5522675777187,
    5521121121901, 5516999678982, 5510256412388, 5500817933232, 5488593436763, 5473475825470, 5455343020388, 5434059442928,
    5409477635480, 5381439981572, 5349780484104, 5314326561259, 5274900822018, 5231322785519, 5183410509876, 5130982096210,
    5073857032463, 5011857338914, 4944808473170, 4872539946385, 4794885593815, 4711683430467, 4622775004435, 4528004133716,
    4427214872022, 4320248488737, 4206939157278, 4087107908864, 3960554196796, 3827044071864, 3686293358773, 3537943030932,
    3381521493937, 3216383271467, 3041603352761, 2855789711289, 2656761775255, 2441083863577, 2203754687154, 1939659153112,
    782565230586, 1267320053700, 1671279706513, 2020349201488, 2327896679077, 2602086969221, 2848452000623, 3071005748662,
    3272809409369, 3456288595894, 3623424213076, 3775873476571, 3915049899903, 4042177999163, 4158331799160, 4264462623482,
    4361419606634, 4449965153878, 4530786826878, 4604506657020, 4671688576729, 4732844450876, 4788439048859, 4838894200562,
    4884592311627, 4925879365933, 4963067509550, 4996437286567, 5026239580139, 5052697299989, 5076006849047, 5096339396076,
    5113841977383, 5128638448664, 5140830307430, 5150497407130, 5157698585820, 5162472234912, 5164836836755, 5164791503235,
    5162316550363, 5157374145103, 5149909059155, 5139849558827, 5127108449694, 5111584279942, 5093162690136, 5071717885332,
    5047114198902, 5019207715237, 4987847919027, 4952879340462, 4914143167357, 4871478796198, 4824725294082, 4773722742546,
    4718313432239, 4658342874419, 4593660590986, 4524120639096, 4449581818308, 4369907496858, 4284964976979, 4194624294497,
    4098756310974, 3997229901169, 3889907955121, 3776641788092, 3657263357032, 3531574365571, 3399330777915, 3260220164684,
    3113827016694, 2959576371362, 2796636714992, 2623747820979, 2438925891258, 2239036764124, 2019515420509, 1775709095708,
    737442835231, 1193517598542, 1573087417607, 1900694920835, 2189023331349, 2445826966322, 2676362438729, 2884444333585,
    3072980939768, 3244275281819, 3400206496760, 3542344982003, 3672028601214, 3790414868220, 3898517720972, 3997234087996,
    4087363513151, 4169622955075, 4244658168476, 4313052622281, 4375334613496, 4431983037536, 4483432141035, 4530075490274,
    4572269323709, 4610335411675, 4644563514224, 4675213505257, 4702517214867, 4726680030302, 4747882287955, 4766280483334,
    4782008322656, 4795177637974, 4805879187460, 4814183363327, 4820140831664, 4823783130907, 4825123258270, 4824156275700,
    4820859967783, 4815195582634, 4807108682014, 4796530118142, 4783377142473, 4767554638407, 4748956459997, 4727466853051,
    4702961932909, 4675311193333, 4644379022093, 4610026199991, 4572111360694, 4530492388611, 4485027731111, 4435577599728,
    4382005032649, 4324176787696, 4261964031010, 4195242781281, 4123894062012, 4047803703841, 3966861723649, 3880961184523,
    3789996406709, 3693860348719, 3592440901171, 3485615720305, 3373245049542, 3255161686780, 3131156739052, 3000958797709,
    2864202066292, 2720374577471, 2568729044783, 2408124926484, 2236758291802, 2051771771385, 1849001352527, 1624217226315,
    693953800718, 1122474694121, 1478670831005, 1785756089901, 2055743219705, 2295983549228, 2511462966451, 2705799880693,
    2881752208904, 3041502578289, 3186830371759, 3319221086727, 3439938798607, 3550075840250, 3650587848577, 3742319106677,
    3826021278055, 3902367541848, 3971963466149, 4035355527967, 4093037907405, 4145457995533, 4193020927317, 4236093362648,
    4275006676933, 4310059679440, 4341520947017, 4369630839061, 4394603244224, 4416627098470, 4435867706560, 4452467894095,
    4466549014256, 4478211831957, 4487537308067, 4494587307236, 4499405254509, 4502016767758, 4502430294612, 4500637783091,
    4496615413799, 4490324417409, 4481711993796, 4470712339050, 4457247775653, 4441229972807, 4422561239011, 4401135867009,
    4376841511123, 4349560577798, 4319171610896, 4285550653714, 4248572569361, 4208112300287, 4164046046281, 4116252338305,
    4064612983163, 4009013851027, 3949345474120, 3885503419974, 3817388395923, 3744906031914, 3667966274723, 3586482305836,
    3500368864160, 3409539807936, 3313904680040, 3213363934853, 3107802321176, 2997079649095, 2881017694973, 2759381072896,
    2631847972890, 2497962637387, 2357053588690, 2208088881517, 2049428853314, 1878469968227, 1691416403304, 1484424924153,
    652156024562, 1054274167522, 1388125934541, 1675633919424, 1928157108570, 2152652888190, 2353842100922, 2535151004246,
    2699190294229, 2848024868327, 2983336741673, 3106528723850, 3218793196755, 3321159319116, 3414526360517, 3499687825910,
    3577349301976, 3648141928754, 3712632764874, 3771332909103, 3824703974875, 3873163336118, 3917088441223, 3956820408067,
    3992667054534, 4024905477850, 4053784266948, 4079525411511, 4102325956714, 4122359442474, 4139777159007, 4154709245942,
    4167265659557, 4177537031567, 4185595442827, 4191495136119, 4195273193329, 4196950203326, 4196530947100, 4194005125319,
    4189348149912, 4182522015000, 4173476254113, 4162148981553, 4148468008840, 4132352022928, 4113711811080, 4092451517071,
    4068469913817, 4041661678077, 4011918653012, 3979131084020, 3943188812416, 3903982410174, 3861404237303, 3815349401453,
    3765716597017, 3712408798315, 3655333778006, 3594404417436, 3529538769474, 3460659825621, 3387694926355, 3310574734592,
    3229231663607, 3143597607897, 3053600761179, 2959161208606, 2860184830407, 2756554809831, 2648119603926, 2534675386432,
    2415939204635, 2291505403046, 2160770684337, 2022801570686, 1876108302563, 1718319904112, 1545978267360, 1355593175083,
    612089542247, 988970321553, 1301511626089, 1570385407608, 1806315519605, 2015875751443, 2203528515313, 2372512636546,
    2525295269889, 2663826657383, 2789694148402, 2904220323064, 3008528156892, 3103585791569, 3190238179874, 3269230006075,
    3341222652198, 3406807010769, 3466513345012, 3520819014307, 3570154631124, 3614909046918, 3655433449401, 3692044774104,
    3725028577664, 3754641481282, 3781113265231, 3804648675772, 3825428992091, 3843613391242, 3859340142606, 3872727659158,
    3883875430452, 3892864861172, 3899760038953, 3904608455609, 3907441706300, 3908276191011, 3907113841341, 3903942892384,
    3898738714165, 3891464710047, 3882073282005, 3870506856826, 3856698963654, 3840575351660, 3822055136272, 3801051962660,
    3777475175500, 3751230984022, 3722223610940, 3690356413035, 3655532959924, 3617658056071, 3576638689407, 3532384888035,
    3484810464389, 3433833623722, 3379377410734, 3321369964097, 3259744543030, 3194439282063, 3125396618378, 3052562318644,
    2975884006111, 2895309049481, 2810781616230, 2722238604212, 2629604028225, 2532781214533, 2431641758394, 2326009421475,
    2215635527232, 2100159037780, 1979037937155, 1851427978133, 1715976097736, 1570524204541, 1411923659827, 1237006361010,
    573778098118, 926591582743, 1218853323826, 1470027829571, 1690224031474, 1885643554195, 2060497780931, 2217843410693,
    2360008180598, 2488831091367, 2605807789734, 2712183285517, 2809013588942, 2897208098906, 2977559589992, 3050765948128,
    3117446269159, 3178153020993, 3233381404688, 3283576688413, 3329140050691, 3370433309949, 3407782808600, 3441482644688,
    3471797391619, 3498964409608, 3523195826376, 3544680246249, 3563584233802, 3580053609267, 3594214586808, 3606174782940,
    3616024120103, 3623835649317, 3629666315416, 3633557688182, 3635536682103, 3635616286029, 3633796321041, 3630064240277,
    3624395978487, 3616756852819, 3607102511408, 3595379923177, 3581528400789, 3565480648291, 3547163825079, 3526500618004,
    3503410313309, 3477809859686, 3449614912901, 3418740851335, 3385103750443, 3348621302650, 3309213667580, 3266804235803,
    3221320287357, 3172693524075, 3120860451987, 3065762586358, 3007346446850, 2945563302965, 2880368619140, 2811721132917,
    2739581475632, 2663910209167, 2584665098508, 2501797358639, 2415246488861, 2324933103075, 2230748800254, 2132541406905,
    2030092442076, 1923080571150, 1811018830815, 1693143793646, 1568226970285, 1434304986294, 1288512538246, 1127975222334,
    537230757411, 867143184572, 1140146585588, 1374543196756, 1579848501936, 1761904276925, 1924678922542, 2071052799030,
    2203218713512, 2322908115758, 2431528122622, 2530248991006, 2620062325067, 2701821141821, 2776268238034, 2844056765636,
    2905765479008, 2961910257985, 3012952978272, 3059308460512, 3101350005359, 3139413871589, 3173802951568, 3204789827412,
    3232619341571, 3257510780701, 3279659747112, 3299239774688, 3316403734044, 3331285063235, 3343998854709, 3354642825533,
    3363298195709, 3370030498133, 3374890342808, 3377914156956, 3379124920990, 3378532917571, 3376136506927, 3371922936500,
    3365869187723, 3357942858511, 3348103077296, 3336301443136, 3322482985925, 3306587140770, 3288548730641, 3268298951222,
    3245766351465, 3220877802577, 3193559447156, 3163737618961, 3131339722502, 3096295060192, 3058535593359, 3017996621840,
    2974617365182, 2928341426479, 2879117117342, 2826897619204, 2771640951484, 2713309710439, 2651870532713, 2587293222933,
    2519549462822, 2448610986457, 2374447057129, 2297021007103, 2216285486977, 2132175884332, 2044601038232, 1953429724394,
    1858470031627, 1759435933525, 1655889904240, 1547141687411, 1432076253851, 1308908196400, 1175031405448, 1027839081685,
    502443518139, 810609824498, 1065360662950, 1283882603801, 1475120125099, 1644568163749, 1795960697398, 1932007918906,
    2054772481885, 2165882192519, 2266658972311, 2358201261482, 2441438902597, 2517170950536, 2586092462606, 2648813942567,
    2705875756499, 2757759030843, 2804894042759, 2847666792649, 2886424237994, 2921478526063, 2953110466269, 2981572416031,
    3007090707211, 3029867707352, 3050083586775, 3067897846248, 3083450648527, 3096863989189, 3108242736816, 3117675569098,
    3125235829076, 3130982324119, 3134960088667, 3137201129893, 3137725172722, 3136540417031, 3133644315392, 3129024375221,
    3122658985555, 3114518266291, 3104564936480, 3092755197773, 3079039629053, 3063364088221, 3045670616930, 3025898343580,
    3003984379231, 2979864700110, 2953475009326, 2924751569214, 2893631994463, 2860055994891, 2823966055438, 2785308039535,
    2744031700506, 2700091083845, 2653444800979, 2604056152076, 2551893071230, 2496927861242, 2439136676221, 2378498696832,
    2314994923014, 2248606479019, 2179312280692, 2107085847237, 2031890935113, 1953675500893, 1872363195479, 1787840996389,
    1699940347706, 1608406607237, 1512846631009, 1412636385754, 1306764126505, 1193606991814, 1070795797620, 935967416053,
    469400890313, 756958246819, 994441932509, 1197970399763, 1375940257945, 1533513134137, 1674197531989, 1800539941611,
    1914477859007, 2017539516497, 2110965092574, 2195784229904, 2272867709358, 2342963077196, 2406719906355, 2464708141601,
    2517431706717, 2565338794089, 2608829787468, 2648263467785, 2683961953879, 2716214696803, 2745281755352, 2771396517416,
    2794767987774, 2815582732001, 2834006544369, 2850185892292, 2864249179116, 2876307859633, 2886457437567, 2894778370776,
    2901336907347, 2906185873611, 2909365432854, 2910903830786, 2910818140411, 2909115015007, 2905791454013, 2900835583407,
    2894227450051, 2885939828308, 2875939036706, 2864185762292, 2850635890174, 2835241335546, 2817950875045, 2798710973633,
    2777466602376, 2754162041490, 2728741661975, 2701150678018, 2671335861220, 2639246206545, 2604833538709, 2568053046537,
    2528863731403, 2487228754314, 2443115664135, 2396496486704, 2347347650725, 2295649720763, 2241386899409, 2184546248492,
    2125116560914, 2063086787312, 1998443880820, 1931169861404, 1861237805878, 1788606313799, 1713211721431, 1634956791946,
    1553693480785, 1469195031775, 1381108136059, 1288868678104, 1191558889413, 1087704273137, 975152057956, 851760861179,
    438077417454, 706139714912, 927317161256, 1116708137052, 1282184968173, 1428589860406, 1559215070472, 1676450060780,
    1782112321689, 1877634693952, 1964179143345, 2042709584550, 2114040465302, 2178870288240, 2237805395011, 2291377248038,
    2340055254151, 2384256464149, 2424353041960, 2460678114833, 2493530430065, 2523178118713, 2549861781187, 2573797050397,
    2595176746772, 2614172710378, 2630937374914, 2645605133944, 2658293539596, 2669104366894, 2678124571886, 2685427168111,
    2691072043013, 2695106733245, 2697567174866, 2698478441207, 2697855477514, 2695703838024, 2692020428248, 2686794253326,
    2680007172155, 2671634656482, 2661646553899, 2650007853495, 2636679452696, 2621618923365, 2604781274669, 2586119709449,
    2565586369952, 2543133067846, 2518711992403, 2492276389757, 2463781205100, 2433183678659, 2400443885280, 2365525206344,
    2328394721546, 2289023506605, 2247386821159, 2203464168590, 2157239205988, 2108699477417, 2057835936079, 2004642209865,
    1949113548060, 1891245362030, 1831031235354, 1768460222611, 1703513169019, 1636157641000, 1566340804008, 1493979087507,
    1418942446973, 1341028897748, 1259920880739, 1175108480646, 1085759399773, 990534480185, 887478490975, 774651727533,
    408439121759, 658092346169, 863896575079, 1039978265351, 1193709270642, 1329626479481, 1450815305372, 1559514993663,
    1657428279874, 1745896863275, 1826008069437, 1898663176141, 1964623031513, 2024539551449, 2078978081062, 2128433650862,
    2173343043899, 2214093925248, 2251031872830, 2284465884052, 2314672758461, 2341900639285, 2366371916498, 2388285638422,
    2407819540077, 2425131769202, 2440362371625, 2453634584135, 2465055973373, 2474719452507, 2482704202431, 2489076520422,
    2493890615865, 2497189369479, 2499005069144, 2499360132066, 2498267819707, 2495732949393, 2491752604619, 2486316844979,
    2479409416081, 2471008459443, 2461087222190, 2449614766047, 2436556674741, 2421875758366, 2405532752582, 2387487009747,
    2367697178226, 2346121865228, 2322720277612, 2297452834198, 2270281742210, 2241171529590, 2210089523996, 2177006268354,
    2141895861734, 2104736213050, 2065509193404, 2024200670634, 1980800406412, 1935301791623, 1887701388858, 1837998240725,
    1786192887412, 1732286014241, 1676276615873, 1618159512606, 1557921974954, 1495539083118, 1430967216653, 1364134616819,
    1294927025323, 1223164459241, 1148561441316, 1070657075606, 988696768968, 901464750374, 807185986163, 704104101567,
    380444859651, 612743291164, 804076709648, 967647549437, 1110351032300, 1236432920754, 1348781275013, 1449492002722,
    1540158383195, 1622035252232, 1696138878267, 1763310989295, 1824261551597, 1879598326101, 1929847863770, 1975470775801,
    2016873072778, 2054414745256, 2088416372474, 2119164298302, 2146914750362, 2171897168326, 2194316932198, 2214357629279,
    2232182962105, 2247938374050, 2261752451228, 2273738146518, 2283993862426, 2292604422824, 2299641958605, 2305166728202,
    2309227890257, 2311864242266, 2313104935646, 2312970174590, 2311471903621, 2308614486947, 2304395381640, 2298805805938,
    2291831403637, 2283452905200, 2273646785930, 2262385921129, 2249640237669, 2235377360780, 2219563254169, 2202162850823,
    2183140671062, 2162461423589, 2140090584484, 2115994948272, 2090143144411, 2062506111741, 2033057522645, 2001774147814,
    1968636151546, 1933627306339, 1896735114060, 1857950818878, 1817269294262, 1774688782103, 1730210455759, 1683837769561,
    1635575543438, 1585428710590, 1533400625179, 1479490780324, 1423691714586, 1365984767066, 1306334130485, 1244678238929,
    1180916671846, 1114888987213, 1046338498509, 974848637262, 899735429011, 819895533227, 733718192485, 639613599854,
    354047578974, 570010745450, 747743031446, 899570199442, 1031934535936, 1148804842849, 1252881323390, 1346123436542,
    1430020306849, 1505744177560, 1574243825889, 1636304491033, 1692587941539, 1743660175492, 1790011107864, 1832068895577,
    1870210578244, 1904770131907, 1936044672603, 1964299315070, 1989771039329, 2012671814985, 2033191162729, 2051498283697,
    2067743853250, 2082061551737, 2094569387787, 2105370857574, 2114555974711, 2122202198903, 2128375286361, 2133130080717,
    2136511259322, 2138554046382, 2139284901296, 2138722188149, 2136876830500, 2133752954453, 2129348522192, 2123655957737,
    2116662766265, 2108352148035, 2098703607507, 2087693557802, 2075295920055, 2061482716623, 2046224656415, 2029491709919,
    2011253670770, 1991480700002, 1970143848370, 1947215551455, 1922670091548, 1896484019607, 1868636529878, 1839109779023,
    1807889140715, 1774963385640, 1740324775469, 1703969057507, 1665895344068, 1626105856761, 1584605510199, 1541401301162,
    1496501456631, 1449914275239, 1401646568504, 1351701565753, 1300076081032, 1246756632858, 1191714015695, 1134895446214,
    1076212629049, 1015522478485, 952594147214, 887051147211, 818273661858, 745260746170, 666551317873, 580706837294,
    329195472800, 529805788019, 694772323617, 835590709942, 958273701538, 1066527180924, 1162872927286, 1249140798133,
    1326721028288, 1396707501836, 1459985029616, 1517285377864, 1569224752646, 1616329729445, 1659055691311, 1697800250412,
    1732913220640, 1764704167189, 1793448222409, 1819390641136, 1842750426021, 1863723257304, 1882483895630, 1899188180840,
    1913974717755, 1926966317414, 1938271246224, 1947984323934, 1956187902874, 1962952754429, 1968338883566, 1972396287867,
    1975165673808, 1976679139829, 1976960833270, 1976027586367, 1973889535192, 1970550724574, 1966009701426, 1960260098487,
    1953291210076, 1945088561016, 1935634469469, 1924908603844, 1912888533443, 1899550271844, 1884868811457, 1868818647003,
    1851374285043, 1832510736042, 1812203984808, 1790431434530, 1767172319018, 1742408077127, 1716122682740, 1688302922983,
    1658938616605, 1628022763494, 1595551615089, 1561524653737, 1525944466653, 1488816496599, 1450148646247, 1409950705460,
    1368233559253, 1325008117014, 1280283877954, 1234067009146, 1186357752854, 1137146882112, 1086410748792, 1034104126330,
    980149341233, 924418726003, 866704626552, 806666792456, 743743677473, 677027548569, 605193620325, 526940664148,
    305833027897, 492034045042, 645034836957, 775546410572, 889174970780, 989377313159, 1078506102551, 1158268355927,
    1229960613330, 1294602569493, 1353018532268, 1405889749564, 1453789438626, 1497207030592, 1536565418548, 1572233517553,
    1604535599791, 1633758362993, 1660156376357, 1683956346557, 1705360513283, 1724549394032, 1741684036321, 1756907892850,
    1770348405206, 1782118360537, 1792317070495, 1801031410717, 1808336750911, 1814297799244, 1818969379640, 1822397156393,
    1824618317082, 1825662222132, 1825551027298, 1824300283923, 1821919520769, 1818412810549, 1813779323708, 1808013871576,
    1801107440538, 1793047718430, 1783819613867, 1773405768700, 1761787063249, 1748943113421, 1734852758230, 1719494535685,
    1702847144413, 1684889887851, 1665603097247, 1644968529178, 1622969732741, 1599592381041, 1574824561038, 1548657015199,
    1521083327759, 1492100047504, 1461706737897, 1429905943847, 1396703062193, 1362106099810, 1326125298511, 1288772598909,
    1250060904950, 1210003095230, 1168610703898, 1125892158904, 1081850411101, 1036479698863, 989761033946, 941655683163,
    892095276733, 840965846855, 788080561181, 733131930846, 675611317812, 614695802825, 549184649892, 477901220405,
    283901968316, 456597181156, 598396210770, 719269735784, 824439865409, 917127860478, 999526406900, 1073226318098,
    1139435535593, 1199103649021, 1252997848111, 1301751742539, 1345898062373, 1385891302530, 1422123839627, 1454937672484,
    1484633150594, 1511475584536, 1535700339826, 1557516827760, 1577111682653, 1594651331130, 1610284101717, 1624141983079,
    1636342111222, 1646988046092, 1656170883630, 1663970238864, 1670455127615, 1675684768312, 1679709320474, 1682570572643,
    1684302589568, 1684932326151, 1684480214015, 1682960725298, 1680382917470, 1676750962261, 1672064661293, 1666319950493,
    1659509394912, 1651622675078, 1642647065568, 1632567905935, 1621369063692, 1609033388468, 1595543156026, 1580880500252,
    1565027830750, 1547968233182, 1529685848969, 1510166230515, 1489396667613, 1467366480224, 1444067272331, 1419493141023,
    1393640834365, 1366509850849, 1338102472202, 1308423719957, 1277481224176, 1245284989819, 1211847041977, 1177180924760,
    1141301019197, 1104221631254, 1065955779971, 1026513583852, 985900094380, 944112344791, 901135237760, 856935612770,
    811453249059, 764586355262, 716166795673, 665916699494, 613375455453, 557797283474, 498094293811, 433202849971,
    263342096505, 423394223421, 554719171758, 666590225163, 763867234267, 849549137559, 925677560601, 993733594799,
    1054841556916, 1109884911970, 1159577023886, 1204506658838, 1245168481009, 1281984180703, 1315317518266, 1345485286763,
    1372765464399, 1397403389984, 1419616522540, 1439598171074, 1457520464884, 1473536756704, 1487783597400, 1500382383657,
    1511440753822, 1521053788341, 1529305057643, 1536267550271, 1542004506488, 1546570176794, 1550010520287, 1552363854488,
    1553661465555, 1553928185845, 1553182944338, 1551439294376, 1548705922392, 1544987140645, 1540283366455, 1534591589924,
    1527905831663, 1520217591568, 1511516289247, 1501789696235, 1491024359664, 1479206016623, 1466319997964, 1452351619871,
    1437286561054, 1421111222984, 1403813070160, 1385380946949, 1365805367141, 1345078771925, 1323195751549, 1300153225472,
    1275950575247, 1250589723710, 1224075153129, 1196413853700, 1167615191983, 1137690686220, 1106653671565, 1074518832472,
    1041301570841, 1007017165660, 971679660640, 935300387475, 897885987616, 859435722111, 819937727797, 779363621115,
    737660319659, 694736858660, 650441894863, 604524333292, 556567147525, 505894687808, 451521670362, 392486911541,
    244092035835, 392322725198, 513865021663, 617336268455, 707255206504, 786411276038, 856703709157, 919510175490,
    975876198874, 1026622981642, 1072413250427, 1113793628733, 1151223049356, 1185092448281, 1215738792997, 1243455308470,
    1268499083759, 1291096835375, 1311449350257, 1329734968380, 1346112357290, 1360722758184, 1373691833095, 1385131207974,
    1395139781791, 1403804854150, 1411203111095, 1417401499268, 1422458011475, 1426422401433, 1429336841449, 1431236533691,
    1432150283282, 1432101039734, 1431106411926, 1429179160887, 1426327673863, 1422556422571, 1417866407942, 1412255593241,
    1405719326922, 1398250756198, 1389841231837, 1380480704302, 1370158110936, 1358861753465, 1346579664720, 1333299963046,
    1319011192479, 1303702646391, 1287364671890, 1269988951914, 1251568761561, 1232099194842, 1211577357628, 1190002522182,
    1167376238136, 1143702394186, 1118987223944, 1093239248241, 1066469144540, 1038689531703, 1009914654828, 980159949580,
    949441457616, 917775053003, 885175422108, 851654713205, 817220731479, 781874488519, 745606796201, 708393361430,
    670187356181, 630907446255, 590417374585, 548490252485, 504748597951, 458580494547, 409093910899, 355420517814,
    226089879492, 363279778783, 475694926169, 571336611385, 654402870485, 727486042644, 792351353804, 850279150120,
    902240836898, 948999085525, 991169061314, 1029257845530, 1063690882535, 1094830319615, 1122988075749, 1148435371177,
    1171409817942, 1192120793552, 1210753584624, 1227472635917, 1242424139946, 1255738134685, 1267530230207, 1277903052585,
    1286947470293, 1294743651782, 1301361990863, 1306863927666, 1311302686460, 1314723946868, 1317166461145, 1318662627342,
    1319239025982, 1318916926359, 1317712767333, 1315638616636, 1312702611979, 1308909386623, 1304260481590, 1298754746215,
    1292388728304, 1285157054748, 1277052803087, 1268067864100, 1258193295146, 1247419663626, 1235737379540, 1223137015798,
    1209609614555, 1195146977518, 1179741937808, 1163388610655, 1146082619842, 1127821296512, 1108603846584, 1088431482665,
    1067307515905, 1045237402678, 1022228740238, 998291204470, 973436421336, 947677761476, 921030044152, 893509131988,
    865131390799, 835912978224, 805868909053, 775011821362, 743350330789, 710886799849, 677614241006, 643511860357,
    608538311509, 572620831119, 535636719260, 497380970743, 457511974017, 415475710674, 370464863777, 321695229906,
    209273751477, 336162886661, 440071018758, 528421639521, 605111698979, 672548376007, 732370976520, 785768403550,
    833642448928, 876700845781, 915514155038, 950552411090, 982209718048, 1010821313326, 1036675731434, 1060023676456,
    1081084625509, 1100051834602, 1117096199797, 1132369285836, 1146005741250, 1158125255911, 1168834173551, 1178226841344,
    1186386757102, 1193387559126, 1199293892622, 1204162178444, 1208041304184, 1210973252825, 1212993680638, 1214132453367,
    1214414147783, 1213858524265, 1212480974995, 1210292951468, 1207302374390, 1203514028415, 1198929943729, 1193549766025,
    1187371116020, 1180389939300, 1172600846914, 1163997446811, 1154572665864, 1144319061912, 1133229124923, 1121295566069,
    1108511593173, 1094871170707, 1080369262191, 1065002052571, 1048767147844, 1031663748919, 1013692796375, 994857082494,
    975161326475, 954612208327, 933218356185, 910990280921, 887940250521, 864082094736, 839430927599, 814002771032,
    787814056328, 760880970667, 733218601491, 704839810025, 675753731857, 645963747716, 615464669424, 584238693809,
    552249280890, 519431299147, 485674235342, 450792868132, 414478116729, 376228540665, 335313748786, 291025729537,
    193582285913, 310870701888, 406857333869, 488424458035, 559186741711, 621377666176, 676518386304, 725712012561,
    769795050268, 809423741574, 845126876441, 877339829639, 906427416543, 932699755731, 956423580684, 977830493321,
    997123108531, 1014479713466, 1030057862495, 1043997198090, 1056421701287, 1067441516771, 1077154457082, 1085647262170,
    1092996670379, 1099270342685, 1104527671769, 1108820500339, 1112193767134, 1114686094605, 1116330328988, 1117154041084,
    1117179994305, 1116426585218, 1114908260825, 1112635916021, 1109617274038, 1105857252161, 1101358314528, 1096120813434,
    1090143320200, 1083422946306, 1075955655194, 1067736564819, 1058760240732, 1049020979202, 1038513079561, 1027231104721,
    1015170128489, 1002325968056, 988695399773, 974276356047, 959068100948, 943071381848, 926288554157, 908723675906,
    890382568580, 871272840181, 851403865835, 830786720487, 809434056920, 787359920591, 764579490092, 741108728115,
    716963921942, 692161083748, 666715168052, 640639044086, 613942130665, 586628551450, 558694579510, 530124965814,
    500887386964, 470923511002, 440133782826, 408350867018, 375295178587, 340513007028, 303343786030, 263148487670,
    178955031130, 287303648390, 375920583902, 451181785291, 516437606270, 573758800641, 624555813081, 669851374075,
    710420845388, 746872275947, 779695391894, 809293185933, 836003138823, 860111953525, 881866065853, 901479315891,
    919138660817, 935008508079, 949234059774, 961943937796, 973252278901, 983260434312, 992058370816, 999725844008,
    1006333395815, 1011943215372, 1016609893345, 1020381092183, 1023298149195, 1025396625249, 1026706808890, 1027254183539,
    1027059863807, 1026141005734, 1024511194889, 1022180815486, 1019157403109, 1015445983133, 1011049396526, 1005968614315,
    1000203041696, 993750812436, 986609073946, 978774263095, 970242372611, 961009207600, 951070631516, 940422800603,
    929062385632, 916986779480, 904194288885, 890684308461, 876457474844, 861515798594, 845862771263, 829503444742,
    812444479715, 794694159619, 776262365982, 757160510227, 737401415912, 716999143762, 695968749416, 674325960257,
    652086752367, 629266800771, 605880764341, 581941349098, 557458066223, 532435556134, 506871269288, 480752136441,
    454049535629, 426711196623, 398647420817, 369707043118, 339637217028, 308027546284, 274280819037, 237820444835,
    165332785060, 265364431942, 347130794502, 416534677893, 476679247857, 529482999911, 576252774581, 617936092063,
    655251126072, 688760878323, 718918590876, 746097041863, 770608234480, 792717072321, 812651118035, 830607718072,
    846759309921, 861257448765, 874235916119, 885813160504, 896094245597, 905172430623, 913130472885, 920041718082,
    925971027251, 930975577733, 935105565866, 938404831925, 940911422706, 942658103433, 943672827956, 943979174264,
    943596750857, 942541578434, 940826450494, 938461275774, 935453404916, 931807943274, 927528051411, 922615234488,
    917069621423, 910890234445, 904075249388, 896622246814, 888528453833, 879790976233, 870407020314, 860374103586,
    849690253288, 838354191448, 826365505007, 813724799334, 800433833232, 786495633354, 771914585728, 756696501852,
    740848656534, 724379794299, 707300100676, 689621133988, 671355712263, 652517748374, 633122024385, 613183892763,
    592718887397, 571742220116, 550268127831, 528309019383, 505874346387, 482969081659, 459591615661, 435730738392,
    411361079410, 386435775854, 360873997488, 334539198710, 307202767056, 278493600281, 247871948230, 214817715361,
    152657868383, 244958452369, 320361812084, 384329104146, 439732587488, 488348464586, 531386740248, 569724649061,
    604026943461, 634814571752, 662506744414, 687448083233, 709926875066, 730187755021, 748440760115, 764867941271,
    779628289939, 792861476819, 804690738670, 815225144893, 824561406348, 832785342014, 839973087002, 846192103450,
    851502041322, 855955483459, 859598600033, 862471731099, 864609911228, 866043346867, 866797854649, 866895267101,
    866353810843, 865188461397, 863411277920, 861031720568, 858056952686, 854492129608, 850340675491, 845604549282,
    840284500669, 834380316566, 827891058482, 820815290876, 813151300382, 804897305598, 796051656886, 786613025483,
    776580580978, 765954156044, 754734397137, 742922899661, 730522325954, 717536504242, 703970506538, 689830703247,
    675124791969, 659861797690, 644052041083, 627707071015, 610839556439, 593463131514, 575592185793, 557241588414,
    538426330840, 519161066246, 499459514000, 479333683204, 458792846853, 437842161263, 416480759230, 394699015857,
    372474419271, 349764933392, 326497709758, 302549420301, 277713412320, 251654218939, 223884187604, 193934325017,
    140874341634, 225994127075, 295491696927, 354416382013, 405424977075, 450160854472, 489743614543, 524984886270,
    556499579482, 584769431653, 610181948377, 633055545806, 653656461931, 672210511196, 688911478004, 703927248298,
    717404379214, 729471567321, 740242326433, 749817089352, 758284883949, 765724690872, 772206561129, 777792553236,
    782537532862, 786489866083, 789692029075, 792181151176, 793989504059, 795144946741, 795671333980, 795588893971,
    794914580067, 793662400311, 791843727858, 789467594786, 786540971338, 783069032245, 779055411446, 774502446250,
    769411411702, 763782745701, 757616265193, 750911373561, 743667259123, 735883084472, 727558166222, 718692144494,
    709285141371, 699337907320, 688851954454, 677829675326, 666274445796, 654190710357, 641584048122, 628461217500,
    614830177360, 600700082172, 586081248227, 570985087458, 555424004543, 539411251772, 522960734348, 506086756143,
    488803691977, 471125566641, 453065512152, 434635061652, 415843218066, 396695202256, 377190725492, 357321513826,
    337067570680, 316391171371, 295226653453, 273462638949, 250912370129, 227272687205, 202103154613, 174980989270,
    129928172196, 208383135386, 272403014258, 326653496455, 373590528429, 414733618562, 451118060049, 483494314078,
    512430840694, 538372860248, 561678376812, 582641446793, 601507835883, 618485905594, 633754389237, 647468073679,
    659762034225, 670754848439, 680551076381, 689243205473, 696913199421, 703633751588, 709469319435, 714476994086,
    718707243816, 722204559580, 725008023258, 727151813995, 728665664284, 729575274707, 729902694263, 729666671769,
    728882982696, 727564734943, 725722656431, 723365366814, 720499635230, 717130625603, 713262130746, 708896796220,
    704036334683, 698681731239, 692833440105, 686491572719, 679656077250, 672326909281, 664504193278, 656188374315,
    647380359329, 638081647082, 628294445803, 618021777401, 607267566936, 596036715951, 584335158082, 572169895199,
    559549012143, 546481667839, 532978060201, 519049361742, 504707622028, 489965632021, 474836743732, 459334636193,
    443473015189, 427265228883, 410723773610, 393859652245, 376681529244, 359194596227, 341399007790, 323287641152,
    304842715083, 286030358560, 266791380670, 247025207660, 226563102555, 205131186040, 182331800750, 157783937293,
    119767356646, 192040592491, 250983034743, 300903309710, 344070321506, 381888192748, 415313678581, 445040272301,
    471593194887, 495383697916, 516742367483, 535940644864, 553205312718, 568728570896, 582675235165, 595187997827,
    606391348250, 616394546554, 625293915945, 633174637171, 640112175320, 646173438321, 651417735860, 655897587407,
    659659414310, 662744141383, 665187726788, 667021634220, 668273258099, 668966309953, 669121172430, 668755225992,
    667883152371, 666517218034, 664667540343, 662342338565, 659548171501, 656290163171, 652572217704, 648397224345,
    643767253247, 638683742565, 633147677133, 627159758887, 620720568991, 613830721505, 606491008266, 598702534511,
    590466844641, 581786037387, 572662869504, 563100846994, 553104302751, 542678459362, 531829475700, 520564475761,
    508891558043, 496819783497, 484359139774, 471520478993, 458315425610, 444756249918, 430855701301, 416626793111,
    402082527873, 387235546688, 372097679609, 356679363049, 340988873714, 325031301239, 308807132706, 292310226239,
    275524753780, 258420291218, 240943477473, 223003507021, 204447962789, 185029494643, 164389188077, 142183785042,
    110342003484, 176885160902, 231123854531, 277034676485, 316712505350, 351454079924, 382143065907, 409419956641,
    433769767699, 455572189530, 475132358467, 492700748428, 508486565432, 522667066775, 535394220235, 546799569952,
    556997860723, 566089783425, 574164086937, 581299227370, 587564685233, 593022038554, 597725853583, 601724436855,
    605060480230, 607771621983, 609890941099, 611447397646, 612466229075, 612969310025, 612975481623, 612500854974,
    611559092641, 610161671175, 608318127175, 606036288900, 603322495107, 600181802437, 596618182428, 592634709029,
    588233737230, 583417073308, 578186136965, 572542115532, 566486110217, 560019274279, 553142942850, 545858754013,
    538168760610, 530075532141, 521582246003, 512692767196, 503411715516, 493744519147, 483697453441, 473277663536,
    462493169303, 451352850895, 439866412852, 428044324337, 415897732398, 403438344300, 390678273599, 377629842692,
    364305331616, 350716658589, 336874971297, 322790118323, 308469955088, 293919414018, 279139224342, 264124080165,
    248859877370, 233319277131, 217454171717, 201182587205, 184366883248, 166783738763, 148109314952, 128034459116,
    101604380674, 162839106329, 212722443612, 254922474193, 291372302916, 323268824457, 351427752763, 376440324597,
    398754213045, 418719820170, 436618690979, 452681888435, 467102370736, 480043604544, 491645719409, 502030002268,
    511302240308, 519555246808, 526870797361, 533321150838, 538970268836, 543874812266, 548084970422, 551645162065,
    554594637237, 556968000903, 558795674152, 560104304850, 560917136873, 561254344966, 561133340823, 560569054763,
    559574196582, 558159498422, 556333941996, 554104972067, 551478697722, 548460082722, 545053125906, 541261032486,
    537086376825, 532531257149, 527597442506, 522286512111, 516599987103, 510539454634, 504106684041, 497303734792,
    490133055736, 482597575138, 474700780806, 466446789588, 457840405370, 448887164617, 439593368421, 429966099836,
    420013225213, 409743377963, 399165922993, 388290899590, 377128940045, 365691160426, 353989018745, 342034133970,
    329838056670, 317411978213, 304766359584, 291910452194, 278851669505, 265594746001, 252140579988, 238484578341,
    224614160408, 210504751022, 196112977813, 181364851730, 166136109421, 150225187779, 133339992357, 115202171606,
    93508931770, 149828303711, 195680629535, 234447556160, 267911928265, 297177889895, 322998041230, 345917890111,
    366350466975, 384619030412, 400983289614, 415656368291, 428816234442, 440613654326, 451177872852, 460620755498,
    469039859788, 476520744631, 483138754587, 488960427601, 494044627528, 498443471983, 502203105492, 505364353911,
    507963286360, 510031704072, 511597570711, 512685395185, 513316575464, 513509709997, 513280881944, 512643920362,
    511610641670, 510191074083, 508393667195, 506225488498, 503692408292, 500799274160, 497550075971, 493948102150,
    489996087824, 485696355243, 481050946804, 476061750804, 470730620002, 465059482892, 459050447532, 452705897640,
    446028580577, 439021686754, 431688919884, 424034557442, 416063500578, 407781312651, 399194245480, 390309252236,
    381133985848, 371676781537, 361946621921, 351953082710, 341706256583, 331216652020, 320495062839, 309552402517,
    298399495044, 287046810473, 275504128131, 263780102554, 251881694979, 239813413138, 227576265852, 215166268175,
    202572187576, 189771926430, 176726382298, 163368785702, 149586981084, 135199101103, 119941770426, 103564444656,
    86012263614, 137782197684, 179905021442, 215496632991, 246200421233, 273034444725, 296692741017, 317678411356,
    336372389519, 353072816457, 368019226688, 381408199963, 393403907911, 404145450146, 413752085050, 422327030843,
    429960264779, 436730650341, 442707588695, 447952326440, 452519010459, 456455553649, 459804357015, 462602921102,
    464884370910, 466677912286, 468009233291, 468900860872, 469372480760, 469441226828, 469121944766, 468427433996,
    467368670932, 465955016126, 464194407339, 462093540217, 459658037944, 456892610965, 453801207692, 450387156891,
    446653302322, 442602130026, 438235888567, 433556702379, 428566678289, 423268005181, 417663046652, 411754426432,
    405545106260, 399038455801, 392238314119, 385149042153, 377775565537, 370123407051, 362198707897, 354008236877,
    345559386464, 336860154567, 327919110578, 318745343986, 309348393363, 299738152867, 289924752434, 279918406344,
    269729222720, 259366963315, 248840738217, 238158612984, 227327094713, 216350445328, 205229737752, 193961506623,
    182535714206, 170932485913, 159116571133, 147027728525, 134564760010, 121563622289, 107786912878, 93009181939,
    79073107549, 126633719879, 165306876577, 197962083543, 226113400041, 250699055604, 272358804096, 291556469539,
    308643292580, 323894214436, 337530172723, 349732532400, 360652806564, 370419407383, 379142441249, 386917159494,
    393826536950, 399943241466, 405331168866, 410046661752, 414139494370, 417653681714, 420628154636, 423097331375,
    425091607925, 426637783974, 427759437060, 428477254595, 428809331239, 428771437452, 428377263829, 427638644876,
    426565765183, 425167350358, 423450844645, 421422576818, 419087915614, 416451415748, 413516955369, 410287865620,
    406767052824, 402957113708, 398860443935, 394479340117, 389816095398, 384873088578, 379652866672, 374158220736,
    368392254671, 362358446675, 356060702929, 349503403024, 342691436577, 335630230402, 328325765546, 320784583378,
    313013779839, 305020986808, 296814339331, 288402427185, 279794228823, 270999025152, 262026289700, 252885550404,
    243586216320, 234137359676, 224547439403, 214823945897, 204972936785, 194998417073, 184901487553, 174679127614,
    164322360365, 153813308001, 143120196392, 132188688066, 120927500549, 109188716714, 96758414922, 83433782455,
    72652254765, 116319162883, 151801907546, 181741691728, 207532725742, 230039279665, 249850847508, 267394927663,
    282995343506, 296905661379, 309329730975, 320434977531, 330361342061, 339227464631, 347135016572, 354171881641,
    360414545104, 365929925759, 370776807609, 375006978674, 378666152118, 381794723233, 384428400922, 386598741936,
    388333608782, 389657566975, 390592233504, 391156585589, 391367236778, 391238685877, 390783543052, 390012736552,
    388935702823, 387560562248, 385894282315, 383942829705, 381711312487, 379204113404, 376425015056, 373377317600,
    370063949480, 366487571557, 362650674932, 358555672618, 354204985167, 349601120242, 344746746071, 339644758633,
    334298342341, 328711023955, 322886719355, 316829772766, 310544987944, 304037650794, 297313542793, 290378944534,
    283240628599, 275905840833, 268382268929, 260677996947, 252801444052, 244761285170, 236566350478, 228225499465,
    219747463518, 211140648415, 202412884252, 193571104549, 184620927288, 175566095862, 166407711250, 157143134662,
    147764333228, 138255225072, 128587176017, 118711189509, 108544955991, 97955145570, 86749057371, 74744289752,
    66712464365, 106778006744, 139310022601, 166738297198, 190346062197, 210929135615, 229030541164, 245044245374,
    259268823010, 271938218387, 283240652464, 293330841738, 302338182103, 310372300882, 317527057918, 323883496200,
    329512066487, 334474337678, 338824335660, 342609609232, 345872092515, 348648813461, 350972484469, 352872001511,
    354372871374, 355497581771, 356265925468, 356695287023, 356800898761, 356596071167, 356092401795, 355299965939,
    354227491661, 352882521288, 351271561062, 349400220340, 347273341469, 344895121252, 342269224758, 339398892080,
    336287038504, 332936348467, 329349363572, 325528564833, 321476449244, 317195600713, 312688755290, 307958860586,
    303009129198, 297843085900, 292464608298, 286877960591, 281087820034, 275099295617, 268917938441, 262549743184,
    256001139962, 249278975777, 242390484575, 235343244722, 228145122327, 220804198402, 213328677067, 205726770984,
    198006558586, 190175805355, 182241737906, 174210754453, 166088047108, 157877098131, 149578988201, 141191407789,
    132707166521, 124111800619, 115379514837, 106466146913, 97297508679, 87753464350, 77660485726, 66854566283,
    61218339610, 97952687677, 127754981460, 152859334595, 174446298503, 193248413988, 209765817212, 224361607389,
    237311202936, 248830637440, 259093932928, 268244284173, 276401348442, 283666390910, 290126001319, 295854845069,
    300917742368, 305371269158, 309265011242, 312642562922, 315542334630, 317998215908, 320040127415, 321694486758,
    322984606626, 323931039092, 324551876639, 324863018001, 324878405070, 324610235764, 324069156715, 323264438806,
    322204138035, 320895243640, 319343815111, 317555109356, 315533699107, 313283583405, 310808290885, 308110976418,
    305194511572, 302061569223, 298714702597, 295156418919, 291389247758, 287415804129, 283238846305, 278861328261,
    274286446605, 269517681786, 264558833334, 259414048828, 254087846235, 248585129212, 242911194917, 237071733798,
    231072820757, 224920896984, 218622741586, 212185431965, 205616291555, 198922823102, 192112625015, 185193287348,
    178172262541, 171056703959, 163853262114, 156567823787, 149205171950, 141768532368, 134258951040, 126674404285,
    119008456533, 111248105390, 103370126383, 95334737168, 87075103942, 78483026569, 69402296185, 59685476923,
    56136162462, 89788287595, 117063931899, 140016212337, 159730771304, 176881753585, 191929824264, 205209796209,
    216975996642, 227428258037, 236727830788, 245007241224, 252377087840, 258930829551, 264748256288, 269898063214,
    274439798634, 278425364711, 281900193094, 284904180541, 287472444893, 289635944831, 291421995123, 292854700702,
    293955326997, 294742619631, 295233083435, 295441228412, 295379788553, 295059918113, 294491368957, 293682651847,
    292641183962, 291373424499, 289884999829, 288180819444, 286265183669, 284141883950, 281814296389, 279285469047,
    276558203455, 273635130649, 270518782013, 267211655068, 263716274362, 260035247470, 256171316122, 252127402381,
    247906649767, 243512459143, 238948519170, 234218831064, 229327727356, 224279884297, 219080327523, 213734430522,
    208247905364, 202626785083, 196877396954, 191006325719, 185020365537, 178926459043, 172731621310, 166442845620,
    160066986687, 153610615079, 147079833751, 140480043394, 133815636724, 127089590984, 120302908362, 113453815819,
    106536557615, 99539455774, 92441619350, 85207240829, 77776153229, 70050959568, 61891097826, 53164054832,
    51433666629, 82232102421, 107166759393, 128123436448, 146100168380, 161717349890, 175399493540, 187455703404,
    198121329151, 207581810907, 215986512314, 223458001219, 230098386120, 235993794752, 241217625480, 245832961144,
    249894396212, 253449444148, 256539639158, 259201412042, 261466796859, 263364009310, 264917926704, 266150491550,
    267081055242, 267726674193, 268102367810, 268221345521, 268095208387, 267734129629, 267147017468, 266341662951,
    265324874917, 264102603815, 262680055773, 261061798039, 259251856733, 257253807662, 255070860807, 252705939003,
    250161751196, 247440860616, 244545748093, 241478870702, 238242715852, 234839850867, 231272968085, 227544925405,
    223658782214, 219617830551, 215425621326, 211085985392, 206603049188, 201981244687, 197225313274, 192340303185,
    187331560032, 182204709877, 176965634194, 171620435881, 166175395241, 160636914500, 155011448875, 149305421455,
    143525117977, 137676555892, 131765319577, 125796349744, 119773669202, 113700017322, 107576347939, 101401110968,
    95169167523, 88870045977, 82484981526, 75981784055, 69306342491, 62371051138, 55049494154, 47222600905,
    47079709638, 75233004863, 97995113980, 117097291087, 133456881263, 147645043252, 160053488548, 170968326878,
    180608386017, 189145575717, 196718111106, 203439178458, 209402871244, 214688390557, 219363096238, 223484772136,
    227103339983, 230262178313, 232999153623, 235347438792, 237336172192, 238990996081, 240334502476, 241386607326,
    242164868509, 242684759326, 242959906316, 243002298172, 242822470962, 242429673687, 241832017364, 241036610129,
    240049680358, 238876689406, 237522435260, 235991148164, 234286579069, 232412081625, 230370688286, 228165180998,
    225798156861, 223272089057, 220589383286, 217752429875, 214763651691, 211625547906, 208340733640, 204911975461,
    201342222667, 197634634238, 193792601326, 189819765087, 185720029647, 181497569937, 177156834122, 172702540259,
    168139666814, 163473436538, 158709293143, 153852870039, 148909950171, 143886415686, 138788185679, 133621139559,
    128391022546, 123103328287, 117763151307, 112374998581, 106942544225, 101468302495, 95953178401, 90395824194,
    84791666502, 79131340686, 73398030548, 67562853829, 61577221362, 55362427431, 48804873253, 41797623666,
    43043762026, 68740424261, 89480827471, 106853681015, 121702333301, 134553303702, 145769143413, 155616604286,
    164298676129, 171974498871, 178771713183, 184794588601, 190129595673, 194849349609, 199015474101, 202680725950,
    205890600660, 208684566122, 211097025342, 213158078981, 214894138109, 216328423621, 217481378936, 218371015591,
    219013206384, 219421937004, 219609524466, 219586808661, 219363321904, 218947440232, 218346519416, 217567017997,
    216614609217, 215494283312, 214210441374, 212766981766, 211167379884, 209414761919, 207511973166, 205461641318,
    203266235102, 200928118547, 198449601098, 195832983761, 193080601382, 190194861132, 187178277236, 184033501919,
    180763352534, 177370834777, 173859161870, 170231769571, 166492326814, 162644741777, 158693163118, 154641976091,
    150495793206, 146259439008, 141937928493, 137536438492, 133060271214, 128514808794, 123905457315, 119237578113,
    114516403271, 109746930832, 104933793229, 100081089390, 95192166194, 90269327089, 85313431385, 80323319817,
    75294944823, 70219968577, 65083377186, 59859337405, 54504330081, 48947788156, 43087790517, 36828444659,
    39295034356, 62702549428, 81553083479, 97304274550, 110732295528, 122324169298, 132419250135, 141265027826,
    149049426971, 155919365516, 161992343949, 167364077796, 172113729273, 176307607811, 180001854579, 183244431147,
    186076619566, 188534172496, 190648208612, 192445920073, 193951139619, 195184801665, 196165322456, 196908917760,
    197429871802, 197740767710, 197852687218, 197775385513, 197517445743, 197086416681, 196488936268, 195730843190,
    194817278185, 193752776464, 192541352348, 191186577015, 189691650115, 188059465847, 186292673999, 184393736375,
    182364978924, 180208639859, 177926913966, 175521993278, 172996104210, 170351541252, 167590697241, 164716090209,
    161730386790, 158636422102, 155437216016, 152135985693, 148736154229, 145241355228, 141655433098, 137982438816,
    134226620870, 130392411030, 126484404506, 122507333939, 118466036490, 114365413045, 110210378156, 106005798824,
    101756419346, 97466768313, 93141041967, 88782955462, 84395549306, 79980931230, 75539920947, 71071540234,
    66572239425, 62034647682, 57445441356, 52781634652, 48004422360, 43050773394, 37829556648, 32255180643,
    35800829817, 57062841520, 74132881379, 88349044416, 100428111499, 110828508787, 119864845762, 127766128809,
    134705691454, 140818591975, 146212490683, 150974810896, 155177643188, 158881209718, 162136372864, 164986489503,
    167468806162, 169615525779, 171454635854, 173010560928, 174304684203, 175355770595, 176180314731, 176792831176,
    177206099666, 177431374893, 177478568024, 177356405386, 177072568485, 176633818564, 176046108209, 175314681975,
    174444167584, 173438658969, 172301792166, 171036814888, 169646650467, 168133956715, 166501180167, 164750606097,
    162884404607, 160904673043, 158813474954, 156612875721, 154304974997, 151891936017, 149376011825, 146759568424,
    144045104836, 141235270011, 138332876525, 135340910950, 132262540787, 129101117799, 125860177577, 122543435126,
    119154776215, 115698244210, 112178021996, 108598408517, 104963789296, 101278600086, 97547282439, 93774229546,
    89963719922, 86119835486, 82246358977, 78346643273, 74423441415, 70478679951, 66513146857, 62526043000,
    58514300269, 54471476658, 50385865605, 46237196674, 41991148030, 37591852013, 32958502765, 28015810518,
    32523147589, 51752712924, 67121466994, 79861029867, 90650875600, 99914948014, 107943933216, 114948663452,
    121088090093, 126485585032, 131239127684, 135428003778, 139117385466, 142361559655, 145206259557, 147690382896,
    149847280496, 151705738277, 153290737113, 154624049651, 155724716079, 156609429028, 157292849489, 157787869799,
    158105835477, 158256734729, 158249362186, 158091461851, 157789853059, 157350542365, 156778823644, 156079368180,
    155256306184, 154313300870, 153253616013, 152080177759, 150795631293, 149402392883, 147902697729, 146298643959,
    144592233063, 142785407012, 140880082223, 138878180543, 136781657353, 134592526857, 132312884623, 129944927371,
    127490970012, 124953459904, 122334988261, 119638298636, 116866292389, 114022031000, 111108735093, 108129779996,
    105088687621, 101989114417, 98834835082, 95629721610, 92377717142, 89082803880, 85748964036, 82380132372,
    78980138267, 75552634304, 72101007034, 68628263478, 65136883718, 61628624513, 58104249037, 54563138205,
    51002698718, 47417400891, 43797126578, 40124279081, 36368977462, 32482546814, 28394908285, 24042855455,
    29411235894, 46675426896, 60375283183, 71684773115, 81228961987, 89398402387, 96459847533, 102605866620,
    107980966164, 112696806942, 116841698840, 120486831632, 123690523974, 126501208895, 128959582212, 131100179624,
    132952554761, 134542173432, 135891103040, 137018552292, 137941300203, 138674042335, 139229674419, 139619528068,
    139853569346, 139940568182, 139888244584, 139703396136, 139392010198, 138959363439, 138410110739, 137748365070,
    136977769639, 136101563317, 135122640188, 134043603900, 132866817383, 131594448399, 130228511302, 128770905342,
    127223449767, 125587915933, 123866056621, 122059632669, 120170437045, 118200316423, 116151190328, 114025067847,
    111824061932, 109550401258, 107206439600, 104794662668, 102317692321, 99778288062, 97179345688, 94523892966,
    91815082146, 89056179115, 86250548909, 83401637242, 80512947602, 77588013274, 74630363426, 71643482042,
    68630757946, 65595423385, 62540477512, 59468589362, 56381972231, 53282216843, 50170062375, 47045067747,
    43905111177, 40745576191, 37557954020, 34327408039, 31028778751, 27621419628, 24048333758, 20264501229,
    26384819988, 41670080349, 53732091352, 63641055780, 71969857014, 79075147344, 85199177155, 90515834713,
    95154897995, 99216137277, 102778092627, 105903816242, 108644773931, 111043574806, 113135926501, 114952063520,
    116517809113, 117855377725, 118983991174, 119920359375, 120679061397, 121272852335, 121712914265, 122009064538,
    122169931077, 122203101792, 122115253410, 121912263699, 121599310111, 121180957160, 120661234341, 120043706027,
    119331534462, 118527536765, 117634236704, 116653911823, 115588636451, 114440320989, 113210747839, 111901604252,
    110514512342, 109051056455, 107512808064, 105901348311, 104218288293, 102465287173, 100644068168, 98756432422,
    96804270807, 94789573606, 92714438082, 90581073863, 88391806103, 86149076328, 83855440878, 81513566827,
    79126225237, 76696281572, 74226683043, 71720442595, 69180619154, 66610293608, 64012539796, 61390389498,
    58746789983, 56084552043, 53406285538, 50714318106, 48010590565, 45296518993, 42572806883, 39839177660,
    37093971039, 34333494091, 31550927861, 28734487764, 25864627841, 22911243942, 19837039876, 16630723828,
)
# fmt: on

if __name__ == "__main__":
    main()
