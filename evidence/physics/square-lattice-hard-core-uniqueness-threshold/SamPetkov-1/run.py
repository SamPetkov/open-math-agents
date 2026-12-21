#!/usr/bin/env python3
"""Certified two-sided rational enclosure for the uniqueness threshold lambda_u
of the hard-core lattice gas on Z^2.

Author: Samuil Petkov (SamPetkov)

Certifies the rigorous two-sided enclosure
    2893/1000 <= lambda_u <= 4549/1000   (i.e. [2.893, 4.549])
from scratch using 100% exact integer and fractions.Fraction arithmetic
(zero floating-point trust in any verification step):

Part I (Lower bound: uniqueness for all 0 < lambda <= 2893/1000):
  - Deletion-tree (Weitz) contraction over a finite local-geometry automaton
    tracking certainly-deleted walls, recent rear-diagonal sibling deletions,
    and certainly-available lattice sites up to Manhattan radius 4 (AVAIL_R4).
  - Exact verified bisimulation quotienting, exact outward-rounded integer
    knot tables, iterative message-interval narrowing, and entrywise exact
    contraction T(F) <= F over four contiguous activity bands covering (0, 2.893].

Part II (Upper bound: phase coexistence for all lambda >= 4549/1000):
  - Trimmed-component Peierls contour argument with exact symbolic polynomial
    verification of all global tailed-block cluster inequalities (for all
    lambda > 0) and exact shifted-polynomial monotonicity of all contour weight
    factors (for all lambda >= 4).
  - All-4-shift boundary-vacancy theorem (Lemma A1 & Theorem A2) combined with
    a 4-fold rotationally symmetric, per-shift pairwise vertex-disjoint
    multi-site cluster partition (1x2, 1x3, 1x4, L3, 2x2, P5, 2x3, T7, 2x4, T9)
    combined by geometric mean across all four shifts in both regimes.
  - Exact 24/21 forbidden-subword automaton (5,107,136 excluded words),
    unshared-VCV occupied-witness charges, radius-7 (15-letter) local windows
    packed collision-free into 30 bits, upward-rounded fourth-power transfer
    weights, directed-rounding int64 power iteration with explicit overflow
    guards, and exact rational tail bounds < 1/4 in both regimes.
"""

import gc
import json
import sys
from array import array
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil, isqrt

import numpy as np


def require(ok, msg="certificate failed"):
    if not ok:
        raise ArithmeticError(msg)


# =============================================================================
# PART I: LOWER BOUND (UNIQUENESS VIA AVAILABLE-SITE WEITZ-TREE CONTRACTION)
# =============================================================================

Z_SCALE = 500000
BLOCK = 1024

# Minimal useful known-available coordinate sets (excluding origin and
# shell1_rear, which `wall` tracks exactly): every coordinate is both
# forward-reachable from shell1_rear U shell2 and backward-reachable to shell2.
AVAIL_R3 = (
    (-2, -1), (-2, 0), (-2, 1),
    (-1, -2), (-1, 2),
    (0, -2), (0, 2),
    (1, -1), (1, 1),
)

AVAIL_R4 = (
    (-3, -1), (-3, 0), (-3, 1),
    (-2, -2), (-2, -1), (-2, 0), (-2, 1), (-2, 2),
    (-1, -3), (-1, -2), (-1, 2), (-1, 3),
    (0, -3), (0, -2), (0, 2), (0, 3),
    (1, -2), (1, -1), (1, 1), (1, 2),
    (2, -1), (2, 0), (2, 1),
)


def _build_lut(mapping, n_bits):
    """Precompute 8-bit chunk lookup tables for an exact linear bit-map."""
    luts = []
    for ch in range((n_bits + 7) // 8):
        base = ch * 8
        tbl = [0] * 256
        any_nz = False
        for b in range(8):
            dst = mapping.get(1 << (base + b), 0)
            if dst:
                any_nz = True
                step = 1 << b
                for m in range(step, 256, step * 2):
                    for k in range(m, m + step):
                        tbl[k] |= dst
        if any_nz:
            luts.append((base, tbl))
    return luts


def _apply_lut(x, luts):
    res = 0
    for shift, tbl in luts:
        b = (x >> shift) & 255
        if b:
            res |= tbl[b]
    return res


def lower_automaton(radius, budget, last, avail_pts):
    """Build exact local-geometry deletion-tree automaton tracking:
      - `wall`: certainly deleted sites (exact on shell 1 and rear diagonals)
      - `flag`: subset of rear diagonals deleted as earlier siblings of parent
      - `avail`: certainly available sites inside `avail_pts`
    """
    pitch = 2 * radius + 3
    n_bits = pitch * pitch

    def bit(x, y):
        return 1 << (x + radius + 1 + (y + radius + 1) * pitch)

    def expand(a):
        return (a << 1) | (a >> 1) | (a << pitch) | (a >> pitch)

    origin = bit(0, 0)
    points = [
        (x, y)
        for x in range(-radius, radius + 1)
        for y in range(-radius, radius + 1)
        if abs(x) + abs(y) <= radius
    ]
    mirror_lut = _build_lut({bit(x, y): bit(x, -y) for x, y in points}, n_bits)
    rear = bit(-1, 1) | bit(-1, -1)
    shell1_rear = bit(-1, 0) | bit(1, 0) | bit(0, 1) | bit(0, -1) | rear
    shell2 = [bit(x, y) for x, y in points if abs(x) + abs(y) == 2 and x >= 0]
    shell2_mask = sum(shell2)
    avail_box = sum(bit(x, y) for x, y in avail_pts if abs(x) + abs(y) <= radius)
    require(len(shell2) == 5 and min(radius, budget, last) >= 4)

    moves = []
    for u, v in ((1, 0), (0, 1), (0, -1)):
        table_w = {}
        table_a = {}
        for x, y in points:
            a = x * u + y * v - 1
            b = y * u - x * v
            if abs(a) + abs(b) <= radius:
                tb = bit(a, b)
                table_w[bit(x, y)] = tb
                if tb & avail_box:
                    table_a[bit(x, y)] = tb
        moves.append((bit(u, v), _build_lut(table_w, n_bits), _build_lut(table_a, n_bits)))

    crop_cache = {}

    def crop(wall, flag=0, avail=0):
        visible = crop_cache.get(wall)
        if visible is None:
            region = origin
            visible = 0
            for k in range(radius):
                region |= expand(region)
                visible |= region & wall
                region &= ~wall
                if visible.bit_count() >= (budget if k < 6 else last):
                    break
            visible |= wall & rear
            crop_cache[wall] = visible
        av = avail & avail_box & ~visible
        reflected = _apply_lut(visible, mirror_lut)
        if reflected < visible:
            return reflected, _apply_lut(flag, mirror_lut), _apply_lut(av, mirror_lut)
        if reflected == visible:
            rf = _apply_lut(flag, mirror_lut)
            ra = _apply_lut(av, mirror_lut)
            if (rf, ra) < (flag, av):
                return reflected, rf, ra
        return visible, flag, av

    ids, keys = {}, []
    cache, actions, scenarios = {}, [], {}
    cases, offsets = [], [0]

    def state(wall, flag=0, avail=0):
        key = crop(wall, flag, avail)
        sid = ids.get(key)
        if sid is None:
            sid = len(keys)
            ids[key] = sid
            keys.append(key)
        return sid

    def scenario(wall, av_resolved):
        ckey = (wall, av_resolved)
        sc = cache.get(ckey)
        if sc is not None:
            return sc
        removed = wall | origin
        av_cur = (av_resolved | (shell1_rear & ~wall)) & ~removed
        row = []
        for v, lw, la in moves:
            if not (removed & v):
                nextwall = _apply_lut(removed, lw)
                newrear = _apply_lut(removed & ~(wall | origin), lw) & rear
                nextav = _apply_lut(av_cur, la)
                row.append(state(nextwall, newrear, nextav))
                removed |= v
                av_cur &= ~v
        code = tuple(sorted(row) + [-1] * (3 - len(row)))
        sc = scenarios.get(code)
        if sc is None:
            sc = len(actions)
            scenarios[code] = sc
            actions.append(code)
        cache[ckey] = sc
        return sc

    # Root children: parent (-1,0) and any subset of rear diagonals (-1, +-1).
    for x in (0, 1):
        for y in (0, 1):
            state(bit(-1, 0) | x * bit(-1, 1) | y * bit(-1, -1), 0, 0)

    for wall, flag, av in keys:
        options = [wall]
        for t in shell2:
            if not ((wall | av) & t):
                options += [w | t for w in options]
        required = [expand(v) for v, _, _ in moves if wall & v]
        found = set()
        for w in options:
            if all(w & adj & ~flag for adj in required):
                av_res = av | (shell2_mask & ~w)
                cw, _, cav = crop(w, 0, av_res)
                found.add(scenario(cw, cav))
        require(bool(found))
        cases.extend(sorted(found))
        offsets.append(len(cases))

    return tuple(np.array(a, dtype=np.int32) for a in (actions, cases, offsets))


def _unique_rows(a):
    a = np.ascontiguousarray(a)
    code = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()
    _, first, grp = np.unique(code, return_index=True, return_inverse=True)
    return first, grp.astype(np.int32)


def collapse_automaton(data):
    """Quotient the automaton by bisimulation and certify exact edge coverage."""
    r, c, f = data
    n = len(f) - 1
    color = np.zeros(n + 1, dtype=np.int32)
    color[-1] = -1
    require(0 < n < 1000000 and 0 < len(c) < 32000000 and 0 < len(r) < 3000000)
    require(r.min() >= -1 and r.max() < n and c.min() >= 0 and c.max() < len(r))
    widths = np.diff(f)
    require(widths.max() <= 32)
    ix = np.arange(len(c)) - np.repeat(f[:-1], widths)
    row = np.repeat(np.arange(n), widths)
    old = 1
    while True:
        triples = np.sort(color[r], axis=1)
        choose, tr = _unique_rows(triples)
        a = np.full((n, widths.max()), -1, dtype=np.int32)
        a[row, ix] = tr[c]
        a.sort(axis=1)
        a[:, 1:][a[:, 1:] == a[:, :-1]] = -1
        a.sort(axis=1)
        reps, grp = _unique_rows(np.column_stack((color[:-1], a)))
        if old == len(reps):
            result = a[reps]
            sub = color[r[choose]]
            mapping = np.empty(old + 1, dtype=np.int32)
            mapping[color[reps]] = np.arange(old)
            mapping[-1] = -1
            counts = np.count_nonzero(result >= 0, axis=1)
            children = np.sort(mapping[sub], axis=1)
            require(np.array_equal(mapping[color[:-1]], grp))
            require(np.array_equal(np.sort(mapping[color[r]], axis=1), children[tr]))
            reduced = result[result >= 0]
            ranges = np.r_[0, np.cumsum(counts)].astype(np.int32)
            keys_k = np.repeat(np.arange(old, dtype=np.int64), counts) * len(children) + reduced
            require(np.all(keys_k[1:] > keys_k[:-1]))
            for start in range(0, len(c), 1 << 18):
                part = slice(start, start + (1 << 18))
                want = grp[row[part]].astype(np.int64) * len(children) + tr[c[part]]
                found = np.searchsorted(keys_k, want)
                require(np.max(found) < len(keys_k) and np.array_equal(keys_k[found], want))
            print(
                f"[lower] automaton raw={n} edges={len(c)} -> reduced={old} edges={len(reduced)} acts={len(children)}",
                file=sys.stderr,
                flush=True,
            )
            return children, reduced, ranges
        color[:-1] = grp
        old = len(reps)


def _group_by_width(data):
    rows, cases, offsets = data
    at = offsets[:-1]
    d = (rows >= 0).sum(1)[cases]
    degree = d[at]
    require(np.all(np.minimum.reduceat(d, at) == np.maximum.reduceat(d, at)))
    widths = np.diff(offsets)
    by_width = []
    for w in np.unique(widths):
        which = np.flatnonzero(widths == w)
        by_width.append((which, cases[at[which, None] + np.arange(w)]))
    return rows, by_width, degree


def _log_down(x):
    """Exact integer lower bound on Z_SCALE * log(x) with error < 2 scaled units."""
    def small(y):
        z = (y - 1) / (y + 1)
        return 2 * sum(z**k / k for k in range(1, 32, 2))

    require(x >= 1)
    n = 0
    while x >= 2:
        n += 1
        x /= 2
    require(n <= 16)
    return int((small(x) + n * small(Q(2))) * Z_SCALE)


def _lower_mesh(A, n, slopes):
    cutoff = [A / (1 + A) ** d for d in range(4)]
    odds = sorted(
        {A * k * k / (n * n) for k in range(1, n + 1) if A * k * k / (n * n) > cutoff[-1]}
        | set(cutoff)
    )
    starts = np.array([odds.index(y) for y in cutoff])
    h = np.array([_log_down(1 + x) for x in odds], dtype=np.int64)
    p = np.array([int(Z_SCALE * x / (1 + x)) for x in odds], dtype=np.int64)
    s = np.array([_log_down(A / x) for x in odds], dtype=np.int64)
    require(p.min() >= 15000 and h[-1] < 1500000 and s.max() < 4500000)
    require(np.all(np.diff(h) > 0))
    width = np.diff(h) + 2
    require(width.max() < 100000 and p.max() < Z_SCALE)
    w2 = width**2 * 8 // Z_SCALE + 1
    v = slopes.astype(np.int64)[:, None]
    beta = v * s + 2 * np.abs(v)
    curv = (
        np.maximum(beta[:, :-1], beta[:, 1:])
        + np.maximum(v, 0) * Z_SCALE**2 // p[:-1]
        + np.minimum(v, 0) * Z_SCALE**2 // (p[1:] + 1)
        + 1
    )
    return starts, h, p, s, w2, beta, curv


def _narrow_domains(data, degree, denominator, starts, h, s, rounds=6):
    edges, cases, offsets = data
    low = starts[degree].copy()
    high = np.full(len(low), len(h) - 1, dtype=np.int64)
    for _ in range(rounds):
        min_sum = np.append(h[low], 0)[edges].sum(axis=1)
        max_sum = np.append(h[high] + 2, 0)[edges].sum(axis=1)
        least = np.minimum.reduceat(min_sum[cases], offsets[:-1])
        most = np.maximum.reduceat(max_sum[cases], offsets[:-1])
        before = np.searchsorted(-s, -most, side="right") - 1
        after = np.searchsorted(-s * denominator, 2 * denominator - (denominator - 1) * least)
        low = np.maximum(low, before)
        high = np.minimum(high, after)
        require(np.all(low <= high))
    return low, high


def _warm_start(old, m, slopes, F, h, cut, prev, upper):
    if F is None:
        return np.maximum(-h[upper, None] * slopes, -h[cut, None] * slopes).astype(np.int32) + Z_SCALE * m
    right = np.searchsorted(prev * m, slopes * old, side="left").clip(1, len(prev) - 1)
    left = right - 1
    w = (slopes * old - prev[left] * m).astype(np.int64)
    div = ((prev[right] - prev[left]) * m).astype(np.int64)
    W = np.empty((len(F), len(slopes)), dtype=np.int32)
    for j in range(0, len(F), BLOCK):
        sub = slice(j, j + BLOCK)
        t = F[sub].astype(np.int64)
        W[sub] = (t[:, left] * (div - w) + t[:, right] * w) * m // (div * old)
    return W


def _child_sums(rows, by_width, F):
    X = np.vstack((F, np.zeros(F.shape[1], dtype=np.int32)))
    R_arr = np.empty((len(rows), F.shape[1]), dtype=np.int32)
    for j in range(0, len(rows), 16384):
        sub = slice(j, j + 16384)
        a, b, c = rows[sub].T
        R_arr[sub] = X[a] + X[b] + X[c]
    del X
    B = np.empty_like(F)
    for which, indices in by_width:
        for j in range(0, len(which), BLOCK):
            sub = slice(j, j + BLOCK)
            B[which[sub]] = R_arr[indices[sub]].max(axis=1)
    return B


def _choose_slopes(B, mid, slopes):
    length = len(mid) + 1
    change = np.searchsorted(-mid, np.diff(B, axis=1) // np.diff(slopes))
    flat = change + (length * np.arange(len(B)))[:, None]
    counts = np.bincount(flat.ravel(), minlength=len(B) * length)
    return np.cumsum(counts.reshape(len(B), length)[:, :-1], axis=1, dtype=np.int32)


def _bound_block(B, lo, hi, denominator, mid, slopes, curv, cells, p, w2, beta, h, lines):
    B += (np.maximum(-B, 0) + denominator - 1) // denominator
    k = _choose_slopes(B, mid, slopes)
    b = B[np.arange(len(B))[:, None], k].astype(np.int64)
    remainder = ((np.maximum(0, b + curv[k, cells]) * (Z_SCALE - p[:-1]) // Z_SCALE + 1) * w2 // (64 * Z_SCALE)) + 2

    def end(side):
        j = cells + side
        val = b + beta[k, j]
        return (val * p[j] + np.maximum(0, val)) // Z_SCALE + remainder

    G = np.zeros((len(B), len(h)), dtype=np.int64)
    G[:, :-1] = end(0)
    np.maximum(G[:, 1:], end(1), out=G[:, 1:])
    np.maximum(G, 0, out=G)
    require(G.max() < 1100000000)
    G[np.arange(len(h)) < lo[:, None]] = -1100000000
    G[np.arange(len(h)) > hi[:, None]] = -1100000000
    V = G.astype(np.int32)
    buf = np.empty_like(V)
    result = np.empty_like(B)
    for j, line in enumerate(lines):
        np.subtract(V, line, out=buf)
        result[:, j] = buf.max(axis=1)
    return result + (2 * np.abs(slopes) + 12)


def certify_lower_band(data, A, denominator, levels, init_state=None):
    """Find and strictly certify an exact integer concave potential table F with T(F) <= F."""
    rows, by_width, degree = _group_by_width(data)
    N = len(degree)
    old, F, prev = init_state if init_state is not None else (0, None, None)
    for n, m, rounds, freeze in levels:
        require(1 <= m <= 60 and 1 <= denominator <= 1024)
        slopes = np.arange(-2 * m, 4 * m + 1, dtype=np.int32)
        if m > 30:
            slopes = slopes[
                ((slopes >= -m // 6) & (slopes <= 3 * m // 2))
                | ((slopes >= -m // 2) & (slopes <= 2 * m) & (slopes % 2 == 0))
                | (slopes % 6 == 0)
            ]
        elif m > 8:
            slopes = slopes[
                ((slopes >= -m // 2) & (slopes <= 2 * m))
                | (slopes % 3 == 0)
                | (slopes == -2 * m)
                | (slopes == 4 * m)
            ]
        starts, h, p, s, w2, beta, curv = _lower_mesh(A, n, slopes)
        cut, upper = _narrow_domains(data, degree, denominator, starts, h, s)
        F = _warm_start(old, m, slopes, F, h, cut, prev, upper)
        prev = slopes
        old = m
        mid = ((s[1:] + s[:-1]) // 2).astype(np.int32)
        lines = (slopes[:, None] * h).astype(np.int32)
        cells = np.arange(len(h) - 1)
        for r in range(rounds):
            require(F.min() > -310000000 and F.max() < 310000000)
            B = _child_sums(rows, by_width, F)
            T = np.empty_like(F)
            for j in range(0, N, BLOCK):
                sub = slice(j, j + BLOCK)
                T[sub] = _bound_block(
                    B[sub], cut[sub], upper[sub], denominator, mid,
                    slopes, curv, cells, p, w2, beta, h, lines,
                )
            del B
            if np.all(T <= F):
                print(
                    f"[lower] CERTIFIED through {A} D={denominator} m={m} "
                    f"round={r + 1} min_slack={int((F - T).min())}",
                    file=sys.stderr,
                    flush=True,
                )
                return (old, F, prev)
            if r < freeze:
                F = (T * 2 + F) // 3 if (n > 90 and r < 9) else T
            else:
                F = np.maximum(F, T + 10)
            del T
    raise ArithmeticError(f"lower contraction failed at A={A}")


def verify_lower(target_lo):
    """Certify uniqueness simultaneously for all 0 < lambda <= target_lo."""
    low = Q(0)

    # Band 1: (0, 2.70] via R5 B6 AVAIL_R3 (2,217 reduced states)
    top1 = Q(27, 10)
    require(top1 > low and (1 + low) ** 1 >= (1 + top1) ** 0)
    d1 = collapse_automaton(lower_automaton(5, 6, 6, AVAIL_R3))
    certify_lower_band(d1, top1, 1, [(46, 7, 40, 18)])
    del d1
    gc.collect()
    low = top1

    # Band 2: [2.70, 2.83] via R6 B7 AVAIL_R3 (14,455 reduced states)
    top2 = Q(283, 100)
    require(top2 > low and (1 + low) ** 38 >= (1 + top2) ** 37)
    d2 = collapse_automaton(lower_automaton(6, 7, 7, AVAIL_R3))
    certify_lower_band(d2, top2, 38, [(46, 7, 20, 20), (96, 14, 30, 12)])
    del d2
    gc.collect()
    low = top2

    # Bands 3-4: reuse single R6 B7 AVAIL_R4 automaton (39,960 reduced states)
    d3 = collapse_automaton(lower_automaton(6, 7, 7, AVAIL_R4))
    top3 = Q(2875, 1000)
    require(top3 > low and (1 + low) ** 110 >= (1 + top3) ** 109)
    st3 = certify_lower_band(d3, top3, 110, [(46, 7, 20, 20), (112, 16, 36, 14)])
    low = top3
    require(target_lo > low and (1 + low) ** 280 >= (1 + target_lo) ** 279)
    certify_lower_band(d3, target_lo, 280, [(240, 40, 36, 14)], init_state=st3)
    low = target_lo
    del d3, st3
    gc.collect()
    require(low == target_lo)
    return low


# =============================================================================
# PART II: UPPER BOUND (PHASE COEXISTENCE VIA ALL-4-SHIFT PEIERLS CLUSTERS)
# =============================================================================

P_MAX = 24
N_MAX = 21
GRID_W = 33
Q_SHIFT = 23
Q_SCALE = 1 << Q_SHIFT
DC_DEPTH = 16
DC_REV = 11
WIN_RADIUS = 7

DX = (1, 0, -1, 0)
DY = (0, 1, 0, -1)
LEFT = ((0, 0), (-1, 0), (-1, -1), (0, -1))
RIGHT = ((0, -1), (0, 0), (-1, 0), (-1, -1))

TARGETS = {
    2: [(0, 1)],
    3: [(-2, 1), (-1, 2)],
    4: [(-3, -1), (-3, 0), (-3, 1), (-2, -2), (-2, 2)],
    5: [(0, -3), (-3, 0), (-2, -2), (-1, -3), (-3, -1)],
    6: [(0, -3), (1, -3), (-1, -3), (2, -2), (-2, -2), (3, -1), (-3, -1)],
    -3: [(0, -1), (-1, 0), (1, -1), (-1, 1)],
    -4: [(-1, -2), (-1, 2), (-2, 0), (-1, -1), (-1, 1), (-1, 0), (0, -2), (0, 2)],
    -5: [(-2, 1), (-1, 2), (-1, 1), (-2, -1), (1, 2), (-2, 0), (0, 2), (-1, -2), (2, 1)],
    -6: [(-1, 2), (1, 2), (0, 2), (-2, 1), (2, 1)],
    -7: [(1, 2), (2, 1)],
}


# --- Exact rational polynomial arithmetic for global monotonicity & cluster proofs ---

def _p_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _p_add(a, b):
    res = [Q(0)] * max(len(a), len(b))
    for i, x in enumerate(a):
        res[i] += x
    for i, y in enumerate(b):
        res[i] += y
    return _p_trim(res)


def _p_sub(a, b):
    res = [Q(0)] * max(len(a), len(b))
    for i, x in enumerate(a):
        res[i] += x
    for i, y in enumerate(b):
        res[i] -= y
    return _p_trim(res)


def _p_mul(a, b):
    res = [Q(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    res[i + j] += x * y
    return _p_trim(res)


def _p_pow(a, e):
    res = [Q(1)]
    base = list(a)
    while e > 0:
        if e & 1:
            res = _p_mul(res, base)
        base = _p_mul(base, base)
        e >>= 1
    return res


def _p_deriv(a):
    return _p_trim([a[i] * i for i in range(1, len(a))]) if len(a) > 1 else [Q(0)]


def _p_shift(a, c):
    res = [Q(0)]
    uc = [Q(c), Q(1)]
    pw = [Q(1)]
    for coeff in a:
        if coeff:
            res = _p_add(res, [x * coeff for x in pw])
        pw = _p_mul(pw, uc)
    return _p_trim(res)


def _cluster_poly(pts):
    all_nbrs = set()
    for vx, vy in pts:
        all_nbrs.update(((vx - 1, vy - 1), (vx, vy - 1), (vx - 1, vy), (vx, vy)))
    n_max = len(all_nbrs)
    poly = [Q(0)]
    n = len(pts)
    for mask in range(1 << n):
        nbrs = set()
        k = 0
        for i in range(n):
            if (mask >> i) & 1:
                k += 1
                vx, vy = pts[i]
                nbrs.update(((vx - 1, vy - 1), (vx, vy - 1), (vx - 1, vy), (vx, vy)))
        term = [Q(0)] * k + [Q(1)]
        term = _p_mul(term, _p_pow([Q(1), Q(1)], n_max - len(nbrs)))
        poly = _p_add(poly, term)
    return poly, n_max


def verify_global_cluster_lemmas():
    """Machine-verify exact symbolic polynomial inequalities for:
      1. Global tailed-block bounds P5, T7, T9 for ALL lambda > 0.
      2. Multiplier range (0, 1) and log-derivative bounds for ALL lambda >= 4,
         implying (1+lam) d/dlam log w_i(W) <= 1 - (135/1000)*p < 0 for all p > 24.
    """
    shapes = {
        "1x1": [(0, 0)],
        "1x2": [(0, 0), (1, 0)],
        "1x3": [(0, 0), (1, 0), (2, 0)],
        "1x4": [(0, 0), (1, 0), (2, 0), (3, 0)],
        "L3":  [(0, 0), (1, 0), (1, 1)],
        "2x2": [(0, 0), (1, 0), (0, 1), (1, 1)],
        "P5":  [(-1, 0), (0, 0), (1, 0), (0, 1), (1, 1)],
        "2x3": [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)],
        "T7":  [(-1, 0), (0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)],
        "2x4": [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1)],
        "T9":  [(-1, 0), (0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1)],
    }
    polys = {name: _cluster_poly(pts) for name, pts in shapes.items()}

    # 1. Tailed-block inequalities for ALL lambda > 0: d_lhs <= d_a * d_b / d_c
    for lhs, a, b, c in (("P5", "2x2", "L3", "1x2"), ("T7", "2x3", "L3", "1x2"), ("T9", "2x4", "L3", "1x2")):
        pl, nl = polys[lhs]
        pa, na = polys[a]
        pb, nb = polys[b]
        pc, nc = polys[c]
        require(nl + nc == na + nb)
        diff = _p_sub(_p_mul(pl, pc), _p_mul(pa, pb))
        require(all(x >= 0 for x in diff) and any(x > 0 for x in diff))

    # 2. Monotonicity & log-derivative upper bounds for ALL lambda >= 4 (u = lam - 4 >= 0)
    mult_specs = (
        ("d1",  (("1x1", 1),), Q(3, 125), Q(5, 2)),
        ("pb",  (("1x2", 1), ("1x1", -2)), Q(1, 100), Q(1, 1)),
        ("qb",  (("2x2", 1), ("1x2", -2)), Q(1, 50), Q(1, 2)),
        ("q23", (("2x3", 1), ("2x2", -1), ("1x2", -1)), Q(1, 50), Q(1, 2)),
        ("q24", (("2x4", 1), ("2x2", -2)), Q(1, 50), Q(1, 2)),
        ("l3",  (("L3", 1), ("1x1", -1), ("1x2", -1)), Q(1, 100), Q(1, 2)),
        ("l13", (("1x3", 1), ("1x2", -1), ("1x1", -1)), Q(1, 100), Q(1, 2)),
        ("l14", (("1x4", 1), ("1x2", -2)), Q(1, 100), Q(1, 2)),
    )
    total_pos_slope = Q(1, 4)  # from t^g with g <= p and (1+lam)(log t)' = 1/lam <= 1/4
    for _, factors, c_bound, max_exp_per_p in mult_specs:
        e_pow = 0
        q_poly = [Q(1)]
        r_poly = [Q(1)]
        for sname, exp in factors:
            p_c, n_c = polys[sname]
            e_pow += exp * n_c
            if exp > 0:
                r_poly = _p_mul(r_poly, _p_pow(p_c, exp))
            else:
                q_poly = _p_mul(q_poly, _p_pow(p_c, -exp))
        if e_pow >= 0:
            diff_lt1 = _p_sub(r_poly, _p_mul(_p_pow([Q(1), Q(1)], e_pow), q_poly))
        else:
            diff_lt1 = _p_sub(_p_mul(_p_pow([Q(1), Q(1)], -e_pow), r_poly), q_poly)
        lt1_u = _p_shift(diff_lt1, 4)
        require(all(x >= 0 for x in lt1_u) and any(x > 0 for x in lt1_u))

        den = _p_mul(q_poly, r_poly)
        qp = _p_deriv(q_poly)
        rp = _p_deriv(r_poly)
        num = _p_add([x * e_pow for x in den], _p_mul([Q(1), Q(1)], _p_sub(_p_mul(qp, r_poly), _p_mul(q_poly, rp))))
        num_u = _p_shift(num, 4)
        den_u = _p_shift(den, 4)
        slack_u = _p_sub([x * c_bound for x in den_u], num_u)
        require(all(x >= 0 for x in num_u) and all(x >= 0 for x in slack_u))
        total_pos_slope += max_exp_per_p * c_bound

    # Drift of (1+lam) d/dlam log w_i(W) <= 1 - (1/2 - total_pos_slope)*p < 0 for all p > P_MAX
    net_slope = Q(1, 2) - total_pos_slope
    require(net_slope > 0 and 1 - net_slope * (P_MAX + 1) < 0)
    print(
        f"[upper] symbolic global P5/T7/T9 + lam>=4 monotonicity verified (drift <= 1 - {net_slope}*p < 0)",
        file=sys.stderr,
        flush=True,
    )


def squarebit(x, y):
    require(-15 <= x <= 15 and -15 <= y <= 15)
    return 1 << (x + 16 + (y + 16) * GRID_W)


BOX = sum(squarebit(x, y) for y in range(-13, 14) for x in range(-13, 14))


def enclose(obstacles):
    f = BOX
    obstacles &= BOX
    while True:
        t = f & (f >> 1) & (f << 1)
        z = obstacles | (t & (t >> GRID_W) & (t << GRID_W))
        if z == f:
            return z
        f = z


def impossible(a, b, pos):
    if a & b:
        return True
    block = b | (b << 1)
    block |= block << GRID_W
    c = block & (block >> 1)
    if a & c & (c >> GRID_W):
        return True
    if pos:
        f = enclose(block)
        c = f & (f >> 1)
        return bool(a & c & (c >> GRID_W))
    return bool(b & enclose(a))


def _insert_ban_word(trie, s):
    v = 0
    for c in s[:-1]:
        u = trie[3 * v + c]
        if u == 0:
            u = len(trie) // 3
            require(u < (1 << 31) - 1)
            trie[3 * v + c] = u
            trie.extend((0, 0, 0))
        require(u > 0)
        v = u
    require(not trie[3 * v + s[-1]])
    trie[3 * v + s[-1]] = -1


def _complete_ac(raw_trie):
    trie = array("i", raw_trie)
    n_nodes = len(trie) // 3
    suffix = array("i", [0]) * n_nodes
    queue = array("i", [0])
    for v in queue:
        sv = suffix[v]
        v3 = 3 * v
        sv3 = 3 * sv
        for c in (0, 1, 2):
            u = trie[v3 + c]
            f = trie[sv3 + c] if v else 0
            if u > 0:
                require(f >= 0)
                suffix[u] = f
                queue.append(u)
            elif not u:
                trie[v3 + c] = f
    require(len(queue) == n_nodes)
    return trie


def build_ban_trie(words):
    trie = array("i", [0, 0, 0])
    require(trie.itemsize == 4)
    for s in words:
        _insert_ban_word(trie, s)
    return _complete_ac(trie)


def generate_bans():
    """Enumerate forbidden contour subwords up to length P_MAX (negative turn to N_MAX),
    maintaining a single persistent prefix trie to avoid redundant re-insertion.
    """
    neg = True

    @lru_cache(None)
    def branches(h, x, y, k):
        if abs(x) + abs(y) > h + 3 or (not neg and k + (h + 1) // 2 < 2):
            return ()
        result = []
        for c in (0, 1, 2):
            r = k + 1 - c
            d = r % 4
            if h == 1:
                if (r < 0 and not neg) or (x, y) not in TARGETS.get(r, ()):
                    continue
                more = (r > 0, x == -1 and y == 0 and d == 0)
            else:
                more = branches(h - 1, x + DX[d], y + DY[d], r)
                if not more:
                    continue
            u, v = LEFT[d]
            a = squarebit(x + u, y + v)
            u, v = RIGHT[d]
            b = squarebit(x + u, y + v)
            if c == 2:
                u, v = LEFT[k % 4]
                a |= squarebit(x + u, y + v)
            result.append((c, a, b, more))
        return result

    bans = []
    raw_trie = array("i", [0, 0, 0])
    require(raw_trie.itemsize == 4)
    imp = impossible
    ins = _insert_ban_word
    app = bans.append
    for n in range(2, P_MAX + 1):
        if n == N_MAX + 1:
            neg = False
            branches.cache_clear()
        word = bytearray(n)
        g = _complete_ac(raw_trie)
        last_i = n - 1
        new_start = len(bans)

        def visit(i, p, q, a, b):
            q3 = 3 * q
            for c, u, v, more in p:
                t = g[q3 + c]
                if t < 0:
                    continue
                if i == last_i and c < word[0]:
                    continue
                word[i] = c
                if i < last_i:
                    visit(i + 1, more, t, a | u, b | v)
                else:
                    s = bytes(word)
                    rev = s[::-1]
                    if rev < s:
                        continue
                    pos, repeat = more
                    if repeat or imp(a | u, b | v, pos):
                        app(s)
                        if rev > s:
                            app(rev)

        visit(0, branches(n, 0, 0, 0), 0, squarebit(-1, 0), squarebit(-1, -1))
        del g
        for s in bans[new_start:]:
            ins(raw_trie, s)
    branches.cache_clear()
    return bans, raw_trie


def extra_charges(words, depth=DC_DEPTH):
    forced = {(0, -1), (1, -1), (1, 0), (0, -2), (1, -2), (2, -1), (2, 0)}
    short_bt = build_ban_trie([s for s in words if len(s) <= depth])
    q0 = 0
    for c in (0, 2, 0):
        q0 = short_bt[3 * q0 + c]
        require(q0 >= 0)

    def visit(s, x, y, d, q):
        if len(s) >= depth or abs(x - 1) + abs(y) > depth - len(s) + 3:
            return
        for c in range(3):
            nq = short_bt[3 * q + c]
            if nq < 0:
                continue
            h = s + bytes((c,))
            r = (d + 1 - c) % 4
            i, j = RIGHT[r]
            if (x + i, y + j) in forced:
                yield h[:0:-1]
            else:
                yield from visit(h, x + DX[r], y + DY[r], r, nq)

    return list(visit(bytes((0, 2, 0)), 1, 2, 1, q0))


def verify_modes(g):
    n = len(g)
    require(n < 2**31)
    mem = bytearray([7]) * n
    mem[0] = 0
    queue = array("i", [0])
    tag = (
        (1, 0, 3),
        (1, 4, 2),
        (1, 0, 3),
        (1, 0, 3),
        (5, 0, 3),
        (1, 6, 2),
        (5, 0, 3),
    )
    raw = memoryview(g).cast("B").cast("i")
    for i in queue:
        for j, k in zip(raw[3 * i : 3 * i + 3], tag[mem[i]]):
            if j < 0:
                continue
            if mem[j] == 7:
                mem[j] = k
                queue.append(j)
            require(mem[j] == k)
    require(len(queue) == n)
    del queue
    require(g.min() >= -1 and g.max() < n)
    return mem


def exact_cluster_discount(pts, lam):
    n = len(pts)
    denom = Q(0)
    for mask in range(1 << n):
        nbrs = set()
        k = 0
        for i in range(n):
            if (mask >> i) & 1:
                k += 1
                vx, vy = pts[i]
                nbrs.update(((vx - 1, vy - 1), (vx, vy - 1), (vx - 1, vy), (vx, vy)))
        denom += (lam**k) / ((1 + lam) ** len(nbrs))
    return 1 / denom


def verify_upper(lam):
    """Certify phase coexistence simultaneously for all lambda >= lam."""
    require(lam >= 4)
    verify_global_cluster_lemmas()

    words, trie = generate_bans()
    require(len(words) == 5107136 and DC_DEPTH + DC_REV - 3 == P_MAX)

    flag = array("I", [0]) * (len(trie) // 3)
    require(trie.itemsize == 4 and flag.itemsize == 4)

    def insert_one(s, mark, is_win=False):
        v = 0
        for c in s[:-1]:
            u = trie[3 * v + c]
            if u == 0:
                u = len(trie) // 3
                require(u < (1 << 31) - 1)
                trie[3 * v + c] = u
                trie.extend((0, 0, 0))
                flag.append(0)
            require(u > 0)
            v = u
        last_c = s[-1]
        require(trie[3 * v + last_c] != -1)
        if is_win:
            require(((flag[v] >> (10 * last_c)) & 0x3F8) == 0)
        flag[v] |= mark << (10 * last_c)

    # Stream unshared-VCV occupied-witness bonus patterns
    dc_bt = _complete_ac(trie)
    forward = [s + bytes((0,)) for s in extra_charges(words, DC_DEPTH)]
    reverse = [s[::-1] for s in forward if len(s) <= DC_REV]
    n_both = 0
    for s in forward:
        insert_one(s, 1)
    for s in reverse:
        insert_one(s, 2)
    for a in forward:
        qa = 0
        for c in a:
            qa = dc_bt[3 * qa + c]
            require(qa >= 0)
        for b in reverse:
            q = qa
            ok = True
            for c in b[3:]:
                q = dc_bt[3 * q + c]
                if q < 0:
                    ok = False
                    break
            if ok:
                insert_one(a + b[3:], 4)
                n_both += 1
    require((len(forward), len(reverse), n_both) == (2432, 42, 95617))
    del forward, reverse, dc_bt

    # Stream 15-letter (WIN_RADIUS=7) provisional vacancy & 4-shift cluster windows
    # via exact incremental bitmask DFS on padded 37x37 grid (WIN_OFF=18).
    length = 2 * WIN_RADIUS + 1
    win_bt = build_ban_trie([s for s in words if len(s) <= length])
    palette = {}
    n_win = 0
    WIN_W = 37
    WIN_OFF = 18
    H2X2 = 3 | (3 << WIN_W)
    PLUS4 = (1 << 1) | (1 << WIN_W) | (1 << (WIN_W + 2)) | (1 << (2 * WIN_W + 1))
    wbuf = bytearray(length)
    ix = [0] * length
    iy = [0] * length
    ii = [0] * length
    ij = [0] * length
    it_d = [0] * length
    ik_p = [0] * length

    def visit_win(depth, q, x, y, k, kb, ob, minx, maxx, miny, maxy, ominx, omaxx, ominy, omaxy):
        nonlocal n_win
        if depth == length:
            R0 = WIN_RADIUS

            def is_single(idx):
                if wbuf[idx] != 0:
                    return False
                a = 3 * ix[idx] - 1 - 2 * ii[idx]
                b = 3 * iy[idx] - 1 - 2 * ij[idx]
                return bool(ob & (H2X2 << ((a + WIN_OFF - 1) + (b + WIN_OFF - 1) * WIN_W)))

            def is_inside(idx):
                vx = ix[idx]
                vy = iy[idx]
                return minx < vx <= maxx and miny < vy <= maxy

            def is_eop(idx):
                if not (wbuf[idx] and idx + 1 < length and wbuf[idx + 1]):
                    return False
                vt = it_d[idx]
                if vt == 0:
                    return omaxy >= ij[idx]
                if vt == 1:
                    return ominx <= ii[idx]
                if vt == 2:
                    return ominy <= ij[idx]
                return omaxx >= ii[idx]

            def h_in_H(hx, hy):
                return ((kb >> ((hx + WIN_OFF - 1) + (hy + WIN_OFF - 1) * WIN_W)) & H2X2) == H2X2

            def h_ok(idx):
                vt = it_d[idx]
                return ((kb >> ((ix[idx] - DY[vt] + WIN_OFF - 1) + (iy[idx] + DX[vt] + WIN_OFF - 1) * WIN_W)) & H2X2) == H2X2

            def h_right_ok(idx):
                vt = it_d[idx]
                return (
                    (kb >> ((ix[idx] + DX[vt] - DY[vt] + WIN_OFF - 1) + (iy[idx] + DY[vt] + DX[vt] + WIN_OFF - 1) * WIN_W))
                    & H2X2
                ) == H2X2

            def nonV_cell(idx):
                return wbuf[idx] != 0 and idx + 1 < length and wbuf[idx + 1] != 0

            def u_not_P_sm(idx):
                return wbuf[idx] == 0 or (idx + 1 < length and wbuf[idx + 1] == 0) or is_eop(idx)

            def run_len_S(idx):
                rl = 0
                while rl < WIN_RADIUS and idx - 1 - rl >= 0 and wbuf[idx - 1 - rl] == 1:
                    rl += 1
                return rl

            X = ix[R0]
            Y = iy[R0]
            T = it_d[R0]
            Kprev = ik_p[R0]
            sR0 = wbuf[R0]
            single = is_single(R0)
            inside = is_inside(R0)
            eop = is_eop(R0)

            # Theorem A2: all-4-shift exterior boundary + all-4-corner A_touch\P vacancies
            sv = 2 * single + (4 if eop else 0)
            lv = 0
            if sR0 == 0:
                lv = (2 + 2 * single) if inside else 0
            elif sR0 == 1:
                lv = 4 if inside else 0
            else:
                ax = X + LEFT[Kprev][0]
                ay = Y + LEFT[Kprev][1]
                if ((kb >> ((ax + WIN_OFF - 1) + (ay + WIN_OFF - 1) * WIN_W)) & PLUS4) == PLUS4:
                    h_cnt = 0
                    for cx, cy in ((ax, ay), (ax + 1, ay), (ax, ay + 1), (ax + 1, ay + 1)):
                        if (cx != X or cy != Y) and h_in_H(cx, cy):
                            h_cnt += 1
                    lv = 1 + (3 if h_cnt == 3 else (1 if h_cnt == 2 else 0))
                    ex = X + RIGHT[T][0]
                    ey = Y + RIGHT[T][1]
                    sx = ax - ex
                    sy = ay - ey
                    if (omaxx >= ax if sx > 0 else ominx <= ax) and (omaxy >= ay if sy > 0 else ominy <= ay):
                        sv += 4 if h_cnt == 3 else (2 if h_cnt == 2 else 0)

            def f1_ok(idx, is_lg):
                return h_ok(idx) and ((is_inside(idx) or wbuf[idx] == 2) if is_lg else u_not_P_sm(idx))

            def f2_ok(idx, is_lg):
                return (
                    nonV_cell(idx)
                    and idx + 1 < length
                    and wbuf[idx + 1] == 1
                    and h_right_ok(idx)
                    and (is_inside(idx + 1) if is_lg else is_eop(idx))
                )

            def ext_s3_ok(idx, is_lg):
                return is_inside(idx) if is_lg else (idx - 1 >= 0 and u_not_P_sm(idx - 1))

            def ext_s4_ok(idx, is_lg):
                return is_inside(idx) if is_lg else u_not_P_sm(idx)

            out_vals = [sv, lv]
            srp = wbuf[R0 - 1]
            for is_lg in (False, True):
                pb = qb = q23 = q24 = l3 = l13 = l14 = 0
                # Family 1 (s1(T), left-aligned 2xk ladder + V-S1 & C-turn L3/P5/T7/T9)
                if f1_ok(R0, is_lg):
                    pb += 1
                    if sR0 == 1:
                        rl = run_len_S(R0)
                        if rl < WIN_RADIUS:
                            pt = wbuf[R0 - 1 - rl]
                            if ((pt == 2 and (rl & 1) == 0) or (pt == 0 and (rl & 1) == 1)) and f1_ok(R0 - 1, is_lg):
                                qb += 1
                                if (pt == 2 and rl in (2, 6)) or (pt == 0 and rl in (3, 7)):
                                    if f1_ok(R0 - 2, is_lg) and f1_ok(R0 - 3, is_lg):
                                        q24 += 1
                            elif pt == 0 and rl == 0 and is_single(R0 - 1) and ((not is_lg) or is_inside(R0 - 1)):
                                l3 += 1
                            elif wbuf[R0 + 1] != 1 and ((pt == 2 and rl == 1) or (pt == 0 and rl == 2)):
                                if f1_ok(R0 - 1, is_lg) and f1_ok(R0 - 2, is_lg):
                                    q23 += 1
                    elif sR0 == 2:
                        if nonV_cell(R0 - 1) and h_right_ok(R0 - 1) and (is_lg or is_eop(R0 - 1)):
                            if wbuf[R0 + 1] != 1 or wbuf[R0 + 2] != 1:
                                l3 += 1

                # Family 2 (s2(T), right-aligned 2xk ladder on non-V S-steps)
                if f2_ok(R0, is_lg):
                    pb += 1
                    if sR0 == 1:
                        rl = run_len_S(R0)
                        if rl < WIN_RADIUS:
                            if (rl & 1) == 1 and f2_ok(R0 - 1, is_lg):
                                qb += 1
                                if rl in (3, 7) and f2_ok(R0 - 2, is_lg) and f2_ok(R0 - 3, is_lg):
                                    q24 += 1
                            elif rl == 2 and wbuf[R0 + 2] != 1 and f2_ok(R0 - 1, is_lg) and f2_ok(R0 - 2, is_lg):
                                q23 += 1

                # Family 3 (s3(Kprev), pure exterior 1xk line)
                if sR0 == 1 and srp == 1:
                    rl = run_len_S(R0)
                    if rl < WIN_RADIUS:
                        if (rl & 1) == 1 and ext_s3_ok(R0, is_lg) and ext_s3_ok(R0 - 1, is_lg):
                            pb += 1
                            if rl in (3, 7) and ext_s3_ok(R0 - 2, is_lg) and ext_s3_ok(R0 - 3, is_lg):
                                l14 += 1
                        elif rl == 2 and wbuf[R0 + 1] == 2:
                            if ext_s3_ok(R0, is_lg) and ext_s3_ok(R0 - 1, is_lg) and ext_s3_ok(R0 - 2, is_lg):
                                l13 += 1
                elif sR0 == 0 and single and srp == 1:
                    rl = run_len_S(R0)
                    if rl < WIN_RADIUS:
                        if (rl & 1) == 1 and ext_s3_ok(R0, is_lg) and ext_s3_ok(R0 - 1, is_lg):
                            pb += 1
                            if rl in (3, 7) and ext_s3_ok(R0 - 2, is_lg) and ext_s3_ok(R0 - 3, is_lg):
                                l14 += 1
                        elif rl == 2 and ext_s3_ok(R0, is_lg) and ext_s3_ok(R0 - 1, is_lg) and ext_s3_ok(R0 - 2, is_lg):
                            l13 += 1

                # Family 4 (s4(T), strictly S-vertices only -> per-shift disjoint from Families 1-3)
                if sR0 == 1 and srp == 1:
                    rl = run_len_S(R0)
                    if rl < WIN_RADIUS:
                        if (rl & 1) == 1 and ext_s4_ok(R0, is_lg) and ext_s4_ok(R0 - 1, is_lg):
                            pb += 1
                            if rl in (3, 7) and ext_s4_ok(R0 - 2, is_lg) and ext_s4_ok(R0 - 3, is_lg):
                                l14 += 1
                        elif rl == 2 and wbuf[R0 + 1] != 1:
                            if ext_s4_ok(R0, is_lg) and ext_s4_ok(R0 - 1, is_lg) and ext_s4_ok(R0 - 2, is_lg):
                                l13 += 1

                out_vals.extend((pb, qb, q23, q24, l3, l13, l14))

            tup = tuple(out_vals)
            if any(tup):
                code = palette.get(tup)
                if code is None:
                    code = len(palette) + 1
                    require(code < 128)
                    palette[tup] = code
                insert_one(bytes(wbuf), code << 3, is_win=True)
                n_win += 1
            return

        base3 = 3 * q
        for c in (0, 1, 2):
            nq = win_bt[base3 + c]
            if nq < 0:
                continue
            wbuf[depth] = c
            t = (k + 1 - c) & 3
            i = x + LEFT[t][0]
            j = y + LEFT[t][1]
            ox = x + RIGHT[t][0]
            oy = y + RIGHT[t][1]
            nkb = kb | (1 << ((i + WIN_OFF) + (j + WIN_OFF) * WIN_W))
            nob = ob | (1 << ((ox + WIN_OFF) + (oy + WIN_OFF) * WIN_W))
            nminx = i if i < minx else minx
            nmaxx = i if i > maxx else maxx
            nminy = j if j < miny else miny
            nmaxy = j if j > maxy else maxy
            nominx = ox if ox < ominx else ominx
            nomaxx = ox if ox > omaxx else omaxx
            nominy = oy if oy < ominy else ominy
            nomaxy = oy if oy > omaxy else omaxy
            if c == 0:
                a = 2 * i + 1 - x
                b = 2 * j + 1 - y
                nkb |= H2X2 << ((a + WIN_OFF - 1) + (b + WIN_OFF - 1) * WIN_W)
                if a - 1 < nminx:
                    nminx = a - 1
                if a > nmaxx:
                    nmaxx = a
                if b - 1 < nminy:
                    nminy = b - 1
                if b > nmaxy:
                    nmaxy = b
            elif c == 2:
                ax = x + LEFT[k][0]
                ay = y + LEFT[k][1]
                nkb |= 1 << ((ax + WIN_OFF) + (ay + WIN_OFF) * WIN_W)
                if ax < nminx:
                    nminx = ax
                if ax > nmaxx:
                    nmaxx = ax
                if ay < nminy:
                    nminy = ay
                if ay > nmaxy:
                    nmaxy = ay
                if ox < nminx:
                    nminx = ox
                if ox > nmaxx:
                    nmaxx = ox
                if oy < nminy:
                    nminy = oy
                if oy > nmaxy:
                    nmaxy = oy
            ix[depth] = x
            iy[depth] = y
            ii[depth] = i
            ij[depth] = j
            it_d[depth] = t
            ik_p[depth] = k
            visit_win(
                depth + 1, nq, x + DX[t], y + DY[t], t,
                nkb, nob, nminx, nmaxx, nminy, nmaxy, nominx, nomaxx, nominy, nomaxy,
            )

    visit_win(
        0, 0, 0, 0, 0,
        1 << ((WIN_OFF - 1) + WIN_OFF * WIN_W),
        1 << ((WIN_OFF - 1) + (WIN_OFF - 1) * WIN_W),
        -1, -1, 0, 0, -1, -1, -1, -1,
    )
    require(n_win > 0 and 0 < len(palette) < 128)
    n_bans = len(words)
    del win_bt, words

    # Aho-Corasick failure links with machine-checked zero window-bit collision
    WIN_MASK = 0x3F8 | (0x3F8 << 10) | (0x3F8 << 20)
    n_nodes = len(trie) // 3
    suffix = array("i", [0]) * n_nodes
    queue = array("i", [0])
    for v in queue:
        fv = flag[v]
        sv_f = flag[suffix[v]]
        require((fv & WIN_MASK) == 0 or (sv_f & WIN_MASK) == 0)
        flag[v] = fv | sv_f
        for c in range(3):
            u = trie[3 * v + c]
            f = trie[3 * suffix[v] + c] if v else 0
            if u > 0:
                require(f >= 0)
                suffix[u] = f
                queue.append(u)
            elif not u:
                trie[3 * v + c] = f
    require(len(queue) == n_nodes)
    del suffix, queue

    g = np.frombuffer(trie, dtype=np.int32).reshape(-1, 3)
    require(len(g) > 0)
    print(
        f"[upper] bans={n_bans} windows={n_win} palette={len(palette)} nodes={len(g)}",
        file=sys.stderr,
        flush=True,
    )
    mem = verify_modes(g)
    n = len(g)
    g0 = np.ascontiguousarray(g[:, 0])
    g1 = np.ascontiguousarray(g[:, 1])
    g2 = np.ascontiguousarray(g[:, 2])
    del g, trie
    gc.collect()
    inv_pal = [(0,) * 16] * (len(palette) + 1)
    for tup, code in palette.items():
        inv_pal[code] = tup
    idx = np.frombuffer(mem, dtype=np.uint8)
    flags = np.frombuffer(flag, dtype=np.uint32)

    # Exact rational cluster weights
    z = Q(999999, 1000000)
    t = lam / (1 + lam)
    d1 = exact_cluster_discount([(0, 0)], lam)
    d2 = exact_cluster_discount([(0, 0), (1, 0)], lam)
    d3l = exact_cluster_discount([(0, 0), (1, 0), (2, 0)], lam)
    d3L = exact_cluster_discount([(0, 0), (1, 0), (1, 1)], lam)
    d4s = exact_cluster_discount([(0, 0), (1, 0), (0, 1), (1, 1)], lam)
    d4l = exact_cluster_discount([(0, 0), (1, 0), (2, 0), (3, 0)], lam)
    d23 = exact_cluster_discount([(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)], lam)
    d24 = exact_cluster_discount([(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1)], lam)
    pb = d2 / d1**2
    qb = d4s / d2**2
    q23 = d23 / (d4s * d2)
    q24 = d24 / d4s**2
    l3 = d3L / (d1 * d2)
    l13 = d3l / (d2 * d1)
    l14 = d4l / d2**2
    require(all(0 < x < 1 for x in (d1, pb, qb, q23, q24, l3, l13, l14)))

    k_step = ceil(z / (1 - z))
    require(k_step * (1 / z - 1) >= 1)
    r_exp = 128
    L = r_exp * k_step
    require(L > max(64, P_MAX + 1, DC_DEPTH + DC_REV))
    tail = (L**2 * (1 - z) ** 2 + 2 * L * z * (1 - z) + z * (1 + z)) / (1 - z) ** 3

    for large, tilt in ((False, Q(149, 100)), (True, Q(149, 100))):
        n_pal = len(inv_pal)
        tab = np.empty((3, n_pal, 7, 3), dtype=np.int32)
        base_j = (0 if large else 4, 2, 4 if large else 2)
        for pc, tup in enumerate(inv_pal):
            vac = tup[1] if large else tup[0]
            c_pb, c_qb, c_q23, c_q24, c_l3, c_l13, c_l14 = tup[9:16] if large else tup[2:9]
            cl_f = (
                (pb**c_pb) * (qb**c_qb) * (q23**c_q23) * (q24**c_q24)
                * (l3**c_l3) * (l13**c_l13) * (l14**c_l14)
            )
            for bonus in range(3):
                for mode, (p_m, r_m) in enumerate(((0, 0), (0, 0), (1, 2), (2, 2), (2, 0), (0, 0), (0, 0))):
                    for c, (a, b, j) in enumerate(zip((p_m, r_m, 0), (tilt, 1, 1 / tilt), base_j)):
                        s_val = (
                            t ** (2 * (a + bonus))
                            * d1 ** (j + vac)
                            * cl_f
                            * (b / z) ** 4
                            / (1 + lam) ** 2
                        )
                        wv = isqrt(isqrt(int(s_val * Q_SCALE**4))) + 1
                        require(0 < wv <= Q_SCALE and wv**4 >= s_val * Q_SCALE**4)
                        tab[bonus, pc, mode, c] = wv

        w_cols = []
        for c in range(3):
            m = (flags >> (10 * c)) & 1023
            bonus = (m & 1) + ((m & 6) == 2)
            wc = m >> 3
            require(int(wc.max()) < n_pal)
            w_cols.append(tab[bonus, wc, idx, c])
        w0, w1, w2 = w_cols
        del w_cols

        x = np.full(n + 1, 1 << 34, np.int64)
        x[-1] = 0
        nxt = np.empty(n + 1, np.int64)
        nxt[-1] = 0
        CHUNK = 1 << 18
        vbuf = np.empty(CHUNK, np.int64)
        tbuf = np.empty(CHUNK, np.int64)
        prev = None
        prev_it = 0
        step_k = 0
        contracted = False
        for it in range(1, 73):
            require(int(x.max()) < (1 << 38) and int(x.min()) >= 0)
            for s0 in range(0, n, CHUNK):
                s1 = min(n, s0 + CHUNK)
                ln = s1 - s0
                vb = vbuf[:ln]
                tb = tbuf[:ln]
                np.take(x, g0[s0:s1], out=tb)
                np.multiply(tb, w0[s0:s1], out=vb)
                np.take(x, g1[s0:s1], out=tb)
                tb *= w1[s0:s1]
                vb += tb
                np.take(x, g2[s0:s1], out=tb)
                tb *= w2[s0:s1]
                vb += tb
                vb += Q_SCALE - 1
                np.right_shift(vb, Q_SHIFT, out=nxt[s0:s1])
            x, nxt = nxt, x
            if it == 24:
                prev = x.copy()
                prev_it = 24
            elif it in (32, 40, 48, 56, 64, 72):
                if bool(np.all(x <= prev)):
                    contracted = True
                    step_k = it - prev_it
                    break
                prev = x.copy()
                prev_it = it
        require(contracted, f"upper contraction failed for large={large}")
        root = int(prev[0])
        # Pinned-cell vacancy loss in small: <= 4 V-cells + <= 64 eop(R0) + <= 64 u_opp(R0) = 132 <= 140
        # Provisional cluster-break loss in small: <= 100 eligible pinned cells per shift (4 V-cells
        # + <= 96 off-center is_eop cells up to radius 12) x max multiplicity 4 per deleted component
        # = <= 400 <= 1024 fourth-root units per multiplier across all 4 shifts.
        factor = (
            36
            * (1 + lam)
            * tilt ** (-4)
            * t ** (-4)
            * d1 ** (-140)
            * (pb * qb * q23 * q24 * l3 * l13 * l14) ** (-1024)
            * 3 ** (step_k - 1)
            * root
            / (1 << 34)
        )
        require(factor * tail / (1 << r_exp) < Q(1, 4))
        print(
            f"[upper] CERTIFIED regime={'large' if large else 'small'} lam={lam} tilt={tilt} "
            f"x{it}<=x{prev_it} root={root} tail<1/4",
            file=sys.stderr,
            flush=True,
        )
        del w0, w1, w2, x, nxt, prev, vbuf, tbuf
        gc.collect()
    return lam


def main():
    lo = verify_lower(Q(2893, 1000))
    hi = verify_upper(Q(4549, 1000))
    print(json.dumps({"interval": [str(lo), str(hi)]}))


if __name__ == "__main__":
    main()
