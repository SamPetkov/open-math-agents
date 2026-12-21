#!/usr/bin/env python3
"""Certified proof that chi = 1 for Burrau's Pythagorean three-body problem.

Author: Samuil Petkov (SamPetkov)

Problem statement:
  Planar Newtonian three-body problem with G = 1, masses m1 = 3, m2 = 4, m3 = 5,
  initial positions q1(0) = (1, 3), q2(0) = (-2, -1), q3(0) = (1, -1), and zero
  initial velocities. Let chi = 1 iff the unique solution is collision-free for
  all t >= 0, |q1(t) - (4*q2(t) + 5*q3(t))/9| -> +inf, and |q2(t) - q3(t)|
  remains bounded as t -> +inf.

Proof method (100% pure Python stdlib; untrusted float64 hints, exact integer/rational verification):
  1. Exact center-of-mass reduction to 8D Jacobi coordinates (r = q3 - q2,
     R = q1 - (4*q2 + 5*q3)/9) with exact total energy E0 = -769/60.
  2. Global Levi-Civita regularization of the (2, 3) binary pair (r = u^2,
     dt = |u|^2 ds), substituting exact energy conservation into the binary
     specific energy h23 so the regularized 8D vector field is smooth across
     every close (2, 3) approach, with energy defect Delta(s) = 0 identically.
  3. Validated integration from t = 0 to T >= 65: untrusted float64 helpers
     propose candidate step sizes, adjoint matrices, and QR preconditioners,
     while every accepted proof inequality is verified strictly in exact
     arbitrary-precision dyadic integer arithmetic (scaled by 2^P, P = 160)
     and math.isqrt, without relying on floating-point accuracy:
       - 1D Taylor model residual certification of |h*f(P(tau)) - P'(tau)|
         on tau in [0, 1] via exact algebraic inverse-square-root defects
         S(tau)*Q(tau)^2 - 1 (simultaneously proving r12 > 0, r13 > 0).
       - Pullback variation-of-constants error transport using an explicit
         matrix polynomial W(tau) with W(0) = I, certified a priori tube
         contraction via V(tau) with V(0) = I, and exact Lohner QR
         re-orthogonalization of the 8D parallelepiped enclosure.
       - Stepwise collision-freeness certification r23(tau) = |u(tau)|^2 > 0
         on every step (guaranteeing dt/ds > 0 and no binary collision on [0, T]).
  4. Exact rational (fractions.Fraction) verification at t = T of:
       - Independent invariant checks: 0 in Delta(T) and 0 in L_tot(T).
       - A self-contained bootstrap theorem proving for all t >= T:
         (a) permanent hyperbolic escape rho(t) >= rho_0 + v_inf * (t - T) -> +inf,
         (b) bounded binary separation |r(t)| <= r_star < +inf,
         (c) strictly positive binary angular momentum |L23(t)| >= L_min > 0,
             implying |r(t)| >= r_min > 0 and hence global collision-free
             existence on [0, +inf).
"""

from fractions import Fraction
import json
import math
import sys
import time

# ============================================================================
# Exact Dyadic Fixed-Point Configuration (scale = 2^P)
# ============================================================================
P = 160
ONE = 1 << P
MASK = ONE - 1

N_ORD = 32   # Degree of trajectory 1D Taylor model on tau in [0, 1]
K_ORD = 8    # Degree of pullback Jacobian/adjoint 1D Taylor model on tau in [0, 1]
STEP_TOL = 1e-34
T_TARGET = 65


def ceil_div(a, b):
    """Exact ceil(a / b) for any int a and int b > 0."""
    return -((-a) // b)


def ceil_shift(a, sh):
    """Exact ceil(a / 2^sh) for any int a and int sh >= 0."""
    return -((-a) >> sh)


def isqrt_int_interval(n_int):
    """Exact dyadic interval [lo, hi] (in units of 2^-P) enclosing sqrt(n_int)."""
    val = n_int << (2 * P)
    lo = math.isqrt(val)
    hi = lo if lo * lo == val else lo + 1
    return lo, hi


def frac_sqrt_interval(frac, prec_bits=180):
    """Exact rational interval (lo, hi) enclosing sqrt(frac) for Fraction frac >= 0.
    Uses exact math.isqrt on scaled numerator and denominator.
    """
    assert frac >= 0
    if frac == 0:
        return Fraction(0), Fraction(0)
    # sqrt(a / b) = sqrt(a * b * 2^(2*prec)) / (b * 2^prec)
    a = frac.numerator
    b = frac.denominator
    scaled = (a * b) << (2 * prec_bits)
    s = math.isqrt(scaled)
    den = b << prec_bits
    lo = Fraction(s, den)
    hi = lo if s * s == scaled else Fraction(s + 1, den)
    assert lo * lo <= frac <= hi * hi
    return lo, hi


def fmt_frac_floor(frac, digits):
    """Exact decimal string of floor(frac * 10^digits) / 10^digits (strict lower bound)."""
    scale = 10 ** digits
    q = (frac.numerator * scale) // frac.denominator
    neg = q < 0
    qa = -q if neg else q
    int_part, frac_part = divmod(qa, scale)
    sign = "-" if neg else ""
    return f"{sign}{int_part}.{frac_part:0{digits}d}"


def fmt_frac_ceil(frac, digits):
    """Exact decimal string of ceil(frac * 10^digits) / 10^digits (strict upper bound)."""
    scale = 10 ** digits
    q = -((-frac.numerator * scale) // frac.denominator)
    neg = q < 0
    qa = -q if neg else q
    int_part, frac_part = divmod(qa, scale)
    sign = "-" if neg else ""
    return f"{sign}{int_part}.{frac_part:0{digits}d}"


def _is_int_list(seq, expected_len=None):
    if not isinstance(seq, (list, tuple)):
        return False
    if expected_len is not None and len(seq) != expected_len:
        return False
    if len(seq) == 0:
        return False
    return all(type(x) is int for x in seq)


def _is_int_matrix8(mat):
    return isinstance(mat, (list, tuple)) and len(mat) == 8 and all(_is_int_list(row, 8) for row in mat)


def _is_tm(A, expected_len=None):
    if not (isinstance(A, tuple) and len(A) == 2):
        return False
    c, r = A
    return type(r) is int and r >= 0 and _is_int_list(c, expected_len)


# ============================================================================
# TRUSTED KERNEL PART 1: Exact 1D Taylor Model Arithmetic on tau in [0, 1]
# A 1D Taylor model A = (c, rho) consists of integer coefficients
# c = [c_0, ..., c_d] and non-negative integer rho >= 0, representing the set
# of functions f: [0, 1] -> R satisfying:
#   |f(tau) - sum_{k=0}^d (c_k / 2^P) * tau^k| <= rho / 2^P   for all tau in [0, 1].
# ============================================================================

def tm_add(A, B):
    ca, ra = A
    cb, rb = B
    if len(ca) != len(cb) or len(ca) == 0 or type(ra) is not int or type(rb) is not int or ra < 0 or rb < 0:
        raise ValueError("incompatible or malformed Taylor models in tm_add")
    return [x + y for x, y in zip(ca, cb)], ra + rb


def tm_sub(A, B):
    ca, ra = A
    cb, rb = B
    if len(ca) != len(cb) or len(ca) == 0 or type(ra) is not int or type(rb) is not int or ra < 0 or rb < 0:
        raise ValueError("incompatible or malformed Taylor models in tm_sub")
    return [x - y for x, y in zip(ca, cb)], ra + rb


def tm_scale_int(A, m):
    ca, ra = A
    if len(ca) == 0 or type(ra) is not int or ra < 0 or type(m) is not int:
        raise ValueError("malformed input in tm_scale_int")
    return [m * x for x in ca], abs(m) * ra


def tm_scale_rat(A, p, q):
    """Exact rational scaling (p / q) * A with q > 0."""
    ca, ra = A
    if len(ca) == 0 or type(ra) is not int or ra < 0 or type(p) is not int or type(q) is not int or q <= 0:
        raise ValueError("malformed input in tm_scale_rat")
    out = []
    rem_sum = 0
    for x in ca:
        qk, rem = divmod(p * x, q)
        out.append(qk)
        rem_sum += rem
    return out, ceil_div(abs(p) * ra + rem_sum, q)


def tm_add_const_rat(A, p, q):
    """Exact addition of rational constant p / q (q > 0) to A."""
    ca, ra = A
    if len(ca) == 0 or type(ra) is not int or ra < 0 or type(p) is not int or type(q) is not int or q <= 0:
        raise ValueError("malformed input in tm_add_const_rat")
    c0, rem = divmod(p << P, q)
    out = list(ca)
    out[0] += c0
    return out, ra + (1 if rem else 0)


def tm_scale_dyadic(A, h_int):
    """Exact dyadic scaling (h_int / 2^P) * A."""
    ca, ra = A
    if len(ca) == 0 or type(ra) is not int or ra < 0 or type(h_int) is not int:
        raise ValueError("malformed input in tm_scale_dyadic")
    out = []
    rem_sum = 0
    for x in ca:
        prod = x * h_int
        out.append(prod >> P)
        rem_sum += prod & MASK
    return out, (abs(h_int) * ra + rem_sum + MASK) >> P


def tm_mul(A, B):
    """Exact 1D Taylor model product A * B on tau in [0, 1]."""
    ca, ra = A
    cb, rb = B
    if len(ca) != len(cb) or len(ca) == 0 or type(ra) is not int or type(rb) is not int or ra < 0 or rb < 0:
        raise ValueError("incompatible or malformed Taylor models in tm_mul")
    n = len(ca) - 1
    out = [0] * (n + 1)
    rem_sum = 0
    for k in range(n + 1):
        s = 0
        for j in range(k + 1):
            s += ca[j] * cb[k - j]
        out[k] = s >> P
        rem_sum += s & MASK

    ab = [abs(x) for x in cb]
    suf = [0] * (n + 2)
    acc = 0
    for l in range(n, -1, -1):
        acc += ab[l]
        suf[l] = acc
    norm_b = suf[0]

    tail = 0
    norm_a = abs(ca[0])
    for j in range(1, n + 1):
        aj = abs(ca[j])
        norm_a += aj
        tail += aj * suf[n + 1 - j]

    total_2p = rem_sum + tail + norm_a * rb + norm_b * ra + ra * rb
    return out, (total_2p + MASK) >> P


def tm_sq(A):
    """Exact 1D Taylor model squaring A^2 on tau in [0, 1]."""
    ca, ra = A
    if len(ca) == 0 or type(ra) is not int or ra < 0:
        raise ValueError("malformed Taylor model in tm_sq")
    n = len(ca) - 1
    out = [0] * (n + 1)
    rem_sum = 0
    for k in range(n + 1):
        half = k >> 1
        s = 0
        if k & 1:
            for j in range(half + 1):
                s += ca[j] * ca[k - j]
            s <<= 1
        else:
            for j in range(half):
                s += ca[j] * ca[k - j]
            s = (s << 1) + ca[half] * ca[half]
        out[k] = s >> P
        rem_sum += s & MASK

    aa = [abs(x) for x in ca]
    suf = [0] * (n + 2)
    acc = 0
    for l in range(n, -1, -1):
        acc += aa[l]
        suf[l] = acc
    norm_a = suf[0]

    tail = 0
    for j in range(1, n + 1):
        tail += aa[j] * suf[n + 1 - j]

    total_2p = rem_sum + tail + (2 * norm_a + ra) * ra
    return out, (total_2p + MASK) >> P


def tm_inv_sqrt(S_tm, Q_poly):
    """Given rigorous TM S_tm and candidate point polynomial Q_poly with Q_poly[0] > 0
    and identical degree len(Q_poly) == len(S_tm[0]), certify S(tau) > 0 and return
    rigorous TM of S(tau)^(-1/2) on tau in [0, 1], or None on failure.

    Mathematical proof:
      Let eta(tau) = S(tau) * Q(tau)^2 - 1. If |eta(tau)| <= eps < 1 on [0, 1]
      and Q(0) > 0, then S(tau)*Q(tau)^2 >= 1 - eps > 0 everywhere on [0, 1],
      so by continuity Q(tau) > 0 and S(tau) > 0 on [0, 1].
      Writing S(tau)^(-1/2) = Q(tau) * (1 + eta(tau))^(-1/2) and applying the
      Mean Value Theorem to g(u) = u^(-1/2) on [1 - eps, 1 + eps]:
        |S(tau)^(-1/2) - Q(tau)| <= Q(tau) * (1/2) * eps * (1 - eps)^(-3/2)
                                 <= ||Q||_1 * eps / (2 * (1 - eps)^2).
    """
    if not _is_tm(S_tm):
        return None
    if not _is_int_list(Q_poly, len(S_tm[0])):
        return None
    if Q_poly[0] <= 0:
        return None
    Q2_tm = tm_sq((Q_poly, 0))
    SQ2 = tm_mul(S_tm, Q2_tm)
    eta_c = list(SQ2[0])
    eta_c[0] -= ONE
    eps = sum(abs(x) for x in eta_c) + SQ2[1]
    if eps >= ONE:
        return None
    denom = ONE - eps
    norm_Q = sum(abs(x) for x in Q_poly)
    rho_P = ceil_div((norm_Q * eps) << P, 2 * denom * denom)
    return (list(Q_poly), rho_P)


def mat_mul_int_bound(A, B):
    """Exact 8x8 dyadic matrix product A * B returning (C, E) where
    |(A*B)_{ij} - C_{ij}/2^P| <= E_{ij}/2^P (with E_{ij} in {0, 1}).
    """
    C = [[0] * 8 for _ in range(8)]
    E = [[0] * 8 for _ in range(8)]
    for i in range(8):
        Ai = A[i]
        Ci = C[i]
        Ei = E[i]
        for j in range(8):
            s = 0
            for k in range(8):
                s += Ai[k] * B[k][j]
            Ci[j] = s >> P
            Ei[j] = 1 if (s & MASK) else 0
    return C, E


def mat_poly_mul_defect_I(V_int, W_int, K):
    """Exact sup-norm bound on |(V(tau) * W(tau) - I)_{ij}| for tau in [0, 1],
    where V_int and W_int are 8x8 matrices of exact degree-K dyadic polynomials.
    Avoids intermediate truncation by accumulating all 8 products before shifting.
    """
    if type(K) is not int or K < 0:
        raise ValueError("K must be a non-negative int")
    exp_len = K + 1
    if not (isinstance(V_int, (list, tuple)) and len(V_int) == 8 and isinstance(W_int, (list, tuple)) and len(W_int) == 8):
        raise ValueError("V_int and W_int must be 8x8")
    for i in range(8):
        if len(V_int[i]) != 8 or len(W_int[i]) != 8:
            raise ValueError("V_int and W_int must be 8x8")
        for j in range(8):
            if not (_is_int_list(V_int[i][j], exp_len) and _is_int_list(W_int[i][j], exp_len)):
                raise ValueError("matrix polynomial entries must be exact int lists of length K+1")
    Delta = [[0] * 8 for _ in range(8)]
    twoK = 2 * K
    for i in range(8):
        Vi = V_int[i]
        Di = Delta[i]
        for j in range(8):
            # Exact polynomial coefficients c_k (in units of 2^-2P) for k = 0..2K
            err_2p = 0
            for k in range(twoK + 1):
                m_lo = 0 if k <= K else k - K
                m_hi = k if k <= K else K
                s = 0
                for l in range(8):
                    vil = Vi[l]
                    wlj = W_int[l][j]
                    for m in range(m_lo, m_hi + 1):
                        s += vil[m] * wlj[k - m]
                if k == 0 and i == j:
                    s -= ONE * ONE
                err_2p += abs(s)
            Di[j] = (err_2p + MASK) >> P
    return Delta


# ============================================================================
# TRUSTED KERNEL PART 2: Global (2, 3)-Levi-Civita Vector Field, Analytic
# Jacobian, Stepwise Collision-Freeness, and Pullback Step Certification
# ============================================================================

def verify_residual(P_polys, Q12_poly, Q13_poly, h_int):
    """Rigorous 1D Taylor model verification of |h * f(P(tau)) - P'(tau)| on [0, 1].
    Returns rho_res[8] or None on failure.
    """
    if type(h_int) is not int or h_int <= 0:
        return None
    if not (isinstance(P_polys, (list, tuple)) and len(P_polys) == 8):
        return None
    if not _is_int_list(P_polys[0]):
        return None
    n_len = len(P_polys[0])
    if n_len < 2:
        return None
    if not all(_is_int_list(p, n_len) for p in P_polys):
        return None
    if not (_is_int_list(Q12_poly, n_len) and _is_int_list(Q13_poly, n_len)):
        return None

    u1 = (P_polys[0], 0); u2 = (P_polys[1], 0)
    w1 = (P_polys[2], 0); w2 = (P_polys[3], 0)
    Rx = (P_polys[4], 0); Ry = (P_polys[5], 0)
    vRx = (P_polys[6], 0); vRy = (P_polys[7], 0)
    N = n_len - 1

    u1sq = tm_sq(u1); u2sq = tm_sq(u2)
    rx = tm_sub(u1sq, u2sq)
    ry = tm_scale_int(tm_mul(u1, u2), 2)
    u2n = tm_add(u1sq, u2sq)

    d12x = tm_add(Rx, tm_scale_rat(rx, 5, 9))
    d12y = tm_add(Ry, tm_scale_rat(ry, 5, 9))
    d13x = tm_sub(Rx, tm_scale_rat(rx, 4, 9))
    d13y = tm_sub(Ry, tm_scale_rat(ry, 4, 9))

    s12 = tm_add(tm_sq(d12x), tm_sq(d12y))
    s13 = tm_add(tm_sq(d13x), tm_sq(d13y))

    p12 = tm_inv_sqrt(s12, Q12_poly)
    p13 = tm_inv_sqrt(s13, Q13_poly)
    if p12 is None or p13 is None:
        return None

    q12 = tm_mul(p12, tm_sq(p12))
    q13 = tm_mul(p13, tm_sq(p13))

    vR2 = tm_add(tm_sq(vRx), tm_sq(vRy))
    h23_in = tm_add(tm_scale_int(p12, 12), tm_scale_int(p13, 15))
    h23_in = tm_sub(h23_in, tm_scale_rat(vR2, 9, 8))
    h23_in = tm_add_const_rat(h23_in, -769, 60)
    h23 = tm_scale_rat(h23_in, 9, 20)

    c12x = tm_mul(d12x, q12); c12y = tm_mul(d12y, q12)
    c13x = tm_mul(d13x, q13); c13y = tm_mul(d13y, q13)

    fx = tm_scale_int(tm_sub(c13x, c12x), 3)
    fy = tm_scale_int(tm_sub(c13y, c12y), 3)
    aRx = tm_scale_rat(tm_add(tm_scale_int(c12x, 4), tm_scale_int(c13x, 5)), -4, 3)
    aRy = tm_scale_rat(tm_add(tm_scale_int(c12y, 4), tm_scale_int(c13y, 5)), -4, 3)

    zx = tm_add(tm_mul(u1, fx), tm_mul(u2, fy))
    zy = tm_sub(tm_mul(u1, fy), tm_mul(u2, fx))

    F_tms = [
        tm_scale_dyadic(w1, h_int),
        tm_scale_dyadic(w2, h_int),
        tm_scale_dyadic(tm_scale_rat(tm_add(tm_mul(h23, u1), tm_mul(u2n, zx)), 1, 2), h_int),
        tm_scale_dyadic(tm_scale_rat(tm_add(tm_mul(h23, u2), tm_mul(u2n, zy)), 1, 2), h_int),
        tm_scale_dyadic(tm_mul(u2n, vRx), h_int),
        tm_scale_dyadic(tm_mul(u2n, vRy), h_int),
        tm_scale_dyadic(tm_mul(u2n, aRx), h_int),
        tm_scale_dyadic(tm_mul(u2n, aRy), h_int),
    ]

    rho_res = []
    for i in range(8):
        Fc, Fr = F_tms[i]
        Pc = P_polys[i]
        ds = sum(abs(Fc[k] - (k + 1) * Pc[k + 1]) for k in range(N)) + abs(Fc[N]) + Fr
        rho_res.append(ds)
    return rho_res


def eval_jac_tm(X_tms, Q12_k, Q13_k, h_int):
    """Rigorous degree-K 1D Taylor model of the 8x8 matrix h * Df(X_tms) on [0, 1].
    Simultaneously certifies r12 > 0 and r13 > 0 on the entire tube X_tms and returns
    (J, r12_lo, r13_lo), or None if inputs are malformed or inverse-square-root fails.
    """
    if type(h_int) is not int or h_int <= 0:
        return None
    if not (isinstance(X_tms, (list, tuple)) and len(X_tms) == 8):
        return None
    if not _is_tm(X_tms[0]):
        return None
    k_len = len(X_tms[0][0])
    if not all(_is_tm(x, k_len) for x in X_tms):
        return None
    if not (_is_int_list(Q12_k, k_len) and _is_int_list(Q13_k, k_len)):
        return None

    u1, u2, w1, w2, Rx, Ry, vRx, vRy = X_tms
    K = k_len - 1

    u1sq = tm_sq(u1); u2sq = tm_sq(u2)
    rx = tm_sub(u1sq, u2sq)
    ry = tm_scale_int(tm_mul(u1, u2), 2)
    sig = tm_add(u1sq, u2sq)

    d12x = tm_add(Rx, tm_scale_rat(rx, 5, 9))
    d12y = tm_add(Ry, tm_scale_rat(ry, 5, 9))
    d13x = tm_sub(Rx, tm_scale_rat(rx, 4, 9))
    d13y = tm_sub(Ry, tm_scale_rat(ry, 4, 9))

    s12 = tm_add(tm_sq(d12x), tm_sq(d12y))
    s13 = tm_add(tm_sq(d13x), tm_sq(d13y))

    p12 = tm_inv_sqrt(s12, Q12_k)
    p13 = tm_inv_sqrt(s13, Q13_k)
    if p12 is None or p13 is None:
        return None

    # Certified lower bounds on r12 = 1/p12 and r13 = 1/p13 across the ENTIRE tube!
    p12_hi = sum(abs(x) for x in p12[0]) + p12[1]
    p13_hi = sum(abs(x) for x in p13[0]) + p13[1]
    if p12_hi <= 0 or p13_hi <= 0:
        return None
    r12_lo = (ONE * ONE) // p12_hi
    r13_lo = (ONE * ONE) // p13_hi

    p12_2 = tm_sq(p12); q12 = tm_mul(p12, p12_2); g12 = tm_mul(q12, p12_2)
    p13_2 = tm_sq(p13); q13 = tm_mul(p13, p13_2); g13 = tm_mul(q13, p13_2)

    vR2 = tm_add(tm_sq(vRx), tm_sq(vRy))
    h23_in = tm_add(tm_scale_int(p12, 12), tm_scale_int(p13, 15))
    h23_in = tm_sub(h23_in, tm_scale_rat(vR2, 9, 8))
    h23_in = tm_add_const_rat(h23_in, -769, 60)
    h23 = tm_scale_rat(h23_in, 9, 20)

    c12x = tm_mul(d12x, q12); c12y = tm_mul(d12y, q12)
    c13x = tm_mul(d13x, q13); c13y = tm_mul(d13y, q13)

    fx = tm_scale_int(tm_sub(c13x, c12x), 3)
    fy = tm_scale_int(tm_sub(c13y, c12y), 3)
    aRx = tm_scale_rat(tm_add(tm_scale_int(c12x, 4), tm_scale_int(c13x, 5)), -4, 3)
    aRy = tm_scale_rat(tm_add(tm_scale_int(c12y, 4), tm_scale_int(c13y, 5)), -4, 3)

    zx = tm_add(tm_mul(u1, fx), tm_mul(u2, fy))
    zy = tm_sub(tm_mul(u1, fy), tm_mul(u2, fx))

    T12_xx = tm_sub(q12, tm_scale_int(tm_mul(tm_sq(d12x), g12), 3))
    T12_xy = tm_scale_int(tm_mul(tm_mul(d12x, d12y), g12), -3)
    T12_yy = tm_sub(q12, tm_scale_int(tm_mul(tm_sq(d12y), g12), 3))

    T13_xx = tm_sub(q13, tm_scale_int(tm_mul(tm_sq(d13x), g13), 3))
    T13_xy = tm_scale_int(tm_mul(tm_mul(d13x, d13y), g13), -3)
    T13_yy = tm_sub(q13, tm_scale_int(tm_mul(tm_sq(d13y), g13), 3))

    AF_xx = tm_scale_int(tm_sub(T13_xx, T12_xx), 3)
    AF_xy = tm_scale_int(tm_sub(T13_xy, T12_xy), 3)
    AF_yy = tm_scale_int(tm_sub(T13_yy, T12_yy), 3)

    MBF_xx = tm_scale_rat(tm_add(tm_scale_int(T13_xx, 4), tm_scale_int(T12_xx, 5)), -1, 3)
    MBF_xy = tm_scale_rat(tm_add(tm_scale_int(T13_xy, 4), tm_scale_int(T12_xy, 5)), -1, 3)
    MBF_yy = tm_scale_rat(tm_add(tm_scale_int(T13_yy, 4), tm_scale_int(T12_yy, 5)), -1, 3)

    tw_u1 = tm_scale_int(u1, 2); tw_u2 = tm_scale_int(u2, 2)
    BF_00 = tm_add(tm_mul(MBF_xx, tw_u1), tm_mul(MBF_xy, tw_u2))
    BF_01 = tm_sub(tm_mul(MBF_xy, tw_u1), tm_mul(MBF_xx, tw_u2))
    BF_10 = tm_add(tm_mul(MBF_xy, tw_u1), tm_mul(MBF_yy, tw_u2))
    BF_11 = tm_sub(tm_mul(MBF_yy, tw_u1), tm_mul(MBF_xy, tw_u2))

    Aa_xx = tm_scale_rat(tm_add(tm_scale_int(T12_xx, 4), tm_scale_int(T13_xx, 5)), -4, 3)
    Aa_xy = tm_scale_rat(tm_add(tm_scale_int(T12_xy, 4), tm_scale_int(T13_xy, 5)), -4, 3)
    Aa_yy = tm_scale_rat(tm_add(tm_scale_int(T12_yy, 4), tm_scale_int(T13_yy, 5)), -4, 3)

    MAa_xx = tm_scale_rat(AF_xx, 80, 81)
    MAa_xy = tm_scale_rat(AF_xy, 80, 81)
    MAa_yy = tm_scale_rat(AF_yy, 80, 81)
    Ba_00 = tm_add(tm_mul(MAa_xx, tw_u1), tm_mul(MAa_xy, tw_u2))
    Ba_01 = tm_sub(tm_mul(MAa_xy, tw_u1), tm_mul(MAa_xx, tw_u2))
    Ba_10 = tm_add(tm_mul(MAa_xy, tw_u1), tm_mul(MAa_yy, tw_u2))
    Ba_11 = tm_sub(tm_mul(MAa_yy, tw_u1), tm_mul(MAa_xy, tw_u2))

    dzR_00 = tm_add(tm_mul(u1, AF_xx), tm_mul(u2, AF_xy))
    dzR_01 = tm_add(tm_mul(u1, AF_xy), tm_mul(u2, AF_yy))
    dzR_10 = tm_sub(tm_mul(u1, AF_xy), tm_mul(u2, AF_xx))
    dzR_11 = tm_sub(tm_mul(u1, AF_yy), tm_mul(u2, AF_xy))

    dzu_00 = tm_add(fx, tm_add(tm_mul(u1, BF_00), tm_mul(u2, BF_10)))
    dzu_01 = tm_add(fy, tm_add(tm_mul(u1, BF_01), tm_mul(u2, BF_11)))
    dzu_10 = tm_add(fy, tm_sub(tm_mul(u1, BF_10), tm_mul(u2, BF_00)))
    dzu_11 = tm_sub(tm_sub(tm_mul(u1, BF_11), tm_mul(u2, BF_01)), fx)

    J = [[None] * 8 for _ in range(8)]
    h_tm = ([h_int] + [0] * K, 0)
    J[0][2] = h_tm
    J[1][3] = h_tm

    J[2][0] = tm_scale_rat(tm_add(tm_add(h23, tm_scale_int(tm_mul(u1, zx), 4)), tm_mul(sig, dzu_00)), 1, 2)
    J[2][1] = tm_scale_rat(tm_add(tm_scale_int(tm_add(tm_mul(u1, zy), tm_mul(zx, u2)), 2), tm_mul(sig, dzu_01)), 1, 2)
    J[3][0] = tm_scale_rat(tm_add(tm_scale_int(tm_add(tm_mul(u2, zx), tm_mul(zy, u1)), 2), tm_mul(sig, dzu_10)), 1, 2)
    J[3][1] = tm_scale_rat(tm_add(tm_add(h23, tm_scale_int(tm_mul(u2, zy), 4)), tm_mul(sig, dzu_11)), 1, 2)

    J[2][4] = tm_scale_rat(tm_add(tm_scale_rat(tm_mul(u1, aRx), 81, 80), tm_mul(sig, dzR_00)), 1, 2)
    J[2][5] = tm_scale_rat(tm_add(tm_scale_rat(tm_mul(u1, aRy), 81, 80), tm_mul(sig, dzR_01)), 1, 2)
    J[3][4] = tm_scale_rat(tm_add(tm_scale_rat(tm_mul(u2, aRx), 81, 80), tm_mul(sig, dzR_10)), 1, 2)
    J[3][5] = tm_scale_rat(tm_add(tm_scale_rat(tm_mul(u2, aRy), 81, 80), tm_mul(sig, dzR_11)), 1, 2)

    J[2][6] = tm_scale_rat(tm_mul(u1, vRx), -81, 160)
    J[2][7] = tm_scale_rat(tm_mul(u1, vRy), -81, 160)
    J[3][6] = tm_scale_rat(tm_mul(u2, vRx), -81, 160)
    J[3][7] = tm_scale_rat(tm_mul(u2, vRy), -81, 160)

    J[4][0] = tm_mul(vRx, tw_u1); J[4][1] = tm_mul(vRx, tw_u2); J[4][6] = sig
    J[5][0] = tm_mul(vRy, tw_u1); J[5][1] = tm_mul(vRy, tw_u2); J[5][7] = sig

    J[6][0] = tm_add(tm_mul(aRx, tw_u1), tm_mul(sig, Ba_00))
    J[6][1] = tm_add(tm_mul(aRx, tw_u2), tm_mul(sig, Ba_01))
    J[6][4] = tm_mul(sig, Aa_xx); J[6][5] = tm_mul(sig, Aa_xy)

    J[7][0] = tm_add(tm_mul(aRy, tw_u1), tm_mul(sig, Ba_10))
    J[7][1] = tm_add(tm_mul(aRy, tw_u2), tm_mul(sig, Ba_11))
    J[7][4] = tm_mul(sig, Aa_xy); J[7][5] = tm_mul(sig, Aa_yy)

    for i in range(2, 8):
        for j in range(8):
            if J[i][j] is not None:
                J[i][j] = tm_scale_dyadic(J[i][j], h_int)
    return J, r12_lo, r13_lo


def verify_no_binary_collision(u1_poly, u2_poly, r0, r1):
    """Rigorous certification that r23(tau) = u1(tau)^2 + u2(tau)^2 > 0 for ALL tau in [0, 1].
    Returns certified strictly positive lower bound (in units of 2^-P), or 0 on failure.
    """
    if type(r0) is not int or r0 < 0 or type(r1) is not int or r1 < 0:
        return 0
    if not _is_int_list(u1_poly) or not _is_int_list(u2_poly, len(u1_poly)):
        return 0
    c, rho = tm_add(tm_sq((u1_poly, r0)), tm_sq((u2_poly, r1)))
    lo = c[0] + sum(x for x in c[1:] if x < 0) - rho
    if lo > 0:
        return lo

    def iv_mul(a, b):
        al, ah = a; bl, bh = b
        p1 = al * bl; p2 = al * bh; p3 = ah * bl; p4 = ah * bh
        return (min(p1, p2, p3, p4) >> P), ceil_shift(max(p1, p2, p3, p4), P)

    def iv_sq(a):
        al, ah = a
        if al >= 0:
            return (al * al) >> P, ceil_shift(ah * ah, P)
        if ah <= 0:
            return (ah * ah) >> P, ceil_shift(al * al, P)
        m = max(-al, ah)
        return 0, ceil_shift(m * m, P)

    def eval_poly_iv(poly, t_iv):
        lo_v = hi_v = poly[-1]
        for k in range(len(poly) - 2, -1, -1):
            lo_v, hi_v = iv_mul((lo_v, hi_v), t_iv)
            lo_v += poly[k]; hi_v += poly[k]
        return lo_v, hi_v

    stack = [(0, ONE, 0)]
    min_lo = None
    while stack:
        ta, tb, depth = stack.pop()
        u1l, u1h = eval_poly_iv(u1_poly, (ta, tb)); u1l -= r0; u1h += r0
        u2l, u2h = eval_poly_iv(u2_poly, (ta, tb)); u2l -= r1; u2h += r1
        sub_lo = iv_sq((u1l, u1h))[0] + iv_sq((u2l, u2h))[0]
        if sub_lo > 0:
            if min_lo is None or sub_lo < min_lo:
                min_lo = sub_lo
        else:
            if depth >= 8:
                return 0
            tm = (ta + tb) >> 1
            stack.append((ta, tm, depth + 1))
            stack.append((tm, tb, depth + 1))
    return min_lo if min_lo is not None else 0


def verify_step_from_hints(x0, A_n, d_n, h_int, P_polys, Q12_poly, Q13_poly, W_int, V_int, M_int, Q_int, Qinv_int):
    """TRUSTED STEP VERIFIER (EXACT ARBITRARY-PRECISION INTEGER ARITHMETIC ONLY).

    Takes untrusted candidate hints (P_polys, Q12_poly, Q13_poly, W_int, V_int,
    M_int, Q_int, Qinv_int), strictly validates all dimensions, non-negativity,
    and exact int types (0 <= K <= N, uniform degree across all polynomials),
    and rigorously certifies:
      - P_polys[i][0] == x0[i] (exact starting center),
      - W(0) == I_8 and V(0) == I_8,
      - Residual bound |h * f(P(tau)) - P'(tau)| <= rho_res on [0, 1],
      - A priori tube enclosure |X(s_n + h*tau) - P(tau)| < r_rough on [0, 1],
      - Absence of all three binary collisions (r23, r12, r13 > 0) on [0, 1],
      - Pullback end-of-step enclosure X(s_n + h) in x_next + A_next*[-1,1]^8 + [-d_next, d_next],
      - Certified physical time increment dt in [dt_lo, dt_hi] with dt_lo > 0.
    Returns (x_next, A_next, d_next, dt_lo, dt_hi, r23_lo, r12_lo, r13_lo, rho_res) or None.
    """
    # 0. Strict shape, degree, sign, and exact-int validation of ALL inputs
    if type(h_int) is not int or h_int <= 0:
        return None
    if not _is_int_list(x0, 8) or not _is_int_list(d_n, 8) or any(v < 0 for v in d_n):
        return None
    if not (_is_int_matrix8(A_n) and _is_int_matrix8(M_int) and _is_int_matrix8(Q_int) and _is_int_matrix8(Qinv_int)):
        return None
    if not (isinstance(P_polys, (list, tuple)) and len(P_polys) == 8):
        return None
    if not _is_int_list(P_polys[0]):
        return None
    n_len = len(P_polys[0])
    N = n_len - 1
    if N < 1:
        return None
    if not all(_is_int_list(p, n_len) for p in P_polys):
        return None
    if not (_is_int_list(Q12_poly, n_len) and _is_int_list(Q13_poly, n_len)):
        return None
    if not (isinstance(W_int, (list, tuple)) and len(W_int) == 8 and isinstance(V_int, (list, tuple)) and len(V_int) == 8):
        return None
    if not (isinstance(W_int[0], (list, tuple)) and len(W_int[0]) == 8 and _is_int_list(W_int[0][0])):
        return None
    k_len = len(W_int[0][0])
    K = k_len - 1
    if not (0 <= K <= N):
        return None
    for i in range(8):
        if not (isinstance(W_int[i], (list, tuple)) and len(W_int[i]) == 8 and isinstance(V_int[i], (list, tuple)) and len(V_int[i]) == 8):
            return None
        for j in range(8):
            if not (_is_int_list(W_int[i][j], k_len) and _is_int_list(V_int[i][j], k_len)):
                return None

    for i in range(8):
        if P_polys[i][0] != x0[i]:
            return None
        for j in range(8):
            expected = ONE if i == j else 0
            if W_int[i][j][0] != expected or V_int[i][j][0] != expected:
                return None

    # 1. Rigorous residual check on [0, 1]
    rho_res = verify_residual(P_polys, Q12_poly, Q13_poly, h_int)
    if rho_res is None:
        return None

    # 2. Rigorous bounds on |W|_max, |V|_max, sup |V(tau) e_0|, Delta_VW, Delta_MW
    W_max = [[sum(abs(W_int[i][j][k]) for k in range(K + 1)) for j in range(8)] for i in range(8)]
    V_max = [[sum(abs(V_int[i][j][k]) for k in range(K + 1)) for j in range(8)] for i in range(8)]

    Ve0_bound = [0] * 8
    for i in range(8):
        s_box = sum(V_max[i][j] * d_n[j] for j in range(8))
        s_par = 0
        for j in range(8):
            for k in range(K + 1):
                s_par += abs(sum(V_int[i][l][k] * A_n[l][j] for l in range(8)))
        Ve0_bound[i] = ceil_shift(s_box + s_par, P)

    Delta_VW = mat_poly_mul_defect_I(V_int, W_int, K)

    W1 = [[sum(W_int[i][j]) for j in range(8)] for i in range(8)]
    MW_c, MW_e = mat_mul_int_bound(M_int, W1)
    Delta_MW = [[abs(MW_c[i][j] - (ONE if i == j else 0)) + MW_e[i][j] for j in range(8)] for i in range(8)]

    Wrho = [ceil_shift(sum(W_max[i][j] * rho_res[j] for j in range(8)), P) for i in range(8)]
    VWrho = [ceil_shift(sum(V_max[i][j] * Wrho[j] for j in range(8)), P) for i in range(8)]

    # 3. Propose tube radius and evaluate rigorous degree-K Jacobian on the full tube
    r_rough = [2 * (Ve0_bound[i] + VWrho[i]) + 16 for i in range(8)]
    X_tube_k = [
        (P_polys[i][:K + 1], sum(abs(x) for x in P_polys[i][K + 1:]) + r_rough[i])
        for i in range(8)
    ]
    jac_res = eval_jac_tm(X_tube_k, Q12_poly[:K + 1], Q13_poly[:K + 1], h_int)
    if jac_res is None:
        return None
    J_tube, r12_lo, r13_lo = jac_res

    # 4. Rigorous matrix residual E_W = sup |W'(tau) + W(tau) * J_tube(tau)| on [0, 1]
    E_W = [[0] * 8 for _ in range(8)]
    for i in range(8):
        for j in range(8):
            acc_c = [(k + 1) * W_int[i][j][k + 1] for k in range(K)] + [0]
            acc_r = 0
            for l in range(8):
                Jlj = J_tube[l][j]
                if Jlj is not None:
                    pc, pr = tm_mul((W_int[i][l], 0), Jlj)
                    for k in range(K + 1):
                        acc_c[k] += pc[k]
                    acc_r += pr
            E_W[i][j] = sum(abs(x) for x in acc_c) + acc_r

    # 5. Rigorous a priori contraction check (proves |e(tau)| <= r_tight < r_rough on [0, 1])
    EWr = [ceil_shift(sum(E_W[i][j] * r_rough[j] for j in range(8)), P) for i in range(8)]
    rhs_check = [
        Ve0_bound[i]
        + ceil_shift(sum(V_max[i][j] * (EWr[j] + Wrho[j]) + Delta_VW[i][j] * r_rough[j] for j in range(8)), P)
        for i in range(8)
    ]
    if any(rhs_check[i] >= r_rough[i] for i in range(8)):
        return None
    r_tight = rhs_check

    # 6. Rigorous no-binary-collision check r23(tau) = |u(tau)|^2 >= r23_lo > 0 on [0, 1]
    r23_lo = verify_no_binary_collision(P_polys[0], P_polys[1], r_tight[0], r_tight[1])
    if r23_lo <= 0:
        return None

    # 7. Rigorous end-of-step pullback transport: |e(1) - M * e_0| <= delta_step
    EWr_t = [ceil_shift(sum(E_W[i][j] * r_tight[j] for j in range(8)), P) for i in range(8)]
    delta_step = [
        ceil_shift(sum(abs(M_int[i][j]) * (EWr_t[j] + Wrho[j]) + Delta_MW[i][j] * r_tight[j] for j in range(8)), P)
        for i in range(8)
    ]
    x_next = [sum(P_polys[i]) for i in range(8)]

    # 8. Rigorous Lohner QR update using identity v = Q*(Qinv*v) + (I - Q*Qinv)*v
    MA_c, MA_e = mat_mul_int_bound(M_int, A_n)
    delta_tot = [delta_step[i] + sum(MA_e[i][j] for j in range(8)) for i in range(8)]
    r_end = [
        sum(abs(MA_c[i][j]) for j in range(8))
        + ceil_shift(sum(abs(M_int[i][j]) * d_n[j] for j in range(8)), P)
        + delta_tot[i]
        for i in range(8)
    ]

    QQ_c, QQ_e = mat_mul_int_bound(Q_int, Qinv_int)
    Delta_Q = [[abs(QQ_c[i][j] - (ONE if i == j else 0)) + QQ_e[i][j] for j in range(8)] for i in range(8)]
    QMA_c, QMA_e = mat_mul_int_bound(Qinv_int, MA_c)
    QM_c, QM_e = mat_mul_int_bound(Qinv_int, M_int)

    s_new = [
        sum(abs(QMA_c[i][j]) + QMA_e[i][j] for j in range(8))
        + ceil_shift(sum((abs(QM_c[i][j]) + QM_e[i][j]) * d_n[j] for j in range(8)), P)
        + ceil_shift(sum(abs(Qinv_int[i][j]) * delta_tot[j] for j in range(8)), P)
        for i in range(8)
    ]

    A_next = [[0] * 8 for _ in range(8)]
    d_next = [0] * 8
    for i in range(8):
        rem_q = 0
        for j in range(8):
            prod = Q_int[i][j] * s_new[j]
            A_next[i][j] = prod >> P
            rem_q += prod & MASK
        dq_err = sum(Delta_Q[i][j] * r_end[j] for j in range(8))
        d_next[i] = ceil_shift(rem_q + dq_err, P)

    # 9. Rigorous physical time increment dt = h * int_0^1 |u(tau)|^2 dtau > 0
    u2n_tube = tm_add(tm_sq((P_polys[0], r_tight[0])), tm_sq((P_polys[1], r_tight[1])))
    uc, ur = u2n_tube
    int_lo = sum(ck // (k + 1) for k, ck in enumerate(uc)) - ur
    int_hi = sum(ceil_div(ck, k + 1) for k, ck in enumerate(uc)) + ur
    dt_lo = max((int_lo * h_int) >> P, (r23_lo * h_int) >> P)
    dt_hi = ceil_shift(int_hi * h_int, P)
    if dt_lo <= 0 or dt_hi < dt_lo:
        return None

    return x_next, A_next, d_next, dt_lo, dt_hi, r23_lo, r12_lo, r13_lo, rho_res


# ============================================================================
# TRUSTED KERNEL PART 3: Exact Rational Interval Arithmetic & Terminal Escape,
# Bounded Binary, and Global Collision-Free Proof for ALL t >= T
# ============================================================================

def fiv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def fiv_sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def fiv_mul(a, b):
    ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(ps), max(ps))


def fiv_sq(a):
    lo, hi = a
    if lo >= 0:
        return (lo * lo, hi * hi)
    if hi <= 0:
        return (hi * hi, lo * lo)
    return (Fraction(0), max(lo * lo, hi * hi))


def fiv_div(a, b):
    assert b[0] > 0 or b[1] < 0
    return fiv_mul(a, (Fraction(1, 1) / b[1], Fraction(1, 1) / b[0]))


def fiv_scale(a, c):
    if c >= 0:
        return (a[0] * c, a[1] * c)
    return (a[1] * c, a[0] * c)


def fiv_sqrt(a):
    assert a[0] >= 0
    lo, _ = frac_sqrt_interval(a[0])
    _, hi = frac_sqrt_interval(a[1])
    return (lo, hi)


def fiv_abs(a):
    lo, hi = a
    if lo >= 0:
        return (lo, hi)
    if hi <= 0:
        return (-hi, -lo)
    return (Fraction(0), max(-lo, hi))


def verify_terminal_escape(x_end, A_end, d_end):
    """Exact rational verification of invariant containment and the asymptotic
    escape + bounded binary + no-collision theorem for all t >= T.

    Returns (ok, diag_dict). All comparisons use exact fractions.Fraction, and
    all decimal strings in diag_dict are strictly outward-rounded from exact Fractions.
    """
    if not _is_int_list(x_end, 8) or not _is_int_matrix8(A_end) or not _is_int_list(d_end, 8) or any(v < 0 for v in d_end):
        return False, {"reason": "malformed terminal enclosure"}
    # Exact rational intervals for all 8 state coordinates at S_end
    ivs = []
    for i in range(8):
        rad = sum(abs(A_end[i][j]) for j in range(8)) + d_end[i]
        ivs.append((Fraction(x_end[i] - rad, ONE), Fraction(x_end[i] + rad, ONE)))
    u1, u2, w1, w2, Rx, Ry, vRx, vRy = ivs

    # Exact constants
    alpha = Fraction(5, 9)
    beta = Fraction(4, 9)
    E0 = Fraction(-769, 60)
    mu23 = Fraction(20, 9)
    mu1 = Fraction(9, 4)
    M_tot = Fraction(12, 1)
    m1m2 = Fraction(12, 1)
    m1m3 = Fraction(15, 1)
    m2m3 = Fraction(20, 1)

    # Exact state quantities at T
    u1_sq = fiv_sq(u1); u2_sq = fiv_sq(u2)
    rx = fiv_sub(u1_sq, u2_sq)
    ry = fiv_scale(fiv_mul(u1, u2), Fraction(2))
    r23 = fiv_add(u1_sq, u2_sq)
    if r23[0] <= 0:
        return False, {"reason": "r23 not strictly positive"}

    rho_sq = fiv_add(fiv_sq(Rx), fiv_sq(Ry))
    if rho_sq[0] <= 0:
        return False, {"reason": "rho not strictly positive"}
    rho = fiv_sqrt(rho_sq)
    rdot_num = fiv_add(fiv_mul(Rx, vRx), fiv_mul(Ry, vRy))
    drho = fiv_div(rdot_num, rho)

    # Exact binary and escaper angular momenta:
    # L23 = mu23 * (r x v_r) = 2 * mu23 * (u1*w2 - u2*w1) = (40/9)*(u1*w2 - u2*w1)
    L23 = fiv_scale(fiv_sub(fiv_mul(u1, w2), fiv_mul(u2, w1)), Fraction(40, 9))
    L1 = fiv_scale(fiv_sub(fiv_mul(Rx, vRy), fiv_mul(Ry, vRx)), mu1)
    L_tot = fiv_add(L23, L1)

    # Exact energy defect Delta = 2*|w|^2 - 9 - |u|^2 * h23
    d12x = fiv_add(Rx, fiv_scale(rx, alpha))
    d12y = fiv_add(Ry, fiv_scale(ry, alpha))
    d13x = fiv_sub(Rx, fiv_scale(rx, beta))
    d13y = fiv_sub(Ry, fiv_scale(ry, beta))
    r12_sq = fiv_add(fiv_sq(d12x), fiv_sq(d12y))
    r13_sq = fiv_add(fiv_sq(d13x), fiv_sq(d13y))
    if r12_sq[0] <= 0 or r13_sq[0] <= 0:
        return False, {"reason": "r12 or r13 not positive"}
    r12 = fiv_sqrt(r12_sq)
    r13 = fiv_sqrt(r13_sq)
    vR_sq = fiv_add(fiv_sq(vRx), fiv_sq(vRy))
    h23 = fiv_scale(
        fiv_add(
            fiv_sub((E0, E0), fiv_scale(vR_sq, Fraction(9, 8))),
            fiv_add(fiv_div((m1m2, m1m2), r12), fiv_div((m1m3, m1m3), r13)),
        ),
        Fraction(9, 20),
    )
    w_sq = fiv_add(fiv_sq(w1), fiv_sq(w2))
    Delta = fiv_sub(fiv_sub(fiv_scale(w_sq, Fraction(2)), (Fraction(9), Fraction(9))), fiv_mul(r23, h23))

    # Independent invariant cross-checks: exact invariants MUST lie inside enclosures!
    if not (Delta[0] <= 0 <= Delta[1]):
        return False, {"reason": "energy defect Delta does not enclose 0"}
    if not (L_tot[0] <= 0 <= L_tot[1]):
        return False, {"reason": "total angular momentum L_tot does not enclose 0"}

    # Explicit rational witnesses for the bootstrap theorem
    r_star = Fraction(3, 2)
    v_inf = Fraction(2, 1)
    L_min = Fraction(1, 2)

    rho0 = rho[0]
    u0 = rho0 - alpha * r_star
    u0_beta = rho0 - beta * r_star

    # Condition 1: initial bootstrap strict inequalities at T
    c1 = (r23[1] < r_star) and (u0 > 0) and (drho[0] > 0)

    # Condition 2: hyperbolic escape W_0 = (1/2)*drho(T)^2 - M/(rho(T) - alpha*r_star) > (1/2)*v_inf^2
    W0_lo = Fraction(1, 2) * drho[0] * drho[0] - M_tot / u0 if u0 > 0 else Fraction(-1)
    c2 = W0_lo > Fraction(1, 2) * v_inf * v_inf

    # Condition 3: total-energy bound on binary separation |r(t)| <= m2*m3/B < r_star
    U_out = (m1m2 / u0 + m1m3 / u0_beta) if (u0 > 0 and u0_beta > 0) else Fraction(10**9)
    B_lo = (-E0) + Fraction(1, 2) * mu1 * v_inf * v_inf - U_out
    c3a = (E0 + U_out) < 0
    c3b = B_lo > (m2m3 / r_star)

    # Condition 4: tidal torque bound |L23(t)| >= |L23(T)| - Delta_L > L_min > 0
    # 3 * mu23 * m1 = 3 * (20/9) * 3 = 20 exactly.
    Delta_L = (
        Fraction(20, 1) * r_star * r_star / v_inf
        * (Fraction(1, 2) / (u0 * u0) + (alpha * r_star) / (Fraction(3, 1) * u0 * u0 * u0))
        if u0 > 0 else Fraction(10**9)
    )
    abs_L23_lo = fiv_abs(L23)[0]
    L23_inf_lo = abs_L23_lo - Delta_L
    c4 = L23_inf_lo > L_min
    r_min = (L_min * L_min) / (Fraction(2, 1) * mu23 * m2m3)  # = 9 / 3200

    ok = c1 and c2 and c3a and c3b and c4
    # Strictly outward-rounded decimal diagnostics computed AFTER exact Fraction checks
    diag = {
        "rho_lo_floor": fmt_frac_floor(rho[0], 12),
        "drho_lo_floor": fmt_frac_floor(drho[0], 12),
        "r23_hi_ceil": fmt_frac_ceil(r23[1], 12),
        "r_bound_ceil": fmt_frac_ceil(m2m3 / B_lo, 12) if B_lo > 0 else None,
        "W0_lo_floor": fmt_frac_floor(W0_lo, 12),
        "half_v_inf_sq": str(Fraction(1, 2) * v_inf * v_inf),
        "abs_L23_lo_floor": fmt_frac_floor(abs_L23_lo, 12),
        "Delta_L_ceil": fmt_frac_ceil(Delta_L, 12),
        "L23_inf_lo_floor": fmt_frac_floor(L23_inf_lo, 12),
        "r_min_future_exact": f"{r_min.numerator}/{r_min.denominator}",
        "Delta_width_ceil": fmt_frac_ceil(Delta[1] - Delta[0], 20),
        "Ltot_width_ceil": fmt_frac_ceil(L_tot[1] - L_tot[0], 20),
    }
    return ok, diag


# ============================================================================
# UNTRUSTED HINT GENERATORS
# None of the functions below are trusted by the proof; every polynomial and
# matrix they produce is verified strictly by verify_step_from_hints above.
# ============================================================================

def f64_to_dyadic(x):
    if x == 0.0:
        return 0
    m, e = math.frexp(x)
    mi = int(math.ldexp(m, 53))
    sh = e - 53 + P
    return (mi << sh) if sh >= 0 else (mi >> (-sh))


def gen_scaled_taylor_hint(x0, h_int, order):
    """Generate candidate scaled-time Taylor polynomials P_polys[0..7], Q12, Q13."""
    n = order + 1
    ALPHA = (5 * ONE) // 9
    BETA = (4 * ONE) // 9
    E0 = (-769 * ONE) // 60
    INV_MU23 = (9 * ONE) // 20
    HALF_MU1 = (9 * ONE) // 8
    FAC_R = (4 * ONE) // 3

    u1 = [0]*n; u2 = [0]*n; w1 = [0]*n; w2 = [0]*n
    Rx = [0]*n; Ry = [0]*n; vRx = [0]*n; vRy = [0]*n
    u1[0], u2[0], w1[0], w2[0], Rx[0], Ry[0], vRx[0], vRy[0] = x0

    rx = [0]*n; ry = [0]*n; u2n = [0]*n
    d12x = [0]*n; d12y = [0]*n
    d13x = [0]*n; d13y = [0]*n
    s12 = [0]*n; s13 = [0]*n
    p12 = [0]*n; q12 = [0]*n
    p13 = [0]*n; q13 = [0]*n
    vR2 = [0]*n; h23 = [0]*n
    fx = [0]*n; fy = [0]*n
    aRx = [0]*n; aRy = [0]*n
    zx = [0]*n; zy = [0]*n
    inv_s12_0 = 0; inv_s13_0 = 0

    def conv(a, b, k):
        s = 0
        for j in range(k + 1):
            s += a[j] * b[k - j]
        return s >> P

    def conv_sq(a, k):
        s = 0
        half = k >> 1
        if k & 1:
            for j in range(half + 1):
                s += a[j] * a[k - j]
            return (s << 1) >> P
        for j in range(half):
            s += a[j] * a[k - j]
        return ((s << 1) + a[half] * a[half]) >> P

    def update_aux(k):
        nonlocal inv_s12_0, inv_s13_0
        u1sq = conv_sq(u1, k); u2sq = conv_sq(u2, k)
        rx[k] = u1sq - u2sq
        ry[k] = conv(u1, u2, k) << 1
        u2n[k] = u1sq + u2sq
        d12x[k] = Rx[k] + ((ALPHA * rx[k]) >> P)
        d12y[k] = Ry[k] + ((ALPHA * ry[k]) >> P)
        d13x[k] = Rx[k] - ((BETA * rx[k]) >> P)
        d13y[k] = Ry[k] - ((BETA * ry[k]) >> P)
        s12[k] = conv_sq(d12x, k) + conv_sq(d12y, k)
        s13[k] = conv_sq(d13x, k) + conv_sq(d13y, k)
        if k == 0:
            if s12[0] <= 0 or s13[0] <= 0:
                raise ValueError("non-positive pair distance squared")
            r12_0 = math.isqrt(s12[0] << P)
            p12[0] = (ONE * ONE) // r12_0
            inv_s12_0 = (ONE * ONE) // s12[0]
            q12[0] = (p12[0] * inv_s12_0) >> P
            r13_0 = math.isqrt(s13[0] << P)
            p13[0] = (ONE * ONE) // r13_0
            inv_s13_0 = (ONE * ONE) // s13[0]
            q13[0] = (p13[0] * inv_s13_0) >> P
        else:
            ap12 = aq12 = ap13 = aq13 = 0
            twok = k << 1
            for j in range(1, k + 1):
                cp = twok - j; cq = twok + j
                sj12 = s12[j]; sj13 = s13[j]
                ap12 += cp * sj12 * p12[k - j]
                aq12 += cq * sj12 * q12[k - j]
                ap13 += cp * sj13 * p13[k - j]
                aq13 += cq * sj13 * q13[k - j]
            p12[k] = -(((ap12 >> P) * inv_s12_0) >> P) // twok
            q12[k] = -(((aq12 >> P) * inv_s12_0) >> P) // twok
            p13[k] = -(((ap13 >> P) * inv_s13_0) >> P) // twok
            q13[k] = -(((aq13 >> P) * inv_s13_0) >> P) // twok
        vR2[k] = conv_sq(vRx, k) + conv_sq(vRy, k)
        if k == 0:
            h23[0] = (INV_MU23 * (E0 - ((HALF_MU1 * vR2[0]) >> P) + 12 * p12[0] + 15 * p13[0])) >> P
        else:
            h23[k] = (INV_MU23 * (-((HALF_MU1 * vR2[k]) >> P) + 12 * p12[k] + 15 * p13[k])) >> P
        c12x = conv(d12x, q12, k); c12y = conv(d12y, q12, k)
        c13x = conv(d13x, q13, k); c13y = conv(d13y, q13, k)
        fx[k] = 3 * (c13x - c12x); fy[k] = 3 * (c13y - c12y)
        aRx[k] = -((FAC_R * (4 * c12x + 5 * c13x)) >> P)
        aRy[k] = -((FAC_R * (4 * c12y + 5 * c13y)) >> P)
        zx[k] = conv(u1, fx, k) + conv(u2, fy, k)
        zy[k] = conv(u1, fy, k) - conv(u2, fx, k)

    update_aux(0)
    for k in range(order):
        kp1 = k + 1
        u1[kp1] = ((w1[k] * h_int) >> P) // kp1
        u2[kp1] = ((w2[k] * h_int) >> P) // kp1
        w1[kp1] = (((conv(h23, u1, k) + conv(u2n, zx, k)) * h_int) >> P) // (2 * kp1)
        w2[kp1] = (((conv(h23, u2, k) + conv(u2n, zy, k)) * h_int) >> P) // (2 * kp1)
        Rx[kp1] = ((conv(u2n, vRx, k) * h_int) >> P) // kp1
        Ry[kp1] = ((conv(u2n, vRy, k) * h_int) >> P) // kp1
        vRx[kp1] = ((conv(u2n, aRx, k) * h_int) >> P) // kp1
        vRy[kp1] = ((conv(u2n, aRy, k) * h_int) >> P) // kp1
        update_aux(kp1)
    return [u1, u2, w1, w2, Rx, Ry, vRx, vRy], p12, p13


def mat_inv_f64(A):
    n = 8
    M = [[float(A[i][j]) for j in range(n)] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-300:
            return None
        inv_d = 1.0 / d
        rc = M[col]
        for j in range(col, 2 * n):
            rc[j] *= inv_d
        for r in range(n):
            if r != col:
                f = M[r][col]
                if f != 0.0:
                    rr = M[r]
                    for j in range(col, 2 * n):
                        rr[j] -= f * rc[j]
    return [row[n:] for row in M]


def qr_hint_f64(A_int):
    max_a = max(abs(A_int[i][j]) for i in range(8) for j in range(8))
    if max_a == 0:
        I = [[ONE if i == j else 0 for j in range(8)] for i in range(8)]
        return I, I
    shift = max(0, max_a.bit_length() - 50)
    Af = [[float(A_int[i][j] >> shift) for j in range(8)] for i in range(8)]
    norms = [sum(Af[i][j] * Af[i][j] for i in range(8)) for j in range(8)]
    perm = sorted(range(8), key=lambda j: -norms[j])
    cols = [[Af[i][j] for i in range(8)] for j in perm]
    Q_cols = []
    for c in cols:
        v = list(c)
        for _ in range(2):
            for q in Q_cols:
                dot = sum(v[i] * q[i] for i in range(8))
                for i in range(8):
                    v[i] -= dot * q[i]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > 1e-14:
            Q_cols.append([x / nrm for x in v])
        else:
            best_v = None
            best_n = -1.0
            for e_idx in range(8):
                v = [1.0 if i == e_idx else 0.0 for i in range(8)]
                for q in Q_cols:
                    dot = sum(v[i] * q[i] for i in range(8))
                    for i in range(8):
                        v[i] -= dot * q[i]
                nn = math.sqrt(sum(x * x for x in v))
                if nn > best_n:
                    best_n = nn
                    best_v = v
            Q_cols.append([x / best_n for x in best_v])
    Qf = [[Q_cols[j][i] for j in range(8)] for i in range(8)]
    Qinvf = mat_inv_f64(Qf)
    if Qinvf is None:
        I = [[ONE if i == j else 0 for j in range(8)] for i in range(8)]
        return I, I
    return (
        [[f64_to_dyadic(Qf[i][j]) for j in range(8)] for i in range(8)],
        [[f64_to_dyadic(Qinvf[i][j]) for j in range(8)] for i in range(8)],
    )


def gen_adjoint_hints_f64(P_polys, Q12_poly, Q13_poly, h_int, K):
    """Fast float64 hint generator for W(tau), V(tau), and M = approx inv(W(1))."""
    s_inv = 2.0 ** (-P)
    hf = float(h_int) * s_inv

    def pmul(a, b):
        res = [0.0] * (K + 1)
        for k in range(K + 1):
            sv = 0.0
            for j in range(k + 1):
                sv += a[j] * b[k - j]
            res[k] = sv
        return res

    def padd(a, b):
        return [x + y for x, y in zip(a, b)]

    def psub(a, b):
        return [x - y for x, y in zip(a, b)]

    def pscl(a, c):
        return [c * x for x in a]

    u1 = [P_polys[0][k] * s_inv for k in range(K + 1)]
    u2 = [P_polys[1][k] * s_inv for k in range(K + 1)]
    Rx = [P_polys[4][k] * s_inv for k in range(K + 1)]
    Ry = [P_polys[5][k] * s_inv for k in range(K + 1)]
    vRx = [P_polys[6][k] * s_inv for k in range(K + 1)]
    vRy = [P_polys[7][k] * s_inv for k in range(K + 1)]
    p12 = [Q12_poly[k] * s_inv for k in range(K + 1)]
    p13 = [Q13_poly[k] * s_inv for k in range(K + 1)]

    u1sq = pmul(u1, u1); u2sq = pmul(u2, u2)
    rx = psub(u1sq, u2sq); ry = pscl(pmul(u1, u2), 2.0); sig = padd(u1sq, u2sq)
    d12x = padd(Rx, pscl(rx, 5.0 / 9.0)); d12y = padd(Ry, pscl(ry, 5.0 / 9.0))
    d13x = psub(Rx, pscl(rx, 4.0 / 9.0)); d13y = psub(Ry, pscl(ry, 4.0 / 9.0))
    p12_2 = pmul(p12, p12); q12 = pmul(p12, p12_2); g12 = pmul(q12, p12_2)
    p13_2 = pmul(p13, p13); q13 = pmul(p13, p13_2); g13 = pmul(q13, p13_2)
    vR2 = padd(pmul(vRx, vRx), pmul(vRy, vRy))
    h23 = padd(pscl(p12, 12.0), pscl(p13, 15.0))
    h23 = psub(h23, pscl(vR2, 9.0 / 8.0))
    h23[0] -= 769.0 / 60.0
    h23 = pscl(h23, 9.0 / 20.0)
    c12x = pmul(d12x, q12); c12y = pmul(d12y, q12)
    c13x = pmul(d13x, q13); c13y = pmul(d13y, q13)
    fx = pscl(psub(c13x, c12x), 3.0); fy = pscl(psub(c13y, c12y), 3.0)
    aRx = pscl(padd(pscl(c12x, 4.0), pscl(c13x, 5.0)), -4.0 / 3.0)
    aRy = pscl(padd(pscl(c12y, 4.0), pscl(c13y, 5.0)), -4.0 / 3.0)
    zx = padd(pmul(u1, fx), pmul(u2, fy)); zy = psub(pmul(u1, fy), pmul(u2, fx))

    T12_xx = psub(q12, pscl(pmul(pmul(d12x, d12x), g12), 3.0))
    T12_xy = pscl(pmul(pmul(d12x, d12y), g12), -3.0)
    T12_yy = psub(q12, pscl(pmul(pmul(d12y, d12y), g12), 3.0))
    T13_xx = psub(q13, pscl(pmul(pmul(d13x, d13x), g13), 3.0))
    T13_xy = pscl(pmul(pmul(d13x, d13y), g13), -3.0)
    T13_yy = psub(q13, pscl(pmul(pmul(d13y, d13y), g13), 3.0))

    AF_xx = pscl(psub(T13_xx, T12_xx), 3.0)
    AF_xy = pscl(psub(T13_xy, T12_xy), 3.0)
    AF_yy = pscl(psub(T13_yy, T12_yy), 3.0)
    MBF_xx = pscl(padd(pscl(T13_xx, 4.0), pscl(T12_xx, 5.0)), -1.0 / 3.0)
    MBF_xy = pscl(padd(pscl(T13_xy, 4.0), pscl(T12_xy, 5.0)), -1.0 / 3.0)
    MBF_yy = pscl(padd(pscl(T13_yy, 4.0), pscl(T12_yy, 5.0)), -1.0 / 3.0)
    tw_u1 = pscl(u1, 2.0); tw_u2 = pscl(u2, 2.0)
    BF_00 = padd(pmul(MBF_xx, tw_u1), pmul(MBF_xy, tw_u2))
    BF_01 = psub(pmul(MBF_xy, tw_u1), pmul(MBF_xx, tw_u2))
    BF_10 = padd(pmul(MBF_xy, tw_u1), pmul(MBF_yy, tw_u2))
    BF_11 = psub(pmul(MBF_yy, tw_u1), pmul(MBF_xy, tw_u2))
    Aa_xx = pscl(padd(pscl(T12_xx, 4.0), pscl(T13_xx, 5.0)), -4.0 / 3.0)
    Aa_xy = pscl(padd(pscl(T12_xy, 4.0), pscl(T13_xy, 5.0)), -4.0 / 3.0)
    Aa_yy = pscl(padd(pscl(T12_yy, 4.0), pscl(T13_yy, 5.0)), -4.0 / 3.0)
    MAa_xx = pscl(AF_xx, 80.0 / 81.0); MAa_xy = pscl(AF_xy, 80.0 / 81.0); MAa_yy = pscl(AF_yy, 80.0 / 81.0)
    Ba_00 = padd(pmul(MAa_xx, tw_u1), pmul(MAa_xy, tw_u2))
    Ba_01 = psub(pmul(MAa_xy, tw_u1), pmul(MAa_xx, tw_u2))
    Ba_10 = padd(pmul(MAa_xy, tw_u1), pmul(MAa_yy, tw_u2))
    Ba_11 = psub(pmul(MAa_yy, tw_u1), pmul(MAa_xy, tw_u2))
    dzR_00 = padd(pmul(u1, AF_xx), pmul(u2, AF_xy)); dzR_01 = padd(pmul(u1, AF_xy), pmul(u2, AF_yy))
    dzR_10 = psub(pmul(u1, AF_xy), pmul(u2, AF_xx)); dzR_11 = psub(pmul(u1, AF_yy), pmul(u2, AF_xy))
    dzu_00 = padd(fx, padd(pmul(u1, BF_00), pmul(u2, BF_10)))
    dzu_01 = padd(fy, padd(pmul(u1, BF_01), pmul(u2, BF_11)))
    dzu_10 = padd(fy, psub(pmul(u1, BF_10), pmul(u2, BF_00)))
    dzu_11 = psub(psub(pmul(u1, BF_11), pmul(u2, BF_01)), fx)

    Jf = [[None] * 8 for _ in range(8)]
    Jf[0][2] = [hf] + [0.0] * K; Jf[1][3] = [hf] + [0.0] * K
    Jf[2][0] = pscl(padd(padd(h23, pscl(pmul(u1, zx), 4.0)), pmul(sig, dzu_00)), 0.5 * hf)
    Jf[2][1] = pscl(padd(pscl(padd(pmul(u1, zy), pmul(zx, u2)), 2.0), pmul(sig, dzu_01)), 0.5 * hf)
    Jf[3][0] = pscl(padd(pscl(padd(pmul(u2, zx), pmul(zy, u1)), 2.0), pmul(sig, dzu_10)), 0.5 * hf)
    Jf[3][1] = pscl(padd(padd(h23, pscl(pmul(u2, zy), 4.0)), pmul(sig, dzu_11)), 0.5 * hf)
    Jf[2][4] = pscl(padd(pscl(pmul(u1, aRx), 81.0 / 80.0), pmul(sig, dzR_00)), 0.5 * hf)
    Jf[2][5] = pscl(padd(pscl(pmul(u1, aRy), 81.0 / 80.0), pmul(sig, dzR_01)), 0.5 * hf)
    Jf[3][4] = pscl(padd(pscl(pmul(u2, aRx), 81.0 / 80.0), pmul(sig, dzR_10)), 0.5 * hf)
    Jf[3][5] = pscl(padd(pscl(pmul(u2, aRy), 81.0 / 80.0), pmul(sig, dzR_11)), 0.5 * hf)
    Jf[2][6] = pscl(pmul(u1, vRx), -81.0 / 160.0 * hf); Jf[2][7] = pscl(pmul(u1, vRy), -81.0 / 160.0 * hf)
    Jf[3][6] = pscl(pmul(u2, vRx), -81.0 / 160.0 * hf); Jf[3][7] = pscl(pmul(u2, vRy), -81.0 / 160.0 * hf)
    Jf[4][0] = pscl(pmul(vRx, tw_u1), hf); Jf[4][1] = pscl(pmul(vRx, tw_u2), hf); Jf[4][6] = pscl(sig, hf)
    Jf[5][0] = pscl(pmul(vRy, tw_u1), hf); Jf[5][1] = pscl(pmul(vRy, tw_u2), hf); Jf[5][7] = pscl(sig, hf)
    Jf[6][0] = pscl(padd(pmul(aRx, tw_u1), pmul(sig, Ba_00)), hf)
    Jf[6][1] = pscl(padd(pmul(aRx, tw_u2), pmul(sig, Ba_01)), hf)
    Jf[6][4] = pscl(pmul(sig, Aa_xx), hf); Jf[6][5] = pscl(pmul(sig, Aa_xy), hf)
    Jf[7][0] = pscl(padd(pmul(aRy, tw_u1), pmul(sig, Ba_10)), hf)
    Jf[7][1] = pscl(padd(pmul(aRy, tw_u2), pmul(sig, Ba_11)), hf)
    Jf[7][4] = pscl(pmul(sig, Aa_xy), hf); Jf[7][5] = pscl(pmul(sig, Aa_yy), hf)

    nz = [(i, j, Jf[i][j]) for i in range(8) for j in range(8) if Jf[i][j] is not None]
    Wf = [[[0.0] * (K + 1) for _ in range(8)] for _ in range(8)]
    Vf = [[[0.0] * (K + 1) for _ in range(8)] for _ in range(8)]
    for i in range(8):
        Wf[i][i][0] = 1.0
        Vf[i][i][0] = 1.0
    for k in range(K):
        inv_kp1 = 1.0 / (k + 1)
        for l, j, j_lj in nz:
            for i in range(8):
                sw = 0.0
                for m in range(k + 1):
                    sw += Wf[i][l][m] * j_lj[k - m]
                Wf[i][j][k + 1] -= sw * inv_kp1
        for i, l, j_il in nz:
            for j in range(8):
                sv = 0.0
                for m in range(k + 1):
                    sv += j_il[k - m] * Vf[l][j][m]
                Vf[i][j][k + 1] += sv * inv_kp1

    W1f = [[sum(Wf[i][j]) for j in range(8)] for i in range(8)]
    Mf = mat_inv_f64(W1f)
    if Mf is None:
        return None, None, None
    W_int = [[[f64_to_dyadic(Wf[i][j][k]) for k in range(K + 1)] for j in range(8)] for i in range(8)]
    V_int = [[[f64_to_dyadic(Vf[i][j][k]) for k in range(K + 1)] for j in range(8)] for i in range(8)]
    for i in range(8):
        for j in range(8):
            W_int[i][j][0] = ONE if i == j else 0
            V_int[i][j][0] = ONE if i == j else 0
    M_int = [[f64_to_dyadic(Mf[i][j]) for j in range(8)] for i in range(8)]
    return W_int, V_int, M_int


# ============================================================================
# Main Proof Driver
# ============================================================================

def build_exact_burrau_initial_enclosure():
    """Verify the exact Burrau initial data invariants and construct a dyadic
    enclosure containing the exact Levi-Civita initial state by exact membership.
    """
    m1, m2, m3 = Fraction(3), Fraction(4), Fraction(5)
    q1 = (Fraction(1), Fraction(3))
    q2 = (Fraction(-2), Fraction(-1))
    q3 = (Fraction(1), Fraction(-1))

    # Exact center-of-mass and zero-momentum check
    assert m1 * q1[0] + m2 * q2[0] + m3 * q3[0] == 0
    assert m1 * q1[1] + m2 * q2[1] + m3 * q3[1] == 0

    # Exact Jacobi coordinates at t = 0
    rx0 = q3[0] - q2[0]
    ry0 = q3[1] - q2[1]
    Rx0 = q1[0] - (m2 * q2[0] + m3 * q3[0]) / (m2 + m3)
    Ry0 = q1[1] - (m2 * q2[1] + m3 * q3[1]) / (m2 + m3)
    assert (rx0, ry0) == (Fraction(3), Fraction(0))
    assert (Rx0, Ry0) == (Fraction(4, 3), Fraction(4))

    # Exact initial energy check: E0 = -12/5 - 15/4 - 20/3 = -769/60
    r12_sq = (q1[0] - q2[0]) ** 2 + (q1[1] - q2[1]) ** 2
    r13_sq = (q1[0] - q3[0]) ** 2 + (q1[1] - q3[1]) ** 2
    r23_sq = (q3[0] - q2[0]) ** 2 + (q3[1] - q2[1]) ** 2
    assert r12_sq == 25 and r13_sq == 16 and r23_sq == 9
    E0 = -(m1 * m2) / Fraction(5) - (m1 * m3) / Fraction(4) - (m2 * m3) / Fraction(3)
    assert E0 == Fraction(-769, 60)

    # Dyadic enclosure of exact Levi-Civita state: u = (sqrt(3), 0), w = (0, 0),
    # R = (4/3, 4), v_R = (0, 0).
    u1_lo, u1_hi = isqrt_int_interval(3)
    Rx_lo = (4 * ONE) // 3
    Rx_hi = ceil_div(4 * ONE, 3)

    # Exact inclusion checks in Fraction arithmetic:
    # u1(0)^2 = 3 in [u1_lo/2^P, u1_hi/2^P]^2 and Rx(0) = 4/3 in [Rx_lo/2^P, Rx_hi/2^P]
    assert Fraction(u1_lo, ONE) ** 2 <= Fraction(3) <= Fraction(u1_hi, ONE) ** 2
    assert Fraction(Rx_lo, ONE) <= Fraction(4, 3) <= Fraction(Rx_hi, ONE)

    x0 = [u1_lo, 0, 0, 0, Rx_lo, 4 * ONE, 0, 0]
    A0 = [[0] * 8 for _ in range(8)]
    A0[0][0] = u1_hi - u1_lo
    A0[4][4] = Rx_hi - Rx_lo
    d0 = [0] * 8
    # Verify exact containment in x0 + A0*[-1,1]^8
    assert x0[0] - A0[0][0] <= u1_lo and u1_hi <= x0[0] + A0[0][0]
    assert x0[4] - A0[4][4] <= Rx_lo and Rx_hi <= x0[4] + A0[4][4]
    return x0, A0, d0


def prove_burrau_escape(x0=None, A_n=None, d_n=None, T_target=T_TARGET, verbose=True):
    """Run the full validated integration and terminal escape certification.
    Returns (certified_bool, summary_dict).
    """
    t_wall = time.time()
    if x0 is None:
        x0, A_n, d_n = build_exact_burrau_initial_enclosure()

    t_lo = 0
    t_hi = 0
    s_tot = 0
    steps = 0
    retries = 0
    min_r23_lo = None
    min_r12_lo = None
    min_r13_lo = None

    scale_f = float(ONE)
    h_int = ONE >> 4  # initial step hint 0.0625
    next_rep = 10 * ONE
    max_rho_cap = ONE >> 75

    while t_lo < T_target * ONE:
        accepted = None
        while accepted is None:
            try:
                P_polys, Q12_poly, Q13_poly = gen_scaled_taylor_hint(x0, h_int, N_ORD)
            except ValueError:
                P_polys = None

            if P_polys is not None:
                W_int, V_int, M_int = gen_adjoint_hints_f64(P_polys, Q12_poly, Q13_poly, h_int, K_ORD)
                if W_int is not None:
                    MA_hint, _ = mat_mul_int_bound(M_int, A_n)
                    Q_int, Qinv_int = qr_hint_f64(MA_hint)
                    res = verify_step_from_hints(
                        x0, A_n, d_n, h_int,
                        P_polys, Q12_poly, Q13_poly,
                        W_int, V_int, M_int, Q_int, Qinv_int,
                    )
                    if res is not None and max(res[8]) <= max_rho_cap:
                        accepted = (res, P_polys)

            if accepted is None:
                h_int = (h_int * 3) >> 2
                retries += 1
                if h_int < 1 or retries > 2000:
                    return False, {"reason": "step verification failed", "steps": steps, "t_lo": t_lo / scale_f}

        (x0, A_n, d_n, dt_lo, dt_hi, r23_lo, r12_lo, r13_lo, rho_res), P_polys = accepted
        t_lo += dt_lo
        t_hi += dt_hi
        s_tot += h_int
        steps += 1
        if min_r23_lo is None or r23_lo < min_r23_lo:
            min_r23_lo = r23_lo
        if min_r12_lo is None or r12_lo < min_r12_lo:
            min_r12_lo = r12_lo
        if min_r13_lo is None or r13_lo < min_r13_lo:
            min_r13_lo = r13_lo

        # Untrusted adaptive step-size prediction for next step
        err_last = max(max(abs(P_polys[i][N_ORD]) for i in range(8)), max(rho_res))
        err_f = err_last / scale_f
        if err_f > 0.0:
            fac = 0.85 * ((STEP_TOL / err_f) ** (1.0 / N_ORD))
            fac = max(0.5, min(1.3, fac))
        else:
            fac = 1.2
        h_int = max(1, f64_to_dyadic((h_int / scale_f) * fac))

        if verbose and (t_lo >= next_rep or t_lo >= T_target * ONE):
            max_rad = max(sum(abs(A_n[i][j]) for j in range(8)) + d_n[i] for i in range(8))
            rad_bits = math.log2(max_rad / scale_f) if max_rad > 0 else -999.0
            print(
                f"[t>={fmt_frac_floor(Fraction(t_lo, ONE), 2)}] steps={steps:4d} retries={retries:2d} "
                f"elapsed={time.time()-t_wall:5.1f}s max_rad=2^{rad_bits:+6.2f} "
                f"min_r23>={fmt_frac_floor(Fraction(min_r23_lo, ONE), 8)} "
                f"min_r13>={fmt_frac_floor(Fraction(min_r13_lo, ONE), 6)} "
                f"min_r12>={fmt_frac_floor(Fraction(min_r12_lo, ONE), 6)}",
                file=sys.stderr,
                flush=True,
            )
            next_rep += (5 if t_lo >= 55 * ONE else 10) * ONE

    ok, term_diag = verify_terminal_escape(x0, A_n, d_n)
    elapsed = time.time() - t_wall
    max_rad = max(sum(abs(A_n[i][j]) for j in range(8)) + d_n[i] for i in range(8))
    T_lo_str = fmt_frac_floor(Fraction(t_lo, ONE), 14)
    T_hi_str = fmt_frac_ceil(Fraction(t_hi, ONE), 14)
    T_width_str = fmt_frac_ceil(Fraction(t_hi - t_lo, ONE), 20)
    rad_ceil_str = fmt_frac_ceil(Fraction(max_rad, ONE), 22)
    summary = {
        "certified": ok,
        "elapsed_s": elapsed,
        "steps": steps,
        "retries": retries,
        "T_lo_floor": T_lo_str,
        "T_hi_ceil": T_hi_str,
        "T_width_ceil": T_width_str,
        "final_max_rad_ceil": rad_ceil_str,
        "final_max_rad_bits": math.log2(max_rad / scale_f) if max_rad > 0 else -999.0,
        "min_r23_lo_floor": fmt_frac_floor(Fraction(min_r23_lo, ONE), 10),
        "min_r12_lo_floor": fmt_frac_floor(Fraction(min_r12_lo, ONE), 10),
        "min_r13_lo_floor": fmt_frac_floor(Fraction(min_r13_lo, ONE), 10),
        "terminal": term_diag,
    }
    if verbose:
        print(
            f"[done] certified={ok} elapsed={elapsed:.2f}s steps={steps} retries={retries} "
            f"T=[{T_lo_str}, {T_hi_str}] T_width<={T_width_str} "
            f"final_rad<={rad_ceil_str} (2^{summary['final_max_rad_bits']:.2f}) "
            f"min_r23>={summary['min_r23_lo_floor']} "
            f"min_r13>={summary['min_r13_lo_floor']} "
            f"min_r12>={summary['min_r12_lo_floor']}",
            file=sys.stderr,
            flush=True,
        )
        print(f"[terminal] {json.dumps(term_diag)}", file=sys.stderr, flush=True)
    return ok, summary


def main():
    ok, _ = prove_burrau_escape(verbose=True)
    if ok:
        print(json.dumps({"interval": ["1", "1"]}))
    else:
        print(json.dumps({"interval": ["0", "1"]}))


if __name__ == "__main__":
    main()
