#!/usr/bin/env python3
"""
Certified converse-KAM upper bound on K* for the Chirikov-Taylor standard map:
  T_K(theta, p) = (theta + p' mod 2*pi, p'),   p' = p + K * sin(theta).

Result:
  Certifies rigorously that T_K has NO rotational invariant circle (RIC) for ANY
  parameter K in the entire continuum [0.971641, 63/64]. Combined with
  MacKay & Percival (1985) (no RIC for K >= 63/64 = 0.984375) and
  Figueras, Haro & Luque (2017, Thm. 6.1) (existence of the golden-mean RIC at
  K = 0.9716), this proves:
    K* in ["0.9716", "0.971641"].

Provenance:
  Direct adaptation of raidwaleed's PR #295003 (b542f0ea), building on rough93's
  PR #246918 (BFS subdivision replay) and consulting xor2k's PR #276421. Strictly
  improves on both PR #295003 (0.971650) and PR #299603 (nobody519, 0.971642).

Numerical rigor hardenings (closing every arithmetic obligation):
  1. Runtime 200-bit exact integer interval verification of all 32,769 trig table
     entries (no quadrant-symmetry assumption, no unitarity heuristic, no libm trig).
  2. Fail-closed NaN-safe runtime range checks in trig_center_f64 and trig_center_dd,
     including |th| <= 7.0, |tl| <= 1e-14, |rh| <= 1.2e-4, and |rl| <= 2e-20.
  3. Explicit inclusion of |s0l| and |c0l| in abs_s0_bnd, abs_c0_bnd, and sin_xi_bnd.
  4. Explicit rescaling underflow guards in all three stages (valid under both
     IEEE-754 gradual underflow and flush-to-zero up to 2^-1022).
  5. Explicit upper frame-norm guard (q1^2 + q2^2 <= 1.01) and momentum guard
     (|p0| <= 1e6) in all three stages.
  6. Exact dyadic 8x8 sub-cell matrices verified in fractions.Fraction with Higham
     Thm. 3.1 / gamma_14 dot-product error margin (48*u*W.|c| + 4*u*|vt0h|).
  7. Exact binary64 sweep-line tiling verifier + exact Fraction total-area check
     ruling out any gap or compensating overlap across all stages and decoded leaves.
  8. Pure-Python binary64 scalar tail kernel (m <= 6) eliminating small-m NumPy
     dispatch overhead while preserving bit-identical arithmetic.

Output:
  Prints {"interval": ["0.9716", "0.971641"]} on the last line of stdout.
"""

import base64
from collections import defaultdict
from fractions import Fraction
import json
import math
import sys
import time
import zlib
import numpy as np


def check(cond, msg):
    """Runtime-enforced invariant check (never stripped under python -O)."""
    if not cond:
        raise RuntimeError(f"Certification check failed: {msg}")


# IEEE-754 binary64 unit roundoff u = 2^-53
U_ROUNDOFF = 2.0 ** -53
UP_MUL = 1.0 + 2.0 ** -45
DOWN_MUL = 1.0 - 2.0 ** -47
SUBNORM_PAD = 1e-290
SPLIT = 134217729.0  # 2**27 + 1 (exact Veltkamp/Dekker split constant)

INV6_FL = 1.0 / 6.0
INV24_FL = 1.0 / 24.0
INV120_FL = 1.0 / 120.0
INV720_FL = 1.0 / 720.0
INV6_UP = float(np.nextafter(1.0 / 6.0, np.inf))
INV24_UP = float(np.nextafter(1.0 / 24.0, np.inf))
INV120_UP = float(np.nextafter(1.0 / 120.0, np.inf))
INV720_UP = float(np.nextafter(1.0 / 720.0, np.inf))
check(Fraction(INV6_UP) > Fraction(1, 6), "INV6_UP")
check(Fraction(INV24_UP) > Fraction(1, 24), "INV24_UP")
check(Fraction(INV120_UP) > Fraction(1, 120), "INV120_UP")
check(Fraction(INV720_UP) > Fraction(1, 720), "INV720_UP")

# Exact binary64 dyadic shear slope c_0 = 2023400 / 2^24 = 0.12060403823852539
C_SHEAR_NUM = 2023400
C_SHEAR_DEN = 1 << 24
C_SHEAR = C_SHEAR_NUM / C_SHEAR_DEN
check(Fraction(C_SHEAR) == Fraction(C_SHEAR_NUM, C_SHEAR_DEN), "C_SHEAR exact dyadic")


# ---- Double-double primitives ----
def split_val(a):
    c = SPLIT * a
    ah = c - (c - a)
    return ah, a - ah


def two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def two_prod_ps(a, ah, al, b, bh, bl):
    p = a * b
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(ah, al, bh, bl):
    sh, sl = two_sum(ah, bh)
    return two_sum(sh, sl + (al + bl))


def dd_sub(ah, al, bh, bl):
    sh, sl = two_sum(ah, -bh)
    return two_sum(sh, sl + (al - bl))


def dd_mul_ps(a, ah, al, a_lo, b, bh, bl, b_lo):
    p, pe = two_prod_ps(a, ah, al, b, bh, bl)
    return two_sum(p, pe + (a * b_lo + a_lo * b))


# ---- Self-certified Machin pi and 32768-entry double-double trig table ----
def build_pi_and_trig_table():
    def atan_bounds(inv_x, pairs):
        x = Fraction(1, inv_x)
        x2 = x * x
        term = x
        s = Fraction(0)
        for j in range(2 * pairs):
            s = s + term / (2 * j + 1) if j % 2 == 0 else s - term / (2 * j + 1)
            term *= x2
        lo = s
        hi = s + term / (4 * pairs + 1)
        check(lo < hi, "atan_bounds")
        return lo, hi

    a5_lo, a5_hi = atan_bounds(5, 28)
    a239_lo, a239_hi = atan_bounds(239, 10)
    pi_lo_rat = 4 * (4 * a5_lo - a239_hi)
    pi_hi_rat = 4 * (4 * a5_hi - a239_lo)
    check(pi_lo_rat < pi_hi_rat, "pi bracket order")
    check(pi_hi_rat - pi_lo_rat < Fraction(1, 10 ** 40), "pi bracket width")

    def to_dd_checked(r_lo, r_hi, err_pow):
        hi = float(r_lo)
        lo = float(r_lo - Fraction(hi))
        err = max(abs(Fraction(hi) + Fraction(lo) - r_lo),
                  abs(Fraction(hi) + Fraction(lo) - r_hi))
        check(err < Fraction(1, 2 ** err_pow), f"to_dd_checked 2^-{err_pow}")
        return hi, lo

    pi_hi, pi_lo = to_dd_checked(pi_lo_rat, pi_hi_rat, 103)
    tpi_hi, tpi_lo = to_dd_checked(pi_lo_rat * 2, pi_hi_rat * 2, 102)
    check(max(abs(Fraction(pi_hi) - pi_lo_rat), abs(Fraction(pi_hi) - pi_hi_rat)) < Fraction(1, 2 ** 51), "pi_hi")
    check(max(abs(Fraction(tpi_hi) - 2 * pi_lo_rat), abs(Fraction(tpi_hi) - 2 * pi_hi_rat)) < Fraction(1, 2 ** 50), "tpi_hi")

    SHIFT = 130
    ONE = 1 << SHIFT
    N = 32768
    NQ = N // 4
    h_lo_r = pi_lo_rat / (N // 2)
    h_hi_r = pi_hi_rat / (N // 2)
    h_int = int((h_lo_r * ONE).numerator // (h_lo_r * ONE).denominator)
    check(abs(Fraction(h_int, ONE) - h_lo_r) < Fraction(1, 2 ** 128), "h_int lo")
    check(abs(Fraction(h_int, ONE) - h_hi_r) < Fraction(1, 2 ** 128), "h_int hi")

    def fp_mul(a, b):
        return (a * b) >> SHIFT

    h2 = fp_mul(h_int, h_int)
    sh = h_int; term = h_int
    for j in range(1, 6):
        term = fp_mul(term, h2) // ((2 * j) * (2 * j + 1))
        sh = sh - term if (j % 2 == 1) else sh + term
    ch = ONE; term = ONE
    for j in range(1, 6):
        term = fp_mul(term, h2) // ((2 * j - 1) * (2 * j))
        ch = ch - term if (j % 2 == 1) else ch + term

    s_q = [0] * (NQ + 1); c_q = [0] * (NQ + 1)
    s_q[0] = 0; c_q[0] = ONE
    sk, ck = 0, ONE
    for k in range(1, NQ + 1):
        sk, ck = fp_mul(sk, ch) + fp_mul(ck, sh), fp_mul(ck, ch) - fp_mul(sk, sh)
        s_q[k] = sk; c_q[k] = ck

    inv_one = 2.0 ** -SHIFT
    ah_arr = np.empty(N + 1); al_arr = np.empty(N + 1)
    sh_arr = np.empty(N + 1); sl_arr = np.empty(N + 1)
    ch_arr = np.empty(N + 1); cl_arr = np.empty(N + 1)

    def int_to_dd(val_int):
        hi = float(val_int) * inv_one
        hi_num, hi_den = hi.as_integer_ratio()
        rem_int = val_int - (hi_num << SHIFT) // hi_den
        lo = float(rem_int) * inv_one
        return hi, lo

    for k in range(N + 1):
        ah_arr[k], al_arr[k] = int_to_dd(k * h_int)
        quad = (k // NQ) & 3; rem = k % NQ
        if quad == 0: sv, cv = s_q[rem], c_q[rem]
        elif quad == 1: sv, cv = c_q[rem], -s_q[rem]
        elif quad == 2: sv, cv = -s_q[rem], -c_q[rem]
        else: sv, cv = -c_q[rem], s_q[rem]
        sh_arr[k], sl_arr[k] = int_to_dd(sv)
        ch_arr[k], cl_arr[k] = int_to_dd(cv)

    # Independent 200-bit exact integer interval verification of ALL 32,769 entries
    # (no reliance on quadrant symmetry, unitarity heuristic, libm trig, or sampling)
    D = 1 << 200

    def trig_step_iv(parity):
        z0, z1 = h_lo_r, h_hi_r
        lo = hi = Fraction(0)
        for i in range(8):
            deg = parity + 2 * i
            p_t, q_t = z0 ** deg / math.factorial(deg), z1 ** deg / math.factorial(deg)
            lo, hi = (lo + p_t, hi + q_t) if i % 2 == 0 else (lo - q_t, hi - p_t)
        hi += z1 ** (16 + parity) / math.factorial(16 + parity)
        return int(lo * D), int(hi * D) + 1

    def pos_mul_iv(pair, positive):
        l, rv = pair
        p_t, q_t = positive
        return (l * (q_t if l < 0 else p_t)) // D, -((-rv * (p_t if rv < 0 else q_t)) // D)

    sh_iv, ch_iv = trig_step_iv(1), trig_step_iv(0)
    check(0 < sh_iv[0] <= sh_iv[1] and 0 < ch_iv[0] <= ch_iv[1], "trig_step_iv pos")
    step_iv = (int(h_lo_r * D), int(h_hi_r * D) + 1)
    sine_iv, cos_iv = (0, 0), (D, D)
    errs = [0] * 6
    ah_l = ah_arr.tolist(); al_l = al_arr.tolist()
    sh_l = sh_arr.tolist(); sl_l = sl_arr.tolist()
    ch_l = ch_arr.tolist(); cl_l = cl_arr.tolist()
    for i in range(N + 1):
        ang_iv = (i * step_iv[0], i * step_iv[1])
        for j, (iv, hv, lv) in enumerate(((ang_iv, ah_l[i], al_l[i]),
                                          (sine_iv, sh_l[i], sl_l[i]),
                                          (cos_iv, ch_l[i], cl_l[i]))):
            pn, pd = hv.as_integer_ratio()
            check(D % pd == 0, "table hi on 2^-200 grid")
            a_i = pn * (D // pd)
            qn, qd = lv.as_integer_ratio()
            check(D % qd == 0, "table lo on 2^-200 grid")
            b_i = qn * (D // qd)
            for t_i, val_i in enumerate((a_i, a_i + b_i)):
                e0 = abs(val_i - iv[0]); e1 = abs(val_i - iv[1])
                em = e0 if e0 > e1 else e1
                if em > errs[2 * j + t_i]:
                    errs[2 * j + t_i] = em
        sc_iv = pos_mul_iv(sine_iv, ch_iv); cs_iv = pos_mul_iv(cos_iv, sh_iv)
        cc_iv = pos_mul_iv(cos_iv, ch_iv); ss_iv = pos_mul_iv(sine_iv, sh_iv)
        sine_iv = (sc_iv[0] + cs_iv[0], sc_iv[1] + cs_iv[1])
        cos_iv = (cc_iv[0] - ss_iv[1], cc_iv[1] - ss_iv[0])
    bits = [200 - e.bit_length() for e in errs]
    check(all(b >= req for b, req in zip(bits, (51, 103, 54, 105, 54, 105))), f"200-bit trig table cert {bits}")
    check(bool(np.all(np.abs(al_arr) <= 2.0 ** -50)), "TAB_AL bound")
    check(bool(np.all(np.abs(sl_arr) <= 2.0 ** -53)), "TAB_SL bound")
    check(bool(np.all(np.abs(cl_arr) <= 2.0 ** -53)), "TAB_CL bound")
    check(bool(np.all(np.abs(sh_arr) <= 1.0)), "TAB_SH bound")
    check(bool(np.all(np.abs(ch_arr) <= 1.0)), "TAB_CH bound")

    sh_hi, sh_lo = split_val(sh_arr)
    ch_hi, ch_lo = split_val(ch_arr)
    inv_h = float(Fraction(N) / (2 * pi_lo_rat))
    return (pi_lo_rat, pi_hi_rat, pi_hi, pi_lo, tpi_hi, tpi_lo, inv_h,
            ah_arr, al_arr, sh_arr, sl_arr, ch_arr, cl_arr,
            sh_hi, sh_lo, ch_hi, ch_lo, bits)


(PI_LO_RAT, PI_HI_RAT, PI_HI, PI_LO, TPI_HI, TPI_LO, INV_H,
 TAB_AH, TAB_AL, TAB_SH, TAB_SL, TAB_CH, TAB_CL,
 TAB_SH_H, TAB_SH_L, TAB_CH_H, TAB_CH_L, TRIG_CERT_BITS) = build_pi_and_trig_table()

AH_L = TAB_AH.tolist(); AL_L = TAB_AL.tolist()
SH_L = TAB_SH.tolist(); SL_L = TAB_SL.tolist()
CH_L = TAB_CH.tolist(); CL_L = TAB_CL.tolist()
SHH_L = TAB_SH_H.tolist(); SHL_L = TAB_SH_L.tolist()
CHH_L = TAB_CH_H.tolist(); CHL_L = TAB_CH_L.tolist()

TRIG_F64_ERR = 2e-15
TRIG_DD_ERR = 1e-27


def trig_center_f64(t0):
    if not (len(t0) > 0 and float(np.max(np.abs(t0))) <= 7.0):
        raise RuntimeError("trig_center_f64 input out of certified range.")
    idx = np.rint(t0 * INV_H).astype(np.int64)
    if not (int(idx.min()) >= 0 and int(idx.max()) <= 32768):
        raise RuntimeError("trig_center_f64 index out of certified range.")
    r = t0 - TAB_AH[idx]
    if not (float(np.max(np.abs(r))) <= 0.00012):
        raise RuntimeError("trig_center_f64 reduced angle out of certified range.")
    r2 = r * r
    sr = r * (1.0 - INV6_FL * r2)
    omc = 0.5 * r2
    sah = TAB_SH[idx]; cah = TAB_CH[idx]
    return sah + (cah * sr - sah * omc), cah - (sah * sr + cah * omc)


def trig_center_dd(th, tl):
    if not (len(th) > 0 and float(np.max(np.abs(th))) <= 7.0 and float(np.max(np.abs(tl))) <= 1e-14):
        raise RuntimeError("trig_center_dd input out of certified range.")
    idx = np.rint(th * INV_H).astype(np.int64)
    if not (int(idx.min()) >= 0 and int(idx.max()) <= 32768):
        raise RuntimeError("trig_center_dd index out of certified range.")
    ah = TAB_AH[idx]; al = TAB_AL[idx]
    sah = TAB_SH[idx]; sal = TAB_SL[idx]
    cah = TAB_CH[idx]; cal = TAB_CL[idx]
    sah_h = TAB_SH_H[idx]; sah_l = TAB_SH_L[idx]
    cah_h = TAB_CH_H[idx]; cah_l = TAB_CH_L[idx]

    rh, rl = dd_sub(th, tl, ah, al)
    if not (float(np.max(np.abs(rh))) <= 0.00012 and float(np.max(np.abs(rl))) <= 2e-20):
        raise RuntimeError("trig_center_dd reduced angle out of certified range.")

    rh_h, rh_l = split_val(rh)
    r2h, r2l = two_prod_ps(rh, rh_h, rh_l, rh, rh_h, rh_l)
    r2l = r2l + 2.0 * rh * rl

    sr_h = rh
    sr_l = rl + rh * r2h * (-INV6_FL + r2h * INV120_FL)
    omc_h = 0.5 * r2h
    omc_l = 0.5 * r2l + r2h * r2h * (-INV24_FL + r2h * INV720_FL)
    omc_hh, omc_hl = split_val(omc_h)

    t1h, t1l = two_prod_ps(cah, cah_h, cah_l, sr_h, rh_h, rh_l); t1l = t1l + cah * sr_l + cal * sr_h
    t2h, t2l = two_prod_ps(sah, sah_h, sah_l, omc_h, omc_hh, omc_hl); t2l = t2l + sah * omc_l + sal * omc_h
    ds_h, ds_l = dd_sub(t1h, t1l, t2h, t2l)
    sh, sl = dd_add(sah, sal, ds_h, ds_l)

    t3h, t3l = two_prod_ps(sah, sah_h, sah_l, sr_h, rh_h, rh_l); t3l = t3l + sah * sr_l + sal * sr_h
    t4h, t4l = two_prod_ps(cah, cah_h, cah_l, omc_h, omc_hh, omc_hl); t4l = t4l + cah * omc_l + cal * omc_h
    dc_h, dc_l = dd_add(t3h, t3l, t4h, t4l)
    ch, cl = dd_sub(cah, cal, dc_h, dc_l)
    return sh, sl, ch, cl


# ---- Fast 4-matrix exact dyadic M x M sub-cell shift matrices ----
MONOMS4 = [
    (1, 0), (0, 1),
    (2, 0), (1, 1), (0, 2),
    (3, 0), (2, 1), (1, 2), (0, 3),
    (4, 0), (3, 1), (2, 2), (1, 3), (0, 4),
]


def build_subcell_4mat(M=8):
    check(M > 0 and (M & (M - 1)) == 0, "subcell M power of 2")
    Q = M * M
    A = np.zeros((Q, 14), dtype=np.float64)
    B0 = np.zeros((Q, 14), dtype=np.float64)
    B1 = np.zeros((Q, 14), dtype=np.float64)
    H = np.zeros((Q, 14), dtype=np.float64)
    h = Fraction(1, M)
    area_check = Fraction(0)
    q = 0
    for a in range(M):
        u = Fraction(-M + 2 * a + 1, M)
        check(u - h == Fraction(-M + 2 * a, M) and u + h == Fraction(-M + 2 * a + 2, M), "subcell u contig")
        for b in range(M):
            v = Fraction(-M + 2 * b + 1, M)
            check(v - h == Fraction(-M + 2 * b, M) and v + h == Fraction(-M + 2 * b + 2, M), "subcell v contig")
            area_check += (2 * h) * (2 * h)
            for r, (i, j) in enumerate(MONOMS4):
                h_sum = Fraction(0)
                for p in range(i + 1):
                    cu = math.comb(i, p) * (u ** (i - p)) * (h ** p)
                    for t in range(j + 1):
                        cv = math.comb(j, t) * (v ** (j - t)) * (h ** t)
                        val = cu * cv
                        val_f = float(val)
                        check(Fraction(val_f) == val, f"subcell entry exact dyadic {val}")
                        if p == 0 and t == 0:
                            A[q, r] = val_f
                        elif p == 1 and t == 0:
                            B0[q, r] = val_f
                        elif p == 0 and t == 1:
                            B1[q, r] = val_f
                        else:
                            h_sum += abs(val)
                h_f = float(h_sum)
                if Fraction(h_f) < h_sum:
                    h_f = float(np.nextafter(h_f, np.inf))
                check(Fraction(h_f) >= h_sum, "H_q outward")
                H[q, r] = h_f
            q += 1
    check(area_check == Fraction(4, 1), "subcell cover area == 4")
    AB_stack = np.vstack([A, B0, B1])
    W = np.abs(A) + np.abs(B0) + np.abs(B1) + H
    H_plus_rnd = (H + 48.0 * U_ROUNDOFF * W) * UP_MUL
    return Q, AB_stack, H_plus_rnd


SC_Q8, SC_AB8, SC_HR8 = build_subcell_4mat(8)


def verify_startup():
    """Sanity/regression diagnostics (trig accuracy vs rational Taylor + negative control at K = 0.5)."""
    pts = np.array([0.0, 9.5e-5, 0.3, 1.2, 2.5, PI_HI, 4.7, 6.283])
    sh_, sl_, ch_, cl_ = trig_center_dd(pts, np.zeros_like(pts))
    s64, c64 = trig_center_f64(pts)
    for i, x in enumerate(pts):
        xr = Fraction(float(x))
        s_r = Fraction(0); c_r = Fraction(0)
        po = xr; pe = Fraction(1); x2 = xr * xr
        for j in range(45):
            sg = 1 if j % 2 == 0 else -1
            s_r += sg * po / math.factorial(2 * j + 1)
            c_r += sg * pe / math.factorial(2 * j)
            po *= x2; pe *= x2
        es_dd = abs(Fraction(float(sh_[i])) + Fraction(float(sl_[i])) - s_r)
        ec_dd = abs(Fraction(float(ch_[i])) + Fraction(float(cl_[i])) - c_r)
        es_64 = abs(Fraction(float(s64[i])) - s_r)
        ec_64 = abs(Fraction(float(c64[i])) - c_r)
        check(es_dd < Fraction(1, 10 ** 27) and ec_dd < Fraction(1, 10 ** 27), f"trig_dd verify idx={i}")
        check(es_64 < Fraction(2, 10 ** 15) and ec_64 < Fraction(2, 10 ** 15), f"trig_f64 verify idx={i}")

    p_nc = np.linspace(0.0, PI_HI, 201)
    th_nc = np.full(201, PI_HI)
    vt_nc = np.ones(201); vp_nc = np.full(201, 0.25)
    surv = np.ones(201, dtype=bool)
    for _ in range(200):
        s_nc, c_nc = trig_center_f64(th_nc)
        vp_nc = vp_nc + 0.5 * c_nc * vt_nc
        vt_nc = vt_nc + vp_nc
        surv &= (vt_nc > 0.0)
        p_nc = p_nc + 0.5 * s_nc
        th_nc = th_nc + p_nc
        th_nc = th_nc - np.floor(th_nc / TPI_HI) * TPI_HI
        th_nc = np.where(th_nc < 0.0, th_nc + TPI_HI, np.where(th_nc > TPI_HI, th_nc - TPI_HI, th_nc))
    check(int(np.count_nonzero(surv)) >= 50, "negative control at K=0.5 failed")


def exact_rect_area(kl, kh, pl, ph):
    area = Fraction(0)
    for a, b, c, d in zip(kl.tolist(), kh.tolist(), pl.tolist(), ph.tolist()):
        check(b > a and d > c, "non-degenerate box")
        area += (Fraction(b) - Fraction(a)) * (Fraction(d) - Fraction(c))
    return area


def verify_exact_tiling(rects, x0, x1, y0, y1):
    """Exact binary64 sweep-line tiling verifier: proves zero gaps and zero overlaps."""
    events = defaultdict(list)
    for i, (l, r, u, v) in enumerate(rects):
        check(x0 <= l < r <= x1 and y0 <= u < v <= y1, f"tiling bounds box {i}")
        events[l].append((i, True))
        events[r].append((i, False))
    check(min(events) == x0 and max(events) == x1, "tiling outer K edges")
    active = set()
    xs = sorted(events)
    for x in xs:
        for i, start in events[x]:
            if start:
                active.add(i)
            else:
                active.remove(i)
        if x == x1:
            check(not active, "tiling right edge clean")
            break
        y = y0
        for u, v in sorted(rects[i][2:] for i in active):
            check(u == y, f"tiling gap/overlap at K={x}: expected {y}, got {u}")
            y = v
        check(y == y1, f"tiling top edge at K={x}")
    return len(xs) - 1


# ---- Stage 1: Outer strips (f64 TM1 + 2D Lohner QR, hardened) ----
def certify_tm1_region(k_min_fl, k_max_fl, pt_lo_fl, pt_hi_fl, k_ref, c0=C_SHEAR, init_k=4, init_p=1024, max_iter=500):
    t_start = time.time()
    k_edges = np.linspace(k_min_fl, k_max_fl, init_k + 1); k_edges[0], k_edges[-1] = k_min_fl, k_max_fl
    p_edges = np.linspace(pt_lo_fl, pt_hi_fl, init_p + 1); p_edges[0], p_edges[-1] = pt_lo_fl, pt_hi_fl
    check(bool(np.all(k_edges[1:] > k_edges[:-1])) and bool(np.all(p_edges[1:] > p_edges[:-1])), "TM1 edges")

    stack = [(np.repeat(k_edges[:-1], init_p), np.repeat(k_edges[1:], init_p),
              np.tile(p_edges[:-1], init_k), np.tile(p_edges[1:], init_k), 0)]
    total_boxes = 0; max_depth = 0; max_k_used = 0

    while stack:
        kl, kh, pl, ph, depth = stack.pop()
        n = len(kl)
        if n == 0:
            continue
        if depth > max_depth:
            max_depth = depth
        total_boxes += n
        k0 = 0.5 * (kl + kh); dk = np.nextafter(np.maximum(k0 - kl, kh - k0), np.inf)
        pt0 = 0.5 * (pl + ph); dpt = np.nextafter(np.maximum(pt0 - pl, ph - pt0), np.inf)
        p0 = pt0 + c0 * (k0 - k_ref); pk = c0 * dk; pp = dpt.copy()
        t0 = np.full(n, PI_HI); tk = np.zeros(n); tp = np.zeros(n)
        q1 = np.ones(n); q2 = np.zeros(n); r1 = np.full(n, 2.0 ** -50)
        r2 = 8.0 * U_ROUNDOFF * (np.abs(pt0) + abs(c0) * (np.abs(k0) + abs(k_ref) + dk)) + 2.0 ** -50
        vt0 = np.ones(n); vtk = np.zeros(n); vtp = np.zeros(n)
        vp0 = 0.5 * k0; vpk = 0.5 * dk; vpp = np.zeros(n)
        vq1 = np.ones(n); vq2 = np.zeros(n); vr1 = np.full(n, 2.0 ** -52); vr2 = np.full(n, 2.0 ** -52)
        max_tk = np.zeros(n); max_tp = np.zeros(n); cur_idx = np.arange(n); undec = []

        for step in range(max_iter):
            s0, c0_t = trig_center_f64(t0)
            tr = (np.abs(q1) * r1 + np.abs(q2) * r2) * UP_MUL + SUBNORM_PAD
            rad_t = (np.abs(tk) + np.abs(tp) + tr) * UP_MUL + SUBNORM_PAD
            q_sc = (TRIG_F64_ERR * (1.0 + rad_t) + 0.5 * rad_t * rad_t) * UP_MUL + SUBNORM_PAD
            kc0 = k0 * c0_t; ks0 = k0 * s0; kck = c0_t * dk - ks0 * tk; kcp = -ks0 * tp
            kc_fl_err = 16.0 * U_ROUNDOFF * (np.abs(kc0) + np.abs(c0_t) * dk + np.abs(ks0) * (np.abs(tk) + np.abs(tp))) + SUBNORM_PAD
            kcr = (np.abs(ks0) * tr + np.abs(k0) * q_sc + dk * (np.abs(s0) * rad_t + q_sc) + kc_fl_err) * UP_MUL + SUBNORM_PAD
            vtr = (np.abs(vq1) * vr1 + np.abs(vq2) * vr2) * UP_MUL + SUBNORM_PAD
            rad_vt = (np.abs(vtk) + np.abs(vtp) + vtr) * UP_MUL + SUBNORM_PAD
            rad_kc = (np.abs(kck) + np.abs(kcp) + kcr) * UP_MUL + SUBNORM_PAD
            vp0_n = vp0 + kc0 * vt0; vpk_n = vpk + kc0 * vtk + vt0 * kck; vpp_n = vpp + kc0 * vtp + vt0 * kcp
            vt0_n = vt0 + vp0_n; vtk_n = vtk + vpk_n; vtp_n = vtp + vpp_n
            vp_fl_err = 16.0 * U_ROUNDOFF * (np.abs(vp0) + np.abs(kc0 * vt0) + np.abs(vpk) + np.abs(kc0 * vtk) + np.abs(vt0 * kck) + np.abs(vpp) + np.abs(kc0 * vtp) + np.abs(vt0 * kcp)) + SUBNORM_PAD
            vt_fl_err = 4.0 * U_ROUNDOFF * (np.abs(vt0) + np.abs(vp0_n) + np.abs(vtk) + np.abs(vpk_n) + np.abs(vtp) + np.abs(vpp_n)) + SUBNORM_PAD
            q_vp = (np.abs(vt0) * kcr + rad_kc * rad_vt + vp_fl_err) * UP_MUL + SUBNORM_PAD
            q_vt = vt_fl_err * UP_MUL + SUBNORM_PAD
            one_p_kc = 1.0 + kc0
            u1x = (one_p_kc * vq1 + vq2) * vr1; u1y = (kc0 * vq1 + vq2) * vr1; u2x = (-one_p_kc * vq2 + vq1) * vr2; u2y = (-kc0 * vq2 + vq1) * vr2
            dt_v_err = 24.0 * U_ROUNDOFF * (np.abs(one_p_kc) + 1.0) * (vr1 + vr2) + SUBNORM_PAD
            dot_v_err = 4.0 * U_ROUNDOFF * (np.abs(u1x) + np.abs(u1y) + np.abs(u2x) + np.abs(u2y)) + SUBNORM_PAD
            n1_sq = u1x * u1x + u1y * u1y; n2_sq = u2x * u2x + u2y * u2y; use1 = (n1_sq >= n2_sq) & (n1_sq > 0.0); use2 = (~use1) & (n2_sq > 0.0)
            ux = np.where(use1, u1x, np.where(use2, u2x, one_p_kc)); uy = np.where(use1, u1y, np.where(use2, u2y, kc0))
            inv_n = 1.0 / np.sqrt(ux * ux + uy * uy); nq1 = ux * inv_n; nq2 = uy * inv_n
            nq_sq = nq1 * nq1 + nq2 * nq2; sv_lo = nq_sq * DOWN_MUL; nq_l1 = np.abs(nq1) + np.abs(nq2)
            vr1 = ((np.abs(nq1 * u1x + nq2 * u1y) + np.abs(nq1 * u2x + nq2 * u2y) + np.abs(nq1 + nq2) * q_vp + np.abs(nq1) * q_vt + nq_l1 * (dt_v_err + dot_v_err)) / sv_lo) * UP_MUL + SUBNORM_PAD
            vr2 = ((np.abs(-nq2 * u1x + nq1 * u1y) + np.abs(-nq2 * u2x + nq1 * u2y) + np.abs(-nq2 + nq1) * q_vp + np.abs(nq2) * q_vt + nq_l1 * (dt_v_err + dot_v_err)) / sv_lo) * UP_MUL + SUBNORM_PAD
            vq1, vq2 = nq1, nq2; vt0, vtk, vtp = vt0_n, vtk_n, vtp_n; vp0, vpk, vpp = vp0_n, vpk_n, vpp_n
            vtr_n = (np.abs(vq1) * vr1 + np.abs(vq2) * vr2) * UP_MUL + SUBNORM_PAD; rad_vt_n = (np.abs(vtk) + np.abs(vtp) + vtr_n) * UP_MUL + SUBNORM_PAD
            vt_hi = np.nextafter(vt0 + rad_vt_n, np.inf)
            bad_v = (~np.isfinite(vt_hi)) | (~np.isfinite(sv_lo)) | (sv_lo <= 0.5) | (nq_sq > 1.01)
            killed = (~bad_v) & (vt_hi <= 0.0); indet = (~killed) & (bad_v | (rad_t > 0.25) | (vtr_n > 1e6))
            if bool(np.any(killed)) and (step + 1) > max_k_used:
                max_k_used = step + 1
            if bool(np.any(indet)):
                undec.append((cur_idx[indet], max_tk[indet], max_tp[indet]))
            if bool(np.any(killed)) or bool(np.any(indet)):
                keep = (~killed) & (~indet)
                if not np.any(keep):
                    break
                cur_idx = cur_idx[keep]; k0, dk = k0[keep], dk[keep]; p0, pk, pp = p0[keep], pk[keep], pp[keep]; t0, tk, tp = t0[keep], tk[keep], tp[keep]
                q1, q2, r1, r2 = q1[keep], q2[keep], r1[keep], r2[keep]; vt0, vtk, vtp = vt0[keep], vtk[keep], vtp[keep]; vp0, vpk, vpp = vp0[keep], vpk[keep], vpp[keep]
                vq1, vq2, vr1, vr2 = vq1[keep], vq2[keep], vr1[keep], vr2[keep]; s0, c0_t, kc0 = s0[keep], c0_t[keep], kc0[keep]
                rad_t, q_sc = rad_t[keep], q_sc[keep]; max_tk, max_tp = max_tk[keep], max_tp[keep]
            big = np.maximum(np.abs(vt0), np.abs(vp0)) > 1e6
            if np.any(big):
                inv_s = np.where(big, 2.0 ** -20, 1.0)
                vt0 *= inv_s; vtk *= inv_s; vtp *= inv_s; vp0 *= inv_s; vpk *= inv_s; vpp *= inv_s
                vr1 = vr1 * inv_s + np.where(big, SUBNORM_PAD, 0.0)
                vr2 = vr2 * inv_s + np.where(big, SUBNORM_PAD, 0.0)
            p0_n = p0 + k0 * s0; pk_n = pk + s0 * dk + kc0 * tk; pp_n = pp + kc0 * tp
            t0_raw = t0 + p0_n; tk_n = tk + pk_n; tp_n = tp + pp_n
            q_wrap = np.floor(t0_raw / TPI_HI); t0_n = t0_raw - q_wrap * TPI_HI
            neg_w = t0_n < 0.0
            if np.any(neg_w):
                t0_n = np.where(neg_w, t0_n + TPI_HI, t0_n)
            pos_w = t0_n > TPI_HI
            if np.any(pos_w):
                t0_n = np.where(pos_w, t0_n - TPI_HI, t0_n)
            p_fl_err = 16.0 * U_ROUNDOFF * (np.abs(p0) + np.abs(k0 * s0) + np.abs(pk) + np.abs(s0 * dk) + np.abs(kc0 * tk) + np.abs(pp) + np.abs(kc0 * tp)) + SUBNORM_PAD
            t_fl_err = 4.0 * U_ROUNDOFF * (np.abs(t0) + np.abs(p0_n) + np.abs(tk) + np.abs(pk_n) + np.abs(tp) + np.abs(pp_n) + np.abs(t0_raw)) + (np.abs(q_wrap) + 2.0) * 2.0 ** -48 + SUBNORM_PAD
            q_p = (np.abs(k0) * q_sc + dk * (np.abs(c0_t) * rad_t + q_sc) + p_fl_err) * UP_MUL + SUBNORM_PAD; q_t = t_fl_err * UP_MUL + SUBNORM_PAD
            one_p_kc = 1.0 + kc0; w1x = (one_p_kc * q1 + q2) * r1; w1y = (kc0 * q1 + q2) * r1; w2x = (-one_p_kc * q2 + q1) * r2; w2y = (-kc0 * q2 + q1) * r2
            dt_o_err = 24.0 * U_ROUNDOFF * (np.abs(one_p_kc) + 1.0) * (r1 + r2) + SUBNORM_PAD; dot_o_err = 4.0 * U_ROUNDOFF * (np.abs(w1x) + np.abs(w1y) + np.abs(w2x) + np.abs(w2y)) + SUBNORM_PAD
            m1_sq = w1x * w1x + w1y * w1y; m2_sq = w2x * w2x + w2y * w2y; u1 = (m1_sq >= m2_sq) & (m1_sq > 0.0); u2 = (~u1) & (m2_sq > 0.0)
            wx = np.where(u1, w1x, np.where(u2, w2x, one_p_kc)); wy = np.where(u1, w1y, np.where(u2, w2y, kc0))
            inv_m = 1.0 / np.sqrt(wx * wx + wy * wy); mq1 = wx * inv_m; mq2 = wy * inv_m
            mq_sq = mq1 * mq1 + mq2 * mq2; so_lo = mq_sq * DOWN_MUL
            if np.any((~np.isfinite(so_lo)) | (so_lo <= 0.5) | (mq_sq > 1.01) | (np.abs(p0_n) > 1e6)):
                undec.append((cur_idx, max_tk, max_tp)); break
            mq_l1 = np.abs(mq1) + np.abs(mq2)
            r1 = ((np.abs(mq1 * w1x + mq2 * w1y) + np.abs(mq1 * w2x + mq2 * w2y) + np.abs(mq1 + mq2) * q_p + np.abs(mq1) * q_t + mq_l1 * (dt_o_err + dot_o_err)) / so_lo) * UP_MUL + SUBNORM_PAD
            r2 = ((np.abs(-mq2 * w1x + mq1 * w1y) + np.abs(-mq2 * w2x + mq1 * w2y) + np.abs(-mq2 + mq1) * q_p + np.abs(mq2) * q_t + mq_l1 * (dt_o_err + dot_o_err)) / so_lo) * UP_MUL + SUBNORM_PAD
            q1, q2 = mq1, mq2; p0, pk, pp = p0_n, pk_n, pp_n; t0, tk, tp = t0_n, tk_n, tp_n
            max_tk = np.maximum(max_tk, np.abs(tk)); max_tp = np.maximum(max_tp, np.abs(tp))
        else:
            undec.append((cur_idx, max_tk, max_tp))

        if not undec:
            continue
        rem = np.concatenate([x[0] for x in undec]); sk = np.concatenate([x[1] for x in undec]); sp = np.concatenate([x[2] for x in undec])
        rkl, rkh, rpl, rph = kl[rem], kh[rem], pl[rem], ph[rem]
        split_k = np.where((sk == 0.0) & (sp == 0.0), (rkh - rkl) >= (rph - rpl), sk >= sp)
        c_kl, c_kh, c_pl, c_ph = [], [], [], []
        if np.any(split_k):
            km = 0.5 * (rkl[split_k] + rkh[split_k])
            check(not bool(np.any((km <= rkl[split_k]) | (km >= rkh[split_k]))), "TM1 K underflow")
            c_kl.extend([rkl[split_k], km]); c_kh.extend([km, rkh[split_k]]); c_pl.extend([rpl[split_k], rpl[split_k]]); c_ph.extend([rph[split_k], rph[split_k]])
        if np.any(~split_k):
            pm = 0.5 * (rpl[~split_k] + rph[~split_k])
            check(not bool(np.any((pm <= rpl[~split_k]) | (pm >= rph[~split_k]))), "TM1 p underflow")
            c_kl.extend([rkl[~split_k], rkl[~split_k]]); c_kh.extend([rkh[~split_k], rkh[~split_k]]); c_pl.extend([rpl[~split_k], pm]); c_ph.extend([pm, rph[~split_k]])
        nkl, nkh, npl, nph = np.concatenate(c_kl), np.concatenate(c_kh), np.concatenate(c_pl), np.concatenate(c_ph)
        for i in range(0, len(nkl), 32768):
            stack.append((nkl[i:i + 32768], nkh[i:i + 32768], npl[i:i + 32768], nph[i:i + 32768], depth + 1))

    print(f"Stage-1 TM1 pt=[{pt_lo_fl:.4f}, {pt_hi_fl:.4f}]: boxes={total_boxes}, max_d={max_depth}, max_k={max_k_used}, time={time.time() - t_start:.2f}s", file=sys.stderr, flush=True)
    return total_boxes


# ---- Stage 2: High-K and golden shoulders (f64 TM2-BFS + 2D Lohner QR, hardened) ----
def certify_f64_tm2_bfs(kl_in, kh_in, pl_in, ph_in, k_ref, c0=C_SHEAR, max_iter=2500, batch_size=16384, label="TM2"):
    t_start = time.time()
    cur_kl, cur_kh, cur_pl, cur_ph = kl_in, kh_in, pl_in, ph_in
    total_boxes = 0; max_k_used = 0; depth = 0

    while len(cur_kl) > 0:
        n_lvl = len(cur_kl); total_boxes += n_lvl
        next_kl, next_kh, next_pl, next_ph = [], [], [], []
        for b0 in range(0, n_lvl, batch_size):
            kl = cur_kl[b0:b0 + batch_size]; kh = cur_kh[b0:b0 + batch_size]
            pl = cur_pl[b0:b0 + batch_size]; ph = cur_ph[b0:b0 + batch_size]
            n = len(kl)
            k0 = 0.5 * (kl + kh); dk = np.nextafter(np.maximum(k0 - kl, kh - k0), np.inf)
            pt0 = 0.5 * (pl + ph); dpt = np.nextafter(np.maximum(pt0 - pl, ph - pt0), np.inf)
            p0 = pt0 + c0 * (k0 - k_ref); p1 = c0 * dk; p2 = dpt.copy(); p3 = np.zeros(n); p4 = np.zeros(n); p5 = np.zeros(n)
            t0 = np.full(n, PI_HI); t1 = np.zeros(n); t2 = np.zeros(n); t3 = np.zeros(n); t4 = np.zeros(n); t5 = np.zeros(n)
            q1 = np.ones(n); q2 = np.zeros(n); r1 = np.full(n, 2.0 ** -50)
            r2 = 8.0 * U_ROUNDOFF * (np.abs(pt0) + abs(c0) * (np.abs(k0) + abs(k_ref) + dk)) + 2.0 ** -50
            vt0 = np.ones(n); vt1 = np.zeros(n); vt2 = np.zeros(n); vt3 = np.zeros(n); vt4 = np.zeros(n); vt5 = np.zeros(n)
            vp0 = 0.5 * k0; vp1 = 0.5 * dk; vp2 = np.zeros(n); vp3 = np.zeros(n); vp4 = np.zeros(n); vp5 = np.zeros(n)
            vq1 = np.ones(n); vq2 = np.zeros(n); vr1 = np.full(n, 2.0 ** -52); vr2 = np.full(n, 2.0 ** -52)
            max_sk = np.zeros(n); max_sp = np.zeros(n); cur_idx = np.arange(n); undec = []

            for step in range(max_iter):
                s0, c0_t = trig_center_f64(t0)
                tr = (np.abs(q1) * r1 + np.abs(q2) * r2) * UP_MUL + SUBNORM_PAD
                d_lin = (np.abs(t1) + np.abs(t2)) * UP_MUL; d_quad = (np.abs(t3) + np.abs(t4) + np.abs(t5)) * UP_MUL
                rad_t = (d_lin + d_quad + tr) * UP_MUL + SUBNORM_PAD
                dq_tr = d_quad + tr; d2_rem = (2.0 * d_lin * dq_tr + dq_tr * dq_tr) * UP_MUL + SUBNORM_PAD
                rt2 = rad_t * rad_t; rem_trig = (TRIG_F64_ERR * (1.0 + rad_t + 0.5 * rt2) + INV6_UP * rt2 * rad_t) * UP_MUL + SUBNORM_PAD
                t1t1 = t1 * t1; t1t2 = t1 * t2; t2t2 = t2 * t2
                ct1 = -s0 * t1; ct2 = -s0 * t2; ct3 = -s0 * t3 - 0.5 * c0_t * t1t1; ct4 = -s0 * t4 - c0_t * t1t2; ct5 = -s0 * t5 - 0.5 * c0_t * t2t2
                poly_scale = 1.0 + d_lin + d_quad + d_lin * d_lin
                cos_rem = (np.abs(s0) * tr + 0.5 * np.abs(c0_t) * d2_rem + rem_trig + 16.0 * U_ROUNDOFF * poly_scale + SUBNORM_PAD) * UP_MUL + SUBNORM_PAD
                kc0 = k0 * c0_t; kc1 = k0 * ct1 + dk * c0_t; kc2 = k0 * ct2; kc3 = k0 * ct3 + dk * ct1; kc4 = k0 * ct4 + dk * ct2; kc5 = k0 * ct5
                kc_ho = dk * (np.abs(ct3) + np.abs(ct4) + np.abs(ct5))
                kc_rem = (kc_ho + (k0 + dk) * cos_rem + 16.0 * U_ROUNDOFF * (k0 + dk) * poly_scale + SUBNORM_PAD) * UP_MUL + SUBNORM_PAD
                pr0 = kc0 * vt0; pr1 = kc0 * vt1 + kc1 * vt0; pr2 = kc0 * vt2 + kc2 * vt0
                pr3 = kc0 * vt3 + kc1 * vt1 + kc3 * vt0; pr4 = kc0 * vt4 + kc1 * vt2 + kc2 * vt1 + kc4 * vt0; pr5 = kc0 * vt5 + kc2 * vt2 + kc5 * vt0
                kcL = np.abs(kc1) + np.abs(kc2); kcQ = np.abs(kc3) + np.abs(kc4) + np.abs(kc5)
                vtL = np.abs(vt1) + np.abs(vt2); vtQ = np.abs(vt3) + np.abs(vt4) + np.abs(vt5)
                prod_ho = (kcL * vtQ + kcQ * vtL + kcQ * vtQ) * UP_MUL
                vtr = (np.abs(vq1) * vr1 + np.abs(vq2) * vr2) * UP_MUL + SUBNORM_PAD
                vt_tot = (np.abs(vt0) + vtL + vtQ) * UP_MUL + SUBNORM_PAD; kc_tot_d = (kcL + kcQ + kc_rem) * UP_MUL + SUBNORM_PAD
                vp0_n = vp0 + pr0; vp1_n = vp1 + pr1; vp2_n = vp2 + pr2; vp3_n = vp3 + pr3; vp4_n = vp4 + pr4; vp5_n = vp5 + pr5
                vt0_n = vt0 + vp0_n; vt1_n = vt1 + vp1_n; vt2_n = vt2 + vp2_n; vt3_n = vt3 + vp3_n; vt4_n = vt4 + vp4_n; vt5_n = vt5 + vp5_n
                vp_fl = 32.0 * U_ROUNDOFF * (np.abs(vp0) + np.abs(vp1) + np.abs(vp2) + np.abs(vp3) + np.abs(vp4) + np.abs(vp5) + (np.abs(kc0) + kcL + kcQ) * vt_tot) + SUBNORM_PAD
                vt_fl = 8.0 * U_ROUNDOFF * (vt_tot + np.abs(vp0_n) + np.abs(vp1_n) + np.abs(vp2_n) + np.abs(vp3_n) + np.abs(vp4_n) + np.abs(vp5_n)) + SUBNORM_PAD
                q_vp = (prod_ho + kc_tot_d * vtr + kc_rem * vt_tot + vp_fl) * UP_MUL + SUBNORM_PAD; q_vt = vt_fl * UP_MUL + SUBNORM_PAD
                one_p_kc = 1.0 + kc0; u1x = (one_p_kc * vq1 + vq2) * vr1; u1y = (kc0 * vq1 + vq2) * vr1; u2x = (-one_p_kc * vq2 + vq1) * vr2; u2y = (-kc0 * vq2 + vq1) * vr2
                dt_v_err = 24.0 * U_ROUNDOFF * (np.abs(one_p_kc) + 1.0) * (vr1 + vr2) + SUBNORM_PAD; dot_v_err = 4.0 * U_ROUNDOFF * (np.abs(u1x) + np.abs(u1y) + np.abs(u2x) + np.abs(u2y)) + SUBNORM_PAD
                n1_sq = u1x * u1x + u1y * u1y; n2_sq = u2x * u2x + u2y * u2y; use1 = (n1_sq >= n2_sq) & (n1_sq > 0.0); use2 = (~use1) & (n2_sq > 0.0)
                ux = np.where(use1, u1x, np.where(use2, u2x, one_p_kc)); uy = np.where(use1, u1y, np.where(use2, u2y, kc0))
                inv_n = 1.0 / np.sqrt(ux * ux + uy * uy); nq1 = ux * inv_n; nq2 = uy * inv_n
                nq_sq = nq1 * nq1 + nq2 * nq2; sv_lo = nq_sq * DOWN_MUL; nq_l1 = np.abs(nq1) + np.abs(nq2)
                vr1 = ((np.abs(nq1 * u1x + nq2 * u1y) + np.abs(nq1 * u2x + nq2 * u2y) + np.abs(nq1 + nq2) * q_vp + np.abs(nq1) * q_vt + nq_l1 * (dt_v_err + dot_v_err)) / sv_lo) * UP_MUL + SUBNORM_PAD
                vr2 = ((np.abs(-nq2 * u1x + nq1 * u1y) + np.abs(-nq2 * u2x + nq1 * u2y) + np.abs(-nq2 + nq1) * q_vp + np.abs(nq2) * q_vt + nq_l1 * (dt_v_err + dot_v_err)) / sv_lo) * UP_MUL + SUBNORM_PAD
                vq1, vq2 = nq1, nq2; vt0, vt1, vt2, vt3, vt4, vt5 = vt0_n, vt1_n, vt2_n, vt3_n, vt4_n, vt5_n; vp0, vp1, vp2, vp3, vp4, vp5 = vp0_n, vp1_n, vp2_n, vp3_n, vp4_n, vp5_n
                vtr_n = (np.abs(vq1) * vr1 + np.abs(vq2) * vr2) * UP_MUL + SUBNORM_PAD; rad_vt_n = (np.abs(vt1) + np.abs(vt2) + np.abs(vt3) + np.abs(vt4) + np.abs(vt5) + vtr_n) * UP_MUL + SUBNORM_PAD
                vt_hi = np.nextafter(vt0 + rad_vt_n, np.inf)
                bad_v = (~np.isfinite(vt_hi)) | (~np.isfinite(sv_lo)) | (sv_lo <= 0.5) | (nq_sq > 1.01)
                killed = (~bad_v) & (vt_hi <= 0.0); indet = (~killed) & (bad_v | (rad_t > 0.25) | (vtr_n > 1e6))
                if bool(np.any(killed)) and (step + 1) > max_k_used:
                    max_k_used = step + 1
                if bool(np.any(indet)):
                    undec.append((cur_idx[indet], max_sk[indet], max_sp[indet]))
                if bool(np.any(killed)) or bool(np.any(indet)):
                    keep = (~killed) & (~indet)
                    if not np.any(keep):
                        break
                    cur_idx = cur_idx[keep]; k0, dk = k0[keep], dk[keep]
                    p0, p1, p2, p3, p4, p5 = p0[keep], p1[keep], p2[keep], p3[keep], p4[keep], p5[keep]
                    t0, t1, t2, t3, t4, t5 = t0[keep], t1[keep], t2[keep], t3[keep], t4[keep], t5[keep]; t1t1, t1t2, t2t2 = t1t1[keep], t1t2[keep], t2t2[keep]
                    q1, q2, r1, r2 = q1[keep], q2[keep], r1[keep], r2[keep]; vt0, vt1, vt2, vt3, vt4, vt5 = vt0[keep], vt1[keep], vt2[keep], vt3[keep], vt4[keep], vt5[keep]
                    vp0, vp1, vp2, vp3, vp4, vp5 = vp0[keep], vp1[keep], vp2[keep], vp3[keep], vp4[keep], vp5[keep]; vq1, vq2, vr1, vr2 = vq1[keep], vq2[keep], vr1[keep], vr2[keep]
                    s0, c0_t, kc0 = s0[keep], c0_t[keep], kc0[keep]; tr, poly_scale, d2_rem, rem_trig = tr[keep], poly_scale[keep], d2_rem[keep], rem_trig[keep]
                    max_sk, max_sp = max_sk[keep], max_sp[keep]
                big = np.maximum(np.abs(vt0), np.abs(vp0)) > 1e6
                if np.any(big):
                    inv_s = np.where(big, 2.0 ** -20, 1.0)
                    vt0 *= inv_s; vt1 *= inv_s; vt2 *= inv_s; vt3 *= inv_s; vt4 *= inv_s; vt5 *= inv_s
                    vp0 *= inv_s; vp1 *= inv_s; vp2 *= inv_s; vp3 *= inv_s; vp4 *= inv_s; vp5 *= inv_s
                    vr1 = vr1 * inv_s + np.where(big, SUBNORM_PAD, 0.0)
                    vr2 = vr2 * inv_s + np.where(big, SUBNORM_PAD, 0.0)
                st1 = c0_t * t1; st2 = c0_t * t2; st3 = c0_t * t3 - 0.5 * s0 * t1t1; st4 = c0_t * t4 - s0 * t1t2; st5 = c0_t * t5 - 0.5 * s0 * t2t2
                sin_rem_nl = (0.5 * np.abs(s0) * d2_rem + rem_trig + 16.0 * U_ROUNDOFF * poly_scale + SUBNORM_PAD) * UP_MUL + SUBNORM_PAD
                ks0 = k0 * s0; ks1 = k0 * st1 + dk * s0; ks2 = k0 * st2; ks3 = k0 * st3 + dk * st1; ks4 = k0 * st4 + dk * st2; ks5 = k0 * st5
                ks_ho = dk * (np.abs(st3) + np.abs(st4) + np.abs(st5))
                p0_n = p0 + ks0; p1_n = p1 + ks1; p2_n = p2 + ks2; p3_n = p3 + ks3; p4_n = p4 + ks4; p5_n = p5 + ks5
                t0_raw = t0 + p0_n; t1_n = t1 + p1_n; t2_n = t2 + p2_n; t3_n = t3 + p3_n; t4_n = t4 + p4_n; t5_n = t5 + p5_n
                q_wrap = np.floor(t0_raw / TPI_HI); t0_n = t0_raw - q_wrap * TPI_HI
                neg_w = t0_n < 0.0
                if np.any(neg_w):
                    t0_n = np.where(neg_w, t0_n + TPI_HI, t0_n)
                pos_w = t0_n > TPI_HI
                if np.any(pos_w):
                    t0_n = np.where(pos_w, t0_n - TPI_HI, t0_n)
                p_fl = 32.0 * U_ROUNDOFF * (np.abs(p0) + np.abs(p1) + np.abs(p2) + np.abs(p3) + np.abs(p4) + np.abs(p5) + (k0 + dk) * poly_scale) + SUBNORM_PAD
                t_fl = 8.0 * U_ROUNDOFF * (np.abs(t0) + np.abs(t1) + np.abs(t2) + np.abs(t3) + np.abs(t4) + np.abs(t5) + np.abs(p0_n) + np.abs(p1_n) + np.abs(p2_n) + np.abs(p3_n) + np.abs(p4_n) + np.abs(p5_n) + np.abs(t0_raw)) + (np.abs(q_wrap) + 2.0) * 2.0 ** -48 + SUBNORM_PAD
                q_p = (ks_ho + dk * np.abs(c0_t) * tr + (k0 + dk) * sin_rem_nl + p_fl) * UP_MUL + SUBNORM_PAD; q_t = t_fl * UP_MUL + SUBNORM_PAD
                one_p_kc = 1.0 + kc0; w1x = (one_p_kc * q1 + q2) * r1; w1y = (kc0 * q1 + q2) * r1; w2x = (-one_p_kc * q2 + q1) * r2; w2y = (-kc0 * q2 + q1) * r2
                dt_o_err = 24.0 * U_ROUNDOFF * (np.abs(one_p_kc) + 1.0) * (r1 + r2) + SUBNORM_PAD; dot_o_err = 4.0 * U_ROUNDOFF * (np.abs(w1x) + np.abs(w1y) + np.abs(w2x) + np.abs(w2y)) + SUBNORM_PAD
                m1_sq = w1x * w1x + w1y * w1y; m2_sq = w2x * w2x + w2y * w2y; u1 = (m1_sq >= m2_sq) & (m1_sq > 0.0); u2 = (~u1) & (m2_sq > 0.0)
                wx = np.where(u1, w1x, np.where(u2, w2x, one_p_kc)); wy = np.where(u1, w1y, np.where(u2, w2y, kc0))
                inv_m = 1.0 / np.sqrt(wx * wx + wy * wy); mq1 = wx * inv_m; mq2 = wy * inv_m
                mq_sq = mq1 * mq1 + mq2 * mq2; so_lo = mq_sq * DOWN_MUL
                if np.any((~np.isfinite(so_lo)) | (so_lo <= 0.5) | (mq_sq > 1.01) | (np.abs(p0_n) > 1e6)):
                    undec.append((cur_idx, max_sk, max_sp)); break
                mq_l1 = np.abs(mq1) + np.abs(mq2)
                r1 = ((np.abs(mq1 * w1x + mq2 * w1y) + np.abs(mq1 * w2x + mq2 * w2y) + np.abs(mq1 + mq2) * q_p + np.abs(mq1) * q_t + mq_l1 * (dt_o_err + dot_o_err)) / so_lo) * UP_MUL + SUBNORM_PAD
                r2 = ((np.abs(-mq2 * w1x + mq1 * w1y) + np.abs(-mq2 * w2x + mq1 * w2y) + np.abs(-mq2 + mq1) * q_p + np.abs(mq2) * q_t + mq_l1 * (dt_o_err + dot_o_err)) / so_lo) * UP_MUL + SUBNORM_PAD
                q1, q2 = mq1, mq2; p0, p1, p2, p3, p4, p5 = p0_n, p1_n, p2_n, p3_n, p4_n, p5_n; t0, t1, t2, t3, t4, t5 = t0_n, t1_n, t2_n, t3_n, t4_n, t5_n
                max_sk = np.maximum(max_sk, np.abs(t1) + np.abs(t3) + 0.5 * np.abs(t4)); max_sp = np.maximum(max_sp, np.abs(t2) + np.abs(t5) + 0.5 * np.abs(t4))
            else:
                undec.append((cur_idx, max_sk, max_sp))

            if undec:
                rem = np.concatenate([x[0] for x in undec]); sk = np.concatenate([x[1] for x in undec]); sp = np.concatenate([x[2] for x in undec])
                rkl, rkh, rpl, rph = kl[rem], kh[rem], pl[rem], ph[rem]
                split_k = np.where((sk == 0.0) & (sp == 0.0), (rkh - rkl) >= (rph - rpl), sk >= sp)
                if np.any(split_k):
                    km = 0.5 * (rkl[split_k] + rkh[split_k])
                    check(not bool(np.any((km <= rkl[split_k]) | (km >= rkh[split_k]))), "TM2 K underflow")
                    next_kl.extend([rkl[split_k], km]); next_kh.extend([km, rkh[split_k]]); next_pl.extend([rpl[split_k], rpl[split_k]]); next_ph.extend([rph[split_k], rph[split_k]])
                if np.any(~split_k):
                    pm = 0.5 * (rpl[~split_k] + rph[~split_k])
                    check(not bool(np.any((pm <= rpl[~split_k]) | (pm >= rph[~split_k]))), "TM2 p underflow")
                    next_kl.extend([rkl[~split_k], rkl[~split_k]]); next_kh.extend([rkh[~split_k], rkh[~split_k]]); next_pl.extend([rpl[~split_k], pm]); next_ph.extend([pm, rph[~split_k]])

        if next_kl:
            cur_kl = np.concatenate(next_kl); cur_kh = np.concatenate(next_kh); cur_pl = np.concatenate(next_pl); cur_ph = np.concatenate(next_ph); depth += 1
        else:
            break
    print(f"Stage-2 {label}: boxes={total_boxes}, max_d={depth}, max_k={max_k_used}, time={time.time() - t_start:.2f}s", file=sys.stderr, flush=True)
    return total_boxes


# ---- Stage 3: Pure-Python scalar tail kernel (m <= 6, bit-identical to vectorized path) ----
def _scalar_stage3_single(
    step_start, max_iter, sc_stride, sc_min_step, Q_sc, A_l, B0_l, B1_l, HR_l,
    k0h, k0l, k0_hh, k0_hl, dk,
    p0h, p0l, t0h, t0l, p_hi, t_hi,
    q1, q2, osx, osy, r1, r2,
    vt0h, vt0l, vp0h, vp0l, vt_hi, vp_hi,
    vq1, vq2, vsx, vsy, vr1, vr2,
    sub_alive_l,
):
    _abs = abs; _sqrt = math.sqrt; _rint = round; _floor = math.floor
    _isfinite = math.isfinite; _nextafter = math.nextafter; _inf = math.inf
    U = U_ROUNDOFF; UP = UP_MUL; DN = DOWN_MUL; SUB = SUBNORM_PAD
    _SPLIT = SPLIT; _INV_H = INV_H; _TPI_HI = TPI_HI; _TPI_LO = TPI_LO
    _INV6_FL = INV6_FL; _INV24_FL = INV24_FL; _INV120_FL = INV120_FL; _INV720_FL = INV720_FL
    _INV6_UP = INV6_UP; _INV24_UP = INV24_UP; _INV120_UP = INV120_UP; _INV720_UP = INV720_UP
    _TRIG_ERR = TRIG_DD_ERR
    _AH = AH_L; _AL = AL_L; _SH = SH_L; _SL = SL_L; _CH = CH_L; _CL = CL_L
    _SHH = SHH_L; _SHL = SHL_L; _CHH = CHH_L; _CHL = CHL_L
    c_tmp = _SPLIT * _TPI_HI; tpi_hh = c_tmp - (c_tmp - _TPI_HI); tpi_hl = _TPI_HI - tpi_hh
    c_tmp = _SPLIT * _TPI_LO; tpi_lh = c_tmp - (c_tmp - _TPI_LO); tpi_ll = _TPI_LO - tpi_lh

    th = list(t_hi); ph = list(p_hi)
    vth = list(vt_hi); vph = list(vp_hi)
    ox = list(osx); oy = list(osy)
    vx = list(vsx); vy = list(vsy)
    sa = list(sub_alive_l) if Q_sc > 0 else None
    alive_sc = [i for i in range(Q_sc) if sa[i]] if Q_sc > 0 else []

    q = [0.0] * 18; c = [0.0] * 15; f = [0.0] * 11; g = [0.0] * 6
    ct = [0.0] * 14; kc = [0.0] * 14; pr = [0.0] * 14; st = [0.0] * 20; ks = [0.0] * 20
    wsx = [0.0] * 5; wsy = [0.0] * 5; owsx = [0.0] * 5; owsy = [0.0] * 5

    for step in range(step_start, max_iter):
        if not (_abs(t0h) <= 7.0 and _abs(t0l) <= 1e-14):
            raise RuntimeError("scalar trig input out of certified range.")
        idx = int(_rint(t0h * _INV_H))
        if idx < 0 or idx > 32768:
            raise RuntimeError("scalar trig index out of certified range.")
        ah = _AH[idx]; al = _AL[idx]
        sah = _SH[idx]; sal = _SL[idx]; cah = _CH[idx]; cal = _CL[idx]
        sah_h = _SHH[idx]; sah_l = _SHL[idx]; cah_h = _CHH[idx]; cah_l = _CHL[idx]

        s = t0h - ah; v = s - t0h; sl_t = (t0h - (s - v)) + (-ah - v)
        s2 = sl_t + (t0l - al); rh = s + s2; v2 = rh - s; rl = (s - (rh - v2)) + (s2 - v2)
        if not (_abs(rh) <= 0.00012 and _abs(rl) <= 2e-20):
            raise RuntimeError("scalar trig reduced angle out of certified range.")

        cc = _SPLIT * rh; rh_h = cc - (cc - rh); rh_l = rh - rh_h
        r2h = rh * rh
        r2l = (((rh_h * rh_h - r2h) + rh_h * rh_l + rh_l * rh_h) + rh_l * rh_l) + 2.0 * rh * rl
        sr_l = rl + rh * r2h * (-_INV6_FL + r2h * _INV120_FL)
        omc_h = 0.5 * r2h; omc_l = 0.5 * r2l + r2h * r2h * (-_INV24_FL + r2h * _INV720_FL)
        cc = _SPLIT * omc_h; omc_hh = cc - (cc - omc_h); omc_hl = omc_h - omc_hh

        t1h = cah * rh
        t1l = (((cah_h * rh_h - t1h) + cah_h * rh_l + cah_l * rh_h) + cah_l * rh_l) + cah * sr_l + cal * rh
        t2h = sah * omc_h
        t2l = (((sah_h * omc_hh - t2h) + sah_h * omc_hl + sah_l * omc_hh) + sah_l * omc_hl) + sah * omc_l + sal * omc_h
        s = t1h - t2h; v = s - t1h; sl_t = (t1h - (s - v)) + (-t2h - v); s2 = sl_t + (t1l - t2l); dsh = s + s2; v2 = dsh - s; dsl = (s - (dsh - v2)) + (s2 - v2)
        s = sah + dsh; v = s - sah; sl_t = (sah - (s - v)) + (dsh - v); s2 = sl_t + (sal + dsl); s0h = s + s2; v2 = s0h - s; s0l = (s - (s0h - v2)) + (s2 - v2)

        t3h = sah * rh
        t3l = (((sah_h * rh_h - t3h) + sah_h * rh_l + sah_l * rh_h) + sah_l * rh_l) + sah * sr_l + sal * rh
        t4h = cah * omc_h
        t4l = (((cah_h * omc_hh - t4h) + cah_h * omc_hl + cah_l * omc_hh) + cah_l * omc_hl) + cah * omc_l + cal * omc_h
        s = t3h + t4h; v = s - t3h; sl_t = (t3h - (s - v)) + (t4h - v); s2 = sl_t + (t3l + t4l); dch = s + s2; v2 = dch - s; dcl = (s - (dch - v2)) + (s2 - v2)
        s = cah - dch; v = s - cah; sl_t = (cah - (s - v)) + (-dch - v); s2 = sl_t + (cal - dcl); c0h = s + s2; v2 = c0h - s; c0l = (s - (c0h - v2)) + (s2 - v2)

        s0 = s0h; c0_t = c0h
        os1_x = _abs(ox[0]) + _abs(ox[1])
        os2_x = _abs(ox[2]) + _abs(ox[3]) + _abs(ox[4])
        os_x_all = os1_x + os2_x
        tr = ((_abs(q1) + os_x_all) * r1 + _abs(q2) * r2) * UP + SUB

        d1 = (_abs(th[0]) + _abs(th[1])) * UP
        d2 = (_abs(th[2]) + _abs(th[3]) + _abs(th[4])) * UP
        d3 = (_abs(th[5]) + _abs(th[6]) + _abs(th[7]) + _abs(th[8])) * UP
        d4 = (_abs(th[9]) + _abs(th[10]) + _abs(th[11]) + _abs(th[12]) + _abs(th[13])) * UP
        d5 = (_abs(th[14]) + _abs(th[15]) + _abs(th[16]) + _abs(th[17]) + _abs(th[18]) + _abs(th[19])) * UP
        d_poly = (d1 + d2 + d3 + d4 + d5) * UP + SUB
        rad_t = (d_poly + tr) * UP + SUB

        c2_2 = d1 * d1; c2_3 = 2.0 * d1 * d2; c2_4 = 2.0 * d1 * d3 + d2 * d2; c2_5 = 2.0 * (d1 * d4 + d2 * d3)
        d45 = d4 + d5; d345 = d3 + d45; d2345 = d2 + d345
        ov2 = (2.0 * d1 * d5 + 2.0 * d2 * d45 + d3 * (d3 + 2.0 * d45) + d45 * d45) * UP + SUB
        c3_3 = c2_2 * d1; c3_4 = c2_2 * d2 + c2_3 * d1; c3_5 = c2_2 * d3 + c2_3 * d2 + c2_4 * d1
        ov3 = (c2_2 * d45 + c2_3 * d345 + c2_4 * d2345 + c2_5 * d_poly + ov2 * d_poly) * UP + SUB
        c4_4 = c3_3 * d1; c4_5 = c3_3 * d2 + c3_4 * d1
        ov4 = (c3_3 * d345 + c3_4 * d2345 + c3_5 * d_poly + ov3 * d_poly) * UP + SUB
        ov5 = (c4_4 * d2345 + c4_5 * d_poly + ov4 * d_poly) * UP + SUB

        dp2 = d_poly * d_poly; dp3 = dp2 * d_poly
        rem_trig_p = (_TRIG_ERR * (1.0 + d_poly + 0.5 * dp2 + _INV6_UP * dp3 + _INV24_UP * dp2 * dp2 + _INV120_UP * dp3 * dp2)
                      + _INV720_UP * dp3 * dp3) * UP + SUB

        t1 = th[0]; t2 = th[1]; t3 = th[2]; t4 = th[3]; t5 = th[4]
        t1_2 = 2.0 * t1; t2_2 = 2.0 * t2
        t1t1 = t1 * t1; t1t2 = t1 * t2; t2t2 = t2 * t2
        q[0] = t1t1; q[1] = t1_2 * t2; q[2] = t2t2
        q[3] = t1_2 * t3; q[4] = t1_2 * t4 + t2_2 * t3; q[5] = t1_2 * t5 + t2_2 * t4; q[6] = t2_2 * t5
        p2sq0 = t3 * t3; p2sq1 = 2.0 * t3 * t4; p2sq2 = 2.0 * t3 * t5 + t4 * t4; p2sq3 = 2.0 * t4 * t5; p2sq4 = t5 * t5
        q[7] = t1_2 * th[5] + p2sq0
        q[8] = t1_2 * th[6] + t2_2 * th[5] + p2sq1
        q[9] = t1_2 * th[7] + t2_2 * th[6] + p2sq2
        q[10] = t1_2 * th[8] + t2_2 * th[7] + p2sq3
        q[11] = t2_2 * th[8] + p2sq4
        t3_2 = 2.0 * t3; t4_2 = 2.0 * t4; t5_2 = 2.0 * t5
        q[12] = t1_2 * th[9] + t3_2 * th[5]
        q[13] = t1_2 * th[10] + t2_2 * th[9] + t3_2 * th[6] + t4_2 * th[5]
        q[14] = t1_2 * th[11] + t2_2 * th[10] + t3_2 * th[7] + t4_2 * th[6] + t5_2 * th[5]
        q[15] = t1_2 * th[12] + t2_2 * th[11] + t3_2 * th[8] + t4_2 * th[7] + t5_2 * th[6]
        q[16] = t1_2 * th[13] + t2_2 * th[12] + t4_2 * th[8] + t5_2 * th[7]
        q[17] = t2_2 * th[13] + t5_2 * th[8]

        c[0] = t1t1 * t1; c[1] = 3.0 * t1t1 * t2; c[2] = 3.0 * t1 * t2t2; c[3] = t2t2 * t2
        q0_3 = 3.0 * q[0]; q1_3 = 3.0 * q[1]; q2_3 = 3.0 * q[2]
        c[4] = q0_3 * t3
        c[5] = q0_3 * t4 + q1_3 * t3
        c[6] = q0_3 * t5 + q1_3 * t4 + q2_3 * t3
        c[7] = q1_3 * t5 + q2_3 * t4
        c[8] = q2_3 * t5
        t1_3 = 3.0 * t1; t2_3 = 3.0 * t2
        c[9] = q0_3 * th[5] + t1_3 * p2sq0
        c[10] = q0_3 * th[6] + q1_3 * th[5] + t1_3 * p2sq1 + t2_3 * p2sq0
        c[11] = q0_3 * th[7] + q1_3 * th[6] + q2_3 * th[5] + t1_3 * p2sq2 + t2_3 * p2sq1
        c[12] = q0_3 * th[8] + q1_3 * th[7] + q2_3 * th[6] + t1_3 * p2sq3 + t2_3 * p2sq2
        c[13] = q1_3 * th[8] + q2_3 * th[7] + t1_3 * p2sq4 + t2_3 * p2sq3
        c[14] = q2_3 * th[8] + t2_3 * p2sq4

        f[0] = t1t1 * t1t1; f[1] = 4.0 * t1t1 * t1t2; f[2] = 6.0 * t1t1 * t2t2; f[3] = 4.0 * t1t2 * t2t2; f[4] = t2t2 * t2t2
        c0_4 = 4.0 * c[0]; c1_4 = 4.0 * c[1]; c2_4f = 4.0 * c[2]; c3_4f = 4.0 * c[3]
        f[5] = c0_4 * t3
        f[6] = c0_4 * t4 + c1_4 * t3
        f[7] = c0_4 * t5 + c1_4 * t4 + c2_4f * t3
        f[8] = c1_4 * t5 + c2_4f * t4 + c3_4f * t3
        f[9] = c2_4f * t5 + c3_4f * t4
        f[10] = c3_4f * t5

        g[0] = f[0] * t1; g[1] = 5.0 * c[0] * t1 * t2; g[2] = 10.0 * t1t1 * t1 * t2t2
        g[3] = 10.0 * t1t1 * t2 * t2t2; g[4] = 5.0 * t1 * t2t2 * t2t2; g[5] = f[4] * t2

        cc = _SPLIT * s0h; s0_hh = cc - (cc - s0h); s0_hl = s0h - s0_hh
        cc = _SPLIT * c0h; c0_hh = cc - (cc - c0h); c0_hl = c0h - c0_hh

        ms0 = -s0; hc0 = 0.5 * c0_t; i6s0 = _INV6_FL * s0; i24c0 = _INV24_FL * c0_t
        ct[0] = ms0 * th[0]; ct[1] = ms0 * th[1]
        for j in range(2, 5):
            ct[j] = ms0 * th[j] - hc0 * q[j - 2]
        for j in range(5, 9):
            ct[j] = ms0 * th[j] - hc0 * q[j - 2] + i6s0 * c[j - 5]
        for j in range(9, 14):
            ct[j] = ms0 * th[j] - hc0 * q[j - 2] + i6s0 * c[j - 5] + i24c0 * f[j - 9]

        abs_s0_bnd = (_abs(s0h) + _abs(s0l) + _TRIG_ERR) * UP
        if abs_s0_bnd > 1.0:
            abs_s0_bnd = 1.0
        abs_c0_bnd = (_abs(c0h) + _abs(c0l) + _TRIG_ERR) * UP
        if abs_c0_bnd > 1.0:
            abs_c0_bnd = 1.0
        sin_xi_bnd = (abs_s0_bnd + rad_t) * UP
        if sin_xi_bnd > 1.0:
            sin_xi_bnd = 1.0
        cos_d5 = (abs_s0_bnd * d5 + 0.5 * abs_c0_bnd * (c2_5 + ov2) + _INV6_UP * abs_s0_bnd * (c3_5 + ov3)
                  + _INV24_UP * abs_c0_bnd * (c4_5 + ov4) + _INV120_UP * abs_s0_bnd * (c4_4 * d1 + ov5))
        poly_hi_s = d2 + d3 + d4 + d5 + c2_2 + c2_3 + c2_4 + c2_5 + c3_3 + c3_4 + c3_5 + c4_4 + c4_5 + c4_4 * d1
        poly_d = d1 + poly_hi_s
        cos_poly_err = (cos_d5 + rem_trig_p + 96.0 * U * poly_d + 1e-29) * UP + SUB
        cos_rem = (sin_xi_bnd * tr + cos_poly_err) * UP + SUB

        p_t = k0h * c0h
        pe_t = ((k0_hh * c0_hh - p_t) + k0_hh * c0_hl + k0_hl * c0_hh) + k0_hl * c0_hl
        s2 = pe_t + (k0h * c0l + k0l * c0h); kc0h = p_t + s2; v2 = kc0h - p_t; kc0l = (p_t - (kc0h - v2)) + (s2 - v2)
        kc0 = kc0h

        for j in range(14):
            kc[j] = k0h * ct[j]
        kc[0] += dk * c0_t
        kc[2] += dk * ct[0]; kc[3] += dk * ct[1]
        kc[5] += dk * ct[2]; kc[6] += dk * ct[3]; kc[7] += dk * ct[4]
        kc[9] += dk * ct[5]; kc[10] += dk * ct[6]; kc[11] += dk * ct[7]; kc[12] += dk * ct[8]
        kc_ho = dk * (_abs(ct[9]) + _abs(ct[10]) + _abs(ct[11]) + _abs(ct[12]) + _abs(ct[13]))
        k0pdk = k0h + dk
        kc_fl = 96.0 * U * (k0pdk * poly_d + dk) + 1e-29
        kc_rem = (kc_ho + k0pdk * cos_rem + kc_fl) * UP + SUB

        kc1s = _abs(kc[0]) + _abs(kc[1])
        kc2s = _abs(kc[2]) + _abs(kc[3]) + _abs(kc[4])
        kc3s = _abs(kc[5]) + _abs(kc[6]) + _abs(kc[7]) + _abs(kc[8])
        kc4s = _abs(kc[9]) + _abs(kc[10]) + _abs(kc[11]) + _abs(kc[12]) + _abs(kc[13])
        dc_rem_o = (_abs(kc0l) + kc3s + kc4s + kc_ho + k0pdk * cos_poly_err + kc_fl) * UP + SUB
        dc_rem_v = (dc_rem_o + k0pdk * sin_xi_bnd * tr) * UP + SUB

        cc = _SPLIT * kc0h; kc0_hh = cc - (cc - kc0h); kc0_hl = kc0h - kc0_hh
        cc = _SPLIT * vt0h; vt0_hh = cc - (cc - vt0h); vt0_hl = vt0h - vt0_hh
        p_t = kc0h * vt0h
        pe_t = ((kc0_hh * vt0_hh - p_t) + kc0_hh * vt0_hl + kc0_hl * vt0_hh) + kc0_hl * vt0_hl
        s2 = pe_t + (kc0h * vt0l + kc0l * vt0h); pr0h = p_t + s2; v2 = pr0h - p_t; pr0l = (p_t - (pr0h - v2)) + (s2 - v2)
        vt0 = vt0h

        for j in range(14):
            pr[j] = kc0 * vth[j] + kc[j] * vt0
        kc_0 = kc[0]; kc_1 = kc[1]; vt_0 = vth[0]; vt_1 = vth[1]
        pr[2] += kc_0 * vt_0; pr[3] += kc_0 * vt_1 + kc_1 * vt_0; pr[4] += kc_1 * vt_1
        pr[5] += kc_0 * vth[2] + vt_0 * kc[2]
        pr[6] += kc_0 * vth[3] + kc_1 * vth[2] + vt_0 * kc[3] + vt_1 * kc[2]
        pr[7] += kc_0 * vth[4] + kc_1 * vth[3] + vt_0 * kc[4] + vt_1 * kc[3]
        pr[8] += kc_1 * vth[4] + vt_1 * kc[4]
        pr[9] += kc_0 * vth[5] + vt_0 * kc[5] + kc[2] * vth[2]
        pr[10] += kc_0 * vth[6] + kc_1 * vth[5] + vt_0 * kc[6] + vt_1 * kc[5] + kc[2] * vth[3] + kc[3] * vth[2]
        pr[11] += kc_0 * vth[7] + kc_1 * vth[6] + vt_0 * kc[7] + vt_1 * kc[6] + kc[2] * vth[4] + kc[3] * vth[3] + kc[4] * vth[2]
        pr[12] += kc_0 * vth[8] + kc_1 * vth[7] + vt_0 * kc[8] + vt_1 * kc[7] + kc[3] * vth[4] + kc[4] * vth[3]
        pr[13] += kc_1 * vth[8] + vt_1 * kc[8] + kc[4] * vth[4]

        vt1s = _abs(vth[0]) + _abs(vth[1])
        vt2s = _abs(vth[2]) + _abs(vth[3]) + _abs(vth[4])
        vt3s = _abs(vth[5]) + _abs(vth[6]) + _abs(vth[7]) + _abs(vth[8])
        vt4s = _abs(vth[9]) + _abs(vth[10]) + _abs(vth[11]) + _abs(vth[12]) + _abs(vth[13])
        prod_ho = (kc1s * vt4s + kc2s * (vt3s + vt4s) + kc3s * (vt2s + vt3s + vt4s) + kc4s * (vt1s + vt2s + vt3s + vt4s)) * UP
        vt_poly_s = vt1s + vt2s + vt3s + vt4s
        kc_poly_s = kc1s + kc2s + kc3s + kc4s
        vt_tot = (_abs(vt0h) + _abs(vt0l) + vt_poly_s) * UP + SUB

        vp_poly_s = 0.0
        for j in range(14):
            vp_poly_s += _abs(vph[j])
        s = vp0h + pr0h; v = s - vp0h; sl_t = (vp0h - (s - v)) + (pr0h - v); s2 = sl_t + (vp0l + pr0l); vp0h_n = s + s2; v2 = vp0h_n - s; vp0l_n = (s - (vp0h_n - v2)) + (s2 - v2)
        vpn_poly_s = 0.0
        for j in range(14):
            nv = vph[j] + pr[j]; vph[j] = nv; vpn_poly_s += _abs(nv)
        s = vt0h + vp0h_n; v = s - vt0h; sl_t = (vt0h - (s - v)) + (vp0h_n - v); s2 = sl_t + (vt0l + vp0l_n); vt0h_n = s + s2; v2 = vt0h_n - s; vt0l_n = (s - (vt0h_n - v2)) + (s2 - v2)
        vt_poly_sum = 0.0
        for j in range(14):
            nv = vth[j] + vph[j]; vth[j] = nv; vt_poly_sum += _abs(nv)

        vp_fl = 96.0 * U * (vp_poly_s + _abs(kc0) * vt_poly_s + kc_poly_s * vt_tot) + 1e-29 * (_abs(vp0h) + _abs(vt0h) + 1.0)
        vt_fl = 32.0 * U * (vt_poly_s + vpn_poly_s) + 1e-29 * (_abs(vt0h) + _abs(vp0h_n) + 1.0)

        vs1_x = _abs(vx[0]) + _abs(vx[1])
        vs2_x = _abs(vx[2]) + _abs(vx[3]) + _abs(vx[4])
        vs_x_all = vs1_x + vs2_x
        v_quad_err = (((kc1s * vs2_x + kc2s * vs_x_all) + dc_rem_v * (_abs(vq1) + vs_x_all)) * vr1
                      + (kc1s + kc2s + dc_rem_v) * _abs(vq2) * vr2) * UP + SUB
        q_vp = (prod_ho + kc_rem * vt_tot + v_quad_err + vp_fl) * UP + SUB
        q_vt = vt_fl * UP + SUB

        one_p_kc = 1.0 + kc0
        w0x = one_p_kc * vq1 + vq2; w0y = kc0 * vq1 + vq2
        for j in range(5):
            wsx[j] = one_p_kc * vx[j] + vy[j]
            wsy[j] = kc0 * vx[j] + vy[j]
        kv0 = kc_0 * vq1; kv1 = kc_1 * vq1
        wsx[0] += kv0; wsy[0] += kv0; wsx[1] += kv1; wsy[1] += kv1
        dk_v0 = kc_0 * vx[0] + kc[2] * vq1
        dk_v1 = kc_0 * vx[1] + kc_1 * vx[0] + kc[3] * vq1
        dk_v2 = kc_1 * vx[1] + kc[4] * vq1
        wsx[2] += dk_v0; wsy[2] += dk_v0; wsx[3] += dk_v1; wsy[3] += dk_v1; wsx[4] += dk_v2; wsy[4] += dk_v2

        u2x = (-one_p_kc * vq2 + vq1) * vr2; u2y = (-kc0 * vq2 + vq1) * vr2
        L_v = _sqrt(w0x * w0x + w0y * w0y)
        if not (_isfinite(L_v) and L_v > 0.0):
            return 0
        inv_Lv = 1.0 / L_v
        nq1 = w0x * inv_Lv; nq2 = w0y * inv_Lv
        nq_sq = nq1 * nq1 + nq2 * nq2
        sv_lo = nq_sq * DN
        abs_vsy_s = _abs(vy[0]) + _abs(vy[1]) + _abs(vy[2]) + _abs(vy[3]) + _abs(vy[4])
        vs_l1 = vs_x_all + abs_vsy_s
        f_v_err = (48.0 * U * ((_abs(one_p_kc) + 1.0) * (1.0 + vs_l1) + (kc1s + kc2s) * (1.0 + vs_x_all)) * vr1
                   + 24.0 * U * (_abs(one_p_kc) + 1.0) * vr2 + SUB) * UP
        abs_nvsx_s = 0.0; abs_nvsy_s = 0.0; sig1_acc = 0.0; sig2_acc = 0.0
        for j in range(5):
            nx = wsx[j] * inv_Lv; ny = wsy[j] * inv_Lv
            vx[j] = nx; vy[j] = ny
            abs_nvsx_s += _abs(nx); abs_nvsy_s += _abs(ny)
            sig1_acc += _abs(nq1 * nx + nq2 * ny)
            sig2_acc += _abs(-nq2 * nx + nq1 * ny)
        nq_l1 = _abs(nq1) + _abs(nq2)
        s_dot_v = 4.0 * U * nq_l1 * (abs_nvsx_s + abs_nvsy_s) + SUB
        sig1_v = (sig1_acc + s_dot_v) * UP + SUB
        sig2_v = (sig2_acc + s_dot_v) * UP + SUB
        denom_v = (sv_lo - sig1_v) * DN
        if not (_isfinite(denom_v) and _isfinite(sv_lo) and denom_v > 0.5 and sv_lo > 0.5 and nq_sq <= 1.01):
            return 0
        u2_dot_v = 4.0 * U * nq_l1 * (_abs(u2x) + _abs(u2y)) + SUB
        d_par_v = (_abs(nq1 * u2x + nq2 * u2y) + _abs(nq1 + nq2) * q_vp + _abs(nq1) * q_vt + nq_l1 * f_v_err + u2_dot_v) * UP + SUB
        d_prp_v = (_abs(-nq2 * u2x + nq1 * u2y) + _abs(-nq2 + nq1) * q_vp + _abs(nq2) * q_vt + nq_l1 * f_v_err + u2_dot_v) * UP + SUB
        alpha_v = (d_par_v / denom_v) * UP + SUB
        vr1 = (L_v * vr1 + alpha_v) * UP + SUB
        vr2 = ((d_prp_v + alpha_v * sig2_v) / sv_lo) * UP + SUB
        vq1 = nq1; vq2 = nq2; vt0h = vt0h_n; vt0l = vt0l_n; vp0h = vp0h_n; vp0l = vp0l_n

        vtr_n = ((_abs(vq1) + abs_nvsx_s) * vr1 + _abs(vq2) * vr2) * UP + SUB
        rad_vt_n = (_abs(vt0l) + vt_poly_sum + vtr_n) * UP + SUB
        vt_hi_bnd = _nextafter(vt0h + rad_vt_n, _inf)
        if not _isfinite(vt_hi_bnd):
            return 0
        if vt_hi_bnd <= 0.0:
            return step + 1

        if Q_sc > 0 and step >= sc_min_step and (step % sc_stride) == 0:
            if vt0h - vt_poly_sum + vtr_n <= 0.0:
                base_err = _abs(vt0l) + vtr_n + 4.0 * U * _abs(vt0h)
                avt = [_abs(vth[j]) for j in range(14)]
                new_alive = []
                for qi in alive_sc:
                    ar = A_l[qi]; b0r = B0_l[qi]; b1r = B1_l[qi]; hrr = HR_l[qi]
                    v0 = 0.0; lb0 = 0.0; lb1 = 0.0; hr_v = 0.0
                    for j in range(14):
                        vj = vth[j]
                        v0 += ar[j] * vj; lb0 += b0r[j] * vj; lb1 += b1r[j] * vj
                        hr_v += hrr[j] * avt[j]
                    R_sc = (_abs(lb0) + _abs(lb1) + hr_v + base_err) * UP + SUB
                    ub_v = _nextafter((vt0h + v0) + R_sc, _inf)
                    if not (_isfinite(ub_v) and ub_v <= 0.0):
                        new_alive.append(qi)
                alive_sc = new_alive
                if not alive_sc:
                    return step + 1

        if rad_t > 0.05 or vtr_n > 1e4:
            return 0

        if _abs(vt0h) > 1e6 or _abs(vp0h) > 1e6:
            inv_s = 2.0 ** -20
            vt0h *= inv_s; vt0l *= inv_s; vp0h *= inv_s; vp0l *= inv_s
            for j in range(14):
                vth[j] *= inv_s; vph[j] *= inv_s
            vr1 = vr1 * inv_s + SUB
            vr2 = vr2 * inv_s + (1.0 + sig2_v) * 1e-300 + SUB

        hs0 = 0.5 * s0; i6c0 = _INV6_FL * c0_t; i24s0 = _INV24_FL * s0; i120c0 = _INV120_FL * c0_t
        st[0] = c0_t * th[0]; st[1] = c0_t * th[1]
        for j in range(2, 5):
            st[j] = c0_t * th[j] - hs0 * q[j - 2]
        for j in range(5, 9):
            st[j] = c0_t * th[j] - hs0 * q[j - 2] - i6c0 * c[j - 5]
        for j in range(9, 14):
            st[j] = c0_t * th[j] - hs0 * q[j - 2] - i6c0 * c[j - 5] + i24s0 * f[j - 9]
        for j in range(14, 20):
            st[j] = c0_t * th[j] - hs0 * q[j - 2] - i6c0 * c[j - 5] + i24s0 * f[j - 9] + i120c0 * g[j - 14]
        sin_rem_poly = (0.5 * abs_s0_bnd * ov2 + _INV6_UP * abs_c0_bnd * ov3 + _INV24_UP * abs_s0_bnd * ov4 + _INV120_UP * abs_c0_bnd * ov5
                        + rem_trig_p + 0.5 * tr * tr + 4.0 * U * d1 + 96.0 * U * poly_hi_s + 1e-29) * UP + SUB

        p_t = k0h * s0h
        pe_t = ((k0_hh * s0_hh - p_t) + k0_hh * s0_hl + k0_hl * s0_hh) + k0_hl * s0_hl
        s2 = pe_t + (k0h * s0l + k0l * s0h); ks0h = p_t + s2; v2 = ks0h - p_t; ks0l = (p_t - (ks0h - v2)) + (s2 - v2)
        for j in range(20):
            ks[j] = k0h * st[j]
        ks[0] += dk * s0
        ks[2] += dk * st[0]; ks[3] += dk * st[1]
        ks[5] += dk * st[2]; ks[6] += dk * st[3]; ks[7] += dk * st[4]
        ks[9] += dk * st[5]; ks[10] += dk * st[6]; ks[11] += dk * st[7]; ks[12] += dk * st[8]
        ks[14] += dk * st[9]; ks[15] += dk * st[10]; ks[16] += dk * st[11]; ks[17] += dk * st[12]; ks[18] += dk * st[13]
        ks_ho = dk * (_abs(st[14]) + _abs(st[15]) + _abs(st[16]) + _abs(st[17]) + _abs(st[18]) + _abs(st[19]))

        p1_s = _abs(ph[0]) + _abs(ph[1])
        p_hi_s = 0.0
        for j in range(2, 20):
            p_hi_s += _abs(ph[j])
        t_hi_s = d2 + d3 + d4 + d5

        s = p0h + ks0h; v = s - p0h; sl_t = (p0h - (s - v)) + (ks0h - v); s2 = sl_t + (p0l + ks0l); p0h_n = s + s2; v2 = p0h_n - s; p0l_n = (s - (p0h_n - v2)) + (s2 - v2)
        pn1_s = 0.0; pn_hi_s = 0.0
        for j in range(2):
            nv = ph[j] + ks[j]; ph[j] = nv; pn1_s += _abs(nv)
        for j in range(2, 20):
            nv = ph[j] + ks[j]; ph[j] = nv; pn_hi_s += _abs(nv)
        s = t0h + p0h_n; v = s - t0h; sl_t = (t0h - (s - v)) + (p0h_n - v); s2 = sl_t + (t0l + p0l_n); t0_raw_h = s + s2; v2 = t0_raw_h - s; t0_raw_l = (s - (t0_raw_h - v2)) + (s2 - v2)
        for j in range(20):
            th[j] += ph[j]

        if 0.0 <= t0_raw_h < 2.0 * _TPI_HI:
            if t0_raw_h >= _TPI_HI:
                s = t0_raw_h - _TPI_HI; v = s - t0_raw_h; sl_t = (t0_raw_h - (s - v)) + (-_TPI_HI - v); s2 = sl_t + (t0_raw_l - _TPI_LO); t0h_n = s + s2; v2 = t0h_n - s; t0l_n = (s - (t0h_n - v2)) + (s2 - v2)
            else:
                t0h_n = t0_raw_h; t0l_n = t0_raw_l
            qw_abs = 1.0
        else:
            q_wrap = _floor(t0_raw_h / _TPI_HI)
            cc = _SPLIT * q_wrap; qw_h = cc - (cc - q_wrap); qw_l = q_wrap - qw_h
            wh1 = q_wrap * _TPI_HI; wl1 = ((qw_h * tpi_hh - wh1) + qw_h * tpi_hl + qw_l * tpi_hh) + qw_l * tpi_hl
            wh2 = q_wrap * _TPI_LO; wl2 = ((qw_h * tpi_lh - wh2) + qw_h * tpi_ll + qw_l * tpi_lh) + qw_l * tpi_ll
            s = wh1 + wh2; v = s - wh1; sl_t = (wh1 - (s - v)) + (wh2 - v); s2 = sl_t + (wl1 + wl2); sub_h = s + s2; v2 = sub_h - s; sub_l = (s - (sub_h - v2)) + (s2 - v2)
            s = t0_raw_h - sub_h; v = s - t0_raw_h; sl_t = (t0_raw_h - (s - v)) + (-sub_h - v); s2 = sl_t + (t0_raw_l - sub_l); t0h_n = s + s2; v2 = t0h_n - s; t0l_n = (s - (t0h_n - v2)) + (s2 - v2)
            qw_abs = _abs(q_wrap)
            if qw_abs < 1.0:
                qw_abs = 1.0
        if t0h_n < 0.0:
            s = t0h_n + _TPI_HI; v = s - t0h_n; sl_t = (t0h_n - (s - v)) + (_TPI_HI - v); s2 = sl_t + (t0l_n + _TPI_LO); t0h_n = s + s2; v2 = t0h_n - s; t0l_n = (s - (t0h_n - v2)) + (s2 - v2)
        if t0h_n > _TPI_HI:
            s = t0h_n - _TPI_HI; v = s - t0h_n; sl_t = (t0h_n - (s - v)) + (-_TPI_HI - v); s2 = sl_t + (t0l_n - _TPI_LO); t0h_n = s + s2; v2 = t0h_n - s; t0l_n = (s - (t0h_n - v2)) + (s2 - v2)

        p_fl = 8.0 * U * (p1_s + k0pdk * d1 + dk) + 96.0 * U * (p_hi_s + k0pdk * poly_hi_s) + 1e-29 * (_abs(p0h) + 1.0)
        t_fl = 4.0 * U * (d1 + pn1_s) + 32.0 * U * (t_hi_s + pn_hi_s) + (qw_abs + 2.0) * 1e-29 * (_abs(p0h_n) + 1.0)

        o_quad_err = (((kc1s * os2_x + kc2s * os_x_all) + dc_rem_o * (_abs(q1) + os_x_all)) * r1
                      + (kc1s + kc2s + dc_rem_o) * _abs(q2) * r2) * UP + SUB
        q_p = (ks_ho + k0pdk * sin_rem_poly + o_quad_err + p_fl) * UP + SUB
        q_t = t_fl * UP + SUB

        ow0x = one_p_kc * q1 + q2; ow0y = kc0 * q1 + q2
        for j in range(5):
            owsx[j] = one_p_kc * ox[j] + oy[j]
            owsy[j] = kc0 * ox[j] + oy[j]
        ko0 = kc_0 * q1; ko1 = kc_1 * q1
        owsx[0] += ko0; owsy[0] += ko0; owsx[1] += ko1; owsy[1] += ko1
        dk_o0 = kc_0 * ox[0] + kc[2] * q1
        dk_o1 = kc_0 * ox[1] + kc_1 * ox[0] + kc[3] * q1
        dk_o2 = kc_1 * ox[1] + kc[4] * q1
        owsx[2] += dk_o0; owsy[2] += dk_o0; owsx[3] += dk_o1; owsy[3] += dk_o1; owsx[4] += dk_o2; owsy[4] += dk_o2

        ou2x = (-one_p_kc * q2 + q1) * r2; ou2y = (-kc0 * q2 + q1) * r2
        L_o = _sqrt(ow0x * ow0x + ow0y * ow0y)
        if not (_isfinite(L_o) and L_o > 0.0 and _abs(p0h_n) <= 1e6):
            return 0
        inv_Lo = 1.0 / L_o
        mq1 = ow0x * inv_Lo; mq2 = ow0y * inv_Lo
        mq_sq = mq1 * mq1 + mq2 * mq2
        so_lo = mq_sq * DN
        abs_osy_s = _abs(oy[0]) + _abs(oy[1]) + _abs(oy[2]) + _abs(oy[3]) + _abs(oy[4])
        os_l1 = os_x_all + abs_osy_s
        f_o_err = (48.0 * U * ((_abs(one_p_kc) + 1.0) * (1.0 + os_l1) + (kc1s + kc2s) * (1.0 + os_x_all)) * r1
                   + 24.0 * U * (_abs(one_p_kc) + 1.0) * r2 + SUB) * UP
        abs_nosx_s = 0.0; abs_nosy_s = 0.0; sig1_acc = 0.0; sig2_acc = 0.0
        for j in range(5):
            nx = owsx[j] * inv_Lo; ny = owsy[j] * inv_Lo
            ox[j] = nx; oy[j] = ny
            abs_nosx_s += _abs(nx); abs_nosy_s += _abs(ny)
            sig1_acc += _abs(mq1 * nx + mq2 * ny)
            sig2_acc += _abs(-mq2 * nx + mq1 * ny)
        mq_l1 = _abs(mq1) + _abs(mq2)
        s_dot_o = 4.0 * U * mq_l1 * (abs_nosx_s + abs_nosy_s) + SUB
        sig1_o = (sig1_acc + s_dot_o) * UP + SUB
        sig2_o = (sig2_acc + s_dot_o) * UP + SUB
        denom_o = (so_lo - sig1_o) * DN
        if not (_isfinite(denom_o) and _isfinite(so_lo) and denom_o > 0.5 and so_lo > 0.5 and mq_sq <= 1.01):
            return 0

        u2_dot_o = 4.0 * U * mq_l1 * (_abs(ou2x) + _abs(ou2y)) + SUB
        d_par_o = (_abs(mq1 * ou2x + mq2 * ou2y) + _abs(mq1 + mq2) * q_p + _abs(mq1) * q_t + mq_l1 * f_o_err + u2_dot_o) * UP + SUB
        d_prp_o = (_abs(-mq2 * ou2x + mq1 * ou2y) + _abs(-mq2 + mq1) * q_p + _abs(mq2) * q_t + mq_l1 * f_o_err + u2_dot_o) * UP + SUB
        alpha_o = (d_par_o / denom_o) * UP + SUB
        r1 = (L_o * r1 + alpha_o) * UP + SUB
        r2 = ((d_prp_o + alpha_o * sig2_o) / so_lo) * UP + SUB
        q1 = mq1; q2 = mq2; p0h = p0h_n; p0l = p0l_n; t0h = t0h_n; t0l = t0l_n
    return 0


# ---- Stage 3: DD-center TM5/TM4 + PF2 + Exact Dyadic 8x8 Sub-Cell Bitmask ----
def certify_stage3_bucket(
    kl, kh, pl, ph, k_ref, c0=C_SHEAR,
    max_iter=115000, sc_stride=24, sc_min_step=0, scalar_thresh=6, label="S3",
):
    t_start = time.time()
    n = len(kl)
    c0_h = float(c0)
    U = U_ROUNDOFF; UP = UP_MUL; DN = DOWN_MUL; SUB = SUBNORM_PAD
    tpi_hh, tpi_hl = split_val(TPI_HI)
    tpi_lh, tpi_ll = split_val(TPI_LO)
    Q_sc, AB_sc, HR_sc = SC_Q8, SC_AB8, SC_HR8
    A_l = AB_sc[:Q_sc].tolist(); B0_l = AB_sc[Q_sc:2 * Q_sc].tolist()
    B1_l = AB_sc[2 * Q_sc:].tolist(); HR_l = HR_sc.tolist()

    ks_out = np.zeros(n, dtype=np.int32)
    max_k_used = 0
    prev_err = np.seterr(divide="ignore", over="ignore", invalid="ignore")
    try:
        skh, skl = two_sum(kl, kh); k0h, k0l = 0.5 * skh, 0.5 * skl
        d1h, d1l = dd_sub(kh, np.zeros(n), k0h, k0l); d2h, d2l = dd_sub(k0h, k0l, kl, np.zeros(n))
        dk = np.nextafter(np.maximum(np.abs(d1h) + np.abs(d1l), np.abs(d2h) + np.abs(d2l)) * UP, np.inf)
        sph, spl = two_sum(pl, ph); pt0h, pt0l = 0.5 * sph, 0.5 * spl
        dp1h, dp1l = dd_sub(ph, np.zeros(n), pt0h, pt0l); dp2h, dp2l = dd_sub(pt0h, pt0l, pl, np.zeros(n))
        dpt = np.nextafter(np.maximum(np.abs(dp1h) + np.abs(dp1l), np.abs(dp2h) + np.abs(dp2l)) * UP, np.inf)

        k0_hh, k0_hl = split_val(k0h)
        c0_arr = np.full(n, c0_h); c0_hh_s, c0_hl_s = split_val(c0_arr)
        dkr_h, dkr_l = dd_sub(k0h, k0l, np.full(n, k_ref), np.zeros(n))
        dkr_hh, dkr_hl = split_val(dkr_h)
        sh_h, sh_l = dd_mul_ps(c0_arr, c0_hh_s, c0_hl_s, np.zeros(n), dkr_h, dkr_hh, dkr_hl, dkr_l)
        p0h, p0l = dd_add(pt0h, pt0l, sh_h, sh_l)

        p_hi = np.zeros((20, n), dtype=np.float64)
        p_hi[0] = c0_h * dk; p_hi[1] = dpt
        t0h = np.full(n, PI_HI); t0l = np.full(n, PI_LO)
        t_hi = np.zeros((20, n), dtype=np.float64)
        q1 = np.ones(n); q2 = np.zeros(n)
        osx = np.zeros((5, n), dtype=np.float64); osy = np.zeros((5, n), dtype=np.float64)
        r1 = np.full(n, 2.0 ** -100)
        r2 = (2.0 * U * abs(c0_h) * dk + 1e-29 * (np.abs(p0h) + 1.0)) * UP + SUB

        vt0h = np.ones(n); vt0l = np.zeros(n); vt_hi = np.zeros((14, n), dtype=np.float64)
        vp0h = 0.5 * k0h; vp0l = 0.5 * k0l; vp_hi = np.zeros((14, n), dtype=np.float64); vp_hi[0] = 0.5 * dk
        vq1 = np.ones(n); vq2 = np.zeros(n)
        vsx = np.zeros((5, n), dtype=np.float64); vsy = np.zeros((5, n), dtype=np.float64)
        vr1 = np.full(n, 1e-29); vr2 = np.full(n, 1e-29)

        sub_alive = np.ones((Q_sc, n), dtype=bool)
        cur_idx = np.arange(n)
        alive = np.ones(n, dtype=bool); n_dead = 0
        q = np.empty((18, n), dtype=np.float64)
        c = np.empty((15, n), dtype=np.float64)
        f = np.empty((11, n), dtype=np.float64)
        g = np.empty((6, n), dtype=np.float64)
        abs_t = np.zeros((20, n), dtype=np.float64)
        abs_p = np.abs(p_hi)
        p1_s = abs_p[0] + abs_p[1]; p_hi_s = np.zeros(n, dtype=np.float64)
        abs_vt = np.zeros((14, n), dtype=np.float64)
        vp_poly_s = np.abs(vp_hi).sum(axis=0)
        abs_vsx = np.zeros((5, n), dtype=np.float64)
        abs_vsy_s = np.zeros(n, dtype=np.float64)
        abs_osx = np.zeros((5, n), dtype=np.float64)
        abs_osy_s = np.zeros(n, dtype=np.float64)

        for step in range(max_iter):
            m = len(cur_idx)
            if m - n_dead <= scalar_thresh:
                for j_idx in np.where(alive)[0]:
                    ks_i = _scalar_stage3_single(
                        step, max_iter, sc_stride, sc_min_step, Q_sc, A_l, B0_l, B1_l, HR_l,
                        float(k0h[j_idx]), float(k0l[j_idx]), float(k0_hh[j_idx]), float(k0_hl[j_idx]), float(dk[j_idx]),
                        float(p0h[j_idx]), float(p0l[j_idx]), float(t0h[j_idx]), float(t0l[j_idx]),
                        p_hi[:, j_idx], t_hi[:, j_idx],
                        float(q1[j_idx]), float(q2[j_idx]), osx[:, j_idx], osy[:, j_idx], float(r1[j_idx]), float(r2[j_idx]),
                        float(vt0h[j_idx]), float(vt0l[j_idx]), float(vp0h[j_idx]), float(vp0l[j_idx]),
                        vt_hi[:, j_idx], vp_hi[:, j_idx],
                        float(vq1[j_idx]), float(vq2[j_idx]), vsx[:, j_idx], vsy[:, j_idx], float(vr1[j_idx]), float(vr2[j_idx]),
                        sub_alive[:, j_idx],
                    )
                    check(ks_i > 0, f"{label} scalar tail leaf failed to certify")
                    ks_out[int(cur_idx[j_idx])] = ks_i
                    if ks_i > max_k_used:
                        max_k_used = ks_i
                break

            s0h, s0l, c0h, c0l = trig_center_dd(t0h, t0l)
            s0 = s0h; c0_t = c0h

            os1_x = abs_osx[0] + abs_osx[1]
            os2_x = abs_osx[2] + abs_osx[3] + abs_osx[4]
            os_x_all = os1_x + os2_x
            tr = ((np.abs(q1) + os_x_all) * r1 + np.abs(q2) * r2) * UP + SUB
            d1 = (abs_t[0] + abs_t[1]) * UP
            d2 = (abs_t[2] + abs_t[3] + abs_t[4]) * UP
            d3 = (abs_t[5] + abs_t[6] + abs_t[7] + abs_t[8]) * UP
            d4 = (abs_t[9] + abs_t[10] + abs_t[11] + abs_t[12] + abs_t[13]) * UP
            d5 = (abs_t[14] + abs_t[15] + abs_t[16] + abs_t[17] + abs_t[18] + abs_t[19]) * UP
            d_poly = (d1 + d2 + d3 + d4 + d5) * UP + SUB
            rad_t = (d_poly + tr) * UP + SUB

            c2_2 = d1 * d1; c2_3 = 2.0 * d1 * d2; c2_4 = 2.0 * d1 * d3 + d2 * d2; c2_5 = 2.0 * (d1 * d4 + d2 * d3)
            d45 = d4 + d5; d345 = d3 + d45; d2345 = d2 + d345
            ov2 = (2.0 * d1 * d5 + 2.0 * d2 * d45 + d3 * (d3 + 2.0 * d45) + d45 * d45) * UP + SUB
            c3_3 = c2_2 * d1; c3_4 = c2_2 * d2 + c2_3 * d1; c3_5 = c2_2 * d3 + c2_3 * d2 + c2_4 * d1
            ov3 = (c2_2 * d45 + c2_3 * d345 + c2_4 * d2345 + c2_5 * d_poly + ov2 * d_poly) * UP + SUB
            c4_4 = c3_3 * d1; c4_5 = c3_3 * d2 + c3_4 * d1
            ov4 = (c3_3 * d345 + c3_4 * d2345 + c3_5 * d_poly + ov3 * d_poly) * UP + SUB
            ov5 = (c4_4 * d2345 + c4_5 * d_poly + ov4 * d_poly) * UP + SUB

            dp2 = d_poly * d_poly; dp3 = dp2 * d_poly
            rem_trig_p = (TRIG_DD_ERR * (1.0 + d_poly + 0.5 * dp2 + INV6_UP * dp3 + INV24_UP * dp2 * dp2 + INV120_UP * dp3 * dp2)
                          + INV720_UP * dp3 * dp3) * UP + SUB

            t1 = t_hi[0]; t2 = t_hi[1]; t3 = t_hi[2]; t4 = t_hi[3]; t5 = t_hi[4]
            t1_2 = 2.0 * t1; t2_2 = 2.0 * t2
            t1t1 = t1 * t1; t1t2 = t1 * t2; t2t2 = t2 * t2
            q[0] = t1t1; q[1] = t1_2 * t2; q[2] = t2t2
            q[3:6] = t1_2 * t_hi[2:5]; q[6] = 0.0; q[4:7] += t2_2 * t_hi[2:5]
            q[7:11] = t1_2 * t_hi[5:9]; q[11] = 0.0; q[8:12] += t2_2 * t_hi[5:9]
            p2sq0 = t3 * t3; p2sq1 = 2.0 * t3 * t4; p2sq2 = 2.0 * t3 * t5 + t4 * t4; p2sq3 = 2.0 * t4 * t5; p2sq4 = t5 * t5
            q[7] += p2sq0; q[8] += p2sq1; q[9] += p2sq2; q[10] += p2sq3; q[11] += p2sq4
            q[12:17] = t1_2 * t_hi[9:14]; q[17] = 0.0; q[13:18] += t2_2 * t_hi[9:14]
            q[12:16] += (2.0 * t3) * t_hi[5:9]; q[13:17] += (2.0 * t4) * t_hi[5:9]; q[14:18] += (2.0 * t5) * t_hi[5:9]

            c[0] = t1t1 * t1; c[1] = 3.0 * t1t1 * t2; c[2] = 3.0 * t1 * t2t2; c[3] = t2t2 * t2
            c[4:7] = (3.0 * q[0]) * t_hi[2:5]; c[7] = 0.0; c[8] = 0.0
            c[5:8] += (3.0 * q[1]) * t_hi[2:5]; c[6:9] += (3.0 * q[2]) * t_hi[2:5]
            c[9:13] = (3.0 * q[0]) * t_hi[5:9]; c[13] = 0.0; c[14] = 0.0
            c[10:14] += (3.0 * q[1]) * t_hi[5:9]; c[11:15] += (3.0 * q[2]) * t_hi[5:9]
            t1_3 = 3.0 * t1; t2_3 = 3.0 * t2
            c[9] += t1_3 * p2sq0; c[10] += t1_3 * p2sq1 + t2_3 * p2sq0; c[11] += t1_3 * p2sq2 + t2_3 * p2sq1
            c[12] += t1_3 * p2sq3 + t2_3 * p2sq2; c[13] += t1_3 * p2sq4 + t2_3 * p2sq3; c[14] += t2_3 * p2sq4

            f[0] = t1t1 * t1t1; f[1] = 4.0 * t1t1 * t1t2; f[2] = 6.0 * t1t1 * t2t2; f[3] = 4.0 * t1t2 * t2t2; f[4] = t2t2 * t2t2
            f[5:8] = (4.0 * c[0]) * t_hi[2:5]; f[8] = 0.0; f[9] = 0.0; f[10] = 0.0
            f[6:9] += (4.0 * c[1]) * t_hi[2:5]; f[7:10] += (4.0 * c[2]) * t_hi[2:5]; f[8:11] += (4.0 * c[3]) * t_hi[2:5]

            g[0] = f[0] * t1; g[1] = 5.0 * c[0] * t1 * t2; g[2] = 10.0 * t1t1 * t1 * t2t2
            g[3] = 10.0 * t1t1 * t2 * t2t2; g[4] = 5.0 * t1 * t2t2 * t2t2; g[5] = f[4] * t2

            s0_hh, s0_hl = split_val(s0h); c0_hh, c0_hl = split_val(c0h)

            ct_hi = (-s0) * t_hi[0:14]
            ct_hi[2:14] -= (0.5 * c0_t) * q[0:12]
            ct_hi[5:14] += (INV6_FL * s0) * c[0:9]
            ct_hi[9:14] += (INV24_FL * c0_t) * f[0:5]

            abs_s0_bnd = np.minimum(1.0, (np.abs(s0h) + np.abs(s0l) + TRIG_DD_ERR) * UP)
            abs_c0_bnd = np.minimum(1.0, (np.abs(c0h) + np.abs(c0l) + TRIG_DD_ERR) * UP)
            sin_xi_bnd = np.minimum(1.0, (abs_s0_bnd + rad_t) * UP)
            cos_d5 = (abs_s0_bnd * d5 + 0.5 * abs_c0_bnd * (c2_5 + ov2) + INV6_UP * abs_s0_bnd * (c3_5 + ov3)
                      + INV24_UP * abs_c0_bnd * (c4_5 + ov4) + INV120_UP * abs_s0_bnd * (c4_4 * d1 + ov5))
            poly_hi_s = d2 + d3 + d4 + d5 + c2_2 + c2_3 + c2_4 + c2_5 + c3_3 + c3_4 + c3_5 + c4_4 + c4_5 + c4_4 * d1
            poly_d = d1 + poly_hi_s
            cos_poly_err = (cos_d5 + rem_trig_p + 96.0 * U * poly_d + 1e-29) * UP + SUB
            cos_rem = (sin_xi_bnd * tr + cos_poly_err) * UP + SUB

            kc0h, kc0l = dd_mul_ps(k0h, k0_hh, k0_hl, k0l, c0h, c0_hh, c0_hl, c0l); kc0 = kc0h
            kc_hi = k0h * ct_hi
            kc_hi[0] += dk * c0_t; kc_hi[2:4] += dk * ct_hi[0:2]; kc_hi[5:8] += dk * ct_hi[2:5]; kc_hi[9:13] += dk * ct_hi[5:9]
            kc_ho = dk * np.abs(ct_hi[9:14]).sum(axis=0)
            k0pdk = k0h + dk
            kc_fl = 96.0 * U * (k0pdk * poly_d + dk) + 1e-29
            kc_rem = (kc_ho + k0pdk * cos_rem + kc_fl) * UP + SUB

            abs_kc = np.abs(kc_hi)
            kc1s = abs_kc[0] + abs_kc[1]
            kc2s = abs_kc[2] + abs_kc[3] + abs_kc[4]
            kc3s = abs_kc[5] + abs_kc[6] + abs_kc[7] + abs_kc[8]
            kc4s = abs_kc[9] + abs_kc[10] + abs_kc[11] + abs_kc[12] + abs_kc[13]
            dc_rem_o = (np.abs(kc0l) + kc3s + kc4s + kc_ho + k0pdk * cos_poly_err + kc_fl) * UP + SUB
            dc_rem_v = (dc_rem_o + k0pdk * sin_xi_bnd * tr) * UP + SUB

            kc0_hh, kc0_hl = split_val(kc0h); vt0_hh, vt0_hl = split_val(vt0h)
            pr0h, pr0l = dd_mul_ps(kc0h, kc0_hh, kc0_hl, kc0l, vt0h, vt0_hh, vt0_hl, vt0l); vt0 = vt0h
            pr_hi = kc0 * vt_hi + kc_hi * vt0
            pr_hi[2:4] += kc_hi[0] * vt_hi[0:2]; pr_hi[3:5] += kc_hi[1] * vt_hi[0:2]
            pr_hi[5:8] += kc_hi[0] * vt_hi[2:5]; pr_hi[6:9] += kc_hi[1] * vt_hi[2:5]
            pr_hi[5:8] += vt_hi[0] * kc_hi[2:5]; pr_hi[6:9] += vt_hi[1] * kc_hi[2:5]
            pr_hi[9:13] += kc_hi[0] * vt_hi[5:9]; pr_hi[10:14] += kc_hi[1] * vt_hi[5:9]
            pr_hi[9:13] += vt_hi[0] * kc_hi[5:9]; pr_hi[10:14] += vt_hi[1] * kc_hi[5:9]
            pr_hi[9:12] += kc_hi[2] * vt_hi[2:5]; pr_hi[10:13] += kc_hi[3] * vt_hi[2:5]; pr_hi[11:14] += kc_hi[4] * vt_hi[2:5]
            vt1s = abs_vt[0] + abs_vt[1]
            vt2s = abs_vt[2] + abs_vt[3] + abs_vt[4]
            vt3s = abs_vt[5] + abs_vt[6] + abs_vt[7] + abs_vt[8]
            vt4s = abs_vt[9] + abs_vt[10] + abs_vt[11] + abs_vt[12] + abs_vt[13]
            prod_ho = (kc1s * vt4s + kc2s * (vt3s + vt4s) + kc3s * (vt2s + vt3s + vt4s) + kc4s * (vt1s + vt2s + vt3s + vt4s)) * UP
            vt_poly_s = vt1s + vt2s + vt3s + vt4s; kc_poly_s = kc1s + kc2s + kc3s + kc4s
            vt_tot = (np.abs(vt0h) + np.abs(vt0l) + vt_poly_s) * UP + SUB

            vp0h_n, vp0l_n = dd_add(vp0h, vp0l, pr0h, pr0l); vp_hi_n = vp_hi + pr_hi
            vt0h_n, vt0l_n = dd_add(vt0h, vt0l, vp0h_n, vp0l_n); vt_hi_n = vt_hi + vp_hi_n
            vpn_poly_s = np.abs(vp_hi_n).sum(axis=0)
            vp_fl = 96.0 * U * (vp_poly_s + np.abs(kc0) * vt_poly_s + kc_poly_s * vt_tot) + 1e-29 * (np.abs(vp0h) + np.abs(vt0h) + 1.0)
            vt_fl = 32.0 * U * (vt_poly_s + vpn_poly_s) + 1e-29 * (np.abs(vt0h) + np.abs(vp0h_n) + 1.0)
            vp_poly_s = vpn_poly_s

            vs1_x = abs_vsx[0] + abs_vsx[1]; vs2_x = abs_vsx[2] + abs_vsx[3] + abs_vsx[4]
            vs_x_all = vs1_x + vs2_x
            v_quad_err = (((kc1s * vs2_x + kc2s * vs_x_all) + dc_rem_v * (np.abs(vq1) + vs_x_all)) * vr1
                          + (kc1s + kc2s + dc_rem_v) * np.abs(vq2) * vr2) * UP + SUB
            q_vp = (prod_ho + kc_rem * vt_tot + v_quad_err + vp_fl) * UP + SUB
            q_vt = vt_fl * UP + SUB

            one_p_kc = 1.0 + kc0
            w0x = one_p_kc * vq1 + vq2; w0y = kc0 * vq1 + vq2
            wsx = one_p_kc * vsx + vsy; wsy = kc0 * vsx + vsy
            kv0 = kc_hi[0] * vq1; kv1 = kc_hi[1] * vq1
            wsx[0] += kv0; wsy[0] += kv0; wsx[1] += kv1; wsy[1] += kv1
            dk_v0 = kc_hi[0] * vsx[0] + kc_hi[2] * vq1
            dk_v1 = kc_hi[0] * vsx[1] + kc_hi[1] * vsx[0] + kc_hi[3] * vq1
            dk_v2 = kc_hi[1] * vsx[1] + kc_hi[4] * vq1
            wsx[2] += dk_v0; wsy[2] += dk_v0; wsx[3] += dk_v1; wsy[3] += dk_v1; wsx[4] += dk_v2; wsy[4] += dk_v2

            u2x = (-one_p_kc * vq2 + vq1) * vr2; u2y = (-kc0 * vq2 + vq1) * vr2
            L_v = np.sqrt(w0x * w0x + w0y * w0y)
            inv_Lv = 1.0 / L_v
            nq1 = w0x * inv_Lv; nq2 = w0y * inv_Lv
            nvsx = wsx * inv_Lv; nvsy = wsy * inv_Lv
            nq_sq = nq1 * nq1 + nq2 * nq2
            sv_lo = nq_sq * DN
            vs_l1 = vs_x_all + abs_vsy_s
            f_v_err = (48.0 * U * ((np.abs(one_p_kc) + 1.0) * (1.0 + vs_l1) + (kc1s + kc2s) * (1.0 + vs_x_all)) * vr1
                       + 24.0 * U * (np.abs(one_p_kc) + 1.0) * vr2 + SUB) * UP
            nq_l1 = np.abs(nq1) + np.abs(nq2)
            abs_nvsx = np.abs(nvsx); abs_nvsx_s = abs_nvsx.sum(axis=0)
            abs_nvsy_s = np.abs(nvsy).sum(axis=0)
            s_dot_v = 4.0 * U * nq_l1 * (abs_nvsx_s + abs_nvsy_s) + SUB
            sig1_v = (np.abs(nq1 * nvsx + nq2 * nvsy).sum(axis=0) + s_dot_v) * UP + SUB
            sig2_v = (np.abs(-nq2 * nvsx + nq1 * nvsy).sum(axis=0) + s_dot_v) * UP + SUB
            denom_v = (sv_lo - sig1_v) * DN
            u2_dot_v = 4.0 * U * nq_l1 * (np.abs(u2x) + np.abs(u2y)) + SUB
            d_par_v = (np.abs(nq1 * u2x + nq2 * u2y) + np.abs(nq1 + nq2) * q_vp + np.abs(nq1) * q_vt + nq_l1 * f_v_err + u2_dot_v) * UP + SUB
            d_prp_v = (np.abs(-nq2 * u2x + nq1 * u2y) + np.abs(-nq2 + nq1) * q_vp + np.abs(nq2) * q_vt + nq_l1 * f_v_err + u2_dot_v) * UP + SUB
            alpha_v = (d_par_v / denom_v) * UP + SUB
            vr1 = (L_v * vr1 + alpha_v) * UP + SUB
            vr2 = ((d_prp_v + alpha_v * sig2_v) / sv_lo) * UP + SUB
            vq1, vq2, vsx, vsy = nq1, nq2, nvsx, nvsy
            abs_vsx, abs_vsy_s = abs_nvsx, abs_nvsy_s
            vt0h, vt0l, vt_hi = vt0h_n, vt0l_n, vt_hi_n; vp0h, vp0l, vp_hi = vp0h_n, vp0l_n, vp_hi_n

            vtr_n = ((np.abs(vq1) + abs_nvsx_s) * vr1 + np.abs(vq2) * vr2) * UP + SUB
            abs_vt = np.abs(vt_hi)
            vt_poly_sum = abs_vt.sum(axis=0)
            rad_vt_n = (np.abs(vt0l) + vt_poly_sum + vtr_n) * UP + SUB
            vt_hi_bnd = np.nextafter(vt0h + rad_vt_n, np.inf)
            bad_v = ((~np.isfinite(vt_hi_bnd)) | (~np.isfinite(denom_v)) | (~np.isfinite(sv_lo))
                     | (denom_v <= 0.5) | (sv_lo <= 0.5) | (nq_sq > 1.01) | (~np.isfinite(L_v)) | (L_v <= 0.0))
            killed = alive & (~bad_v) & (vt_hi_bnd <= 0.0)

            if step >= sc_min_step and (step % sc_stride) == 0:
                cand = alive & (~bad_v) & (~killed) & (vt0h - vt_poly_sum + vtr_n <= 0.0)
                if np.any(cand):
                    ci = np.where(cand)[0]
                    ab_res = AB_sc @ vt_hi[:, ci]
                    val0 = ab_res[:Q_sc]
                    lin_r = np.abs(ab_res[Q_sc:2 * Q_sc]) + np.abs(ab_res[2 * Q_sc:])
                    ho_r = HR_sc @ abs_vt[:, ci]
                    base_err = (np.abs(vt0l[ci]) + vtr_n[ci] + 4.0 * U * np.abs(vt0h[ci]))[None, :]
                    R_sc = (lin_r + ho_r + base_err) * UP + SUB
                    ub_sc = np.nextafter((vt0h[ci][None, :] + val0) + R_sc, np.inf)
                    sub_alive[:, ci] &= ~(np.isfinite(ub_sc) & (ub_sc <= 0.0))
                    now_all_dead = ~np.any(sub_alive[:, ci], axis=0)
                    if np.any(now_all_dead):
                        killed[ci[now_all_dead]] = True

            indet = alive & (~killed) & (bad_v | (rad_t > 0.05) | (vtr_n > 1e4))
            check(not bool(np.any(indet)), f"{label} leaf became indeterminate at step {step + 1}")
            if bool(np.any(killed)):
                ks_out[cur_idx[killed]] = step + 1
                if (step + 1) > max_k_used:
                    max_k_used = step + 1
                alive[killed] = False
                n_dead += int(np.count_nonzero(killed))
                if n_dead >= m:
                    break
                if n_dead >= max(8, m >> 4):
                    keep = alive
                    # Keep coefficients for a fixed degree contiguous across
                    # the surviving boxes, as they are at initialization.
                    def retain_cols(a):
                        return np.ascontiguousarray(a[:, keep])
                    cur_idx = cur_idx[keep]
                    k0h, k0l, k0_hh, k0_hl, dk = k0h[keep], k0l[keep], k0_hh[keep], k0_hl[keep], dk[keep]
                    p0h, p0l, t0h, t0l = p0h[keep], p0l[keep], t0h[keep], t0l[keep]
                    p_hi, t_hi = retain_cols(p_hi), retain_cols(t_hi)
                    q, c, f, g = retain_cols(q), retain_cols(c), retain_cols(f), retain_cols(g)
                    q1, q2, osx, osy, r1, r2 = q1[keep], q2[keep], retain_cols(osx), retain_cols(osy), r1[keep], r2[keep]
                    vt0h, vt0l, vp0h, vp0l = vt0h[keep], vt0l[keep], vp0h[keep], vp0l[keep]
                    vt_hi, vp_hi = retain_cols(vt_hi), retain_cols(vp_hi)
                    vq1, vq2, vsx, vsy, vr1, vr2 = vq1[keep], vq2[keep], retain_cols(vsx), retain_cols(vsy), vr1[keep], vr2[keep]
                    s0h, s0l, s0_hh, s0_hl, c0h, c0l, c0_hh, c0_hl, s0, c0_t, kc0 = (
                        s0h[keep], s0l[keep], s0_hh[keep], s0_hl[keep],
                        c0h[keep], c0l[keep], c0_hh[keep], c0_hl[keep], s0[keep], c0_t[keep], kc0[keep],
                    )
                    kc_hi = retain_cols(kc_hi)
                    abs_s0_bnd, abs_c0_bnd, tr, d1, d2, d3, d4, d5, poly_hi_s, ov2, ov3, ov4, ov5, rem_trig_p, dc_rem_o, kc1s, kc2s, one_p_kc, sig2_v, k0pdk = (
                        abs_s0_bnd[keep], abs_c0_bnd[keep], tr[keep], d1[keep], d2[keep], d3[keep], d4[keep], d5[keep], poly_hi_s[keep],
                        ov2[keep], ov3[keep], ov4[keep], ov5[keep], rem_trig_p[keep],
                        dc_rem_o[keep], kc1s[keep], kc2s[keep], one_p_kc[keep], sig2_v[keep], k0pdk[keep],
                    )
                    p1_s, p_hi_s = p1_s[keep], p_hi_s[keep]
                    abs_vt, vp_poly_s = retain_cols(abs_vt), vp_poly_s[keep]
                    abs_vsx, abs_vsy_s = retain_cols(abs_vsx), abs_vsy_s[keep]
                    abs_osx, abs_osy_s = retain_cols(abs_osx), abs_osy_s[keep]
                    os1_x, os2_x, os_x_all = os1_x[keep], os2_x[keep], os_x_all[keep]
                    sub_alive = retain_cols(sub_alive)
                    alive = np.ones(len(cur_idx), dtype=bool); n_dead = 0
                else:
                    t0h[killed] = PI_HI; t0l[killed] = PI_LO; p0h[killed] = 0.0; p0l[killed] = 0.0
                    t_hi[:, killed] = 0.0; p_hi[:, killed] = 0.0
                    q1[killed] = 1.0; q2[killed] = 0.0; osx[:, killed] = 0.0; osy[:, killed] = 0.0
                    r1[killed] = 0.0; r2[killed] = 0.0
                    vt0h[killed] = 0.0; vt0l[killed] = 0.0; vp0h[killed] = 0.0; vp0l[killed] = 0.0
                    vt_hi[:, killed] = 0.0; vp_hi[:, killed] = 0.0
                    vq1[killed] = 1.0; vq2[killed] = 0.0; vsx[:, killed] = 0.0; vsy[:, killed] = 0.0
                    vr1[killed] = 0.0; vr2[killed] = 0.0
                    s0h[killed] = 0.0; s0l[killed] = 0.0; s0[killed] = 0.0; s0_hh[killed] = 0.0; s0_hl[killed] = 0.0
                    tr[killed] = 0.0; q[:, killed] = 0.0; c[:, killed] = 0.0; f[:, killed] = 0.0; g[:, killed] = 0.0
                    d1[killed] = 0.0; d2[killed] = 0.0; d3[killed] = 0.0; d4[killed] = 0.0; d5[killed] = 0.0
                    poly_hi_s[killed] = 0.0; ov2[killed] = 0.0; ov3[killed] = 0.0; ov4[killed] = 0.0; ov5[killed] = 0.0
                    rem_trig_p[killed] = 0.0; dc_rem_o[killed] = 0.0; kc1s[killed] = 0.0; kc2s[killed] = 0.0
                    kc_hi[:, killed] = 0.0; sig2_v[killed] = 0.0
                    p1_s[killed] = 0.0; p_hi_s[killed] = 0.0
                    abs_vt[:, killed] = 0.0; vp_poly_s[killed] = 0.0
                    abs_vsx[:, killed] = 0.0; abs_vsy_s[killed] = 0.0
                    abs_osx[:, killed] = 0.0; abs_osy_s[killed] = 0.0
                    os1_x[killed] = 0.0; os2_x[killed] = 0.0; os_x_all[killed] = 0.0
                    sub_alive[:, killed] = False

            big = np.maximum(np.abs(vt0h), np.abs(vp0h)) > 1e6
            if np.any(big):
                inv_s = np.where(big, 2.0 ** -20, 1.0)
                vt0h *= inv_s; vt0l *= inv_s; vp0h *= inv_s; vp0l *= inv_s
                vt_hi *= inv_s; vp_hi *= inv_s
                vr1 = vr1 * inv_s + np.where(big, SUB, 0.0)
                vr2 = vr2 * inv_s + np.where(big, (1.0 + sig2_v) * 1e-300 + SUB, 0.0)
                abs_vt *= inv_s; vp_poly_s *= inv_s

            st_hi = c0_t * t_hi
            st_hi[2:] -= (0.5 * s0) * q
            st_hi[5:] -= (INV6_FL * c0_t) * c
            st_hi[9:] += (INV24_FL * s0) * f
            st_hi[14:] += (INV120_FL * c0_t) * g
            sin_rem_poly = (0.5 * abs_s0_bnd * ov2 + INV6_UP * abs_c0_bnd * ov3 + INV24_UP * abs_s0_bnd * ov4 + INV120_UP * abs_c0_bnd * ov5
                            + rem_trig_p + 0.5 * tr * tr + 4.0 * U * d1 + 96.0 * U * poly_hi_s + 1e-29) * UP + SUB

            ks0h, ks0l = dd_mul_ps(k0h, k0_hh, k0_hl, k0l, s0h, s0_hh, s0_hl, s0l)
            ks_hi = k0h * st_hi
            ks_hi[0] += dk * s0; ks_hi[2:4] += dk * st_hi[0:2]; ks_hi[5:8] += dk * st_hi[2:5]
            ks_hi[9:13] += dk * st_hi[5:9]; ks_hi[14:19] += dk * st_hi[9:14]
            ks_ho = dk * np.abs(st_hi[14:20]).sum(axis=0)

            t_hi_s = d2 + d3 + d4 + d5
            p0h_n, p0l_n = dd_add(p0h, p0l, ks0h, ks0l); p_hi_n = p_hi + ks_hi
            t0_raw_h, t0_raw_l = dd_add(t0h, t0l, p0h_n, p0l_n); t_hi_n = t_hi + p_hi_n

            if np.all((t0_raw_h >= 0.0) & (t0_raw_h < 2.0 * TPI_HI)):
                wrap1 = t0_raw_h >= TPI_HI
                if np.any(wrap1):
                    t0h_n, t0l_n = dd_sub(t0_raw_h, t0_raw_l, np.where(wrap1, TPI_HI, 0.0), np.where(wrap1, TPI_LO, 0.0))
                else:
                    t0h_n, t0l_n = t0_raw_h, t0_raw_l
                qw_abs = 1.0
            else:
                q_wrap = np.floor(t0_raw_h / TPI_HI)
                qw_h, qw_l = split_val(q_wrap)
                wh1, wl1 = two_prod_ps(q_wrap, qw_h, qw_l, TPI_HI, tpi_hh, tpi_hl)
                wh2, wl2 = two_prod_ps(q_wrap, qw_h, qw_l, TPI_LO, tpi_lh, tpi_ll)
                sub_h, sub_l = dd_add(wh1, wl1, wh2, wl2)
                t0h_n, t0l_n = dd_sub(t0_raw_h, t0_raw_l, sub_h, sub_l)
                qw_abs = np.maximum(1.0, np.abs(q_wrap))
            neg_w = t0h_n < 0.0
            if np.any(neg_w):
                t0h_n, t0l_n = dd_add(t0h_n, t0l_n, np.where(neg_w, TPI_HI, 0.0), np.where(neg_w, TPI_LO, 0.0))
            pos_w = t0h_n > TPI_HI
            if np.any(pos_w):
                t0h_n, t0l_n = dd_sub(t0h_n, t0l_n, np.where(pos_w, TPI_HI, 0.0), np.where(pos_w, TPI_LO, 0.0))

            abs_pn = np.abs(p_hi_n); pn1_s = abs_pn[0] + abs_pn[1]; pn_hi_s = abs_pn[2:].sum(axis=0)
            p_fl = 8.0 * U * (p1_s + k0pdk * d1 + dk) + 96.0 * U * (p_hi_s + k0pdk * poly_hi_s) + 1e-29 * (np.abs(p0h) + 1.0)
            t_fl = 4.0 * U * (d1 + pn1_s) + 32.0 * U * (t_hi_s + pn_hi_s) + (qw_abs + 2.0) * 1e-29 * (np.abs(p0h_n) + 1.0)
            p1_s, p_hi_s = pn1_s, pn_hi_s

            o_quad_err = (((kc1s * os2_x + kc2s * os_x_all) + dc_rem_o * (np.abs(q1) + os_x_all)) * r1
                          + (kc1s + kc2s + dc_rem_o) * np.abs(q2) * r2) * UP + SUB
            q_p = (ks_ho + k0pdk * sin_rem_poly + o_quad_err + p_fl) * UP + SUB
            q_t = t_fl * UP + SUB

            ow0x = one_p_kc * q1 + q2; ow0y = kc0 * q1 + q2
            owsx = one_p_kc * osx + osy; owsy = kc0 * osx + osy
            ko0 = kc_hi[0] * q1; ko1 = kc_hi[1] * q1
            owsx[0] += ko0; owsy[0] += ko0; owsx[1] += ko1; owsy[1] += ko1
            dk_o0 = kc_hi[0] * osx[0] + kc_hi[2] * q1
            dk_o1 = kc_hi[0] * osx[1] + kc_hi[1] * osx[0] + kc_hi[3] * q1
            dk_o2 = kc_hi[1] * osx[1] + kc_hi[4] * q1
            owsx[2] += dk_o0; owsy[2] += dk_o0; owsx[3] += dk_o1; owsy[3] += dk_o1; owsx[4] += dk_o2; owsy[4] += dk_o2

            ou2x = (-one_p_kc * q2 + q1) * r2; ou2y = (-kc0 * q2 + q1) * r2
            L_o = np.sqrt(ow0x * ow0x + ow0y * ow0y)
            inv_Lo = 1.0 / L_o
            mq1 = ow0x * inv_Lo; mq2 = ow0y * inv_Lo
            nosx = owsx * inv_Lo; nosy = owsy * inv_Lo
            mq_sq = mq1 * mq1 + mq2 * mq2
            so_lo = mq_sq * DN
            os_l1 = os_x_all + abs_osy_s
            f_o_err = (48.0 * U * ((np.abs(one_p_kc) + 1.0) * (1.0 + os_l1) + (kc1s + kc2s) * (1.0 + os_x_all)) * r1
                       + 24.0 * U * (np.abs(one_p_kc) + 1.0) * r2 + SUB) * UP
            mq_l1 = np.abs(mq1) + np.abs(mq2)
            abs_nosx = np.abs(nosx); abs_nosy_s = np.abs(nosy).sum(axis=0)
            s_dot_o = 4.0 * U * mq_l1 * (abs_nosx.sum(axis=0) + abs_nosy_s) + SUB
            sig1_o = (np.abs(mq1 * nosx + mq2 * nosy).sum(axis=0) + s_dot_o) * UP + SUB
            sig2_o = (np.abs(-mq2 * nosx + mq1 * nosy).sum(axis=0) + s_dot_o) * UP + SUB
            denom_o = (so_lo - sig1_o) * DN
            bad_o = alive & ((~np.isfinite(denom_o)) | (~np.isfinite(so_lo)) | (denom_o <= 0.5) | (so_lo <= 0.5)
                             | (mq_sq > 1.01) | (~np.isfinite(L_o)) | (L_o <= 0.0) | (np.abs(p0h_n) > 1e6))
            check(not bool(np.any(bad_o)), f"{label} orbit frame failed at step {step + 1}")

            u2_dot_o = 4.0 * U * mq_l1 * (np.abs(ou2x) + np.abs(ou2y)) + SUB
            d_par_o = (np.abs(mq1 * ou2x + mq2 * ou2y) + np.abs(mq1 + mq2) * q_p + np.abs(mq1) * q_t + mq_l1 * f_o_err + u2_dot_o) * UP + SUB
            d_prp_o = (np.abs(-mq2 * ou2x + mq1 * ou2y) + np.abs(-mq2 + mq1) * q_p + np.abs(mq2) * q_t + mq_l1 * f_o_err + u2_dot_o) * UP + SUB
            alpha_o = (d_par_o / denom_o) * UP + SUB
            r1 = (L_o * r1 + alpha_o) * UP + SUB
            r2 = ((d_prp_o + alpha_o * sig2_o) / so_lo) * UP + SUB
            q1, q2, osx, osy = mq1, mq2, nosx, nosy
            abs_osx, abs_osy_s = abs_nosx, abs_nosy_s
            p0h, p0l, p_hi = p0h_n, p0l_n, p_hi_n
            t0h, t0l, t_hi = t0h_n, t0l_n, t_hi_n
            abs_t = np.abs(t_hi_n)
    finally:
        np.seterr(**prev_err)

    check(bool(np.all(ks_out > 0)), f"{label} all {n} leaves must certify at depth 0")
    print(f"Stage-3 {label}: leaves={n}, sum_ks={int(ks_out.sum()):,}, max_k={max_k_used}, time={time.time() - t_start:.2f}s", file=sys.stderr, flush=True)
    return n, int(ks_out.sum()), max_k_used


def build_graded_p_edges(p_lo, p_hi, pc, min_hw, core_n, ratio=2.0, bins_per_shell=20):
    c_lo = max(p_lo, pc - min_hw)
    c_hi = min(p_hi, pc + min_hw)
    edges_l = []
    cur = c_lo; hw = min_hw
    while cur > p_lo:
        nxt = max(p_lo, pc - hw * ratio)
        n_b = max(3, int(math.ceil(bins_per_shell * (cur - nxt) / (hw * (ratio - 1.0)))))
        edges_l.append(np.linspace(nxt, cur, n_b + 1)[:-1])
        cur = nxt; hw *= ratio
    edges_l.reverse()
    core = np.linspace(c_lo, c_hi, core_n + 1) if c_hi > c_lo else np.array([c_lo])
    edges_r = []
    cur = c_hi; hw = min_hw
    while cur < p_hi:
        nxt = min(p_hi, pc + hw * ratio)
        n_b = max(3, int(math.ceil(bins_per_shell * (nxt - cur) / (hw * (ratio - 1.0)))))
        edges_r.append(np.linspace(cur, nxt, n_b + 1)[1:])
        cur = nxt; hw *= ratio
    all_e = np.concatenate(edges_l + [core] + edges_r)
    all_e[0] = p_lo; all_e[-1] = p_hi
    check(bool(np.all(all_e[1:] > all_e[:-1])), "graded_p_edges strict increase")
    return all_e


def build_one_sided_edges(p_lo, p_hi, anchor, d0, ratio=2.0, bins_per_shell=20):
    edges = []
    if anchor == p_hi:
        cur = p_hi; dist = d0
        while cur > p_lo:
            nxt = max(p_lo, p_hi - (dist * ratio - d0))
            n_b = max(3, int(math.ceil(bins_per_shell * (cur - nxt) / (dist * (ratio - 1.0)))))
            edges.append(np.linspace(nxt, cur, n_b + 1)[:-1])
            cur = nxt; dist *= ratio
        edges.reverse()
        all_e = np.concatenate(edges + [np.array([p_hi])])
    else:
        cur = p_lo; dist = d0
        edges.append(np.array([p_lo]))
        while cur < p_hi:
            nxt = min(p_hi, p_lo + (dist * ratio - d0))
            n_b = max(3, int(math.ceil(bins_per_shell * (nxt - cur) / (dist * (ratio - 1.0)))))
            edges.append(np.linspace(cur, nxt, n_b + 1)[1:])
            cur = nxt; dist *= ratio
        all_e = np.concatenate(edges)
    all_e[0] = p_lo; all_e[-1] = p_hi
    check(bool(np.all(all_e[1:] > all_e[:-1])), "one_sided_edges strict increase")
    return all_e


def build_partition(upper_str="0.971641"):
    lower_str = "0.9716"
    target_lo = Fraction(upper_str)
    target_hi = Fraction(63, 64)

    k_start = float(np.nextafter(float(target_lo), -np.inf))
    k_41 = float(np.nextafter(float(Fraction("0.971641")), -np.inf))
    k_42 = float(np.nextafter(float(Fraction("0.971642")), -np.inf))
    k_end = float(target_hi)
    check(Fraction(k_start) <= target_lo, "k_start <= target_lo")
    check(Fraction(k_end) == target_hi, "k_end == 63/64")

    k_ref = 0.971650
    pt_min_rat = -Fraction(C_SHEAR_NUM, C_SHEAR_DEN) * (Fraction(k_end) - Fraction(k_ref))
    pt_min = float(np.nextafter(float(pt_min_rat), -np.inf))
    pt_max_rat = PI_HI_RAT - Fraction(C_SHEAR_NUM, C_SHEAR_DEN) * (Fraction(k_start) - Fraction(k_ref))
    pt_max = float(np.nextafter(float(pt_max_rat), np.inf))
    check(Fraction(pt_min) <= pt_min_rat, "pt_min covers p=0")
    check(Fraction(pt_max) >= pt_max_rat, "pt_max covers p=pi")

    pt_g_lo = 2.544
    pt_g_hi = 2.547
    pt_c = 2.545188762387113
    core_lo = pt_c - 2e-5
    core_hi = pt_c + 2e-5
    k_mid = 0.9722
    k_inner = 0.971695
    k_drift = 0.971850
    k_50 = 0.971650
    u_lo, u_hi = pt_c - 1.5e-10, pt_c + 1.5e-10
    s0_lo, s0_hi = pt_c - 4.0e-10, pt_c + 4.0e-10
    s1_lo, s1_hi = pt_c - 2.5e-9,  pt_c + 2.5e-9
    s2_lo, s2_hi = pt_c - 3.5e-8,  pt_c + 3.5e-8
    s3_lo, s3_hi = pt_c - 1.0e-6,  pt_c + 5.0e-7
    check(pt_min < pt_g_lo < core_lo < s3_lo < s2_lo < s1_lo < s0_lo < u_lo < pt_c < u_hi < s0_hi < s1_hi < s2_hi < s3_hi < core_hi < pt_g_hi < pt_max, "pt order")
    check(k_start <= k_41 < k_42 < k_50 < k_inner < k_drift < k_mid < k_end, "K order")

    # Stage 2A: K >= k_mid
    hi_splits = [
        (k_mid,  0.9725, 3, 5e-8, 24, 14),
        (0.9725, 0.9730, 2, 2e-7, 20, 12),
        (0.9730, 0.9740, 2, 1e-6, 16, 12),
        (0.9740, 0.9760, 1, 5e-6, 16, 10),
        (0.9760, 0.9800, 1, 3e-5, 16, 10),
        (0.9800, k_end,  1, 1e-4, 32, 10),
    ]
    h_kl, h_kh, h_pl, h_ph = [], [], [], []
    for ka, kb, nk, mhw, cn, bps in hi_splits:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(pt_g_lo, pt_g_hi, pt_c + 1e-7, mhw, cn, ratio=3.0, bins_per_shell=bps)
        m = len(pe) - 1
        h_kl.append(np.repeat(ke[:-1], m)); h_kh.append(np.repeat(ke[1:], m))
        h_pl.append(np.tile(pe[:-1], nk)); h_ph.append(np.tile(pe[1:], nk))
    h_kl, h_kh, h_pl, h_ph = np.concatenate(h_kl), np.concatenate(h_kh), np.concatenate(h_pl), np.concatenate(h_ph)

    # Stage 2B: Shoulders [k_start, k_mid] x ([pt_g_lo, core_lo] U [core_hi, pt_g_hi])
    pe_l = build_one_sided_edges(pt_g_lo, core_lo, core_lo, 2e-5, ratio=3.0, bins_per_shell=14)
    pe_r = build_one_sided_edges(core_hi, pt_g_hi, core_hi, 2e-5, ratio=3.0, bins_per_shell=14)
    sh_kl, sh_kh, sh_pl, sh_ph = [], [], [], []
    for ka, kb in [(k_start, 0.9718), (0.9718, k_mid)]:
        for pe in (pe_l, pe_r):
            m = len(pe) - 1
            sh_kl.append(np.full(m, ka)); sh_kh.append(np.full(m, kb))
            sh_pl.append(pe[:-1]); sh_ph.append(pe[1:])
    sh_kl, sh_kh, sh_pl, sh_ph = np.concatenate(sh_kl), np.concatenate(sh_kh), np.concatenate(sh_pl), np.concatenate(sh_ph)

    # Stage 3 groups on [k_42, k_mid] x [core_lo, core_hi] (exact root geometry A, B, C)
    a_kl, a_kh, a_pl, a_ph = [], [], [], []
    b_kl, b_kh, b_pl, b_ph = [], [], [], []
    c_kl, c_kh, c_pl, c_ph = [], [], [], []

    def add_to(dest, kl_a, kh_a, pl_a, ph_a):
        dest[0].append(kl_a); dest[1].append(kh_a); dest[2].append(pl_a); dest[3].append(ph_a)

    dst_a, dst_b, dst_c = (a_kl, a_kh, a_pl, a_ph), (b_kl, b_kh, b_pl, b_ph), (c_kl, c_kh, c_pl, c_ph)

    pe_4l = build_one_sided_edges(core_lo, s3_lo, s3_lo, 1.0e-6, ratio=2.6, bins_per_shell=8)
    pe_4r = build_one_sided_edges(s3_hi, core_hi, s3_hi, 5.0e-7, ratio=2.6, bins_per_shell=8)
    ke_4 = np.concatenate([np.linspace(k_42, k_drift, 3)[:-1], np.linspace(k_drift, k_mid, 3)])
    ke_4[0], ke_4[-1] = k_42, k_mid
    for pe in (pe_4l, pe_4r):
        m = len(pe) - 1; nk = len(ke_4) - 1
        add_to(dst_a, np.repeat(ke_4[:-1], m), np.repeat(ke_4[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    drift_bands = [
        (k_drift,  0.971920, 2, -5.0e-9,  3.0e-8, 6, 4),
        (0.971920, 0.972040, 2, +2.0e-8,  3.5e-8, 6, 4),
        (0.972040, 0.972140, 1, -1.0e-8,  4.0e-8, 6, 4),
        (0.972140, k_mid,    1, -9.0e-8,  7.0e-8, 6, 4),
    ]
    for ka, kb, nk, poff, mhw, cn, bps in drift_bands:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s3_lo, s3_hi, pt_c + poff, mhw, cn, ratio=2.8, bins_per_shell=bps)
        m = len(pe) - 1
        add_to(dst_a, np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    pe_3l = build_one_sided_edges(s3_lo, s2_lo, s2_lo, 3.5e-8, ratio=2.5, bins_per_shell=8)
    pe_3r = build_one_sided_edges(s2_hi, s3_hi, s2_hi, 3.5e-8, ratio=2.5, bins_per_shell=8)
    ke_3 = np.concatenate([np.linspace(k_42, k_inner, 4)[:-1], np.linspace(k_inner, k_drift, 3)])
    ke_3[0], ke_3[-1] = k_42, k_drift
    for pe in (pe_3l, pe_3r):
        m = len(pe) - 1; nk = len(ke_3) - 1
        add_to(dst_a, np.repeat(ke_3[:-1], m), np.repeat(ke_3[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    upper_in = [
        (k_inner,  0.971715, 2, -5.0e-10, 1.2e-9, 6, 5),
        (0.971715, 0.971745, 2, -1.5e-9,  1.8e-9, 6, 5),
        (0.971745, 0.971795, 2, +2.0e-9,  2.5e-9, 6, 5),
        (0.971795, k_drift,  2, -6.0e-9,  8.0e-9, 6, 5),
    ]
    for ka, kb, nk, poff, mhw, cn, bps in upper_in:
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s2_lo, s2_hi, pt_c + poff, mhw, cn, ratio=2.6, bins_per_shell=bps)
        m = len(pe) - 1
        add_to(dst_a, np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    for ka, kb, nk, bps in reversed([(k_42, 0.971665, 4, 8), (0.971665, k_inner, 3, 6)]):
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe_2l = build_one_sided_edges(s2_lo, s1_lo, s1_lo, 2.5e-9, ratio=2.5, bins_per_shell=bps)
        pe_2r = build_one_sided_edges(s1_hi, s2_hi, s1_hi, 2.5e-9, ratio=2.5, bins_per_shell=bps)
        for pe in (pe_2l, pe_2r):
            m = len(pe) - 1
            add_to(dst_b, np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    for ka, kb, nk, bps in reversed([(k_42, 0.971660, 4, 8), (0.971660, 0.971675, 2, 6), (0.971675, k_inner, 2, 5)]):
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe_1l = build_one_sided_edges(s1_lo, s0_lo, s0_lo, 4.0e-10, ratio=2.4, bins_per_shell=bps)
        pe_1r = build_one_sided_edges(s0_hi, s1_hi, s0_hi, 4.0e-10, ratio=2.4, bins_per_shell=bps)
        for pe in (pe_1l, pe_1r):
            m = len(pe) - 1
            add_to(dst_b, np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    ult_50 = [
        (k_50,      0.9716550, 3, +3.0e-11, 5.0e-11, 5, 4),
        (0.9716550, 0.9716630, 3, +1.0e-11, 6.5e-11, 5, 4),
        (0.9716630, 0.9716750, 2, -1.3e-10, 1.1e-10, 4, 4),
        (0.9716750, k_inner,   2, +6.0e-11, 1.4e-10, 4, 4),
    ]
    for ka, kb, nk, poff, mhw, cn, bps in reversed(ult_50):
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(s0_lo, s0_hi, pt_c + poff, mhw, cn, ratio=2.4, bins_per_shell=bps)
        m = len(pe) - 1
        add_to(dst_b, np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    ke_fl = np.linspace(k_42, k_50, 5); ke_fl[0], ke_fl[-1] = k_42, k_50
    pe_fl_l = build_one_sided_edges(s0_lo, u_lo, u_lo, 1.5e-10, ratio=2.3, bins_per_shell=7)
    pe_fl_r = build_one_sided_edges(u_hi, s0_hi, u_hi, 1.5e-10, ratio=2.3, bins_per_shell=8)
    for pe in (pe_fl_l, pe_fl_r):
        m = len(pe) - 1; nk = len(ke_fl) - 1
        add_to(dst_b, np.repeat(ke_fl[:-1], m), np.repeat(ke_fl[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    ult_c = [
        (k_42,      0.9716435, 2, +2.80e-11, 2.0e-11, 14, 7),
        (0.9716435, 0.9716455, 2, +2.00e-11, 2.5e-11, 10, 6),
        (0.9716455, 0.9716475, 1, +8.00e-12, 3.0e-11,  9, 5),
        (0.9716475, k_50,      1,  0.00e+00, 3.5e-11,  8, 5),
    ]
    for ka, kb, nk, poff, mhw, cn, bps in reversed(ult_c):
        ke = np.linspace(ka, kb, nk + 1); ke[0], ke[-1] = ka, kb
        pe = build_graded_p_edges(u_lo, u_hi, pt_c + poff, mhw, cn, ratio=2.2, bins_per_shell=bps)
        m = len(pe) - 1
        add_to(dst_c, np.repeat(ke[:-1], m), np.repeat(ke[1:], m), np.tile(pe[:-1], nk), np.tile(pe[1:], nk))

    s3_groups = [
        (np.concatenate(a_kl), np.concatenate(a_kh), np.concatenate(a_pl), np.concatenate(a_ph)),
        (np.concatenate(b_kl), np.concatenate(b_kh), np.concatenate(b_pl), np.concatenate(b_ph)),
        (np.concatenate(c_kl), np.concatenate(c_kh), np.concatenate(c_pl), np.concatenate(c_ph)),
    ]

    # New Stage-3 slab S1b: [k_41, k_42] x [core_lo, core_hi]
    fl_1b = (np.array([k_41, k_41]), np.array([k_42, k_42]), np.array([core_lo, u_hi]), np.array([u_lo, core_hi]))
    ke_1b = np.linspace(k_41, k_42, 5); ke_1b[0], ke_1b[-1] = k_41, k_42
    pe_1b = build_graded_p_edges(u_lo, u_hi, pt_c + 2.80e-11, 1.2e-11, 14, ratio=2.2, bins_per_shell=6)
    m_1b = len(pe_1b) - 1
    ne_1b = (np.repeat(ke_1b[:-1], m_1b), np.repeat(ke_1b[1:], m_1b), np.tile(pe_1b[:-1], 4), np.tile(pe_1b[1:], 4))
    s3_groups.extend([fl_1b, ne_1b])

    area_s1 = (Fraction(k_end) - Fraction(k_start)) * ((Fraction(pt_g_lo) - Fraction(pt_min)) + (Fraction(pt_max) - Fraction(pt_g_hi)))
    area_s2 = exact_rect_area(h_kl, h_kh, h_pl, h_ph) + exact_rect_area(sh_kl, sh_kh, sh_pl, sh_ph)
    area_s3 = sum((exact_rect_area(*g) for g in s3_groups), Fraction(0))
    area_full = (Fraction(k_end) - Fraction(k_start)) * (Fraction(pt_max) - Fraction(pt_min))
    check(area_s1 + area_s2 + area_s3 == area_full, "exact total area conservation")

    return (lower_str, upper_str, k_start, k_end, k_ref, pt_min, pt_g_lo, pt_g_hi, pt_max,
            (h_kl, h_kh, h_pl, h_ph), (sh_kl, sh_kh, sh_pl, sh_ph), s3_groups, area_s3)


# Exact BFS split-tree bytecode for Stage-3 groups (untrusted; verified at runtime)
TREE_NODE_COUNTS = (4615, 5508, 1502, 1620, 766)
TREE_N_LEAVES = 9942
TREE_N_BUCKETS = 10
TREE_OPS_B85 = (
    "c-pO3!EW3(5M@OaFa)9Mp}iM98S0__03+&0BtOxw5Z0GqQ#8LI_@vGP-VcaT6Y!-60{aU-8ft(n(2KDqG<`Fq)>?b*#7StZM"
    "3KYcn;G)W*qD|wBaJG3jh|h0_v$hX%Uo`n9`6Q&q-!vuQu)}?IW$P>NP|^T;n?B^M5m&mp-OjXDJPK+{6?qUJ3Kq>cDfUug)"
    "y6@^!ZmjW|i)svxiCXxJAMc0i~h0W>0Hplvgda*~L5y8TB<_^d;q+3q$!((@YQ~(-bYu&xo>)=!$?GuLb2{@wf4wnHQ!w?=$"
    "1<F$AkdCA!Ql23`fL3XZovZL7A5P}j_P9(d_W=N+p+&o<gj?NF+pyNta8UeyW94Ueb*=ofg5mz93Z0C~+Ct{76s(J>rVq~;1"
    "&GzU)m!4|6MmfyA&F`u;g^}q(JkB->}{CSPdYK(DG5m?ape*xEdRq;odYyryx1LifO3)2GD4|WZUL{^vH9g3cFR~vC7T8Zx("
    "-tySNv+d?X6bq#cMemHw>qfQU<1$LAz(4V8T^8oq&80|9MxcG`amSv0ExvPpYlZiZ=mL%~!BDtb*I(XK4zV@k@a$9Jp&Z^hd"
    "J41Wi|HnxY_&K3V-khB<SBP~^92nDScpI_25xdUH<4ZB-s$kp6FjBNLi23$)Cn0rP~&j`*5b&S>iN!WZcB4>8?TgJW2`z=dF"
    "m|&2a6N9v6$&g!BdO3W4qG0v%qP32ENK%+n?~6C}D<^3tV|exc^`x%G#-IIKY8RoXAi|17z1jc&wv_<{%i1$*-dvu*~%dDCS"
    "T6<lRv<<*H2$o2)w@5;Ppqt0fWrEDzx%P>xd7hFPOO#EX(%_pZ%u3-!J4DD3zy#&Vn7$pD&@!-^^9TfK2OcyU9y0d5HfgnJK"
    "Q6}NCK9Q<AZ4tV5i>9zQUcbVAR^{l3!oeSGHRUw>jO}!VS^>X=_5-7dxOL}3<dtPjLzl-ECnvnXqJ<p>6XLT+6(mf`yZ}j2q"
    "j842sh}Qf-#hO2CSq0rhUmx@xGC={Bp-rS&F{7nX9*41xuW~P8EY4_n5b>_RKV-cPtMnJSmxKNC%YF2K5F^L&rDV#L5(<K8k"
    "3Z_wF_tN!ljNdKk(?CjN5XXZpKLj*4a?q|uib<_i_cj%X45TWe=dTUgr8`K>i8N}g*Mx0N7Gjvvyp^{I9&)q_S2gb51;qD_v"
    "kR4G>z+OC)QW>G%azWBNO(xA7EbW#5uJh6+-oc6SVr8;p1nYh)-V7RZ`owrzqk;d{W>_hRZRWQ-(1Vhk097$R|=fBNyZ%nQC"
    "Q-N@1*=-sPIO=AcWhnp=!DTf#?m-DDCnNl+kG{BoKm4qb*pRLY%5px)IyB$*J4GTBox&NPeUlZ>PFwaSr7jFTy8K^ZkMp^9S"
    "NLu6D}c2_jVDqfJuR+Y@t^axa%mK*gF#W|H#otiC7{3m4mS3)L!|7!~M<tu4F{`Tq{{d^6DueX!m|A4kFG?O_Ly;`ZVR7OPX"
    "aI#57g4k0Xj5b7cv053wt5mq8dOg!_lMqV*lSg-%m)}lJCffO@XqxHUsa^Nm|L=rN2m"
)
TREE_BID_B85 = (
    "c-qxji<Ye*2u(}t{QnQ%j*0?;ubNqNam}1mB;~Q8+P43lOie>`TVqO^Zrpxit5`DcTNv21fvwytFS2xtxE}}jA@pt(ZX@l9j"
    "+@|mw`@`(i>c3{u*LE3`4|%#Ft$S?1L&<D8#CgD)MY?_8w_MI$W*Wu6aN`o?hos2Y=JR$)26J^s3`3?ijj~m@5`t)de%Q3y7"
    "+w5MmyC6o3oobnH7yqmsM-|eN5l2B&Vu{TO-H<BU3)^vj+Zis>7sQ{krKiYl<<0Fl_05$<A<E1BOQ$NOm`DxJ-j<AQy>RwR^"
    "RMTB&j@5ygy&A;(-3Pb*vl5VcNbkg}q-0&hBZ0Kd#3GZI@H;tteL%sjn@GczJJu1Q-FzdRU%k5J(4d&vF<87Y&Bj0n(3s5Jn"
    "d2G`!-G32yiN}<{mZHsXFTLK+p#7t1JbTh$iABBR7Tpc>HFT#~T`i#W86L~XhwOfz){UJ2D_*{vToVMjOZ}FD%O{{PwCv)D}"
    "$zF*HdVLt6=wcbz^!nfJpd&d{cZNQ<5}tKr))6ABoP6oj)q|wClJ}l5`b@M}#;QSIq=f79{0{hhT~?ft0=r+QqFDTBR+Ju%m"
    "s}7+j|9*?V{iXZ^-`0n*w~`MaDzoY{#B|fDsX(r`6<)V7T5P$k9;wiFKv|026Y(_8)l5xKL3<CS>ioLkQzb27k&1xiCnPS4i"
    "^UiB!UX^=#LR0YH2~WJu_C36~vBFJ31ZrKP-57=gBa2n<HwqB(b*Sb;bY7^j+KC%oXl)oe%C3)<#+SUEnOampggzI$J_=Qg2"
    "op&#8rjEr?X1Q$tgpm08l-l}SA1VhmFjuY}FG-;U=aMW%m5r$>A9I6zc>97Oqdk*+^L6ZJKImZZfl_T~Vvtjh5PfWdQ^4{=m"
    "K+|e$zP&!`E2g60&LfQ8kW%N9+jGh2;GKP7rv4CnMj`Qymf&dL#(3}Vt62^m5f(xhLq51$V#r|E@0T1b^f43buMb}_K<s5mC"
    "QWlaYH(a^nbk~a{tstm=+a-k9&PE))WrB8W;wU{)fR=dA1$sUW3Rg1ZYbGz%W8vVUe#YpUD(5<a2PAy152Cv()S+Wyh@dEoN"
    "{bu%lr~DO&5R4G&$d!9KPu|qpwEjmEB)1*{{-nLK-T}=9SKUiN7g^z<*#!6SI6YbUjMyy{K6f+a^d&;<Ws=(H+%9a4L)qAH>"
    "sl!b?J3R^E1n{H{P-SP1&>5pN?ntJ4+qoFQNDg5iRE_Z!N`_Q|c?L&O>}BBb+?{(cVNt0YtvKcsqzKA@fqi$_e?iI{rcD)e)"
    "f$7Gqd4g*Xqu=~{xzAKuh7{R848uE+"
)


def unpack_tree_ops(ops_b85, total_nodes):
    raw = np.frombuffer(zlib.decompress(base64.b85decode(ops_b85.encode("ascii"))), dtype=np.uint8)
    ops = np.empty(len(raw) * 4, dtype=np.uint8)
    ops[0::4] = raw & 3
    ops[1::4] = (raw >> 2) & 3
    ops[2::4] = (raw >> 4) & 3
    ops[3::4] = (raw >> 6) & 3
    check(len(ops) >= total_nodes, "unpacked tree ops length")
    return ops[:total_nodes]


def decode_bfs_tree(kl_in, kh_in, pl_in, ph_in, ops_flat):
    """Decode untrusted BFS split bytecode; verify every split strictly bisects in binary64."""
    cur_kl, cur_kh, cur_pl, cur_ph = kl_in, kh_in, pl_in, ph_in
    lkl, lkh, lpl, lph = [], [], [], []
    pos = 0
    while len(cur_kl) > 0:
        n = len(cur_kl)
        ops = ops_flat[pos:pos + n]; pos += n
        check(len(ops) == n, "tree ops level length")
        is_leaf = (ops == 0)
        if np.any(is_leaf):
            lkl.append(cur_kl[is_leaf]); lkh.append(cur_kh[is_leaf])
            lpl.append(cur_pl[is_leaf]); lph.append(cur_ph[is_leaf])
        nkl, nkh, npl, nph = [], [], [], []
        for i in np.where(~is_leaf)[0]:
            op = int(ops[i])
            a, b, c_p, d_p = cur_kl[i], cur_kh[i], cur_pl[i], cur_ph[i]
            if op == 1:
                km = 0.5 * (a + b)
                check(a < km < b, "tree decode K bisection")
                nkl.extend([a, km]); nkh.extend([km, b]); npl.extend([c_p, c_p]); nph.extend([d_p, d_p])
            elif op == 2:
                pm = 0.5 * (c_p + d_p)
                check(c_p < pm < d_p, "tree decode p bisection")
                nkl.extend([a, a]); nkh.extend([b, b]); npl.extend([c_p, pm]); nph.extend([pm, d_p])
            elif op == 3:
                km = 0.5 * (a + b); pm = 0.5 * (c_p + d_p)
                check(a < km < b and c_p < pm < d_p, "tree decode 2x2 bisection")
                nkl.extend([a, km, a, km]); nkh.extend([km, b, km, b])
                npl.extend([c_p, c_p, pm, pm]); nph.extend([pm, pm, d_p, d_p])
            else:
                check(False, f"invalid tree op {op}")
        cur_kl = np.array(nkl, dtype=np.float64); cur_kh = np.array(nkh, dtype=np.float64)
        cur_pl = np.array(npl, dtype=np.float64); cur_ph = np.array(nph, dtype=np.float64)
    check(pos == len(ops_flat), "all tree ops consumed")
    return np.concatenate(lkl), np.concatenate(lkh), np.concatenate(lpl), np.concatenate(lph)


def main():
    t_all = time.time()
    verify_startup()
    (lower_str, upper_str, k_start, k_end, k_ref, pt_min, pt_g_lo, pt_g_hi, pt_max,
     s2_hi, s2_sh, s3_groups, area_s3) = build_partition("0.971641")

    ops_all = unpack_tree_ops(TREE_OPS_B85, sum(TREE_NODE_COUNTS))
    check(len(s3_groups) == len(TREE_NODE_COUNTS), "Stage-3 group count")
    pos = 0
    dec_kl, dec_kh, dec_pl, dec_ph = [], [], [], []
    for grp, n_nodes in zip(s3_groups, TREE_NODE_COUNTS):
        la, lb, lc, ld = decode_bfs_tree(*grp, ops_all[pos:pos + n_nodes])
        dec_kl.append(la); dec_kh.append(lb); dec_pl.append(lc); dec_ph.append(ld)
        pos += n_nodes
    lkl = np.concatenate(dec_kl); lkh = np.concatenate(dec_kh)
    lpl = np.concatenate(dec_pl); lph = np.concatenate(dec_ph)
    check(len(lkl) == TREE_N_LEAVES, "decoded Stage-3 leaf count")
    check(exact_rect_area(lkl, lkh, lpl, lph) == area_s3, "exact Stage-3 leaf area conservation")

    # Exact endpoint-sweep tiling check over ALL Stage-1, Stage-2, and decoded Stage-3 rectangles
    all_rects = [(k_start, k_end, pt_min, pt_g_lo), (k_start, k_end, pt_g_hi, pt_max)]
    all_rects.extend(zip(s2_hi[0].tolist(), s2_hi[1].tolist(), s2_hi[2].tolist(), s2_hi[3].tolist()))
    all_rects.extend(zip(s2_sh[0].tolist(), s2_sh[1].tolist(), s2_sh[2].tolist(), s2_sh[3].tolist()))
    all_rects.extend(zip(lkl.tolist(), lkh.tolist(), lpl.tolist(), lph.tolist()))
    n_slabs = verify_exact_tiling(all_rects, k_start, k_end, pt_min, pt_max)

    bid = np.frombuffer(zlib.decompress(base64.b85decode(TREE_BID_B85.encode("ascii"))), dtype=np.uint8)
    check(len(bid) == TREE_N_LEAVES and int(bid.max()) < TREE_N_BUCKETS, "bucket map valid")
    print(f"Startup & exact tiling verified (200-bit trig bits={TRIG_CERT_BITS}, {n_slabs} K slabs, {TREE_N_LEAVES} S3 leaves in {TREE_N_BUCKETS} buckets) in {time.time() - t_all:.2f}s", file=sys.stderr, flush=True)

    total = 0
    total += certify_tm1_region(k_start, k_end, pt_min, pt_g_lo, k_ref, init_k=4, init_p=1024, max_iter=500)
    total += certify_tm1_region(k_start, k_end, pt_g_hi, pt_max, k_ref, init_k=4, init_p=512, max_iter=500)
    total += certify_f64_tm2_bfs(*s2_hi, k_ref, max_iter=2500, label="TM2-hiK")
    total += certify_f64_tm2_bfs(*s2_sh, k_ref, max_iter=2500, label="TM2-shoulders")

    seen = 0; total_s3_steps = 0; s3_max_k = 0
    # Group adjacent runtime classes. Every original bucket must still be
    # nonempty. The disjoint union is taken before the propagation kernel,
    # whose arithmetic, guards and per-leaf retirement rules are unchanged.
    for i in range(TREE_N_BUCKETS):
        check(bool(np.any(bid == i)), f"non-empty bucket {i}")
    check(TREE_N_BUCKETS == 10, 'expected ten classes')
    for b, (lo, hi) in enumerate(((0, 6), (6, TREE_N_BUCKETS))):
        mask = (bid >= lo) & (bid < hi)
        cnt = int(np.count_nonzero(mask))
        check(cnt > 0, f"non-empty bucket {b}")
        seen += cnt
        nb, b_steps, b_max_k = certify_stage3_bucket(
            lkl[mask], lkh[mask], lpl[mask], lph[mask], k_ref,
            max_iter=115000, sc_stride=24, sc_min_step=0, scalar_thresh=6, label=f"S3-group{b}",
        )
        check(nb == cnt, f"bucket {b} depth-0 certification")
        total += nb; total_s3_steps += b_steps
        if b_max_k > s3_max_k:
            s3_max_k = b_max_k
    check(seen == TREE_N_LEAVES, "all decoded Stage-3 leaves certified")

    print(f"TOTAL CERTIFIED over [{upper_str}, 63/64]: boxes={total}, s3_steps={total_s3_steps:,}, s3_max_k={s3_max_k}, elapsed={time.time() - t_all:.2f}s", file=sys.stderr, flush=True)
    print(json.dumps({"interval": [lower_str, upper_str]}))


if __name__ == "__main__":
    main()
