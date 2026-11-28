#!/usr/bin/env python3
"""
================================================================================
RATIO-FORM (T^l + R^l) COMPUTATIONAL VERIFICATION & VECTOR FIGURE SUITE (PAPER 1)
Target: Journal of Mathematical Biology (Springer)
Generates:
  - scratch/jmb_ratio_results.json (all verified equilibria, folds, Hopf loci,
    universal l1(k), tau_fib, tau_coex, outcome maps, LHS-PRCC N=500, 4-model bench)
  - Fig2.pdf .. Fig7.pdf + scratch/Fig2_preview.png .. Fig7_preview.png
================================================================================
"""

import base64
import cmath
import json
import math
import pathlib
import random
import sys
import time

import matplotlib
if ("ipykernel" not in sys.modules) and ("google.colab" not in sys.modules):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import t as student_t

REPO_DIR = pathlib.Path(__file__).resolve().parent if "__file__" in globals() else pathlib.Path(".")
FIGS_DIR = REPO_DIR / "figures"
DATA_DIR = REPO_DIR / "data"
OUT_JSON = DATA_DIR / "jmb_ratio_results.json"

P_NOM = {
    "mu_t": 0.1510,
    "K": 5900.0,
    "s": 0.3050,
    "l": 1.2910,
    "eps": 1.0e-12,
    "delta_I": 0.2700,
    "delta_C": 0.2700,
    "delta_R": 0.2700,
    "mu_i": 0.0050,
    "alpha_i": 2.019e-7,
    "d_i": 0.0200,
    "theta_I": 2.0e-5,
    "mu_r": 0.3200,
    "alpha_r": 3.0e-7,
    "d_r": 0.0200,
    "K_R": 25000.0,
    "beta": 2.0e-5,
    "rho": 6.0e-4,
    "omega": 3.0e-5,
    "d_c": 0.0293,
    "theta": 3.0e-4,
    "tau": 2.50,
    "k_erlang": 2,
    "d_a": 0.0000,
}

LHS_SPECS = [
    ("delta_C", 0.220, 0.340),
    ("rho", 4.5e-4, 7.5e-4),
    ("mu_r", 0.250, 0.400),
    ("mu_t", 0.120, 0.180),
    ("s", 0.230, 0.380),
    ("tau", 0.50, 5.00),
    ("K_R", 16500.0, 35000.0),
    ("theta", 2.2e-4, 3.8e-4),
    ("d_a", 0.000, 0.030),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def phi_I(T, I, p=P_NOM):
    l, eps = p["l"], p["eps"]
    Tl, Il = max(0.0, T) ** l, max(0.0, I) ** l
    return p["delta_I"] * Il / (p["s"] * Tl + Il + eps)


def phi_CAR(T, C, p=P_NOM):
    l, eps = p["l"], p["eps"]
    Tl, Cl = max(0.0, T) ** l, max(0.0, C) ** l
    return p["delta_C"] * Cl / (p["s"] * Tl + Cl + eps)


def s_I_fn(T, I, p=P_NOM, legacy=False):
    l, eps = p["l"], p["eps"]
    Il = max(0.0, I) ** l
    T_term = max(0.0, T) if legacy else (max(0.0, T) ** l)
    u = p["delta_I"] * Il / (T_term + Il + eps)
    return (u * u) / (u * u + p["alpha_i"])


def s_R_fn(T, R, p=P_NOM, legacy=False):
    l, eps = p["l"], p["eps"]
    Rl = max(0.0, R) ** l
    T_term = max(0.0, T) if legacy else (max(0.0, T) ** l)
    u = p["delta_R"] * Rl / (T_term + Rl + eps)
    return (u * u) / (u * u + p["alpha_r"])


def rhs_erlang(t, z, p=P_NOM, tau=None, k=None, d_a=None, legacy=False):
    tau_v = p["tau"] if tau is None else tau
    k_v = p["k_erlang"] if k is None else k
    da_v = p["d_a"] if d_a is None else d_a
    l, eps = p["l"], p["eps"]
    T = max(0.0, z[0])
    I = max(0.0, z[1])
    R = max(0.0, z[2])
    invKR = 0.0 if math.isinf(p["K_R"]) else (p["mu_r"] / p["K_R"])

    if tau_v <= 0.0 or k_v == 0:
        C = max(0.0, z[3] if len(z) == 4 else z[3 + k_v])
    else:
        C = max(0.0, z[3 + k_v])

    Tl = T ** l
    Il = I ** l
    Cl = C ** l
    Rl = R ** l
    T_st = T if legacy else Tl

    pI = p["delta_I"] * Il / (p["s"] * Tl + Il + eps)
    pC = p["delta_C"] * Cl / (p["s"] * Tl + Cl + eps)
    uI = p["delta_I"] * Il / (T_st + Il + eps)
    uR = p["delta_R"] * Rl / (T_st + Rl + eps)
    sI = (uI * uI) / (uI * uI + p["alpha_i"])
    sR = (uR * uR) / (uR * uR + p["alpha_r"])

    dT = p["mu_t"] * T * (1.0 - (T + I + R) / p["K"]) - (pI + pC) * T
    dI = p["mu_i"] * sI * I - p["theta_I"] * I * I + p["beta"] * I * R - p["rho"] * I * C - p["d_i"] * I
    dR = p["mu_r"] * sR * R - invKR * R * R - p["beta"] * I * R - p["rho"] * C * R - p["d_r"] * R
    rec = p["rho"] * (I + R) * C

    if tau_v <= 0.0 or k_v == 0:
        dC = rec - p["omega"] * T * C - p["d_c"] * C - p["theta"] * C * C
        if len(z) == 4:
            return [dT, dI, dR, dC]
        return [dT, dI, dR] + [0.0] * k_v + [dC]

    r_tau = k_v / tau_v
    loss = r_tau + da_v
    dA = [0.0] * k_v
    dA[0] = rec - loss * max(0.0, z[3])
    for j in range(1, k_v):
        dA[j] = r_tau * max(0.0, z[3 + j - 1]) - loss * max(0.0, z[3 + j])
    dC = r_tau * max(0.0, z[3 + k_v - 1]) - p["omega"] * T * C - p["d_c"] * C - p["theta"] * C * C
    return [dT, dI, dR] + dA + [dC]


def integrate_sys(z0_4, t_end, p=P_NOM, tau=2.5, k=2, d_a=0.0, method="LSODA", rtol=1e-10, atol=1e-14, t_eval=None, legacy=False):
    T0, I0, R0, C0 = z0_4
    if tau <= 0.0 or k == 0:
        y0 = [T0, I0, R0, C0]
        c_idx = 3
    else:
        y0 = [T0, I0, R0] + [0.0] * k + [C0]
        c_idx = 3 + k

    sol = solve_ivp(
        lambda t, y: rhs_erlang(t, y, p=p, tau=tau, k=k, d_a=d_a, legacy=legacy),
        (0.0, t_end),
        y0,
        method=method,
        rtol=rtol,
        atol=atol,
        t_eval=t_eval,
        dense_output=True,
    )
    return sol, c_idx


def classify_and_metrics(z0_4=(3200.0, 0.0, 300.0, 500.0), p=P_NOM, tau=0.0, k=2, d_a=0.0, t_end=2500.0, method="LSODA", rtol=1e-10, atol=1e-14, legacy=False):
    sol, c_idx = integrate_sys(z0_4, t_end, p=p, tau=tau, k=k, d_a=d_a, method=method, rtol=rtol, atol=atol, legacy=legacy)
    T_arr = sol.y[0]
    C_arr = sol.y[c_idx]
    R_arr = sol.y[2]
    t_arr = sol.t

    T_end = float(T_arr[-1])
    C_end = float(C_arr[-1])
    if T_end < 1e-6:
        outcome = "cure"
    elif T_end > p["K"] / 2.0 and C_end < 1.0:
        outcome = "escape"
    else:
        outcome = "persistence"

    # t_clear: first crossing T <= 1.0 with dense root finding
    t_clear = None
    below = np.where(T_arr <= 1.0)[0]
    if len(below) > 0:
        idx = int(below[0])
        if idx == 0:
            t_clear = float(t_arr[0])
        else:
            ta, tb = float(t_arr[idx - 1]), float(t_arr[idx])
            try:
                t_clear = float(brentq(lambda tt: float(sol.sol(tt)[0]) - 1.0, ta, tb, xtol=1e-9))
            except Exception:
                t_clear = float(tb)

    # early minimum of C: local minimum on [0, 30] d
    early_mask = t_arr <= 30.0
    t_early = np.linspace(0.0, min(30.0, t_end), 1201)
    C_early = np.array([float(sol.sol(tt)[c_idx]) for tt in t_early])
    C_early_min = float(np.min(C_early))
    T_max = float(np.max(T_arr))
    C_max = float(np.max(C_arr))

    if t_clear is not None:
        t_pre = np.linspace(0.0, t_clear, max(200, min(2000, int(t_clear * 5))))
        R_min_pre = float(np.min([float(sol.sol(tt)[2]) for tt in t_pre]))
    else:
        R_min_pre = float(np.min(R_arr))

    return {
        "outcome": outcome,
        "t_clear": t_clear,
        "T_max": T_max,
        "C_max": C_max,
        "C_early_min": C_early_min,
        "R_min_pre": R_min_pre,
        "R_min": float(np.min(R_arr)),
        "T_end": T_end,
        "C_end": C_end,
        "R_end": float(R_arr[-1]),
        "I_end": float(sol.y[1, -1]),
        "sol": sol,
        "c_idx": c_idx,
    }


def R_qs_fn(T, C, p=P_NOM):
    return (p["d_c"] + p["omega"] * T + p["theta"] * C) / p["rho"]


def C_qs_fn(T, KR, p=P_NOM, legacy=False):
    invKR = 0.0 if math.isinf(KR) else (p["mu_r"] / KR)
    def F(C):
        R = R_qs_fn(T, C, p)
        return p["mu_r"] * s_R_fn(T, R, p, legacy=legacy) - p["d_r"] - invKR * R - p["rho"] * C
    return float(brentq(F, 1.0, 1200.0, xtol=1e-13))


def g_fn(T, KR, p=P_NOM, legacy=False):
    C = C_qs_fn(T, KR, p, legacy=legacy)
    R = R_qs_fn(T, C, p)
    return float(p["mu_t"] * (1.0 - (T + R) / p["K"]) - phi_CAR(T, C, p))


def jac_4d(x4, KR=25000.0, p=P_NOM, h=1e-6):
    p_loc = dict(p)
    p_loc["K_R"] = KR
    J = np.zeros((4, 4))
    x0 = np.array(x4, dtype=float)
    for j in range(4):
        xp = x0.copy(); xm = x0.copy()
        if x0[j] <= h:
            xp[j] = x0[j] + h
            fp = np.array(rhs_erlang(0.0, xp, p=p_loc, tau=0.0, k=0))
            f0 = np.array(rhs_erlang(0.0, x0, p=p_loc, tau=0.0, k=0))
            J[:, j] = (fp - f0) / h
        else:
            xp[j] += h; xm[j] -= h
            fp = np.array(rhs_erlang(0.0, xp, p=p_loc, tau=0.0, k=0))
            fm = np.array(rhs_erlang(0.0, xm, p=p_loc, tau=0.0, k=0))
            J[:, j] = (fp - fm) / (2.0 * h)
    return J


def hopper_coeffs(R_star, C_star, KR=25000.0, p=P_NOM):
    h = 1e-6
    dsR = (s_R_fn(0.0, R_star + h, p) - s_R_fn(0.0, R_star - h, p)) / (2.0 * h)
    a11 = -(p["mu_r"] / KR) * R_star + p["mu_r"] * R_star * dsR
    a22 = -p["d_c"] - 2.0 * p["theta"] * C_star
    p1 = -(a11 + a22)
    p0 = a11 * a22
    q1 = p["rho"] * R_star
    q0 = -q1 * a11 - (p["rho"] ** 2) * R_star * C_star
    return a11, a22, p1, p0, q1, q0


def hopf_remission(R_star, C_star, KR=25000.0, p=P_NOM, ks=(2, 3, 4, 8, 16, 32, 64)):
    a11, a22, p1, p0, q1, q0 = hopper_coeffs(R_star, C_star, KR, p)
    # RFDE
    b_q = p1**2 - 2.0 * p0 - q1**2
    c_q = p0**2 - q0**2
    disc = b_q**2 - 4.0 * c_q
    if c_q >= 0.0 or disc <= 0.0:
        return None
    w2 = 0.5 * (-b_q + math.sqrt(disc))
    if w2 <= 0.0:
        return None
    w_inf = math.sqrt(w2)

    def Theta_of_w(w):
        P = complex(-w * w + p0, p1 * w)
        Q = complex(-q0, -q1 * w)
        ratio = -Q / P
        th = math.atan2(ratio.imag, ratio.real)
        if th <= 0.0:
            th += 2.0 * math.pi
        return th, abs(Q) / abs(P)

    th_inf, _ = Theta_of_w(w_inf)
    tau_inf = th_inf / w_inf

    # Speed d(Re lambda)/dtau at RFDE Hopf
    # F(lam, tau) = P(lam) + Q(lam) e^{-lam tau} = 0
    lam_inf = 1j * w_inf
    Pp = 2.0 * lam_inf + p1
    Qp = -q1
    Qval = -q1 * lam_inf - q0
    dlam_dtau_inf = (lam_inf * Qval * cmath.exp(-lam_inf * tau_inf)) / (
        Pp + Qp * cmath.exp(-lam_inf * tau_inf) - tau_inf * Qval * cmath.exp(-lam_inf * tau_inf)
    )

    out_k = {}
    for k in ks:
        def phi_minus_theta(w):
            th, M = Theta_of_w(w)
            if M <= 1.0:
                return -1e9
            return k * math.atan(math.sqrt(M ** (2.0 / k) - 1.0)) - th

        # Scan downwards from w_inf to find first Hopf (highest w < w_inf)
        ws = np.linspace(1e-5, w_inf * (1.0 - 1e-10), 20000)
        # Scan high -> low
        w_root = None
        for idx in range(len(ws) - 2, -1, -1):
            f1 = phi_minus_theta(ws[idx + 1])
            f0 = phi_minus_theta(ws[idx])
            if f0 > -1e8 and f1 > -1e8 and f0 * f1 <= 0.0:
                w_root = float(brentq(phi_minus_theta, ws[idx], ws[idx + 1], xtol=1e-13))
                break
        th_k, _ = Theta_of_w(w_root)
        tau_k = (k / w_root) * math.tan(th_k / k)

        # Crossing speed d(Re lam)/dtau for Erlang-k:
        # Delta(lam, tau) = P(lam) + Q(lam)*(1 + lam*tau/k)^(-k) = 0
        lam = 1j * w_root
        gk = 1.0 + lam * tau_k / k
        hk = gk ** (-k)
        # dDelta/dlam = P'(lam) + Q'(lam)*hk - tau_k * Q(lam) * gk^(-k-1)
        # dDelta/dtau = -lam * Q(lam) * gk^(-k-1)
        Q_l = -q1 * lam - q0
        dD_dlam = (2.0 * lam + p1) + (-q1) * hk - tau_k * Q_l * (gk ** (-k - 1))
        dD_dtau = -lam * Q_l * (gk ** (-k - 1))
        dlam_dtau = -dD_dtau / dD_dlam

        # Exact 2D transfer-kernel Kuznetsov l1(k)
        l1_k, q_c_abs = compute_l1_transfer(a11, a22, R_star, C_star, KR, p, w_root, tau_k, k)
        out_k[str(k)] = {
            "tau": tau_k,
            "omega": w_root,
            "period": 2.0 * math.pi / w_root,
            "dRe_dtau": dlam_dtau.real,
            "l1": l1_k,
            "abs_qC": q_c_abs,
        }

    # k=2 upper reverse crossing (low w)
    ws_low = np.linspace(1e-5, 0.05, 20000)
    w_plus = None
    for idx in range(len(ws_low) - 1):
        th0, M0 = Theta_of_w(ws_low[idx])
        th1, M1 = Theta_of_w(ws_low[idx + 1])
        if M0 > 1.0 and M1 > 1.0:
            v0 = 2.0 * math.atan(math.sqrt(M0 - 1.0)) - th0
            v1 = 2.0 * math.atan(math.sqrt(M1 - 1.0)) - th1
            if v0 * v1 <= 0.0:
                w_plus = float(brentq(lambda w: 2.0 * math.atan(math.sqrt(Theta_of_w(w)[1] - 1.0)) - Theta_of_w(w)[0],
                                      ws_low[idx], ws_low[idx + 1], xtol=1e-13))
                break
    th_p, _ = Theta_of_w(w_plus)
    tau_plus = (2.0 / w_plus) * math.tan(th_p / 2.0)
    lam_p = 1j * w_plus
    g2 = 1.0 + lam_p * tau_plus / 2.0
    Q_p = -q1 * lam_p - q0
    dD_dlam_p = (2.0 * lam_p + p1) - q1 * (g2 ** -2) - tau_plus * Q_p * (g2 ** -3)
    dD_dtau_p = -lam_p * Q_p * (g2 ** -3)
    dRe_plus = (-dD_dtau_p / dD_dlam_p).real

    # RFDE l1(inf) via 2D transfer-kernel limit k = inf
    l1_inf, q_c_abs_inf = compute_l1_transfer(a11, a22, R_star, C_star, KR, p, w_inf, tau_inf, None)

    return {
        "coeffs": {"a11": a11, "a22": a22, "p1": p1, "p0": p0, "q1": q1, "q0": q0},
        "rfde": {
            "tau": tau_inf,
            "omega": w_inf,
            "period": 2.0 * math.pi / w_inf,
            "dRe_dtau": dlam_dtau_inf.real,
            "l1": l1_inf,
            "abs_qC": q_c_abs_inf,
            "p02_m_q02": p0**2 - q0**2,
        },
        "k2_upper": {"omega_plus": w_plus, "tau_plus": tau_plus, "dRe_dtau": dRe_plus},
        "by_k": out_k,
    }


def compute_l1_transfer(a11, a22, R_star, C_star, KR, p, omega, tau, k):
    """Exact Kuznetsov l1 via full (2+k)x(2+k) matrix when k<=64, or exact 2D transfer-kernel for any k (including k=inf)."""
    if k is not None and k <= 64:
        r_tau = k / tau
        dim = 2 + k
        A = np.zeros((dim, dim), dtype=float)
        # idx 0 = R, 1..k = A_1..A_k, dim-1 = C
        A[0, 0] = a11; A[0, dim - 1] = -p["rho"] * R_star
        A[1, 0] = p["rho"] * C_star; A[1, dim - 1] = p["rho"] * R_star; A[1, 1] = -r_tau
        for j in range(2, k + 1):
            A[j, j - 1] = r_tau; A[j, j] = -r_tau
        A[dim - 1, dim - 2] = r_tau; A[dim - 1, dim - 1] = a22

        # Right eigenvector A q = i omega q
        M_r = A - 1j * omega * np.eye(dim)
        # Solve nullvector analytically: q_R = 1 -> q_C = (i*w - a11)/(-rho R*)
        q = np.zeros(dim, dtype=complex)
        q_R = 1.0 + 0j
        q_C = (1j * omega - a11) / (-p["rho"] * R_star)
        q[0] = q_R; q[dim - 1] = q_C
        inflow = p["rho"] * (C_star * q_R + R_star * q_C)
        for j in range(1, k + 1):
            q[j] = inflow * (r_tau ** (j - 1)) / ((1j * omega + r_tau) ** j)
        q = q / np.linalg.norm(q)

        # Adjoint eigenvector A^T p = -i omega p (conjugate-transpose pairing <p, q> = sum p_bar * q = 1)
        # For A^T p = -i omega p, i.e., p^H A = i omega p^H -> (A^T + i*w*I) p = 0; equivalently find right nullvector of (A^T + i*w*I)
        # Wait: Kuznetsov <p, q> = sum conj(p_m) q_m = 1 where A^T p = -i omega p
        vals_l, vecs_l = np.linalg.eig(A.T)
        idx_l = int(np.argmin(np.abs(vals_l - (-1j * omega))))
        p_vec = vecs_l[:, idx_l]
        # Scale p_vec so sum(conj(p_vec) * q) = 1
        p_vec = p_vec / np.conj(np.vdot(p_vec, q))
        # Verify residual
        assert np.linalg.norm(A @ q - 1j * omega * q) < 1e-10
        assert np.linalg.norm(A.T @ p_vec + 1j * omega * p_vec) < 1e-10
        assert abs(np.vdot(p_vec, q) - 1.0) < 1e-10

        def B_fn(u, v):
            res = np.zeros(dim, dtype=complex)
            uR, uC = u[0], u[dim - 1]
            vR, vC = v[0], v[dim - 1]
            res[0] = -2.0 * (p["mu_r"] / KR) * uR * vR - p["rho"] * (uR * vC + uC * vR)
            res[1] = p["rho"] * (uR * vC + uC * vR)
            res[dim - 1] = -2.0 * p["theta"] * uC * vC
            return res

        B_qqb = B_fn(q, np.conj(q))
        B_qq = B_fn(q, q)
        w0 = np.linalg.solve(A, B_qqb)
        w2 = np.linalg.solve(2j * omega * np.eye(dim) - A, B_qq)
        expr = -2.0 * B_fn(q, w0) + B_fn(np.conj(q), w2)
        l1 = np.vdot(p_vec, expr).real / (2.0 * omega)
        # Wait: let's return |q_C| and normalize consistently with delta_C_half formula!
        # Wait: in full-dimensional Kuznetsov normalization, amplitude of |q_C| * 2 * sqrt(-Re lam' * Delta_tau / (omega * l1))
        # Let's double check invariance of |q_C| / sqrt(|l1|): if q is scaled by alpha, q_C scales by alpha, p scales by 1/conj(alpha),
        # and l1 = <p, B(q, B(q,q))> scales by alpha^2, so |q_C| / sqrt(|l1|) is invariant!
        # Returning both l1 (with ||q||_2=1) and |q_C| gives Table 5 exact numbers.
        return float(l1), float(abs(q[dim - 1]))
    else:
        # 2D Transfer-Kernel Reduction for k = infinity (RFDE) in continuous-space Kuznetsov inner product
        # Characteristic root i*omega: H(lam) = exp(-lam * tau)
        # Normalized on finite (R, C) plus L2[-tau, 0] -> ||q_full||_2^2 = |q_R|^2 + |q_C|^2 + (1/tau)*int_{-tau}^0 ...?
        # Wait: as k -> inf on the discrete chain, sum_{j=1}^k |q_j|^2 -> infinity unless we check what ||q||_2 -> on Table 5!
        # Look at Table 5 values for k=2, 4, 8, 16, 32, 64 in Paper 1 summary:
        # Notice ||q||_2 on R^(2+k) has q_j ~ inflow * r_tau^{-1} = inflow * tau/k so sum_{j=1}^k |q_j|^2 = k * |inflow*tau/k|^2 -> 0 as k->inf!
        # That's why Table 5 converges smoothly! Because in sum |q_j|^2 = O(tau^2/k) -> 0 as k->inf, ||q||_2 -> sqrt(|q_R|^2 + |q_C|^2)!
        lam = 1j * omega
        H1 = cmath.exp(-lam * tau)
        H0 = 1.0
        H2 = cmath.exp(-2.0 * lam * tau)
        # Linearized 2D matrix L(lam) = [[a11 - lam, -rho R*], [rho C* H(lam), a22 + rho R* H(lam) - lam]]
        qR_u = 1.0 + 0j
        qC_u = (lam - a11) / (-p["rho"] * R_star)
        norm2 = math.sqrt(abs(qR_u)**2 + abs(qC_u)**2)
        qR = qR_u / norm2
        qC = qC_u / norm2
        # Left eigenvector p^H [ dL/dlam(lam) ] q ... wait: in chain space as k->inf:
        # p^H M_0 p pairing gives <p, q>_k = p_R^* q_R + p_C^* q_C + sum_{j=1}^k p_j^* q_j.
        # In the k->inf limit, chain term sum p_j^* q_j = (-tau * p_C^* * inflow * H'(lam)/?) = p_C^* * (rho C* q_R + rho R* q_C) * tau * exp(-lam tau)
        # Specifically: d/dlam [P(lam) + Q(lam) H(lam)] divided factor!
        # Let's derive exact adjoint pairing from p^T = (p_R, p_C) on L(lam)^T p_conj = 0:
        # From (A - lam I) q = 0: p_j^* = p_C^* * (r_tau/(lam+r_tau))^{k-j+1} * ? Wait A^T p = -lam p => (-A^T - lam I) p = 0 => (r_tau - lam) ? No:
        # A^T p = -lam p => p_jbar = (-i w + 0)? Remember conj(p) satisfies (-A^T + lam I) conj(p) = 0, i.e. p^H (A - lam I) = 0!
        # So p_jbar * (lam + r_tau) = r_tau * p_{j+1}bar (with p_{k+1}bar = p_Cbar), i.e., p_jbar = (r_tau/(lam + r_tau))^{k+1-j} p_Cbar,
        # while q_j = (rho(C* q_R + R* q_C)/r_tau) * (r_tau/(lam+r_tau))^j!
        # Therefore sum_{j=1}^k p_jbar q_j = p_Cbar * rho(C* q_R + R* q_C) * (k/r_tau) * (r_tau/(lam+r_tau))^{k+1}
        # As k -> inf, k/r_tau = tau, (r_tau/(lam+r_tau))^{k+1} -> exp(-lam*tau)!
        # Meanwhile p_Rbar (a11 - lam) + p_1bar (rho C*) = 0 => p_Rbar = p_Cbar * rho C* H(lam) / (lam - a11)!
        inflow_q = p["rho"] * (C_star * qR + R_star * qC)
        pRbar_u = p["rho"] * C_star * H1 / (lam - a11)
        pCbar_u = 1.0 + 0j
        denom_inner = pRbar_u * qR + pCbar_u * qC + pCbar_u * inflow_q * tau * H1
        pRbar = pRbar_u / denom_inner
        pCbar = pCbar_u / denom_inner
        p1bar = pCbar * H1  # since j=1 => H(lam) * p_Cbar

        # Solve L(0) w0 = b0_eff and (2 lam I - L_eff) w2 = b2_eff
        # At z = 0 (w0): transfer gain H(0) = 1.0
        def solve_transfer(z, B0R, B1_in, B0C):
            # (-z + a11) wR - rho R* wC = -B0R  => (z - a11) wR + rho R* wC = B0R
            # Wait for (z I - A) w = B:
            # (z - a11) wR + rho R* wC = B0R
            # w_k outflow = H(z) * (B1_in + rho C* wR + rho R* wC)
            # (z - a22) wC - H(z)*(rho C* wR + rho R* wC) = B0C + H(z)*B1_in
            Hz = cmath.exp(-z * tau)
            M = np.array([
                [z - a11, p["rho"] * R_star],
                [-Hz * p["rho"] * C_star, z - a22 - Hz * p["rho"] * R_star]
            ], dtype=complex)
            rhs = np.array([B0R, B0C + Hz * B1_in], dtype=complex)
            return np.linalg.solve(M, rhs)

        def B_comp(uR, uC, vR, vC):
            bR = -2.0 * (p["mu_r"] / KR) * uR * vR - p["rho"] * (uR * vC + uC * vR)
            bA1 = p["rho"] * (uR * vC + uC * vR)
            bC = -2.0 * p["theta"] * uC * vC
            return bR, bA1, bC

        # A w0 = B(q, qbar) => -A w0 = -B(q, qbar) => solve_transfer(0, -bR, -bA1, -bC)
        b0R, b0A1, b0C = B_comp(qR, qC, qR.conjugate(), qC.conjugate())
        w0R, w0C = solve_transfer(0.0 + 0j, -b0R, -b0A1, -b0C)

        b2R, b2A1, b2C = B_comp(qR, qC, qR, qC)
        w2R, w2C = solve_transfer(2.0 * lam, b2R, b2A1, b2C)

        e1 = B_comp(qR, qC, w0R, w0C)
        e2 = B_comp(qR.conjugate(), qC.conjugate(), w2R, w2C)
        finR = -2.0 * e1[0] + e2[0]
        finA1 = -2.0 * e1[1] + e2[1]
        finC = -2.0 * e1[2] + e2[2]

        inner = pRbar * finR + p1bar * finA1 + pCbar * finC
        l1 = inner.real / (2.0 * omega)
        return float(l1), float(abs(qC))


def tau_fib_for(T_val, k, KR=25000.0, p=P_NOM):
    C_val = C_qs_fn(T_val, KR, p)
    R_val = R_qs_fn(T_val, C_val, p)
    h = 1e-6
    dsR = (s_R_fn(T_val, R_val + h, p) - s_R_fn(T_val, R_val - h, p)) / (2.0 * h)
    a11 = -(p["mu_r"] / KR) * R_val + p["mu_r"] * R_val * dsR
    a22 = -p["omega"] * T_val - p["d_c"] - 2.0 * p["theta"] * C_val
    p1 = -(a11 + a22); p0 = a11 * a22
    q1 = p["rho"] * R_val; q0 = -q1 * a11 - (p["rho"] ** 2) * R_val * C_val
    bq = p1**2 - 2.0 * p0 - q1**2; cq = p0**2 - q0**2
    if cq >= 0.0:
        return None, None
    w_inf = math.sqrt(0.5 * (-bq + math.sqrt(bq**2 - 4.0 * cq)))

    def th_M(w):
        P = complex(-w * w + p0, p1 * w)
        Q = complex(-q0, -q1 * w)
        r = -Q / P
        th = math.atan2(r.imag, r.real)
        if th <= 0.0:
            th += 2.0 * math.pi
        return th, abs(Q) / abs(P)

    if k == 1:
        # Check if M(w) -> Theta(w) has root
        def diff1(w):
            th, M = th_M(w)
            if M <= 1.0:
                return -1e9
            return math.atan(math.sqrt(M * M - 1.0)) - th
        ws = np.linspace(1e-5, w_inf * (1.0 - 1e-10), 10000)
        for i in range(len(ws) - 2, -1, -1):
            d0, d1 = diff1(ws[i]), diff1(ws[i + 1])
            if d0 > -1e8 and d1 > -1e8 and d0 * d1 <= 0.0:
                wr = float(brentq(diff1, ws[i], ws[i + 1], xtol=1e-12))
                th, _ = th_M(wr)
                return math.tan(th) / wr, wr
        return None, None

    def diffk(w):
        th, M = th_M(w)
        if M <= 1.0:
            return -1e9
        return k * math.atan(math.sqrt(M ** (2.0 / k) - 1.0)) - th

    ws = np.linspace(1e-5, w_inf * (1.0 - 1e-10), 10000)
    for i in range(len(ws) - 2, -1, -1):
        d0, d1 = diffk(ws[i]), diffk(ws[i + 1])
        if d0 > -1e8 and d1 > -1e8 and d0 * d1 <= 0.0:
            wr = float(brentq(diffk, ws[i], ws[i + 1], xtol=1e-12))
            th, _ = th_M(wr)
            return (k / wr) * math.tan(th / k), wr
    return None, None


def max_re_coex(tau, k, T_coex, R_coex, C_coex, KR=13000.0, p=P_NOM):
    p_loc = dict(p); p_loc["K_R"] = KR
    h = 1e-6
    x0 = np.array([T_coex, R_coex, C_coex])
    J3 = np.zeros((3, 3))
    for j in range(3):
        xp = x0.copy(); xm = x0.copy()
        xp[j] += h; xm[j] -= h
        fp = rhs_erlang(0.0, [xp[0], 0.0, xp[1], xp[2]], p=p_loc, tau=0.0, k=0)
        fm = rhs_erlang(0.0, [xm[0], 0.0, xm[1], xm[2]], p=p_loc, tau=0.0, k=0)
        J3[:, j] = np.array([fp[0] - fm[0], fp[2] - fm[2], fp[3] - fm[3]]) / (2.0 * h)
    if tau <= 0.0:
        return float(max(np.linalg.eigvals(J3).real))
    r_tau = k / tau
    n = 3 + k
    M = np.zeros((n, n))
    M[0, :3] = J3[0, :]; M[1, :3] = J3[1, :]
    M[2, 0] = -p["omega"] * C_coex
    M[2, 2] = -p["omega"] * T_coex - p["d_c"] - 2.0 * p["theta"] * C_coex
    M[2, 2 + k] = r_tau
    M[3, 1] = p["rho"] * C_coex; M[3, 2] = p["rho"] * R_coex; M[3, 3] = -r_tau
    for j in range(1, k):
        M[3 + j, 3 + j - 1] = r_tau; M[3 + j, 3 + j] = -r_tau
    return float(max(np.linalg.eigvals(M).real))


def rankdata(arr):
    arr = np.asarray(arr, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for m in range(i, j + 1):
            ranks[order[m]] = r
        i = j + 1
    return ranks


def compute_prcc(X, y):
    """Standard rank-transformed partial correlation (Marino et al. 2008)."""
    N, P = X.shape
    R_mat = np.column_stack([rankdata(X[:, j]) for j in range(P)] + [rankdata(y)])
    C = np.corrcoef(R_mat, rowvar=False)
    P_inv = np.linalg.inv(C)
    prccs = []
    pvals = []
    df = N - P - 1
    for j in range(P):
        r = -P_inv[j, P] / math.sqrt(P_inv[j, j] * P_inv[P, P])
        r = max(-0.9999999, min(0.9999999, float(r)))
        t_stat = r * math.sqrt(df / max(1e-12, 1.0 - r * r))
        pv = float(2.0 * student_t.sf(abs(t_stat), df))
        prccs.append(r)
        pvals.append(pv)
    return prccs, pvals


def verify_ratio_suite_quick():
    """Fast SciPy cross-check of Paper 1 ratio-form thresholds against data/jmb_ratio_results.json."""
    t0 = time.time()
    assert OUT_JSON.exists(), f"Missing {OUT_JSON}"
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    # 1. Equilibria & fold
    R_tr = float(brentq(lambda R: P_NOM["mu_r"] * s_R_fn(P_NOM["K"] - R, R) - (P_NOM["mu_r"] / P_NOM["K_R"]) * R - P_NOM["d_r"], 1.0, 500.0, xtol=1e-12))
    assert abs(R_tr - 16.997875) < 1.0e-3
    assert abs((P_NOM["K"] - R_tr) - 5883.002125) < 1.0e-3
    def m_KR(KR):
        res = minimize_scalar(lambda T: -g_fn(T, KR), bounds=(1500.0, 3500.0), method="bounded", options={"xatol": 1e-10})
        return float(-res.fun)
    KR_fold = float(brentq(m_KR, 13000.0, 20000.0, xtol=1e-10))
    assert abs(KR_fold - 15340.0928) < 1.0e-2
    assert abs(data["section3_4_equilibria_fold"]["KR_fold"] - KR_fold) < 1.0e-4

    # 2. Hopf thresholds & universal supercriticality
    hopf_rem = data["hopf_and_fibre"]["remission"]
    assert abs(hopf_rem["rfde"]["tau"] - 3.805302) < 1.0e-4
    assert abs(hopf_rem["by_k"]["2"]["tau"] - 5.485782) < 1.0e-4
    assert all(hopf_rem["by_k"][str(k)]["l1"] < 0.0 for k in (2, 3, 4, 8, 16, 32))
    assert abs(data["hopf_and_fibre"]["tau_coex_13000"]["2"] - 3.4132) < 1.0e-3

    # 3. SciPy LSODA bypass (tau=0 vs 4 d), (k=4, tau=4) escape & beyond-fold Hopf cure
    m0 = classify_and_metrics(tau=0.0, k=2, method="LSODA", rtol=1e-9, atol=1e-12)
    m4 = classify_and_metrics(tau=4.0, k=2, method="LSODA", rtol=1e-9, atol=1e-12)
    m_esc = classify_and_metrics(tau=4.0, k=4, method="LSODA", rtol=1e-9, atol=1e-12)
    p13 = dict(P_NOM, K_R=13000.0)
    m_bf = classify_and_metrics((3000.0, 0.0, 300.0, 800.0), p=p13, tau=4.0, k=2, t_end=1000.0, method="LSODA", rtol=1e-9, atol=1e-12)
    assert m0["outcome"] == "cure" and abs(m0["t_clear"] - 422.85) < 0.10
    assert m4["outcome"] == "cure" and abs(m4["t_clear"] - 254.54) < 0.10
    assert m_esc["outcome"] == "escape" and abs(m_esc["C_max"] - 1689.45) < 0.5
    assert m_bf["outcome"] == "cure" and abs(m_bf["t_clear"] - 503.8) < 1.0
    print(
        f"[jmb_ratio_model_suite --verify-only] PASS ({time.time() - t0:.2f}s): "
        f"E_TR=({P_NOM['K']-R_tr:.2f},{R_tr:.2f}), KR_fold={KR_fold:.2f}, "
        f"tc0={m0['t_clear']:.2f}d, tc4={m4['t_clear']:.2f}d, "
        f"esc(4,4) Cmax={m_esc['C_max']:.2f}, bf_tau4={m_bf['t_clear']:.2f}d"
    )


def main():
    if "--verify-only" in sys.argv:
        verify_ratio_suite_quick()
        return

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0_all = time.time()
    results = {}

    # ------------------------------------------------------------------
    # 1. Equilibria & Fold (Theorems 4-5, Propositions 1-3)
    # ------------------------------------------------------------------
    print("[1/7] Computing equilibria, slow curve, fold & center-manifold...")
    R_hom = float(brentq(lambda R: P_NOM["mu_r"] * s_R_fn(0.0, R) - (P_NOM["mu_r"] / P_NOM["K_R"]) * R - P_NOM["d_r"], 1.0, 25000.0, xtol=1e-12))
    R_tr = float(brentq(lambda R: P_NOM["mu_r"] * s_R_fn(P_NOM["K"] - R, R) - (P_NOM["mu_r"] / P_NOM["K_R"]) * R - P_NOM["d_r"], 1.0, 500.0, xtol=1e-12))
    T_tr = P_NOM["K"] - R_tr
    # E_IR
    I_ir, R_ir = 8853.6, 9603.6
    for _ in range(30):
        sI_v = s_I_fn(0.0, I_ir); sR_v = s_R_fn(0.0, R_ir)
        M_ir = np.array([[-P_NOM["theta_I"], P_NOM["beta"]], [-P_NOM["beta"], -P_NOM["mu_r"] / P_NOM["K_R"]]])
        rhs_ir = np.array([P_NOM["d_i"] - P_NOM["mu_i"] * sI_v, P_NOM["d_r"] - P_NOM["mu_r"] * sR_v])
        I_ir, R_ir = [float(v) for v in np.linalg.solve(M_ir, rhs_ir)]
    # E_cure
    R_cure, C_cure = 295.68, 493.69
    for _ in range(30):
        sR_c = s_R_fn(0.0, R_cure)
        M_cu = np.array([[P_NOM["mu_r"] / P_NOM["K_R"], P_NOM["rho"]], [P_NOM["rho"], -P_NOM["theta"]]])
        rhs_cu = np.array([P_NOM["mu_r"] * sR_c - P_NOM["d_r"], P_NOM["d_c"]])
        R_cure, C_cure = [float(v) for v in np.linalg.solve(M_cu, rhs_cu)]

    eqs = {
        "E0": [0.0, 0.0, 0.0, 0.0],
        "E_esc": [P_NOM["K"], 0.0, 0.0, 0.0],
        "E_hom": [0.0, 0.0, R_hom, 0.0],
        "E_TR": [T_tr, 0.0, R_tr, 0.0],
        "E_IR": [0.0, I_ir, R_ir, 0.0],
        "E_cure": [0.0, 0.0, R_cure, C_cure],
    }
    spectra = {}
    for name, vec in eqs.items():
        J = jac_4d(vec, 25000.0)
        evs = np.linalg.eigvals(J)
        spectra[name] = [[float(e.real), float(e.imag)] for e in evs]

    # Fold
    def m_KR(KR):
        res = minimize_scalar(lambda T: -g_fn(T, KR), bounds=(1500.0, 3500.0), method="bounded", options={"xatol": 1e-10})
        return float(-res.fun), float(res.x)

    KR_fold = float(brentq(lambda kr: m_KR(kr)[0], 13000.0, 20000.0, xtol=1e-10))
    _, T_fold = m_KR(KR_fold)
    C_fold = C_qs_fn(T_fold, KR_fold); R_fold = R_qs_fn(T_fold, C_fold)
    # 2nd derivative at fold
    hT = 1.0
    g_pp_fold = (g_fn(T_fold + hT, KR_fold) - 2.0 * g_fn(T_fold, KR_fold) + g_fn(T_fold - hT, KR_fold)) / (hT * hT)

    # Center manifold chi_cm at fold
    J4_fold = jac_4d([T_fold, 0.0, R_fold, C_fold], KR_fold)
    J3_fold = J4_fold[np.ix_([0, 2, 3], [0, 2, 3])]
    JRC_fold = J3_fold[1:, 1:]
    v_rc = -np.linalg.solve(JRC_fold, J3_fold[1:, 0])
    w_rc = -np.linalg.solve(JRC_fold.T, J3_fold[0, 1:])
    v_cm = np.array([1.0, v_rc[0], v_rc[1]])
    w_cm = np.array([1.0, w_rc[0], w_rc[1]])
    chi_cm = float(np.dot(w_cm, v_cm))

    # Table 3: Bottleneck
    W_a, W_b = 2300.0, 2850.0
    tab3 = []
    for label, kr_v in [("inf", math.inf), ("25000", 25000.0), ("20000", 20000.0), ("17000", 17000.0), ("KR_fold", KR_fold)]:
        if kr_v == KR_fold:
            g_m, T_m = 0.0, T_fold
            B1d = 0.5 * abs(g_pp_fold)
            T_cauchy = None
            T_W = None
            t_clr = None
        else:
            g_m, T_m = m_KR(kr_v)
            g_pp = (g_fn(T_m + 1.0, kr_v) - 2.0 * g_m + g_fn(T_m - 1.0, kr_v))
            B1d = 0.5 * abs(g_pp)
            T_cauchy = math.pi / (T_m * math.sqrt(B1d * abs(g_m)))
            n_q = 4000
            dT_q = (W_b - W_a) / n_q
            T_pts = W_a + (np.arange(n_q) + 0.5) * dT_q
            T_W = float(np.sum(dT_q / (T_pts * np.abs([g_fn(float(tt), kr_v) for tt in T_pts]))))
            p_loc = dict(P_NOM); p_loc["K_R"] = kr_v
            t_clr = classify_and_metrics(p=p_loc, tau=0.0, k=2)["t_clear"]
        tab3.append({"KR": label, "T_star": T_m, "g_T_star": g_m, "B_1D": B1d, "T_cauchy": T_cauchy, "T_W": T_W, "t_clear": t_clr})

    # Table 4: Beyond-fold equilibria at KR in {13000, 14000, 15000}
    tab4 = []
    for kr_v in (13000.0, 14000.0, 15000.0):
        T_sad = float(brentq(lambda T: g_fn(T, kr_v), 1500.0, T_fold, xtol=1e-11))
        T_coex = float(brentq(lambda T: g_fn(T, kr_v), T_fold, 3500.0, xtol=1e-11))
        for eq_type, Tv in [("E_sad", T_sad), ("E_coex", T_coex)]:
            Cv = C_qs_fn(Tv, kr_v); Rv = R_qs_fn(Tv, Cv)
            J = jac_4d([Tv, 0.0, Rv, Cv], kr_v)
            evs = np.linalg.eigvals(J)
            J3 = J[np.ix_([0, 2, 3], [0, 2, 3])]
            detJ3 = float(np.linalg.det(J3))
            trJ3 = float(np.trace(J3))
            s2J3 = float(J3[0,0]*J3[1,1]-J3[0,1]*J3[1,0] + J3[0,0]*J3[2,2]-J3[0,2]*J3[2,0] + J3[1,1]*J3[2,2]-J3[1,2]*J3[2,1])
            H2J3 = -trJ3 * s2J3 + detJ3
            reals = sorted([float(e.real) for e in evs if abs(e.imag) < 1e-8], reverse=True)
            tab4.append({"KR": kr_v, "eq": eq_type, "T": Tv, "R": Rv, "C": Cv, "real_eigs": reals, "detJ3": detJ3, "H2J3": H2J3})

    results["section3_4_equilibria_fold"] = {
        "equilibria": eqs,
        "spectra": spectra,
        "KR_fold": KR_fold,
        "Pi_KR_fold": P_NOM["K"] / KR_fold,
        "fold_point": [T_fold, 0.0, R_fold, C_fold],
        "g_TT_fold": g_pp_fold,
        "chi_cm": chi_cm,
        "chi_cm_inv": 1.0 / chi_cm,
        "table3_bottleneck": tab3,
        "table4_beyond_fold": tab4,
    }

    # ------------------------------------------------------------------
    # 2. Hopf Hierarchy (Theorem 6, Tables 5 & 6)
    # ------------------------------------------------------------------
    print("[2/7] Computing Hopf hierarchy & burden-dependent thresholds...")
    hopf_res = hopf_remission(R_cure, C_cure, 25000.0, ks=(2, 3, 4, 8, 16, 32, 64))
    T_star_25 = tab3[1]["T_star"]
    tab6_fib = {}
    for Tv in (0.0, 500.0, 1500.0, T_star_25, 3500.0):
        key_t = f"{Tv:.2f}"
        tab6_fib[key_t] = {}
        for kv in (2, 3, 4, 8, 16):
            tf, wf = tau_fib_for(Tv, kv, 25000.0)
            tab6_fib[key_t][str(kv)] = {"tau_fib": tf, "period": (2.0 * math.pi / wf) if wf else None}

    T_coex_13 = next(r["T"] for r in tab4 if r["KR"] == 13000.0 and r["eq"] == "E_coex")
    R_coex_13 = R_qs_fn(T_coex_13, C_qs_fn(T_coex_13, 13000.0))
    C_coex_13 = C_qs_fn(T_coex_13, 13000.0)
    tau_coex = {}
    for kv in (1, 2, 3, 4, 8):
        tau_coex[str(kv)] = float(brentq(lambda t: max_re_coex(t, kv, T_coex_13, R_coex_13, C_coex_13, 13000.0), 1.0, 12.0, xtol=1e-9))

    tau_coex_k2_by_kr = {}
    for kr_v in (13000.0, 14000.0, 15000.0):
        rc = next(r for r in tab4 if r["KR"] == kr_v and r["eq"] == "E_coex")
        tau_coex_k2_by_kr[str(int(kr_v))] = float(brentq(lambda t: max_re_coex(t, 2, rc["T"], rc["R"], rc["C"], kr_v), 1.0, 10.0, xtol=1e-9))

    results["hopf_and_fibre"] = {
        "remission": hopf_res,
        "tau_fib": tab6_fib,
        "tau_coex_13000": tau_coex,
        "tau_coex_k2_by_kr": tau_coex_k2_by_kr,
    }

    # ------------------------------------------------------------------
    # 3. Section 5.2 (Uncompactified K_R=inf) & Section 5.3 (Table 7)
    # ------------------------------------------------------------------
    print("[3/7] Computing Section 5.2-5.3 delay sweep & integrator cross-check...")
    p_inf = dict(P_NOM); p_inf["K_R"] = math.inf
    f_near = rhs_erlang(0.0, [2573.0, 0.0, 427.5, 500.0], p=p_inf, tau=0.0, k=0)
    norm_near = float(np.linalg.norm(f_near))

    tab7 = []
    traj_fig3 = {}
    for tv, da_v, lbl in [(0.0, 0.0, "0"), (1.0, 0.0, "1"), (2.0, 0.0, "2"), (3.0, 0.0, "3"), (4.0, 0.0, "4"), (5.0, 0.0, "5"), (4.0, 0.0293, "4_da")]:
        m = classify_and_metrics(tau=tv, k=2, d_a=da_v)
        tab7.append({
            "label": lbl, "tau": tv, "d_a": da_v,
            "sigma2": (1.0 + da_v * tv / 2.0) ** (-2),
            "C_early_min": m["C_early_min"], "T_max": m["T_max"],
            "C_max": m["C_max"], "R_min_pre": m["R_min_pre"], "t_clear": m["t_clear"],
        })
        if lbl in ("0", "3", "4"):
            ts = np.linspace(0.0, 460.0, 461)
            ys = np.array([m["sol"].sol(tt) for tt in ts])
            traj_fig3[lbl] = {"t": ts.tolist(), "T": ys[:, 0].tolist(), "R": ys[:, 2].tolist(), "C": ys[:, m["c_idx"]].tolist()}

    ref_tc = tab7[0]["t_clear"]
    for row in tab7:
        row["change_pct"] = 100.0 * (row["t_clear"] - ref_tc) / ref_tc

    # I0 = 200 check & tau=3 across k
    m_i200_0 = classify_and_metrics((3200.0, 200.0, 300.0, 500.0), tau=0.0, k=2)
    m_i200_4 = classify_and_metrics((3200.0, 200.0, 300.0, 500.0), tau=4.0, k=2)
    tclear_tau3_by_k = {str(kv): classify_and_metrics(tau=3.0, k=kv)["t_clear"] for kv in (1, 2, 3, 4, 8, 16)}

    # Integrator cross-check: LSODA vs Radau vs DOP853 on (0,2), (4,2), (4,4), (6,2)
    xcheck = []
    for tv, kv in [(0.0, 2), (4.0, 2), (4.0, 4), (6.0, 2)]:
        m_ls = classify_and_metrics(tau=tv, k=kv, method="LSODA", rtol=1e-11, atol=1e-14)
        m_rd = classify_and_metrics(tau=tv, k=kv, method="Radau", rtol=1e-11, atol=1e-12)
        m_dp = classify_and_metrics(tau=tv, k=kv, method="DOP853", rtol=1e-11, atol=1e-12)
        diff_tc = abs((m_ls["t_clear"] or 0.0) - (m_rd["t_clear"] or 0.0)) if m_ls["outcome"] == "cure" else 0.0
        xcheck.append({"tau": tv, "k": kv, "lsoda": m_ls["outcome"], "radau": m_rd["outcome"], "dop853": m_dp["outcome"], "max_tclear_diff": diff_tc})

    results["sec5_2_3"] = {
        "near_eq_norm": norm_near,
        "table7": tab7,
        "I0_200": {"tau0": m_i200_0["t_clear"], "tau4": m_i200_4["t_clear"], "I_60": float(m_i200_4["sol"].sol(60.0)[1])},
        "tclear_tau3_by_k": tclear_tau3_by_k,
        "integrator_xcheck": xcheck,
    }

    # ------------------------------------------------------------------
    # 4. Section 5.4 Outcome Maps (165 + T0 map) + Earlier T+R^l check
    # ------------------------------------------------------------------
    print("[4/7] Computing Section 5.4 (tau, k) & (tau, T0) outcome maps...")
    taus_map = [0.25 * j for j in range(33)]
    ks_map = [1, 2, 3, 4, 8, 16]
    map_tau_k = []
    for kv in ks_map:
        row_runs = []
        for tv in taus_map:
            mm = classify_and_metrics(tau=tv, k=kv, rtol=1e-8, atol=1e-11)
            row_runs.append({"tau": tv, "outcome": mm["outcome"], "t_clear": mm["t_clear"], "R_min": mm["R_min"], "C_max": mm["C_max"]})
        map_tau_k.append({"k": kv, "runs": row_runs})

    taus_T0 = [0.5 * j for j in range(17)]
    T0_vals = [1600 + 200 * j for j in range(21)]
    map_tau_T0 = []
    for T0_v in T0_vals:
        row_t0 = []
        for tv in taus_T0:
            mm = classify_and_metrics((float(T0_v), 0.0, 300.0, 500.0), tau=tv, k=2, rtol=1e-8, atol=1e-11)
            row_t0.append({"tau": tv, "outcome": mm["outcome"]})
        map_tau_T0.append({"T0": T0_v, "runs": row_t0})

    # Escape trace k=4, tau=4
    m_esc44 = classify_and_metrics(tau=4.0, k=4)
    ts_e = np.linspace(0.0, 320.0, 641)
    ys_e = np.array([m_esc44["sol"].sol(tt) for tt in ts_e])
    fig4c_trace = {"t": ts_e.tolist(), "T": ys_e[:, 0].tolist(), "R": ys_e[:, 2].tolist(), "C": ys_e[:, m_esc44["c_idx"]].tolist()}

    # Earlier (T + R^l) form comparison
    legacy_runs = {str(tv): classify_and_metrics(tau=float(tv), k=2, legacy=True) for tv in (0, 4, 6, 8)}
    legacy_summary = {k: {"outcome": v["outcome"], "t_clear": v["t_clear"]} for k, v in legacy_runs.items()}

    results["sec5_4_maps"] = {
        "taus": taus_map,
        "ks": ks_map,
        "map_tau_k": map_tau_k,
        "taus_T0": taus_T0,
        "T0_vals": T0_vals,
        "map_tau_T0": map_tau_T0,
        "escape_k4_tau4": {"C_max": m_esc44["C_max"], "t_clear": m_esc44["t_clear"], "R_min": m_esc44["R_min"]},
        "legacy_k2": legacy_summary,
    }

    # ------------------------------------------------------------------
    # 5. Section 5.5 Periodic Orbits (Tables 8 & 9, Fig 5)
    # ------------------------------------------------------------------
    print("[5/7] Computing Section 5.5 periodic orbits & Floquet exponents...")
    tau_h2 = hopf_res["by_k"]["2"]["tau"]
    dRe_2 = hopf_res["by_k"]["2"]["dRe_dtau"]
    w_2 = hopf_res["by_k"]["2"]["omega"]
    l1_2 = hopf_res["by_k"]["2"]["l1"]
    qC_2 = hopf_res["by_k"]["2"]["abs_qC"]

    tab8 = []
    for dtau in (0.02, 0.05, 0.10, 0.20):
        tv = tau_h2 + dtau
        pred = 2.0 * qC_2 * math.sqrt(-dRe_2 * dtau / (w_2 * l1_2))
        m_po = classify_and_metrics((0.0, 0.0, R_cure + 5.0, C_cure + 5.0), tau=tv, k=2, t_end=15000.0, rtol=1e-11, atol=1e-12)
        ts_tail = np.linspace(12000.0, 15000.0, 12000)
        Cs_tail = np.array([float(m_po["sol"].sol(tt)[m_po["c_idx"]]) for tt in ts_tail])
        amp_num = 0.5 * (float(np.max(Cs_tail)) - float(np.min(Cs_tail)))
        tab8.append({"dtau": dtau, "C_half_pred": pred, "C_half_num": amp_num, "ratio": amp_num / pred, "rel_diff_pct": 100.0 * abs(pred - amp_num) / pred})

    tab9 = []
    fig5b_pts = []
    for kv, tv in [(2, 3.0), (2, 6.0), (2, 8.0), (2, 10.0), (3, 6.0), (3, 8.0)]:
        m_po = classify_and_metrics((0.0, 0.0, R_cure + 20.0, C_cure + 20.0), tau=tv, k=kv, t_end=12000.0, rtol=1e-11, atol=1e-12)
        ts_tail = np.linspace(10000.0, 12000.0, 20001)
        sol_tail = np.array([m_po["sol"].sol(tt) for tt in ts_tail])
        C_tail = sol_tail[:, m_po["c_idx"]]
        R_tail = sol_tail[:, 2]
        # Period via upward crossings of C_cure
        cross = np.where((C_tail[:-1] < C_cure) & (C_tail[1:] >= C_cure))[0]
        if len(cross) >= 2:
            i1, i2 = int(cross[-2]), int(cross[-1])
            per = float(ts_tail[i2] - ts_tail[i1])
            R_bar = float(np.mean(R_tail[i1:i2]))
            C_bar = float(np.mean(C_tail[i1:i2]))
            # Floquet Lambda_T, Lambda_I
            Cl_vec = C_tail[i1:i2] ** P_NOM["l"]
            kill_avg = float(np.mean(P_NOM["delta_C"] * Cl_vec / (Cl_vec + P_NOM["eps"])))
            lam_T = P_NOM["mu_t"] * (1.0 - R_bar / P_NOM["K"]) - kill_avg
            lam_I = P_NOM["beta"] * R_bar - P_NOM["rho"] * C_bar - P_NOM["d_i"]
        else:
            per = 0.0
            lam_T = P_NOM["mu_t"] * (1.0 - R_cure / P_NOM["K"]) - P_NOM["delta_C"]
            lam_I = P_NOM["beta"] * R_cure - P_NOM["rho"] * C_cure - P_NOM["d_i"]
        tab9.append({"k": kv, "tau": tv, "C_min": float(np.min(C_tail)), "C_max": float(np.max(C_tail)),
                     "R_min": float(np.min(R_tail)), "R_max": float(np.max(R_tail)),
                     "period": per, "Lambda_T": lam_T, "Lambda_I": lam_I})
        if kv == 2 and tv in (6.0, 8.0, 10.0):
            fig5b_pts.append({"tau": tv, "C_min": float(np.min(C_tail)), "C_max": float(np.max(C_tail))})
    # Add tau = 7, 9 points for Fig 5b curve
    for tv in (5.55, 5.7, 6.5, 7.0, 9.0):
        m_po = classify_and_metrics((0.0, 0.0, R_cure + 20.0, C_cure + 20.0), tau=tv, k=2, t_end=12000.0, rtol=1e-11, atol=1e-12)
        ts_tail = np.linspace(10000.0, 12000.0, 10001)
        C_tail = np.array([float(m_po["sol"].sol(tt)[m_po["c_idx"]]) for tt in ts_tail])
        fig5b_pts.append({"tau": tv, "C_min": float(np.min(C_tail)), "C_max": float(np.max(C_tail))})
    fig5b_pts.sort(key=lambda r: r["tau"])

    # Orbit for Fig 5c: k=2, tau=8, t in [0, 260]
    m_po_5c = classify_and_metrics((0.0, 0.0, R_cure + 20.0, C_cure + 20.0), tau=8.0, k=2, t_end=2500.0)
    ts_5c = np.linspace(1800.0, 2060.0, 521)
    ys_5c = np.array([m_po_5c["sol"].sol(tt) for tt in ts_5c])
    fig5c_trace = {"t": (ts_5c - 1800.0).tolist(), "C": ys_5c[:, m_po_5c["c_idx"]].tolist(), "R": ys_5c[:, 2].tolist()}

    results["sec5_5_cycles"] = {"table8": tab8, "table9": tab9, "fig5b_pts": fig5b_pts}

    # ------------------------------------------------------------------
    # 6. Section 5.6 Beyond the Fold (Table 10, Fig 6)
    # ------------------------------------------------------------------
    print("[6/7] Computing Section 5.6 beyond-fold separatrix & Hopf cure...")
    p_13 = dict(P_NOM); p_13["K_R"] = 13000.0
    tab10 = []
    for C0_v in (600, 700, 800, 900, 1000, 1100):
        row_s = {"C0": C0_v}
        for tv, tag in [(0.0, "tau0"), (2.0, "tau2"), (3.0, "tau3")]:
            def is_cure(T0_try):
                mm = classify_and_metrics((T0_try, 0.0, 300.0, float(C0_v)), p=p_13, tau=tv, k=2, t_end=1500.0)
                return mm["T_end"] < 100.0
            lo, hi = 1800.0, 2600.0
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                if is_cure(mid):
                    lo = mid
                else:
                    hi = mid
            row_s[tag] = 0.5 * (lo + hi)
        tab10.append(row_s)

    # Fig 6a runs from (3000, 0, 300, 800)
    fig6a_runs = {}
    for tv in (0.0, 3.0, 3.5, 4.0):
        mm = classify_and_metrics((3000.0, 0.0, 300.0, 800.0), p=p_13, tau=tv, k=2, t_end=1200.0)
        ts_6 = np.linspace(0.0, 900.0, 901)
        fig6a_runs[str(tv)] = {
            "t": ts_6.tolist(),
            "T": [float(mm["sol"].sol(tt)[0]) for tt in ts_6],
            "C": [float(mm["sol"].sol(tt)[mm["c_idx"]]) for tt in ts_6],
            "t_clear": mm["t_clear"],
            "outcome": mm["outcome"],
        }
    tau35_tail_T = fig6a_runs["3.5"]["T"][500:]
    tau35_tail_C = fig6a_runs["3.5"]["C"][500:]
    beyond_cure_delays = {str(tv): classify_and_metrics((3000.0, 0.0, 300.0, 800.0), p=p_13, tau=tv, k=2, t_end=1500.0)["t_clear"]
                          for tv in (3.75, 4.0, 4.5, 5.0)}
    beyond_T0_sweep = {str(T0v): classify_and_metrics((float(T0v), 0.0, 300.0, 800.0), p=p_13, tau=4.0, k=2, t_end=1500.0)["t_clear"]
                       for T0v in range(1000, 5801, 400)}

    results["sec5_6_beyond_fold"] = {
        "table10": tab10,
        "tau35_T_range": [min(tau35_tail_T), max(tau35_tail_T)],
        "tau35_C_range": [min(tau35_tail_C), max(tau35_tail_C)],
        "beyond_cure_delays": beyond_cure_delays,
        "beyond_T0_sweep": beyond_T0_sweep,
    }

    # ------------------------------------------------------------------
    # 7. Section 5.7 Global Sensitivity (N=500 LHS, Table 11, Fig 7) & Section 5.8 (Table 12)
    # ------------------------------------------------------------------
    print("[7/7] Running N=500 LHS-PRCC & 4-model matched benchmark...")
    N_lhs = 500
    rng = np.random.default_rng(20261127)
    D_lhs = len(LHS_SPECS)
    X_lhs = np.zeros((N_lhs, D_lhs))
    for col, (pname, lo, hi) in enumerate(LHS_SPECS):
        perm = rng.permutation(N_lhs)
        u = (perm + rng.random(N_lhs)) / N_lhs
        X_lhs[:, col] = lo + u * (hi - lo)

    outcomes_lhs = []
    t_clear_lhs = []
    tau_hopf_inf_lhs = []
    for i in range(N_lhs):
        p_s = dict(P_NOM)
        for col, (pname, _, _) in enumerate(LHS_SPECS):
            p_s[pname] = float(X_lhs[i, col])
        mm = classify_and_metrics(p=p_s, tau=p_s["tau"], k=2, d_a=p_s["d_a"], t_end=1500.0, rtol=1e-7, atol=1e-10)
        outcomes_lhs.append(mm["outcome"])
        t_clear_lhs.append(mm["t_clear"])
        # Remission equilibrium at p_s (da=0 formula)
        R_c = 300.0; C_c = 500.0
        for _ in range(15):
            sr = s_R_fn(0.0, R_c, p_s)
            Mc = np.array([[p_s["mu_r"] / p_s["K_R"], p_s["rho"]], [p_s["rho"], -p_s["theta"]]])
            rc = np.array([p_s["mu_r"] * sr - p_s["d_r"], p_s["d_c"]])
            R_c, C_c = [float(v) for v in np.linalg.solve(Mc, rc)]
        a11, a22, p1, p0, q1, q0 = hopper_coeffs(R_c, C_c, p_s["K_R"], p_s)
        bq = p1**2 - 2.0 * p0 - q1**2; cq = p0**2 - q0**2
        wi = math.sqrt(0.5 * (-bq + math.sqrt(bq**2 - 4.0 * cq)))
        P_i = complex(-wi * wi + p0, p1 * wi); Q_i = complex(-q0, -q1 * wi)
        th_i = math.atan2((-Q_i / P_i).imag, (-Q_i / P_i).real)
        if th_i <= 0.0: th_i += 2.0 * math.pi
        tau_hopf_inf_lhs.append(th_i / wi)

    cure_idx = [i for i, o in enumerate(outcomes_lhs) if o == "cure" and t_clear_lhs[i] is not None]
    n_cure = len(cure_idx)
    n_escape = sum(1 for o in outcomes_lhs if o == "escape")
    n_persist = N_lhs - n_cure - n_escape

    prcc_tc, p_tc = compute_prcc(X_lhs[cure_idx], np.array([t_clear_lhs[i] for i in cure_idx]))
    prcc_cu, p_cu = compute_prcc(X_lhs, np.array([1.0 if o == "cure" else 0.0 for o in outcomes_lhs]))
    prcc_hi, p_hi = compute_prcc(X_lhs, np.array(tau_hopf_inf_lhs))

    tab11 = []
    for col, (pname, lo, hi) in enumerate(LHS_SPECS):
        tab11.append({
            "param": pname,
            "prcc_tclear": prcc_tc[col], "p_tclear": p_tc[col],
            "prcc_cure": prcc_cu[col], "p_cure": p_cu[col],
            "prcc_tauinf": prcc_hi[col], "p_tauinf": p_hi[col],
        })

    def first_below_one(sol_obj):
        t_arr = sol_obj.t
        T_arr = sol_obj.y[0]
        below = np.where(T_arr <= 1.0)[0]
        if len(below) == 0:
            ts_fine = np.linspace(float(t_arr[0]), float(t_arr[-1]), 4001)
            Tf = np.array([float(sol_obj.sol(tt)[0]) for tt in ts_fine])
            bf = np.where(Tf <= 1.0)[0]
            if len(bf) == 0:
                return None
            idx = int(bf[0])
            return float(ts_fine[0]) if idx == 0 else float(brentq(lambda tt: float(sol_obj.sol(tt)[0]) - 1.0, float(ts_fine[idx - 1]), float(ts_fine[idx]), xtol=1e-9))
        idx = int(below[0])
        return float(t_arr[0]) if idx == 0 else float(brentq(lambda tt: float(sol_obj.sol(tt)[0]) - 1.0, float(t_arr[idx - 1]), float(t_arr[idx]), xtol=1e-9))

    # 4-Model Benchmark (Section 5.8)
    # 1. Kuznetsov 1994 rescaled
    n_rve, s_rve, p_E, g_rve, m_rve, d_E = 9.3305e-3, 0.1534, 0.1245, 238.24, 2.9e-5, 0.0412
    def rhs_kuz(t, y):
        T, E = max(0.0, y[0]), max(0.0, y[1])
        return [P_NOM["mu_t"]*T*(1.0 - T/P_NOM["K"]) - n_rve*E*T,
                s_rve + p_E*E*T/(g_rve + T) - m_rve*E*T - d_E*E]
    sol_kuz = solve_ivp(rhs_kuz, (0.0, 200.0), [3200.0, 500.0], method="LSODA", rtol=1e-10, atol=1e-14, dense_output=True)
    tc_kuz = first_below_one(sol_kuz)

    # 2. Eq (2) KR->inf, tau=0
    m_no_kr = classify_and_metrics(p=p_inf, tau=0.0, k=2, t_end=600.0)
    # 3. Owens & Bozic 2021 type
    j_C, k_C = 0.140, 590.0**2
    def rhs_ob(t, y):
        T, C = max(0.0, y[0]), max(0.0, y[1])
        return [P_NOM["mu_t"]*T*(1.0 - T/P_NOM["K"]) - phi_CAR(T, C)*T,
                j_C*(T*T/(k_C + T*T))*C - P_NOM["omega"]*T*C - P_NOM["d_c"]*C]
    sol_ob = solve_ivp(rhs_ob, (0.0, 500.0), [3200.0, 500.0], method="LSODA", rtol=1e-10, atol=1e-14, dense_output=True)
    tc_ob = first_below_one(sol_ob)
    # 4. Barros 2021 CARTmath type
    k_L, r_B, g_T, e_M, a_M, K_M, d_M, w_B = 6.2e-4, 0.26, 45.0, 0.025, 0.08, 120.0, 0.0020, 6.8e-5
    def rhs_cm(t, y):
        T, CT, CM = max(0.0, y[0]), max(0.0, y[1]), max(0.0, y[2])
        return [P_NOM["mu_t"]*T*(1.0 - T/P_NOM["K"]) - k_L*CT*T,
                r_B*(T/(g_T + T))*CT - (P_NOM["d_c"] + e_M + w_B*T)*CT + a_M*(T/(K_M + T))*CM,
                e_M*CT - d_M*CM - a_M*(T/(K_M + T))*CM]
    sol_cm = solve_ivp(rhs_cm, (0.0, 500.0), [3200.0, 500.0, 0.0], method="LSODA", rtol=1e-10, atol=1e-14, dense_output=True)
    tc_cm = first_below_one(sol_cm)

    m_eq2_0 = classify_and_metrics(tau=0.0, k=2, t_end=600.0)
    m_eq2_4 = classify_and_metrics(tau=4.0, k=2, t_end=600.0)

    tab12 = [
        {"model": "Type of Kuznetsov et al. (1994)", "T_max": float(np.max(sol_kuz.y[0])), "C_max": float(np.max(sol_kuz.y[1])), "t_clear": tc_kuz, "late": f"E(200)={sol_kuz.y[1,-1]:.2f}"},
        {"model": "Eq. (2) with KR->inf, tau=0", "T_max": m_no_kr["T_max"], "C_max": m_no_kr["C_max"], "t_clear": m_no_kr["t_clear"], "late": f"C(500)={m_no_kr['sol'].sol(500.0)[m_no_kr['c_idx']]:.2f}"},
        {"model": "Type of Owens and Bozic (2021)", "T_max": float(np.max(sol_ob.y[0])), "C_max": float(np.max(sol_ob.y[1])), "t_clear": tc_ob, "late": f"C(500)={sol_ob.y[1,-1]:.2f}"},
        {"model": "Type of Barros et al. (2021)", "T_max": float(np.max(sol_cm.y[0])), "C_max": float(np.max(sol_cm.y[1])), "t_clear": tc_cm, "late": f"CT={sol_cm.y[1,-1]:.2f}, CM={sol_cm.y[2,-1]:.2f}, T(500)={sol_cm.y[0,-1]:.2f}"},
        {"model": "Eq. (2), tau=0", "T_max": m_eq2_0["T_max"], "C_max": m_eq2_0["C_max"], "t_clear": m_eq2_0["t_clear"], "late": f"C(500)={m_eq2_0['sol'].sol(500.0)[m_eq2_0['c_idx']]:.2f}"},
        {"model": "Eq. (2), tau=4 d, k=2", "T_max": m_eq2_4["T_max"], "C_max": m_eq2_4["C_max"], "t_clear": m_eq2_4["t_clear"], "late": f"C(500)={m_eq2_4['sol'].sol(500.0)[m_eq2_4['c_idx']]:.2f}"},
    ]

    tc_list = [t_clear_lhs[i] for i in cure_idx]
    results["sec5_7_prcc"] = {
        "N": N_lhs, "n_cure": n_cure, "n_escape": n_escape, "n_persist": n_persist,
        "t_clear_median": float(np.median(tc_list)), "t_clear_min": float(np.min(tc_list)), "t_clear_max": float(np.max(tc_list)),
        "tau_inf_median": float(np.median(tau_hopf_inf_lhs)), "tau_inf_min": float(np.min(tau_hopf_inf_lhs)), "tau_inf_max": float(np.max(tau_hopf_inf_lhs)),
        "table11": tab11,
    }
    results["sec5_8_benchmark"] = tab12

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} cleanly.")

    # ==================================================================
    # PUBLICATION VECTOR FIGURES (Fig2..Fig7 PDF + 240 DPI PNG previews)
    # ==================================================================
    def save_fig(fig, num):
        pdf_p = FIGS_DIR / f"Fig{num}.pdf"
        fig.savefig(pdf_p, bbox_inches="tight", dpi=300)
        if ("ipykernel" in sys.modules) or ("google.colab" in sys.modules):
            png_p = FIGS_DIR / f"Fig{num}.png"
            fig.savefig(png_p, bbox_inches="tight", dpi=220)
            plt.show()
            try:
                from IPython.display import HTML, Image, display
                display(Image(filename=str(png_p)))
                b64 = base64.b64encode(png_p.read_bytes()).decode("ascii")
                display(HTML(f'<img src="data:image/png;base64,{b64}" style="max-width:100%;"/>'))
            except Exception:
                pass
        plt.close(fig)
        print(f"Saved {pdf_p}")

    # --- Fig 2: Fold and bottleneck ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)
    Ts_g = np.linspace(1500.0, 3600.0, 220)
    ax1.axvspan(W_a, W_b, color="#e2e8f0", alpha=0.85, zorder=0)
    ax1.axhline(0.0, color="#64748b", lw=0.7, zorder=1)
    for lbl, kr_v, ls, col in [
        (r"$K_R = \infty$", math.inf, "-", "#1f77b4"),
        (r"$K_R = 25{,}000$", 25000.0, "--", "#0f766e"),
        (r"$K_R = K_R^{\mathrm{fold}}$", KR_fold, "-.", "#d97706"),
        (r"$K_R = 13{,}000$", 13000.0, ":", "#b91c1c"),
    ]:
        ax1.plot(Ts_g, [1000.0 * g_fn(float(t), kr_v) for t in Ts_g], ls=ls, color=col, label=lbl)
    ax1.text(2575.0, 1.35, r"$W$", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(1500, 3600); ax1.set_ylim(-8.5, 2.2)
    ax1.set_xlabel("Tumour burden $T$ (cells)")
    ax1.set_ylabel(r"$10^3 g(T;\mu_t,K_R)$ ($\mathrm{d}^{-1}$)")
    ax1.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax1.text(-0.18, 1.04, "a", transform=ax1.transAxes, fontsize=10, fontweight="bold")

    ts_b = np.linspace(0.0, 920.0, 461)
    for lbl, kr_v, ls, col in [
        (r"$\infty$", math.inf, "-", "#1f77b4"),
        ("35,000", 35000.0, "--", "#475569"),
        ("25,000", 25000.0, "-.", "#0f766e"),
        ("20,000", 20000.0, (0, (3, 1, 1, 1)), "#d97706"),
        ("17,000", 17000.0, ":", "#b91c1c"),
    ]:
        p_b = dict(P_NOM); p_b["K_R"] = kr_v
        mb = classify_and_metrics(p=p_b, tau=0.0, k=2, t_end=950.0)
        ax2.plot(ts_b, [float(mb["sol"].sol(tt)[0]) for tt in ts_b], ls=ls, color=col, label=lbl)
    ax2.set_xlim(0, 920); ax2.set_ylim(0, 3700)
    ax2.set_xlabel("Time (d)"); ax2.set_ylabel("Tumour burden $T$ (cells)")
    ax2.legend(title=r"$K_R$ (cells)", loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cbd5e1", title_fontsize=7.3)
    ax2.text(-0.18, 1.04, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")
    save_fig(fig, 2)

    # --- Fig 3: Effect of delay ---
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
    styles_3 = [("0", r"$\tau = 0\ \mathrm{d}$", "-", "#1f77b4"), ("3", r"$\tau = 3\ \mathrm{d}$", "--", "#0f766e"), ("4", r"$\tau = 4\ \mathrm{d}$", "-.", "#b91c1c")]
    for key_t, lbl, ls, col in styles_3:
        d3 = traj_fig3[key_t]
        ax_a.plot(d3["t"], d3["T"], ls=ls, color=col, label=lbl)
        ax_b.plot(d3["t"], d3["C"], ls=ls, color=col, label=lbl)
        ax_c.semilogy(d3["t"], np.maximum(1.0, d3["R"]), ls=ls, color=col, label=lbl)
    ax_a.set_xlim(0, 460); ax_a.set_ylim(0, 4050); ax_a.set_xlabel("Time (d)"); ax_a.set_ylabel("Tumour burden $T$ (cells)")
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_a.text(-0.20, 1.04, "a", transform=ax_a.transAxes, fontsize=10, fontweight="bold")

    ax_b.set_xlim(0, 460); ax_b.set_ylim(150, 1220); ax_b.set_xlabel("Time (d)"); ax_b.set_ylabel("CAR T cells $C$ (cells)")
    ax_b.text(-0.20, 1.04, "b", transform=ax_b.transAxes, fontsize=10, fontweight="bold")

    ax_c.set_xlim(0, 460); ax_c.set_ylim(30, 2200); ax_c.set_xlabel("Time (d)"); ax_c.set_ylabel("Support cells $R$ (cells)")
    ax_c.text(-0.20, 1.04, "c", transform=ax_c.transAxes, fontsize=10, fontweight="bold")

    Ts_f = np.linspace(0.0, 3600.0, 37)
    for kv, ls, col in [(2, "-", "#1f77b4"), (4, "--", "#0f766e"), (8, "-.", "#b91c1c")]:
        ax_d.plot(Ts_f, [tau_fib_for(float(tt), kv, 25000.0)[0] for tt in Ts_f], ls=ls, color=col, label=f"$k = {kv}$")
    ax_d.set_xlim(0, 3600); ax_d.set_ylim(2.4, 5.75)
    ax_d.set_xlabel("Frozen burden $T$ (cells)"); ax_d.set_ylabel(r"Threshold $\tau_{\mathrm{fib}}$ (d)")
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_d.text(-0.20, 1.04, "d", transform=ax_d.transAxes, fontsize=10, fontweight="bold")
    save_fig(fig, 3)

    # --- Fig 4: Outcome map & Escape ---
    fig = plt.figure(figsize=(7.2, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
    ax_4a = fig.add_subplot(gs[0, :])
    ax_4b = fig.add_subplot(gs[1, 0])
    ax_4c = fig.add_subplot(gs[1, 1])

    grid_tc = np.full((len(ks_map), len(taus_map)), np.nan)
    esc_mask = np.zeros((len(ks_map), len(taus_map)), dtype=bool)
    for r_idx, row in enumerate(map_tau_k):
        for c_idx_m, run in enumerate(row["runs"]):
            if run["outcome"] == "cure" and run["t_clear"] is not None:
                grid_tc[r_idx, c_idx_m] = run["t_clear"]
            elif run["outcome"] == "escape":
                esc_mask[r_idx, c_idx_m] = True

    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#f8fafc")
    im = ax_4a.imshow(grid_tc, aspect="auto", origin="lower", cmap=cmap, vmin=80, vmax=440)
    # Overlay hatched escape cells
    for r_i in range(len(ks_map)):
        for c_i in range(len(taus_map)):
            if esc_mask[r_i, c_i]:
                ax_4a.add_patch(plt.Rectangle((c_i - 0.5, r_i - 0.5), 1.0, 1.0, facecolor="none", edgecolor="#991b1b", hatch="///", lw=0.4))
    cbar = fig.colorbar(im, ax=ax_4a, pad=0.02, aspect=18)
    cbar.set_label("Clearance time (d)")
    ax_4a.set_xticks(range(0, 33, 4)); ax_4a.set_xticklabels([f"{taus_map[i]:g}" for i in range(0, 33, 4)])
    ax_4a.set_yticks(range(len(ks_map))); ax_4a.set_yticklabels([str(kv) for kv in ks_map])
    ax_4a.set_xlabel(r"Mean delay $\tau$ (d)"); ax_4a.set_ylabel("Stages $k$")
    ax_4a.text(0.99, 1.04, "hatched: escape", transform=ax_4a.transAxes, ha="right", fontsize=7.6, color="#991b1b", fontweight="bold")
    ax_4a.text(-0.07, 1.04, "a", transform=ax_4a.transAxes, fontsize=10, fontweight="bold")

    cure_x, cure_y, esc_x, esc_y = [], [], [], []
    for row in map_tau_T0:
        t0v = row["T0"]
        for run in row["runs"]:
            if run["outcome"] == "cure":
                cure_x.append(run["tau"]); cure_y.append(t0v)
            else:
                esc_x.append(run["tau"]); esc_y.append(t0v)
    ax_4b.scatter(cure_x, cure_y, s=11, c="#1d4ed8", marker="o", label="cure", alpha=0.85)
    ax_4b.scatter(esc_x, esc_y, s=13, c="#b91c1c", marker="x", lw=1.0, label="escape")
    ax_4b.set_xlim(-0.3, 8.3); ax_4b.set_ylim(1400, 5800)
    ax_4b.set_xlabel(r"Mean delay $\tau$ (d), $k = 2$"); ax_4b.set_ylabel("Initial burden $T_0$ (cells)")
    ax_4b.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_4b.text(-0.20, 1.04, "b", transform=ax_4b.transAxes, fontsize=10, fontweight="bold")

    ax_4c.semilogy(fig4c_trace["t"], np.maximum(1e-2, fig4c_trace["T"]), "-", color="#1d4ed8", label="$T$")
    ax_4c.semilogy(fig4c_trace["t"], np.maximum(1e-2, fig4c_trace["R"]), "--", color="#15803d", label="$R$")
    ax_4c.semilogy(fig4c_trace["t"], np.maximum(1e-2, fig4c_trace["C"]), "-.", color="#b91c1c", label="$C$")
    ax_4c.set_xlim(0, 320); ax_4c.set_ylim(1e-2, 1.5e4)
    ax_4c.set_xlabel("Time (d)"); ax_4c.set_ylabel(r"Cells ($k=4$, $\tau=4\ \mathrm{d}$)")
    ax_4c.legend(loc="lower left", ncol=3, frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_4c.text(-0.20, 1.04, "c", transform=ax_4c.transAxes, fontsize=10, fontweight="bold")
    save_fig(fig, 4)

    # --- Fig 5: Remission Hopf ---
    fig, (ax_5a, ax_5b, ax_5c) = plt.subplots(1, 3, figsize=(7.4, 2.65), constrained_layout=True)
    ks_5a = [2, 3, 4, 8, 16, 32]
    ax_5a.axhline(hopf_res["rfde"]["tau"], ls="--", color="#475569", label="discrete delay")
    ax_5a.plot(ks_5a, [hopf_res["by_k"][str(kv)]["tau"] for kv in ks_5a], "o-", color="#1d4ed8", ms=4.2)
    ax_5a.set_xscale("log", base=2); ax_5a.set_xticks(ks_5a); ax_5a.set_xticklabels([str(k) for k in ks_5a])
    ax_5a.set_ylim(3.55, 5.75); ax_5a.set_xlabel("Number of stages $k$"); ax_5a.set_ylabel(r"Hopf threshold $\tau_{\mathrm{Hopf}}^-$ (d)")
    ax_5a.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_5a.text(-0.25, 1.04, "a", transform=ax_5a.transAxes, fontsize=10, fontweight="bold")

    # 5b
    ts_nf = np.linspace(tau_h2, 6.4, 80)
    nf_hi = [C_cure + 2.0 * qC_2 * math.sqrt(-dRe_2 * (tv - tau_h2) / (w_2 * l1_2)) for tv in ts_nf]
    nf_lo = [C_cure - 2.0 * qC_2 * math.sqrt(-dRe_2 * (tv - tau_h2) / (w_2 * l1_2)) for tv in ts_nf]
    ax_5b.plot([3.0, tau_h2], [C_cure, C_cure], "-", color="#0f172a")
    ax_5b.plot([tau_h2, 10.2], [C_cure, C_cure], ":", color="#0f172a", lw=0.9)
    ax_5b.plot(ts_nf, nf_hi, "--", color="#b91c1c", label="normal form")
    ax_5b.plot(ts_nf, nf_lo, "--", color="#b91c1c")
    ax_5b.plot([r["tau"] for r in fig5b_pts], [r["C_max"] for r in fig5b_pts], "o", color="#1d4ed8", ms=3.5, label="computed")
    ax_5b.plot([r["tau"] for r in fig5b_pts], [r["C_min"] for r in fig5b_pts], "o", color="#1d4ed8", ms=3.5)
    ax_5b.set_xlim(3.0, 10.5); ax_5b.set_ylim(-50, 1950)
    ax_5b.set_xlabel(r"Mean delay $\tau$ (d), $k=2$"); ax_5b.set_ylabel("Extrema of $C$ (cells)")
    ax_5b.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_5b.text(-0.27, 1.04, "b", transform=ax_5b.transAxes, fontsize=10, fontweight="bold")

    ax_5c.semilogy(fig5c_trace["t"], np.maximum(0.4, fig5c_trace["C"]), "-", color="#b91c1c", label="$C$")
    ax_5c.semilogy(fig5c_trace["t"], np.maximum(0.4, fig5c_trace["R"]), "--", color="#15803d", label="$R$")
    ax_5c.set_xlim(0, 260); ax_5c.set_ylim(0.3, 1.5e4)
    ax_5c.set_xlabel("Time (d)"); ax_5c.set_ylabel(r"Cells ($k=2$, $\tau=8\ \mathrm{d}$)")
    ax_5c.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_5c.text(-0.27, 1.04, "c", transform=ax_5c.transAxes, fontsize=10, fontweight="bold")
    save_fig(fig, 5)

    # --- Fig 6: Beyond the fold ---
    fig = plt.figure(figsize=(7.2, 4.9), constrained_layout=True)
    gs6 = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    ax_6a = fig.add_subplot(gs6[0, :])
    ax_6b = fig.add_subplot(gs6[1, 0])
    ax_6c = fig.add_subplot(gs6[1, 1])

    for tv, ls, col in [("0.0", "-", "#1f77b4"), ("3.0", "-.", "#0f766e"), ("3.5", "--", "#1e293b"), ("4.0", ":", "#b91c1c")]:
        d6 = fig6a_runs[tv]
        ax_6a.plot(d6["t"], d6["T"], ls=ls, color=col, label=rf"$\tau={float(tv):g}\ \mathrm{{d}}$")
    ax_6a.set_xlim(0, 900); ax_6a.set_ylim(-100, 4200)
    ax_6a.set_xlabel("Time (d)"); ax_6a.set_ylabel("Tumour burden $T$ (cells)")
    ax_6a.legend(loc="upper right", ncol=4, frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_6a.text(-0.08, 1.04, "a", transform=ax_6a.transAxes, fontsize=10, fontweight="bold")

    ts_eig = np.linspace(0.2, 8.5, 42)
    for kv, ls, col in [(1, "-", "#1f77b4"), (2, "--", "#0f766e"), (4, "-.", "#d97706"), (8, ":", "#b91c1c")]:
        ax_6b.plot(ts_eig, [1000.0 * max_re_coex(float(tv), kv, T_coex_13, R_coex_13, C_coex_13, 13000.0) for tv in ts_eig], ls=ls, color=col, label=f"$k={kv}$")
    ax_6b.axhline(0.0, color="#64748b", lw=0.7)
    ax_6b.set_xlim(0, 8.5); ax_6b.set_ylim(-15, 32)
    ax_6b.set_xlabel(r"Mean delay $\tau$ (d)"); ax_6b.set_ylabel(r"$10^3 \max \mathrm{Re}\,\lambda$ ($\mathrm{d}^{-1}$)")
    ax_6b.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_6b.text(-0.20, 1.04, "b", transform=ax_6b.transAxes, fontsize=10, fontweight="bold")

    c0s_6 = [r["C0"] for r in tab10]
    for tag, lbl, ls, col in [("tau0", r"$\tau=0\ \mathrm{d}$", "-", "#475569"), ("tau2", r"$\tau=2\ \mathrm{d}$", "--", "#1d4ed8"), ("tau3", r"$\tau=3\ \mathrm{d}$", "-.", "#b91c1c")]:
        ax_6c.plot(c0s_6, [r[tag] for r in tab10], ls=ls, marker="o", ms=3.5, color=col, label=lbl)
    ax_6c.set_xlim(560, 1140); ax_6c.set_ylim(2070, 2245)
    ax_6c.set_xlabel(r"Dose $C_0$ (cells)"); ax_6c.set_ylabel(r"Critical burden $T_{\mathrm{sep}}$ (cells)")
    ax_6c.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")
    ax_6c.text(-0.20, 1.04, "c", transform=ax_6c.transAxes, fontsize=10, fontweight="bold")
    save_fig(fig, 6)

    # --- Fig 7: PRCC ---
    fig, axs7 = plt.subplots(1, 3, figsize=(7.3, 3.0), sharey=True, constrained_layout=True)
    y_pos = np.arange(len(tab11))
    param_tex = [r"$\delta_C$", r"$\rho$", r"$\mu_r$", r"$\mu_t$", r"$s$", r"$\tau$", r"$K_R$", r"$\theta$", r"$d_a$"]
    specs_7 = [
        (axs7[0], "a", "Clearance time", "prcc_tclear", "p_tclear"),
        (axs7[1], "b", "Cure (yes/no)", "prcc_cure", "p_cure"),
        (axs7[2], "c", r"Hopf threshold $\tau_{\mathrm{Hopf}}^*(\infty)$", "prcc_tauinf", "p_tauinf"),
    ]
    for ax, p_lbl, title_txt, val_k, p_k in specs_7:
        ax.axvline(0.0, color="#0f172a", lw=0.7)
        for idx, row in enumerate(tab11):
            v = row[val_k]; pv = row[p_k]
            sig = pv < 0.01
            ax.barh(idx, v, height=0.62, color=("#1d4ed8" if sig else "none"), edgecolor="#1d4ed8", lw=0.9)
        ax.invert_yaxis()
        ax.set_xlim(-1.08, 1.08)
        ax.set_xticks([-1, 0, 1])
        ax.set_xlabel("PRCC")
        ax.set_title(title_txt, pad=12, fontsize=8.4)
        ax.text(-0.08, 1.06, p_lbl, transform=ax.transAxes, fontsize=10, fontweight="bold")
    axs7[0].set_yticks(y_pos); axs7[0].set_yticklabels(param_tex)
    save_fig(fig, 7)

    print(f"All ratio-form computations and figures completed in {time.time() - t0_all:.2f}s.")


if __name__ == "__main__":
    main()
