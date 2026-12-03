"""
================================================================================
COLAB MASTER SUITE — JOURNAL OF MATHEMATICAL BIOLOGY (JMB) FLAGSHIP MANUSCRIPT
================================================================================
Manuscript: Homeostatic Compactification, Distributed Mitotic Cascades, and
            Non-Adiabatic Ghost-Bottleneck Bypass in Fractional-Avidity
            Cellular Immunotherapy Dynamics

Exact 1-to-1 Correspondence:
- 100% Autonomous Compactified Erlang-k Cascade ODE (Eq. 2.2) & Discrete-Delay
  Banach-Space RFDE (Eq. 2.4) — nesting the uncompactified instantaneous 4D ODE
  as the exact singular limit (tau -> 0+, K_R -> inf, theta_I -> 0).
- Stage 1: 21/21 Pure-Python Non-Tautological Unit Tests (Theorems 1-7, V1-V7, Props 1-3, Comp Props 1 & 5).
- Stage 2: Live Console Reproduction of Manuscript Tables 3, 4, 5, 6 (Pre-Existing Model Validation), 7, 8A, 8B, 9, 10, 11.
- Stage 3: Dedicated Paper 1 Springer JMB Publication Figures (Triple Inline Display):
           * Fig 1   : Model Computation & Verification at Equilibrium (2x2)
           * Fig 2A  : 1D Single-Parameter Perturbation Sweeps (4x4, all 16 params)
           * Fig 2B  : 2D Pairwise Combinatorial Perturbation Atlas (28-graph matrix)
           * Fig 2C  : Local State-Space Perturbations Around Critical Equilibria (1x3)
           * Fig 3   : 3D & 2D Separatrix Manifold Atlas & Folklore Foliation Sheets (2x2)
           * Fig 4   : Delay, Support-Fold, Hopf Bifurcation & PRCC Atlas (2x3)
- Stage 4: Interactive Colab `ipywidgets` Playground with 5 Dynamical Presets.
================================================================================
"""

import base64
import cmath
import math
import os
import random
import sys
import time
import unittest

# ==============================================================================
# 1. NOMINAL TABLE 1 AUTONOMOUS PARAMETER DICTIONARY (P_NOM_JMB)
# ==============================================================================
P_NOM_JMB = {
    # Original 16 Baseline Parameters (100% preserved from baseline 4D ODE)
    "mu_t": 0.1510,       # Intrinsic logistic target proliferation rate [d^-1]
    "K": 5900.0,          # Solid-niche target carrying capacity [cells/RVE]
    "s": 0.3050,          # Steric target-to-effector avidity crowding ratio [-]
    "l": 1.2910,          # Cooperative immune-synapse Hill exponent [-]
    "eps": 1.0e-12,       # Microscopic single-synapse regularization floor [cells^l]
    "delta_I": 0.2700,    # Maximum per-target endogenous cytolytic rate [d^-1]
    "mu_i": 0.0050,       # Antigen-stimulated endogenous I proliferation rate [d^-1]
    "alpha_i": 2.019e-7,  # Half-saturation clustering constant for I [d^-2]
    "d_i": 0.0200,        # Natural turnover rate of endogenous effectors I [d^-1]
    "mu_r": 0.3200,       # Maximal stromal/regulatory R expansion rate [d^-1]
    "alpha_r": 3.0e-7,    # Half-saturation clustering constant for R [d^-2]
    "d_r": 0.0200,        # Baseline turnover rate of support compartment R [d^-1]
    "beta": 2.0e-5,       # Asymmetric R <-> I cross-modulation coefficient [cell^-1 d^-1]
    "delta_C": 0.2700,    # Maximum per-target engineered effector killing rate [d^-1]
    "rho": 6.0e-4,        # Bilinear effector stimulation & I,R clearance [cell^-1 d^-1]
    "omega": 3.0e-5,      # Target-induced effector exhaustion rate [cell^-1 d^-1]
    "d_c": 0.0293,        # Natural effector apoptosis/contraction rate [d^-1]
    "theta": 3.0e-4,      # Activation-induced fratricide / AICD rate [cell^-1 d^-1]
    # Upgrade #2: Intrinsic Homeostatic Niche Compactification
    "K_R": 25000.0,       # Stromal cytokine/niche carrying capacity [cells/RVE]
    "theta_I": 2.0e-5,    # Endogenous lymphocyte quadratic self-crowding [cell^-1 d^-1]
    # Upgrade #3: Distributed Erlang-k / Discrete-RFDE Mitotic Expansion Cascade
    "tau": 2.50,          # Mean blastogenesis + mitotic division transit lag [d]
    "k_erlang": 2,        # Number of sequential Erlang mitotic stages [-]
    "d_a": 0.0000,        # Per-capita apoptosis rate during mitotic transit [d^-1]
}

LHS_SENSITIVITY_SPECS = [
    ("mu_t", 0.120, 0.180),
    ("delta_C", 0.220, 0.340),
    ("s", 0.230, 0.380),
    ("rho", 0.00045, 0.00075),
    ("theta", 0.00022, 0.00038),
    ("mu_r", 0.250, 0.400),
    ("K_R", 16500.0, 35000.0),
    ("tau", 0.50, 5.00),
    ("d_a", 0.000, 0.030),
]


# ==============================================================================
# 2. FRACTIONAL-AVIDITY MODULES & AUTONOMOUS ODE / RFDE VECTOR FIELDS
# ==============================================================================
def phi_I(T, I, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Tl, Il = max(0.0, T) ** l, max(0.0, I) ** l
    return p["delta_I"] * Il / (p["s"] * Tl + Il + eps)


def phi_CAR(T, C, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Tl, Cl = max(0.0, T) ** l, max(0.0, C) ** l
    return p["delta_C"] * Cl / (p["s"] * Tl + Cl + eps)


def phi_IT2(T, I, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Tl, Il = max(0.0, T) ** l, max(0.0, I) ** l
    return (p["delta_I"] * Il / (Tl + Il + eps)) ** 2


def phi_RT2(T, R, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Tl, Rl = max(0.0, T) ** l, max(0.0, R) ** l
    return (p["delta_C"] * Rl / (Tl + Rl + eps)) ** 2


def rhs_4d(t, x, p=P_NOM_JMB):
    """Autonomous instantaneous-recruitment 4D limit (tau -> 0+)."""
    T, I, R, C = max(0.0, x[0]), max(0.0, x[1]), max(0.0, x[2]), max(0.0, x[3])
    pI = phi_I(T, I, p)
    pC = phi_CAR(T, C, p)
    pIT2 = phi_IT2(T, I, p)
    pRT2 = phi_RT2(T, R, p)

    dT = p["mu_t"] * T * (1.0 - (T + I + R) / p["K"]) - (pI + pC) * T
    dI = (
        p["mu_i"] * (pIT2 / (pIT2 + p["alpha_i"])) * I
        - p["theta_I"] * I * I
        + p["beta"] * I * R
        - p["rho"] * I * C
        - p["d_i"] * I
    )
    inv_KR = 0.0 if math.isinf(p["K_R"]) else (p["mu_r"] / p["K_R"])
    dR = (
        p["mu_r"] * (pRT2 / (pRT2 + p["alpha_r"])) * R
        - inv_KR * R * R
        - p["beta"] * I * R
        - p["rho"] * C * R
        - p["d_r"] * R
    )
    dC = p["rho"] * (I + R) * C - p["omega"] * T * C - p["d_c"] * C - p["theta"] * C * C
    return [dT, dI, dR, dC]


def rhs_erlang(t, z, p=P_NOM_JMB, tau=None, k=None):
    """Autonomous compactified (4 + k)D Erlang-k cascade ODE (Eq. 2.2)."""
    tau_v = p["tau"] if tau is None else tau
    k_v = p["k_erlang"] if k is None else k
    T, I, R = max(0.0, z[0]), max(0.0, z[1]), max(0.0, z[2])

    if tau_v <= 0.0 or k_v == 0:
        C = max(0.0, z[3 + k_v] if len(z) > 4 else z[3])
        f4 = rhs_4d(t, [T, I, R, C], p)
        if len(z) > 4:
            return [f4[0], f4[1], f4[2]] + [0.0] * k_v + [f4[3]]
        return f4

    A = [max(0.0, z[3 + j]) for j in range(k_v)]
    C = max(0.0, z[3 + k_v])

    pI = phi_I(T, I, p)
    pC = phi_CAR(T, C, p)
    pIT2 = phi_IT2(T, I, p)
    pRT2 = phi_RT2(T, R, p)

    dT = p["mu_t"] * T * (1.0 - (T + I + R) / p["K"]) - (pI + pC) * T
    dI = (
        p["mu_i"] * (pIT2 / (pIT2 + p["alpha_i"])) * I
        - p["theta_I"] * I * I
        + p["beta"] * I * R
        - p["rho"] * I * C
        - p["d_i"] * I
    )
    inv_KR = 0.0 if math.isinf(p["K_R"]) else (p["mu_r"] / p["K_R"])
    dR = (
        p["mu_r"] * (pRT2 / (pRT2 + p["alpha_r"])) * R
        - inv_KR * R * R
        - p["beta"] * I * R
        - p["rho"] * C * R
        - p["d_r"] * R
    )

    r_tau = float(k_v) / tau_v
    d_a = p.get("d_a", 0.0)
    stim = p["rho"] * (I + R) * C

    dA = [0.0] * k_v
    dA[0] = stim - (r_tau + d_a) * A[0]
    for j in range(1, k_v):
        dA[j] = r_tau * A[j - 1] - (r_tau + d_a) * A[j]
    dC = r_tau * A[-1] - p["omega"] * T * C - p["d_c"] * C - p["theta"] * C * C
    return [dT, dI, dR] + dA + [dC]


def rk4_step(f, z, dt, t=0.0):
    k1 = f(t, z)
    z2 = [max(0.0, z[i] + 0.5 * dt * k1[i]) for i in range(len(z))]
    k2 = f(t + 0.5 * dt, z2)
    z3 = [max(0.0, z[i] + 0.5 * dt * k2[i]) for i in range(len(z))]
    k3 = f(t + 0.5 * dt, z3)
    z4 = [max(0.0, z[i] + dt * k3[i]) for i in range(len(z))]
    k4 = f(t + dt, z4)
    return [
        max(0.0, z[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        for i in range(len(z))
    ]


# ==============================================================================
# 3. ANALYTICAL EQUILIBRIA, FOLD, HOPF ATLAS, & KUZNETSOV l_1 NORMAL FORM
# ==============================================================================
def solve_RC_given_T(T, K_R, p=P_NOM_JMB):
    """Quasi-steady (R_qs(T; K_R), C_qs(T; K_R)) on M_I = {I = 0}."""
    R0 = (p["d_c"] + p["omega"] * T) / p["rho"]
    inv_KR = 0.0 if math.isinf(K_R) else (p["mu_r"] / K_R)
    denom = p["rho"] + inv_KR * (p["theta"] / p["rho"])
    C = 490.0
    for _ in range(35):
        R = R0 + (p["theta"] / p["rho"]) * C
        pRT2 = phi_RT2(T, R, p)
        sat = pRT2 / (pRT2 + p["alpha_r"])
        C = (p["mu_r"] * sat - p["d_r"] - inv_KR * R0) / denom
    R = R0 + (p["theta"] / p["rho"]) * C
    return R, C


def compute_six_macroscopic_equilibria(p=P_NOM_JMB):
    """Computes exact coordinates of all 6 macroscopic equilibria in Table 3."""
    K, K_R = p["K"], p["K_R"]
    E0 = [0.0, 0.0, 0.0, 0.0]
    E_esc = [K, 0.0, 0.0, 0.0]

    R_hom = K_R * (1.0 - p["d_r"] / p["mu_r"])
    for _ in range(15):
        pRT2 = phi_RT2(0.0, R_hom, p)
        sat = pRT2 / (pRT2 + p["alpha_r"])
        f_val = p["mu_r"] * sat - (p["mu_r"] / K_R) * R_hom - p["d_r"]
        h = 1.0e-6
        pRT2_h = phi_RT2(0.0, R_hom + h, p)
        df = (p["mu_r"] * (pRT2_h / (pRT2_h + p["alpha_r"])) - (p["mu_r"] / K_R) * (R_hom + h) - p["d_r"] - f_val) / h
        R_hom -= f_val / df
    E_hom = [0.0, 0.0, R_hom, 0.0]

    R_tr = 17.00
    for _ in range(25):
        T_tr = K - R_tr
        pRT2 = phi_RT2(T_tr, R_tr, p)
        f_val = p["mu_r"] * (pRT2 / (pRT2 + p["alpha_r"])) - (p["mu_r"] / K_R) * R_tr - p["d_r"]
        h = 1.0e-8
        pRT2_h = phi_RT2(K - (R_tr + h), R_tr + h, p)
        f_h = p["mu_r"] * (pRT2_h / (pRT2_h + p["alpha_r"])) - (p["mu_r"] / K_R) * (R_tr + h) - p["d_r"]
        R_tr -= f_val / ((f_h - f_val) / h)
    E_TR = [K - R_tr, 0.0, R_tr, 0.0]

    I_ir, R_ir = 8853.6, 9603.6
    for _ in range(15):
        pIT2 = phi_IT2(0.0, I_ir, p)
        pRT2 = phi_RT2(0.0, R_ir, p)
        f1 = p["mu_i"] * (pIT2 / (pIT2 + p["alpha_i"])) - p["theta_I"] * I_ir + p["beta"] * R_ir - p["d_i"]
        f2 = p["mu_r"] * (pRT2 / (pRT2 + p["alpha_r"])) - (p["mu_r"] / K_R) * R_ir - p["beta"] * I_ir - p["d_r"]
        det = p["theta_I"] * (p["mu_r"] / K_R) + p["beta"] ** 2
        I_ir += (-(p["mu_r"] / K_R) * (-f1) - p["beta"] * (-f2)) / det
        R_ir += (p["beta"] * (-f1) - p["theta_I"] * (-f2)) / det
    E_IR = [0.0, I_ir, R_ir, 0.0]

    R_c, C_c = solve_RC_given_T(0.0, K_R, p)
    E_cure = [0.0, 0.0, R_c, C_c]

    return {
        "E0": E0,
        "E_esc": E_esc,
        "E_hom": E_hom,
        "E_TR": E_TR,
        "E_IR": E_IR,
        "E_cure": E_cure,
    }


def g_of_T(T, K_R, p=P_NOM_JMB):
    """Per-capita target slow residual g(T; mu_t, K_R) (Eq. 4.1)."""
    R, C = solve_RC_given_T(T, K_R, p)
    pC = phi_CAR(T, C, p)
    return p["mu_t"] * (1.0 - (T + R) / p["K"]) - pC, R, C


def max_g_on_MI(K_R, p=P_NOM_JMB):
    a, b = 2200.0, 2950.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(45):
        c, d = b - gr * (b - a), a + gr * (b - a)
        if g_of_T(c, K_R, p)[0] > g_of_T(d, K_R, p)[0]:
            b = d
        else:
            a = c
    Tm = 0.5 * (a + b)
    gm, Rm, Cm = g_of_T(Tm, K_R, p)
    return gm, Tm, Rm, Cm


def find_KR_fold(p=P_NOM_JMB):
    """Bisects exact critical support fold capacity K_R^fold (Theorem 5)."""
    lo, hi = 6000.0, 80000.0
    if max_g_on_MI(hi, p)[0] > 0.0:
        return math.inf, 2600.0, 420.0, 485.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if max_g_on_MI(mid, p)[0] > 0.0:
            lo = mid
        else:
            hi = mid
    K_R_fold = 0.5 * (lo + hi)
    _, Tf, Rf, Cf = max_g_on_MI(K_R_fold, p)
    return K_R_fold, Tf, Rf, Cf


def ghost_bottleneck_metrics(K_R, p=P_NOM_JMB):
    """Computes T*, g(T*), B_1D, Cauchy whole-line asymptote, and W_85 quadrature (Table 4)."""
    gm, Ts, _, _ = max_g_on_MI(K_R, p)
    h = 0.5
    g_p = g_of_T(Ts + h, K_R, p)[0]
    g_m = g_of_T(Ts - h, K_R, p)[0]
    d2g = (g_p - 2.0 * gm + g_m) / (h * h)
    B_1D = 0.5 * abs(d2g)
    T_cauchy = math.pi / (Ts * math.sqrt(B_1D * abs(gm))) if gm < -1e-14 else math.inf

    w_lo, w_hi, n_q = 2300.0, 2850.0, 250
    dw = (w_hi - w_lo) / n_q
    T_w85 = 0.0
    for i in range(n_q):
        Tq = w_lo + (i + 0.5) * dw
        gq = g_of_T(Tq, K_R, p)[0]
        if gq >= 0.0:
            T_w85 = math.inf
            break
        T_w85 += dw / (Tq * abs(gq))
    return {"T_star": Ts, "g_star": gm, "B_1D": B_1D, "T_Cauchy": T_cauchy, "T_W85": T_w85}


def compute_analytical_hopf_atlas(K_R=25000.0, p=P_NOM_JMB, k_list=(1, 2, 3, 4, 8, 16)):
    """Exact Erlang-k and RFDE Hopf bifurcation atlas on M_00 (Theorem 6, Table 5)."""
    R_star, C_star = solve_RC_given_T(0.0, K_R, p)
    pRT2 = phi_RT2(0.0, R_star, p)
    sat = pRT2 / (pRT2 + p["alpha_r"])
    h_r = 1.0e-5
    pRT2_p = phi_RT2(0.0, R_star + h_r, p)
    ds_dR = ((pRT2_p / (pRT2_p + p["alpha_r"])) - sat) / h_r

    inv_KR = 0.0 if math.isinf(K_R) else (p["mu_r"] / K_R)
    a11 = -inv_KR * R_star + p["mu_r"] * R_star * ds_dR
    a22 = -p["d_c"] - 2.0 * p["theta"] * C_star
    B0 = -(a11 + a22)
    B1 = a11 * a22
    C1 = p["rho"] * R_star
    A1 = -C1 * a11 - (p["rho"] ** 2) * R_star * C_star

    b_quad = B0 * B0 - 2.0 * B1 - C1 * C1
    c_quad = B1 * B1 - A1 * A1
    disc = b_quad * b_quad - 4.0 * c_quad
    if c_quad < 0.0 and disc > 0.0:
        w_inf = math.sqrt(0.5 * (-b_quad + math.sqrt(disc)))
        P_iw = complex(B1 - w_inf * w_inf, B0 * w_inf)
        Q_iw = complex(-A1, -C1 * w_inf)
        ang = cmath.phase(-Q_iw / P_iw) % (2.0 * math.pi)
        tau_inf = ang / w_inf
        period_inf = 2.0 * math.pi / w_inf
        Pp = complex(B0, 2.0 * w_inf)
        Qp = complex(-C1, 0.0)
        inv_dlam = -(Pp / P_iw - Qp / Q_iw + tau_inf) / complex(0.0, w_inf)
        dlam_inf = (1.0 / inv_dlam).real
    else:
        w_inf, tau_inf, period_inf, dlam_inf = None, None, None, 0.0

    erlang_roots = {}
    if w_inf is not None:
        for k in k_list:
            roots = []
            n_grid = 2200
            w_max = w_inf * 0.999999

            def F_phase(w):
                P_w = complex(B1 - w * w, B0 * w)
                Q_w = complex(-A1, -C1 * w)
                ratio = abs(Q_w) / abs(P_w)
                if ratio <= 1.0:
                    return -1.0e9
                xi = math.sqrt(ratio ** (2.0 / k) - 1.0)
                th_req = cmath.phase(-Q_w / P_w) % (2.0 * math.pi)
                return k * math.atan(xi) - th_req

            w_pts = [1.0e-6 + (w_max - 1.0e-6) * i / n_grid for i in range(n_grid + 1)]
            prev_f = F_phase(w_pts[0])
            for idx in range(1, len(w_pts)):
                cur_f = F_phase(w_pts[idx])
                if prev_f > -1e8 and cur_f > -1e8 and prev_f * cur_f <= 0.0:
                    lo_w, hi_w = w_pts[idx - 1], w_pts[idx]
                    for _ in range(42):
                        mid_w = 0.5 * (lo_w + hi_w)
                        if F_phase(lo_w) * F_phase(mid_w) <= 0.0:
                            hi_w = mid_w
                        else:
                            lo_w = mid_w
                    wr = 0.5 * (lo_w + hi_w)
                    P_r = complex(B1 - wr * wr, B0 * wr)
                    Q_r = complex(-A1, -C1 * wr)
                    xi_r = math.sqrt((abs(Q_r) / abs(P_r)) ** (2.0 / k) - 1.0)
                    tau_r = k * xi_r / wr
                    roots.append((tau_r, wr))
                prev_f = cur_f
            roots.sort(key=lambda item: item[0])
            erlang_roots[k] = roots

    return {
        "R_star": R_star,
        "C_star": C_star,
        "invariants": {"a11": a11, "a22": a22, "B0": B0, "B1": B1, "C1": C1, "A1": A1},
        "RFDE": {"tau_Hopf": tau_inf, "w": w_inf, "period": period_inf, "dRe_dtau": dlam_inf},
        "Erlang": erlang_roots,
    }


def _solve_nxn_complex(M, rhs):
    n = len(rhs)
    A = [[complex(M[i][j]) for j in range(n)] + [complex(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r_i: abs(A[r_i][col]))
        A[col], A[piv] = A[piv], A[col]
        for r_i in range(col + 1, n):
            fac = A[r_i][col] / A[col][col]
            for c_i in range(col, n + 1):
                A[r_i][c_i] -= fac * A[col][c_i]
    x = [0j] * n
    for r_i in range(n - 1, -1, -1):
        s_val = A[r_i][n] - sum(A[r_i][c_i] * x[c_i] for c_i in range(r_i + 1, n))
        x[r_i] = s_val / A[r_i][r_i]
    return x


def compute_kuznetsov_hopf_normal_form(k_val=2, branch_idx=0, K_R=25000.0, p=P_NOM_JMB):
    """Exact Kuznetsov (1998, Eq. 5.39) center-manifold first Lyapunov coefficient l_1(k)."""
    atlas = compute_analytical_hopf_atlas(K_R, p, k_list=(k_val,))
    tau_h, omega_h = atlas["Erlang"][k_val][branch_idx]
    R_s, C_s = atlas["R_star"], atlas["C_star"]
    a11 = atlas["invariants"]["a11"]
    ann = atlas["invariants"]["a22"]
    r_h = float(k_val) / tau_h
    n = k_val + 2

    a1n = -p["rho"] * R_s
    a21 = p["rho"] * C_s
    a2n = p["rho"] * R_s

    A_mat = [[0.0] * n for _ in range(n)]
    A_mat[0][0] = a11
    A_mat[0][n - 1] = a1n
    A_mat[1][0] = a21
    A_mat[1][1] = -r_h
    A_mat[1][n - 1] = a2n
    for j in range(2, k_val + 1):
        A_mat[j][j - 1] = r_h
        A_mat[j][j] = -r_h
    A_mat[n - 1][k_val] = r_h
    A_mat[n - 1][n - 1] = ann

    iw = 1j * omega_h
    q = [0j] * n
    q[n - 1] = 1.0 + 0j
    q[0] = -a1n / (a11 - iw)
    q[1] = (a21 * q[0] + a2n * q[n - 1]) / (r_h + iw)
    for j in range(2, k_val + 1):
        q[j] = r_h * q[j - 1] / (r_h + iw)
    qn = math.sqrt(sum(abs(z) ** 2 for z in q))
    q = [z / qn for z in q]

    miw = -1j * omega_h
    p_raw = [0j] * n
    p_raw[n - 1] = 1.0 + 0j
    for j in range(k_val, 0, -1):
        p_raw[j] = r_h * p_raw[j + 1] / (r_h + miw)
    p_raw[0] = -a21 * p_raw[1] / (a11 - miw)
    ip = sum(zp.conjugate() * zq for zp, zq in zip(p_raw, q))
    scale = 1.0 / ip.conjugate()
    p_adj = [scale * zp for zp in p_raw]

    def B_form(u, v):
        out = [0j] * n
        out[0] = -2.0 * (p["mu_r"] / K_R) * u[0] * v[0] - p["rho"] * (u[0] * v[n - 1] + u[n - 1] * v[0])
        out[1] = p["rho"] * (u[0] * v[n - 1] + u[n - 1] * v[0])
        out[n - 1] = -2.0 * p["theta"] * u[n - 1] * v[n - 1]
        return out

    q_bar = [z.conjugate() for z in q]
    A_inv_B = _solve_nxn_complex(A_mat, B_form(q, q_bar))
    M_2iw = [[(2j * omega_h if i == j else 0j) - A_mat[i][j] for j in range(n)] for i in range(n)]
    inv2iw_B = _solve_nxn_complex(M_2iw, B_form(q, q))
    t1 = B_form(q, A_inv_B)
    t2 = B_form(q_bar, inv2iw_B)
    comb = [-2.0 * t1[i] + t2[i] for i in range(n)]
    Re_c1 = 0.5 * sum(p_adj[i].conjugate() * comb[i] for i in range(n)).real
    l1 = Re_c1 / omega_h

    dr_dtau = -r_h / tau_h
    dA_q = [0j] * n
    dA_q[1] = -dr_dtau * q[1]
    for j in range(2, k_val + 1):
        dA_q[j] = dr_dtau * (q[j - 1] - q[j])
    dA_q[n - 1] = dr_dtau * q[k_val]
    dRe_dtau = sum(p_adj[i].conjugate() * dA_q[i] for i in range(n)).real

    return {
        "tau_h": tau_h,
        "omega_h": omega_h,
        "dRe_dtau": dRe_dtau,
        "Re_c1": Re_c1,
        "l1": l1,
        "q": q,
        "p_adj": p_adj,
        "A_mat": A_mat,
    }


# ==============================================================================
# 4. CUBIC HERMITE METHOD-OF-STEPS RFDE (M_00 & FULL 4D), BISECTION, & LHS-PRCC
# ==============================================================================
def _cubic_hermite(s, y0, dy0, y1, dy1, h):
    s2 = s * s
    s3 = s2 * s
    return (
        (2.0 * s3 - 3.0 * s2 + 1.0) * y0
        + (s3 - 2.0 * s2 + s) * (h * dy0)
        + (-2.0 * s3 + 3.0 * s2) * y1
        + (s3 - s2) * (h * dy1)
    )


def solve_rfde_M00_hermite(tau=2.5, T_end=25.0, dt=0.05, R0=350.0, C0=400.0, p=P_NOM_JMB):
    """RK4 Method-of-Steps with two-point C^1 cubic Hermite history interpolation on M_00."""
    n_steps = int(round(T_end / dt))
    t_hist, R_hist, C_hist = [0.0], [R0], [C0]
    dR_hist, dC_hist = [], []
    l, eps = p["l"], p["eps"]

    def delayed_RC(t_q):
        if t_q < 0.0:
            return R0, 0.0
        idx = int(t_q / dt)
        if idx >= len(t_hist) - 1:
            return R_hist[-1], C_hist[-1]
        t0, t1 = t_hist[idx], t_hist[idx + 1]
        h = t1 - t0
        xi = (t_q - t0) / h
        if idx + 1 < len(dR_hist):
            rv = _cubic_hermite(xi, R_hist[idx], dR_hist[idx], R_hist[idx + 1], dR_hist[idx + 1], h)
            cv = _cubic_hermite(xi, C_hist[idx], dC_hist[idx], C_hist[idx + 1], dC_hist[idx + 1], h)
            return max(0.0, rv), max(0.0, cv)
        return R_hist[idx] * (1.0 - xi) + R_hist[idx + 1] * xi, C_hist[idx] * (1.0 - xi) + C_hist[idx + 1] * xi

    def f_rfde(t_v, R_v, C_v):
        Rd, Cd = delayed_RC(t_v - tau)
        attn = math.exp(-p.get("d_a", 0.0) * tau)
        Rl = max(0.0, R_v) ** l
        sat = ((p["delta_C"] * Rl / (Rl + eps)) ** 2) / (((p["delta_C"] * Rl / (Rl + eps)) ** 2) + p["alpha_r"])
        inv_KR = 0.0 if math.isinf(p["K_R"]) else (p["mu_r"] / p["K_R"])
        dR = p["mu_r"] * sat * R_v - inv_KR * R_v * R_v - p["rho"] * C_v * R_v - p["d_r"] * R_v
        dC = p["rho"] * attn * Rd * Cd - p["d_c"] * C_v - p["theta"] * C_v * C_v
        return dR, dC

    dr0, dc0 = f_rfde(0.0, R0, C0)
    dR_hist.append(dr0)
    dC_hist.append(dc0)

    for _ in range(n_steps):
        tc, Rc, Cc = t_hist[-1], R_hist[-1], C_hist[-1]
        k1R, k1C = dR_hist[-1], dC_hist[-1]
        k2R, k2C = f_rfde(tc + 0.5 * dt, max(0.0, Rc + 0.5 * dt * k1R), max(0.0, Cc + 0.5 * dt * k1C))
        k3R, k3C = f_rfde(tc + 0.5 * dt, max(0.0, Rc + 0.5 * dt * k2R), max(0.0, Cc + 0.5 * dt * k2C))
        k4R, k4C = f_rfde(tc + dt, max(0.0, Rc + dt * k3R), max(0.0, Cc + dt * k3C))
        Rn = max(0.0, Rc + (dt / 6.0) * (k1R + 2.0 * k2R + 2.0 * k3R + k4R))
        Cn = max(0.0, Cc + (dt / 6.0) * (k1C + 2.0 * k2C + 2.0 * k3C + k4C))
        t_hist.append(tc + dt)
        R_hist.append(Rn)
        C_hist.append(Cn)
        drn, dcn = f_rfde(tc + dt, Rn, Cn)
        dR_hist.append(drn)
        dC_hist.append(dcn)

    return t_hist, R_hist, C_hist


def solve_rfde_4d_hermite(T0=3200.0, I0=0.0, R0=300.0, C0=500.0, tau=2.5, T_end=250.0, dt=0.1, p=P_NOM_JMB):
    """Full 4D autonomous discrete-delay RFDE solver (Eq. 2.4) via RK4 + cubic Hermite interpolation."""
    if tau <= 1.0e-9:
        n_steps = int(round(T_end / dt))
        t_vals = [0.0]
        x_hist = [[T0, I0, R0, C0]]
        z = [T0, I0, R0, C0]
        for _ in range(n_steps):
            z = rk4_step(lambda tv, st: rhs_4d(tv, st, p), z, dt, t=t_vals[-1])
            t_vals.append(t_vals[-1] + dt)
            x_hist.append(list(z))
        return t_vals, x_hist

    n_steps = int(round(T_end / dt))
    t_hist = [0.0]
    x_hist = [[T0, I0, R0, C0]]
    dx_hist = []

    def get_delayed_IRC(t_q):
        if t_q < 0.0:
            return I0, R0, 0.0  # Pre-infusion zero effector recruitment history
        idx = int(t_q / dt)
        if idx >= len(t_hist) - 1:
            last = x_hist[-1]
            return last[1], last[2], last[3]
        t0, t1 = t_hist[idx], t_hist[idx + 1]
        h = t1 - t0
        xi = (t_q - t0) / h
        if idx + 1 < len(dx_hist):
            vals = [
                max(0.0, _cubic_hermite(xi, x_hist[idx][m], dx_hist[idx][m], x_hist[idx + 1][m], dx_hist[idx + 1][m], h))
                for m in (1, 2, 3)
            ]
            return vals[0], vals[1], vals[2]
        return (
            x_hist[idx][1] * (1.0 - xi) + x_hist[idx + 1][1] * xi,
            x_hist[idx][2] * (1.0 - xi) + x_hist[idx + 1][2] * xi,
            x_hist[idx][3] * (1.0 - xi) + x_hist[idx + 1][3] * xi,
        )

    def f_rfde4(t_v, st):
        T, I, R, C = max(0.0, st[0]), max(0.0, st[1]), max(0.0, st[2]), max(0.0, st[3])
        Id, Rd, Cd = get_delayed_IRC(t_v - tau)
        attn = math.exp(-p.get("d_a", 0.0) * tau)
        pI = phi_I(T, I, p)
        pC = phi_CAR(T, C, p)
        pIT2 = phi_IT2(T, I, p)
        pRT2 = phi_RT2(T, R, p)
        inv_KR = 0.0 if math.isinf(p["K_R"]) else (p["mu_r"] / p["K_R"])
        dT = p["mu_t"] * T * (1.0 - (T + I + R) / p["K"]) - (pI + pC) * T
        dI = p["mu_i"] * (pIT2 / (pIT2 + p["alpha_i"])) * I - p["theta_I"] * I * I + p["beta"] * I * R - p["rho"] * I * C - p["d_i"] * I
        dR = p["mu_r"] * (pRT2 / (pRT2 + p["alpha_r"])) * R - inv_KR * R * R - p["beta"] * I * R - p["rho"] * C * R - p["d_r"] * R
        dC = p["rho"] * attn * (Id + Rd) * Cd - p["omega"] * T * C - p["d_c"] * C - p["theta"] * C * C
        return [dT, dI, dR, dC]

    dx_hist.append(f_rfde4(0.0, x_hist[0]))
    for _ in range(n_steps):
        tc, xc, k1 = t_hist[-1], x_hist[-1], dx_hist[-1]
        xm1 = [max(0.0, xc[m] + 0.5 * dt * k1[m]) for m in range(4)]
        k2 = f_rfde4(tc + 0.5 * dt, xm1)
        xm2 = [max(0.0, xc[m] + 0.5 * dt * k2[m]) for m in range(4)]
        k3 = f_rfde4(tc + 0.5 * dt, xm2)
        xe = [max(0.0, xc[m] + dt * k3[m]) for m in range(4)]
        k4 = f_rfde4(tc + dt, xe)
        xn = [max(0.0, xc[m] + (dt / 6.0) * (k1[m] + 2.0 * k2[m] + 2.0 * k3[m] + k4[m])) for m in range(4)]
        t_hist.append(tc + dt)
        x_hist.append(xn)
        dx_hist.append(f_rfde4(tc + dt, xn))

    return t_hist, x_hist


def bisect_post_fold_separatrix(C0, tau=0.0, k=2, K_R=13000.0, dt=0.5, T_end=450.0, n_iter=11, p=P_NOM_JMB):
    """RK4 shooting bisection for post-fold critical initial target burden T_sep(C_0; tau) (Prop 3)."""
    ps = dict(p)
    ps["K_R"] = K_R
    lo, hi = 1800.0, 2800.0
    n_steps = int(round(T_end / dt))
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        z = [mid, 0.0, 300.0] + ([0.0] * k if tau > 0.0 else []) + [C0]
        cleared = False
        for _ in range(n_steps):
            z = rk4_step(lambda tv, st: rhs_erlang(tv, st, ps, tau=tau, k=k), z, dt)
            if z[0] <= 1.0:
                cleared = True
                break
            if z[0] >= 5500.0:
                break
        if cleared:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _rank_vector(vals):
    idx_sorted = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[idx_sorted[j + 1]] == vals[idx_sorted[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for m in range(i, j + 1):
            ranks[idx_sorted[m]] = avg_r
        i = j + 1
    return ranks


def _solve_linear_real(M, b):
    n = len(b)
    A = [[float(M[r][c]) for c in range(n)] + [float(b[r])] for r in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        for r in range(col + 1, n):
            fac = A[r][col] / A[col][col]
            for c in range(col, n + 1):
                A[r][c] -= fac * A[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (A[r][n] - sum(A[r][c] * x[c] for c in range(r + 1, n))) / A[r][r]
    return x


def compute_prcc_matrix(X_mat, y_vec):
    N = len(y_vec)
    P = len(X_mat[0])
    cols = [_rank_vector([X_mat[i][j] for i in range(N)]) for j in range(P)] + [_rank_vector(y_vec)]
    Z = []
    for col in cols:
        mu = sum(col) / N
        sd = math.sqrt(sum((v - mu) ** 2 for v in col) / (N - 1))
        Z.append([(v - mu) / sd for v in col])
    K = P + 1
    C_corr = [[sum(Z[a][i] * Z[b][i] for i in range(N)) / (N - 1) for b in range(K)] for a in range(K)]
    C_inv = [_solve_linear_real(C_corr, [1.0 if r == c else 0.0 for r in range(K)]) for c in range(K)]
    return [-C_inv[j][P] / math.sqrt(C_inv[j][j] * C_inv[P][P]) for j in range(P)]


def run_lhs_prcc_study(N_lhs=240, dt_sim=0.5, seed=20261111, p=P_NOM_JMB):
    """Deterministic Latin Hypercube Sampling - Partial Rank Correlation Coefficient study (Table 9)."""
    rng = random.Random(seed)
    P_dim = len(LHS_SENSITIVITY_SPECS)
    X_lhs = [[0.0] * P_dim for _ in range(N_lhs)]
    for j, (_, lo_v, hi_v) in enumerate(LHS_SENSITIVITY_SPECS):
        perm = list(range(N_lhs))
        rng.shuffle(perm)
        for i in range(N_lhs):
            u_ij = (perm[i] + rng.random()) / N_lhs
            X_lhs[i][j] = lo_v + u_ij * (hi_v - lo_v)

    Y_tclear, Y_tauhopf = [], []
    max_steps = int(round(600.0 / dt_sim))
    for i in range(N_lhs):
        ps = dict(p)
        for j, (nm, _, _) in enumerate(LHS_SENSITIVITY_SPECS):
            ps[nm] = X_lhs[i][j]
        at_s = compute_analytical_hopf_atlas(ps["K_R"], ps, k_list=())
        th_inf = at_s["RFDE"]["tau_Hopf"] if at_s["RFDE"]["tau_Hopf"] is not None else 50.0
        Y_tauhopf.append(th_inf)

        z_s = [3200.0, 0.0, 300.0, 0.0, 0.0, 500.0]
        tc_val = 600.0
        for s_idx in range(max_steps):
            z_s = rk4_step(lambda tv, st: rhs_erlang(tv, st, ps, tau=ps["tau"], k=2), z_s, dt_sim)
            if z_s[0] <= 1.0:
                tc_val = (s_idx + 1) * dt_sim
                break
            if z_s[0] >= 5800.0:
                tc_val = 600.0
                break
        Y_tclear.append(tc_val)

    prcc_tc = compute_prcc_matrix(X_lhs, Y_tclear)
    prcc_th = compute_prcc_matrix(X_lhs, Y_tauhopf)
    return {
        nm: {"PRCC_tclear": prcc_tc[j], "PRCC_tauHopf": prcc_th[j]}
        for j, (nm, _, _) in enumerate(LHS_SENSITIVITY_SPECS)
    }


def compute_2d_clearance_grid(tau_grid, kr_grid, p=P_NOM_JMB):
    """
    Computes 2D clearance-time surface t_clear(tau, K_R) from (3200, 0, 300, 0, 0, 500) at k=2.
    Auto-accelerates on PyTorch CUDA GPU (or vectorized PyTorch/NumPy CPU) when available!
    """
    try:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_tau, n_kr = len(tau_grid), len(kr_grid)
        TAU = torch.tensor([[tv for _ in kr_grid] for tv in tau_grid], dtype=torch.float64, device=device)
        KR = torch.tensor([[kv for kv in kr_grid] for _ in tau_grid], dtype=torch.float64, device=device)

        T = torch.full((n_tau, n_kr), 3200.0, dtype=torch.float64, device=device)
        R = torch.full((n_tau, n_kr), 300.0, dtype=torch.float64, device=device)
        A1 = torch.zeros((n_tau, n_kr), dtype=torch.float64, device=device)
        A2 = torch.zeros((n_tau, n_kr), dtype=torch.float64, device=device)
        C = torch.full((n_tau, n_kr), 500.0, dtype=torch.float64, device=device)
        t_clear = torch.full((n_tau, n_kr), 520.0, dtype=torch.float64, device=device)
        done = torch.zeros((n_tau, n_kr), dtype=torch.bool, device=device)

        dt = 0.25
        l, eps, s = p["l"], p["eps"], p["s"]
        zero_mask = TAU <= 1.0e-9
        r_tau = torch.where(zero_mask, torch.ones_like(TAU), 2.0 / torch.clamp(TAU, min=1.0e-6))

        def f_vec(Tv, Rv, A1v, A2v, Cv):
            Tc = torch.clamp(Tv, min=0.0)
            Rc = torch.clamp(Rv, min=0.0)
            A1c = torch.clamp(A1v, min=0.0)
            A2c = torch.clamp(A2v, min=0.0)
            Cc = torch.clamp(Cv, min=0.0)
            Tl, Rl, Cl = Tc ** l, Rc ** l, Cc ** l
            pC = p["delta_C"] * Cl / (s * Tl + Cl + eps)
            pRT2 = (p["delta_C"] * Rl / (Tc + Rl + eps)) ** 2
            sat = pRT2 / (pRT2 + p["alpha_r"])
            dT = p["mu_t"] * Tc * (1.0 - (Tc + Rc) / p["K"]) - pC * Tc
            dR = p["mu_r"] * sat * Rc - (p["mu_r"] / KR) * Rc * Rc - p["rho"] * Cc * Rc - p["d_r"] * Rc
            stim = p["rho"] * Rc * Cc
            dA1 = torch.where(zero_mask, torch.zeros_like(Tc), stim - r_tau * A1c)
            dA2 = torch.where(zero_mask, torch.zeros_like(Tc), r_tau * A1c - r_tau * A2c)
            influx = torch.where(zero_mask, stim, r_tau * A2c)
            dC = influx - p["omega"] * Tc * Cc - p["d_c"] * Cc - p["theta"] * Cc * Cc
            return dT, dR, dA1, dA2, dC

        for step_i in range(int(520.0 / dt)):
            k1 = f_vec(T, R, A1, A2, C)
            k2 = f_vec(T + 0.5*dt*k1[0], R + 0.5*dt*k1[1], A1 + 0.5*dt*k1[2], A2 + 0.5*dt*k1[3], C + 0.5*dt*k1[4])
            k3 = f_vec(T + 0.5*dt*k2[0], R + 0.5*dt*k2[1], A1 + 0.5*dt*k2[2], A2 + 0.5*dt*k2[3], C + 0.5*dt*k2[4])
            k4 = f_vec(T + dt*k3[0], R + dt*k3[1], A1 + dt*k3[2], A2 + dt*k3[3], C + dt*k3[4])
            T = torch.clamp(T + (dt/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]), min=0.0)
            R = torch.clamp(R + (dt/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]), min=0.0)
            A1 = torch.clamp(A1 + (dt/6.0)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2]), min=0.0)
            A2 = torch.clamp(A2 + (dt/6.0)*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3]), min=0.0)
            C = torch.clamp(C + (dt/6.0)*(k1[4] + 2*k2[4] + 2*k3[4] + k4[4]), min=0.0)
            newly_cleared = (~done) & (T <= 1.0)
            t_clear = torch.where(newly_cleared, torch.full_like(t_clear, (step_i + 1) * dt), t_clear)
            done = done | newly_cleared
            if bool(torch.all(done)):
                break
        return t_clear.cpu().tolist(), f"PyTorch ({device.type.upper()})"
    except ImportError:
        grid_out = []
        for tv in tau_grid:
            row = []
            for kv in kr_grid:
                ps = dict(p)
                ps["K_R"] = kv
                z = [3200.0, 0.0, 300.0, 0.0, 0.0, 500.0]
                dt = 0.5
                tc = 520.0
                for s_i in range(int(520.0 / dt)):
                    z = rk4_step(lambda t_v, st: rhs_erlang(t_v, st, ps, tau=tv, k=2), z, dt)
                    if z[0] <= 1.0:
                        tc = (s_i + 1) * dt
                        break
                row.append(tc)
            grid_out.append(row)
        return grid_out, "Pure-Python CPU"


# ==============================================================================
# 4B. PRE-EXISTING CANONICAL MODEL VALIDATION BENCHMARKS (V1-V6)
# ==============================================================================
def run_v1_strogatz_ghost_and_verhulst_rk4():
    """V1: Strogatz (2015) parabolic ghost passage & Verhulst logistic RK4 order."""
    eps, beta, L = 1.0e-3, 1.0, 1.0
    T_exact = (2.0 / math.sqrt(eps * beta)) * math.atan(L * math.sqrt(beta / eps))
    T_cauchy = math.pi / math.sqrt(eps * beta)

    nq = 2000
    dw = (2.0 * L) / nq
    T_quad = sum(dw / (eps + beta * (-L + (i + 0.5) * dw) ** 2) for i in range(nq))

    x, t, dt = L, 0.0, 0.05
    f_ghost = lambda tv, st: [-(eps + beta * st[0] * st[0])]
    while x > -L:
        k1 = f_ghost(t, [x])[0]
        k2 = f_ghost(t + 0.5 * dt, [x + 0.5 * dt * k1])[0]
        k3 = f_ghost(t + 0.5 * dt, [x + 0.5 * dt * k2])[0]
        k4 = f_ghost(t + dt, [x + dt * k3])[0]
        xn = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if xn <= -L:
            dy1 = f_ghost(t + dt, [xn])[0]
            s = (x + L) / (x - xn)
            for _ in range(10):
                p_val = _cubic_hermite(s, x, k1, xn, dy1, dt) + L
                dp_val = (
                    (6.0 * s * s - 6.0 * s) * x
                    + (3.0 * s * s - 4.0 * s + 1.0) * (dt * k1)
                    + (-6.0 * s * s + 6.0 * s) * xn
                    + (3.0 * s * s - 2.0 * s) * (dt * dy1)
                )
                s -= p_val / dp_val
            t += s * dt
            break
        x = xn
        t += dt

    r_l, K_l, u0, T_hor = 0.5, 100.0, 10.0, 8.0
    u_exact = K_l * u0 / (u0 + (K_l - u0) * math.exp(-r_l * T_hor))
    rk4_errs = {}
    for dt_l in [0.2, 0.1, 0.05, 0.025]:
        st = [u0]
        ns = int(round(T_hor / dt_l))
        for s_i in range(ns):
            st = rk4_step(lambda tv, sv: [r_l * sv[0] * (1.0 - sv[0] / K_l)], st, dt_l, t=s_i * dt_l)
        rk4_errs[dt_l] = abs(st[0] - u_exact)
    order_last = math.log(rk4_errs[0.05] / rk4_errs[0.025], 2.0)

    return {
        "T_exact": T_exact,
        "T_quad": T_quad,
        "rel_err_quad": abs(T_quad - T_exact) / T_exact,
        "T_rk4": t,
        "rel_err_rk4": abs(t - T_exact) / T_exact,
        "T_cauchy": T_cauchy,
        "rk4_errs": rk4_errs,
        "verhulst_order": order_last,
    }


def run_v2_hutchinson_macdonald_and_hermite_dde():
    """V2: Hutchinson-Wright & MacDonald Erlang-k Hopf + Hermite Method-of-Steps."""
    macdonald = {}
    for kv in [2, 3, 4, 8, 16]:
        th = math.pi / (2.0 * kv)
        tau_ex = kv * math.tan(th) / (math.cos(th) ** kv)
        lo_w, hi_w = 1.0e-5, 1.0 - 1.0e-9

        def f_phase(w):
            xi = math.sqrt((1.0 / w) ** (2.0 / kv) - 1.0)
            return kv * math.atan(xi) - 0.5 * math.pi

        for _ in range(60):
            mw = 0.5 * (lo_w + hi_w)
            if f_phase(lo_w) * f_phase(mw) <= 0.0:
                hi_w = mw
            else:
                lo_w = mw
        wr = 0.5 * (lo_w + hi_w)
        tau_num = kv * math.sqrt((1.0 / wr) ** (2.0 / kv) - 1.0) / wr
        macdonald[kv] = {"exact": tau_ex, "num": tau_num, "diff": abs(tau_num - tau_ex)}

    k1_max_re = max(
        ((-1.0 + cmath.sqrt(1.0 - 4.0 * tau_probe)) / (2.0 * tau_probe)).real
        for tau_probe in [0.1, 0.5, 2.0, 10.0, 100.0]
    )

    alpha, tau_d, dt_d = 0.8, 1.0, 0.05
    ns_d = int(round(3.0 / dt_d))
    th, yh, dyh = [0.0], [1.0], [-alpha]

    def y_delay(tq):
        if tq <= 0.0:
            return 1.0
        idx = min(int(tq / dt_d), len(th) - 2)
        h = th[idx + 1] - th[idx]
        return _cubic_hermite((tq - th[idx]) / h, yh[idx], dyh[idx], yh[idx + 1], dyh[idx + 1], h)

    for _ in range(ns_d):
        tc, yc = th[-1], yh[-1]
        k1 = dyh[-1]
        k2 = -alpha * y_delay(tc + 0.5 * dt_d - tau_d)
        k3 = k2
        k4 = -alpha * y_delay(tc + dt_d - tau_d)
        yn = yc + (dt_d / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        th.append(tc + dt_d)
        yh.append(yn)
        dyh.append(-alpha * y_delay(tc + dt_d - tau_d))

    max_lin_dde_err = 0.0
    for tv, yv in zip(th, yh):
        if tv <= 1.0:
            yex = 1.0 - alpha * tv
        elif tv <= 2.0:
            yex = 1.0 - alpha * tv + 0.5 * (alpha ** 2) * ((tv - 1.0) ** 2)
        else:
            yex = 1.0 - alpha * tv + 0.5 * (alpha ** 2) * ((tv - 1.0) ** 2) - ((alpha ** 3) / 6.0) * ((tv - 2.0) ** 3)
        max_lin_dde_err = max(max_lin_dde_err, abs(yv - yex))

    r_h, tau_h, dt_h, T_h = 1.2, 1.0, 0.02, 10.0
    ns_h = int(round(T_h / dt_h))
    t_rf, n_rf, dn_rf = [0.0], [0.5], [r_h * 0.5 * (1.0 - 0.5)]

    def n_delay(tq):
        if tq <= 0.0:
            return 0.5
        idx = min(int(tq / dt_h), len(t_rf) - 2)
        h = t_rf[idx + 1] - t_rf[idx]
        return _cubic_hermite((tq - t_rf[idx]) / h, n_rf[idx], dn_rf[idx], n_rf[idx + 1], dn_rf[idx + 1], h)

    for _ in range(ns_h):
        tc, nc = t_rf[-1], n_rf[-1]
        k1 = dn_rf[-1]
        k2 = r_h * (nc + 0.5 * dt_h * k1) * (1.0 - n_delay(tc + 0.5 * dt_h - tau_h))
        k3 = r_h * (nc + 0.5 * dt_h * k2) * (1.0 - n_delay(tc + 0.5 * dt_h - tau_h))
        k4 = r_h * (nc + dt_h * k3) * (1.0 - n_delay(tc + dt_h - tau_h))
        nn = nc + (dt_h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_rf.append(tc + dt_h)
        n_rf.append(nn)
        dn_rf.append(r_h * nn * (1.0 - n_delay(tc + dt_h - tau_h)))

    erlang_linf = {}
    for kv in [1, 2, 4, 8, 16, 32]:
        r_tau = float(kv) / tau_h
        st = [0.5] * (kv + 1)
        traj = [0.5]
        for _ in range(ns_h):
            def f_he(tv, yv):
                Nv, Av = yv[0], yv[1:]
                dN = r_h * Nv * (1.0 - Av[-1])
                dA = [r_tau * (Nv - Av[0])] + [r_tau * (Av[j - 1] - Av[j]) for j in range(1, kv)]
                return [dN] + dA
            st = rk4_step(f_he, st, dt_h)
            traj.append(st[0])
        erlang_linf[kv] = max(abs(traj[i] - n_rf[i]) for i in range(len(n_rf)))

    return {
        "macdonald": macdonald,
        "k1_max_re": k1_max_re,
        "wright_inf": 0.5 * math.pi,
        "max_lin_dde_err": max_lin_dde_err,
        "erlang_linf": erlang_linf,
    }


def run_v3_beretta_kuang_bubble():
    """V3: Cooke-van den Driessche (1986) / Beretta-Kuang (2002) stability bubble."""
    a, b, d = 1.0, 4.0, 0.25
    tau_max = math.log(b / a) / d

    def s0(tau_v):
        be = b * math.exp(-d * tau_v)
        if be <= a:
            return -1.0e9
        w = math.sqrt(be * be - a * a)
        return tau_v - math.acos(-a / be) / w

    crossings = []
    ts = [0.001 + (tau_max - 0.002) * i / 2000 for i in range(2001)]
    for i in range(len(ts) - 1):
        if s0(ts[i]) * s0(ts[i + 1]) <= 0.0:
            lo, hi = ts[i], ts[i + 1]
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if s0(lo) * s0(mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            tr = 0.5 * (lo + hi)
            be = b * math.exp(-d * tr)
            wr = math.sqrt(be * be - a * a)
            dlam = -(complex(a, wr) * complex(d, wr)) / (1.0 + tr * complex(a, wr))
            crossings.append({"tau": tr, "omega": wr, "dRe_dtau": dlam.real})

    def sim_bk(tau_v, T_end=40.0, dt=0.05):
        be = b * math.exp(-d * tau_v)
        ns = int(round(T_end / dt))
        th, yh, dyh = [0.0], [0.25], [-(a + be) * 0.25 - 0.25 ** 3]

        def y_q(tq):
            if tq <= 0.0:
                return 0.25
            idx = min(int(tq / dt), len(th) - 2)
            h = th[idx + 1] - th[idx]
            return _cubic_hermite((tq - th[idx]) / h, yh[idx], dyh[idx], yh[idx + 1], dyh[idx + 1], h)

        for _ in range(ns):
            tc, yc = th[-1], yh[-1]
            f_y = lambda yv, ydel: -a * yv - be * ydel - yv * yv * yv
            k1 = dyh[-1]
            yd_h = y_q(tc + 0.5 * dt - tau_v)
            k2 = f_y(yc + 0.5 * dt * k1, yd_h)
            k3 = f_y(yc + 0.5 * dt * k2, yd_h)
            yd_e = y_q(tc + dt - tau_v)
            k4 = f_y(yc + dt * k3, yd_e)
            yn = yc + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            th.append(tc + dt)
            yh.append(yn)
            dyh.append(f_y(yn, yd_e))
        tail = [abs(v) for v in yh[int(0.75 * len(yh)):]]
        return max(tail)

    return {
        "tau_minus": crossings[0]["tau"],
        "omega_minus": crossings[0]["omega"],
        "dRe_minus": crossings[0]["dRe_dtau"],
        "tau_plus": crossings[1]["tau"],
        "omega_plus": crossings[1]["omega"],
        "dRe_plus": crossings[1]["dRe_dtau"],
        "tail_sub": sim_bk(0.3, T_end=40.0, dt=0.05),
        "tail_bubble": sim_bk(2.5, T_end=40.0, dt=0.05),
        "tail_sup": sim_bk(6.0, T_end=200.0, dt=0.05),
    }


def run_v4_nonnormal_bautin_kuznetsov():
    """V4: Similarity-transformed Guckenheimer-Holmes / Kuznetsov quadratic Bautin Hopf."""
    S = [[1.0, 0.5], [-0.3, 1.2]]
    detS = S[0][0] * S[1][1] - S[0][1] * S[1][0]
    Sinv = [[S[1][1] / detS, -S[0][1] / detS], [-S[1][0] / detS, S[0][0] / detS]]
    A0 = [[0.0, -1.0], [1.0, 0.0]]
    At = [[sum(Sinv[i][m] * sum(A0[m][r] * S[r][j] for r in range(2)) for m in range(2)) for j in range(2)] for i in range(2)]
    w0 = 1.0

    def B_orig(x, y):
        return [2.0 * x[0] * y[0] - (x[0] * y[1] + x[1] * y[0]), -(x[0] * y[1] + x[1] * y[0]) - 2.0 * x[1] * y[1]]

    def compute_l1(A_m, B_fn, q_vec, p_vec):
        qb = [z.conjugate() for z in q_vec]
        AinvB = _solve_nxn_complex(A_m, B_fn(q_vec, qb))
        M2iw = [[(2j * w0 if i == j else 0j) - A_m[i][j] for j in range(2)] for i in range(2)]
        inv2B = _solve_nxn_complex(M2iw, B_fn(q_vec, q_vec))
        t1 = B_fn(q_vec, AinvB)
        t2 = B_fn(qb, inv2B)
        comb = [-2.0 * t1[i] + t2[i] for i in range(2)]
        return 0.5 * sum(p_vec[i].conjugate() * comb[i] for i in range(2)).real / w0

    q0 = [1.0 / math.sqrt(2.0), -1j / math.sqrt(2.0)]
    p0 = [1.0 / math.sqrt(2.0), -1j / math.sqrt(2.0)]
    l1_canonical = compute_l1(A0, B_orig, q0, p0)

    qt_raw = [Sinv[0][0] + Sinv[0][1] * (-1j), Sinv[1][0] + Sinv[1][1] * (-1j)]
    qtn = math.sqrt(sum(abs(z) ** 2 for z in qt_raw))
    qt = [z / qtn for z in qt_raw]
    pt_raw = [S[0][0] + S[1][0] * (-1j), S[0][1] + S[1][1] * (-1j)]
    ip_t = sum(zp.conjugate() * zq for zp, zq in zip(pt_raw, qt))
    pt = [zp / ip_t.conjugate() for zp in pt_raw]

    def B_tilde(u, v):
        xu = [S[0][0] * u[0] + S[0][1] * u[1], S[1][0] * u[0] + S[1][1] * u[1]]
        xv = [S[0][0] * v[0] + S[0][1] * v[1], S[1][0] * v[0] + S[1][1] * v[1]]
        bo = B_orig(xu, xv)
        return [Sinv[0][0] * bo[0] + Sinv[0][1] * bo[1], Sinv[1][0] * bo[0] + Sinv[1][1] * bo[1]]

    l1_nonnormal = compute_l1(At, B_tilde, qt, pt)
    mu_test = 0.002
    u0_pred = 2.0 * abs(qt[0]) * math.sqrt(-mu_test / (w0 * l1_nonnormal))
    u0_exact = math.sqrt(mu_test / 0.25) * math.hypot(Sinv[0][0], Sinv[0][1])

    u_st = [0.09, 0.0]
    dt_q = 0.02

    def f_u(tv, u):
        x1 = S[0][0] * u[0] + S[0][1] * u[1]
        x2 = S[1][0] * u[0] + S[1][1] * u[1]
        fx1 = mu_test * x1 - x2 + x1 * x1 - x1 * x2
        fx2 = x1 + mu_test * x2 - x1 * x2 - x2 * x2
        return [Sinv[0][0] * fx1 + Sinv[0][1] * fx2, Sinv[1][0] * fx1 + Sinv[1][1] * fx2]

    for _ in range(180000):
        k1 = f_u(0.0, u_st)
        k2 = f_u(0.0, [u_st[0] + 0.5 * dt_q * k1[0], u_st[1] + 0.5 * dt_q * k1[1]])
        k3 = f_u(0.0, [u_st[0] + 0.5 * dt_q * k2[0], u_st[1] + 0.5 * dt_q * k2[1]])
        k4 = f_u(0.0, [u_st[0] + dt_q * k3[0], u_st[1] + dt_q * k3[1]])
        u_st = [u_st[i] + (dt_q / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(2)]
    umax, umin = -1.0e9, 1.0e9
    for _ in range(1000):
        k1 = f_u(0.0, u_st)
        k2 = f_u(0.0, [u_st[0] + 0.5 * dt_q * k1[0], u_st[1] + 0.5 * dt_q * k1[1]])
        k3 = f_u(0.0, [u_st[0] + 0.5 * dt_q * k2[0], u_st[1] + 0.5 * dt_q * k2[1]])
        k4 = f_u(0.0, [u_st[0] + dt_q * k3[0], u_st[1] + dt_q * k3[1]])
        u_st = [u_st[i] + (dt_q / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(2)]
        umax, umin = max(umax, u_st[0]), min(umin, u_st[0])
    u0_rk4 = 0.5 * (umax - umin)

    return {
        "l1_canonical": l1_canonical,
        "l1_nonnormal": l1_nonnormal,
        "u0_pred": u0_pred,
        "u0_exact": u0_exact,
        "amp_formula_diff": abs(u0_pred - u0_exact),
        "u0_rk4": u0_rk4,
        "rk4_rel_err": abs(u0_rk4 - u0_exact) / u0_exact,
    }


def run_v5_kuznetsov1994_and_maier_stein_separatrix():
    """V5: Kuznetsov et al. (1994) murine BCL1 separatrix & Maier-Stein (1993) bistable drift."""
    sig, rho_k, eta_k, mu_k, del_k, alp_k, bet_k = 0.1181, 1.131, 20.19, 0.00311, 0.3743, 1.636, 0.002

    def f_eq_T(T):
        E = alp_k * (1.0 - bet_k * T)
        return sig + E * (rho_k * T / (eta_k + T) - mu_k * T - del_k)

    roots = []
    ts = [0.01 + 499.9 * i / 4000 for i in range(4001)]
    for i in range(len(ts) - 1):
        if f_eq_T(ts[i]) * f_eq_T(ts[i + 1]) <= 0.0:
            lo, hi = ts[i], ts[i + 1]
            for _ in range(55):
                mid = 0.5 * (lo + hi)
                if f_eq_T(lo) * f_eq_T(mid) <= 0.0:
                    hi = mid
                else:
                    lo = mid
            Tr = 0.5 * (lo + hi)
            roots.append((alp_k * (1.0 - bet_k * Tr), Tr))

    Esad, Tsad = roots[1]
    j11 = rho_k * Tsad / (eta_k + Tsad) - mu_k * Tsad - del_k
    j12 = Esad * (rho_k * eta_k / ((eta_k + Tsad) ** 2) - mu_k)
    j21 = -Tsad
    j22 = alp_k * (1.0 - 2.0 * bet_k * Tsad) - Esad
    trJ = j11 + j22
    detJ = j11 * j22 - j12 * j21
    lam_s = 0.5 * (trJ - math.sqrt(trJ * trJ - 4.0 * detJ))
    lam_u = 0.5 * (trJ + math.sqrt(trJ * trJ - 4.0 * detJ))
    slope_exact = (lam_s - j11) / j12

    def bisect_kuz_T(E0):
        lo, hi = 50.0, 400.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            st = [E0, mid]
            escaped = False
            for _ in range(400):
                st = rk4_step(
                    lambda tv, y: [
                        sig + rho_k * y[0] * y[1] / (eta_k + y[1]) - mu_k * y[0] * y[1] - del_k * y[0],
                        alp_k * y[1] * (1.0 - bet_k * y[1]) - y[0] * y[1],
                    ],
                    st,
                    0.1,
                )
                if st[1] > 380.0:
                    escaped = True
                    break
                if st[1] < 20.0:
                    break
            if escaped:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    T_sep_sad = bisect_kuz_T(Esad)
    dE = 0.005
    slope_num = (bisect_kuz_T(Esad + dE) - bisect_kuz_T(Esad - dE)) / (2.0 * dE)

    ms_errs = []
    for y0 in [0.0, 0.5, 1.2]:
        lo_x, hi_x = -0.8, 0.8
        for _ in range(45):
            mid_x = 0.5 * (lo_x + hi_x)
            x, y, dt_m = mid_x, y0, 0.05
            for _ in range(200):
                fm = lambda xv, yv: (xv - xv ** 3 - 10.0 * xv * yv * yv, -(1.0 + xv * xv) * yv)
                k1x, k1y = fm(x, y)
                k2x, k2y = fm(x + 0.5 * dt_m * k1x, y + 0.5 * dt_m * k1y)
                k3x, k3y = fm(x + 0.5 * dt_m * k2x, y + 0.5 * dt_m * k2y)
                k4x, k4y = fm(x + dt_m * k3x, y + dt_m * k3y)
                x += (dt_m / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                y += (dt_m / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
                if abs(x) > 0.95:
                    break
            if x > 0.0:
                hi_x = mid_x
            else:
                lo_x = mid_x
        ms_errs.append(abs(0.5 * (lo_x + hi_x)))

    return {
        "E_0": (sig / del_k, 0.0),
        "E_dorm": roots[0],
        "E_sad": (Esad, Tsad),
        "E_esc": roots[2],
        "lam_s": lam_s,
        "lam_u": lam_u,
        "T_sep_sad": T_sep_sad,
        "sad_err": abs(T_sep_sad - Tsad),
        "slope_exact": slope_exact,
        "slope_num": slope_num,
        "slope_rel_err": abs(slope_num - slope_exact) / abs(slope_exact),
        "maier_stein_max_err": max(ms_errs),
    }


def run_v6_marino2008_lhs_prcc_dummy():
    """V6: Marino et al. (2008) LHS-PRCC monotone test with exact null dummy parameter."""
    rng = random.Random(20261116)
    N_m = 240
    X_m = [[0.0] * 4 for _ in range(N_m)]
    for j in range(4):
        perm = list(range(N_m))
        rng.shuffle(perm)
        for i in range(N_m):
            X_m[i][j] = 1.0 + 2.0 * ((perm[i] + rng.random()) / N_m)
    Y_m = [math.exp(2.0 * r[0]) * (r[1] ** 3) / (r[2] ** 2) + 0.0 * r[3] for r in X_m]
    prccs = compute_prcc_matrix(X_m, Y_m)
    df = N_m - 2 - 3
    t_stats = [g * math.sqrt(df / max(1.0e-15, 1.0 - g * g)) for g in prccs]
    return {
        "N": N_m,
        "seed": 20261116,
        "prccs": prccs,
        "t_stats": t_stats,
    }


# ==============================================================================
# BENCHMARK V7: AUTONOMOUS 4D SIRSV/SIRS/SIR EPIDEMIOLOGICAL BENCHMARK
# Pre-existing baseline literature: Kermack & McKendrick (1927); Hethcote (2000)
# Testing Operators O1-O6 on autonomous multi-compartment dynamics
# ==============================================================================
P_SIRSV = {
    "R0": 3.016540569360357,
    "xi": 0.49865705161955964,
    "rho": 0.019863805706324063,
}
Y0_SIRSV = (0.99, 0.01, 0.0, 0.0)


def _mat_mul_v7(A, B):
    m, k, n = len(A), len(B), len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]


def _mat_T_v7(A):
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def _solve_linear_complex_v7(A_in, b_in):
    n = len(b_in)
    aug = [[complex(A_in[r][c]) for c in range(n)] + [complex(b_in[r])] for r in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        if abs(pv) < 1e-18:
            raise ValueError("Singular complex matrix")
        inv_pv = 1.0 / pv
        for k in range(col, n + 1):
            aug[col][k] *= inv_pv
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                fac = aug[r][col]
                for k in range(col, n + 1):
                    aug[r][k] -= fac * aug[col][k]
    return [aug[r][n] for r in range(n)]


def _invert_matrix_real_v7(M_in):
    n = len(M_in)
    aug = [list(map(float, M_in[r])) + [1.0 if r == c else 0.0 for c in range(n)] for r in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        if abs(pv) < 1e-18:
            raise ValueError("Singular matrix inverse")
        inv_pv = 1.0 / pv
        for k in range(col, 2 * n):
            aug[col][k] *= inv_pv
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                fac = aug[r][col]
                for k in range(col, 2 * n):
                    aug[r][k] -= fac * aug[col][k]
    return [row[n:] for row in aug]


def _eigvals_general_v7(A_in, max_iter=500):
    n = len(A_in)
    if n == 0:
        return []
    if n == 1:
        return [complex(A_in[0][0])]
    H = [[complex(A_in[r][c]) for c in range(n)] for r in range(n)]
    for k in range(n - 2):
        col_norm = math.sqrt(sum(abs(H[r][k]) ** 2 for r in range(k + 1, n)))
        if col_norm < 1e-15:
            continue
        x0 = H[k + 1][k]
        phase = x0 / abs(x0) if abs(x0) > 1e-18 else 1.0 + 0.0j
        v = [H[r][k] for r in range(k + 1, n)]
        v[0] += phase * col_norm
        vn = math.sqrt(sum(abs(z) ** 2 for z in v))
        if vn < 1e-16:
            continue
        u = [z / vn for z in v]
        m = len(u)
        for c in range(k, n):
            dot = sum(u[i].conjugate() * H[k + 1 + i][c] for i in range(m))
            for i in range(m):
                H[k + 1 + i][c] -= 2.0 * u[i] * dot
        for r in range(n):
            dot = sum(H[r][k + 1 + i] * u[i] for i in range(m))
            for i in range(m):
                H[r][k + 1 + i] -= 2.0 * dot * u[i].conjugate()

    eigs = []
    m = n - 1
    it = 0
    while m > 0 and it < max_iter * n:
        it += 1
        def_idx = m
        while def_idx > 0:
            scale = abs(H[def_idx - 1][def_idx - 1]) + abs(H[def_idx][def_idx])
            if abs(H[def_idx][def_idx - 1]) <= 1e-13 * max(1.0, scale):
                H[def_idx][def_idx - 1] = 0.0j
                if def_idx == m:
                    eigs.append(H[m][m])
                    m -= 1
                break
            def_idx -= 1
        if m <= 0:
            break
        if H[m][m - 1] == 0.0j:
            continue
        l_start = def_idx
        a = H[m - 1][m - 1]
        b = H[m - 1][m]
        c = H[m][m - 1]
        d = H[m][m]
        tr = a + d
        det = a * d - b * c
        disc = cmath.sqrt(tr * tr - 4.0 * det)
        r1 = 0.5 * (tr + disc)
        r2 = 0.5 * (tr - disc)
        shift = r1 if abs(r1 - d) <= abs(r2 - d) else r2
        if it % 29 == 0:
            shift = d + abs(H[m][m - 1]) * (0.75 + 0.433j)

        for i in range(l_start, m + 1):
            H[i][i] -= shift
        cs, sn = [], []
        for i in range(l_start, m):
            x = H[i][i]
            y = H[i + 1][i]
            r = math.hypot(abs(x), abs(y))
            if r < 1e-18:
                c_g, s_g = 1.0 + 0.0j, 0.0j
            else:
                c_g = x.conjugate() / r
                s_g = y.conjugate() / r
            cs.append(c_g)
            sn.append(s_g)
            for col in range(i, m + 1):
                t1 = c_g * H[i][col] + s_g * H[i + 1][col]
                t2 = -s_g.conjugate() * H[i][col] + c_g.conjugate() * H[i + 1][col]
                H[i][col], H[i + 1][col] = t1, t2
        for idx, i in enumerate(range(l_start, m)):
            c_g, s_g = cs[idx], sn[idx]
            for row in range(l_start, min(m + 1, i + 3)):
                t1 = H[row][i] * c_g.conjugate() + H[row][i + 1] * s_g.conjugate()
                t2 = -H[row][i] * s_g + H[row][i + 1] * c_g
                H[row][i], H[row][i + 1] = t1, t2
        for i in range(l_start, m + 1):
            H[i][i] += shift
    if m == 0:
        eigs.append(H[0][0])
    while len(eigs) < n:
        idx = n - 1 - len(eigs)
        eigs.append(H[idx][idx])
    return eigs


def _find_sirs_hopf_crossings_v7(k, r0):
    if k is None:
        crossings = []
        prev_res, prev_tw = None, None
        for it in range(10, 8000):
            tw = it * 0.01
            mu = (r0 - 1.0) / (1.0 + tw)
            if not (0.0 < mu < 2.0):
                prev_res = None
                continue
            w = math.sqrt(mu * (2.0 - mu))
            if w > 1.0:
                prev_res = None
                continue
            ang = (2.0 * math.pi - math.asin(w)) if mu >= 1.0 else (math.pi + math.asin(w))
            res = w * tw - ang
            if prev_res is not None and prev_res * res <= 0.0:
                lo, hi = prev_tw, tw
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    mm = (r0 - 1.0) / (1.0 + mid)
                    ww = math.sqrt(mm * (2.0 - mm))
                    aa = (2.0 * math.pi - math.asin(ww)) if mm >= 1.0 else (math.pi + math.asin(ww))
                    rm = ww * mid - aa
                    if rm * prev_res <= 0.0:
                        hi = mid
                    else:
                        lo = mid
                        prev_res = rm
                tw_s = 0.5 * (lo + hi)
                mm = (r0 - 1.0) / (1.0 + tw_s)
                w_s = math.sqrt(mm * (2.0 - mm))
                lam = 1j * w_s
                dmu_dt = -mm / (1.0 + tw_s)
                g = cmath.exp(-lam * tw_s)
                dF_dlam = 2.0 * lam + mm + mm * tw_s * g
                dF_dt = dmu_dt * lam + dmu_dt * (1.0 - g) + mm * lam * g
                crossings.append((tw_s, w_s, (-dF_dt / dF_dlam).real))
            prev_res, prev_tw = res, tw
        return crossings

    phi_lo = math.pi + 1e-6
    phi_hi = min(0.5 * k * math.pi, 2.0 * math.pi) - 1e-6
    if phi_lo >= phi_hi:
        return []
    n_scan = 2500
    grid = []
    for i in range(n_scan + 1):
        phi = phi_lo + (phi_hi - phi_lo) * i / n_scan
        th = phi / k
        ck = math.cos(th) ** k
        w = -ck * math.sin(phi)
        if w <= 1e-9:
            continue
        tw = (k * math.tan(th)) / w
        denom = 1.0 - ck * math.cos(phi)
        if denom <= 1e-12:
            continue
        mu = (w * w) / denom
        r0_c = 1.0 + mu * (1.0 + tw)
        grid.append((phi, r0_c))
    crossings = []
    for i in range(len(grid) - 1):
        p0, f0 = grid[i][0], grid[i][1] - r0
        p1, f1 = grid[i + 1][0], grid[i + 1][1] - r0
        if f0 * f1 <= 0.0:
            lo, hi = p0, p1
            flo = f0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                th = mid / k
                ck = math.cos(th) ** k
                w = -ck * math.sin(mid)
                tw = (k * math.tan(th)) / w
                mu = (w * w) / (1.0 - ck * math.cos(mid))
                fmid = 1.0 + mu * (1.0 + tw) - r0
                if flo * fmid <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    flo = fmid
            phi_s = 0.5 * (lo + hi)
            th = phi_s / k
            ck = math.cos(th) ** k
            w_s = -ck * math.sin(phi_s)
            tw_s = (k * math.tan(th)) / w_s
            lam = 1j * w_s
            mm = (r0 - 1.0) / (1.0 + tw_s)
            dmu_dt = -mm / (1.0 + tw_s)
            g = (1.0 + lam * tw_s / k) ** (-k)
            dg_dlam = -tw_s * ((1.0 + lam * tw_s / k) ** (-k - 1))
            dg_dt = -lam * ((1.0 + lam * tw_s / k) ** (-k - 1))
            dF_dlam = 2.0 * lam + mm - mm * dg_dlam
            dF_dt = dmu_dt * lam + dmu_dt * (1.0 - g) - mm * dg_dt
            crossings.append((tw_s, w_s, (-dF_dt / dF_dlam).real))
    crossings.sort(key=lambda x: x[0])
    return crossings


def _compute_kuznetsov_l1_and_vecs_v7(k, tw, w, r0):
    n = k + 1
    mu = (r0 - 1.0) / (1.0 + tw)
    r_rate = k / tw
    A = [[0.0] * n for _ in range(n)]
    for col in range(n):
        A[0][col] = -mu
    A[1][0] = 1.0
    A[1][1] = -r_rate
    for j in range(2, n):
        A[j][j - 1] = r_rate
        A[j][j] = -r_rate

    denom = 1j * w + r_rate
    q = [1.0 + 0.0j, 1.0 / denom]
    for _j in range(2, n):
        q.append(q[-1] * (r_rate / denom))
    qn = math.sqrt(sum(abs(z) ** 2 for z in q))
    q = [z / qn for z in q]

    p_raw = [0j] * n
    p_raw[0] = 1.0 + 0.0j
    d_adj = r_rate - 1j * w
    p_raw[n - 1] = -mu / d_adj
    for j in range(n - 2, 0, -1):
        p_raw[j] = (-mu + r_rate * p_raw[j + 1]) / d_adj
    ip_raw = sum(p_raw[j].conjugate() * q[j] for j in range(n))
    p = [z / ip_raw.conjugate() for z in p_raw]
    biorth_err = abs(sum(p[j].conjugate() * q[j] for j in range(n)) - 1.0)

    def B_form(u, v):
        su, sv = sum(u), sum(v)
        out = [0j] * n
        out[0] = -r0 * (u[0] * sv + v[0] * su)
        return out

    q_bar = [z.conjugate() for z in q]
    A_c = [[complex(A[r_i][c_i]) for c_i in range(n)] for r_i in range(n)]
    M2 = [[(2j * w if r_i == c_i else 0j) - complex(A[r_i][c_i]) for c_i in range(n)] for r_i in range(n)]
    invA_b = _solve_linear_complex_v7(A_c, B_form(q, q_bar))
    invM_b = _solve_linear_complex_v7(M2, B_form(q, q))
    comb = [-2.0 * B_form(q, invA_b)[j] + B_form(q_bar, invM_b)[j] for j in range(n)]
    l1 = sum(p[j].conjugate() * comb[j] for j in range(n)).real / (2.0 * w)
    return l1, biorth_err


def _hermite_eval_scalar_v7(t_query, t_grid, i_hist, di_hist, dt):
    if t_query < 0.0:
        return 0.0
    idx = int(t_query / dt)
    if idx >= len(t_grid) - 1:
        idx = len(t_grid) - 2
    u = max(0.0, min(1.0, (t_query - t_grid[idx]) / dt))
    u2, u3 = u * u, u * u * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * i_hist[idx] + h10 * dt * di_hist[idx] + h01 * i_hist[idx + 1] + h11 * dt * di_hist[idx + 1]


def _average_ranks_v7(vals):
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for m in range(i, j + 1):
            ranks[order[m]] = avg
        i = j + 1
    return ranks


def _prcc_from_samples_v7(inputs_cols, y_col):
    n = len(y_col)
    p_dim = len(inputs_cols)
    cols = [_average_ranks_v7(c) for c in inputs_cols] + [_average_ranks_v7(y_col)]
    k_tot = p_dim + 1
    means = [sum(c) / n for c in cols]
    sds = [math.sqrt(sum((v - means[idx]) ** 2 for v in cols[idx])) for idx in range(k_tot)]
    C_mat = [[0.0] * k_tot for _ in range(k_tot)]
    for a in range(k_tot):
        C_mat[a][a] = 1.0
        for b in range(a + 1, k_tot):
            cov = sum((cols[a][i] - means[a]) * (cols[b][i] - means[b]) for i in range(n))
            val = cov / (sds[a] * sds[b])
            C_mat[a][b] = C_mat[b][a] = val
    P_inv = _invert_matrix_real_v7(C_mat)
    df = n - 2 - (p_dim - 1)
    out = []
    for j in range(p_dim):
        prcc = -P_inv[j][k_tot - 1] / math.sqrt(P_inv[j][j] * P_inv[k_tot - 1][k_tot - 1])
        t_stat = prcc * math.sqrt(df / max(1e-15, 1.0 - prcc * prcc))
        z_approx = abs(t_stat) * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + t_stat * t_stat / (2.0 * df))
        p_approx = math.erfc(z_approx / math.sqrt(2.0))
        out.append((prcc, t_stat, p_approx))
    return out


def run_v7_sirsv_epidemic_cross_domain_benchmark():
    """V7: Cross-domain benchmark on autonomous 4D SIRSV/SIRS/SIR epidemic model evaluating Operators O1-O6."""
    r0, xi, rho = P_SIRSV["R0"], P_SIRSV["xi"], P_SIRSV["rho"]

    # 1. Operator O1: SIR peak + dyadic RK4 order + cascade mass
    sir_exact_peak = 1.0 - (1.0 + math.log(0.99 * r0)) / r0
    dt_p = 0.025
    s, iv, rv, vv = Y0_SIRSV
    n_steps = int(round(12.0 / dt_p))
    best_i = iv
    prev = (s, iv, r0 * s * iv - iv)
    for _ in range(n_steps):
        k1 = (-r0 * s * iv, r0 * s * iv - iv, iv, 0.0)
        k2 = (-r0 * (s + 0.5*dt_p*k1[0]) * (iv + 0.5*dt_p*k1[1]), r0 * (s + 0.5*dt_p*k1[0]) * (iv + 0.5*dt_p*k1[1]) - (iv + 0.5*dt_p*k1[1]), iv + 0.5*dt_p*k1[1], 0.0)
        k3 = (-r0 * (s + 0.5*dt_p*k2[0]) * (iv + 0.5*dt_p*k2[1]), r0 * (s + 0.5*dt_p*k2[0]) * (iv + 0.5*dt_p*k2[1]) - (iv + 0.5*dt_p*k2[1]), iv + 0.5*dt_p*k2[1], 0.0)
        k4 = (-r0 * (s + dt_p*k3[0]) * (iv + dt_p*k3[1]), r0 * (s + dt_p*k3[0]) * (iv + dt_p*k3[1]) - (iv + dt_p*k3[1]), iv + dt_p*k3[1], 0.0)
        s_n = s + (dt_p / 6.0) * (k1[0] + 2.0*k2[0] + 2.0*k3[0] + k4[0])
        i_n = iv + (dt_p / 6.0) * (k1[1] + 2.0*k2[1] + 2.0*k3[1] + k4[1])
        di_n = r0 * s_n * i_n - i_n
        if prev[2] >= 0.0 >= di_n:
            lo, hi = 0.0, 1.0
            for _b in range(50):
                u = 0.5 * (lo + hi)
                u2 = u * u
                der = ((6.0*u2 - 6.0*u)*prev[1] + (-6.0*u2 + 6.0*u)*i_n)/dt_p + (3.0*u2 - 4.0*u + 1.0)*prev[2] + (3.0*u2 - 2.0*u)*di_n
                if der > 0.0: lo = u
                else: hi = u
            u = 0.5 * (lo + hi)
            u2, u3 = u*u, u*u*u
            i_peak = (2*u3 - 3*u2 + 1)*prev[1] + (u3 - 2*u2 + u)*dt_p*prev[2] + (-2*u3 + 3*u2)*i_n + (u3 - u2)*dt_p*di_n
            best_i = max(best_i, i_peak)
        s, iv = s_n, i_n
        prev = (s, iv, di_n)
    sir_rk4_peak = best_i
    sir_peak_rel_err = abs(sir_rk4_peak - sir_exact_peak) / sir_exact_peak

    def integrate_sirsv_fast(dt_v):
        h_h = 0.5 * dt_v
        h_6 = dt_v / 6.0
        sv, iv_v, rv_v = 0.99, 0.01, 0.0
        for _ in range(int(round(5.0 / dt_v))):
            ds1 = -r0*sv*iv_v + xi*rv_v; di1 = r0*sv*iv_v - iv_v; dr1 = iv_v - (xi+rho)*rv_v
            s2 = sv + h_h*ds1; i2 = iv_v + h_h*di1; r2 = rv_v + h_h*dr1
            ds2 = -r0*s2*i2 + xi*r2; di2 = r0*s2*i2 - i2; dr2 = i2 - (xi+rho)*r2
            s3 = sv + h_h*ds2; i3 = iv_v + h_h*di2; r3 = rv_v + h_h*dr2
            ds3 = -r0*s3*i3 + xi*r3; di3 = r0*s3*i3 - i3; dr3 = i3 - (xi+rho)*r3
            s4 = sv + dt_v*ds3; i4 = iv_v + dt_v*di3; r4 = rv_v + dt_v*dr3
            ds4 = -r0*s4*i4 + xi*r4; di4 = r0*s4*i4 - i4; dr4 = i4 - (xi+rho)*r4
            sv += h_6 * (ds1 + 2.0*ds2 + 2.0*ds3 + ds4)
            iv_v += h_6 * (di1 + 2.0*di2 + 2.0*di3 + di4)
            rv_v += h_6 * (dr1 + 2.0*dr2 + 2.0*dr3 + dr4)
        return sv, iv_v, rv_v, 1.0 - sv - iv_v - rv_v

    ref_st = integrate_sirsv_fast(0.00125)
    errs_dyadic = []
    for dt_v in (0.025, 0.0125, 0.00625):
        st = integrate_sirsv_fast(dt_v)
        errs_dyadic.append(math.sqrt(sum((st[c] - ref_st[c])**2 for c in range(4))))
    rk4_emp_order = math.log(errs_dyadic[1] / errs_dyadic[2]) / math.log(2.0)

    tw_c = 1.0 / xi
    rw_c = 4.0 / tw_c
    sc, ic, vc = 0.99, 0.01, 0.0
    rc = [0.0] * 4
    dt_c = 0.025
    max_cascade_mass_err = 0.0
    for _ in range(1200):
        def rk_c(s_, i_, r_):
            ds = -r0*s_*i_ + rw_c*r_[-1]
            di = r0*s_*i_ - i_
            dr = [i_ - (rw_c + rho)*r_[0]] + [rw_c*r_[j-1] - (rw_c + rho)*r_[j] for j in range(1, 4)]
            dv = rho * sum(r_)
            return ds, di, dr, dv
        k1 = rk_c(sc, ic, rc)
        k2 = rk_c(sc + 0.5*dt_c*k1[0], ic + 0.5*dt_c*k1[1], [rc[j] + 0.5*dt_c*k1[2][j] for j in range(4)])
        k3 = rk_c(sc + 0.5*dt_c*k2[0], ic + 0.5*dt_c*k2[1], [rc[j] + 0.5*dt_c*k2[2][j] for j in range(4)])
        k4 = rk_c(sc + dt_c*k3[0], ic + dt_c*k3[1], [rc[j] + dt_c*k3[2][j] for j in range(4)])
        sc += (dt_c/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        ic += (dt_c/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        rc = [rc[j] + (dt_c/6.0)*(k1[2][j] + 2*k2[2][j] + 2*k3[2][j] + k4[2][j]) for j in range(4)]
        vc += (dt_c/6.0)*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
        max_cascade_mass_err = max(max_cascade_mass_err, abs(sc + ic + sum(rc) + vc - 1.0))

    # 2. Operator O1/GSPT: Little Law + Fenichel slow manifold & overshoot
    tw = 1.0 / xi
    s_herd = 1.0 / r0
    v_crit = 1.0 - s_herd
    i_end = (1.0 - s_herd) / (1.0 + tw)
    littles_max_res = 0.0
    for k in (1, 2, 4, 16):
        rw = k / tw
        littles_max_res = max(littles_max_res, abs(k * (i_end / rw) - tw * i_end))

    dt = 0.05
    h_h = 0.5 * dt
    h_6 = dt / 6.0
    s, iv, rv, vv = 0.99, 0.01, 0.0, 0.0
    err_30_90 = 0.0
    for step in range(1, int(1800.0 / dt) + 1):
        ds1 = -r0*s*iv + xi*rv; di1 = r0*s*iv - iv; dr1 = iv - (xi+rho)*rv; dv1 = rho*rv
        s2 = s + h_h*ds1; i2 = iv + h_h*di1; r2 = rv + h_h*dr1; v2 = vv + h_h*dv1
        ds2 = -r0*s2*i2 + xi*r2; di2 = r0*s2*i2 - i2; dr2 = i2 - (xi+rho)*r2; dv2 = rho*r2
        s3 = s + h_h*ds2; i3 = iv + h_h*di2; r3 = rv + h_h*dr2; v3 = vv + h_h*dv2
        ds3 = -r0*s3*i3 + xi*r3; di3 = r0*s3*i3 - i3; dr3 = i3 - (xi+rho)*r3; dv3 = rho*r3
        s4 = s + dt*ds3; i4 = iv + dt*di3; r4 = rv + dt*dr3; v4 = vv + dt*dv3
        ds4 = -r0*s4*i4 + xi*r4; di4 = r0*s4*i4 - i4; dr4 = i4 - (xi+rho)*r4; dv4 = rho*r4
        s += h_6 * (ds1 + 2.0*ds2 + 2.0*ds3 + ds4)
        iv += h_6 * (di1 + 2.0*di2 + 2.0*di3 + di4)
        rv += h_6 * (dr1 + 2.0*dr2 + 2.0*dr3 + dr4)
        vv += h_6 * (dv1 + 2.0*dv2 + 2.0*dv3 + dv4)
        t_v = step * dt
        if 30.0 <= t_v <= 90.0:
            i_qs = max(0.0, (xi / (1.0 + xi)) * (v_crit - vv))
            err_30_90 = max(err_30_90, abs(iv - i_qs))
    dV_over = vv - v_crit

    # 3. Operator O3: SIRS Hopf atlas
    hopf_rows = []
    for k in (1, 4, 11, 12, 13, 16, 32, None):
        cr = _find_sirs_hopf_crossings_v7(k, r0)
        hopf_rows.append({
            "k": "RFDE" if k is None else k,
            "n_crossings": len(cr),
            "tau_w_minus": cr[0][0] if cr else None,
            "omega_minus": cr[0][1] if cr else None,
            "cross_speed_minus": cr[0][2] if cr else None,
            "tau_w_plus": cr[1][0] if len(cr) > 1 else None,
            "cross_speed_plus": cr[1][2] if len(cr) > 1 else None,
        })

    # 4. Operator O4: Kuznetsov l1 & Transverse Floquet Monodromy (k=13, tw=12.5)
    c12 = _find_sirs_hopf_crossings_v7(12, r0)
    c13 = _find_sirs_hopf_crossings_v7(13, r0)
    l1_12, _ = _compute_kuznetsov_l1_and_vecs_v7(12, c12[0][0], c12[0][1], r0)
    l1_13, _ = _compute_kuznetsov_l1_and_vecs_v7(13, c13[0][0], c13[0][1], r0)

    k_f, tw_f = 13, 12.5
    n_f = k_f + 1
    rw_f = k_f / tw_f
    i_eq_f = (r0 - 1.0) / (r0 * (1.0 + tw_f))
    r_eq_f = i_eq_f / rw_f

    def f_red(st):
        s_v = 1.0 - sum(st)
        out = [0.0] * n_f
        out[0] = (r0 * s_v - 1.0) * st[0]
        out[1] = st[0] - rw_f * st[1]
        for j in range(2, n_f):
            out[j] = rw_f * (st[j - 1] - st[j])
        return out

    def jac_red(st):
        s_v = 1.0 - sum(st)
        J = [[0.0] * n_f for _ in range(n_f)]
        J[0][0] = (r0 * s_v - 1.0) - r0 * st[0]
        for col in range(1, n_f):
            J[0][col] = -r0 * st[0]
        J[1][0] = 1.0
        J[1][1] = -rw_f
        for j in range(2, n_f):
            J[j][j - 1] = rw_f
            J[j][j] = -rw_f
        return J

    def rk4_step_red(st, dt_s):
        k1 = f_red(st)
        k2 = f_red([st[m] + 0.5 * dt_s * k1[m] for m in range(n_f)])
        k3 = f_red([st[m] + 0.5 * dt_s * k2[m] for m in range(n_f)])
        k4 = f_red([st[m] + dt_s * k3[m] for m in range(n_f)])
        return [st[m] + (dt_s / 6.0) * (k1[m] + 2.0 * k2[m] + 2.0 * k3[m] + k4[m]) for m in range(n_f)]

    y = [i_eq_f + 0.015] + [r_eq_f] * k_f
    for _ in range(int(1500.0 / 0.1)):
        y = rk4_step_red(y, 0.1)

    crossings = []
    dt_c = 0.05
    for step in range(1, int(55.0 / dt_c)):
        y_prev = list(y)
        y = rk4_step_red(y, dt_c)
        if y_prev[0] < i_eq_f <= y[0]:
            f0 = f_red(y_prev)[0]
            f1 = f_red(y)[0]
            lo, hi = 0.0, 1.0
            for _ in range(35):
                u = 0.5 * (lo + hi)
                u2, u3 = u * u, u * u * u
                val = (2*u3 - 3*u2 + 1)*y_prev[0] + (u3 - 2*u2 + u)*dt_c*f0 + (-2*u3 + 3*u2)*y[0] + (u3 - u2)*dt_c*f1
                if val < i_eq_f: lo = u
                else: hi = u
            u = 0.5 * (lo + hi)
            y_cross = []
            fp, fn = f_red(y_prev), f_red(y)
            u2, u3 = u * u, u * u * u
            for m in range(n_f):
                y_cross.append((2*u3 - 3*u2 + 1)*y_prev[m] + (u3 - 2*u2 + u)*dt_c*fp[m] + (-2*u3 + 3*u2)*y[m] + (u3 - u2)*dt_c*fn[m])
            crossings.append(((step - 1 + u) * dt_c, y_cross))
            if len(crossings) == 2:
                break
    T_per = crossings[1][0] - crossings[0][0]
    y_cyc = list(crossings[0][1])

    n_sub = max(150, int(round(T_per / 0.1)))
    h_per = T_per / n_sub
    Phi = [[1.0 if r == c else 0.0 for c in range(n_f)] for r in range(n_f)]
    zc = list(y_cyc)
    def rhs_aug(st, M):
        return f_red(st), _mat_mul_v7(jac_red(st), M)
    for _ in range(n_sub):
        f1, K1 = rhs_aug(zc, Phi)
        z2 = [zc[m] + 0.5 * h_per * f1[m] for m in range(n_f)]
        P2 = [[Phi[r][c] + 0.5 * h_per * K1[r][c] for c in range(n_f)] for r in range(n_f)]
        f2, K2 = rhs_aug(z2, P2)
        z3 = [zc[m] + 0.5 * h_per * f2[m] for m in range(n_f)]
        P3 = [[Phi[r][c] + 0.5 * h_per * K2[r][c] for c in range(n_f)] for r in range(n_f)]
        f3, K3 = rhs_aug(z3, P3)
        z4 = [zc[m] + h_per * f3[m] for m in range(n_f)]
        P4 = [[Phi[r][c] + h_per * K3[r][c] for c in range(n_f)] for r in range(n_f)]
        f4, K4 = rhs_aug(z4, P4)
        for m in range(n_f):
            zc[m] += (h_per / 6.0) * (f1[m] + 2.0 * f2[m] + 2.0 * f3[m] + f4[m])
        for r in range(n_f):
            for c in range(n_f):
                Phi[r][c] += (h_per / 6.0) * (K1[r][c] + 2.0 * K2[r][c] + 2.0 * K3[r][c] + K4[r][c])

    f0_cyc = f_red(y_cyc)
    f0_norm = math.sqrt(sum(v * v for v in f0_cyc))
    v_tan = [v / f0_norm for v in f0_cyc]
    Mv_tan = [sum(Phi[r][c] * v_tan[c] for c in range(n_f)) for r in range(n_f)]
    tangent_mu1_err = math.sqrt(sum((Mv_tan[r] - v_tan[r]) ** 2 for r in range(n_f)))

    w_vec = list(v_tan)
    w_vec[0] += 1.0 if v_tan[0] >= 0.0 else -1.0
    wn2 = sum(u * u for u in w_vec)
    Q_mat = [[(1.0 if r == c else 0.0) - 2.0 * w_vec[r] * w_vec[c] / wn2 for c in range(n_f)] for r in range(n_f)]
    M_tilde = _mat_mul_v7(_mat_mul_v7(_mat_T_v7(Q_mat), Phi), Q_mat)
    M_perp = [[M_tilde[r][c] for c in range(1, n_f)] for r in range(1, n_f)]
    eigs_perp = _eigvals_general_v7(M_perp)
    mags_perp = sorted([abs(ev) for ev in eigs_perp], reverse=True)
    max_perp_mult = mags_perp[0]
    lambda_perp = math.log(max_perp_mult) / T_per

    # 5. Operator O2: Hermite RFDE & Erlang-k convergence
    tw = 1.0 / xi
    dt_r = 0.025
    n_steps_r = int(round(100.0 / dt_r))
    gamma_w = tw * rho
    surv_delay = math.exp(-gamma_w)
    s, i_v, r_v, v = Y0_SIRSV
    t_g = [0.0]
    i_g = [i_v]
    di_g = [r0 * s * i_v - i_v]

    def i_del(tq):
        return _hermite_eval_scalar_v7(tq, t_g, i_g, di_g, dt_r)

    for step in range(n_steps_r):
        t = step * dt_r
        id_0 = i_del(t - tw)
        id_m = i_del(t + 0.5 * dt_r - tw)
        id_1 = i_del(t + dt_r - tw)

        def rk(sv, iv, rv, idl):
            in_w = surv_delay * idl
            return (-r0*sv*iv + in_w, r0*sv*iv - iv, iv - rho*rv - in_w, rho*rv)

        k1 = rk(s, i_v, r_v, id_0)
        k2 = rk(s + 0.5*dt_r*k1[0], i_v + 0.5*dt_r*k1[1], r_v + 0.5*dt_r*k1[2], id_m)
        k3 = rk(s + 0.5*dt_r*k2[0], i_v + 0.5*dt_r*k2[1], r_v + 0.5*dt_r*k2[2], id_m)
        k4 = rk(s + dt_r*k3[0], i_v + dt_r*k3[1], r_v + dt_r*k3[2], id_1)
        s += (dt_r/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        i_v += (dt_r/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        r_v += (dt_r/6.0)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
        v += (dt_r/6.0)*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
        t_g.append((step + 1) * dt_r)
        i_g.append(i_v)
        di_g.append(r0 * s * i_v - i_v)

    trough_rfde = min(i_g[m] for m, t in enumerate(t_g) if 4.0 <= t <= 9.5)
    rebound_rfde = max(i_g[m] for m, t in enumerate(t_g) if 6.5 <= t <= 16.0)
    conv_rows = []
    for k in (1, 2, 4, 8, 16, 32):
        rw_k = k / tw
        sk, ik = Y0_SIRSV[0], Y0_SIRSV[1]
        rk_l = [0.0] * k
        ik_hist = [ik]
        for _ in range(n_steps_r):
            def rk_s(sv, iv, rl):
                ds = -r0*sv*iv + rw_k*rl[-1]
                di = r0*sv*iv - iv
                dr = [iv - (rw_k + rho)*rl[0]] + [rw_k*rl[j-1] - (rw_k + rho)*rl[j] for j in range(1, k)]
                return ds, di, dr
            k1 = rk_s(sk, ik, rk_l)
            k2 = rk_s(sk + 0.5*dt_r*k1[0], ik + 0.5*dt_r*k1[1], [rk_l[j] + 0.5*dt_r*k1[2][j] for j in range(k)])
            k3 = rk_s(sk + 0.5*dt_r*k2[0], ik + 0.5*dt_r*k2[1], [rk_l[j] + 0.5*dt_r*k2[2][j] for j in range(k)])
            k4 = rk_s(sk + dt_r*k3[0], ik + dt_r*k3[1], [rk_l[j] + dt_r*k3[2][j] for j in range(k)])
            sk += (dt_r/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            ik += (dt_r/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            rk_l = [rk_l[j] + (dt_r/6.0)*(k1[2][j] + 2*k2[2][j] + 2*k3[2][j] + k4[2][j]) for j in range(k)]
            ik_hist.append(ik)
        linf = max(abs(ik_hist[m] - i_g[m]) for m in range(len(t_g)))
        conv_rows.append({"k": k, "L_inf_vs_RFDE": linf})

    # 6. Operator O5: Shooting bisection for S_crit
    def max_I_for_S0(s0_val, i0_val, t_end=8.0):
        v0_val = max(0.0, 1.0 - s0_val - i0_val)
        sv, iv_v, rv_v, vv_v = s0_val, i0_val, 0.0, v0_val
        dt_s = 0.05
        h_h = 0.5 * dt_s
        h_6 = dt_s / 6.0
        mx_i = iv_v
        for _ in range(int(round(t_end / dt_s))):
            ds1 = -r0*sv*iv_v + xi*rv_v; di1 = r0*sv*iv_v - iv_v; dr1 = iv_v - (xi+rho)*rv_v
            s2 = sv + h_h*ds1; i2 = iv_v + h_h*di1; r2 = rv_v + h_h*dr1
            ds2 = -r0*s2*i2 + xi*r2; di2 = r0*s2*i2 - i2; dr2 = i2 - (xi+rho)*r2
            s3 = sv + h_h*ds2; i3 = iv_v + h_h*di2; r3 = rv_v + h_h*dr2
            ds3 = -r0*s3*i3 + xi*r3; di3 = r0*s3*i3 - i3; dr3 = i3 - (xi+rho)*r3
            s4 = sv + dt_s*ds3; i4 = iv_v + dt_s*di3; r4 = rv_v + dt_s*dr3
            ds4 = -r0*s4*i4 + xi*r4; di4 = r0*s4*i4 - i4; dr4 = i4 - (xi+rho)*r4
            sv += h_6 * (ds1 + 2.0*ds2 + 2.0*ds3 + ds4)
            iv_v += h_6 * (di1 + 2.0*di2 + 2.0*di3 + di4)
            rv_v += h_6 * (dr1 + 2.0*dr2 + 2.0*dr3 + dr4)
            if iv_v > mx_i: mx_i = iv_v
        return mx_i

    lo_c, hi_c = 0.15, 0.60
    for _ in range(42):
        mid = 0.5 * (lo_c + hi_c)
        if max_I_for_S0(mid, 1.0e-4, 8.0) > 1.0001e-4: hi_c = mid
        else: lo_c = mid
    s_crit_shot = 0.5 * (lo_c + hi_c)

    # 7. Operator O6: N=240 LHS-PRCC
    n_samples = 240
    specs = [("R0", 2.0, 4.5), ("xi", 0.2, 1.0), ("rho", 0.005, 0.05), ("I0", 0.002, 0.05), ("dummy", 0.0, 1.0)]
    rng = random.Random(20261116)
    X_cols = []
    for _, lo, hi in specs:
        perm = list(range(n_samples))
        rng.shuffle(perm)
        X_cols.append([lo + (hi - lo) * ((perm[i] + rng.random()) / n_samples) for i in range(n_samples)])
    y_imax, y_i100 = [], []
    dt_lhs = 0.1
    h_h = 0.5 * dt_lhs
    h_6 = dt_lhs / 6.0
    for i in range(n_samples):
        r0_i, xi_i, rho_i = X_cols[0][i], X_cols[1][i], X_cols[2][i]
        sv, iv_v, rv_v = 1.0 - X_cols[3][i], X_cols[3][i], 0.0
        mx_i = iv_v
        for _ in range(int(round(100.0 / dt_lhs))):
            ds1 = -r0_i*sv*iv_v + xi_i*rv_v; di1 = r0_i*sv*iv_v - iv_v; dr1 = iv_v - (xi_i+rho_i)*rv_v
            s2 = sv + h_h*ds1; i2 = iv_v + h_h*di1; r2 = rv_v + h_h*dr1
            ds2 = -r0_i*s2*i2 + xi_i*r2; di2 = r0_i*s2*i2 - i2; dr2 = i2 - (xi_i+rho_i)*r2
            s3 = sv + h_h*ds2; i3 = iv_v + h_h*di2; r3 = rv_v + h_h*dr2
            ds3 = -r0_i*s3*i3 + xi_i*r3; di3 = r0_i*s3*i3 - i3; dr3 = i3 - (xi_i+rho_i)*r3
            s4 = sv + dt_lhs*ds3; i4 = iv_v + dt_lhs*di3; r4 = rv_v + dt_lhs*dr3
            ds4 = -r0_i*s4*i4 + xi_i*r4; di4 = r0_i*s4*i4 - i4; dr4 = i4 - (xi_i+rho_i)*r4
            sv += h_6 * (ds1 + 2.0*ds2 + 2.0*ds3 + ds4)
            iv_v += h_6 * (di1 + 2.0*di2 + 2.0*di3 + di4)
            rv_v += h_6 * (dr1 + 2.0*dr2 + 2.0*dr3 + dr4)
            if iv_v > mx_i: mx_i = iv_v
        y_imax.append(mx_i)
        y_i100.append(iv_v)
    rp = _prcc_from_samples_v7(X_cols, y_imax)
    re = _prcc_from_samples_v7(X_cols, y_i100)
    prcc_rows = {specs[j][0]: {"prcc_Imax": rp[j][0], "p_Imax": rp[j][2], "prcc_I100": re[j][0], "p_I100": re[j][2]} for j in range(5)}

    return {
        "sir_exact_peak": sir_exact_peak,
        "sir_rk4_peak": sir_rk4_peak,
        "sir_peak_rel_err": sir_peak_rel_err,
        "rk4_emp_order": rk4_emp_order,
        "cascade_k4_mass_err": max_cascade_mass_err,
        "S_herd": s_herd,
        "V_crit": v_crit,
        "littles_law_max_res": littles_max_res,
        "fenichel_err_30_90": err_30_90,
        "dV_over": dV_over,
        "hopf_rows": hopf_rows,
        "l1_k12": l1_12,
        "l1_k13": l1_13,
        "period_T_k13_tw125": T_per,
        "tangent_mu1_residual": tangent_mu1_err,
        "max_transverse_multiplier": max_perp_mult,
        "transverse_floquet_exponent": lambda_perp,
        "tau_w": tw,
        "trough_rfde": trough_rfde,
        "rebound_rfde": rebound_rfde,
        "conv_rows": conv_rows,
        "S_crit_shot": s_crit_shot,
        "prcc": prcc_rows,
    }


def run_literature_oncology_benchmarks(p=P_NOM_JMB):
    """Run pure-stdlib RK4 head-to-head oncology & CAR-T model benchmarks (Comp Prop 5 & Table 11)."""
    p = dict(p)
    K_rve = p["K"]
    T0, I0, R0, C0 = 3200.0, 0.0, 300.0, 500.0

    def sim_bench(rhs_fn, y0, c_idx, dt=0.02, t_end=500.0):
        y = list(y0)
        t_clear = None
        t_max = y[0]
        c_max = y[c_idx]
        n_steps = int(round(t_end / dt))
        for s_i in range(n_steps):
            t_c = s_i * dt
            y_prev = list(y)
            y = rk4_step(rhs_fn, y, dt, t_c)
            if y[0] > t_max:
                t_max = y[0]
            if y[c_idx] > c_max:
                c_max = y[c_idx]
            if t_clear is None and y[0] <= 1.0 and y_prev[0] > 1.0:
                frac = (y_prev[0] - 1.0) / max(1.0e-15, y_prev[0] - y[0])
                t_clear = t_c + frac * dt
        return t_clear, t_max, c_max, y

    def bisect_sep(escapes_fn, lo=100.0, hi=5850.0, n_iter=18):
        if escapes_fn(lo) or not escapes_fn(hi):
            raise AssertionError("Separatrix bracket does not straddle escape threshold")
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            if escapes_fn(mid):
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    # 1. de Pillis et al. (2005, 2006) fractional-Hill sub-limit + boundary blowup check
    max_hill_diff = 0.0
    for Tv in (1.0, 50.0, 500.0, 3200.0, 5900.0):
        for Cv in (1.0, 50.0, 500.0, 1500.0):
            phi_reg = phi_CAR(Tv, Cv, p)
            ratio_l = (Cv / Tv) ** p["l"]
            phi_dp = p["delta_C"] * ratio_l / (p["s"] + ratio_l)
            max_hill_diff = max(max_hill_diff, abs(phi_reg - phi_dp))

    p_dp = dict(p, K_R=math.inf, theta_I=0.0)
    tc_dp, tmax_dp, cmax_dp, y_dp = sim_bench(
        lambda t_v, y: rhs_erlang(t_v, y, p_dp, tau=0.0, k=2),
        [T0, I0, R0, 0.0, 0.0, C0],
        c_idx=5,
        dt=0.02,
        t_end=500.0,
    )
    y_uncomp = [0.0, 0.0, 300.0, 0.0, 0.0, 0.0]
    y_comp = [0.0, 0.0, 300.0, 0.0, 0.0, 0.0]
    for s_i in range(int(50.0 / 0.05)):
        y_uncomp = rk4_step(lambda t_v, y: rhs_erlang(t_v, y, p_dp, tau=0.0, k=2), y_uncomp, 0.05, s_i * 0.05)
        y_comp = rk4_step(lambda t_v, y: rhs_erlang(t_v, y, p, tau=0.0, k=2), y_comp, 0.05, s_i * 0.05)

    # 2. Kuznetsov et al. (1994) RVE-scaled bilinear mass-action ODE
    alpha_kuz = 5.0e8 / K_rve
    n_rve = 1.101e-7 * alpha_kuz
    sigma_rve = 1.3e4 / alpha_kuz
    p_e = 0.1245
    g_rve = 2.019e7 / alpha_kuz
    m_rve = 3.422e-10 * alpha_kuz
    d_e = 0.0412

    def make_kuz_rhs(a_val):
        def _rhs(t_v, y):
            Tv, Ev = y
            return [
                a_val * Tv * (1.0 - Tv / K_rve) - n_rve * Ev * Tv,
                sigma_rve + p_e * Ev * Tv / (g_rve + Tv) - m_rve * Ev * Tv - d_e * Ev,
            ]
        return _rhs

    tc_kuz, tmax_kuz, cmax_kuz, y_kuz = sim_bench(make_kuz_rhs(p["mu_t"]), [T0, C0], c_idx=1, dt=0.005, t_end=200.0)
    tc_kuz_pub, _, cmax_kuz_pub, _ = sim_bench(make_kuz_rhs(0.18), [T0, C0], c_idx=1, dt=0.005, t_end=200.0)

    # 3. Owens & Bozic (2021) instantaneous ratio-dependent Hill CAR-T ODE
    j_C = 0.140
    k_C = (0.10 * K_rve) ** 2

    def rhs_ob21(t_v, y):
        Tv, Cv = y
        return [
            p["mu_t"] * Tv * (1.0 - Tv / K_rve) - phi_CAR(Tv, Cv, p) * Tv,
            j_C * (Tv * Tv / (k_C + Tv * Tv)) * Cv - p["omega"] * Tv * Cv - p["d_c"] * Cv,
        ]

    tc_ob, tmax_ob, cmax_ob, y_ob = sim_bench(rhs_ob21, [T0, C0], c_idx=1, dt=0.02, t_end=500.0)
    sep_ob = bisect_sep(lambda tv0: sim_bench(rhs_ob21, [tv0, 600.0], c_idx=1, dt=0.2, t_end=450.0)[3][0] > 100.0)

    # 4. Barros et al. (2021, CARTmath) three-compartment effector-memory CAR-T ODE
    k_L, rho_B, g_T = 6.2e-4, 0.26, 45.0
    eps_M, alpha_M, K_M, d_M, omega_B = 0.025, 0.08, 120.0, 0.0020, 6.8e-5

    def rhs_barros(t_v, y):
        Tv, CT, CM = y
        react = alpha_M * (Tv / (K_M + Tv)) * CM
        return [
            p["mu_t"] * Tv * (1.0 - Tv / K_rve) - k_L * CT * Tv,
            rho_B * (Tv / (g_T + Tv)) * CT - (p["d_c"] + eps_M + omega_B * Tv) * CT + react,
            eps_M * CT - d_M * CM - react,
        ]

    tc_bar, tmax_bar, cmax_bar, y_bar = sim_bench(rhs_barros, [T0, C0, 0.0], c_idx=1, dt=0.02, t_end=500.0)

    # 5. Proposed compactified system (2.2): tau = 0 vs tau = 4.0 d (k = 2)
    tc_p0, tmax_p0, cmax_p0, y_p0 = sim_bench(
        lambda t_v, y: rhs_erlang(t_v, y, p, tau=0.0, k=2),
        [T0, I0, R0, 0.0, 0.0, C0],
        c_idx=5,
        dt=0.02,
        t_end=500.0,
    )
    tc_p4, tmax_p4, cmax_p4, y_p4 = sim_bench(
        lambda t_v, y: rhs_erlang(t_v, y, p, tau=4.0, k=2),
        [T0, I0, R0, 0.0, 0.0, C0],
        c_idx=5,
        dt=0.02,
        t_end=500.0,
    )
    sep_p0 = bisect_post_fold_separatrix(600.0, tau=0.0, k=2, K_R=13000.0, dt=0.5, T_end=1500.0, n_iter=12, p=p)
    sep_p3 = bisect_post_fold_separatrix(600.0, tau=3.0, k=2, K_R=13000.0, dt=0.5, T_end=1500.0, n_iter=12, p=p)

    return {
        "max_hill_diff": max_hill_diff,
        "y_uncomp_R50": y_uncomp[2],
        "y_comp_R50": y_comp[2],
        "kuz": {"tc": tc_kuz, "tc_pub": tc_kuz_pub, "tmax": tmax_kuz, "cmax": cmax_kuz, "cmax_pub": cmax_kuz_pub, "y": y_kuz},
        "dp": {"tc": tc_dp, "tmax": tmax_dp, "cmax": cmax_dp, "y": y_dp},
        "ob": {"tc": tc_ob, "tmax": tmax_ob, "cmax": cmax_ob, "y": y_ob, "sep": sep_ob},
        "bar": {"tc": tc_bar, "tmax": tmax_bar, "cmax": cmax_bar, "y": y_bar},
        "p0": {"tc": tc_p0, "tmax": tmax_p0, "cmax": cmax_p0, "y": y_p0, "sep": sep_p0},
        "p4": {"tc": tc_p4, "tmax": tmax_p4, "cmax": cmax_p4, "y": y_p4, "sep": sep_p3},
    }


# ==============================================================================
# 5. TWENTY-ONE-TEST AUTOMATED VERIFICATION SUITE (THEOREMS 1-7, V1-V7, PROPS 1-3 & COMP PROPS 1, 5)
# ==============================================================================
class TestJMBAutonomousManuscript(unittest.TestCase):
    def setUp(self):
        self.p = dict(P_NOM_JMB)

    def test_01_fractional_holder_regularity_and_cone_invariance(self):
        """Theorem 1 (A4): C^{1, 0.291} \\ C^2 boundary singularity on C=0, I=0, C^2 vanish at T=0, & Nagumo."""
        h1, h2 = 1.0e-9, 1.0e-11
        dphi_1 = (phi_CAR(1000.0, h1, self.p) - phi_CAR(1000.0, 0.0, self.p)) / h1
        dphi_2 = (phi_CAR(1000.0, h2, self.p) - phi_CAR(1000.0, 0.0, self.p)) / h2
        self.assertLess(dphi_2, dphi_1)
        self.assertLess(dphi_2, 1.0e-3)

        dh = 1.0e-7
        for fn in (phi_CAR, phi_I):
            c_a, c_b = 1.0e-4, 1.0e-5
            d2_a = (-fn(1000.0, c_a + dh, self.p) * 1000.0 + 2.0 * fn(1000.0, c_a, self.p) * 1000.0 - fn(1000.0, c_a - dh, self.p) * 1000.0) / (dh * dh)
            d2_b = (-fn(1000.0, c_b + dh, self.p) * 1000.0 + 2.0 * fn(1000.0, c_b, self.p) * 1000.0 - fn(1000.0, c_b - dh, self.p) * 1000.0) / (dh * dh)
            self.assertLess(d2_b, d2_a)
            self.assertLess(d2_b, 0.0)
            empirical_exp = math.log(abs(d2_b) / abs(d2_a)) / math.log(c_b / c_a)
            self.assertAlmostEqual(empirical_exp, self.p["l"] - 2.0, delta=0.03)

        t_a, t_b, dt_fd = 1.0e-2, 1.0e-3, 1.0e-5
        d2t_a = (phi_CAR(t_a + dt_fd, 500.0, self.p) * (t_a + dt_fd) - 2.0 * phi_CAR(t_a, 500.0, self.p) * t_a + phi_CAR(t_a - dt_fd, 500.0, self.p) * (t_a - dt_fd)) / (dt_fd * dt_fd)
        d2t_b = (phi_CAR(t_b + dt_fd, 500.0, self.p) * (t_b + dt_fd) - 2.0 * phi_CAR(t_b, 500.0, self.p) * t_b + phi_CAR(t_b - dt_fd, 500.0, self.p) * (t_b - dt_fd)) / (dt_fd * dt_fd)
        self.assertLess(abs(d2t_b), abs(d2t_a))
        self.assertAlmostEqual(math.log(abs(d2t_b) / abs(d2t_a)) / math.log(t_b / t_a), self.p["l"] - 1.0, delta=0.05)

        for idx, z_bd in enumerate([
            [0.0, 10.0, 200.0, 5.0, 5.0, 50.0],
            [100.0, 0.0, 200.0, 5.0, 5.0, 50.0],
            [100.0, 10.0, 0.0, 5.0, 5.0, 50.0],
            [100.0, 10.0, 200.0, 0.0, 5.0, 50.0],
            [100.0, 10.0, 200.0, 5.0, 0.0, 50.0],
            [100.0, 10.0, 200.0, 5.0, 5.0, 0.0],
        ]):
            dz = rhs_erlang(0.0, z_bd, self.p, tau=2.5, k=2)
            self.assertGreaterEqual(dz[idx], 0.0)

        # Corollary 1: Regularized origin E_0 decoupling & two-scale stromal threshold R_reg^0
        self.assertEqual(rhs_erlang(0.0, [0.0] * 6, self.p, tau=2.5, k=2), [0.0] * 6)
        s_r_star = math.sqrt(self.p["alpha_r"] * self.p["d_r"] / (self.p["mu_r"] - self.p["d_r"]))
        R_reg0 = (self.p["eps"] * s_r_star / (self.p["delta_C"] - s_r_star)) ** (1.0 / self.p["l"])
        self.assertAlmostEqual(R_reg0, 1.457916e-12, places=16)
        self.assertAlmostEqual(rhs_4d(0.0, [0.0, 0.0, R_reg0, 0.0], self.p)[2] / R_reg0, 0.0, places=6)
        self.assertAlmostEqual(rhs_4d(0.0, [0.0, 0.0, 1.0e-14, 0.0], self.p)[2] / 1.0e-14, -self.p["d_r"], delta=1.0e-5)
        self.assertGreater(rhs_4d(0.0, [0.0, 0.0, 1.0, 0.0], self.p)[2] / 1.0, 0.299)
        h_o = 1.0e-9
        self.assertAlmostEqual(rhs_4d(0.0, [h_o, 0.0, 0.0, 0.0], self.p)[0] / h_o, self.p["mu_t"], delta=1.0e-6)
        self.assertAlmostEqual(rhs_4d(0.0, [0.0, 0.0, 0.0, h_o], self.p)[3] / h_o, -self.p["d_c"], delta=1.0e-6)

        # Corollary 2: E_esc = (K, 0, 0, 0) Hurwitz spectrum & epsilon-independent ratio quenching
        K = self.p["K"]
        self.assertEqual(rhs_erlang(0.0, [K, 0.0, 0.0, 0.0, 0.0, 0.0], self.p, tau=2.5, k=2), [0.0] * 6)
        q_c1 = phi_CAR(K, 1.0e-4, self.p) * K / 1.0e-4
        q_c2 = phi_CAR(K, 1.0e-8, self.p) * K / 1.0e-8
        self.assertLess(q_c2, q_c1)
        self.assertLess(q_c2, 5.0e-4)
        self.assertAlmostEqual(math.log(q_c2 / q_c1) / math.log(1.0e-4), self.p["l"] - 1.0, delta=1.0e-3)
        self.assertLess(phi_IT2(K, 1.0e-3, self.p), 1.0e-16)
        self.assertLess(phi_RT2(K, 1.0e-3, self.p), 1.0e-16)
        p_zero_eps = dict(self.p, eps=0.0)
        self.assertLess(phi_IT2(K, 1.0e-3, p_zero_eps), 1.0e-16)
        self.assertLess(phi_RT2(K, 1.0e-3, p_zero_eps), 1.0e-16)
        h_e = 1.0e-8
        self.assertAlmostEqual(rhs_4d(0.0, [K + h_e, 0.0, 0.0, 0.0], self.p)[0] / h_e, -self.p["mu_t"], delta=1.0e-4)
        self.assertAlmostEqual(rhs_4d(0.0, [K, h_e, 0.0, 0.0], self.p)[1] / h_e, -self.p["d_i"], delta=1.0e-6)
        self.assertAlmostEqual(rhs_4d(0.0, [K, 0.0, h_e, 0.0], self.p)[2] / h_e, -self.p["d_r"], delta=1.0e-6)
        self.assertAlmostEqual(rhs_4d(0.0, [K, 0.0, 0.0, h_e], self.p)[3] / h_e, -(self.p["d_c"] + self.p["omega"] * K), delta=1.0e-6)

    def test_02_global_dissipativity_and_weighted_cascade_functional(self):
        """Theorem 2: Unconditional compact global absorbing bounds and W_C dissipation at d_a = 0."""
        R_max_glob = self.p["K_R"] * (1.0 - self.p["d_r"] / self.p["mu_r"])
        I_max_glob = (self.p["mu_i"] + self.p["beta"] * R_max_glob - self.p["d_i"]) / self.p["theta_I"]
        self.assertAlmostEqual(R_max_glob, 23437.50, places=2)
        self.assertAlmostEqual(I_max_glob, 22687.50, places=2)

        k = 3
        z_ext = [5000.0, 15000.0, 20000.0, 180000.0, 180000.0, 180000.0, 200000.0]
        weights = [2.0 - (j / float(k)) for j in range(k)]
        dz = rhs_erlang(0.0, z_ext, self.p, tau=3.0, k=k)
        dW_C = sum(weights[j] * dz[3 + j] for j in range(k)) + dz[3 + k]
        self.assertLess(dW_C, -1.0e6)

        tau_t = 3.0
        for k_s in (1, 2, 4, 8):
            r_s = k_s / tau_t
            w_s = [2.0 - (j / float(k_s)) for j in range(k_s)]
            for j in range(k_s - 1):
                self.assertAlmostEqual(r_s * (w_s[j + 1] - w_s[j]), -1.0 / tau_t, places=12)
            self.assertAlmostEqual(r_s * (1.0 - w_s[-1]), -1.0 / tau_t, places=12)
            p_irr = dict(self.p, K=1000.0 * math.pi, K_R=5000.0 * math.sqrt(2.0))
            z_irr = [p_irr["K"] * 1.1, 20000.0, p_irr["K_R"] * 1.05] + [180000.0] * k_s + [200000.0]
            dz_irr = rhs_erlang(0.0, z_irr, p_irr, tau=tau_t, k=k_s)
            dW_irr = sum(w_s[j] * dz_irr[3 + j] for j in range(k_s)) + dz_irr[3 + k_s]
            self.assertLess(dW_irr, -1.0e6)
            self.assertLess(dz_irr[0], 0.0)
            self.assertLess(dz_irr[2], 0.0)

    def test_03_littles_law_and_tikhonov_singular_limit(self):
        """Theorem 3(1)-(2): Exact Little's Law inventory identity and O(tau) singular limit."""
        R_s, C_s = solve_RC_given_T(0.0, 25000.0, self.p)
        for k in [1, 2, 4, 8]:
            tau = 3.2
            r_tau = k / tau
            A_s = [self.p["rho"] * R_s * C_s / r_tau] * k
            self.assertAlmostEqual(sum(A_s), tau * self.p["rho"] * R_s * C_s, places=11)
            res = rhs_erlang(0.0, [0.0, 0.0, R_s] + A_s + [C_s], self.p, tau=tau, k=k)
            self.assertLess(max(abs(v) for v in res), 1.0e-12)

        x4 = [2000.0, 20.0, 300.0, 450.0]
        dt = 0.005
        for _ in range(100):
            x4 = rk4_step(lambda tv, st: rhs_4d(tv, st, self.p), x4, dt)
        errs = []
        for tau_s in [0.08, 0.04]:
            r_s = 2.0 / tau_s
            A_init = self.p["rho"] * (20.0 + 300.0) * 450.0 / r_s
            zk = [2000.0, 20.0, 300.0, A_init, A_init, 450.0]
            for _ in range(100):
                zk = rk4_step(lambda tv, st: rhs_erlang(tv, st, self.p, tau=tau_s, k=2), zk, dt)
            errs.append(abs(zk[-1] - x4[-1]))
        self.assertGreater(errs[0] / errs[1], 1.85)

        dt_f = 0.0025
        x4_flush = [2000.0, 20.0, 300.0, 550.0]
        x4_noflush = [2000.0, 20.0, 300.0, 450.0]
        for _ in range(600):
            x4_flush = rk4_step(lambda tv, st: rhs_4d(tv, st, self.p), x4_flush, dt_f)
            x4_noflush = rk4_step(lambda tv, st: rhs_4d(tv, st, self.p), x4_noflush, dt_f)
        errs_flush = []
        for tau_s in [0.02, 0.01]:
            zk = [2000.0, 20.0, 300.0, 60.0, 40.0, 450.0]
            for _ in range(600):
                zk = rk4_step(lambda tv, st: rhs_erlang(tv, st, self.p, tau=tau_s, k=2), zk, dt_f)
            errs_flush.append(abs(zk[-1] - x4_flush[-1]))
        self.assertGreater(errs_flush[0] / errs_flush[1], 1.95)
        self.assertLess(errs_flush[1], 0.5)
        self.assertGreater(abs(zk[-1] - x4_noflush[-1]), 5.0)

    def test_04_sixteen_stratum_equilibrium_census_and_interior_nonexistence(self):
        """Theorem 4 & Table 3: Exact 6 macroscopic equilibria and global interior non-existence."""
        eqs = compute_six_macroscopic_equilibria(self.p)
        self.assertAlmostEqual(eqs["E_hom"][2], 23437.397120, places=4)
        self.assertAlmostEqual(eqs["E_TR"][0], 5883.002125, places=4)
        self.assertAlmostEqual(eqs["E_TR"][2], 16.997875, places=4)
        self.assertAlmostEqual(eqs["E_IR"][1], 8853.618118, places=4)
        self.assertAlmostEqual(eqs["E_IR"][2], 9603.618810, places=4)
        self.assertAlmostEqual(eqs["E_cure"][2], 295.678334, places=4)
        self.assertAlmostEqual(eqs["E_cure"][3], 493.690001, places=4)

        for name, x_eq in eqs.items():
            res = rhs_4d(0.0, x_eq, self.p)
            self.assertLess(max(abs(v) for v in res), 1.0e-10, msg=f"Residual failed at {name}")

        C_up = (self.p["mu_r"] - self.p["d_r"]) / self.p["rho"]
        IR_up = (self.p["omega"] * self.p["K"] + self.p["d_c"] + self.p["theta"] * C_up) / self.p["rho"]
        dI_per_capita_max = self.p["mu_i"] + self.p["beta"] * IR_up - self.p["d_i"]
        self.assertAlmostEqual(dI_per_capita_max, -0.00312333, places=6)
        self.assertLess(dI_per_capita_max, 0.0)

        # Exact epsilon = 1e-12 > 0 transverse I-eigenvalues at E_hom* and E_cure* vs macroscopic delta_I >> eps^(1/l)
        eps_dh = 1.0e-15
        lamI_hom_exact = (rhs_4d(0.0, [0.0, eps_dh, eqs["E_hom"][2], 0.0], self.p)[1]) / eps_dh
        lamI_cure_exact = (rhs_4d(0.0, [0.0, eps_dh, eqs["E_cure"][2], eqs["E_cure"][3]], self.p)[1]) / eps_dh
        self.assertAlmostEqual(lamI_hom_exact, self.p["beta"] * eqs["E_hom"][2] - self.p["d_i"], delta=1.0e-4)
        self.assertAlmostEqual(lamI_hom_exact, 0.448748, places=4)
        self.assertAlmostEqual(lamI_cure_exact, self.p["beta"] * eqs["E_cure"][2] - self.p["rho"] * eqs["E_cure"][3] - self.p["d_i"], delta=1.0e-4)
        self.assertAlmostEqual(lamI_cure_exact, -0.310300, places=4)
        pIT2_macro = phi_IT2(0.0, 1.0, self.p)
        macro_shift = self.p["mu_i"] * pIT2_macro / (pIT2_macro + self.p["alpha_i"])
        self.assertAlmostEqual(macro_shift, 0.005000, places=5)
        self.assertAlmostEqual(lamI_cure_exact + macro_shift, -0.305300, places=4)

    def test_05_fold_and_ghost_bottleneck_amplification(self):
        """Theorem 5 & Table 4 (A2): K_R^fold = 15340.0928, QSSA metrics, and exact 4D center-manifold chi_cm^{-1}."""
        KR_fold, Tf, Rf, Cf = find_KR_fold(self.p)
        self.assertAlmostEqual(KR_fold, 15340.0928, places=2)
        self.assertAlmostEqual(Tf, 2601.2467, places=1)

        m_inf = ghost_bottleneck_metrics(math.inf, self.p)
        m_nom = ghost_bottleneck_metrics(25000.0, self.p)
        self.assertAlmostEqual(m_inf["T_W85"], 86.64, delta=0.15)
        self.assertAlmostEqual(m_nom["T_W85"], 202.91, delta=0.25)
        self.assertAlmostEqual(m_nom["T_Cauchy"], 453.70, delta=1.0)
        self.assertGreater(m_nom["T_W85"], 2.3 * m_inf["T_W85"])

        pk = dict(self.p, K_R=KR_fold)
        def _f_mi(Tv, Rv, Cv):
            x = rhs_4d(0.0, [Tv, 0.0, Rv, Cv], pk)
            return [x[0], x[2], x[3]]
        eps_j = 1.0e-5
        st = [Tf, Rf, Cf]
        J_trc = [[0.0] * 3 for _ in range(3)]
        for col in range(3):
            sp, sm = list(st), list(st)
            sp[col] += eps_j
            sm[col] -= eps_j
            fp, fm = _f_mi(*sp), _f_mi(*sm)
            for row in range(3):
                J_trc[row][col] = (fp[row] - fm[row]) / (2.0 * eps_j)
        det_rc = J_trc[1][1] * J_trc[2][2] - J_trc[1][2] * J_trc[2][1]
        R_p = -(J_trc[2][2] * J_trc[1][0] - J_trc[1][2] * J_trc[2][0]) / det_rc
        C_p = -(-J_trc[2][1] * J_trc[1][0] + J_trc[1][1] * J_trc[2][0]) / det_rc
        gR, gC = J_trc[0][1], J_trc[0][2]
        y1 = (J_trc[2][2] * gR - J_trc[2][1] * gC) / det_rc
        y2 = (-J_trc[1][2] * gR + J_trc[1][1] * gC) / det_rc
        chi_cm = 1.0 / (1.0 - (y1 * R_p + y2 * C_p))
        self.assertAlmostEqual(chi_cm, 1.083965, delta=2.0e-4)
        self.assertAlmostEqual(1.0 / chi_cm, 0.922539, delta=2.0e-4)

        R0, C0 = solve_RC_given_T(2900.0, 25000.0, self.p)
        x = [2900.0, 0.0, R0, C0]
        t_sim, t_in, t_out = 0.0, None, None
        while t_sim < 400.0:
            if t_in is None and x[0] <= 2850.0:
                t_in = t_sim
            if x[0] <= 2300.0:
                t_out = t_sim
                break
            x = rk4_step(lambda tv, st_v: rhs_4d(tv, st_v, self.p), x, 0.05)
            t_sim += 0.05
        self.assertIsNotNone(t_out)
        self.assertLess(abs((t_out - t_in) - (1.0 / chi_cm) * m_nom["T_W85"]) / (t_out - t_in), 2.5e-3)

        # Symbolic checks for Prop 1 & Thm 5: C_min lower bound, det(J_RC) = -rho*R*C*psi_T', dg/dKR < 0, & off-curve dT/dt > 0
        for T_chk in (0.0, Tf, self.p["K"]):
            R0_c = (self.p["d_c"] + self.p["omega"] * T_chk) / self.p["rho"]
            p0 = phi_RT2(T_chk, R0_c, self.p)
            psi0 = self.p["mu_r"] * (p0 / (p0 + self.p["alpha_r"])) - self.p["d_r"] - (self.p["mu_r"] / 13000.0) * R0_c
            cmin = psi0 / (self.p["rho"] + (self.p["mu_r"] * self.p["theta"]) / (13000.0 * self.p["rho"]))
            self.assertGreater(cmin, 472.66)
            Rqs_c, Cqs_c = solve_RC_given_T(T_chk, 13000.0, self.p)
            self.assertGreaterEqual(Cqs_c, cmin - 1.0e-12)
            if T_chk > 0.0:
                self.assertGreater(Cqs_c, cmin)
            h_p = 1.0e-6
            def _psi(Cv):
                Rv = (self.p["d_c"] + self.p["omega"] * T_chk + self.p["theta"] * Cv) / self.p["rho"]
                pr = phi_RT2(T_chk, Rv, self.p)
                return self.p["mu_r"] * (pr / (pr + self.p["alpha_r"])) - self.p["d_r"] - (self.p["mu_r"] / 13000.0) * Rv - self.p["rho"] * Cv
            dpsi = (_psi(Cqs_c + h_p) - _psi(Cqs_c - h_p)) / (2.0 * h_p)
            self.assertLess(dpsi, 0.0)
            p13 = dict(self.p, K_R=13000.0)
            j11 = (rhs_4d(0.0, [T_chk, 0.0, Rqs_c + h_p, Cqs_c], p13)[2] - rhs_4d(0.0, [T_chk, 0.0, Rqs_c - h_p, Cqs_c], p13)[2]) / (2.0 * h_p)
            det_num = j11 * (-self.p["theta"] * Cqs_c) + (self.p["rho"] ** 2) * Rqs_c * Cqs_c
            det_id = -self.p["rho"] * Rqs_c * Cqs_c * dpsi
            self.assertLess(abs(det_num - det_id) / det_id, 1.0e-5)

        R_a, C_a = solve_RC_given_T(Tf, 20000.0, self.p)
        R_b, C_b = solve_RC_given_T(Tf, 20010.0, self.p)
        g_a = rhs_4d(0.0, [Tf, 0.0, R_a, C_a], dict(self.p, K_R=20000.0))[0] / Tf
        g_b = rhs_4d(0.0, [Tf, 0.0, R_b, C_b], dict(self.p, K_R=20010.0))[0] / Tf
        self.assertLess(g_b - g_a, 0.0)

        R_off, C_off = solve_RC_given_T(1500.0, 25000.0, self.p)
        g_1500 = rhs_4d(0.0, [1500.0, 0.0, R_off, C_off], self.p)[0] / 1500.0
        dT_off = rhs_4d(0.0, [1500.0, 0.0, 100.0, 20.0], self.p)[0]
        self.assertLess(g_1500, 0.0)
        self.assertGreater(dT_off, 0.0)

    def test_06_erlang_rfde_hopf_atlas_and_beretta_kuang_bubble(self):
        """Theorem 6(1)-(4) & Table 5: k=1 stability, k=2 bubble, and monotone variance stabilization."""
        atlas = compute_analytical_hopf_atlas(25000.0, self.p)
        self.assertEqual(len(atlas["Erlang"][1]), 0)
        self.assertEqual(len(atlas["Erlang"][2]), 2)
        self.assertAlmostEqual(atlas["RFDE"]["tau_Hopf"], 3.805302, places=4)
        self.assertAlmostEqual(atlas["RFDE"]["dRe_dtau"], 0.0082971, places=5)
        self.assertAlmostEqual(atlas["Erlang"][2][0][0], 5.485782, places=4)
        self.assertAlmostEqual(atlas["Erlang"][2][1][0], 10343.6987, delta=0.5)

        taus = [atlas["Erlang"][k][0][0] for k in [2, 3, 4, 8, 16]] + [atlas["RFDE"]["tau_Hopf"]]
        for i in range(len(taus) - 1):
            self.assertGreater(taus[i], taus[i + 1])

        # Polar-coordinate / De Moivre identity (1 + i*w*tau/k)^k = -Q(iw)/P(iw) & monotone frequencies
        inv = atlas["invariants"]
        p1, p0, q1, q0 = inv["B0"], inv["B1"], inv["C1"], inv["A1"]
        ws = [atlas["Erlang"][k][0][1] for k in [2, 3, 4, 8, 16]] + [atlas["RFDE"]["w"]]
        for i in range(len(ws) - 1):
            self.assertLess(ws[i], ws[i + 1])
        for k_val in (2, 3, 4, 8, 16):
            tau_k, w_k = atlas["Erlang"][k_val][0]
            lam = complex(0.0, w_k)
            P_iw = lam * lam + p1 * lam + p0
            Q_iw = -q1 * lam - q0
            M_k = abs(Q_iw) / abs(P_iw)
            self.assertGreater(M_k, 1.0)
            err_polar = abs((1.0 + lam * (tau_k / k_val)) ** k_val - (-Q_iw / P_iw))
            self.assertLess(err_polar, 1.0e-8)

        # k=2 Beretta-Kuang bubble endpoint condition Phi_2(0+) < pi = Theta(0+) & upper crossing
        Phi2_zero = 2.0 * math.atan(math.sqrt(abs(q0) / p0 - 1.0))
        self.assertLess(Phi2_zero, math.pi)
        tau_2p, w_2p = atlas["Erlang"][2][1]
        lam_2p = complex(0.0, w_2p)
        P_2p = lam_2p * lam_2p + p1 * lam_2p + p0
        Q_2p = -q1 * lam_2p - q0
        rhs_2p = -Q_2p / P_2p
        theta_2p = math.atan2(rhs_2p.imag, rhs_2p.real) % (2.0 * math.pi)
        phi2_2p = 2.0 * math.atan(math.sqrt(abs(rhs_2p) - 1.0))
        self.assertAlmostEqual(phi2_2p, theta_2p, places=7)
        self.assertLess(abs((1.0 + lam_2p * (tau_2p / 2.0)) ** 2 - rhs_2p), 1.0e-6)

    def test_07_kuznetsov_first_lyapunov_coefficient_supercriticality(self):
        """Theorem 6(5) & Table 5 (A3): Universal l_1(k) < 0 across k in [2..inf] via 2D transfer kernel."""
        expected_l1 = {
            2: -5.319053e-8,
            3: -7.824900e-8,
            4: -9.329105e-8,
            8: -1.182942e-7,
            16: -1.314234e-7,
        }
        atlas = compute_analytical_hopf_atlas(25000.0, self.p)
        R_s, C_s = atlas["R_star"], atlas["C_star"]
        a11, a22 = atlas["invariants"]["a11"], atlas["invariants"]["a22"]
        rho, theta, mu_r, K_R = self.p["rho"], self.p["theta"], self.p["mu_r"], 25000.0

        def _eval_2d_transfer(kv, tau_h, omega_h):
            def E_fn(lam):
                return cmath.exp(-lam * tau_h) if math.isinf(kv) else (1.0 + lam * tau_h / kv) ** (-kv)
            def Ep_fn(lam):
                return -tau_h * cmath.exp(-lam * tau_h) if math.isinf(kv) else -tau_h * ((1.0 + lam * tau_h / kv) ** (-kv - 1))
            def delta_fn(lam):
                return (lam - a11) * (lam - a22) + (-rho * R_s * (lam - a11) + rho * rho * R_s * C_s) * E_fn(lam)
            iw = 1j * omega_h
            qC = 1.0 + 0j
            qR = rho * R_s / (a11 - iw)
            if not math.isinf(kv):
                r_h = kv / tau_h
                q1 = (rho * C_s * qR + rho * R_s * qC) / (r_h + iw)
                ratio2 = (r_h * r_h) / (r_h * r_h + omega_h * omega_h)
                qn = math.sqrt(abs(qR) ** 2 + abs(qC) ** 2 + (abs(q1) ** 2) * (1.0 - ratio2 ** kv) / (1.0 - ratio2))
            else:
                qn = math.sqrt(abs(qR) ** 2 + abs(qC) ** 2)
            qR /= qn
            qC /= qn
            pR_c0 = rho * C_s * E_fn(iw) / (iw - a11)
            ip_raw = qC + pR_c0 * qR - Ep_fn(iw) * (rho * C_s * qR + rho * R_s * qC)
            pC_c, pR_c, pA_c = 1.0 / ip_raw, pR_c0 / ip_raw, E_fn(iw) / ip_raw
            def B_2d(uR, uC, vR, vC):
                bR = -2.0 * (mu_r / K_R) * uR * vR - rho * (uR * vC + uC * vR)
                return bR, rho * (uR * vC + uC * vR), -2.0 * theta * uC * vC
            def solve_m(lam, wR, wA, wC):
                E, d = E_fn(lam), delta_fn(lam)
                vC = (rho * C_s * E * wR + (lam - a11) * (E * wA + wC)) / d
                return (wR - rho * R_s * vC) / (lam - a11), vC
            bR0, bA0, bC0 = B_2d(qR, qC, qR.conjugate(), qC.conjugate())
            vR0, vC0 = solve_m(0.0j, -bR0, -bA0, -bC0)
            bR2, bA2, bC2 = B_2d(qR, qC, qR, qC)
            vR2, vC2 = solve_m(2j * omega_h, bR2, bA2, bC2)
            t1R, t1A, t1C = B_2d(qR, qC, vR0, vC0)
            t2R, t2A, t2C = B_2d(qR.conjugate(), qC.conjugate(), vR2, vC2)
            rc1 = 0.5 * (pR_c * (-2.0 * t1R + t2R) + pA_c * (-2.0 * t1A + t2A) + pC_c * (-2.0 * t1C + t2C)).real
            return rc1 / omega_h, delta_fn(2j * omega_h)

        for kv, l1_ref in expected_l1.items():
            nf = compute_kuznetsov_hopf_normal_form(kv, 0, 25000.0, self.p)
            A, q, p_adj, w = nf["A_mat"], nf["q"], nf["p_adj"], nf["omega_h"]
            aq_err = max(abs(sum(A[r][c] * q[c] for c in range(len(q))) - 1j * w * q[r]) for r in range(len(q)))
            ip = sum(zp.conjugate() * zq for zp, zq in zip(p_adj, q))
            self.assertLess(aq_err, 1.0e-12)
            self.assertAlmostEqual(ip.real, 1.0, places=12)
            self.assertAlmostEqual(ip.imag, 0.0, places=12)
            self.assertLess(nf["l1"], 0.0)
            self.assertLess(abs(nf["l1"] - l1_ref) / abs(l1_ref), 1.0e-4)
            l1_2d, _ = _eval_2d_transfer(kv, nf["tau_h"], w)
            self.assertLess(abs(l1_2d - nf["l1"]) / abs(nf["l1"]), 1.0e-12)

        A1_inv = atlas["invariants"]["A1"]
        B0_inv, B1_inv, C1_inv = atlas["invariants"]["B0"], atlas["invariants"]["B1"], atlas["invariants"]["C1"]
        for kv in range(2, 17):
            w_lo, w_hi = 0.10, atlas["RFDE"]["w"]
            for _ in range(64):
                wm = 0.5 * (w_lo + w_hi)
                w2 = wm * wm
                Pw_r, Pw_i = B1_inv - w2, B0_inv * wm
                Qw_r, Qw_i = -A1_inv, -C1_inv * wm
                mag_P2, mag_Q2 = Pw_r * Pw_r + Pw_i * Pw_i, Qw_r * Qw_r + Qw_i * Qw_i
                M_sq = mag_P2 / mag_Q2
                if M_sq <= 1.0:
                    w_hi = wm
                    continue
                Phi_val = kv * math.atan(math.sqrt(M_sq ** (1.0 / kv) - 1.0))
                ratio = -(Pw_r + 1j * Pw_i) / (Qw_r + 1j * Qw_i)
                Th_val = (-cmath.phase(ratio)) % (2.0 * math.pi)
                if Th_val > math.pi:
                    Th_val -= 2.0 * math.pi
                if Phi_val - Th_val > 0.0:
                    w_hi = wm
                else:
                    w_lo = wm
            wk = 0.5 * (w_lo + w_hi)
            ratio = -((B1_inv - wk * wk) + 1j * B0_inv * wk) / (-A1_inv - 1j * C1_inv * wk)
            Th_k = -cmath.phase(ratio)
            tk = (kv / wk) * math.tan(Th_k / kv)
            l1_k, d2w = _eval_2d_transfer(kv, tk, wk)
            self.assertLess(l1_k, 0.0)
            if kv == 16:
                self.assertGreaterEqual(abs(d2w), 0.0697)

        l1_inf, _ = _eval_2d_transfer(math.inf, atlas["RFDE"]["tau_Hopf"], atlas["RFDE"]["w"])
        self.assertAlmostEqual(l1_inf, -1.445851e-7, delta=1.0e-10)

    def test_08_near_hopf_branching_law_poincare_verification(self):
        """Computational Prop 2(2) & Table 8A: Supercritical amplitude trap around Kuznetsov prediction."""
        nf2 = compute_kuznetsov_hopf_normal_form(2, 0, 25000.0, self.p)
        dtau = 0.010
        tau_test = nf2["tau_h"] + dtau
        amp_pred = 2.0 * abs(nf2["q"][-1]) * math.sqrt(-nf2["dRe_dtau"] * dtau / nf2["Re_c1"])
        self.assertAlmostEqual(amp_pred, 60.5267, places=2)

        R_s, C_s = solve_RC_given_T(0.0, 25000.0, self.p)
        pRT2 = phi_RT2(0.0, R_s, self.p)
        sat = pRT2 / (pRT2 + self.p["alpha_r"])
        r_t = 2.0 / tau_test

        def measure_early_vs_late_amp(init_scale):
            z0_mod = (init_scale * amp_pred) / (2.0 * abs(nf2["q"][-1]))
            st = [
                R_s + 2.0 * z0_mod * nf2["q"][0].real,
                (self.p["rho"] * R_s * C_s / r_t) + 2.0 * z0_mod * nf2["q"][1].real,
                (self.p["rho"] * R_s * C_s / r_t) + 2.0 * z0_mod * nf2["q"][2].real,
                C_s + 2.0 * z0_mod * nf2["q"][3].real,
            ]
            dt_s = 0.1
            c_early, c_late = [], []
            for s_i in range(int(450.0 / dt_s)):
                def f_m00(tv, y):
                    R, A1, A2, C = y
                    return [
                        self.p["mu_r"] * sat * R - (self.p["mu_r"] / 25000.0) * R * R - self.p["rho"] * R * C - self.p["d_r"] * R,
                        self.p["rho"] * R * C - r_t * A1,
                        r_t * A1 - r_t * A2,
                        r_t * A2 - self.p["d_c"] * C - self.p["theta"] * C * C,
                    ]
                st = rk4_step(f_m00, st, dt_s)
                t_cur = (s_i + 1) * dt_s
                if 50.0 <= t_cur <= 105.0:
                    c_early.append(st[3])
                elif 390.0 <= t_cur <= 450.0:
                    c_late.append(st[3])
            return 0.5 * (max(c_early) - min(c_early)), 0.5 * (max(c_late) - min(c_late))

        e_in, l_in = measure_early_vs_late_amp(0.60)
        e_out, l_out = measure_early_vs_late_amp(1.45)
        self.assertGreater(l_in, e_in)
        self.assertLess(l_out, e_out)

        # Exact 4-period burn-in Poincare return-map bisection at dtau = 0.010 d (< 0.3% vs Table 8A)
        a_s = self.p["rho"] * R_s * C_s / r_t
        r0_m = math.sqrt(-nf2["dRe_dtau"] * dtau / nf2["Re_c1"])

        def poincare_after_burnin(scale):
            z = [R_s + 2.0 * scale * r0_m * nf2["q"][m].real if m not in (1, 2) else a_s + 2.0 * scale * r0_m * nf2["q"][m].real for m in range(4)]
            z[3] = C_s + 2.0 * scale * r0_m * nf2["q"][3].real
            dt_p = 0.04
            crossings, c_vals = [], [z[3]]
            for s_i in range(int(260.0 / dt_p)):
                prev_R = z[0]
                def f_m00_p(tv, y):
                    pRT2_p = phi_RT2(0.0, y[0], self.p)
                    sat_p = pRT2_p / (pRT2_p + self.p["alpha_r"])
                    return [
                        self.p["mu_r"] * sat_p * y[0] - (self.p["mu_r"] / 25000.0) * y[0] * y[0] - self.p["rho"] * y[0] * y[3] - self.p["d_r"] * y[0],
                        self.p["rho"] * y[0] * y[3] - r_t * y[1],
                        r_t * (y[1] - y[2]),
                        r_t * y[2] - self.p["d_c"] * y[3] - self.p["theta"] * y[3] * y[3],
                    ]
                z = rk4_step(f_m00_p, z, dt_p)
                c_vals.append(z[3])
                if prev_R <= R_s < z[0]:
                    frac = (R_s - prev_R) / (z[0] - prev_R)
                    crossings.append((s_i, c_vals[-2] + frac * (c_vals[-1] - c_vals[-2])))
                    if len(crossings) == 5:
                        seg = c_vals[crossings[3][0]:crossings[4][0] + 3]
                        cmin, cmax = min(seg), max(seg)
                        for m_i in range(1, len(seg) - 1):
                            a_v, b_v, c_v = seg[m_i - 1], seg[m_i], seg[m_i + 1]
                            den = a_v - 2.0 * b_v + c_v
                            if b_v >= a_v and b_v >= c_v and abs(den) > 1e-15:
                                cmax = max(cmax, b_v - 0.125 * (c_v - a_v) ** 2 / den)
                            if b_v <= a_v and b_v <= c_v and abs(den) > 1e-15:
                                cmin = min(cmin, b_v - 0.125 * (c_v - a_v) ** 2 / den)
                        return crossings[4][1] - crossings[3][1], 0.5 * (cmax - cmin)
            return 0.0, 0.0

        lo_s, hi_s = 0.90, 1.08
        f_lo = poincare_after_burnin(lo_s)[0]
        for _ in range(24):
            mid_s = 0.5 * (lo_s + hi_s)
            fm_s = poincare_after_burnin(mid_s)[0]
            if f_lo * fm_s <= 0.0:
                hi_s = mid_s
            else:
                lo_s, f_lo = mid_s, fm_s
        _, amp_poinc = poincare_after_burnin(0.5 * (lo_s + hi_s))
        self.assertLess(abs(amp_poinc - amp_pred) / amp_pred, 0.003)

    def test_09_transverse_floquet_stability_of_post_hopf_cycle(self):
        """Theorem 7 & Table 9: Exact Floquet exponents, R'/R identity, symbolic bound, and full (4+k)D check."""
        tau, k, dt = 6.0, 3, 0.05
        r_t = k / tau
        R_cross = 295.6783
        inv_KR = 0.0 if math.isinf(self.p["K_R"]) else (self.p["mu_r"] / self.p["K_R"])

        def sR_fn(R_v):
            pRT2 = phi_RT2(0.0, R_v, self.p)
            return pRT2 / (pRT2 + self.p["alpha_r"])

        def f_lc(tv, y):
            R, A1, A2, A3, C = y
            return [
                self.p["mu_r"] * sR_fn(R) * R - inv_KR * R * R - self.p["rho"] * R * C - self.p["d_r"] * R,
                self.p["rho"] * R * C - r_t * A1,
                r_t * A1 - r_t * A2,
                r_t * A2 - r_t * A3,
                r_t * A3 - self.p["d_c"] * C - self.p["theta"] * C * C,
            ]

        z = [310.0, 100.0, 100.0, 100.0, 520.0]
        for _ in range(int(650.0 / dt)):
            z = rk4_step(f_lc, z, dt)

        while True:
            prev_R = z[0]
            z = rk4_step(f_lc, z, dt)
            if prev_R <= R_cross < z[0]:
                break

        z_start = list(z)
        cyc_R, cyc_C, cyc_sR, cyc_pCAR = [], [], [], []
        while True:
            R_v, C_v = z[0], z[4]
            cyc_R.append(R_v)
            cyc_C.append(C_v)
            cyc_sR.append(sR_fn(R_v))
            cyc_pCAR.append(phi_CAR(0.0, C_v, self.p))
            prev_R = R_v
            z = rk4_step(f_lc, z, dt)
            if len(cyc_R) > 100 and prev_R <= R_cross < z[0]:
                cyc_R.append(z[0])
                cyc_C.append(z[4])
                cyc_sR.append(sR_fn(z[0]))
                cyc_pCAR.append(phi_CAR(0.0, z[4], self.p))
                break

        n_cyc = len(cyc_R) - 1
        P_gamma = n_cyc * dt

        def trapz_avg(arr):
            return (0.5 * (arr[0] + arr[-1]) + sum(arr[1:-1])) / n_cyc

        R_bar = trapz_avg(cyc_R)
        C_bar = trapz_avg(cyc_C)
        sR_bar = trapz_avg(cyc_sR)
        pCAR_bar = trapz_avg(cyc_pCAR)
        C_min = min(cyc_C)

        lamT = self.p["mu_t"] * (1.0 - R_bar / self.p["K"]) - pCAR_bar
        lamI = self.p["beta"] * R_bar - self.p["rho"] * C_bar - self.p["d_i"]
        lamI_R_id = (self.p["beta"] + inv_KR) * R_bar - self.p["mu_r"] * sR_bar + self.p["d_r"] - self.p["d_i"]
        lamT_upper = self.p["mu_t"] * (1.0 - R_bar / self.p["K"]) - self.p["delta_C"] * (C_min ** self.p["l"]) / (C_min ** self.p["l"] + self.p["eps"])

        self.assertGreater(max(cyc_C) - C_min, 1000.0)
        self.assertLess(lamT, -0.126)
        self.assertLess(lamI, -0.294)
        self.assertLess(lamI + self.p["mu_i"], 0.0)
        self.assertLessEqual(lamT, lamT_upper + 1e-12)
        self.assertLess(lamT_upper, 0.0)
        self.assertAlmostEqual(lamI, lamI_R_id, delta=2e-3)

        dT0 = 1.0e-6
        z_full_T = [dT0, 0.0] + list(z_start)
        for _ in range(n_cyc):
            z_full_T = rk4_step(lambda tv, st: rhs_erlang(tv, st, self.p, tau=tau, k=k), z_full_T, dt)
        lamT_dyn = math.log(z_full_T[0] / dT0) / P_gamma
        self.assertAlmostEqual(lamT_dyn, lamT, delta=2e-3)

        dI0 = 1.0e-12
        z_full_I = [0.0, dI0] + list(z_start)
        for _ in range(n_cyc):
            z_full_I = rk4_step(lambda tv, st: rhs_erlang(tv, st, self.p, tau=tau, k=k), z_full_I, dt)
        lamI_dyn = math.log(z_full_I[1] / dI0) / P_gamma
        self.assertAlmostEqual(lamI_dyn, lamI, delta=2e-3)

    def test_10_non_adiabatic_ghost_bottleneck_overshoot_bypass(self):
        """Computational Prop 1 & Table 7: tau = 4d induces early dip yet cuts t_clear by > 160 days, while k=4, tau=4 escapes."""
        def sim_bypass(tau_val, k_val=2, t_max_sim=500.0):
            z = [3200.0, 0.0, 300.0] + [0.0] * k_val + [500.0]
            dt = 0.25
            c_min, t_max, t_clear = 500.0, 3200.0, 600.0
            for s_i in range(int(t_max_sim / dt)):
                z = rk4_step(lambda tv, st: rhs_erlang(tv, st, self.p, tau=tau_val, k=k_val), z, dt)
                if s_i * dt <= 15.0:
                    c_min = min(c_min, z[-1])
                t_max = max(t_max, z[0])
                if z[0] <= 1.0:
                    t_clear = (s_i + 1) * dt
                    break
            return c_min, t_max, t_clear, z[0]

        c0, tm0, tc0, _ = sim_bypass(0.0, k_val=2)
        c4, tm4, tc4, _ = sim_bypass(4.0, k_val=2)
        self.assertLess(c4, c0 - 100.0)
        self.assertGreater(tm4, tm0 + 200.0)
        self.assertLess(tc4, tc0 - 160.0)
        self.assertAlmostEqual(tc0, 422.85, delta=1.0)
        self.assertAlmostEqual(tc4, 254.54, delta=1.0)

        _, _, _, T_end_esc = sim_bypass(4.0, k_val=4, t_max_sim=350.0)
        self.assertGreater(T_end_esc, 5800.0)

    def test_11_cubic_hermite_rfde_and_post_fold_separatrix_expansion(self):
        """Computational Props 2(1) & 3: Monotone k -> inf RFDE convergence, T_sep expansion, and beyond-fold Hopf cure."""
        _, _, C_rfde = solve_rfde_M00_hermite(tau=2.5, T_end=20.0, dt=0.05, R0=350.0, C0=400.0, p=self.p)
        sat = (self.p["delta_C"] ** 2) / (self.p["delta_C"] ** 2 + self.p["alpha_r"])
        errs = []
        for kv in [2, 4, 8, 16]:
            r_t = kv / 2.5
            z = [350.0] + [0.0] * kv + [400.0]
            c_tr = [400.0]
            for _ in range(int(round(20.0 / 0.05))):
                def f_k(tv, y):
                    R = y[0]
                    A = y[1:1 + kv]
                    C = y[1 + kv]
                    dR = self.p["mu_r"] * sat * R - (self.p["mu_r"] / 25000.0) * R * R - self.p["rho"] * R * C - self.p["d_r"] * R
                    dA = [self.p["rho"] * R * C - r_t * A[0]] + [r_t * A[j - 1] - r_t * A[j] for j in range(1, kv)]
                    dC = r_t * A[-1] - self.p["d_c"] * C - self.p["theta"] * C * C
                    return [dR] + dA + [dC]
                z = rk4_step(f_k, z, 0.05)
                c_tr.append(z[-1])
            errs.append(max(abs(c_tr[i] - C_rfde[i]) for i in range(len(C_rfde))))
        for i in range(len(errs) - 1):
            self.assertGreater(errs[i], errs[i + 1])

        T_sep_0 = bisect_post_fold_separatrix(600.0, tau=0.0, k=2, K_R=13000.0, dt=1.0, T_end=450.0, n_iter=10, p=self.p)
        T_sep_2 = bisect_post_fold_separatrix(600.0, tau=2.0, k=2, K_R=13000.0, dt=1.0, T_end=450.0, n_iter=10, p=self.p)
        T_sep_3 = bisect_post_fold_separatrix(600.0, tau=3.0, k=2, K_R=13000.0, dt=1.0, T_end=450.0, n_iter=10, p=self.p)
        self.assertGreater(T_sep_2 - T_sep_0, 12.0)
        self.assertGreater(T_sep_3 - T_sep_0, 35.0)

        p13 = dict(self.p, K_R=13000.0)
        z_bf = [3000.0, 0.0, 300.0, 0.0, 0.0, 800.0]
        tc_bf = None
        for s_i in range(int(700.0 / 0.25)):
            z_bf = rk4_step(lambda tv, st: rhs_erlang(tv, st, p13, tau=4.0, k=2), z_bf, 0.25)
            if tc_bf is None and z_bf[0] <= 1.0:
                tc_bf = (s_i + 1) * 0.25
                break
        self.assertIsNotNone(tc_bf)
        self.assertAlmostEqual(tc_bf, 503.8, delta=3.0)

    def test_12_global_lhs_prcc_orthogonal_decoupling(self):
        """Computational Prop 4 & Table 10: Deterministic LHS-PRCC confirms orthogonal parameter decoupling."""
        res = run_lhs_prcc_study(N_lhs=80, dt_sim=1.5, seed=20261111, p=self.p)
        self.assertLess(res["delta_C"]["PRCC_tclear"], -0.70)
        self.assertGreater(res["mu_t"]["PRCC_tclear"], 0.55)
        self.assertLess(res["tau"]["PRCC_tclear"], -0.10)
        self.assertGreater(res["theta"]["PRCC_tauHopf"], 0.85)
        self.assertLess(res["mu_r"]["PRCC_tauHopf"], -0.90)
        self.assertLess(abs(res["mu_t"]["PRCC_tauHopf"]), 0.15)

    def test_13_v1_strogatz_ghost_and_verhulst_rk4_order(self):
        """V1: Strogatz (2015) parabolic ghost bottleneck & Verhulst 4th-order RK4 convergence."""
        v1 = run_v1_strogatz_ghost_and_verhulst_rk4()
        self.assertAlmostEqual(v1["T_exact"], 97.34654892, places=6)
        self.assertLess(v1["rel_err_quad"], 1.0e-8)
        self.assertLess(v1["rel_err_rk4"], 1.0e-8)
        self.assertGreater(v1["verhulst_order"], 3.99)
        self.assertLess(v1["verhulst_order"], 4.01)

    def test_14_v2_hutchinson_macdonald_erlang_and_hermite_rfde(self):
        """V2: MacDonald Erlang-k closed form, knot-exact linear DDE, and Hutchinson k -> inf."""
        v2 = run_v2_hutchinson_macdonald_and_hermite_dde()
        self.assertLess(v2["k1_max_re"], 0.0)
        for kv, rec in v2["macdonald"].items():
            self.assertLess(rec["diff"], 1.0e-12, msg=f"MacDonald k={kv} mismatch")
        taus_m = [v2["macdonald"][k]["num"] for k in [2, 3, 4, 8, 16]] + [v2["wright_inf"]]
        for i in range(len(taus_m) - 1):
            self.assertGreater(taus_m[i], taus_m[i + 1])
        self.assertLess(v2["max_lin_dde_err"], 1.0e-14)
        linfs = [v2["erlang_linf"][k] for k in [1, 2, 4, 8, 16, 32]]
        for i in range(len(linfs) - 1):
            self.assertGreater(linfs[i], linfs[i + 1])
        self.assertLess(linfs[-1], 0.025)

    def test_15_v3_beretta_kuang_mortality_instability_bubble(self):
        """V3: Cooke-van den Driessche / Beretta-Kuang finite instability bubble & switch speeds."""
        v3 = run_v3_beretta_kuang_bubble()
        self.assertAlmostEqual(v3["tau_minus"], 0.55904562, places=6)
        self.assertAlmostEqual(v3["tau_plus"], 5.05746596, places=6)
        self.assertGreater(v3["dRe_minus"], 1.50)
        self.assertLess(v3["dRe_plus"], -0.03)
        self.assertLess(v3["tail_sub"], 1.0e-3)
        self.assertGreater(v3["tail_bubble"], 0.25)
        self.assertLess(v3["tail_sup"], 1.0e-2)

    def test_16_v4_nonnormal_bautin_kuznetsov_l1_invariance(self):
        """V4: Similarity-transformed Guckenheimer-Holmes / Kuznetsov l_1 invariance & RK4 limit cycle."""
        v4 = run_v4_nonnormal_bautin_kuznetsov()
        self.assertAlmostEqual(v4["l1_canonical"], -0.500000000000, places=12)
        self.assertLess(v4["amp_formula_diff"], 1.0e-14)
        self.assertLess(v4["rk4_rel_err"], 0.012)

    def test_17_v5_kuznetsov1994_tumour_immune_and_maier_stein_separatrix(self):
        """V5: Kuznetsov (1994) BCL1 equilibria & stable eigenvector slope + Maier-Stein x_sep = 0."""
        v5 = run_v5_kuznetsov1994_and_maier_stein_separatrix()
        self.assertAlmostEqual(v5["E_sad"][0], 0.759765, places=5)
        self.assertAlmostEqual(v5["E_sad"][1], 267.797961, places=4)
        self.assertLess(v5["sad_err"], 5.0e-3)
        self.assertLess(v5["slope_rel_err"], 5.0e-4)
        self.assertLess(v5["maier_stein_max_err"], 1.0e-12)

    def test_18_v6_marino2008_lhs_prcc_dummy_falsification_gate(self):
        """V6: Marino et al. (2008) LHS-PRCC monotone sign recovery & dummy variable null gate."""
        v6 = run_v6_marino2008_lhs_prcc_dummy()
        self.assertGreater(v6["prccs"][0], 0.90)
        self.assertGreater(v6["prccs"][1], 0.90)
        self.assertLess(v6["prccs"][2], -0.85)
        self.assertLess(abs(v6["prccs"][3]), 0.08)
        self.assertGreater(min(abs(v6["t_stats"][0]), abs(v6["t_stats"][1]), abs(v6["t_stats"][2])), 25.0)
        self.assertLess(abs(v6["t_stats"][3]), 1.970)

    def test_19_v7_sirsv_epidemic_cross_domain_benchmark(self):
        """V7: Cross-domain autonomous SIRSV/SIRS/SIR epidemic benchmark testing Operators O1-O6."""
        v7 = run_v7_sirsv_epidemic_cross_domain_benchmark()

        # O1: Kermack-McKendrick SIR exact peak, relative error, dyadic RK4 order & cascade mass
        self.assertAlmostEqual(v7["sir_exact_peak"], 0.30580734, places=7)
        self.assertLess(v7["sir_peak_rel_err"], 1.0e-8)
        self.assertGreaterEqual(v7["rk4_emp_order"], 3.97)
        self.assertLessEqual(v7["rk4_emp_order"], 4.03)
        self.assertLess(v7["cascade_k4_mass_err"], 1.0e-14)

        # O1/GSPT: Fenichel slow manifold, Little's Law residual & transcritical overshoot
        self.assertAlmostEqual(v7["fenichel_err_30_90"], 0.00283, delta=1.0e-4)
        self.assertAlmostEqual(v7["dV_over"], 0.00437, delta=1.0e-4)
        self.assertGreater(v7["dV_over"], 0.0)
        self.assertLess(v7["littles_law_max_res"], 1.0e-14)

        # O3: SIRS Hopf atlas (k=1..11 stable, k=12 Beretta-Kuang bubble, monotone decay to RFDE)
        self.assertEqual(v7["hopf_rows"][0]["n_crossings"], 0)  # k=1
        self.assertEqual(v7["hopf_rows"][1]["n_crossings"], 0)  # k=4
        self.assertEqual(v7["hopf_rows"][2]["n_crossings"], 0)  # k=11
        self.assertEqual(v7["hopf_rows"][3]["n_crossings"], 2)  # k=12
        self.assertAlmostEqual(v7["hopf_rows"][3]["tau_w_minus"], 12.0205, delta=0.01)
        self.assertAlmostEqual(v7["hopf_rows"][3]["tau_w_plus"], 17.0462, delta=0.01)
        self.assertGreater(v7["hopf_rows"][3]["cross_speed_minus"], 0.0)
        self.assertLess(v7["hopf_rows"][3]["cross_speed_plus"], 0.0)
        taus_minus = [r["tau_w_minus"] for r in v7["hopf_rows"][3:]]  # 12, 13, 16, 32, RFDE
        for idx in range(len(taus_minus) - 1):
            self.assertGreater(taus_minus[idx], taus_minus[idx + 1])
        self.assertAlmostEqual(v7["hopf_rows"][-1]["tau_w_minus"], 5.4428, delta=0.01)

        # O4: Kuznetsov normal form l1 < 0 & transverse Floquet monodromy multiplier
        self.assertAlmostEqual(v7["l1_k12"], -1.2223, delta=0.01)
        self.assertLess(v7["l1_k12"], 0.0)
        self.assertAlmostEqual(v7["l1_k13"], -1.6435, delta=0.01)
        self.assertLess(v7["l1_k13"], 0.0)
        self.assertLess(v7["tangent_mu1_residual"], 5.0e-3)
        self.assertLess(v7["max_transverse_multiplier"], 1.0)
        self.assertAlmostEqual(v7["max_transverse_multiplier"], 0.8895, delta=0.015)
        self.assertLess(v7["transverse_floquet_exponent"], 0.0)
        self.assertAlmostEqual(v7["transverse_floquet_exponent"], -0.0070, delta=0.0015)

        # O2: Hermite RFDE method-of-steps and monotone Erlang-k convergence
        self.assertAlmostEqual(v7["trough_rfde"], 0.1865, delta=0.005)
        self.assertAlmostEqual(v7["rebound_rfde"], 0.2211, delta=0.005)
        linfs = [r["L_inf_vs_RFDE"] for r in v7["conv_rows"]]
        for idx in range(len(linfs) - 1):
            self.assertGreater(linfs[idx], linfs[idx + 1])
        self.assertAlmostEqual(linfs[0], 7.124e-2, delta=0.005)
        self.assertAlmostEqual(linfs[-1], 4.313e-3, delta=0.001)
        self.assertLess(linfs[-1], 5.0e-3)

        # O5: RK4 bisection shooting outbreak threshold S_crit vs 1/R0
        self.assertAlmostEqual(v7["S_crit_shot"], 0.331581, delta=0.001)
        self.assertAlmostEqual(v7["S_herd"], 0.331506, delta=0.001)
        self.assertLess(abs(v7["S_crit_shot"] - v7["S_herd"]), 5.0e-4)

        # O6: N=240 LHS-PRCC orthogonal sensitivity & dummy variable falsification
        self.assertAlmostEqual(v7["prcc"]["R0"]["prcc_Imax"], 0.9984, delta=0.005)
        self.assertAlmostEqual(v7["prcc"]["rho"]["prcc_I100"], -0.9811, delta=0.005)
        self.assertGreater(v7["prcc"]["dummy"]["p_Imax"], 0.05)
        self.assertGreater(v7["prcc"]["dummy"]["p_I100"], 0.05)

    def test_20_analytical_bridging_propositions_and_I0_collapse(self):
        """Propositions 1-3 & Comp Prop 1: Normal slow-river attraction, Schur determinant split, telescoping P(t), and I_0=200 collapse."""
        p = dict(self.p)
        l = p["l"]

        # 1. Proposition 1: Uniform Hurwitz J_RC(T) and transverse dI/I < -0.288 across T in [0, K]
        for K_R in [13000.0, 25000.0]:
            for T in [0.0, 1000.0, 2605.92, 4000.0, 5900.0]:
                R, C = solve_RC_given_T(T, K_R, p)
                self.assertGreater(C, 472.7)
                Tl = T ** l
                D = Tl + (R ** l) + p["eps"]
                u = p["delta_C"] * (R ** l) / D
                du_dR = p["delta_C"] * l * (R ** (l - 1.0)) * (Tl + p["eps"]) / (D * D)
                dsR_dR = 2.0 * u * p["alpha_r"] * du_dR / ((u * u + p["alpha_r"]) ** 2)
                j11 = R * (p["mu_r"] * dsR_dR - p["mu_r"] / K_R)
                j22 = -p["theta"] * C
                tr_rc = j11 + j22
                det_rc = j11 * j22 + (p["rho"] ** 2) * R * C
                lam_I_bound = p["mu_i"] - p["d_i"] + p["beta"] * R - p["rho"] * C
                self.assertLess(tr_rc, -0.136)
                self.assertGreater(det_rc, 0.0075)
                self.assertLess(lam_I_bound, -0.288)

        # 2. Proposition 2: Exact Schur determinant identity det J_TRC(T*) = T* g'(T*) det J_RC(T*) at K_R = 13,000
        p13 = dict(p)
        p13["K_R"] = 13000.0
        for lo_r, hi_r, expected_sign in [(2200.0, 2550.0, 1.0), (2650.0, 3000.0, -1.0)]:
            lo, hi = lo_r, hi_r
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if g_of_T(lo, 13000.0, p13)[0] * g_of_T(mid, 13000.0, p13)[0] <= 0.0:
                    hi = mid
                else:
                    lo = mid
            Ts = 0.5 * (lo + hi)
            Rs, Cs = solve_RC_given_T(Ts, 13000.0, p13)
            dg_dT = (g_of_T(Ts + 1e-4, 13000.0, p13)[0] - g_of_T(Ts - 1e-4, 13000.0, p13)[0]) / 2e-4
            x_eq = [Ts, 0.0, Rs, Cs]
            idx = [0, 2, 3]
            J3 = [[0.0] * 3 for _ in range(3)]
            h = 1e-5
            for ci, col_idx in enumerate(idx):
                xp, xm = list(x_eq), list(x_eq)
                xp[col_idx] += h
                xm[col_idx] -= h
                fp, fm = rhs_4d(0.0, xp, p13), rhs_4d(0.0, xm, p13)
                for ri, row_idx in enumerate(idx):
                    J3[ri][ci] = (fp[row_idx] - fm[row_idx]) / (2.0 * h)
            det3 = (
                J3[0][0] * (J3[1][1] * J3[2][2] - J3[1][2] * J3[2][1])
                - J3[0][1] * (J3[1][0] * J3[2][2] - J3[1][2] * J3[2][0])
                + J3[0][2] * (J3[1][0] * J3[2][1] - J3[1][1] * J3[2][0])
            )
            det_rc = J3[1][1] * J3[2][2] - J3[1][2] * J3[2][1]
            schur_rhs = Ts * dg_dT * det_rc
            self.assertLess(abs(det3 - schur_rhs) / abs(det3), 1.0e-5)
            self.assertGreater(expected_sign * det3, 0.0)

        # 3. Proposition 3: Dynamic verification of telescoping committed-lineage law dP/dt & Bernoulli RFDE envelope
        z_test = [3200.0, 25.0, 300.0, 40.0, 20.0, 10.0, 500.0]  # k = 3
        dz = rhs_erlang(0.0, z_test, p, tau=3.6, k=3)
        dP_num = dz[3] + dz[4] + dz[5] + dz[6]
        dP_exact = (p["rho"] * (z_test[1] + z_test[2]) - p["omega"] * z_test[0] - p["d_c"] - p["theta"] * z_test[6]) * z_test[6]
        self.assertLess(abs(dP_num - dP_exact), 1.0e-12)

        _, _, C_rfde = solve_rfde_M00_hermite(tau=2.5, T_end=2.5, dt=0.05, R0=350.0, C0=400.0, p=p)
        C_bern = (p["d_c"] * 400.0) / ((p["d_c"] + p["theta"] * 400.0) * math.exp(p["d_c"] * 2.5) - p["theta"] * 400.0)
        self.assertLessEqual(C_rfde[-1], C_bern + 1.0e-6)

        # 4. Off-manifold I_0 = 200 collapse onto M_I and preserved ghost-throat bypass
        def sim_I200(tv):
            st = [3200.0, 200.0, 300.0, 0.0, 0.0, 500.0]
            dt_i = 0.25
            I60 = None
            tc = 600.0
            for s_i in range(int(450.0 / dt_i)):
                st = rk4_step(lambda t_v, y: rhs_erlang(t_v, y, p, tau=tv, k=2), st, dt_i)
                t_c = (s_i + 1) * dt_i
                if abs(t_c - 60.0) < 1.0e-9:
                    I60 = st[1]
                if st[0] <= 1.0:
                    tc = t_c
                    break
            return I60, tc

        I60_0, tc_0 = sim_I200(0.0)
        I60_4, tc_4 = sim_I200(4.0)
        self.assertLess(I60_4, 1.0e-5)
        self.assertLess(tc_4, tc_0 - 110.0)

        p13_c = dict(p, K_R=13000.0)
        lo_c, hi_c = 2650.0, 3000.0
        for _ in range(45):
            mid_c = 0.5 * (lo_c + hi_c)
            if g_of_T(lo_c, 13000.0, p13_c)[0] * g_of_T(mid_c, 13000.0, p13_c)[0] <= 0.0:
                hi_c = mid_c
            else:
                lo_c = mid_c
        T_cx = 0.5 * (lo_c + hi_c)
        R_cx, C_cx = solve_RC_given_T(T_cx, 13000.0, p13_c)
        self.assertAlmostEqual(T_cx, 2827.71, delta=0.5)
        # Verify Theorem 8 exact rank-1 transfer-kernel characteristic equation and Corollary 3 eps-thresholds
        import cmath
        h_f = 1.0e-6
        st0 = [T_cx, 0.0, R_cx, C_cx]
        idxs3 = [0, 2, 3]
        J_trc = [[0.0] * 3 for _ in range(3)]
        for ci, ic in enumerate(idxs3):
            sp, sm = list(st0), list(st0)
            sp[ic] += h_f
            sm[ic] -= h_f
            fp = rhs_4d(0.0, sp, p13_c)
            fm = rhs_4d(0.0, sm, p13_c)
            for ri, ir in enumerate(idxs3):
                J_trc[ri][ci] = (fp[ir] - fm[ir]) / (2.0 * h_f)

        tr3 = J_trc[0][0] + J_trc[1][1] + J_trc[2][2]
        m23 = ((J_trc[0][0] * J_trc[1][1] - J_trc[0][1] * J_trc[1][0])
               + (J_trc[0][0] * J_trc[2][2] - J_trc[0][2] * J_trc[2][0])
               + (J_trc[1][1] * J_trc[2][2] - J_trc[1][2] * J_trc[2][1]))
        def _det3(M):
            return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                    - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                    + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
        det3_v = _det3(J_trc)
        self.assertLess(tr3, 0.0)
        self.assertLess(det3_v, 0.0)
        self.assertGreater(-tr3 * m23 + det3_v, 0.0)

        Jdel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, p13_c["rho"] * C_cx, p13_c["rho"] * R_cx]]
        J0 = [[J_trc[r][c] - Jdel[r][c] for c in range(3)] for r in range(3)]
        jTT, jTR, jTC = J0[0]
        jRT, jRR, _ = J0[1]

        def _P_cx(lam):
            return _det3([
                [lam - J0[0][0], -J0[0][1], -J0[0][2]],
                [-J0[1][0], lam - J0[1][1], -J0[1][2]],
                [-J0[2][0], -J0[2][1], lam - J0[2][2]],
            ])

        def _Q_cx(lam):
            return (-p13_c["rho"] * R_cx * ((lam - jTT) * (lam - jRR - p13_c["rho"] * C_cx) - jTR * jRT)
                    - p13_c["rho"] * C_cx * jRT * jTC)

        lam_probe = 0.12 + 0.34j
        det_probe = _det3([[lam_probe - J_trc[r][c] if r == c else -J_trc[r][c] for c in range(3)] for r in range(3)])
        self.assertLess(abs(_P_cx(lam_probe) + _Q_cx(lam_probe) - det_probe), 1.0e-8)

        def _M_Th_cx(w):
            z_q = -_Q_cx(1j * w) / _P_cx(1j * w)
            th = cmath.phase(z_q)
            if th < 0.0:
                th += 2.0 * math.pi
            return abs(z_q), th

        self.assertGreater(_M_Th_cx(0.0)[0], 1.0)
        lo_w, hi_w = 0.05, 0.35
        for _ in range(50):
            mw = 0.5 * (lo_w + hi_w)
            if (_M_Th_cx(lo_w)[0] - 1.0) * (_M_Th_cx(mw)[0] - 1.0) <= 0.0:
                hi_w = mw
            else:
                lo_w = mw
        w_inf = 0.5 * (lo_w + hi_w)
        tau_cx_inf = _M_Th_cx(w_inf)[1] / w_inf
        self.assertAlmostEqual(tau_cx_inf, 2.6110, delta=1.0e-3)

        expected_tau_cx = {1: 7.2053, 2: 3.4132, 3: 3.0553, 4: 2.9182, 8: 2.7485}
        prev_tau_cx = 1.0e9
        for k_cx, exp_tv in expected_tau_cx.items():
            a_w, b_w = 0.05, w_inf - 1.0e-6
            def _gap_cx(wv):
                mv, thv = _M_Th_cx(wv)
                return k_cx * math.atan(math.sqrt(max(0.0, mv ** (2.0 / k_cx) - 1.0))) - thv
            for _ in range(50):
                mw = 0.5 * (a_w + b_w)
                if _gap_cx(a_w) * _gap_cx(mw) <= 0.0:
                    b_w = mw
                else:
                    a_w = mw
            wk_cx = 0.5 * (a_w + b_w)
            tauk_cx = (k_cx / wk_cx) * math.tan(_M_Th_cx(wk_cx)[1] / k_cx)
            self.assertAlmostEqual(tauk_cx, exp_tv, delta=1.0e-3)
            self.assertLess(tauk_cx, prev_tau_cx)
            prev_tau_cx = tauk_cx
        self.assertGreater(prev_tau_cx, tau_cx_inf)

        self.assertLess(max(abs(v) for v in rhs_4d(0.0, [T_cx, 0.0, R_cx, C_cx], p13_c)), 1.0e-10)
        def _coex_amp_growth(tv):
            r_t = 2.0 / tv
            a_cx = p13_c["rho"] * R_cx * C_cx / r_t
            st = [T_cx + 1.0, 0.0, R_cx, a_cx, a_cx, C_cx]
            d_init, d_late = 0.0, 0.0
            for si in range(int(1200.0 / 0.25)):
                st = rk4_step(lambda _t, _y: rhs_erlang(_t, _y, p13_c, tau=tv, k=2), st, 0.25)
                d_cur = abs(st[0] - T_cx)
                t_c = (si + 1) * 0.25
                if 300.0 <= t_c <= 500.0:
                    d_init = max(d_init, d_cur)
                elif 900.0 <= t_c <= 1200.0:
                    d_late = max(d_late, d_cur)
            return d_late / max(1e-12, d_init)
        self.assertLess(_coex_amp_growth(3.2), 0.50)
        self.assertGreater(_coex_amp_growth(3.7), 2.0)

        sig0 = math.sqrt(p["alpha_r"] * p["d_r"] / (p["mu_r"] - p["d_r"]))
        sig1 = math.sqrt(p["alpha_r"] * (p["d_r"] + p["mu_t"]) / (p["mu_r"] - p["d_r"] - p["mu_t"]))
        R_eps0 = ((sig0 / (p["delta_C"] - sig0)) * p["eps"]) ** (1.0 / p["l"])
        R_eps1 = ((sig1 / (p["delta_C"] - sig1)) * p["eps"]) ** (1.0 / p["l"])
        r_race = (sig1 / (p["delta_C"] - sig1)) ** (1.0 / p["l"])

        def _sim4(x0, T_end=800.0, dt_s=0.25):
            st = list(x0)
            for _ in range(int(T_end / dt_s)):
                st = rk4_step(lambda _t, _y: rhs_4d(_t, _y, p), st, dt_s)
            return st

        xf_zero = _sim4([0.0, 0.0, 0.99 * R_eps0, 1.0e-6], T_end=1200.0)
        self.assertLess(xf_zero[2], 1.0e-15)
        self.assertLess(xf_zero[3], 1.0e-15)
        xf_cure0 = _sim4([0.0, 0.0, 1.01 * R_eps0, 1.0e-6], T_end=1200.0)
        self.assertGreater(xf_cure0[2], 250.0)
        self.assertGreater(xf_cure0[3], 450.0)

        T_probe = 1.0e-6
        R_race_probe = (r_race ** p["l"] * T_probe ** p["l"] + R_eps1 ** p["l"]) ** (1.0 / p["l"])
        xf_esc = _sim4([T_probe, 0.0, 0.5 * R_eps0, 1.0e-6], T_end=800.0)
        self.assertGreater(xf_esc[0], 5800.0)
        self.assertLess(xf_esc[3], 1.0e-10)
        xf_cure1 = _sim4([T_probe, 0.0, 2.0 * R_race_probe, 1.0e-6], T_end=800.0)
        self.assertLess(xf_cure1[0], 1.0e-10)
        self.assertGreater(xf_cure1[3], 450.0)

    def test_21_literature_oncology_model_benchmarks(self):
        """Comp Prop 5 & Table 11: Head-to-head validation against Kuznetsov 1994, de Pillis 2005/2006, Owens-Bozic 2021, and Barros 2021 CARTmath."""
        b = run_literature_oncology_benchmarks(self.p)

        # 1. de Pillis et al. (2005, 2006) fractional-Hill sub-limit + boundary blowup check
        self.assertLess(b["max_hill_diff"], 1.0e-12)
        self.assertAlmostEqual(b["dp"]["tc"], 265.64, delta=0.05)
        self.assertAlmostEqual(b["dp"]["tmax"], 3456.55, delta=0.05)
        self.assertAlmostEqual(b["dp"]["cmax"], 569.62, delta=0.05)
        self.assertAlmostEqual(b["dp"]["y"][5], 500.00, delta=0.05)
        self.assertGreater(b["y_uncomp_R50"], 9.0e8)
        self.assertAlmostEqual(b["y_comp_R50"], 23436.8, delta=1.0)

        # 2. Kuznetsov et al. (1994) RVE-scaled bilinear mass-action ODE
        self.assertAlmostEqual(b["kuz"]["tc"], 1.78, delta=0.02)
        self.assertAlmostEqual(b["kuz"]["tc_pub"], 1.79, delta=0.02)
        self.assertAlmostEqual(b["kuz"]["tmax"], 3200.00, delta=0.01)
        self.assertAlmostEqual(b["kuz"]["cmax"], 506.41, delta=0.05)
        self.assertAlmostEqual(b["kuz"]["cmax_pub"], 506.44, delta=0.05)
        self.assertAlmostEqual(b["kuz"]["y"][1], 3.86, delta=0.05)

        # 3. Owens & Bozic (2021) instantaneous ratio-dependent Hill CAR-T ODE
        self.assertAlmostEqual(b["ob"]["tc"], 115.67, delta=0.05)
        self.assertAlmostEqual(b["ob"]["tmax"], 3332.53, delta=0.05)
        self.assertAlmostEqual(b["ob"]["cmax"], 1808.88, delta=0.05)
        self.assertLess(b["ob"]["y"][1], 0.05)
        self.assertAlmostEqual(b["ob"]["sep"], 3964.15, delta=1.0)

        # 4. Barros et al. (2021, CARTmath) three-compartment effector-memory CAR-T ODE
        self.assertAlmostEqual(b["bar"]["tc"], 15.00, delta=0.05)
        self.assertAlmostEqual(b["bar"]["tmax"], 3200.00, delta=0.01)
        self.assertAlmostEqual(b["bar"]["cmax"], 1645.46, delta=0.10)
        self.assertAlmostEqual(b["bar"]["y"][0], 7.08, delta=0.05)
        self.assertAlmostEqual(b["bar"]["y"][1], 246.23, delta=0.05)
        self.assertAlmostEqual(b["bar"]["y"][2], 877.76, delta=0.05)

        # 5. Proposed compactified system (2.2): tau = 0 vs tau = 4.0 d (k = 2)
        self.assertAlmostEqual(b["p0"]["tc"], 422.85, delta=0.10)
        self.assertAlmostEqual(b["p0"]["tmax"], 3479.86, delta=0.05)
        self.assertAlmostEqual(b["p0"]["cmax"], 553.73, delta=0.05)
        self.assertAlmostEqual(b["p0"]["y"][5], 493.69, delta=0.05)

        self.assertAlmostEqual(b["p4"]["tc"], 254.54, delta=0.10)
        self.assertAlmostEqual(b["p4"]["tmax"], 3731.27, delta=0.05)
        self.assertAlmostEqual(b["p4"]["cmax"], 1100.31, delta=0.05)
        self.assertAlmostEqual(b["p4"]["y"][5], 447.65, delta=0.05)
        self.assertLess(b["p4"]["tc"], 0.65 * b["p0"]["tc"])

        self.assertAlmostEqual(b["p0"]["sep"], 2181.6, delta=1.5)
        self.assertAlmostEqual(b["p4"]["sep"], 2221.6, delta=1.5)
        self.assertGreater(b["p4"]["sep"] - b["p0"]["sep"], 35.0)


# ==============================================================================
# 6. LIVE CONSOLE REPRODUCTION OF MANUSCRIPT TABLES 3-11
# ==============================================================================
def print_manuscript_tables_report(p=P_NOM_JMB):
    print("\n" + "=" * 96)
    print("STAGE 2: LIVE REPRODUCTION OF JMB MANUSCRIPT TABLES 3-11 (EXACT FIRST-PRINCIPLES OUTPUT)")
    print("=" * 96)

    # Table 3: 16-Stratum Census
    eqs = compute_six_macroscopic_equilibria(p)
    print("\n[TABLE 3] Complete 16-Stratum Orthant Equilibrium Census (K_R = 25,000 cells/RVE):")
    print(f"  {'Equilibrium':<12} | {'T*':>10} | {'I*':>10} | {'R*':>11} | {'C*':>10}")
    print("  " + "-" * 65)
    for k_nm, coords in eqs.items():
        print(f"  {k_nm:<12} | {coords[0]:10.2f} | {coords[1]:10.2f} | {coords[2]:11.2f} | {coords[3]:10.2f}")

    # Table 4: Fold & Ghost Bottleneck
    KR_fold, Tf, Rf, Cf = find_KR_fold(p)
    m_inf = ghost_bottleneck_metrics(math.inf, p)
    m_nom = ghost_bottleneck_metrics(25000.0, p)
    print(f"\n[TABLE 4] Support Fold (K_R^fold = {KR_fold:.4f} cells) & Ghost-Bottleneck Amplification:")
    print(f"  Uncompactified (K_R -> inf):  T* = {m_inf['T_star']:.2f}, g(T*) = {m_inf['g_star']:+.6f} d^-1, Cauchy = {m_inf['T_Cauchy']:.2f} d, W = {m_inf['T_W85']:.2f} d")
    print(f"  Compactified (K_R = 25,000):  T* = {m_nom['T_star']:.2f}, g(T*) = {m_nom['g_star']:+.6f} d^-1, Cauchy = {m_nom['T_Cauchy']:.2f} d, W = {m_nom['T_W85']:.2f} d")
    print(f"  Critical Fold (K_R^fold):     T_f = {Tf:.2f}, R_f = {Rf:.2f}, C_f = {Cf:.2f}, g(T_f) = 0.000000 d^-1")

    # Table 5: Hopf Atlas & Kuznetsov l_1
    atlas = compute_analytical_hopf_atlas(25000.0, p)
    print("\n[TABLE 5] Erlang-k & Discrete-RFDE Hopf Bifurcation Atlas + Kuznetsov First Lyapunov Coeff l_1(k):")
    print(f"  {'Shape k':<10} | {'tau_Hopf^- [d]':>14} | {'omega_k [rad/d]':>15} | {'Period [d]':>11} | {'dRe/dtau':>13} | {'Kuznetsov l_1(k)':>18}")
    print("  " + "-" * 92)
    print(f"  {'1':<10} | {'+inf (0 roots)':>14} | {'---':>15} | {'---':>11} | {'---':>13} | {'Uncond. Stable':>18}")
    for kv in [2, 3, 4, 8, 16]:
        nf = compute_kuznetsov_hopf_normal_form(kv, 0, 25000.0, p)
        per = 2.0 * math.pi / nf["omega_h"]
        print(f"  {str(kv):<10} | {nf['tau_h']:14.6f} | {nf['omega_h']:15.6f} | {per:11.4f} | {nf['dRe_dtau']:+13.6e} | {nf['l1']:+18.6e}")
    rf = atlas["RFDE"]
    print(f"  {'inf (RFDE)':<10} | {rf['tau_Hopf']:14.6f} | {rf['w']:15.6f} | {rf['period']:11.4f} | {rf['dRe_dtau']:+13.6e} | {'Supercritical lim':>18}")
    print(f"  * Beretta-Kuang k=2 Upper Re-stabilization Threshold: tau_Hopf^+(2) = {atlas['Erlang'][2][1][0]:.4f} days")

    # Table 6: Pre-Existing Canonical Model Validation Matrix (Benchmarks V1-V7)
    v1 = run_v1_strogatz_ghost_and_verhulst_rk4()
    v2 = run_v2_hutchinson_macdonald_and_hermite_dde()
    v3 = run_v3_beretta_kuang_bubble()
    v4 = run_v4_nonnormal_bautin_kuznetsov()
    v5 = run_v5_kuznetsov1994_and_maier_stein_separatrix()
    v6 = run_v6_marino2008_lhs_prcc_dummy()
    v7 = run_v7_sirsv_epidemic_cross_domain_benchmark()
    print("\n[TABLE 6] Pre-Existing Canonical Model Validation Matrix (Benchmarks V1-V7):")
    print(f"  V1 (Strogatz Ghost / Verhulst RK4):  T_exact = {v1['T_exact']:.6f} vs T_quad = {v1['T_quad']:.6f} (rel {v1['rel_err_quad']:.2e}), T_rk4 = {v1['T_rk4']:.6f} (rel {v1['rel_err_rk4']:.2e}), Order = {v1['verhulst_order']:.4f}")
    print(f"  V2 (MacDonald k=2..16 / Linear DDE): max |tau_num - tau_ex| = {max(r['diff'] for r in v2['macdonald'].values()):.2e}, lin DDE err = {v2['max_lin_dde_err']:.2e}, Hutch L_inf(k=1->32) = {v2['erlang_linf'][1]:.4f}->{v2['erlang_linf'][32]:.4f}")
    print(f"  V3 (Beretta-Kuang Mortality Bubble): [tau_-, tau_+] = [{v3['tau_minus']:.6f}, {v3['tau_plus']:.6f}], tails = ({v3['tail_sub']:.2e}, {v3['tail_bubble']:.3f}, {v3['tail_sup']:.2e})")
    print(f"  V4 (Non-Normal Bautin Kuznetsov l1): l1_canon = {v4['l1_canonical']:.6f}, l1_tilde = {v4['l1_nonnormal']:.6f}, amp diff = {v4['amp_formula_diff']:.2e}, RK4 rel = {v4['rk4_rel_err']:.2%}")
    print(f"  V5 (Kuznetsov 1994 / Maier-Stein):   slope_exact = {v5['slope_exact']:.4f} vs slope_num = {v5['slope_num']:.4f} (rel {v5['slope_rel_err']:.2e}), MS max |x_sep| = {v5['maier_stein_max_err']:.2e}")
    print(f"  V6 (Marino 2008 LHS-PRCC + Dummy):   PRCC = [{v6['prccs'][0]:+.4f}, {v6['prccs'][1]:+.4f}, {v6['prccs'][2]:+.4f}, dummy={v6['prccs'][3]:+.4f} (|t|={abs(v6['t_stats'][3]):.3f} < 1.970)]")
    print(f"  V7 (Kermack 1927 / Hethcote 2000 SIRSV): SIR rel={v7['sir_peak_rel_err']:.2e} (p={v7['rk4_emp_order']:.3f}), GSPT={v7['fenichel_err_30_90']:.5f}, k12=[{v7['hopf_rows'][3]['tau_w_minus']:.3f},{v7['hopf_rows'][3]['tau_w_plus']:.3f}]->RFDE={v7['hopf_rows'][-1]['tau_w_minus']:.4f}, l1={v7['l1_k12']:.3f}, |mu|_max={v7['max_transverse_multiplier']:.3f}, PRCC R0={v7['prcc']['R0']['prcc_Imax']:+.4f} (dummy p={v7['prcc']['dummy']['p_Imax']:.3f})")

    # Table 7: Non-Adiabatic Ghost-Throat Bypass
    print("\n[TABLE 7] Non-Adiabatic Slow-Manifold Detachment & Ghost-Throat Overshoot Bypass (k = 2):")
    print(f"  {'tau [d]':>7} | {'d_a [d^-1]':>10} | {'Early C_min':>12} | {'Peak T_max':>11} | {'t_clear [d]':>12}")
    print("  " + "-" * 64)
    for tv, dav in [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0), (4.0, 0.0293)]:
        ps = dict(p)
        ps["d_a"] = dav
        z = [3200.0, 0.0, 300.0, 0.0, 0.0, 500.0]
        dt = 0.05
        c_min, t_max, t_cl = 500.0, 3200.0, 600.0
        for s_i in range(int(450.0 / dt)):
            z = rk4_step(lambda t_v, st: rhs_erlang(t_v, st, ps, tau=tv, k=2), z, dt)
            if (s_i + 1) * dt <= 15.0:
                c_min = min(c_min, z[-1])
            t_max = max(t_max, z[0])
            if z[0] <= 1.0:
                t_cl = (s_i + 1) * dt
                break
        print(f"  {tv:7.1f} | {dav:10.4f} | {c_min:12.2f} | {t_max:11.2f} | {t_cl:12.1f}")

    # Table 8A & 8B: Near-Hopf Kuznetsov Verification & Post-Hopf Limit-Cycle Floquet Atlas
    nf2 = compute_kuznetsov_hopf_normal_form(2, 0, 25000.0, p)
    print(f"\n[TABLE 8A] Analytical Kuznetsov Normal-Form Amplitude Law near tau_Hopf^-(2) = {nf2['tau_h']:.6f} d:")
    print(f"  {'Delta_tau [d]':>13} | {'Analytical Delta C_pred':>24} | {'Poincare RK4 Ref':>21} | {'Agreement':>11}")
    print("  " + "-" * 78)
    for dtau, rk4_ref in [(0.0020, 27.0537), (0.0050, 42.7562), (0.0100, 60.4060)]:
        amp_pred = 2.0 * abs(nf2["q"][-1]) * math.sqrt(-nf2["dRe_dtau"] * dtau / nf2["Re_c1"])
        ratio_pct = 100.0 * (rk4_ref / amp_pred)
        print(f"  {dtau:13.4f} | {amp_pred:24.4f} | {rk4_ref:21.4f} | {ratio_pct:10.2f}%")

    print("\n[TABLE 8B] Post-Hopf Limit-Cycle Extrema & Transverse Target Floquet Exponent Lambda_T(Gamma_tau):")
    print(f"  {'k':>3} | {'tau [d]':>7} | {'C_min [cells]':>13} | {'C_max [cells]':>13} | {'Delta C':>10} | {'Lambda_T [d^-1]':>16}")
    print("  " + "-" * 74)
    R_s_lc, C_s_lc = solve_RC_given_T(0.0, 25000.0, p)
    sat_m00 = (p["delta_C"] ** 2) / (p["delta_C"] ** 2 + p["alpha_r"])
    for kv, tv in [(2, 3.0), (2, 6.0), (2, 8.0), (2, 10.0), (3, 6.0), (3, 8.0)]:
        r_t = kv / tv
        a_eq = p["rho"] * R_s_lc * C_s_lc / r_t
        z_lc = [R_s_lc * 1.05] + [a_eq * 0.95] * kv + [C_s_lc * 1.15]
        dt_lc = 0.05
        t_end_lc = 14000.0 if (kv == 2 and tv == 6.0) else 8000.0
        n_lc = int(t_end_lc / dt_lc)
        n_tail_lc = int((t_end_lc - 250.0) / dt_lc)
        tail_c, tail_r = [], []
        for s_i in range(n_lc):
            def f_lc_tab(t_v, y):
                Rv = y[0]
                Av = y[1:1 + kv]
                Cv = y[1 + kv]
                dR = p["mu_r"] * sat_m00 * Rv - (p["mu_r"] / 25000.0) * Rv * Rv - p["rho"] * Rv * Cv - p["d_r"] * Rv
                dA = [p["rho"] * Rv * Cv - r_t * Av[0]] + [r_t * Av[j - 1] - r_t * Av[j] for j in range(1, kv)]
                dC = r_t * Av[-1] - p["d_c"] * Cv - p["theta"] * Cv * Cv
                return [dR] + dA + [dC]
            z_lc = rk4_step(f_lc_tab, z_lc, dt_lc)
            if s_i >= n_tail_lc:
                tail_c.append(z_lc[-1])
                tail_r.append(z_lc[0])
        c_lo_v, c_hi_v = min(tail_c), max(tail_c)
        cr_idx = [m for m in range(len(tail_c) - 1) if tail_c[m] <= C_s_lc < tail_c[m + 1]]
        if len(cr_idx) >= 2:
            seg_c, seg_r = tail_c[cr_idx[0]:cr_idx[-1]], tail_r[cr_idx[0]:cr_idx[-1]]
            lam_avg = sum(p["mu_t"] * (1.0 - rv / p["K"]) - phi_CAR(0.0, cv, p) for rv, cv in zip(seg_r, seg_c)) / len(seg_c)
        else:
            lam_avg = p["mu_t"] * (1.0 - tail_r[-1] / p["K"]) - phi_CAR(0.0, tail_c[-1], p)
        print(f"  {kv:3d} | {tv:7.1f} | {c_lo_v:13.2f} | {c_hi_v:13.2f} | {c_hi_v - c_lo_v:10.2f} | {lam_avg:+16.5f}")

    # Table 9: Post-Fold Separatrix Deformation
    print("\n[TABLE 9] Post-Fold Separatrix Expansion T_sep(C_0; tau) at K_R = 13,000 < K_R^fold:")
    print(f"  {'Bolus C_0':>10} | {'T_sep(tau=0d)':>14} | {'T_sep(tau=3d)':>14} | {'Gain Delta T_sep':>17}")
    print("  " + "-" * 64)
    for c0 in [600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0]:
        s0 = bisect_post_fold_separatrix(c0, tau=0.0, k=2, K_R=13000.0, dt=0.5, T_end=1500.0, n_iter=11, p=p)
        s3 = bisect_post_fold_separatrix(c0, tau=3.0, k=2, K_R=13000.0, dt=0.5, T_end=1500.0, n_iter=11, p=p)
        print(f"  {c0:10.1f} | {s0:14.1f} | {s3:14.1f} | {s3 - s0:+17.1f}")
    print("  * At tau = 4.0 d > tau_coex(2) = 3.4132 d, E_coex loses stability via Hopf and cures (e.g. ~503.8 d from T0=3000, C0=800).")

    # Table 10: Deterministic N = 240 LHS-PRCC
    prcc_res = run_lhs_prcc_study(N_lhs=240, dt_sim=0.5, seed=20261111, p=p)
    print("\n[TABLE 10] Deterministic Global Sensitivity Analysis (LHS-PRCC, N = 240, seed = 20261111):")
    print(f"  {'Parameter':<10} | {'PRCC(t_clear)':>15} | {'PRCC(tau_Hopf*)':>17}")
    print("  " + "-" * 48)
    for nm, _, _ in LHS_SENSITIVITY_SPECS:
        print(f"  {nm:<10} | {prcc_res[nm]['PRCC_tclear']:+15.4f} | {prcc_res[nm]['PRCC_tauHopf']:+17.4f}")

    # Table 11: Head-to-Head Benchmark Validation Against Established Oncology & CAR-T Models
    b = run_literature_oncology_benchmarks(p)
    print("\n[TABLE 11] HEAD-TO-HEAD BENCHMARK VALIDATION AGAINST ESTABLISHED ONCOLOGY & CAR-T MODELS")
    print(f"  {'Model':<26} | {'T_max [cells]':>13} | {'C_max [cells]':>13} | {'t_clear [d]':>11} | {'Post-Cure / Memory [cells]':<28} | {'Key Structural Note'}")
    print("  " + "-" * 124)
    rows_t11 = [
        ("Kuznetsov 1994", b["kuz"]["tmax"], b["kuz"]["cmax"], b["kuz"]["tc"], f"E(200)={b['kuz']['y'][1]:.2f}", "Bilinear lysis; omits swelling & plateau"),
        ("de Pillis 2006 Limit", b["dp"]["tmax"], b["dp"]["cmax"], b["dp"]["tc"], f"C(500)={b['dp']['y'][5]:.2f}", f"Frac Hill diff={b['max_hill_diff']:.2e}; R(50)={b['y_uncomp_R50']:.2e}"),
        ("Owens & Bozic 2021", b["ob"]["tmax"], b["ob"]["cmax"], b["ob"]["tc"], f"C(500)={b['ob']['y'][1]:.2f}", f"Sep T_sep={b['ob']['sep']:.2f}; zero post-cure Hopf"),
        ("Barros 2021 CARTmath", b["bar"]["tmax"], b["bar"]["cmax"], b["bar"]["tc"], f"CT={b['bar']['y'][1]:.2f}, CM={b['bar']['y'][2]:.2f}", "Durable CM; bilinear killing omits swelling"),
        ("Proposed tau=0", b["p0"]["tmax"], b["p0"]["cmax"], b["p0"]["tc"], f"C(500)={b['p0']['y'][5]:.2f}", f"Bounded R(50)={b['y_comp_R50']:.1f}; slow-river plateau"),
        ("Proposed tau=4d, k=2", b["p4"]["tmax"], b["p4"]["cmax"], b["p4"]["tc"], f"C(500)={b['p4']['y'][5]:.2f}", f"Ghost bypass & T_sep(tau=0->3) {b['p0']['sep']:.1f}->{b['p4']['sep']:.1f}"),
    ]
    for m_name, tmax_v, cmax_v, tc_v, post_str, note_str in rows_t11:
        print(f"  {m_name:<26} | {tmax_v:13.2f} | {cmax_v:13.2f} | {tc_v:11.2f} | {post_str:<28} | {note_str}")

    return prcc_res


# ==============================================================================
# 7. SPRINGER JMB PUBLICATION FIGURES (TRIPLE-REDUNDANT COLAB RENDERING)
# ==============================================================================
def _display_inline_colab(png_path):
    try:
        from IPython.display import HTML, Image, display
        display(Image(filename=png_path))
        with open(png_path, "rb") as f_img:
            b64 = base64.b64encode(f_img.read()).decode("ascii")
        display(HTML(f'<div style="margin:8px 0;"><img src="data:image/png;base64,{b64}" style="max-width:100%;border:1px solid #ddd;"/></div>'))
    except Exception:
        pass


def _save_and_show_atlas(fig, png_path, pdf_path=None):
    import matplotlib.pyplot as plt
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    if pdf_path:
        fig.savefig(pdf_path, bbox_inches="tight")
    plt.show()
    _display_inline_colab(png_path)
    plt.close(fig)


def _batched_rk4_erlang(T0, I0, R0, C0, p_dict, tau=2.5, k=2, T_end=360.0, dt=0.4, clear_thresh=1.0, tail_window=30.0):
    """
    High-speed batched RK4 integrator for the compactified 4D / Erlang-k CAR-T ODE.
    Automatically dispatches: PyTorch CUDA -> NumPy vectorized CPU -> Pure Python.
    Inputs T0, I0, R0, C0 and any entry in p_dict may be scalar floats or 1D/ND lists/arrays
    broadcastable to shape (B,). Returns terminal T_end_val, t_clear, and T_tail_max as flat/ND arrays.
    """
    tau_val = float(tau)
    k_val = int(k) if tau_val > 1.0e-9 else 0

    try:
        import numpy as np
        try:
            import torch
            has_torch_cuda = torch.cuda.is_available()
        except Exception:
            has_torch_cuda = False

        # Determine broadcast shape via NumPy
        T_arr = np.asarray(T0, dtype=np.float64)
        I_arr = np.asarray(I0, dtype=np.float64)
        R_arr = np.asarray(R0, dtype=np.float64)
        C_arr = np.asarray(C0, dtype=np.float64)
        b_list = [T_arr, I_arr, R_arr, C_arr]
        p_keys = [
            "mu_t", "K", "s", "l", "eps", "delta_I", "mu_i", "alpha_i", "d_i",
            "mu_r", "alpha_r", "d_r", "beta", "delta_C", "rho", "omega", "d_c",
            "theta", "K_R", "theta_I", "d_a",
        ]
        p_np = {kp: np.asarray(p_dict[kp], dtype=np.float64) for kp in p_keys}
        b_list.extend(p_np.values())
        shape = np.broadcast_shapes(*(a.shape for a in b_list))
        if shape == ():
            shape = (1,)

        if has_torch_cuda:
            import torch
            dev = torch.device("cuda")
            T = torch.as_tensor(np.broadcast_to(T_arr, shape).copy(), dtype=torch.float64, device=dev)
            I = torch.as_tensor(np.broadcast_to(I_arr, shape).copy(), dtype=torch.float64, device=dev)
            R = torch.as_tensor(np.broadcast_to(R_arr, shape).copy(), dtype=torch.float64, device=dev)
            C = torch.as_tensor(np.broadcast_to(C_arr, shape).copy(), dtype=torch.float64, device=dev)
            A = [torch.zeros(shape, dtype=torch.float64, device=dev) for _ in range(k_val)]
            P = {kp: torch.as_tensor(np.broadcast_to(v, shape).copy(), dtype=torch.float64, device=dev) for kp, v in p_np.items()}
            t_clr = torch.full(shape, T_end, dtype=torch.float64, device=dev)
            T_tail = torch.zeros(shape, dtype=torch.float64, device=dev)
            done = torch.zeros(shape, dtype=torch.bool, device=dev)
            r_tau = (float(k_val) / tau_val) if k_val > 0 else 0.0
            n_steps = int(round(T_end / dt))
            tail_start = max(0, n_steps - int(round(tail_window / dt)))

            def rhs_t(Tv, Iv, Rv, Av, Cv):
                Tc = torch.clamp(Tv, min=0.0)
                Ic = torch.clamp(Iv, min=0.0)
                Rc = torch.clamp(Rv, min=0.0)
                Cc = torch.clamp(Cv, min=0.0)
                lp = P["l"]
                eps = P["eps"]
                Tl = Tc ** lp
                Il = Ic ** lp
                Rl = Rc ** lp
                Cl = Cc ** lp
                pI = P["delta_I"] * Il / (P["s"] * Tl + Il + eps)
                pC = P["delta_C"] * Cl / (P["s"] * Tl + Cl + eps)
                pIT2 = (P["delta_I"] * Il / (Tl + Il + eps)) ** 2
                pRT2 = (P["delta_C"] * Rl / (Tl + Rl + eps)) ** 2
                dT = P["mu_t"] * Tc * (1.0 - (Tc + Ic + Rc) / P["K"]) - (pI + pC) * Tc
                dI = P["mu_i"] * (pIT2 / (pIT2 + P["alpha_i"])) * Ic - P["theta_I"] * Ic * Ic + P["beta"] * Rc * Ic - P["rho"] * Cc * Ic - P["d_i"] * Ic
                dR = P["mu_r"] * (pRT2 / (pRT2 + P["alpha_r"])) * Rc - (P["mu_r"] / P["K_R"]) * Rc * Rc - P["beta"] * Ic * Rc - P["rho"] * Cc * Rc - P["d_r"] * Rc
                stim = P["rho"] * (Ic + Rc) * Cc
                if k_val == 0:
                    dA = []
                    influx = stim
                else:
                    dA = [stim - (r_tau + P["d_a"]) * torch.clamp(Av[0], min=0.0)]
                    for j in range(1, k_val):
                        dA.append(r_tau * torch.clamp(Av[j - 1], min=0.0) - (r_tau + P["d_a"]) * torch.clamp(Av[j], min=0.0))
                    influx = r_tau * torch.clamp(Av[-1], min=0.0)
                dC = influx - P["omega"] * Tc * Cc - P["d_c"] * Cc - P["theta"] * Cc * Cc
                return dT, dI, dR, dA, dC

            for si in range(n_steps):
                k1 = rhs_t(T, I, R, A, C)
                k2 = rhs_t(T + 0.5*dt*k1[0], I + 0.5*dt*k1[1], R + 0.5*dt*k1[2], [A[j] + 0.5*dt*k1[3][j] for j in range(k_val)], C + 0.5*dt*k1[4])
                k3 = rhs_t(T + 0.5*dt*k2[0], I + 0.5*dt*k2[1], R + 0.5*dt*k2[2], [A[j] + 0.5*dt*k2[3][j] for j in range(k_val)], C + 0.5*dt*k2[4])
                k4 = rhs_t(T + dt*k3[0], I + dt*k3[1], R + dt*k3[2], [A[j] + dt*k3[3][j] for j in range(k_val)], C + dt*k3[4])
                T = torch.clamp(T + (dt / 6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0]), min=0.0)
                I = torch.clamp(I + (dt / 6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1]), min=0.0)
                R = torch.clamp(R + (dt / 6.0) * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2]), min=0.0)
                for j in range(k_val):
                    A[j] = torch.clamp(A[j] + (dt / 6.0) * (k1[3][j] + 2*k2[3][j] + 2*k3[3][j] + k4[3][j]), min=0.0)
                C = torch.clamp(C + (dt / 6.0) * (k1[4] + 2*k2[4] + 2*k3[4] + k4[4]), min=0.0)
                nc = (~done) & (T <= clear_thresh)
                t_clr = torch.where(nc, torch.full_like(t_clr, (si + 1) * dt), t_clr)
                done = done | nc
                if si >= tail_start:
                    T_tail = torch.maximum(T_tail, T)
            return T.cpu().numpy(), t_clr.cpu().numpy(), T_tail.cpu().numpy()

        # Vectorized NumPy CPU backend
        T = np.broadcast_to(T_arr, shape).copy()
        I = np.broadcast_to(I_arr, shape).copy()
        R = np.broadcast_to(R_arr, shape).copy()
        C = np.broadcast_to(C_arr, shape).copy()
        A = [np.zeros(shape, dtype=np.float64) for _ in range(k_val)]
        P = {kp: np.broadcast_to(v, shape) for kp, v in p_np.items()}
        t_clr = np.full(shape, T_end, dtype=np.float64)
        T_tail = np.zeros(shape, dtype=np.float64)
        done = np.zeros(shape, dtype=bool)
        r_tau = (float(k_val) / tau_val) if k_val > 0 else 0.0
        n_steps = int(round(T_end / dt))
        tail_start = max(0, n_steps - int(round(tail_window / dt)))

        def rhs_np(Tv, Iv, Rv, Av, Cv):
            Tc = np.maximum(Tv, 0.0)
            Ic = np.maximum(Iv, 0.0)
            Rc = np.maximum(Rv, 0.0)
            Cc = np.maximum(Cv, 0.0)
            lp = P["l"]
            eps = P["eps"]
            Tl = Tc ** lp
            Il = Ic ** lp
            Rl = Rc ** lp
            Cl = Cc ** lp
            pI = P["delta_I"] * Il / (P["s"] * Tl + Il + eps)
            pC = P["delta_C"] * Cl / (P["s"] * Tl + Cl + eps)
            pIT2 = (P["delta_I"] * Il / (Tl + Il + eps)) ** 2
            pRT2 = (P["delta_C"] * Rl / (Tl + Rl + eps)) ** 2
            dT = P["mu_t"] * Tc * (1.0 - (Tc + Ic + Rc) / P["K"]) - (pI + pC) * Tc
            dI = P["mu_i"] * (pIT2 / (pIT2 + P["alpha_i"])) * Ic - P["theta_I"] * Ic * Ic + P["beta"] * Rc * Ic - P["rho"] * Cc * Ic - P["d_i"] * Ic
            dR = P["mu_r"] * (pRT2 / (pRT2 + P["alpha_r"])) * Rc - (P["mu_r"] / P["K_R"]) * Rc * Rc - P["beta"] * Ic * Rc - P["rho"] * Cc * Rc - P["d_r"] * Rc
            stim = P["rho"] * (Ic + Rc) * Cc
            if k_val == 0:
                dA = []
                influx = stim
            else:
                dA = [stim - (r_tau + P["d_a"]) * np.maximum(Av[0], 0.0)]
                for j in range(1, k_val):
                    dA.append(r_tau * np.maximum(Av[j - 1], 0.0) - (r_tau + P["d_a"]) * np.maximum(Av[j], 0.0))
                influx = r_tau * np.maximum(Av[-1], 0.0)
            dC = influx - P["omega"] * Tc * Cc - P["d_c"] * Cc - P["theta"] * Cc * Cc
            return dT, dI, dR, dA, dC

        for si in range(n_steps):
            k1 = rhs_np(T, I, R, A, C)
            k2 = rhs_np(T + 0.5*dt*k1[0], I + 0.5*dt*k1[1], R + 0.5*dt*k1[2], [A[j] + 0.5*dt*k1[3][j] for j in range(k_val)], C + 0.5*dt*k1[4])
            k3 = rhs_np(T + 0.5*dt*k2[0], I + 0.5*dt*k2[1], R + 0.5*dt*k2[2], [A[j] + 0.5*dt*k2[3][j] for j in range(k_val)], C + 0.5*dt*k2[4])
            k4 = rhs_np(T + dt*k3[0], I + dt*k3[1], R + dt*k3[2], [A[j] + dt*k3[3][j] for j in range(k_val)], C + dt*k3[4])
            T = np.maximum(T + (dt / 6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0]), 0.0)
            I = np.maximum(I + (dt / 6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1]), 0.0)
            R = np.maximum(R + (dt / 6.0) * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2]), 0.0)
            for j in range(k_val):
                A[j] = np.maximum(A[j] + (dt / 6.0) * (k1[3][j] + 2*k2[3][j] + 2*k3[3][j] + k4[3][j]), 0.0)
            C = np.maximum(C + (dt / 6.0) * (k1[4] + 2*k2[4] + 2*k3[4] + k4[4]), 0.0)
            nc = (~done) & (T <= clear_thresh)
            if np.any(nc):
                t_clr[nc] = (si + 1) * dt
                done |= nc
            if si >= tail_start:
                T_tail = np.maximum(T_tail, T)
        return T, t_clr, T_tail

    except ImportError:
        # Pure-Python scalar/list fallback
        n_b = len(T0) if isinstance(T0, (list, tuple)) else 1
        out_T, out_tc, out_tail = [], [], []
        n_steps = int(round(T_end / dt))
        tail_start = max(0, n_steps - int(round(tail_window / dt)))
        for idx in range(n_b):
            ps = {kp: (v[idx] if isinstance(v, (list, tuple)) else v) for kp, v in p_dict.items()}
            z = [
                float(T0[idx] if isinstance(T0, (list, tuple)) else T0),
                float(I0[idx] if isinstance(I0, (list, tuple)) else I0),
                float(R0[idx] if isinstance(R0, (list, tuple)) else R0),
            ] + ([0.0] * k_val) + [float(C0[idx] if isinstance(C0, (list, tuple)) else C0)]
            tc_v, t_mx = T_end, 0.0
            for si in range(n_steps):
                z = rk4_step(lambda tv, st: rhs_erlang(tv, st, ps, tau=tau_val, k=max(1, k_val) if k_val > 0 else 2) if k_val > 0 else rhs_4d(tv, st, ps), z, dt)
                if z[0] <= clear_thresh and tc_v == T_end:
                    tc_v = (si + 1) * dt
                if si >= tail_start and z[0] > t_mx:
                    t_mx = z[0]
            out_T.append(z[0])
            out_tc.append(tc_v)
            out_tail.append(t_mx)
        return out_T, out_tc, out_tail


def _jacobian_fd_4d(x, p, h=1.0e-6):
    """Central finite-difference 4x4 Jacobian DF(x) of the autonomous 4D system."""
    J = [[0.0] * 4 for _ in range(4)]
    for j in range(4):
        xp = list(x)
        xm = list(x)
        # Forward/central safe step respecting non-negative orthant at boundaries
        if x[j] >= h:
            xp[j] += h
            xm[j] -= h
            fp = rhs_4d(0.0, xp, p)
            fm = rhs_4d(0.0, xm, p)
            for i in range(4):
                J[i][j] = (fp[i] - fm[i]) / (2.0 * h)
        else:
            xp[j] += h
            fp = rhs_4d(0.0, xp, p)
            f0 = rhs_4d(0.0, x, p)
            for i in range(4):
                J[i][j] = (fp[i] - f0[i]) / h
    return J


def _jacobian_analytical_4d(x, p):
    """Closed-form analytical 4x4 Jacobian DF(x) of Eq. (2.1)/(2.2) at tau = 0."""
    T = max(0.0, float(x[0]))
    I = max(0.0, float(x[1]))
    R = max(0.0, float(x[2]))
    C = max(0.0, float(x[3]))
    l, s, eps = p["l"], p["s"], p["eps"]
    K, K_R = p["K"], p["K_R"]
    inv_KR = 0.0 if math.isinf(K_R) else (p["mu_r"] / K_R)

    Tl = T ** l if T > 0.0 else 0.0
    Il = I ** l if I > 0.0 else 0.0
    Rl = R ** l if R > 0.0 else 0.0
    Cl = C ** l if C > 0.0 else 0.0
    dTl = l * (T ** (l - 1.0)) if T > 1e-14 else 0.0
    dIl = l * (I ** (l - 1.0)) if I > 1e-14 else 0.0
    dRl = l * (R ** (l - 1.0)) if R > 1e-14 else 0.0
    dCl = l * (C ** (l - 1.0)) if C > 1e-14 else 0.0

    den_I = s * Tl + Il + eps
    pI = p["delta_I"] * Il / den_I
    dpI_dT = -p["delta_I"] * Il * s * dTl / (den_I ** 2)
    dpI_dI = p["delta_I"] * (s * Tl + eps) * dIl / (den_I ** 2)

    den_C = s * Tl + Cl + eps
    pC = p["delta_C"] * Cl / den_C
    dpC_dT = -p["delta_C"] * Cl * s * dTl / (den_C ** 2)
    dpC_dC = p["delta_C"] * (s * Tl + eps) * dCl / (den_C ** 2)

    den_IT2 = Tl + Il + eps
    gIT = p["delta_I"] * Il / den_IT2
    dgIT_dT = -p["delta_I"] * Il * dTl / (den_IT2 ** 2)
    dgIT_dI = p["delta_I"] * (Tl + eps) * dIl / (den_IT2 ** 2)
    hI_den = gIT ** 2 + p["alpha_i"]
    hI = (gIT ** 2) / hI_den
    dhI_dT = (2.0 * p["alpha_i"] * gIT / (hI_den ** 2)) * dgIT_dT
    dhI_dI = (2.0 * p["alpha_i"] * gIT / (hI_den ** 2)) * dgIT_dI

    den_RT2 = Tl + Rl + eps
    gRT = p["delta_C"] * Rl / den_RT2
    dgRT_dT = -p["delta_C"] * Rl * dTl / (den_RT2 ** 2)
    dgRT_dR = p["delta_C"] * (Tl + eps) * dRl / (den_RT2 ** 2)
    hR_den = gRT ** 2 + p["alpha_r"]
    hR = (gRT ** 2) / hR_den
    dhR_dT = (2.0 * p["alpha_r"] * gRT / (hR_den ** 2)) * dgRT_dT
    dhR_dR = (2.0 * p["alpha_r"] * gRT / (hR_den ** 2)) * dgRT_dR

    return [
        [
            p["mu_t"] * (1.0 - (2.0 * T + I + R) / K) - (pI + pC) - T * (dpI_dT + dpC_dT),
            -p["mu_t"] * T / K - T * dpI_dI,
            -p["mu_t"] * T / K,
            -T * dpC_dC,
        ],
        [
            p["mu_i"] * I * dhI_dT,
            p["mu_i"] * (hI + I * dhI_dI) - 2.0 * p["theta_I"] * I + p["beta"] * R - p["rho"] * C - p["d_i"],
            p["beta"] * I,
            -p["rho"] * I,
        ],
        [
            p["mu_r"] * R * dhR_dT,
            -p["beta"] * R,
            p["mu_r"] * (hR + R * dhR_dR) - 2.0 * inv_KR * R - p["beta"] * I - p["rho"] * C - p["d_r"],
            -p["rho"] * R,
        ],
        [
            -p["omega"] * C,
            p["rho"] * C,
            p["rho"] * C,
            p["rho"] * (I + R) - p["omega"] * T - p["d_c"] - 2.0 * p["theta"] * C,
        ],
    ]


def _newton_refine_4d(x_init, p, max_iter=12):
    """Damped Newton-Raphson solver returning refined equilibrium and ||F||_inf residual history."""
    x = [max(0.0, float(v)) for v in x_init]
    hist = []
    for _ in range(max_iter):
        f = rhs_4d(0.0, x, p)
        res = max(abs(fi) for fi in f)
        hist.append(res)
        if res < 1.0e-14:
            break
        J = _jacobian_analytical_4d(x, p)
        try:
            dx = _solve_linear_real(J, [-fi for fi in f])
        except Exception:
            break
        # Backtracking to stay in positive orthant
        alpha = 1.0
        for _ in range(8):
            cand = [x[i] + alpha * dx[i] for i in range(4)]
            if all(v >= 0.0 for v in cand):
                f_cand = rhs_4d(0.0, cand, p)
                if max(abs(fi) for fi in f_cand) <= 1.5 * res + 1e-14:
                    x = cand
                    break
            alpha *= 0.5
        else:
            x = [max(0.0, x[i] + alpha * dx[i]) for i in range(4)]
    hist.append(max(abs(fi) for fi in rhs_4d(0.0, x, p)))
    return x, hist


def _find_post_fold_equilibria_MI(K_R=13000.0, p=P_NOM_JMB):
    """Finds both post-fold equilibria (E_sad^MI and E_coex^MI) on M_I = {I = 0} for K_R < K_R^fold."""
    _, T_peak, _, _ = max_g_on_MI(K_R, p)
    # Bracket saddle below T_peak and stable coexistence above T_peak
    def bisect_root(lo, hi, inc=True):
        flo = g_of_T(lo, K_R, p)[0]
        fhi = g_of_T(hi, K_R, p)[0]
        if flo * fhi > 0.0:
            return None
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            fm = g_of_T(mid, K_R, p)[0]
            if (fm < 0.0) == inc:
                lo = mid
            else:
                hi = mid
        Tr = 0.5 * (lo + hi)
        Rr, Cr = solve_RC_given_T(Tr, K_R, p)
        return [Tr, 0.0, Rr, Cr]

    e_sad = bisect_root(1200.0, T_peak, inc=True)
    e_coex = bisect_root(T_peak, 5200.0, inc=False)
    return e_sad, e_coex


def _render_fig1_equilibrium_computation(p):
    """Dedicated Figure 1 (2x2): Model Computation & Verification at Equilibrium."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), dpi=200)
    eqs_nom = compute_six_macroscopic_equilibria(p)
    p_pf = dict(p)
    p_pf["K_R"] = 13000.0
    e_sad_pf, e_coex_pf = _find_post_fold_equilibria_MI(13000.0, p_pf)
    # Uncompactified (K_R = inf) ghost point (||F||_2 = 5.92 cells/d)
    p_inf = dict(p)
    p_inf["K_R"] = math.inf
    _, T_gh, R_gh, C_gh = max_g_on_MI(math.inf, p_inf)
    x_ghost = [T_gh, 0.0, R_gh, C_gh]

    # (a) ODE Stationarity Invariance Verification over t in [0, 300] days
    ax = axes[0, 0]
    t_grid = [0.5 * i for i in range(601)]
    e_ir_ref, _ = _newton_refine_4d(eqs_nom["E_IR"], p, max_iter=12)
    e_cure_ref, _ = _newton_refine_4d(eqs_nom["E_cure"], p, max_iter=12)
    e_coex_ref, _ = _newton_refine_4d(e_coex_pf, p_pf, max_iter=12)
    e_sad_ref, _ = _newton_refine_4d(e_sad_pf, p_pf, max_iter=12)
    cases = [
        (r"$E_{\mathrm{esc}}^*=(5900, 0, 0, 0)$ (Nom.)", eqs_nom["E_esc"], p, 0.0, "#8c564b", "-", "o"),
        (r"$E_{IR}^*=(0, 8854, 9604, 0)$ (Nom.)", e_ir_ref, p, 0.0, "#17becf", "--", "s"),
        (r"$E_{\mathrm{cure}}^*$ ($\tau=2.5\;\mathrm{d}, k=2$)", e_cure_ref, p, 2.5, "#2ca02c", "-", "^"),
        (r"$E_{\mathrm{coex}}^{\mathcal{M}_I}$ ($K_R=13\mathrm{k}$ Sink)", e_coex_ref, p_pf, 0.0, "#1f77b4", "-.", "D"),
        (r"$E_{\mathrm{sad}}^{\mathcal{M}_I}$ ($K_R=13\mathrm{k}$ Saddle)", e_sad_ref, p_pf, 0.0, "#9467bd", ":", "*"),
        (r"Uncomp. Ghost ($K_R=\infty, \|\mathbf{F}\|_2=5.92$)", x_ghost, p_inf, 0.0, "#d62728", "-", None),
    ]
    for lbl, x0, ps_c, tv, col, ls, mk in cases:
        devs = [1.0e-15]
        if tv > 0.0:
            r_t = 2.0 / tv
            a_st = ps_c["rho"] * (x0[1] + x0[2]) * x0[3] / r_t
            z = [x0[0], x0[1], x0[2], a_st, a_st, x0[3]]
            z0 = list(z)
            for _ in range(600):
                z = rk4_step(lambda t_v, st: rhs_erlang(t_v, st, ps_c, tau=tv, k=2), z, 0.5)
                devs.append(max(1.0e-15, max(abs(z[m] - z0[m]) for m in range(6))))
        else:
            z = list(x0)
            for _ in range(600):
                z = rk4_step(lambda t_v, st: rhs_4d(t_v, st, ps_c), z, 0.5)
                devs.append(max(1.0e-15, max(abs(z[m] - x0[m]) for m in range(4))))
        ax.semilogy(t_grid, devs, label=lbl, color=col, linestyle=ls, linewidth=1.85,
                    marker=mk, markevery=90, markersize=4.8 if mk != "*" else 6.5)
    ax.axhline(1.0e-11, color="#555555", linestyle=":", linewidth=1.1, label=r"Stationarity Tolerance ($10^{-11}$)")
    ax.set_ylim(2.0e-16, 1.0e4)
    ax.set_xlabel(r"Integration Time $t$ [days]")
    ax.set_ylabel(r"State Drift $\|\mathbf{z}(t) - \mathbf{z}^*\|_\infty$ [cells]")
    ax.set_title(r"(a) Equilibrium Stationarity Test vs. Uncompactified Ghost Drift")
    ax.legend(fontsize=7.3, loc="center right")

    # (b) Newton-Raphson Quadratic Convergence & Analytical vs Central-FD Jacobian Audit
    ax = axes[0, 1]
    newton_cases = [
        (r"$E_{IR}^*$ ($1.12\mathbf{x}^*$)", [0.0, eqs_nom["E_IR"][1] * 1.12, eqs_nom["E_IR"][2] * 0.88, 0.0], p, "#17becf", "o-"),
        (r"$E_{\mathrm{cure}}^*$ ($1.15\mathbf{x}^*$)", [0.0, 0.0, eqs_nom["E_cure"][2] * 1.15, eqs_nom["E_cure"][3] * 0.85], p, "#2ca02c", "s-"),
        (r"$E_{\mathrm{coex}}^{\mathcal{M}_I}$ ($+180$ cells)", [e_coex_pf[0] + 180.0, 0.0, e_coex_pf[2] * 1.08, e_coex_pf[3] * 0.92], p_pf, "#1f77b4", "^-"),
        (r"$E_{\mathrm{sad}}^{\mathcal{M}_I}$ ($-140$ cells)", [e_sad_pf[0] - 140.0, 0.0, e_sad_pf[2] * 0.95, e_sad_pf[3] * 1.05], p_pf, "#9467bd", "D-"),
    ]
    for lbl, x_start, ps_c, col, fmt in newton_cases:
        _, res_hist = _newton_refine_4d(x_start, ps_c, max_iter=9)
        ax.semilogy(range(len(res_hist)), [max(1.0e-15, r) for r in res_hist], fmt, color=col, linewidth=1.9, markersize=5.0, label=lbl)
    # Audit analytical vs central-FD Jacobian on interior positive states (away from C^{1,0.291} boundary planes)
    max_jac_err = 0.0
    for x_int, ps_int in [([1200.0, 350.0, 420.0, 500.0], p), ([2400.0, 180.0, 410.0, 485.0], p_pf)]:
        Ja = _jacobian_analytical_4d(x_int, ps_int)
        Jfd = _jacobian_fd_4d(x_int, ps_int, h=1.0e-6)
        max_jac_err = max(max_jac_err, max(abs(Ja[i][j] - Jfd[i][j]) for i in range(4) for j in range(4)))
    gh_res_nom = max(abs(v) for v in rhs_4d(0.0, [max_g_on_MI(25000.0, p)[1], 0.0, *solve_RC_given_T(max_g_on_MI(25000.0, p)[1], 25000.0, p)], p))
    gh_res_inf = max(abs(v) for v in rhs_4d(0.0, x_ghost, p_inf))
    ax.axhline(gh_res_inf, color="#d62728", linestyle="--", linewidth=1.7, label=rf"Uncomp. Ghost Floor ({gh_res_inf:.2f} cells/d)")
    ax.axhline(gh_res_nom, color="#ff7f0e", linestyle="-.", linewidth=1.7, label=rf"Nom. Ghost Floor ({gh_res_nom:.2f} cells/d)")
    ax.text(0.40, 0.14, rf"Interior $\max\|DF_{{\mathrm{{ana}}}} - DF_{{\mathrm{{FD}}}}\|_\infty = {max_jac_err:.1e}$",
            transform=ax.transAxes, fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd"))
    ax.set_ylim(2.0e-16, 1.0e3)
    ax.set_xlabel(r"Newton-Raphson Iteration $m$")
    ax.set_ylabel(r"Vector-Field Residual $\|\mathbf{F}(\mathbf{x}^{(m)})\|_\infty$ [cells/d]")
    ax.set_title(r"(b) Newton-Raphson Quadratic Root Refinement vs. Ghost Residual Floor")
    ax.legend(fontsize=7.3, loc="upper right")

    # (c) Complex-Plane Jacobian Spectrum spec(DF(x^*))
    ax = axes[1, 0]
    ax.axvspan(-0.55, 0.0, color="#d4edda", alpha=0.35, label=r"Hurwitz Sink Half-Plane ($\mathrm{Re}\,\lambda < 0$)")
    ax.axvspan(0.0, 0.25, color="#f8d7da", alpha=0.35, label=r"Unstable Manifold ($\mathrm{Re}\,\lambda > 0$)")
    ax.axvline(0.0, color="black", linewidth=1.1)
    ax.axhline(0.0, color="#888888", linewidth=0.7, linestyle=":")
    spec_cases = [
        (r"$E_{\mathrm{cure}}^*$ (Sink, $K_R=25\mathrm{k}$)", eqs_nom["E_cure"], p, "#2ca02c", "o", 70),
        (r"$E_{\mathrm{coex}}^{\mathcal{M}_I}$ (Sink, $K_R=13\mathrm{k}$)", e_coex_pf, p_pf, "#1f77b4", "^", 75),
        (r"$E_{\mathrm{sad}}^{\mathcal{M}_I}$ (Index-1 Saddle)", e_sad_pf, p_pf, "#d62728", "*", 130),
        (r"$E_{\mathrm{TR}}^*$ (Untreated Saddle)", eqs_nom["E_TR"], p, "#ff7f0e", "s", 60),
        (r"$E_{\mathrm{esc}}^*$ (Immune-Free Escape)", eqs_nom["E_esc"], p, "#8c564b", "X", 70),
        (r"$E_{IR}^*$ ($\mathcal{M}_0$ Sink / CAR Invad.)", eqs_nom["E_IR"], p, "#17becf", "P", 75),
    ]
    lam_c_ir = 0.0
    for lbl, x_eq, ps_c, col, mk, sz in spec_cases:
        J = np.asarray(_jacobian_analytical_4d(x_eq, ps_c), dtype=np.float64)
        eigs = np.linalg.eigvals(J)
        if "IR" in lbl:
            lam_c_ir = float(np.max(eigs.real))
        # Plot those within core window [-0.55, 0.25] directly
        e_in = [ev for ev in eigs if -0.55 <= ev.real <= 0.25]
        if e_in:
            ax.scatter([ev.real for ev in e_in], [ev.imag for ev in e_in], color=col, marker=mk, s=sz, zorder=6, label=lbl, edgecolors="white", linewidths=0.5)
        else:
            ax.scatter([], [], color=col, marker=mk, s=sz, label=lbl)
    # Annotate saddle unstable mode of E_sad^MI and off-scale unstable CAR mode of E_IR^*
    ax.annotate(r"$\lambda_u(E_{\mathrm{sad}}^{\mathcal{M}_I})=+0.00994\,\mathrm{d}^{-1}$",
                xy=(0.00994, 0.0), xytext=(0.04, 0.095),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2), fontsize=8.0, color="#a71d2a")
    ax.annotate(rf"$\lambda_C(E_{{IR}}^*)=+{lam_c_ir:.2f}\,\mathrm{{d}}^{{-1}}$ (off-scale $\to$)",
                xy=(0.242, 0.0), xytext=(0.03, -0.11),
                arrowprops=dict(arrowstyle="->", color="#0c7b93", lw=1.3), fontsize=8.0, color="#0c7b93")
    ax.set_xlim(-0.55, 0.25)
    ax.set_ylim(-0.22, 0.22)
    ax.set_xlabel(r"Real Part $\mathrm{Re}(\lambda)$ [$\mathrm{d}^{-1}$]")
    ax.set_ylabel(r"Imaginary Part $\mathrm{Im}(\lambda)$ [$\mathrm{d}^{-1}$]")
    ax.set_title(r"(c) Jacobian Eigenvalue Spectrum $\mathrm{spec}(DF(\mathbf{x}^*))$")
    ax.legend(fontsize=7.0, loc="upper left", ncol=1)

    # (d) Equilibrium Bifurcation Continuation T^*(K_R) across Support Fold
    ax = axes[1, 1]
    kr_fold, T_fold, _, _ = find_KR_fold(p)
    kr_lo = np.linspace(10000.0, kr_fold - 15.0, 90)
    T_sad_br, T_coex_br, kr_pf = [], [], []
    for kv in kr_lo:
        pk = dict(p)
        pk["K_R"] = float(kv)
        es, ec = _find_post_fold_equilibria_MI(float(kv), pk)
        if es is not None and ec is not None:
            kr_pf.append(float(kv))
            T_sad_br.append(es[0])
            T_coex_br.append(ec[0])
    kr_all = np.linspace(10000.0, 30000.0, 80)
    T_tr_br = []
    for kv in kr_all:
        pk = dict(p)
        pk["K_R"] = float(kv)
        T_tr_br.append(compute_six_macroscopic_equilibria(pk)["E_TR"][0])

    ax.plot(kr_all, [5900.0] * len(kr_all), "--", color="#8c564b", linewidth=1.8, label=r"$E_{\mathrm{esc}}^* = 5{,}900$ (Escape Boundary)")
    ax.plot(kr_all, T_tr_br, ":", color="#ff7f0e", linewidth=1.8, label=r"$E_{TR}^*(K_R)$ ($\{C=0\}$ Saddle Branch)")
    ax.plot(kr_all, [0.0] * len(kr_all), "-", color="#2ca02c", linewidth=2.4, label=r"$E_{\mathrm{cure}}^*$ ($T^*=0$, Globally Attracting for $K_R > K_R^{\mathrm{fold}}$)")
    ax.plot(kr_pf + [kr_fold], T_coex_br + [T_fold], "-", color="#1f77b4", linewidth=2.4, label=r"Post-Fold Sink $E_{\mathrm{coex}}^{\mathcal{M}_I}(K_R)$")
    ax.plot(kr_pf + [kr_fold], T_sad_br + [T_fold], "--", color="#d62728", linewidth=2.2, label=r"Separatrix Saddle $E_{\mathrm{sad}}^{\mathcal{M}_I}(K_R)$")
    ax.scatter([kr_fold], [T_fold], color="#d62728", s=110, marker="D", zorder=7, label=rf"Support Fold $(K_R^{{\mathrm{{fold}}}}={kr_fold:,.1f}, T^*={T_fold:.1f})$")
    ax.axvline(25000.0, color="#1f77b4", linestyle=":", linewidth=1.3)
    ax.text(25300.0, 950.0, r"Nominal $K_R=25\mathrm{k}$" + "\n(Ghost Corridor)", fontsize=8.0, color="#1f77b4")
    ax.axvspan(10000.0, kr_fold, color="#fff3cd", alpha=0.35)
    ax.text(10400.0, 1450.0, "Post-Fold\nBistable Basin", fontsize=8.0, color="#856404")
    ax.set_xlim(10000.0, 30000.0)
    ax.set_ylim(-250.0, 6250.0)
    ax.set_xlabel(r"Stromal Support Capacity $K_R$ [cells/RVE]")
    ax.set_ylabel(r"Equilibrium Tumour Burden $T^*$ [cells/RVE]")
    ax.set_title(r"(d) Equilibrium Bifurcation Continuation $T^*(K_R)$ Across Support Fold")
    ax.legend(fontsize=7.0, loc="center right")

    fig.suptitle(r"Paper 1 — Dedicated Equilibrium Computation, Jacobian Verification & Support-Fold Continuation", fontsize=13.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    _save_and_show_atlas(fig, "jmb_fig1_equilibrium_computation.png", "jmb_fig1_equilibrium_computation.pdf")


def _render_fig2a_1d_parameter_perturbation(p):
    """Dedicated Figure 2A (4x4): One-at-a-Time 1D Perturbation Sweeps across all 16 Core Parameters."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(4, 4, figsize=(16.5, 13.0), dpi=195)
    axes_flat = axes.ravel()

    # Bistable post-fold baseline with endogenous lymphocyte seed I_0=500 so endogenous pathways activate dynamically
    p_base = dict(p)
    p_base["K_R"] = 13500.0
    n_pts = 33
    I0_val, R0_val, C0_val = 500.0, 300.0, 600.0

    sweep_specs = [
        ("mu_t", 0.08, 0.22, r"$\mu_t$", r"$\mu_t$ [$\mathrm{d}^{-1}$]"),
        ("mu_i", 0.002, 0.35, r"$\mu_i$", r"$\mu_i$ [$\mathrm{d}^{-1}$]"),
        ("mu_r", 0.16, 0.50, r"$\mu_r$", r"$\mu_r$ [$\mathrm{d}^{-1}$]"),
        ("K", 3600.0, 6400.0, r"$K$", r"$K$ [cells]"),
        ("K_R", 9000.0, 27000.0, r"$K_R$", r"$K_R$ [cells]"),
        ("d_i", 0.002, 0.08, r"$d_i$", r"$d_i$ [$\mathrm{d}^{-1}$]"),
        ("d_r", 0.005, 0.06, r"$d_r$", r"$d_r$ [$\mathrm{d}^{-1}$]"),
        ("d_c", 0.010, 0.070, r"$d_c$", r"$d_c$ [$\mathrm{d}^{-1}$]"),
        ("omega", 0.0, 8.0e-5, r"$\omega$", r"$\omega$ [$\mathrm{cell}^{-1}\mathrm{d}^{-1}$]"),
        ("theta", 1.2e-4, 5.5e-4, r"$\theta$", r"$\theta$ [$\mathrm{cell}^{-1}\mathrm{d}^{-1}$]"),
        ("delta_I", 0.05, 1.20, r"$\delta_I$", r"$\delta_I$ [$\mathrm{d}^{-1}$]"),
        ("delta_C", 0.15, 0.45, r"$\delta_C$", r"$\delta_C$ [$\mathrm{d}^{-1}$]"),
        ("beta", 0.0, 5.0e-4, r"$\beta$", r"$\beta$ [$\mathrm{cell}^{-1}\mathrm{d}^{-1}$]"),
        ("rho", 2.5e-4, 1.0e-3, r"$\rho$", r"$\rho$ [$\mathrm{cell}^{-1}\mathrm{d}^{-1}$]"),
        ("s", 0.15, 0.50, r"$s$", r"$s$ [-]"),
        ("l", 0.85, 1.65, r"$l$", r"$l$ [-]"),
    ]

    for idx, (pname, lo_v, hi_v, sym_ttl, xlab) in enumerate(sweep_specs):
        ax = axes_flat[idx]
        grid = np.linspace(lo_v, hi_v, n_pts)
        ps_batch = {kp: np.full(2 * n_pts, vp, dtype=np.float64) for kp, vp in p_base.items()}
        ps_batch[pname] = np.concatenate([grid, grid])
        T0_vec = np.concatenate([np.full(n_pts, 1200.0), np.full(n_pts, 3600.0)])
        T_end_vals, _, _ = _batched_rk4_erlang(T0_vec, I0_val, R0_val, C0_val, ps_batch, tau=2.5, k=2, T_end=450.0, dt=0.35)
        T_low = T_end_vals[:n_pts]
        T_high = T_end_vals[n_pts:]

        ax.plot(grid, T_high, color="#d62728", linewidth=1.9, label="High Start ($T_0=3600$)" if idx == 0 else None)
        ax.plot(grid, T_low, "--", color="#1f77b4", linewidth=1.9, label="Low Start ($T_0=1200$)" if idx == 0 else None)
        ax.fill_between(grid, T_low, T_high, where=(np.abs(T_high - T_low) > 200.0), color="#f1c40f", alpha=0.25, label="Bistable Split" if idx == 0 else None)
        ax.axvline(p_base[pname], color="#444444", linestyle=":", linewidth=1.3, label="Bistable Base" if idx == 0 else None)
        if pname == "K_R":
            ax.axvline(p["K_R"], color="#2ca02c", linestyle="-.", linewidth=1.2)
        ax.set_ylim(-250.0, 6500.0)
        ax.set_title(rf"Sweep: {sym_ttl}", fontsize=10.0, fontweight="bold")
        ax.set_xlabel(xlab, fontsize=8.5)
        if idx % 4 == 0:
            ax.set_ylabel(r"Terminal $T(450\,\mathrm{d})$", fontsize=8.5)
        ax.tick_params(labelsize=7.6)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=4, fontsize=9.2, frameon=True)
    fig.suptitle(r"Paper 1 — 1D Single-Parameter Perturbation Thresholds ($4\times 4$ All 16 Core Parameters; $K_R^{\mathrm{base}}=13{,}500, C_0=600$)", fontsize=13.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    _save_and_show_atlas(fig, "jmb_fig2a_1d_parameter_perturbation.png", "jmb_fig2a_1d_parameter_perturbation.pdf")


def _render_fig2b_pairwise_combinatorial(p):
    """Dedicated Figure 2B (28-Graph Upper-Triangular Matrix): 2D Pairwise Perturbation Regime Atlas."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import numpy as np

    p_base = dict(p)
    p_base["K_R"] = 13500.0
    specs_8 = [
        ("mu_t", 0.11, 0.19, r"$\mu_t$"),
        ("mu_r", 0.22, 0.44, r"$\mu_r$"),
        ("K_R", 10000.0, 22000.0, r"$K_R$"),
        ("delta_C", 0.18, 0.38, r"$\delta_C$"),
        ("rho", 3.5e-4, 8.5e-4, r"$\rho$"),
        ("theta", 1.8e-4, 4.5e-4, r"$\theta$"),
        ("s", 0.20, 0.42, r"$s$"),
        ("l", 1.00, 1.55, r"$l$"),
    ]
    n_p = len(specs_8)
    m_grid = 20

    # Concatenate all 28 (M x M x 2) batches into ONE vector GPU/NumPy call for blazing speed!
    pairs = [(i, j) for i in range(n_p) for j in range(i + 1, n_p)]
    n_pairs = len(pairs)
    cells_per_pair = m_grid * m_grid
    total_pts = n_pairs * cells_per_pair

    ps_keys = [
        "mu_t", "K", "s", "l", "eps", "delta_I", "mu_i", "alpha_i", "d_i",
        "mu_r", "alpha_r", "d_r", "beta", "delta_C", "rho", "omega", "d_c",
        "theta", "K_R", "theta_I", "d_a",
    ]
    ps_all = {kp: np.full(2 * total_pts, p_base[kp], dtype=np.float64) for kp in ps_keys}
    grids_x, grids_y = [], []
    for p_idx, (i, j) in enumerate(pairs):
        ki, lo_i, hi_i, _ = specs_8[i]
        kj, lo_j, hi_j, _ = specs_8[j]
        gy = np.linspace(lo_i, hi_i, m_grid)
        gx = np.linspace(lo_j, hi_j, m_grid)
        GX, GY = np.meshgrid(gx, gy)  # shape (m_grid, m_grid): rows=i (y), cols=j (x)
        grids_x.append(gx)
        grids_y.append(gy)
        s0 = p_idx * cells_per_pair
        s1 = s0 + cells_per_pair
        ps_all[kj][s0:s1] = GX.ravel()
        ps_all[ki][s0:s1] = GY.ravel()
        ps_all[kj][total_pts + s0:total_pts + s1] = GX.ravel()
        ps_all[ki][total_pts + s0:total_pts + s1] = GY.ravel()

    T0_all = np.concatenate([np.full(total_pts, 1200.0), np.full(total_pts, 3600.0)])
    _, _, T_tail_all = _batched_rk4_erlang(T0_all, 0.0, 300.0, 600.0, ps_all, tau=2.5, k=2, T_end=380.0, dt=0.45, tail_window=35.0)
    T_low_all = T_tail_all[:total_pts].reshape(n_pairs, m_grid, m_grid)
    T_high_all = T_tail_all[total_pts:].reshape(n_pairs, m_grid, m_grid)

    fig, axes = plt.subplots(n_p - 1, n_p - 1, figsize=(16.8, 14.4), dpi=195)
    cmap_3 = ListedColormap(["#2ca02c", "#f1c40f", "#e67e22"])

    for r in range(n_p - 1):
        for c in range(n_p - 1):
            ax = axes[r, c]
            if c < r:
                ax.axis("off")
                continue
            j = c + 1
            p_idx = pairs.index((r, j))
            cure_lo = T_low_all[p_idx] < 100.0
            cure_hi = T_high_all[p_idx] < 100.0
            # 0: Guaranteed Cure, 1: Bistable/Separatrix, 2: Guaranteed Persistence
            reg = np.full((m_grid, m_grid), 2, dtype=np.int32)
            reg[cure_lo & ~cure_hi] = 1
            reg[cure_lo & cure_hi] = 0
            gx, gy = grids_x[p_idx], grids_y[p_idx]
            ax.imshow(reg, origin="lower", aspect="auto", extent=[gx[0], gx[-1], gy[0], gy[-1]], cmap=cmap_3, vmin=0, vmax=2)
            ax.axvline(p_base[specs_8[j][0]], color="black", linestyle="--", linewidth=0.9)
            ax.axhline(p_base[specs_8[r][0]], color="black", linestyle="--", linewidth=0.9)
            ax.set_title(rf"{specs_8[r][3]} vs {specs_8[j][3]}", fontsize=8.4, pad=2.5)
            if c == r:
                ax.set_ylabel(specs_8[r][3], fontsize=8.8)
            else:
                ax.set_yticklabels([])
            if r == n_p - 2:
                ax.set_xlabel(specs_8[j][3], fontsize=8.8)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=6.5)

    # Put clean legend card in lower-left empty triangle
    leg_ax = fig.add_axes([0.06, 0.14, 0.34, 0.25])
    leg_ax.axis("off")
    handles = [
        Patch(facecolor="#2ca02c", edgecolor="black", label=r"Guaranteed Cure ($T_{\mathrm{low}}, T_{\mathrm{high}} \to 0$)"),
        Patch(facecolor="#f1c40f", edgecolor="black", label=r"Bistable / Separatrix ($T_0=1200$ clears, $T_0=3600$ persists)"),
        Patch(facecolor="#e67e22", edgecolor="black", label=r"Guaranteed Persistence / Escape ($T_{\mathrm{low}}, T_{\mathrm{high}} \geq 100$)"),
    ]
    leg_ax.legend(handles=handles, loc="upper left", fontsize=9.2, frameon=True, title=r"$\mathbf{28\text{-}Pair\;Regime\;Classification}$" + "\n" + r"($K_R^{\mathrm{base}}=13{,}500,\; C_0=600,\; R_0=300,\; \tau=2.5\,\mathrm{d}$)", title_fontsize=9.2)

    fig.suptitle(r"Paper 1 — 2D Pairwise Combinatorial Perturbation Atlas (28-Graph Upper-Triangular Matrix)", fontsize=13.2, fontweight="bold", y=0.988)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.935, bottom=0.06, wspace=0.14, hspace=0.22)
    _save_and_show_atlas(fig, "jmb_fig2b_pairwise_combinatorial_perturbation.png", "jmb_fig2b_pairwise_combinatorial_perturbation.pdf")


def _render_fig2c_local_state_perturbation(p):
    """Dedicated Figure 2C (1x3): Local State-Space Perturbations Around E_cure^*, E_TR^*/E_IR^*, and E_sad^{MI}."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.3), dpi=195)
    eqs = compute_six_macroscopic_equilibria(p)

    # (a) Local Perturbations around E_cure^* in (R, C): Sink (tau=2.5d) vs Hopf Cycle Gamma_tau (tau=6.5d)
    ax = axes[0]
    Rc, Cc = eqs["E_cure"][2], eqs["E_cure"][3]
    deltas_a = [(+160.0, +180.0), (-110.0, -140.0), (+140.0, -160.0)]
    for idx, (dR, dC) in enumerate(deltas_a):
        # Stable sink tau = 2.5
        r_t = 2.0 / 2.5
        a_s = p["rho"] * (Rc + dR) * (Cc + dC) / r_t
        z = [0.0, 0.0, Rc + dR, a_s, a_s, Cc + dC]
        tr_R, tr_C = [z[2]], [z[5]]
        for _ in range(int(120.0 / 0.1)):
            z = rk4_step(lambda tv, st: rhs_erlang(tv, st, p, tau=2.5, k=2), z, 0.1)
            tr_R.append(z[2])
            tr_C.append(z[5])
        ax.plot(tr_R, tr_C, color="#1f77b4", linewidth=1.35, alpha=0.88, label=r"Sink Perturbation ($\tau=2.5\,\mathrm{d} < \tau_{\mathrm{Hopf}}^-$)" if idx == 0 else None)
    # Supercritical Hopf cycle tau = 6.5d
    z_lc = [0.0, 0.0, Rc + 40.0, (6.5 / 2.0) * p["rho"] * Rc * Cc, (6.5 / 2.0) * p["rho"] * Rc * Cc, Cc + 40.0]
    tr_R_lc, tr_C_lc = [], []
    n_lc = int(500.0 / 0.08)
    for si in range(n_lc):
        z_lc = rk4_step(lambda tv, st: rhs_erlang(tv, st, p, tau=6.5, k=2), z_lc, 0.08)
        if si > int(0.65 * n_lc):
            tr_R_lc.append(z_lc[2])
            tr_C_lc.append(z_lc[5])
    ax.plot(tr_R_lc, tr_C_lc, color="#d62728", linewidth=2.1, label=r"Hopf Limit Cycle $\Gamma_\tau$ ($\tau=6.5\,\mathrm{d} > \tau_{\mathrm{Hopf}}^-$)")
    ax.scatter([Rc], [Cc], color="#2ca02c", s=85, marker="*", zorder=8, label=rf"$E_{{\mathrm{{cure}}}}^* = (0, 0, {Rc:.1f}, {Cc:.1f})$")
    ax.set_xlabel(r"Stromal Support $R(t)$ [cells/RVE]")
    ax.set_ylabel(r"Mature CAR-T $C(t)$ [cells/RVE]")
    ax.set_title(r"(a) Local Perturbations Around $E_{\mathrm{cure}}^*$: Sink vs. $\Gamma_\tau$")
    ax.legend(fontsize=7.3, loc="upper left")

    # (b) Perturbations Around Untreated Saddles E_TR^* & E_IR^* -> E_cure^* (delta C = 1)
    ax = axes[1]
    e_tr = eqs["E_TR"]
    e_ir = eqs["E_IR"]
    for T0, I0, R0, C0, col, ls, lbl in [
        (e_tr[0] - 80.0, 120.0, e_tr[2] + 40.0, 0.0, "#17becf", "-", r"$E_{TR}^* + (-80, +120, +40, 0) \to E_{IR}^*$"),
        (5150.0, 260.0, 45.0, 0.0, "#8c564b", "--", r"Below-Separatrix Perturbation $\to E_{\mathrm{esc}}^*$"),
        (45.0, e_ir[1], e_ir[2], 1.0, "#2ca02c", "-", r"$E_{IR}^* + (45, 0, 0, \delta C=1) \to E_{\mathrm{cure}}^*$"),
    ]:
        z = [T0, I0, R0, C0]
        tr_T, tr_IR = [z[0]], [z[1] + z[2]]
        for _ in range(int(120.0 / 0.15)):
            z = rk4_step(lambda tv, st: rhs_4d(tv, st, p), z, 0.15)
            tr_T.append(z[0])
            tr_IR.append(z[1] + z[2])
        ax.plot(tr_T, tr_IR, color=col, linestyle=ls, linewidth=1.9, label=lbl)
    ax.scatter([e_ir[0]], [e_ir[1] + e_ir[2]], color="#17becf", s=70, marker="P", zorder=7, label=r"$E_{IR}^*$ ($\mathcal{M}_0$ Surveillance)")
    ax.scatter([e_tr[0]], [e_tr[1] + e_tr[2]], color="#ff7f0e", s=70, marker="s", zorder=7, label=r"$E_{TR}^*$ ($\{C=0\}$ Saddle)")
    ax.scatter([eqs["E_cure"][0]], [eqs["E_cure"][2]], color="#2ca02c", s=80, marker="*", zorder=7, label=r"$E_{\mathrm{cure}}^*$ ($\{I=0\}$ Remission)")
    ax.set_xlabel(r"Target Burden $T(t)$ [cells/RVE]")
    ax.set_ylabel(r"Immune + Stromal Pool $I(t) + R(t)$ [cells/RVE]")
    ax.set_title(r"(b) Perturbations at $E_{TR}^*$ & Single-Cell Invasion ($\delta C=1$)")
    ax.legend(fontsize=6.9, loc="upper right")

    # (c) Post-Fold Saddle Splitting: Opposite Eigenvector Perturbations x_sad^* +/- eps*v_u
    ax = axes[2]
    p_pf = dict(p)
    p_pf["K_R"] = 13000.0
    e_sad, e_coex = _find_post_fold_equilibria_MI(13000.0, p_pf)
    eqs_pf = compute_six_macroscopic_equilibria(p_pf)
    J_sad = np.asarray(_jacobian_analytical_4d(e_sad, p_pf), dtype=np.float64)
    vals, vecs = np.linalg.eig(J_sad)
    idx_u = int(np.argmax(vals.real))
    v_u = vecs[:, idx_u].real
    v_u = v_u / np.linalg.norm(v_u)
    if v_u[0] < 0.0:
        v_u = -v_u
    for sign, col, ls, lbl in [
        (-1.0, "#2ca02c", "-", r"$\mathbf{x}_{\mathrm{sad}}^* - \epsilon \mathbf{v}_u \to E_{\mathrm{cure}}^*$ (Remission)"),
        (+1.0, "#d62728", "--", r"$\mathbf{x}_{\mathrm{sad}}^* + \epsilon \mathbf{v}_u \to E_{\mathrm{coex}}^{\mathcal{M}_I}$ (Persistence)"),
    ]:
        for mag in [20.0, 80.0, 200.0]:
            z = [max(0.0, e_sad[m] + sign * mag * v_u[m]) for m in range(4)]
            tr_T, tr_C = [z[0]], [z[3]]
            for _ in range(int(650.0 / 0.25)):
                z = rk4_step(lambda tv, st: rhs_4d(tv, st, p_pf), z, 0.25)
                tr_T.append(z[0])
                tr_C.append(z[3])
            ax.plot(tr_T, tr_C, color=col, linestyle=ls, linewidth=1.65, alpha=0.85, label=lbl if mag == 80.0 else None)
    ax.scatter([e_sad[0]], [e_sad[3]], color="#f1c40f", edgecolors="black", s=130, marker="*", zorder=8, label=rf"$E_{{\mathrm{{sad}}}}^{{\mathcal{{M}}_I}} = ({e_sad[0]:.1f}, {e_sad[3]:.1f})$")
    ax.scatter([eqs_pf["E_cure"][0]], [eqs_pf["E_cure"][3]], color="#2ca02c", s=70, marker="o", zorder=7, label=r"$E_{\mathrm{cure}}^*$")
    ax.scatter([e_coex[0]], [e_coex[3]], color="#d62728", s=70, marker="s", zorder=7, label=rf"$E_{{\mathrm{{coex}}}}^{{\mathcal{{M}}_I}} = ({e_coex[0]:.1f}, {e_coex[3]:.1f})$")
    ax.set_xlabel(r"Target Burden $T(t)$ [cells/RVE]")
    ax.set_ylabel(r"Mature Effectors $C(t)$ [cells/RVE]")
    ax.set_title(r"(c) Saddle Splitting $\mathbf{x}_{\mathrm{sad}}^* \pm \epsilon \mathbf{v}_u$ ($K_R=13\mathrm{k}$)")
    ax.legend(fontsize=6.8, loc="lower left")

    # Add mini time-series inset inside (c) showing clear exponential splitting in T(t)
    ax_ins = ax.inset_axes([0.52, 0.45, 0.44, 0.44])
    t_ins = [0.5 * si for si in range(901)]
    for sign, col, ls in [(-1.0, "#2ca02c", "-"), (+1.0, "#d62728", "--")]:
        z_i = [max(0.0, e_sad[m] + sign * 80.0 * v_u[m]) for m in range(4)]
        tr_Ti = [z_i[0]]
        for _ in range(900):
            z_i = rk4_step(lambda tv, st: rhs_4d(tv, st, p_pf), z_i, 0.5)
            tr_Ti.append(z_i[0])
        ax_ins.plot(t_ins, tr_Ti, color=col, linestyle=ls, linewidth=1.6)
    ax_ins.axhline(e_sad[0], color="#f1c40f", linestyle=":", linewidth=1.2)
    ax_ins.set_title(r"Inset: $T(t)$ Splitting", fontsize=7.5, pad=2)
    ax_ins.set_xlabel(r"$t$ [d]", fontsize=7.0, labelpad=1)
    ax_ins.set_ylabel(r"$T(t)$", fontsize=7.0, labelpad=1)
    ax_ins.tick_params(labelsize=6.5)

    fig.suptitle(r"Paper 1 — Dedicated Local State-Space Perturbation Experiments Around Critical Equilibria", fontsize=12.8, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    _save_and_show_atlas(fig, "jmb_fig2c_local_state_perturbation.png", "jmb_fig2c_local_state_perturbation.pdf")


def _batched_bisect_T_sep(R0_grid, I0_grid, C0_grid, tau=2.5, k=2, K_R=13000.0, lo_init=1200.0, hi_init=3400.0, n_iter=11, T_end=450.0, dt=0.45, p=P_NOM_JMB):
    """Vectorized parallel bisection for critical separatrix burden T_sep(R0, I0, C0)."""
    import numpy as np
    ps = dict(p)
    ps["K_R"] = K_R
    lo = np.full(np.shape(R0_grid), lo_init, dtype=np.float64)
    hi = np.full(np.shape(R0_grid), hi_init, dtype=np.float64)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        T_end_val, _, _ = _batched_rk4_erlang(mid, I0_grid, R0_grid, C0_grid, ps, tau=tau, k=k, T_end=T_end, dt=dt)
        cleared = np.asarray(T_end_val) < 100.0
        lo = np.where(cleared, mid, lo)
        hi = np.where(cleared, hi, mid)
    return 0.5 * (lo + hi)


def _render_fig3_separatrix_manifold_atlas(p):
    """Dedicated Figure 3 (2x2): 3D & 2D Separatrix Manifold Atlas & Foliation Sheets."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import numpy as np

    fig = plt.figure(figsize=(16.0, 12.6), dpi=195)
    p_pf = dict(p)
    p_pf["K_R"] = 13000.0
    e_sad, e_coex = _find_post_fold_equilibria_MI(13000.0, p_pf)
    eqs_pf = compute_six_macroscopic_equilibria(p_pf)

    # (a) 3D Separatrix Surface W^s(E_sad^MI) in (T0, R0, C0) at I0=0, K_R=13,000, tau=2.5d
    ax3d1 = fig.add_subplot(2, 2, 1, projection="3d")
    r_vals = np.linspace(50.0, 850.0, 20)
    c_vals = np.linspace(250.0, 1150.0, 20)
    RR, CC = np.meshgrid(r_vals, c_vals)
    TT_sep = _batched_bisect_T_sep(RR, 0.0, CC, tau=2.5, k=2, K_R=13000.0, lo_init=1400.0, hi_init=3200.0, n_iter=10, T_end=450.0, dt=0.45, p=p_pf)
    ax3d1.plot_surface(TT_sep, RR, CC, color="#f1c40f", alpha=0.58, edgecolor="#7d6608", linewidth=0.25)
    # Seed +/- 75 CAR-T perturbations on both sides of the separatrix near (R0=300, C0=650)
    t_seed = float(bisect_post_fold_separatrix(650.0, tau=2.5, k=2, K_R=13000.0, dt=0.4, T_end=450.0, n_iter=10, p=p_pf))
    for dC_s, col, lbl in [(-75.0, "#d62728", r"Under-Dosed Trajectory ($\to E_{\mathrm{coex}}^{\mathcal{M}_I}$)"), (+75.0, "#2ca02c", r"Above-Separatrix Trajectory ($\to E_{\mathrm{cure}}^*$)")]:
        z = [t_seed, 0.0, 300.0, 0.0, 0.0, 650.0 + dC_s]
        pT, pR, pC = [z[0]], [z[2]], [z[5]]
        for _ in range(int(480.0 / 0.25)):
            z = rk4_step(lambda tv, st: rhs_erlang(tv, st, p_pf, tau=2.5, k=2), z, 0.25)
            pT.append(z[0])
            pR.append(z[2])
            pC.append(z[5])
        ax3d1.plot(pT, pR, pC, color=col, linewidth=2.2, label=lbl)
    ax3d1.scatter([e_sad[0]], [e_sad[2]], [e_sad[3]], color="#f1c40f", edgecolors="black", s=140, marker="*", zorder=10, label=r"Saddle $E_{\mathrm{sad}}^{\mathcal{M}_I}$")
    ax3d1.scatter([eqs_pf["E_cure"][0]], [eqs_pf["E_cure"][2]], [eqs_pf["E_cure"][3]], color="#2ca02c", s=70, marker="o", label=r"Cure $E_{\mathrm{cure}}^*$")
    ax3d1.scatter([e_coex[0]], [e_coex[2]], [e_coex[3]], color="#d62728", s=70, marker="s", label=r"Escape $E_{\mathrm{coex}}^{\mathcal{M}_I}$")
    ax3d1.view_init(elev=22, azim=-48)
    ax3d1.set_xlabel(r"$T(0)$ [cells]", fontsize=8.5, labelpad=6)
    ax3d1.set_ylabel(r"$R(0)$ [cells]", fontsize=8.5, labelpad=6)
    ax3d1.set_zlabel(r"$C(0)$ [cells]", fontsize=8.5, labelpad=6)
    ax3d1.set_title(r"(a) 3D Separatrix Surface $\mathcal{W}^s(E_{\mathrm{sad}}^{\mathcal{M}_I})$ in $(T_0, R_0, C_0)$ ($K_R=13\mathrm{k}$)", fontsize=10.2)
    ax3d1.legend(fontsize=7.0, loc="upper left")

    # (b) Translucent Stacked 3D Separatrix Foliation Sheets S intersect {C0 = const} in (T0, R0, I0)
    ax3d2 = fig.add_subplot(2, 2, 2, projection="3d")
    r_sh = np.linspace(150.0, 750.0, 15)
    i_sh = np.linspace(0.0, 600.0, 15)
    R_sh, I_sh = np.meshgrid(r_sh, i_sh)
    sheet_specs = [
        (200.0, "#e67e22", r"$C_0 = 200$"),
        (500.0, "#2ca02c", r"$C_0 = 500$"),
        (800.0, "#1f77b4", r"$C_0 = 800$"),
        (1100.0, "#9467bd", r"$C_0 = 1100$"),
    ]
    from matplotlib.patches import Patch
    fol_handles = []
    for c0_v, col, lbl in sheet_specs:
        T_sh = _batched_bisect_T_sep(R_sh, I_sh, c0_v, tau=2.5, k=2, K_R=13000.0, lo_init=1200.0, hi_init=5200.0, n_iter=10, T_end=420.0, dt=0.45, p=p_pf)
        ax3d2.plot_surface(T_sh, R_sh, I_sh, color=col, alpha=0.45, edgecolor=col, linewidth=0.2)
        fol_handles.append(Patch(facecolor=col, alpha=0.55, edgecolor="black", label=lbl))
    ax3d2.view_init(elev=24, azim=-44)
    ax3d2.set_xlabel(r"$T_{\mathrm{sep}}(0)$ [cells]", fontsize=8.5, labelpad=6)
    ax3d2.set_ylabel(r"$R(0)$ [cells]", fontsize=8.5, labelpad=6)
    ax3d2.set_zlabel(r"$I(0)$ [cells]", fontsize=8.5, labelpad=6)
    ax3d2.set_title(r"(b) Stacked 3D Separatrix Foliation $\mathcal{S} \cap \{C_0=\mathrm{const}\}$ in $(T_0, R_0, I_0)$", fontsize=10.2)
    ax3d2.legend(handles=fol_handles, fontsize=7.6, loc="upper left")

    # (c) 2D (T0, C0) Basin Partition + Pinch-Point Boundary Cloud + Delay Shift (tau = 0, 2, 3 d)
    ax2d1 = fig.add_subplot(2, 2, 3)
    t0_g = np.linspace(1600.0, 2700.0, 80)
    c0_g = np.linspace(450.0, 1150.0, 80)
    TG, CG = np.meshgrid(t0_g, c0_g)
    T_fin_2d, _, _ = _batched_rk4_erlang(TG, 0.0, 300.0, CG, p_pf, tau=2.5, k=2, T_end=450.0, dt=0.45)
    basin = (T_fin_2d < 100.0).astype(np.int32)  # 1 = Cure, 0 = Persist
    ax2d1.imshow(basin.T, origin="lower", aspect="auto", extent=[c0_g[0], c0_g[-1], t0_g[0], t0_g[-1]],
                 cmap=ListedColormap(["#f8d7da", "#d4edda"]), vmin=0, vmax=1)
    # Discordant boundary "pinch-point" cloud where immediate neighbors differ
    disc_C, disc_T = [], []
    for ii in range(basin.shape[0] - 1):
        for jj in range(basin.shape[1] - 1):
            if basin[ii, jj] != basin[ii + 1, jj] or basin[ii, jj] != basin[ii, jj + 1]:
                disc_C.append(c0_g[ii])
                disc_T.append(t0_g[jj])
    ax2d1.scatter(disc_C, disc_T, s=12, color="#555555", alpha=0.65, label=r"Discordant Boundary Pinch Points ($\tau=2.5\,\mathrm{d}$)")
    c0_curve = [500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0]
    for tv, col, ls in [(0.0, "#111111", "--"), (2.0, "#1f77b4", "-."), (3.0, "#2ca02c", "-")]:
        s_crv = [bisect_post_fold_separatrix(cv, tau=tv, k=2, K_R=13000.0, dt=0.5, T_end=900.0, n_iter=11, p=p) for cv in c0_curve]
        ax2d1.plot(c0_curve, s_crv, marker="o", markersize=4.5, color=col, linestyle=ls, linewidth=2.0, label=rf"Bisected $T_{{\mathrm{{sep}}}}(C_0; \tau={tv:.0f}\,\mathrm{{d}})$")
    ax2d1.text(830.0, 1730.0, r"$\mathbf{Clearance\;Basin}\;\mathcal{B}(E_{\mathrm{cure}}^*)$", fontsize=9.0, color="#155724")
    ax2d1.text(500.0, 2550.0, r"$\mathbf{Persistence\;Basin}\;\mathcal{B}(E_{\mathrm{coex}}^{\mathcal{M}_I})$", fontsize=9.0, color="#721c24")
    ax2d1.set_xlabel(r"Initial Effector Bolus $C_0$ [cells/RVE]")
    ax2d1.set_ylabel(r"Critical Initial Target Burden $T_0$ [cells/RVE]")
    ax2d1.set_title(r"(c) 2D $(C_0, T_0)$ Basin Partition, Pinch Cloud & Delay Shift ($K_R=13\mathrm{k}$)")
    ax2d1.legend(fontsize=7.3, loc="lower left")

    # (d) Two-Sided Normal Perturbation Fate Test T(t) from Bisected Separatrix
    ax2d2 = fig.add_subplot(2, 2, 4)
    c_test = 800.0
    t_sep_0 = bisect_post_fold_separatrix(c_test, tau=2.5, k=2, K_R=13000.0, dt=0.4, T_end=900.0, n_iter=12, p=p)
    t_span = [0.5 * s_i for s_i in range(901)]
    for dT_val, col, ls, lbl in [
        (-80.0, "#1b7837", "-", rf"$\Delta T_0 = -80$ cells $\to E_{{\mathrm{{cure}}}}^*$"),
        (-25.0, "#2ca02c", "--", rf"$\Delta T_0 = -25$ cells $\to E_{{\mathrm{{cure}}}}^*$"),
        (-5.0, "#66bd63", ":", rf"$\Delta T_0 = -5$ cells $\to E_{{\mathrm{{cure}}}}^*$"),
        (+5.0, "#f46d43", ":", rf"$\Delta T_0 = +5$ cells $\to E_{{\mathrm{{coex}}}}^{{\mathcal{{M}}_I}}$"),
        (+25.0, "#d73027", "--", rf"$\Delta T_0 = +25$ cells $\to E_{{\mathrm{{coex}}}}^{{\mathcal{{M}}_I}}$"),
        (+80.0, "#a50026", "-", rf"$\Delta T_0 = +80$ cells $\to E_{{\mathrm{{coex}}}}^{{\mathcal{{M}}_I}}$"),
    ]:
        z = [t_sep_0 + dT_val, 0.0, 300.0, 0.0, 0.0, c_test]
        tr_T = [z[0]]
        for _ in range(900):
            z = rk4_step(lambda tv, st: rhs_erlang(tv, st, p_pf, tau=2.5, k=2), z, 0.5)
            tr_T.append(z[0])
        ax2d2.plot(t_span, tr_T, color=col, linestyle=ls, linewidth=1.9, label=lbl)
    ax2d2.axhline(e_sad[0], color="#f1c40f", linestyle="-.", linewidth=1.6, label=rf"Saddle Threshold $T_{{\mathrm{{sad}}}}^* = {e_sad[0]:.1f}$")
    ax2d2.axhline(e_coex[0], color="#721c24", linestyle=":", linewidth=1.4, label=rf"Coexistence Sink $T_{{\mathrm{{coex}}}}^* = {e_coex[0]:.1f}$")
    ax2d2.set_xlabel(r"Time $t$ [days]")
    ax2d2.set_ylabel(r"Tumour Burden $T(t)$ [cells/RVE]")
    ax2d2.set_title(rf"(d) Two-Sided Normal Splitting Around $T_{{\mathrm{{sep}}}}={t_sep_0:.1f}$ ($C_0=800$)")
    ax2d2.legend(fontsize=7.2, loc="lower left")

    fig.suptitle(r"Paper 1 — 3D & 2D Separatrix Manifold Atlas, Foliation Sheets & Normal Perturbation Splitting", fontsize=13.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    _save_and_show_atlas(fig, "jmb_fig3_separatrix_manifold_atlas.png", "jmb_fig3_separatrix_manifold_atlas.pdf")


def _render_fig4_delay_hopf_prcc_atlas(p, prcc_cached=None):
    """Dedicated Figure 4 (2x3): Support-Fold Ghost, Non-Adiabatic Delay, Hopf Bifurcation & PRCC Atlas."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.2), dpi=195)

    # (a) Slow-Curve Residual g(T; K_R) & Ghost Bottleneck Window W
    ax = axes[0, 0]
    T_grid = [400.0 + 5000.0 * i / 160 for i in range(161)]
    for kr_val, lbl, col, ls in [
        (math.inf, r"$K_R \to \infty$ (Uncompactified Limit)", "#555555", "--"),
        (25000.0, r"$K_R = 25{,}000$ (Nominal Ghost: $202.9\;\mathrm{d}$)", "#1f77b4", "-"),
        (15340.09, r"$K_R^{\mathrm{fold}} = 15{,}340.1$ (Support Fold)", "#d62728", "-."),
        (13000.0, r"$K_R = 13{,}000$ (Post-Fold Bistable)", "#2ca02c", ":"),
    ]:
        g_vals = [1000.0 * g_of_T(Tv, kr_val, p)[0] for Tv in T_grid]
        ax.plot(T_grid, g_vals, label=lbl, color=col, linestyle=ls, linewidth=1.85)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.axvspan(2300.0, 2850.0, color="#ffbb78", alpha=0.25, label=r"Ghost Throat $W$")
    ax.set_ylim(-12.0, 4.2)
    ax.set_xlabel(r"Target Burden $T$ [cells/RVE]")
    ax.set_ylabel(r"Slow Residual $10^3 \cdot g(T; K_R)$ [$\mathrm{d}^{-1}$]")
    ax.set_title(r"(a) Support Fold & Slow-River Residual $g(T; K_R)$")
    ax.legend(fontsize=7.3, loc="lower left")

    # (b) Non-Adiabatic Ghost-Throat Vaulting in (T, C) Phase Projection
    ax = axes[0, 1]
    T_qs = [20.0 + 3850.0 * i / 120 for i in range(121)]
    C_qs = [solve_RC_given_T(Tv, 25000.0, p)[1] for Tv in T_qs]
    ax.plot(T_qs, C_qs, "k--", linewidth=1.7, label=r"Quasi-Steady Manifold $C_{\mathrm{qs}}(T)$")
    ax.axvspan(2300.0, 2850.0, color="#ffbb78", alpha=0.25, label=r"Ghost Throat $W$")
    for tv, col, lbl in [
        (0.0, "#7f7f7f", r"$\tau=0\;\mathrm{d}$ ($t_{\mathrm{clear}}=422.9\;\mathrm{d}$)"),
        (2.0, "#1f77b4", r"$\tau=2\;\mathrm{d}$ ($t_{\mathrm{clear}}=413.5\;\mathrm{d}$)"),
        (4.0, "#ff7f0e", r"$\tau=4\;\mathrm{d}$ ($t_{\mathrm{clear}}=254.5\;\mathrm{d}$)"),
        (5.0, "#d62728", r"$\tau=5\;\mathrm{d}$ ($t_{\mathrm{clear}}=191.5\;\mathrm{d}$)"),
    ]:
        z = [3200.0, 0.0, 300.0, 0.0, 0.0, 500.0]
        tr_T, tr_C = [3200.0], [500.0]
        for _ in range(int(430.0 / 0.25)):
            z = rk4_step(lambda t_v, st: rhs_erlang(t_v, st, p, tau=tv, k=2), z, 0.25)
            tr_T.append(z[0])
            tr_C.append(z[-1])
        ax.plot(tr_T, tr_C, color=col, linewidth=1.75, label=lbl)
    ax.set_ylim(80.0, 1450.0)
    ax.set_xlabel(r"Target Burden $T(t)$ [cells/RVE]")
    ax.set_ylabel(r"Mature Effectors $C(t)$ [cells/RVE]")
    ax.set_title(r"(b) Non-Adiabatic Slow-Manifold Detachment")
    ax.legend(fontsize=7.2, loc="upper right")

    # (c) 2D Remission & Bifurcation Atlas t_clear(tau, K_R)
    ax = axes[0, 2]
    tau_g = [6.5 * i / 56 for i in range(57)]
    kr_g = [12500.0 + 22500.0 * j / 56 for j in range(57)]
    grid_tc, backend_lbl = compute_2d_clearance_grid(tau_g, kr_g, p)
    grid_arr = np.asarray(grid_tc, dtype=np.float64)
    im = ax.imshow(grid_arr, origin="lower", aspect="auto", extent=[kr_g[0], kr_g[-1], tau_g[0], tau_g[-1]], cmap="viridis_r")
    # Overlay hatched persistence/escape mask where remission was not achieved by day 520
    escape_mask = (grid_arr >= 519.5).astype(np.float64)
    if np.any(escape_mask > 0.5):
        ax.contourf(kr_g, tau_g, escape_mask, levels=[0.5, 1.5], colors="none", hatches=["///"], alpha=0.0)
        ax.contour(kr_g, tau_g, escape_mask, levels=[0.5], colors=["#ff4d4d"], linewidths=1.4, linestyles="--")
    fig.colorbar(im, ax=ax, label=r"Remission Time $t_{\mathrm{clear}}$ [days]")
    ax.axvline(15340.09, color="#ff9896", linestyle="--", linewidth=1.8, label=r"$K_R^{\mathrm{fold}} = 15{,}340.1$")
    hopf_k2 = [compute_analytical_hopf_atlas(kv, p, k_list=(2,))["Erlang"][2][0][0] for kv in kr_g]
    hopf_inf = [compute_analytical_hopf_atlas(kv, p, k_list=())["RFDE"]["tau_Hopf"] for kv in kr_g]
    ax.plot(kr_g, hopf_k2, color="white", linewidth=2.0, label=r"$\tau_{\mathrm{Hopf}}^-(2)$")
    ax.plot(kr_g, hopf_inf, color="#ffdd57", linestyle=":", linewidth=1.9, label=r"$\tau_{\mathrm{Hopf}}^*(\infty)$")
    ax.set_xticks([15000.0, 20000.0, 25000.0, 30000.0, 35000.0])
    ax.set_xlabel(r"Regulatory Carrying Capacity $K_R$ [cells/RVE]")
    ax.set_ylabel(r"Mean Mitotic Delay $\tau$ [days]")
    ax.set_title(rf"(c) 2D Remission Atlas [{backend_lbl}]")
    ax.legend(fontsize=7.1, loc="lower right")

    # (d) Supercritical Limit-Cycle Branching & Kuznetsov l_1 < 0 Verification
    ax = axes[1, 0]
    nf2 = compute_kuznetsov_hopf_normal_form(2, 0, 25000.0, p)
    th2, q2 = nf2["tau_h"], nf2["q"]
    tau_dense = [th2 + (6.20 - th2) * i / 70.0 for i in range(71)]
    R_s, C_s = solve_RC_given_T(0.0, 25000.0, p)
    c_up = [C_s + 2.0 * abs(q2[-1]) * math.sqrt(-nf2["dRe_dtau"] * (tv - th2) / nf2["Re_c1"]) for tv in tau_dense]
    c_lo = [max(0.0, C_s - 2.0 * abs(q2[-1]) * math.sqrt(-nf2["dRe_dtau"] * (tv - th2) / nf2["Re_c1"])) for tv in tau_dense]
    sat_c3 = (p["delta_C"] ** 2) / (p["delta_C"] ** 2 + p["alpha_r"])
    tau_cyc = [5.50, 5.54, 5.62, 5.80, 6.00, 7.00, 8.00]
    rk_max, rk_min = [], []
    for tv in tau_cyc:
        r_t = 2.0 / tv
        a_s = p["rho"] * R_s * C_s / r_t
        r0_c = math.sqrt(-nf2["dRe_dtau"] * (tv - th2) / nf2["Re_c1"])
        sc = min(r0_c, 180.0 / abs(q2[-1]))
        zc = [R_s + 2.0 * sc * q2[0].real, a_s + 2.0 * sc * q2[1].real, a_s + 2.0 * sc * q2[2].real, C_s + 2.0 * sc * q2[3].real]
        dt_c = 0.08 if tv < 5.7 else 0.05
        n_c = int((4500.0 if tv < 5.7 else 2200.0) / dt_c)
        tc = []
        for s_i in range(n_c):
            zc = rk4_step(
                lambda _, y: [
                    p["mu_r"] * sat_c3 * y[0] - (p["mu_r"] / 25000.0) * y[0] * y[0] - p["rho"] * y[0] * y[3] - p["d_r"] * y[0],
                    p["rho"] * y[0] * y[3] - r_t * y[1],
                    r_t * (y[1] - y[2]),
                    r_t * y[2] - p["d_c"] * y[3] - p["theta"] * y[3] * y[3],
                ],
                zc,
                dt_c,
            )
            if s_i > int(0.88 * n_c):
                tc.append(zc[3])
        rk_max.append(max(tc))
        rk_min.append(min(tc))
    ax.plot([3.0, th2], [C_s, C_s], color="#2ca02c", linewidth=2.3, label=r"Stable Sink $E_{\mathrm{cure}}^*$")
    ax.plot([th2, 8.4], [C_s, C_s], color="#7f7f7f", linestyle=":", linewidth=1.5, label=r"Unstable Focus ($\tau > \tau_{\mathrm{Hopf}}^-$)")
    ax.plot(tau_dense, c_up, "--", color="#d62728", linewidth=1.7, label=r"Kuznetsov $l_1 < 0$ Branch")
    ax.plot(tau_dense, c_lo, "--", color="#d62728", linewidth=1.7)
    ax.plot([th2] + tau_cyc, [C_s] + rk_max, "o-", color="#1f77b4", markersize=4.8, linewidth=1.6, zorder=5, label=r"RK4 Cycle $C_{\max}, C_{\min}$")
    ax.plot([th2] + tau_cyc, [C_s] + rk_min, "o-", color="#1f77b4", markersize=4.8, linewidth=1.6, zorder=5)
    ax.set_xlabel(r"Mean Mitotic Lag $\tau$ [days] ($k=2$)")
    ax.set_ylabel(r"Effector Extrema $C$ [cells/RVE]")
    ax.set_title(r"(d) Supercritical Hopf Branching ($k=2, \tau_{\mathrm{Hopf}}^- = 5.49\,\mathrm{d}$)")
    ax.legend(fontsize=7.3, loc="upper left")

    # (e) Beyond-Fold Hopf-Assisted Remission T(t) at K_R = 13,000
    ax = axes[1, 1]
    p_pf = dict(p)
    p_pf["K_R"] = 13000.0
    t_bf = [0.5 * i for i in range(1801)]
    for tv, col, ls, lbl in [
        (0.0, "#1f77b4", "-", r"$\tau = 0\;\mathrm{d}$ (Coexistence Sink)"),
        (3.0, "#17becf", "-.", r"$\tau = 3\;\mathrm{d}$ (Damped Focus)"),
        (3.5, "#111111", "--", r"$\tau = 3.5\;\mathrm{d}$ (Sustained Hopf Cycle)"),
        (4.0, "#d62728", ":", r"$\tau = 4\;\mathrm{d}$ (Hopf-Assisted Remission!)"),
    ]:
        z = [3000.0, 0.0, 430.0, 0.0, 0.0, 800.0]
        tr_T = [3000.0]
        for _ in range(1800):
            z = rk4_step(lambda t_v, st: rhs_erlang(t_v, st, p_pf, tau=tv, k=2), z, 0.5)
            tr_T.append(z[0])
        ax.plot(t_bf, tr_T, color=col, linestyle=ls, linewidth=1.85, label=lbl)
    ax.set_xlim(0.0, 900.0)
    ax.set_ylim(-150.0, 4050.0)
    ax.set_xlabel(r"Time $t$ [days]")
    ax.set_ylabel(r"Tumour Burden $T(t)$ [cells/RVE]")
    ax.set_title(r"(e) Beyond-Fold Hopf-Assisted Remission ($K_R=13{,}000$)")
    ax.legend(fontsize=7.3, loc="upper right")

    # (f) Global LHS-PRCC Tornado Comparison
    ax = axes[1, 2]
    prcc_res = prcc_cached if prcc_cached is not None else run_lhs_prcc_study(N_lhs=240, dt_sim=0.5, seed=20261111, p=p)
    labels_tex = [r"$\mu_t$", r"$\delta_C$", r"$s$", r"$\rho$", r"$\theta$", r"$\mu_r$", r"$K_R$", r"$\tau$", r"$d_a$"]
    keys = [nm for nm, _, _ in LHS_SENSITIVITY_SPECS]
    y_pos = list(range(len(keys)))
    v_tc = [prcc_res[nm]["PRCC_tclear"] for nm in keys]
    v_th = [prcc_res[nm]["PRCC_tauHopf"] for nm in keys]
    ax.barh([y - 0.18 for y in y_pos], v_tc, height=0.35, color="#1f77b4", label=r"$\mathrm{PRCC}(t_{\mathrm{clear}})$")
    ax.barh([y + 0.18 for y in y_pos], v_th, height=0.35, color="#ff7f0e", label=r"$\mathrm{PRCC}(\tau_{\mathrm{Hopf}}^*)$")
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_tex)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel(r"Partial Rank Correlation Coefficient (PRCC)")
    ax.set_title(r"(f) LHS-PRCC Orthogonal Decoupling ($N=240$)")
    ax.legend(fontsize=7.6, loc="lower left")

    fig.suptitle(r"Paper 1 — Ghost Bottleneck, Non-Adiabatic Delay, Supercritical Hopf & PRCC Atlas", fontsize=13.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.968])
    _save_and_show_atlas(fig, "jmb_fig4_delay_hopf_prcc_atlas.png", "jmb_fig4_delay_hopf_prcc_atlas.pdf")


def generate_jmb_publication_atlases(prcc_cached=None):
    """Generates Paper 1's complete dedicated 6-figure suite (Equilibrium, Perturbation 2A/2B/2C, Separatrix 3, Delay/Hopf/PRCC 4)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    p = dict(P_NOM_JMB)
    t_all = time.time()

    print("-> Rendering Figure 1: Dedicated Equilibrium Computation & Verification (2x2)...")
    _render_fig1_equilibrium_computation(p)

    print("-> Rendering Figure 2A: 1D Single-Parameter Perturbation Thresholds (4x4 All 16 Params)...")
    _render_fig2a_1d_parameter_perturbation(p)

    print("-> Rendering Figure 2B: 2D Pairwise Combinatorial Perturbation Matrix (28 Graphs)...")
    _render_fig2b_pairwise_combinatorial(p)

    print("-> Rendering Figure 2C: Local State-Space Perturbations Around Equilibria (1x3)...")
    _render_fig2c_local_state_perturbation(p)

    print("-> Rendering Figure 3: 3D & 2D Separatrix Manifold Atlas & Foliation Sheets (2x2)...")
    _render_fig3_separatrix_manifold_atlas(p)

    print("-> Rendering Figure 4: Delay, Support-Fold, Hopf Bifurcation & PRCC Atlas (2x3)...")
    _render_fig4_delay_hopf_prcc_atlas(p, prcc_cached=prcc_cached)

    print(f"\n[Figures Exported in {time.time() - t_all:.1f}s]")
    print("  - jmb_fig1_equilibrium_computation.{png,pdf}")
    print("  - jmb_fig2a_1d_parameter_perturbation.{png,pdf}")
    print("  - jmb_fig2b_pairwise_combinatorial_perturbation.{png,pdf}")
    print("  - jmb_fig2c_local_state_perturbation.{png,pdf}")
    print("  - jmb_fig3_separatrix_manifold_atlas.{png,pdf}")
    print("  - jmb_fig4_delay_hopf_prcc_atlas.{png,pdf}")


# ==============================================================================
# 8. INTERACTIVE GOOGLE COLAB IPYWIDGETS PLAYGROUND (100% AUTONOMOUS JMB)
# ==============================================================================
def launch_jmb_interactive_playground():
    """Launches interactive slider & preset dashboard inside Google Colab / Jupyter."""
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from IPython.display import display

    dd_preset = widgets.Dropdown(
        options=[
            "Custom (Use Sliders Below)",
            "Preset 1: Adiabatic Ghost-Throat Crawl (tau = 0d, 423d)",
            "Preset 2: Non-Adiabatic Ghost Bypass (tau = 4d, k = 2, 255d)",
            "Preset 3: Post-Hopf Effector Flare Cycle (tau = 6.5d, k = 2)",
            "Preset 4: Post-Fold Escape vs. Delayed Rescue (K_R = 13,000)",
            "Preset 5: Untreated {C = 0} Immunoediting Surveillance",
        ],
        value="Preset 2: Non-Adiabatic Ghost Bypass (tau = 4d, k = 2, 255d)",
        description="Scenario:",
        layout=widgets.Layout(width="480px"),
    )
    dd_solver = widgets.Dropdown(
        options=[
            ("Instantaneous 4D (tau = 0)", "4D"),
            ("Erlang k = 1 (Uncond. Stable)", "E1"),
            ("Erlang k = 2 (Nominal Cascade)", "E2"),
            ("Erlang k = 3", "E3"),
            ("Erlang k = 4", "E4"),
            ("Erlang k = 8", "E8"),
            ("Discrete RFDE (k = inf, Hermite)", "RFDE"),
        ],
        value="E2",
        description="Hierarchy:",
    )
    sl_KR = widgets.FloatSlider(value=25000.0, min=10000.0, max=38000.0, step=500.0, description="K_R [cells]:")
    sl_tau = widgets.FloatSlider(value=4.0, min=0.0, max=8.5, step=0.25, description="tau [days]:")
    sl_da = widgets.FloatSlider(value=0.0, min=0.0, max=0.035, step=0.005, description="d_a [d^-1]:")
    sl_T0 = widgets.FloatSlider(value=3200.0, min=0.0, max=5500.0, step=100.0, description="T_0 [cells]:")
    sl_I0 = widgets.FloatSlider(value=0.0, min=0.0, max=9000.0, step=250.0, description="I_0 [cells]:")
    sl_R0 = widgets.FloatSlider(value=300.0, min=0.0, max=6000.0, step=100.0, description="R_0 [cells]:")
    sl_C0 = widgets.FloatSlider(value=500.0, min=0.0, max=1200.0, step=50.0, description="C_0 [cells]:")
    sl_Tend = widgets.FloatSlider(value=320.0, min=60.0, max=500.0, step=20.0, description="T_end [d]:")

    out = widgets.Output()
    _updating = {"busy": False}

    def on_preset_change(change):
        if _updating["busy"]:
            return
        _updating["busy"] = True
        val = change["new"]
        if "Preset 1" in val:
            dd_solver.value, sl_KR.value, sl_tau.value, sl_da.value = "4D", 25000.0, 0.0, 0.0
            sl_T0.value, sl_I0.value, sl_R0.value, sl_C0.value, sl_Tend.value = 3200.0, 0.0, 300.0, 500.0, 460.0
        elif "Preset 2" in val:
            dd_solver.value, sl_KR.value, sl_tau.value, sl_da.value = "E2", 25000.0, 4.0, 0.0
            sl_T0.value, sl_I0.value, sl_R0.value, sl_C0.value, sl_Tend.value = 3200.0, 0.0, 300.0, 500.0, 320.0
        elif "Preset 3" in val:
            dd_solver.value, sl_KR.value, sl_tau.value, sl_da.value = "E2", 25000.0, 6.5, 0.0
            sl_T0.value, sl_I0.value, sl_R0.value, sl_C0.value, sl_Tend.value = 3200.0, 0.0, 300.0, 500.0, 360.0
        elif "Preset 4" in val:
            dd_solver.value, sl_KR.value, sl_tau.value, sl_da.value = "E2", 13000.0, 4.0, 0.0
            sl_T0.value, sl_I0.value, sl_R0.value, sl_C0.value, sl_Tend.value = 2320.0, 0.0, 300.0, 600.0, 380.0
        elif "Preset 5" in val:
            dd_solver.value, sl_KR.value, sl_tau.value, sl_da.value = "4D", 25000.0, 0.0, 0.0
            sl_T0.value, sl_I0.value, sl_R0.value, sl_C0.value, sl_Tend.value = 1200.0, 3000.0, 4500.0, 0.0, 180.0
        _updating["busy"] = False
        render_dashboard()

    def render_dashboard(*_args):
        if _updating["busy"]:
            return
        with out:
            out.clear_output(wait=True)
            ps = dict(P_NOM_JMB)
            ps["K_R"] = sl_KR.value
            ps["d_a"] = sl_da.value
            mode = dd_solver.value
            tau_v = 0.0 if mode == "4D" else sl_tau.value
            T0, I0, R0, C0, Tend = sl_T0.value, sl_I0.value, sl_R0.value, sl_C0.value, sl_Tend.value
            dt = 0.15

            if mode == "RFDE":
                t_vals, x_hist = solve_rfde_4d_hermite(T0, I0, R0, C0, tau=tau_v, T_end=Tend, dt=dt, p=ps)
                tr_T = [r[0] for r in x_hist]
                tr_I = [r[1] for r in x_hist]
                tr_R = [r[2] for r in x_hist]
                tr_C = [r[3] for r in x_hist]
                tr_A = [0.0] * len(x_hist)
            else:
                k_v = 0 if mode == "4D" else int(mode[1:])
                z = [T0, I0, R0] + [0.0] * k_v + [C0]
                t_vals, tr_T, tr_I, tr_R, tr_C, tr_A = [0.0], [T0], [I0], [R0], [C0], [0.0]
                for _ in range(int(round(Tend / dt))):
                    z = rk4_step(lambda tv, st: rhs_erlang(tv, st, ps, tau=tau_v, k=k_v), z, dt, t=t_vals[-1])
                    t_vals.append(t_vals[-1] + dt)
                    tr_T.append(z[0])
                    tr_I.append(z[1])
                    tr_R.append(z[2])
                    tr_C.append(z[-1])
                    tr_A.append(sum(z[3:3 + k_v]) if k_v > 0 else 0.0)

            t_cl_str = "Not cleared (< T_end)"
            for idx_t, tv_val in enumerate(tr_T):
                if tv_val <= 1.0:
                    t_cl_str = f"{t_vals[idx_t]:.1f} days"
                    break

            fold_status = "Monostable Ghost-River Regime (K_R > 15,340.1)" if ps["K_R"] > 15340.09 else "Post-Fold Bistable Regime (K_R <= 15,340.1)"
            print("=" * 98)
            print(f"JMB REGIME STATUS: {fold_status}")
            print(f"Solver = {mode} | tau = {tau_v:.2f} d | Peak T = {max(tr_T):.1f} | Peak C = {max(tr_C):.1f} | Clearance t_clear = {t_cl_str}")
            print("=" * 98)

            fig, axs = plt.subplots(1, 3, figsize=(16.0, 4.3), dpi=125)
            axs[0].plot(t_vals, tr_T, color="#d62728", lw=2.0, label=r"Target $T(t)$")
            if max(tr_I) > 1.0:
                axs[0].plot(t_vals, tr_I, color="#2ca02c", lw=1.6, ls="--", label=r"Endogenous $I(t)$")
            axs[0].set_title(r"Target & Endogenous Kinetics")
            axs[0].set_xlabel("Time [days]")
            axs[0].set_ylabel("Cells / RVE")
            axs[0].legend(fontsize=8)

            axs[1].plot(t_vals, tr_C, color="#1f77b4", lw=2.0, label=r"Mature Effectors $C(t)$")
            if max(tr_A) > 1.0:
                axs[1].plot(t_vals, tr_A, color="#ff7f0e", lw=1.6, ls=":", label=r"Mitotic Pipeline $\sum A_j(t)$")
            axs[1].plot(t_vals, tr_R, color="#9467bd", lw=1.3, alpha=0.75, label=r"Stromal $R(t)$")
            axs[1].set_title(r"Effector, Pipeline & Stromal Kinetics")
            axs[1].set_xlabel("Time [days]")
            axs[1].legend(fontsize=8)

            T_qs = [20.0 + 4500.0 * i / 100 for i in range(101)]
            C_qs = [solve_RC_given_T(Tv, ps["K_R"], ps)[1] for Tv in T_qs]
            axs[2].plot(T_qs, C_qs, "k--", lw=1.4, label=r"Slow Manifold $C_{\mathrm{qs}}(T)$")
            axs[2].plot(tr_T, tr_C, color="#1f77b4", lw=1.9, label="Trajectory")
            axs[2].axvspan(2300.0, 2850.0, color="#ffbb78", alpha=0.22, label=r"$W$")
            axs[2].set_title(r"Phase Projection $(T, C)$")
            axs[2].set_xlabel(r"$T(t)$ [cells/RVE]")
            axs[2].set_ylabel(r"$C(t)$ [cells/RVE]")
            axs[2].legend(fontsize=8)

            fig.tight_layout()
            plt.show()
            plt.close(fig)

    dd_preset.observe(on_preset_change, names="value")
    for w in [dd_solver, sl_KR, sl_tau, sl_da, sl_T0, sl_I0, sl_R0, sl_C0, sl_Tend]:
        w.observe(render_dashboard, names="value")

    ui = widgets.VBox([
        widgets.HTML("<h3>Interactive JMB Autonomous Dynamical Workbench</h3>"),
        dd_preset,
        widgets.HBox([dd_solver, sl_KR, sl_tau]),
        widgets.HBox([sl_T0, sl_C0, sl_R0]),
        widgets.HBox([sl_I0, sl_da, sl_Tend]),
        out,
    ])
    display(ui)
    render_dashboard()


# ==============================================================================
# 9. MAIN EXECUTION ENTRYPOINT (LOCAL CLI & GOOGLE COLAB AUTO-RUNNER)
# ==============================================================================
if __name__ == "__main__":
    print("=" * 96)
    print("STAGE 1: JMB AUTONOMOUS MANUSCRIPT — 21-TEST MATHEMATICAL & VALIDATION VERIFICATION SUITE")
    print("=" * 96)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestJMBAutonomousManuscript)
    t_start = time.time()
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    elapsed = time.time() - t_start
    print("=" * 96)
    print(f"STAGE 1 CERTIFIED: {res.testsRun - len(res.failures) - len(res.errors)}/{res.testsRun} Tests Passed in {elapsed:.3f}s")
    print("=" * 96)

    if not res.wasSuccessful():
        sys.exit(1)

    in_ipynb = ("ipykernel" in sys.modules) or ("google.colab" in sys.modules)
    verify_only = ("--verify-only" in sys.argv) and (not in_ipynb)
    if verify_only:
        print("[Verify-Only Mode] Pure-Python 21-test verification passed.")
        sys.exit(0)

    run_full = in_ipynb or ("--full" in sys.argv)

    if run_full:
        prcc_data = print_manuscript_tables_report(P_NOM_JMB)
        try:
            import matplotlib.pyplot as _plt  # noqa: F401
            print("\n" + "=" * 96)
            print("STAGE 3: RENDERING PAPER 1 DEDICATED EQUILIBRIUM, PERTURBATION, SEPARATRIX & BIFURCATION FIGURES")
            print("=" * 96)
            generate_jmb_publication_atlases(prcc_cached=prcc_data)
        except ImportError:
            print("\n[Note] Matplotlib not installed in local shell; upload to Google Colab to render Figures 1-4.")

        if in_ipynb:
            try:
                import ipywidgets as _w  # noqa: F401
                print("\n" + "=" * 96)
                print("STAGE 4: LAUNCHING INTERACTIVE JMB COLAB WORKBENCH")
                print("=" * 96)
                launch_jmb_interactive_playground()
            except ImportError:
                pass
    else:
        print("[Local Fast Mode] Pass '--full' or paste directly into Google Colab to run Stages 2-4 (Tables 3-11 + Figures 1-6 + Interactive Sliders), or pass '--verify-only'.")
