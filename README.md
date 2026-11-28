# Plateaus, delayed expansion and oscillations in a model of CAR T-cell therapy for solid tumours

Code, analytical verification suites, ratio-form bifurcation & global sensitivity pipeline, cross-domain `SIRSV` benchmarks, `Online Resource 1` (`ESM 1`), and vector figures (`Fig1.pdf`–`Fig7.pdf`) for compactified fractional-avidity CAR T-cell therapy across Erlang-$k$ mitotic cascades and discrete-delay retarded functional differential equations (RFDEs).

## Core Mathematical & Computational Scope

- **Boundary Regularity & Global Absorbing Attractor:** Unconditional forward cone invariance and global dissipativity on $\mathbb{R}_{\ge 0}^{4+k}$ ($C^{1, 0.291}_{\mathrm{loc}} \setminus C^2$ synapse kinetics at $C=0, I=0$ with $\partial_{TT}^2(\Phi_{\mathrm{CAR}}T) \to 0$ at $T=0$; decreasing-weight cascade Lyapunov functional $W_C$; Little's Law conservation with jump-flush $\sum A_j(0)$ in $\tau \to 0^+$; and RFDE convergence in $\mathbb{R}_{\ge 0}^4 \times L^2([-\tau,0];\mathbb{R}_{\ge 0})$).
- **16-Stratum Orthant Census & Support Fold:** Complete equilibrium census excluding strictly positive interior roots globally for all $K_R > 0, \theta_I \ge 0$, establishing $E_{TR}^* = (5{,}883.00,\ 0,\ 17.00,\ 0)$ cells, the support fold bifurcation at $K_R^{\mathrm{fold}} = 15{,}340.09$ cells ($\Pi_{K_R}^{\mathrm{fold}} = 0.3846$), exact 4D center-manifold time dilation $\chi_{\mathrm{cm}}^{-1} = 1.0840$ ($\mathbf{w}^\top \mathbf{v} = 0.922539$), and post-fold bistability & beyond-fold Hopf threshold ($\tau_{\mathrm{coex}}(2) = 3.4132$ d at $K_R = 13{,}000$).
- **Exact Erlang-$k$ / RFDE Hopf Atlas & Universal Supercriticality:** Proof of unconditional stability at $k = 1$, finite Beretta–Kuang bubble $[5.4858, 10{,}343.70]$ d at $k = 2$, monotone variance stabilization $\tau_{\mathrm{Hopf}}^-(k) \downarrow \tau_{\mathrm{Hopf}}^*(\infty) = 3.8053$ d, universal supercriticality $l_1(k) < 0$ across all $k \ge 2 \cup \{\infty\}$ ($l_1(\infty) = -1.4459 \times 10^{-7}$), and negative transverse Floquet exponents ($\Lambda_T \le -0.1266\ \mathrm{d}^{-1}$).
- **Non-Adiabatic Bypass, Delay-Induced Escape & $N=500$ Sensitivity:** Mitotic delay speeds clearance ($422.85 \to 191.53$ d at $\tau=5$ d, $k=2$) while intermediate-$k$ dispersion collapse opens escape zones (e.g. $k=4,\ \tau=4$ d); $N = 500$ `LHS-PRCC` analysis cleanly decouples clearance predictors ($\delta_C, \rho, \mu_r, \mu_t, s$) from remission-cycle predictors ($\mu_r, \rho, \theta, K_R$).

## Repository Contents

| Path | Description |
| :--- | :--- |
| `verify_jmb_autonomous_manuscript.py` | Zero-dependency pure-Python `unittest` suite (`21/21` passing tests covering Theorems `1–8`, Propositions `1–3`, benchmarks `V1–V7`, and Computational Results). |
| `jmb_ratio_model_suite.py` | Complete SciPy ratio-form ($\Phi_{IT2}, \Phi_{RT2}$) bifurcation, outcome-map, periodic-orbit Floquet, $N=500$ PRCC, 4-model benchmark, and `Fig2–Fig7` generator (`data/jmb_ratio_results.json`). |
| `colab_jmb_autonomous_flagship_master.py` | Interactive Colab workbench script. |
| `colab_literature_oncology_benchmarks_master.py` | Standalone `10/10` head-to-head oncology & CAR-T literature benchmark suite (`Kuznetsov 1994`, `de Pillis 2005/2006`, `Owens & Bozic 2021`, `Barros 2021 CARTmath`, `Kirschner & Panetta 1998`). |
| `colab_sirsv_papers123_master_validation.py` | Standalone `15/15` cross-domain `SIRSV / SIRS / SIR` operator verification suite (`M01–M15`). |
| `jmb_flagship_autonomous_manuscript.md` / `.tex` | Synchronized single-blind *Journal of Mathematical Biology* Markdown & Springer `sn-jnl` LaTeX manuscripts (`jmb_references.bib`, 40 references). |
| `jmb_supplement_esm1.md` / `.tex` | `Online Resource 1` (`ESM 1`: `V1–V7` solver benchmarks, Table `S2` dependency map, beyond-fold $T_0$ sweep; `jmb_supplement_references.bib`, 13 references). |
| `figures/Fig1.pdf`–`figures/Fig7.pdf` | Publication vector figures (`Fig1` TME diagram; `Fig2–Fig7` computed ratio-form bifurcation & sensitivity figures). |
| `data/jmb_ratio_results.json` | Certified JSON archive for all main-text tables and numerical claims. |

## Pre-Existing Canonical Model Validation Matrix (`V1–V7`)

| ID | Operator | Reference Benchmark | Verification Target |
| :--- | :---: | :--- | :--- |
| `V1` | $\mathcal{O}_1$ | Strogatz parabolic ghost & Verhulst logistic ODE | Midpoint & `RK4` error $< 10^{-8}$; empirical order $p \in [3.99, 4.01]$ |
| `V2` | $\mathcal{O}_2$ | Hutchinson–Wright & MacDonald Erlang-$k$ cascades | Exact $k \to \infty$ threshold $\pi/2$, linear DDE error $< 10^{-14}$ |
| `V3` | $\mathcal{O}_3$ | Cooke–van den Driessche / Beretta–Kuang bubble | Finite instability bubble $[\tau_-, \tau_+]$ & $\operatorname{Re}\lambda'$ sign flip |
| `V4` | $\mathcal{O}_4$ | Similarity-transformed Guckenheimer–Holmes / Kuznetsov normal form | Shear invariance $< 10^{-14}$; `RK4` orbit error $< 1.2\%$ |
| `V5` | $\mathcal{O}_5$ | Kuznetsov et al. (1994) $\mathrm{BCL}_1$ & Maier–Stein drift | Saddle slope error $< 0.05\%$; exact symmetry $x_{\mathrm{sep}} \equiv 0$ |
| `V6` | $\mathcal{O}_6$ | Marino et al. (2008) monotone `LHS-PRCC` + dummy gate | Drivers $|\mathrm{PRCC}| > 0.85$; dummy null $|t| < 1.970$ |
| `V7` | $\mathcal{O}_1\text{–}\mathcal{O}_6$ | Non-dimensional 4D `SIRSV / SIRS / SIR` cascade | Kermack–McKendrick peak $< 10^{-8}$, GSPT, Floquet, RFDE, `LHS-PRCC` |

## Quickstart & Verification

All verification harnesses execute in seconds using only the Python 3 standard library (`math`, `cmath`, `random`, `json`, `unittest`), with optional NumPy/Matplotlib acceleration for figure synthesis:

```bash
python3 verify_jmb_autonomous_manuscript.py --verify-only
python3 colab_jmb_autonomous_flagship_master.py --verify-only
python3 colab_literature_oncology_benchmarks_master.py --verify-only
python3 colab_sirsv_papers123_master_validation.py --verify-only
```
