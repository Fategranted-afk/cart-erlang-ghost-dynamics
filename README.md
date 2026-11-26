# Autonomous Compactified Erlang-$k$ & RFDE Immunotherapy Dynamics

Code, analytical verification suites, cross-domain `SIRSV` benchmarks, and vector figure atlas for autonomous fractional-avidity cellular immunotherapy dynamics across distributed Erlang-$k$ cascades and discrete-delay retarded functional differential equations (RFDEs).

## Core Mathematical & Computational Scope

- **Boundary Regularity & Global Absorbing Attractor:** Unconditional forward cone invariance and global dissipativity on $\mathbb{R}_{\ge 0}^{4+k}$ ($C^{1, 0.291}_{\mathrm{loc}} \setminus C^2$ synapse kinetics, exact decreasing-weight cascade Lyapunov functional $W_C$ requiring $d_a = 0$, Tikhonov $\mathcal{O}(\tau)$ singular limit, and $k \to \infty$ RFDE convergence).
- **16-Stratum Orthant Census & Codimension-2 Fold:** Complete equilibrium census excluding strictly positive interior roots globally ($K_R \in (0, \infty], \theta_I \ge 0$), recovering untreated immunoediting bistability on $\{C = 0\}$ and characterising the exact codimension-2 saddle-node fold $K_R^{\mathrm{fold}} = 15{,}052.6383\;\mathrm{cells/RVE}$ and parabolic slow-river ghost amplification ($85.45\;\mathrm{d} \to 195.00\;\mathrm{d}$ across $W_{85}$).
- **Exact Erlang-$k$ / RFDE Hopf Atlas & Supercriticality:** Proof of unconditional stability at $k = 1$, bounded Beretta–Kuang instability bubble $[\tau_{\mathrm{Hopf}}^-(2), \tau_{\mathrm{Hopf}}^+(2)] = [5.485782, 10{,}343.6987]\;\mathrm{d}$, monotone variance-induced stabilization $\tau_{\mathrm{Hopf}}^-(k) \downarrow \tau_{\mathrm{Hopf}}^*(\infty) = 3.805302\;\mathrm{d}$, biorthogonal Kuznetsov first Lyapunov coefficients $l_1(k) < 0$ verified to $0.05\%\text{–}0.20\%$ against Poincaré return-map periodic orbits, and universal transverse Floquet decay $\Lambda_T(\Gamma_\tau) < -0.1190\;\mathrm{d}^{-1}$.
- **Non-Adiabatic Slow-Manifold Detachment & Global Sensitivity:** Cubic-Hermite Method-of-Steps RFDE solver and $N = 240$ `LHS-PRCC` orthogonal decoupling analysis showing up to $64.2\%$ ghost-bottleneck clearance speedup ($413.2\;\mathrm{d} \to 147.8\;\mathrm{d}$) and $+140.8\text{ to }+274.8\;\mathrm{cells}$ post-fold separatrix basin expansion.

## Repository Contents

| Path | Description |
| :--- | :--- |
| `verify_jmb_autonomous_manuscript.py` | Zero-dependency pure-Python `unittest` suite (`21/21` tests across Theorems 1–7, Analytical Props 1–4, benchmarks `V1–V7`, and Computational Propositions `1–5`). |
| `colab_jmb_autonomous_flagship_master.py` | Complete compute, table-reproduction (`Tables 3–11`), figure-rendering, and interactive Colab workbench script. |
| `colab_literature_oncology_benchmarks_master.py` | Standalone `10/10` head-to-head oncology & CAR-T literature benchmark suite (`Kuznetsov 1994`, `de Pillis 2005/2006`, `Owens & Bozic 2021`, `Barros 2021 CARTmath`, `Kirschner & Panetta 1998`). |
| `colab_sirsv_papers123_master_validation.py` | Standalone `15/15` cross-domain `SIRSV / SIRS / SIR` operator verification suite (`M01–M15`). |
| `jmb_flagship_autonomous_manuscript.md` / `.tex` | Synchronized double-anonymous Markdown & Springer LaTeX manuscripts (`jmb_references.bib`). |
| `data/literature_oncology_benchmarks.json` | Certified head-to-head oncology & CAR-T benchmark telemetry archive. |
| `data/sirsv_papers123_validation.json` | Certified `SIRSV` cross-domain telemetry archive. |
| `figures/jmb_tme_architecture.pdf` | Vector microenvironmental & cascade ecological architecture diagram (`Figure 1`). |
| `figures/jmb_autonomous_6panel_atlas.pdf` | Publication-grade 6-panel vector synthesis (`Figures 1–6`). |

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
