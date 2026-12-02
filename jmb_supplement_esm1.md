# Online Resource 1: Solver verification suite and module dependency map

**Article:** *Plateaus, delayed expansion and oscillations in a model of CAR T-cell therapy for solid tumours* (Journal of Mathematical Biology)

**Authors:** Hong Jia Zhu $^{1,*}$, Yuka Saito $^{2}$, Adam Stinchcombe $^{1}$

$^{1}$ Department of Mathematics, University of Toronto, Toronto, ON, Canada; $^{2}$ Department of Statistical Sciences, University of Toronto, Toronto, ON, Canada

---

## S1. Seven-benchmark solver verification suite (V1–V7)

Before running the autonomous CAR T-cell model (Eq. (3) of the main article), the numerical operators used in our proofs and simulations were validated independently against seven analytical and benchmark problems with known closed-form invariants (Table S1), implemented in our zero-dependency Python verification suite (`verify_jmb_autonomous_manuscript.py`, tests 13–19):

- **V1 (Parabolic fold ghost and RK4 order):** Integration of $\dot{x} = -\varepsilon - x^2$ across the bottleneck reproduces the exact analytic delay $\pi/\sqrt{\varepsilon} = 97.34654892$ ($\varepsilon = 1.04\times 10^{-3}$; Strogatz, 2015) to $<10^{-8}$ relative error, while Verhulst logistic refinement confirms empirical fourth-order RK4 convergence ($p = 4.000 \pm 0.01$).
- **V2 (Delay crossing and Hutchinson/MacDonald limit):** Closed-form Erlang-$k$ stability bounds (MacDonald, 1978) match numerical crossings to $<10^{-12}$, converging monotonically from above as $k\to\infty$ to Wright's $\pi/2$ crossing for Hutchinson's delayed logistic equation (Hutchinson, 1948; Wright, 1955), with cubic-Hermite knot-exact linear DDE error $<10^{-14}$.
- **V3 (Beretta–Kuang finite instability bubble):** For mortality-modulated delayed feedback (Beretta & Kuang, 2002; Cooke & van den Driessche, 1986), numerical root finding recovers exact switch points $\tau_- = 0.559046$ and $\tau_+ = 5.057466$ together with opposite crossing speeds $\mathrm{d}\mathrm{Re}\,\lambda/\mathrm{d}\tau > 0$ at $\tau_-$ and $< 0$ at $\tau_+$.
- **V4 (Non-normal Bautin/Kuznetsov $l_1$ invariance):** Under non-orthogonal similarity transformations on a supercritical Hopf normal form (Guckenheimer & Holmes, 1983; Kuznetsov, 1998), our solver invariant recovers $l_1 = -0.500000000000$ to $12$ decimal places and matches converged RK4 limit-cycle radius within $1.2\%$.
- **V5 (Separatrix shooting in planar tumour–immune and non-gradient flows):** Shooting bisection reproduces the exact saddle equilibrium $(0.759765, 267.797961)$ and stable manifold slope of Kuznetsov et al. (1994) to $<5\times 10^{-4}$ relative error, and locates the exact separatrix $x_{\mathrm{sep}}=0$ of the symmetric Maier–Stein system (Maier & Stein, 1993) to $<10^{-12}$.
- **V6 (LHS-PRCC dummy falsification gate):** On synthetic monotonic test functions augmented with a decoupled uniform dummy parameter ($N=240$), PRCC recovers strong sign correlations ($|r|>0.85$) while keeping the dummy variable below statistical significance ($|r|<0.08$, $|t|<1.970$; Marino et al., 2008).
- **V7 (Cross-domain SIRSV/SIRS epidemic operator audit):** Operators O1–O6 were audited on an autonomous compartmental SIRSV model (Hethcote, 2000; Kermack & McKendrick, 1927), confirming Kermack–McKendrick peak ($0.30580734$), Little's Law cascade conservation ($<10^{-14}$), $k=12$ Beretta–Kuang bubble ($[12.0205, 17.0462]$), supercritical $l_1<0$, transverse Floquet multiplier ($0.8895<1$), herd threshold bisection ($0.331581$ vs $0.331506$), and PRCC dummy null ($p>0.05$).

| ID | Benchmark target | Verified numerical criterion | Measured tolerance |
| :--- | :--- | :--- | :--- |
| V1 | Parabolic fold ghost (Strogatz, 2015) | Analytic transit $\pi/\sqrt{\varepsilon}=97.34654892$, RK4 order $4.00$ | Rel. err. $<10^{-8}$ |
| V2 | Erlang-$k$/RFDE crossing (MacDonald, 1978; Wright, 1955) | Monotone convergence to Wright $\pi/2$; linear DDE | Diff. $<10^{-12}$ / $<10^{-14}$ |
| V3 | Mortality instability bubble (Beretta & Kuang, 2002; Cooke & van den Driessche, 1986) | Dual crossings $\tau_-=0.559046$, $\tau_+=5.057466$ | Acc. $<10^{-6}$ |
| V4 | Similarity-invariant $l_1$ (Guckenheimer & Holmes, 1983; Kuznetsov, 1998) | Canonical $l_1 = -0.500000000000$ under tilt | Err. $<10^{-12}$ |
| V5 | Planar separatrices (Kuznetsov et al., 1994; Maier & Stein, 1993) | BCL1 saddle and Maier–Stein $x_{\mathrm{sep}}=0$ | Err. $<5\times 10^{-4}$ / $<10^{-12}$ |
| V6 | LHS-PRCC dummy gate (Marino et al., 2008) | Dummy null ($|r|<0.08$, $|t|<1.970$) | Monotone $|r|>0.85$ |
| V7 | Cross-domain SIRSV (Hethcote, 2000; Kermack & McKendrick, 1927) | Peak, Little's Law, $k=12$ bubble, Floquet $0.8895$ | Conserv. $<10^{-14}$ |

*(Table S1: Summary of independent seven-benchmark verification suite V1–V7.)*

---

## S2. Logical dependency map across theorems and numerical results

| Result | Upstream prerequisites | Downstream dependents |
| :--- | :--- | :--- |
| Theorem 1 (Regularity and Nagumo) | Model Eqs. (1)–(3) | Corollaries 1–2, Theorem 2, $\mathcal{M}_I, \mathcal{M}_{00}$ invariance |
| Corollaries 1–2 ($E_0$ saddle, $E_{\mathrm{esc}}$ sink) | Theorem 1, Eqs. (1)–(3) | Theorem 4 (Table 3 spectra, cure threshold) |
| Theorem 2 (Global attractor) | Theorem 1, $K_R<\infty$ | Theorem 3(2)–(3), boundedness of PRCC/maps |
| Theorem 3 (Little's Law and limits) | Theorem 2, Eqs. (3)–(4) | Theorem 4 equilibria, Theorem 6 RFDE limit |
| Theorem 4 (16-stratum census) | Theorem 1, Corollaries 1–2, Theorem 3(1) | Proposition 1, Theorem 5 ($\mathcal{S}_{+0++}$), Theorem 6 |
| Proposition 1 (Frozen-$T$ $\mathcal{M}_I$) | Theorem 4, $K_R\ge 13{,}000$ | Proposition 2, Numerical Result 2 ($\tau_{\mathrm{fib}}$) |
| Proposition 2 and Theorem 5 (Fold) | Proposition 1, Schur split | Numerical Result 1 (Table 4), Theorem 8 |
| Theorem 6 (Hopf and universal $l_1<0$) | Theorem 3(3), Theorem 4 ($E_{\mathrm{cure}}^*$) | Theorem 7, Numerical Result 4 (Tables 5, 8, Fig. 5) |
| Theorem 7 (Floquet stability) | Theorem 6 ($\Gamma_\tau \subset \mathcal{M}_{00}$) | Numerical Result 4 (Table 9) |
| Theorem 8 ($E_{\mathrm{coex}}$ Hopf) | Theorem 5 ($K_R < K_R^{\mathrm{fold}}$) | Numerical Result 5 (Table 10, Fig. 6) |

*(Table S2: Inter-module mathematical dependency map across Sections 3–5.)*

---

## S3. Beyond-fold clearance time across initial tumour burden

Table S3 supplements Section 5.6 ($K_R = 13{,}000 < K_R^{\mathrm{fold}}$, $C_0 = 800$, $k = 2$, $\tau = 4$ d) across initial burdens $T_0 \in [1{,}000,\, 5{,}400]$ cells. Below the fold window ($T_0 \le 1{,}800$), tumours clear rapidly; inside and above $W$ ($T_0 \ge 2{,}600$), trajectories oscillate briefly in coexistence before breaching the separatrix via Hopf cycles ($399.16$–$548.47$ d).

| $T_0$ (cells) | $1{,}000$ | $1{,}400$ | $1{,}800$ | $2{,}200$ | $2{,}600$ | $3{,}000$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $t_{\mathrm{clear}}$ (d) | $67.06$ | $83.68$ | $118.04$ | $299.36$ | $548.47$ | $503.79$ |

| $T_0$ (cells) | $3{,}400$ | $3{,}800$ | $4{,}200$ | $4{,}600$ | $5{,}000$ | $5{,}400$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $t_{\mathrm{clear}}$ (d) | $473.89$ | $451.46$ | $434.16$ | $419.93$ | $409.06$ | $399.16$ |

*(Table S3: Clearance time $t_{\mathrm{clear}}(T_0)$ beyond the fold, $K_R=13{,}000$, $k=2$, $\tau=4$ d, $C_0=800$ cells.)*

---

## S4. Data and verification script availability

The standalone verification script (`verify_jmb_autonomous_manuscript.py`, $21/21$ passing unit tests) and the full SciPy ratio-form computational suite (`jmb_ratio_model_suite.py`, `jmb_ratio_results.json`) reproduce all main-text tables, figures and Online Resource 1 checks deterministically.

---

## References

- Beretta, E., & Kuang, Y. (2002). Geometric stability switch criteria in delay differential systems with delay dependent parameters. *SIAM Journal on Mathematical Analysis*, 33(5), 1144–1165.
- Cooke, K. L., & van den Driessche, P. (1986). On zeroes of some transcendental equations. *Funkcialaj Ekvacioj*, 29, 77–90.
- Guckenheimer, J., & Holmes, P. (1983). *Nonlinear Oscillations, Dynamical Systems, and Bifurcations of Vector Fields*. Springer.
- Hethcote, H. W. (2000). The mathematics of infectious diseases. *SIAM Review*, 42(4), 599–653.
- Hutchinson, G. E. (1948). Circular causal systems in ecology. *Annals of the New York Academy of Sciences*, 50(4), 221–246.
- Kermack, W. O., & McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics. *Proceedings of the Royal Society A*, 115(772), 700–721.
- Kuznetsov, V. A., et al. (1994). Nonlinear dynamics of immunogenic tumors. *Bulletin of Mathematical Biology*, 56(2), 295–321.
- Kuznetsov, Y. A. (1998). *Elements of Applied Bifurcation Theory* (2nd ed.). Springer.
- MacDonald, N. (1978). *Time Lags in Biological Models*. Springer.
- Maier, R. S., & Stein, D. L. (1993). Escape problem for irreversible systems. *Physical Review E*, 48(2), 931–938.
- Marino, S., et al. (2008). Global uncertainty and sensitivity analysis in systems biology. *Journal of Theoretical Biology*, 254(1), 178–196.
- Strogatz, S. H. (2015). *Nonlinear Dynamics and Chaos* (2nd ed.). Westview Press.
- Wright, E. M. (1955). A non-linear difference-differential equation. *Journal für die reine und angewandte Mathematik*, 194, 66–87.
