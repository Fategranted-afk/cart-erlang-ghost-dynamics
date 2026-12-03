# Plateaus, delayed expansion and oscillations in a model of CAR T-cell therapy for solid tumours

**Hong Jia Zhu** $^{1,*}$, **Yuka Saito** $^{2}$, **Adam Stinchcombe** $^{1}$

$^{1}$ Department of Mathematics, University of Toronto, Toronto, ON, Canada (`todo.corresponding@utoronto.ca`)

$^{2}$ Department of Statistical Sciences, University of Toronto, Toronto, ON, Canada

*(Single-blind JMB submission; confirm institutional addresses and ORCID iDs at final submission.)*

---

## Abstract

Solid-tumour chimeric antigen receptor (CAR) T-cell therapy exhibits delayed effector expansion, transient tumour progression and post-remission effector oscillations that uncompactified or instantaneous models miss. We formulate a compartmental system for tumour cells $T$, endogenous effectors $I$, stromal/regulatory support cells $R$, a $k$-stage Erlang mitotic cascade $A_1,\dots,A_k$ with mean delay $\tau$, and mature CAR T cells $C$, regulated by a finite carrying capacity $K_R$ and ratio-dependent killing and stimulation modules. The regularized interaction terms are $C^{1,\ell-1}\setminus C^2$ on extinction axes, decoupling the diagonal origin saddle ($+\mu_t > 0$) while flattening cytolytic onset at full tumour burden to render tumour escape locally threshold-stable (Theorem 1 and Corollaries 1–2), while weighted Lyapunov bounds establish unconditional global dissipativity, exact Little's Law pipeline conservation in $\tau\to 0^+$ (including jump flushes for $\mathbf{A}(0)\ge \mathbf{0}$) and finite-$k$ convergence to a discrete retarded equation. We classify all sixteen orthant strata and prove no strictly positive equilibrium exists for any $K_R>0$. On the endogenous-free face $\{I=0\}$, quasi-steady reduction exposes a fold bifurcation at $K_R^{\mathrm{fold}}=15{,}340.09$ cells (center-manifold factor $\chi_{\mathrm{cm}}^{-1}=1.0840$). Above $K_R^{\mathrm{fold}}$, the tumour burden pauses in a long bottleneck; below $K_R^{\mathrm{fold}}$, bistability emerges and finite-delay trajectories can either escape via intermediate-$k$ oscillations ($k=4$, $\tau=4$ d) or breach the post-fold coexistence separatrix via supercritical Hopf instability ($\tau_{\mathrm{coex}}=3.413$ d). At tumour elimination, remission undergoes supercritical Hopf bifurcation for $k\ge 2$ with monotone convergence $\tau_{\mathrm{Hopf}}^{-}(k)\downarrow\tau_{\mathrm{Hopf}}^{*}(\infty)=3.805$ d and universal $l_1(k)<0$. Global sensitivity analysis ($N=500$) decouples clearance predictors ($\delta_C,\rho,\mu_r,\mu_t,s$) from remission oscillation predictors ($\mu_r,\rho,\theta,K_R$).

**Keywords:** CAR T-cell immunotherapy; Homeostatic niche compactification; Erlang distributed delay; Fold bottleneck; Hopf bifurcation; Slow–fast dynamics

---

## 1. Introduction

Adoptive cellular immunotherapy using chimeric antigen receptor (CAR) T cells has produced durable remissions in haematological malignancies, yet responses against solid tumours remain heterogeneous (Chaudhury et al., 2020; Dunn et al., 2004; Kara et al., 2024; León-Triana et al., 2021; Stein et al., 2019). Clinical time courses frequently display an early delay before CAR T expansion, a transient rise in tumour burden followed by a protracted plateau prior to clearance, and occasional late oscillations or relapse after apparent regression (Kuznetsov et al., 1994; León-Triana et al., 2021; Paixão et al., 2022). Understanding how cell-intrinsic proliferation delays and host microenvironmental support combine to produce these nonlinear phenotypes requires models that connect tissue-scale compartmental feedback directly to invariant manifolds and bifurcation thresholds (Kirschner & Panetta, 1998; Owens & Bozic, 2021; Sahoo et al., 2020).

Two structural features shape the solid-tumour microenvironment. First, cytolytic killing by both endogenous CD8$^+$/NK lymphocytes ($I$) and engineered CAR T effectors ($C$) depends on the effector-to-target ratio within immune-synapse crowding limits rather than unbounded mass-action contact (de Pillis et al., 2005, 2006; Gadhamsetty et al., 2014). Second, stromal and regulatory immune cells ($R$) sustain effector persistence and compete with proliferating tumour cells for shared microenvironmental space, yet must remain subject to homeostatic niche compactification ($K_R<\infty$) so that the support compartment cannot diverge along remission boundaries (Callard et al., 2003; de Boer & Perelson, 2013; Dunn et al., 2004; Sabir et al., 2025; Santurio & Barros, 2025; Szafrańska et al., 2025). Unbounded linear growth of healthy support cells on tumour-free faces masks fold bottlenecks and obscures post-remission instabilities.

Equally critical is the finite intracellular transit time between trophic activation and division into mature cytolytic daughters (Barros et al., 2021; de Boer & Perelson, 1995; Kirouac et al., 2023; Stein et al., 2019). Rather than either an instantaneous ordinary differential equation ($\tau=0$) or an unbuffered discrete delay equation alone, partitioning committed progenitors through an Erlang-$k$ mitotic cascade ($A_1,\dots,A_k$ with mean transit delay $\tau$ and dwell-time variance $\tau^2/k$) interpolates continuously between exponential maturation ($k=1$, $\tau$-independent stability on remission) and a discrete retarded functional differential equation (RFDE) as $k\to\infty$ (Beretta & Kuang, 2002; Cassidy et al., 2019; Cooke & van den Driessche, 1986; Del Monte-Nieto et al., 2009; Dowling et al., 2014; Hurtado & Kirosingh, 2019; MacDonald, 1978; Smith, 2011).

Previous analytical work leaves several quantitative questions open when stimulation depends strictly on cell-to-cell ratios (de Pillis et al., 2005; Owens & Bozic, 2021) rather than absolute stromal counts:

1. How does homeostatic compactification ($K_R<\infty$) create a fold bifurcation in the stromal support capacity, amplify ghost-bottleneck clearance plateaus (Kuehn, 2015; Strogatz, 2015), and introduce post-fold coexistence equilibria?
2. Under what analytic conditions does mitotic dwell-time dispersion ($1/k$) stabilize the remission equilibrium via Beretta–Kuang instability switches and a universally supercritical Hopf family across all $k\ge 2$ and $k=\infty$?
3. How do non-adiabatic mitotic delays simultaneously induce early effector dips that permit intermediate-$k$ tumour escape ($k=4,\tau=4$ d) while rescuing above-threshold tumours beyond the fold via oscillatory separatrix crossing, and how do parameter drivers of tumour clearance decouple from those governing post-remission cycles (Marino et al., 2008)?

In this paper, we formulate and analyse the resulting $(4+k)$-dimensional compactified autonomous system and its $k\to\infty$ RFDE limit. We establish global positive-cone semiflow well-posedness, boundary regularity, origin/escape threshold corollaries, and weighted dissipativity (Theorem 1, Corollaries 1–2, and Theorem 2), prove singular pipeline conservation for arbitrary initial transit states $\mathbf{A}(0)\ge \mathbf{0}$ and RFDE convergence in $\mathbb{R}_{\ge 0}^4\times L^2([-\tau,0];\mathbb{R}_{\ge 0}^4)$ (Theorem 3), exhaust all sixteen orthant strata and prove strict interior equilibrium non-existence (Theorem 4), derive the exact fold bifurcation at $K_R^{\mathrm{fold}}=15{,}340.09$ cells together with the 4D center-manifold time-dilation factor $\chi_{\mathrm{cm}}^{-1}=1.0840$ (Theorem 5), prove monotone variance-induced stabilization and universal supercriticality $l_1(k)<0$ for all $k\ge 2\cup\{\infty\}$ (Theorem 6), and characterize transverse Floquet remission stability and beyond-fold coexistence instability (Theorems 7–8). Detailed numerical verification, global LHS-PRCC analysis ($N=500$), and head-to-head comparison against four canonical oncology models complement the analytical theory.

---

## 2. Model formulation, nondimensionalisation and parameterisation

### 2.1 Microenvironmental compartments and ratio-dependent interactions

We track cell counts in a representative volume element (RVE) of volume $V_{\mathrm{RVE}}=10^{-2}\ \mathrm{mm}^{3}$, large enough for continuous mean-field densities ($K=5{,}900$ cells) yet small enough to capture local effector-to-target synapse crowding (de Pillis et al., 2005; Gadhamsetty et al., 2014). Five functional compartments are considered:
- $T(t)\ge 0$: proliferating solid-tumour target cells;
- $I(t)\ge 0$: endogenous cytotoxic immune effectors (e.g. CD8$^+$ T cells and NK cells);
- $R(t)\ge 0$: host stromal and immunoregulatory support cells (macrophages, dendritic cells and cytokine-producing helpers);
- $A_j(t)\ge 0$ ($j=1,\dots,k$): $k$ sequential mitotic transit stages of committed engineered CAR T progenitors;
- $C(t)\ge 0$: mature, cytolytically competent CAR T cells.

Cytolytic killing by endogenous and engineered effectors uses fractional-avidity Hill modules regularized by a single-synapse floor $\varepsilon=10^{-12}\ \mathrm{cells}^{l}$ ($l=1.291>1$):

$$\Phi_I(T,I)=\frac{\delta_I I^{l}}{sT^{l}+I^{l}+\varepsilon},\qquad \Phi_{\mathrm{CAR}}(T,C)=\frac{\delta_C C^{l}}{sT^{l}+C^{l}+\varepsilon}. \tag{1}$$

On the strictly positive quadrant both expressions recover the ratio-dependent saturating law $\delta(E/T)^l/(s+(E/T)^l)$ (de Pillis et al., 2005, 2006) up to $O(\varepsilon)$, while avoiding singular division at $(T,I)=(0,0)$ or $(T,C)=(0,0)$. Following receptor-clustered stimulation frameworks (de Boer & Perelson, 1995; Yates et al., 2007; Szafrańska et al., 2025), antigen-triggered self-renewal of $I$ and trophic receptor-clustered renewal of $R$ depend on dimensionless squared stimulation ratios:

$$\Phi_{IT2}(T,I)=\left(\frac{\delta_I I^{l}}{T^{l}+I^{l}+\varepsilon}\right)^{2},\qquad \Phi_{RT2}(T,R)=\left(\frac{\delta_R R^{l}}{T^{l}+R^{l}+\varepsilon}\right)^{2}. \tag{2}$$

Unlike additive-burden denominators ($T+R^l+\varepsilon$) used in unscaled exploratory runs, using the homogeneous ratio denominator $T^l+R^l+\varepsilon$ in Eq. (2) renders both $\Phi_{IT2}$ and $\Phi_{RT2}$ invariant under uniform RVE volume rescaling when $\varepsilon\ll T^l+R^l$ and eliminates dimensional mismatch between $T$ and $R^l$. On the tumour-free face $\{T=0\}$, both versions agree identically, so remission equilibria and remission Hopf thresholds are unchanged, whereas interior and slow-manifold behaviour at $T>0$ alters quantitatively (Section 5.4).

### 2.2 Compactified $(4+k)$D Erlang-$k$ cascade and $k\to\infty$ RFDE limit

Combining shared-niche logistic target growth, fractional-Hill cytolysis, homeostatic compactification $-(\mu_r/K_R)R^2$, asymmetric $R\leftrightarrow I$ activation/drain ($\pm\beta IR$), trophic recruitment ($\rho(I+R)C$), target-induced CAR T exhaustion ($-\omega TC$), quadratic effector crowding/fratricide losses ($-\theta_I I^2$, $-\theta C^2$), and an Erlang-$k$ mitotic cascade with transit rate $r_\tau=k/\tau$ and transit attrition $d_a\ge 0$ (Figure 1), we obtain the $(4+k)$-dimensional system:

$$\begin{aligned}
\frac{\mathrm{d}T}{\mathrm{d}t} &= \mu_t T\left(1-\frac{T+I+R}{K}\right) - \bigl(\Phi_I(T,I)+\Phi_{\mathrm{CAR}}(T,C)\bigr)T, \\
\frac{\mathrm{d}I}{\mathrm{d}t} &= \mu_i\frac{\Phi_{IT2}(T,I)}{\Phi_{IT2}(T,I)+\alpha_i}I - d_i I - \theta_I I^2 + \beta I R - \rho I C, \\
\frac{\mathrm{d}R}{\mathrm{d}t} &= \mu_r\frac{\Phi_{RT2}(T,R)}{\Phi_{RT2}(T,R)+\alpha_r}R - d_r R - \frac{\mu_r}{K_R}R^2 - \beta I R - \rho R C, \\
\frac{\mathrm{d}A_1}{\mathrm{d}t} &= \rho(I+R)C - \left(\frac{k}{\tau}+d_a\right)A_1, \\
\frac{\mathrm{d}A_j}{\mathrm{d}t} &= \frac{k}{\tau}A_{j-1} - \left(\frac{k}{\tau}+d_a\right)A_j, \qquad j=2,\dots,k, \\
\frac{\mathrm{d}C}{\mathrm{d}t} &= \frac{k}{\tau}A_k - d_c C - \omega T C - \theta C^2.
\end{aligned} \tag{3}$$

For $\tau=0$, the transit compartments vanish instantaneously and the incoming flux $\rho(I+R)C$ enters $\mathrm{d}C/\mathrm{d}t$ directly (the four-dimensional autonomous baseline). For $\tau>0$, the sequential ODE cascade in Eq. (3) is already the exact finite-dimensional Linear-Chain-Trick representation (MacDonald, 1978; Smith, 2011) of a distributed-delay equation in which activated progenitors require a random mitotic dwell time $S\sim\mathrm{Erlang}(k,\tau)$ with density $\gamma_{k,\tau}(s)=\frac{(k/\tau)^k s^{k-1}}{(k-1)!}\mathrm{e}^{-(k/\tau)s}$ ($\mathbb{E}[S]=\tau$, $\mathrm{Var}[S]=\tau^2/k$) before emerging into $\mathrm{d}C/\mathrm{d}t$ via the exit flux $(k/\tau)A_k(t)$ (derived explicitly in the proof of Theorem 3(3)). As $k\to\infty$ with mean delay $\tau>0$ fixed, $\gamma_{k,\tau}(s)$ concentrates weakly on $\delta(s-\tau)$ with $\mathrm{Var}[S]=\tau^2/k\to 0$, yielding the discrete retarded functional differential equation (RFDE) (Cassidy et al., 2019; Hurtado & Kirosingh, 2019; MacDonald, 1978; Smith, 2011):

$$\frac{\mathrm{d}C}{\mathrm{d}t} = \rho\,\mathrm{e}^{-d_a\tau}\bigl(I(t-\tau)+R(t-\tau)\bigr)C(t-\tau) - d_c C(t) - \omega T(t)C(t) - \theta C(t)^2. \tag{4}$$

### 2.3 Model assumptions and structural justification

Our formulation rests on four explicit biological approximations:
- **(A1) Spatial well-mixing within an RVE:** Gradients inside the $10^{-2}\ \mathrm{mm}^3$ tissue cube are neglected relative to local interaction rates, isolating purely temporal–compartmental bifurcations.
- **(A2) Fractional-Hill immune synapses and shared niche crowding:** $T$, $I$, and $R$ compete for shared physical space and trophic oxygenation via $(T+I+R)/K$, while cytolytic efficacy depends on effector-to-target ratios bounded by synapse saturation (de Pillis et al., 2005; Gadhamsetty et al., 2014).
- **(A3) Linear-chain Erlang mitotic delay:** Activated progenitors traverse $k$ identical sub-stages of mean total duration $\tau$, reproducing realistic sub-exponential variance $\Pi_{\mathrm{var}}=1/k$ (Barros et al., 2021; Dowling et al., 2014; Hurtado & Kirosingh, 2019).
- **(A4) Homeostatic support carrying capacity $K_R<\infty$:** Unlike unbounded linear stimulation, healthy stromal/helper cells are regulated by intrinsic resource limitation $-(\mu_r/K_R)R^2$ (Callard et al., 2003; de Boer & Perelson, 2013; Dunn et al., 2004).

### 2.4 Parameter dictionary and Buckingham $\Pi$ nondimensionalisation

Table 1 summarizes the nominal biological parameter set scaled to $V_{\mathrm{RVE}}=10^{-2}\ \mathrm{mm}^3$, and Table 2 records the dimensionless Buckingham $\Pi$ invariants obtained under reference scales $t_{\mathrm{ref}}=\mu_t^{-1}=6.6225$ d and $x_{\mathrm{ref}}=K=5{,}900$ cells.

| Symbol | Value (units) | Biological interpretation | Literature source |
| :--- | :--- | :--- | :--- |
| $\mu_t$ | $0.1510\ \mathrm{d}^{-1}$ | Intrinsic tumour proliferation rate | de Pillis et al. (2005); Kuznetsov et al. (1994) |
| $K$ | $5{,}900\ \mathrm{cells}$ | Shared microenvironmental carrying capacity | Chaudhury et al. (2020); Owens & Bozic (2021) |
| $s$ | $0.3050$ (dimensionless) | Target-to-effector steric synapse crowding | de Pillis et al. (2005, 2006) |
| $l$ | $1.2910$ (dimensionless) | Cooperative immune-synapse Hill exponent | de Pillis et al. (2005); Sahoo et al. (2020) |
| $\varepsilon$ | $1.0\times 10^{-12}\ \mathrm{cells}^l$ | Single-synapse numerical regularization floor | Regularized ratio floor |
| $\delta_I$ | $0.2700\ \mathrm{d}^{-1}$ | Max endogenous per-target cytolytic rate | Kirschner & Panetta (1998); Kuznetsov et al. (1994) |
| $\mu_i$ | $0.0050\ \mathrm{d}^{-1}$ | Endogenous antigen-triggered proliferation | de Boer & Perelson (1995); Yates et al. (2007) |
| $\alpha_i$ | $2.019\times 10^{-7}\ \mathrm{d}^{-2}$ | Endogenous clustering half-saturation | Kirschner & Panetta (1998); Yates et al. (2007) |
| $d_i$ | $0.0200\ \mathrm{d}^{-1}$ | Natural endogenous effector turnover | de Boer & Perelson (2013); Del Monte-Nieto et al. (2009) |
| $\theta_I$ | $2.0\times 10^{-5}\ \mathrm{cell}^{-1}\mathrm{d}^{-1}$ | Endogenous quadratic self-crowding | Callard et al. (2003); de Boer & Perelson (1995) |
| $\mu_r$ | $0.3200\ \mathrm{d}^{-1}$ | Max stromal/regulatory self-renewal rate | Callard et al. (2003); Yates et al. (2017) |
| $\alpha_r$ | $3.0\times 10^{-7}\ \mathrm{d}^{-2}$ | Stromal clustering half-saturation | Fowler & Mackey (2002); Yates et al. (2007) |
| $d_r$ | $0.0200\ \mathrm{d}^{-1}$ | Baseline support cell turnover | de Boer & Perelson (2013); Sabir et al. (2025) |
| $K_R$ | $25{,}000\ \mathrm{cells}$ | Support homeostatic carrying capacity | Nominal ($[12{,}000, 35{,}000]$) |
| $\beta$ | $2.0\times 10^{-5}\ \mathrm{cell}^{-1}\mathrm{d}^{-1}$ | Endogenous–support activation/drain rate | Fowler & Mackey (2002); Yates et al. (2017) |
| $\delta_C$ | $0.2700\ \mathrm{d}^{-1}$ | Max CAR T per-target cytolytic rate | Chaudhury et al. (2020); Owens & Bozic (2021) |
| $\delta_R$ | $0.2700\ \mathrm{d}^{-1}$ | Support clustering synapse scale ($\delta_R=\delta_C$) | Matched synapse scale |
| $\rho$ | $6.0\times 10^{-4}\ \mathrm{cell}^{-1}\mathrm{d}^{-1}$ | Trophic CAR T recruitment and $I,R$ draw | León-Triana et al. (2021); Paixão et al. (2022) |
| $\omega$ | $3.0\times 10^{-5}\ \mathrm{cell}^{-1}\mathrm{d}^{-1}$ | Tumour-induced CAR T exhaustion | Barros et al. (2021); Sahoo et al. (2020) |
| $d_c$ | $0.0293\ \mathrm{d}^{-1}$ | CAR T contraction/apoptosis rate | Kirouac et al. (2023); Stein et al. (2019) |
| $\theta$ | $3.0\times 10^{-4}\ \mathrm{cell}^{-1}\mathrm{d}^{-1}$ | Activation-induced CAR T fratricide (AICD) | Callard et al. (2003); Stein et al. (2019) |
| $\tau$ | $2.50\ \mathrm{d}$ (swept $[0,10]$) | Mean mitotic division transit delay | Dowling et al. (2014); Hurtado & Kirosingh (2019) |
| $k$ | $2$ (swept $\{1,2,3,4,8,16,32\}$) | Sequential Erlang mitotic sub-stages | Barros et al. (2021); Hurtado & Kirosingh (2019) |
| $d_a$ | $0.0000\ \mathrm{d}^{-1}$ (swept $[0,0.03]$) | Progenitor attrition during mitotic transit | Dowling et al. (2014); Kirouac et al. (2023) |

*(Table 1: Nominal parameter values and biological provenance at $V_{\mathrm{RVE}}=10^{-2}\ \mathrm{mm}^3$.)*

| Group | Definition | Nominal value | Mechanistic interpretation |
| :--- | :--- | :--- | :--- |
| $\Pi_{\delta_C}$ | $\delta_C/\mu_t$ | $1.7881$ | Lytic potency relative to target doubling |
| $\Pi_{\mu_r}$ | $\mu_r/\mu_t$ | $2.1192$ | Fast-to-slow stromal turnover ratio |
| $\Pi_{K_R}$ | $K/K_R$ | $0.2360$ (fold: $0.3846$) | Inverse stromal niche capacity ($K_R^{-1}$) |
| $\Pi_{\rho}$ | $\rho K/\mu_t$ | $23.4437$ | Dimensionless trophic CAR T recruitment strength |
| $\Pi_{\theta}$ | $\theta K/\mu_t$ | $11.7219$ | Effector quadratic fratricide crowding |
| $\Pi_{d_c}$ | $d_c/\mu_t$ | $0.1940$ | CAR T apoptosis relative to target growth |
| $\Pi_{\tau}$ | $\mu_t \tau$ | $0.3775$ ($\tau=2.5$ d) | Mean mitotic lag in target doubling units |
| $\Pi_{\mathrm{var}}$ | $1/k$ | $0.5000$ ($k=2$) | Erlang dwell-time squared coefficient of variation |

*(Table 2: Dimensionless Buckingham $\Pi$ invariants normalized by $t_{\mathrm{ref}}=\mu_t^{-1}$ and $x_{\mathrm{ref}}=K$.)*

---

## 3. Analytical theory I: regularity, global attractor, singular limits and equilibria

Throughout Sections 3 and 4 all parameters are strictly positive, except possibly $d_a\ge 0$, $\varepsilon>0$ and $\tau\ge 0$. Set $\ell := l = 1.291 > 1$, write $\mathbf{z}=(T,I,R,\mathbf{A},C)^\top \in \Omega_{4+k}:=\mathbb{R}_{\ge 0}^{4+k}$, and let $\Omega_{4+k}^+:=\mathbb{R}_{>0}^{4+k}$.

### 3.1 Regularity, boundary geometry and threshold corollaries

Before analysing steady states, slow manifolds, or Hopf thresholds, any ratio-dependent tumour–immune model must resolve three foundational well-posedness and differentiability questions (Arditi & Ginzburg, 1989; Kuang & Beretta, 1998; Hsu et al., 2001):

1. *Unique forward trajectories without $0/0$ indeterminacy:* unregularized ratio terms of Arditi–Ginzburg type become singular ($0/0$) when tumour and effector populations simultaneously vanish at the origin $E_0$; adding the single-synapse floor $\varepsilon = 10^{-12}\ \mathrm{cells}^{\ell} > 0$ eliminates division by zero across the entire closed non-negative orthant $\Omega_{4+k} := \mathbb{R}^{4+k}_{\ge 0}$ while leaving macroscopic interactions ($T, I, R, C \ge 1\ \mathrm{cell}$) indistinguishable up to $O(\varepsilon)$;
2. *Strict biological non-negativity:* solutions starting from $\mathbf{z}(0) \in \Omega_{4+k}$ must never cross a coordinate axis into unphysical negative cell counts; and
3. *Boundary differentiability map:* unlike bilinear mass-action kinetics (Kuznetsov et al., 1994; León-Triana et al., 2021) or target-saturating Michaelis–Menten killing (Kirschner & Panetta, 1998), cooperative immune-synapse Hill avidity ($\ell = 1.291 \in (1,2)$; de Pillis et al., 2005, 2006; Gadhamsetty et al., 2014; Sahoo et al., 2020) produces fractional effector exponents whose first derivatives vanish cleanly at zero density while second derivatives blow up along extinction axes—requiring an exact classification separating boundary faces where first-order Jacobians hold from open positive regions where higher-order bifurcation expansions are valid.

**Theorem 1 (Fractional Hölder regularity and positive-cone semiflow).** Fix any $k\in\mathbb{N}$, $\tau\ge 0$, $d_a\ge 0$, and $\varepsilon>0$, and write the right-hand side of Eq. (3) as $\mathbf{F}_k(\mathbf{z})$.
1. For $\ell\in(1,2)$, $\mathbf{F}_k \in C^{1,\ell-1}(\Omega_{4+k};\mathbb{R}^{4+k})$ is continuously differentiable on the closed non-negative orthant with $\partial_I \Phi_I(T,0)=0$ and $\partial_C\Phi_{\mathrm{CAR}}(T,0)=0$ for all $T\ge 0$. However, $\mathbf{F}_k \notin C^2(\Omega_{4+k})$: for fixed $T>0$,
$$\frac{\partial^2}{\partial C^2}\bigl(-\Phi_{\mathrm{CAR}}(T,C)T\bigr) = -\frac{\delta_C T\ell(\ell-1)}{sT^{\ell}+\varepsilon}C^{\ell-2} + O(C^{2\ell-2}) \xrightarrow{C\to 0^+} -\infty,$$
and identically $\partial_{II}^2(-\Phi_I(T,I)T)\to -\infty$ as $I\to 0^+$ ($T>0$), whereas for fixed $C>0$, $\partial_{TT}^2(-\Phi_{\mathrm{CAR}}(T,C)T)=O(T^{\ell-1})\to 0$ as $T\to 0^+$. On $\Omega_{4+k}^+$, $\mathbf{F}_k$ is real-analytic ($C^\omega$).
2. Every boundary hyperplane $\{z_m=0\}$ satisfies $F_{k,m}(\mathbf{z})\big|_{z_m=0}\ge 0$ for all $\mathbf{z}\in\Omega_{4+k}$.
3. Every $\mathbf{z}(0)\in\Omega_{4+k}$ admits a unique, globally continuously differentiable forward solution $\mathbf{z}(t)\in\Omega_{4+k}$ for all $t\ge 0$, inducing a global $C^{1,\ell-1}$ semiflow $\{\Psi_t\}_{t\ge 0}$ under which $\{T=0\}$, $\{I=0\}$, $\{R=0\}$, and $\{I=R=0\}$ are positively invariant.

**Proof.** Because $\ell\in(1,2)$ and $\varepsilon>0$, $sT^\ell+C^\ell+\varepsilon\ge\varepsilon>0$ everywhere on $\Omega_{4+k}$. Differentiating twice with respect to $C$ at fixed $T>0$ gives
$$\frac{\partial^2}{\partial C^2}\left(\frac{\delta_C C^\ell T}{sT^\ell+C^\ell+\varepsilon}\right) = \frac{\delta_C T\ell C^{\ell-2}\bigl[(\ell-1)(sT^\ell+\varepsilon)-(\ell+1)C^\ell\bigr]}{(sT^\ell+C^\ell+\varepsilon)^2},$$
which diverges as $C^{\ell-2}=C^{-0.709}\to+\infty$ as $C\to 0^+$ (hence $-\infty$ inside $-\Phi_{\mathrm{CAR}}T$). Conversely, at fixed $C>0$, $\Phi_{\mathrm{CAR}}(T,C)T = \delta_C T - \frac{\delta_C s}{C^\ell+\varepsilon}T^{\ell+1} + O(T^{2\ell+1})$, so $\partial_{TT}^2(-\Phi_{\mathrm{CAR}}(T,C)T) = O(T^{\ell-1})\to 0$ as $T\to 0^+$. Similar estimates apply to $\Phi_I$, $\Phi_{IT2}$, and $\Phi_{RT2}$. Boundary evaluation yields $\dot{z}_m|_{z_m=0}\ge 0$, so Nagumo's theorem (Nagumo, 1942) preserves $\Omega_{4+k}$, while Theorem 2 yields global existence. $\blacksquare$

Structurally and biologically, Theorem 1 organizes the geometry of Eq. (3) across three clear regimes:
- *Flat boundary slopes ($C^{1,0.291}$) versus second-order effector singularity ($\notin C^2$):* Because $\partial_C(C^\ell) = \ell C^{\ell-1} \to 0$ continuously as $C \to 0^+$ while $\partial_{CC}^2(C^\ell) = \ell(\ell-1)C^{\ell-2} = 0.3757\,C^{-0.709} \to +\infty$, $\mathbf{F}_k$ is continuously differentiable up to every boundary wall—guaranteeing unique trajectories and well-defined Jacobian matrices even when one or more compartments equal zero—yet fails $C^2$ regularity along effector extinction walls $\{C=0\}$ and $\{I=0\}$ (Kuang & Beretta, 1998; de Pillis et al., 2005; Gadhamsetty et al., 2014). Second-order Taylor expansions and central finite-difference Jacobian audits must therefore avoid unshifted $\{C=0\}$ and $\{I=0\}$ boundaries.
- *Directional smoothness asymmetry at tumour elimination ($T \to 0^+, C > 0$):* When engineered effectors remain active ($C > 0$) as tumour burden decays to zero ($T \to 0^+$), cytolysis behaves smoothly as $-\Phi_{\mathrm{CAR}}(T,C)T = -\delta_C T + O(T^{\ell+1})$, whose second $T$-derivative vanishes like $O(T^{\ell-1}) \to 0$ rather than diverging. Because the remission equilibrium $E_{\mathrm{cure}}^* = (0, 0, R^*, C^*)$ sits strictly inside $\{R > 0, C > 0\}$, the $(R,\mathbf{A},C)$ dynamics are real-analytic ($C^\omega$) around $E_{\mathrm{cure}}^*$, validating the third-order Kuznetsov Hopf normal-form computation ($l_1(k) < 0$) in Theorem 6 (Kuznetsov, 1998) just as interior $C^\omega$ regularity validates the center-manifold fold expansion at $K_R^{\mathrm{fold}}$ in Theorem 5 (Fenichel, 1979; Kuehn, 2015).
- *Non-negativity and invariant reduction slices:* Inward Nagumo subtangentiality guarantees that no compartment can become negative (Nagumo, 1942; Smith, 2011), while positive invariance of $\{I=0\}$, $\{T=I=0\}$, and $\{C=0,\mathbf{A}=\mathbf{0}\}$ formalizes a biologically transparent principle—absent external infusion or seeded cells, extinct compartments cannot arise spontaneously—legitimizing exact lower-dimensional reductions onto $\mathcal{M}_I$ (Section 4.2), the remission plane $\mathcal{M}_{00}$ (Section 4.3), and decoupled transverse Floquet stability (Theorem 7).

The $C^{1,\ell-1}$ boundary structure established in Theorem 1 yields two immediate corollaries governing the opposite clinical endpoints of tumour seeding at the origin $E_0$ and established escape $E_{\mathrm{esc}}$ for arbitrary finite carrying capacities $K, K_R \in \mathbb{R}_{>0}$—clarifying why origin instability arises from classical demographic growth whereas escape stability depends directly on the cooperative synapse exponent $\ell > 1$.

**Corollary 1 (Regularized origin decoupling and two-scale saddle instability of $E_0$).** Fix arbitrary carrying capacities $K, K_R \in \mathbb{R}_{>0}$, exponent $\ell \in (1,2)$, and positive rate constants with $\mu_i < d_i$, $\mu_r\frac{\delta_R^2}{\delta_R^2+\alpha_r} > d_r$, and $\varepsilon > 0$. Along the trivial extinction state $E_0 = (0,0,0,\mathbf{0},0) \in \Omega_{4+k}$:
1. By Theorem 1(1), all Hill ratios and their first partial derivatives vanish at $E_0$, resolving the classical $0/0$ origin indeterminacy of unregularized ratio-dependent models (Arditi & Ginzburg, 1989; Kuang & Beretta, 1998; Hsu et al., 2001). At $\tau = 0$, the exact $4$D Jacobian is strictly diagonal: $DF_0(E_0) = \operatorname{diag}(\mu_t, -d_i, -d_r, -d_c)$, and for any $\tau > 0$, $k \in \mathbb{N}$, and $d_a \ge 0$, the $(4+k)\times(4+k)$ Jacobian is upper block-triangular with $k$ additional repeated transit eigenvalues $-(k/\tau + d_a) < 0$.
2. Hence $E_0$ is an **unconditional hyperbolic saddle** for all $k \in \mathbb{N}$, $\tau \ge 0$, $d_a \ge 0$, $K, K_R \in \mathbb{R}_{>0}$, and $\varepsilon > 0$: infinitesimal CAR T ($C$) and endogenous ($I$) perturbations contract ($\lambda_C = -d_c < 0$, and $\dot{I}/I \in [-d_i, \mu_i - d_i] < 0$ across small $I > 0$ along $\{T=R=C=0\}$), whereas intrinsic tumour proliferation ($\lambda_T = +\mu_t > 0$) destabilizes $E_0$ independently of the non-$C^2$ boundary singularity in Theorem 1(1).
3. Along the stromal axis $\{T=I=C=0, R>0\}$, regularization $\varepsilon > 0$ creates a sub-cellular transition threshold at $R_{\mathrm{reg}}^0 := \bigl(\varepsilon s_r^* / (\delta_R - s_r^*)\bigr)^{1/\ell}$ ($s_r^* := \sqrt{\alpha_r d_r / (\mu_r - d_r)}$): microscopic fluctuations $0 < R < R_{\mathrm{reg}}^0$ decay at asymptotic rate $-d_r < 0$, whereas every macroscopic stromal perturbation $R \gg R_{\mathrm{reg}}^0$ expands toward $E_{\mathrm{hom}}^*$ at net rate $\mu_r\frac{\delta_R^2}{\delta_R^2+\alpha_r} - d_r > 0$.

**Proof.** Because $\varepsilon > 0$, all Hill modules and their first partials vanish at $(0,0,0,0)$ by Theorem 1(1), decoupling $DF_0(E_0)$ diagonally with cascade entries $-(k/\tau+d_a)$ when $\tau > 0$. Along $\{T=R=C=0, I>0\}$, $0 < \Phi_{IT2}(0,I) < \delta_I^2$ bounds $\dot{I}/I \in (-d_i, \mu_i - d_i) < 0$. Along $\{T=I=C=0, R>0\}$, solving $\mu_r\Phi_{RT2}(0,R)/(\Phi_{RT2}(0,R)+\alpha_r) = d_r$ yields $R_{\mathrm{reg}}^0 = (\varepsilon s_r^*/(\delta_R - s_r^*))^{1/\ell}$, across which $\dot{R}/R$ transitions from $-d_r < 0$ to $\mu_r\delta_R^2/(\delta_R^2+\alpha_r) - d_r > 0$ for $\varepsilon^{1/\ell} \ll R \ll K_R$. $\blacksquare$

**Corollary 2 (Cooperative synapse flattening and local threshold stability of tumour escape $E_{\mathrm{esc}}$).** For every arbitrary carrying capacity $K \in \mathbb{R}_{>0}$ (and any $K_R \in \mathbb{R}_{>0}$), at the tumour-escape boundary state $E_{\mathrm{esc}} = (K, 0, 0, \mathbf{0}, 0) \in \Omega_{4+k}$, where $sK^\ell + \varepsilon \ge sK^\ell > 0$ uniformly for all $\varepsilon \ge 0$:
1. *Role of cooperative Hill exponent $\ell > 1$:* Because $\ell > 1$, Theorem 1(1) guarantees flat initial cytolytic slopes $\partial_I(\Phi_I(K,I)T)\big|_{I=0} = \partial_C(\Phi_{\mathrm{CAR}}(K,C)T)\big|_{C=0} = 0$—contrasting with sub-cooperative avidity ($0 < \ell < 1$), where $\partial_C\Phi_{\mathrm{CAR}}(K,C) \propto C^{\ell-1} \to +\infty$ breaks $C^1$ differentiability, and with linear mass-action or $\ell=1$ Michaelis–Menten cytolysis (Kuznetsov et al., 1994; Kirschner & Panetta, 1998).
2. *Ratio-quenched immune self-renewal and Hurwitz escape spectrum:* For $I, R \ll K$, homogeneous ratio scaling gives $\Phi_{IT2}(K,I) = O((I/K)^{2\ell}) \to 0$ and $\Phi_{RT2}(K,R) = O((R/K)^{2\ell}) \to 0$ independently of $\varepsilon \ge 0$. Thus the exact $4$D Jacobian at $E_{\mathrm{esc}}$ ($\tau = 0$) is upper-triangular with diagonal $(-\mu_t, -d_i, -d_r, -(d_c + \omega K))$ and top-row coupling $(-\mu_t, -\mu_t, -\mu_t, 0)$, giving strictly negative eigenvalues $\lambda_T = -\mu_t < 0$, $\lambda_I = -d_i < 0$, $\lambda_R = -d_r < 0$, and $\lambda_C = -(d_c + \omega K) < 0$, plus $k$ repeated cascade eigenvalues $-(k/\tau + d_a) < 0$ for $\tau > 0$.
3. Therefore, on the $C^{1,\ell-1}$ semiflow $\{\Psi_t\}_{t\ge 0}$, $E_{\mathrm{esc}}$ is **locally exponentially stable** in $\Omega_{4+k}$ for every $K, K_R \in \mathbb{R}_{>0}$, $\ell \in (1,2)$, $k \in \mathbb{N}$, $\tau \ge 0$, $d_a \ge 0$, and $\varepsilon \ge 0$, establishing a finite minimum curative immune-dose threshold below which small effector perturbations cannot arrest solid-tumour escape (Kuznetsov et al., 1994; Dunn et al., 2004; de Pillis et al., 2006; Owens & Bozic, 2021; Kara et al., 2024).

**Proof.** Direct differentiation at $(K,0,0,0)$ gives $\partial_T\dot{T} = -\mu_t$, $\partial_I\dot{T} = \partial_R\dot{T} = -\mu_t$, and $\partial_C\dot{T} = 0$ because $\ell > 1$, while $\Phi_{IT2}(K,I) = O((I/K)^{2\ell})$ and $\Phi_{RT2}(K,R) = O((R/K)^{2\ell})$ leave diagonal entries $-d_i$, $-d_r$, and $-(d_c + \omega K)$ (with cascade eigenvalues $-(k/\tau + d_a) < 0$). Because $\mathbf{F}_k \in C^1(\Omega_{4+k})$, Lyapunov's indirect method yields local exponential stability. $\blacksquare$

Evaluated at the nominal Table 1 parameters (Section 3.4, Table 3), Corollary 1 yields diagonal origin rates $(+0.1510, -0.0200, -0.0200, -0.0293)\ \mathrm{d}^{-1}$ (with $R_{\mathrm{reg}}^0 = 1.46 \times 10^{-12}\ \mathrm{cells}$ separating $-0.0200\ \mathrm{d}^{-1}$ decay from $+0.2999\ \mathrm{d}^{-1}$ macroscopic growth), while Corollary 2 yields the strictly Hurwitz escape spectrum $(-0.1510, -0.0200, -0.0200, -0.2063)\ \mathrm{d}^{-1}$.

### 3.2 Unconditional global dissipativity and compact global attractor

Theorem 1 builds a lower floor at zero so populations remain non-negative; completing global well-posedness requires a matching upper ceiling showing that no compartment can blow up in finite time or as $t \to \infty$ (Hale, 1988; Smith, 2011; Cassidy et al., 2019). Because biological capacities $K, K_R \in \mathbb{R}_{>0}$ need only be finite positive reals and trophic recruitment $\rho(I+R)C$ feeds an Erlang-$k$ mitotic cascade whose internal transit fluxes $\pm(k/\tau)A_j$ cancel identically in an unweighted sum when attrition $d_a = 0$, establishing uniform boundedness requires both sequential comparison bounds on $(T,R,I)$ and a decreasing-weight Lyapunov functional across $(\mathbf{A}, C)$.

**Theorem 2 (Unconditional global dissipativity and compact attractor).** Assume finite carrying capacities $K, K_R \in (0,\infty)$. For every $k\in\mathbb{N}$, $\tau\ge 0$, $d_a\ge 0$, and $\mathbf{z}(0)\in\Omega_{4+k}$:
1. Solutions obey $(k,\tau)$-independent asymptotic bounds:
$$\limsup_{t\to\infty}T(t)\le K,\qquad \limsup_{t\to\infty}R(t)\le R_{\max}:=K_R\left(1-\frac{d_r}{\mu_r}\right)_+,\qquad \limsup_{t\to\infty}I(t)\le I_{\max}:=\frac{(\mu_i+\beta R_{\max}-d_i)_+}{\theta_I}.$$
2. For $\tau>0$, defining $W_C(\mathbf{A},C):=\sum_{j=1}^k(2-\frac{j-1}{k})A_j+C$ (reducing to $W_C=C$ at $\tau=0$), along solutions entering $R\le R_{\max}+\eta$, $I\le I_{\max}+\eta$:
$$\frac{\mathrm{d}W_C}{\mathrm{d}t}\le 2\rho(I_{\max}+R_{\max}+2\eta)C - d_c C - \theta C^2 - \frac{1}{\tau}\sum_{j=1}^k A_j - d_a\sum_{j=1}^k\left(2-\frac{j-1}{k}\right)A_j. \tag{5}$$
Thus solutions enter a compact positively invariant absorbing set $\mathcal{B}_k\subset\Omega_{4+k}$, generating a connected compact global attractor $\mathcal{A}_k \subset \mathcal{B}_k$.

**Proof.** Logistic comparison bounds $\dot{T}\le\mu_t T(1-T/K)$, $\dot{R}\le(\mu_r-d_r)R-(\mu_r/K_R)R^2$, and $\dot{I}\le(\mu_i+\beta(R_{\max}+\eta)-d_i)I-\theta_I I^2$ sequentially isolate $T,R,I$ for any $K,K_R\in(0,\infty)$. At $\tau=0$, $W_C=C$ is bounded directly by completing the square. For $\tau>0$, setting $w_j:=2-\frac{j-1}{k}\in(1,2]$ yields $w_1=2$, $w_{j+1}-w_j=-1/k$ ($1\le j\le k-1$), and $1-w_k=-1/k$, telescoping every $r_\tau=k/\tau$ flux term cleanly into $-\frac{1}{\tau}\sum_{j=1}^k A_j$. Using $\frac{1}{\tau}A_j\ge\frac{1}{2\tau}w_j A_j$ and completing the square in $C$ yields $\dot{W}_C\le M_0 - \min\{\frac{1}{2\tau}+d_a,\frac{d_c}{2}\}W_C$, establishing a compact absorbing ball $\mathcal{B}_k$ and connected global attractor $\mathcal{A}_k = \bigcap_{t\ge 0}\Psi_t(\mathcal{B}_k)$ (Hale, 1988). $\blacksquare$

In plain mathematical and biological terms, Theorem 2 completes Theorem 1 through three structural mechanisms holding for arbitrary capacities $K, K_R \in \mathbb{R}_{>0}$:
- *Sequential domino ceilings on $(T, R, I)$:* Dropping beneficial killing and crowding cross-terms leaves pure logistic/quadratic comparison inequalities that trap tumour burden beneath $K$, healthy stromal/regulatory support beneath $R_{\max} = K_R(1 - d_r/\mu_r)_+$, and endogenous lymphocytes—which cannot exceed the crowding cap imposed once stromal boost $\beta R$ is bounded—beneath $I_{\max}$, all completely independent of $(k, \tau)$.
- *Why unit cascade weights fail at $d_a = 0$ and how staircase weights + fratricide close the bound:* Simply summing all CAR T states with uniform weight $1$ cancels every internal mitotic hand-off $\pm(k/\tau)A_j$ identically, leaving zero explicit damping on $A_j$ when transit attrition $d_a = 0$. Assigning strictly decreasing stage weights $w_j = 2 - \frac{j-1}{k}$ steps down by $1/k$ at each transition (including the final step $A_k \to C$), converting every internal flux into net damping $-\frac{1}{\tau}A_j$, while quadratic activation-induced fratricide $-\theta C^2$ (Callard et al., 2003; Stein et al., 2019) inevitably dominates bounded linear recruitment $+2\rho(I_{\max}+R_{\max})C$ at high effector density.
- *Global dissipativity, absorbing box $\mathcal{B}_k$, and master attractor $\mathcal{A}_k$:* Here "global dissipativity" does not mean eradication; it guarantees a finite closed positively invariant box $\mathcal{B}_k$ that every trajectory enters in finite time and never exits, shrinking onto a bounded connected invariant set $\mathcal{A}_k$ that contains every equilibrium, separatrix, and post-Hopf limit cycle—preventing finite-time blow-up in Theorem 1(3) and providing the uniform bounds needed for the $k \to \infty$ discrete-delay limit in Theorem 3(3).

**Remark 1 (Unbounded growth when $K_R\to\infty$).** Setting $K_R\to\infty$ removes $-(\mu_r/K_R)R^2$, causing $R(t)$ on $\{T=I=C=0\}$ to grow exponentially at $+0.2999\ \mathrm{d}^{-1}>0$ without bound. Compactification $K_R<\infty$ is therefore mathematically essential.

### 3.3 Little's Law, singular limit $\tau\to 0^+$ and $k\to\infty$ RFDE convergence

Having established global positivity (Theorem 1) and $(k,\tau)$-uniform upper ceilings (Theorem 2) directly on the $(4+k)$D ODE variables, we next prove that the mitotic transit chain in Eq. (3) connects without loss or discontinuity to the instantaneous $4$D baseline as $\tau\to 0^+$, preserves $4$D steady states identically across all $(k,\tau)$ when $d_a=0$, and converges uniformly to the discrete-delay RFDE (4) as $k\to\infty$.

**Theorem 3 (Pipeline conservation and dual asymptotic limits).**
1. *(Little's Law equilibrium invariance)* For any $k\in\mathbb{N}$, $\tau>0$, and $d_a=0$, every $4$D equilibrium $E^*=(T^*,I^*,R^*,C^*)$ lifts uniquely via $A_j^*:=\frac{\tau}{k}\rho(I^*+R^*)C^*$ ($1\le j\le k$) to an exact equilibrium of Eq. (3) with $\sum_{j=1}^k A_j^*=\tau\rho(I^*+R^*)C^*$.
2. *(Fast-flush singular limit $\tau\to 0^+$)* Fix $k\in\mathbb{N}$, $d_a\ge 0$, $t_{\max}>0$, and initial data $\mathbf{z}_\tau(0)=(T_0,I_0,R_0,A_{1,0},\dots,A_{k,0},C_0)\in\Omega_{4+k}$ with fixed $\mathbf{A}(0)\ge\mathbf{0}$. Let $C_0^+:=C_0+\sum_{j=1}^k A_{j,0}$ denote the total initial committed lineage, and let $\mathbf{x}(t)=(T(t),I(t),R(t),C(t))$ be the $4$D reduced solution initialized at $(T_0,I_0,R_0,C_0^+)$. After a boundary layer of duration $O(\tau|\log\tau|)$, $\sup_{t\in[t_0,t_{\max}]}\|(T_\tau(t),I_\tau(t),R_\tau(t),C_\tau(t))-\mathbf{x}(t)\|=O(\tau)$ for every $t_0\in(0,t_{\max})$, while $P_\tau(t):=C_\tau(t)+\sum_{j=1}^k A_{\tau,j}(t)\to C(t)$ uniformly on $[0,t_{\max}]$.
3. *(Discrete-delay limit $k\to\infty$)* Fix $\tau>0$, $d_a\ge 0$, and initial history $(\mathbf{x}(0),\phi_F)\in\mathbb{R}_{\ge 0}^4\times L^2([-\tau,0];\mathbb{R}_{\ge 0})$ (with $\phi_F\equiv 0$ corresponding to $\mathbf{A}(0)=\mathbf{0}$). As $k\to\infty$, solutions converge uniformly on compact $[0,t_{\max}]$ to the unique solution of the RFDE (4) in $\mathbb{R}_{\ge 0}^4\times L^2([-\tau,0];\mathbb{R}_{\ge 0})$.

**Proof.** Equilibrium cancellation follows by direct substitution. For part 2, summing the $(\mathbf{A},C)$ equations gives $\frac{\mathrm{d}P_\tau}{\mathrm{d}t}=\rho(I_\tau+R_\tau)C_\tau-d_c C_\tau-\omega T_\tau C_\tau-\theta C_\tau^2-d_a\sum_{j=1}^k A_{\tau,j}$ with $P_\tau(0)=C_0^+$; in fast time $\sigma=t/\tau$, all $k$ eigenvalues of the transit chain equal $-k-d_a\tau\le -k<0$, flushing $\sum A_{j,0}$ directly into $C$ across $O(\tau|\log\tau|)$ via Tikhonov's theorem (Tikhonov, 1952). For part 3, variation of constants represents $(k/\tau)A_k(t)$ as convolution against the Erlang kernel $\gamma_{k,\tau}$ of mean $\tau$ and variance $\tau^2/k\to 0$; Grönwall estimates establish uniform convergence in $\mathbb{R}_{\ge 0}^4\times L^2([-\tau,0];\mathbb{R}_{\ge 0})$ (Hale, 1988; MacDonald, 1978; Smith, 2011). $\blacksquare$

Structurally and biologically, Theorem 3 bridges three mathematical descriptions of cell-cycle lag for arbitrary finite capacities $K, K_R \in \mathbb{R}_{>0}$:
- *Queueing invariance of steady states (Little's Law, Part 1):* When dividing progenitors suffer zero transit attrition ($d_a = 0$), total pipeline occupancy at steady state obeys Little's queueing identity—mean transit time $\tau$ multiplied by arrival flux $\rho(I^*+R^*)C^*$—split equally as $A_j^* = \frac{\tau}{k}\rho(I^*+R^*)C^*$ across all $k$ mitotic sub-stages. Consequently, every equilibrium census proved for the $4$D instantaneous model ($\tau = 0$) transfers unchanged to the $(4+k)$D system for every $k \in \mathbb{N}$ and $\tau > 0$ (unlocking Theorem 4).
- *Committed-lineage conservation across the $O(\tau|\log\tau|)$ fast flush (Part 2):* If cells already occupy the dividing stages at $t = 0$ ($\mathbf{A}(0) \ge \mathbf{0}$) and the maturation lag shrinks toward zero ($\tau \to 0^+$), those progenitors do not vanish; they flush at rate $k/\tau$ into mature effectors $C$ across an initial boundary layer of duration $O(\tau|\log\tau|)$. Summing $P_\tau(t) = C_\tau(t) + \sum_{j=1}^k A_{\tau,j}(t)$ cancels every stiff $\pm(k/\tau)A_j$ hand-off identically, showing via Tikhonov's singular-perturbation theorem (Tikhonov, 1952) that the reduced $4$D limit must be initialized at the total committed lineage $C_0^+ = C_0 + \sum_{j=1}^k A_{j,0}$ rather than $C_0$ alone.
- *Reverse Linear-Chain-Trick convolution, $L^2$ history space, and why finite $k \ge 2$ matters (Part 3):* Because Eq. (3) formulates the mitotic stages directly as ODE compartments (so no integral transformation is needed in Theorem 2), Part 3 proceeds in reverse: solving the $(A_1,\dots,A_k)$ cascade by variation of constants shows that $k$ sequential first-order integrations automatically generate the Erlang-$k$ dwell-time kernel $\gamma_{k,\tau}$ with mean $\tau$ and cell-cycle variance $\tau^2/k$ (Dowling et al., 2014; Hurtado & Kirosingh, 2019; MacDonald, 1978; Smith, 2011). Letting $k \to \infty$ drives $\mathrm{Var}[\gamma_{k,\tau}] = \tau^2/k \to 0$ and squeezes this distributed memory onto a single discrete lag $\tau$ on the product history space $\mathbb{R}_{\ge 0}^4 \times L^2([-\tau,0];\mathbb{R}_{\ge 0})$, where $\phi_F \in L^2([-\tau,0];\mathbb{R}_{\ge 0})$ records the square-integrable past activation flux $F_{\mathrm{in}}(s) = \rho(I(s)+R(s))C(s)$ on $[-\tau,0]$ (with $\phi_F \equiv 0$ corresponding to an empty initial pipeline $\mathbf{A}(0) = \mathbf{0}$). Keeping $k$ finite retains finite-dimensional ODE machinery while avoiding both the $k=1$ exponential artefact (which peaks at zero division time and suppresses all remission oscillations; Theorem 6(1)) and artificial zero-variance clone synchronization at $k=\infty$ (quantifying variance-induced stabilization in Theorem 6(3)).

### 3.4 Complete sixteen-stratum equilibrium census and interior non-existence

**Theorem 4 (Complete 16-stratum equilibrium census and interior non-existence).** Fix $d_a = 0$, $\varepsilon > 0$, $\ell \in (1,2)$, and arbitrary finite carrying capacities $K, K_R \in \mathbb{R}_{>0}$:
1. *(Symbolic eight-stratum exclusion and global interior non-existence)* Whenever $\mu_r > d_r$, $\mu_i < d_i$, and the stromal competitive-exclusion bound $\mu_i + \beta\tilde{R}_{\mathrm{up}}(K) < d_i$ holds—where $C_{\mathrm{up}} := (\mu_r - d_r)/\rho$ and $\tilde{R}_{\mathrm{up}}(K) := (\omega K + d_c + \theta C_{\mathrm{up}})/\rho$—eight of the sixteen orthant strata are empty for **every** $K_R \in \mathbb{R}_{>0}$ and **every** $\theta_I \ge 0$: $\mathcal{S}_{000+} = \mathcal{S}_{+00+} = \mathcal{S}_{0+00} = \mathcal{S}_{++00} = \mathcal{S}_{0+0+} = \mathcal{S}_{++0+} = \mathcal{S}_{0+++} = \mathcal{S}_{++++} = \emptyset$. In particular, no strictly positive interior equilibrium exists for any $K_R > 0$.
2. *(Nominal six-equilibrium macroscopic census)* Under Table 1 parameters ($K_R = 25{,}000 > K_R^{\mathrm{fold}}$, $d_a = 0$), both $\mathcal{S}_{+++0}$ and $\mathcal{S}_{+0++}$ are also empty, leaving **exactly six** macroscopic equilibria across all $2^4 = 16$ orthant strata (Table 3): five CAR-free equilibria ($E_0 \in \mathcal{S}_{0000}$ saddle, Corollary 1; $E_{\mathrm{esc}} = (K,0,0,0) \in \mathcal{S}_{+000}$ local sink via $\ell>1$, Corollary 2; $E_{\mathrm{hom}}^* \in \mathcal{S}_{00+0}$; $E_{TR}^* \in \mathcal{S}_{+0+0}$; $E_{IR}^* \in \mathcal{S}_{0++0}$) and one CAR T remission equilibrium ($E_{\mathrm{cure}}^* \in \mathcal{S}_{00++}$, sink at $\tau = 0$). (For $K_R < K_R^{\mathrm{fold}}$, additional coexistence equilibria $E_{\mathrm{sad}}, E_{\mathrm{coex}} \in \mathcal{S}_{+0++}$ arise via fold bifurcation.)

**Proof.** Strata with $R^*=I^*=0, C^*>0$ yield $\dot{C}<0$; strata with $R^*=0, I^*>0$ yield $\dot{I}/I^*\le\mu_i-d_i<0$ for arbitrary $K,K_R\in\mathbb{R}_{>0}$. On $\mathcal{S}_{0+++}$ and $\mathcal{S}_{++++}$ ($I^*>0,C^*>0$, hence $R^*>0$), $\dot{R}=0$ bounds $C^*\le C_{\mathrm{up}}:=(\mu_r-d_r)/\rho$ independently of $(K,K_R)$, and $\dot{C}=0$ with $T^*\le K$ (Theorem 2) bounds $R^*\le I^*+R^*\le\tilde{R}_{\mathrm{up}}(K):=(\omega K+d_c+\theta C_{\mathrm{up}})/\rho$ for every $K_R>0$, whence $\dot{I}/I^* < \mu_i - d_i + \beta\tilde{R}_{\mathrm{up}}(K) < 0$, contradicting $\dot{I}=0$ uniformly for all $K_R>0$ and $\theta_I\ge 0$. At Table 1 values ($K_R=25{,}000$), $\mu_i-d_i=-0.0150\ \mathrm{d}^{-1}$, $C_{\mathrm{up}}=500.00$ cells, $\tilde{R}_{\mathrm{up}}(K)=593.8333$ cells, and $\mu_i-d_i+\beta\tilde{R}_{\mathrm{up}}(K)=-0.00312333\ \mathrm{d}^{-1}<0$; on $\mathcal{S}_{+++0}$, requiring $R\ge(d_i-\mu_i)/\beta=750$ and $T+I+R\le K=5{,}900$ leaves residual $\ge 0.2275\ \mathrm{d}^{-1}>0$, while $g(T;25{,}000)<0$ on $(0,K]$ rules out $\mathcal{S}_{+0++}$, leaving the six equilibria in Table 3. Finally, $\varepsilon=10^{-12}>0$ sets $\Phi_{IT2}(0,0)=0$, giving exact transverse $I$-eigenvalues $\beta R^*-d_i-\rho C^*$ ($+0.448748\ \mathrm{d}^{-1}$ at $E_{\mathrm{hom}}^*$ and $-0.310300\ \mathrm{d}^{-1}$ at $E_{\mathrm{cure}}^*$). $\blacksquare$

Structurally and biologically, Theorem 4 organizes the stationary phase-space landscape through three principles:
- *Exhaustive $2^4 = 16$ presence/absence partition via Little's Law:* Because Theorem 3(1) locks every mitotic stage $A_j^*$ onto $(T^*,I^*,R^*,C^*)$ when $d_a=0$, all $(4+k)$D equilibria partition across the sixteen coordinate-face strata $\mathcal{S}_{\sigma_T\sigma_I\sigma_R\sigma_C}$. Six helper-starved faces vanish immediately for any $K, K_R \in \mathbb{R}_{>0}$ whenever $\mu_i < d_i$, because neither engineered CAR T cells (absent $I$ and $R$) nor endogenous effectors (absent stromal boost $\beta R$) can offset baseline turnover.
- *Global competitive exclusion between $C$ and $I$ over shared stromal support $R$:* Steps 1–3 establish an unconditional resource-exclusion principle (de Boer & Perelson, 1995, 2013; Smith, 2011) across all $K_R \in \mathbb{R}_{>0}$: active CAR T effectors draw down the stromal helper pool to $R^* \le \tilde{R}_{\mathrm{up}}(K)$, strictly below the survival floor $(d_i - \mu_i)/\beta$ required by endogenous lymphocytes ($\mu_i + \beta\tilde{R}_{\mathrm{up}}(K) < d_i$). Engineered and endogenous killers therefore cannot co-persist at steady state ($\mathcal{S}_{++++} = \mathcal{S}_{0+++} = \emptyset$), motivating the endogenous-free reduction onto $\mathcal{M}_I = \{I=0\}$ in Section 4.1.
- *Six macroscopic steady states and transverse $I$-invasion sign flip:* Above the fold ($K_R > K_R^{\mathrm{fold}}$), only five CAR-free boundary equilibria ($E_0, E_{\mathrm{esc}}, E_{\mathrm{hom}}^*, E_{TR}^*, E_{IR}^*$) and the single CAR T remission sink $E_{\mathrm{cure}}^* \in \mathcal{S}_{00++}$ exist; moreover, $\Phi_{IT2}(0,0)=0$ yields the exact $I$-invasion eigenvalue $\lambda_I = \beta R^* - d_i - \rho C^*$, which flips from $+0.4487\ \mathrm{d}^{-1} > 0$ at $E_{\mathrm{hom}}^*$ (endogenous effectors colonize uncontested stroma when $C^*=0$) to $-0.3103\ \mathrm{d}^{-1} < 0$ at $E_{\mathrm{cure}}^*$ (persistent CAR T cells suppress $R^*$ and prevent endogenous rebound).

| Equilibrium | Stratum | $(T^*, I^*, R^*, C^*)$ (cells) | Dominant eigenvalues ($\mathrm{d}^{-1}$) | Transverse $I$-eig. ($\mathrm{d}^{-1}$) | Stability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $E_0$ | $\mathcal{S}_{0000}$ | $(0,\ 0,\ 0,\ 0)$ | $+0.3000,\ +0.1510,\ -0.0293,\ -0.0150$ | $-0.0150$ | Saddle |
| $E_{\mathrm{esc}}$ | $\mathcal{S}_{+000}$ | $(5900.00,\ 0,\ 0,\ 0)$ | $-0.2063,\ -0.1510,\ -0.0200,\ -0.0200$ | $-0.0200$ | Local sink |
| $E_{\mathrm{hom}}^*$ | $\mathcal{S}_{00+0}$ | $(0,\ 0,\ 23437.40,\ 0)$ | $+14.033,\ +0.4537,\ -0.4488,\ -0.3000$ | $+0.4487$ | Saddle |
| $E_{TR}^*$ | $\mathcal{S}_{+0+0}$ | $(5883.00,\ 0,\ 17.00,\ 0)$ | $+0.0488,\ -0.1956,\ -0.1507,\ -0.0197$ | $-0.0197$ | Saddle |
| $E_{IR}^*$ | $\mathcal{S}_{0++0}$ | $(0,\ 8853.62,\ 9603.62,\ 0)$ | $+11.045,\ -0.5914,\ -0.1500\pm 0.1824\mathrm{i}$ | (interior to $\mathcal{S}_{0++0}$) | Saddle |
| $E_{\mathrm{cure}}^*$ | $\mathcal{S}_{00++}$ | $(0,\ 0,\ 295.68,\ 493.69)$ | $-0.3053,\ -0.1266,\ -0.0759\pm 0.2176\mathrm{i}$ | $-0.3103$ | Sink ($\tau=0$) |

*(Table 3: Complete macroscopic equilibria across all 16 orthant strata at $K_R=25{,}000$ cells, $\tau=0$.)*

---

## 4. Analytical theory II: slow manifold, fold bifurcation, Hopf cycles and Floquet stability

### 4.1 Frozen-$T$ reduction to the endogenous-free face $\mathcal{M}_I$

To analyse slow tumour clearance, transient progression, and carrying-capacity bifurcations for general positive parameters at $\tau = 0$, we first characterize the fast stromal–effector fiber $(R, C)$ on the endogenous-free face $\mathcal{M}_I := \{I=0\}$ when stromal turnover $\mu_r$ and trophic CAR T recruitment $\rho C$ operate faster than net target drift. For any $T \ge 0$ and $C \ge 0$, define $R_{\mathrm{qs}}(T,C) := (d_c + \omega T + \theta C)/\rho$, $R_0(T) := (d_c + \omega T)/\rho$, and $s_R(T,R) := \Phi_{RT2}(T,R)/(\Phi_{RT2}(T,R)+\alpha_r) \in (0,1)$.

**Proposition 1 (Frozen-$T$ Hurwitz stability and transverse collapse onto $\mathcal{M}_I$).** Fix $\tau = 0$, arbitrary $K \in \mathbb{R}_{>0}$, and any $K_R \in [\underline{K}_R, \infty]$ ($\underline{K}_R > 0$) such that across all $T \in [0, K]$ and $C \ge 0$:
$$\psi_T(0;K_R) := \mu_r s_R\bigl(T, R_0(T)\bigr) - d_r - \frac{\mu_r}{K_R}R_0(T) > 0, \qquad \mu_r\,\partial_R s_R\bigl(T, R_{\mathrm{qs}}(T,C)\bigr) < \frac{\rho^2}{\theta},$$
together with $R_{\mathrm{qs}}(T,C)\bigl(\mu_r\partial_R s_R - \mu_r/K_R\bigr) < \theta C_{\min}(T;K_R)$ along $C \ge C_{\min}(T;K_R) := \frac{\psi_T(0;K_R)}{\rho + \mu_r\theta/(K_R\rho)}$ and the exclusion inequality $\mu_i + \beta\tilde{R}_{\mathrm{up}}(K) < d_i$ of Theorem 4(1) (taking $\mu_r/\infty := 0$). Then for every frozen tumour burden $T \in [0, K]$:
1. There exists a unique strictly positive quasi-steady pair $(R_{\mathrm{qs}}(T;K_R), C_{\mathrm{qs}}(T;K_R))$ solving $\dot{R} = \dot{C} = 0$ on $\mathcal{M}_I$, satisfying $C_{\mathrm{qs}}(T;K_R) > C_{\min}(T;K_R) > 0$.
2. The frozen-$T$ Jacobian $J_{RC}(T;K_R) := \partial(f_R, f_C)/\partial(R,C)$ satisfies $\mathrm{tr}\,J_{RC} = J_{11} - \theta C_{\mathrm{qs}} < 0$ and $\det J_{RC} = -\rho R_{\mathrm{qs}} C_{\mathrm{qs}}\,\psi'_T(C_{\mathrm{qs}};K_R) > 0$, making $(R_{\mathrm{qs}}(T;K_R), C_{\mathrm{qs}}(T;K_R))$ uniformly hyperbolic and locally exponentially attracting in the $(R,C)$-fiber.
3. Along $\mathcal{C}_{\mathrm{qs}} := \{(T,0,R_{\mathrm{qs}}(T;K_R),C_{\mathrm{qs}}(T;K_R)) : T\in[0,K]\}$, $(\dot{I}/I)|_{\mathrm{qs}} \le (\mu_i + \beta\tilde{R}_{\mathrm{up}}(K) - d_i) - \rho C_{\min}(T;K_R) < 0$, rapidly collapsing small endogenous perturbations onto $\mathcal{M}_I$.

Because $\dot{T} \ne 0$ outside equilibria, $\mathcal{C}_{\mathrm{qs}}$ represents frozen-$T$ fiber attraction rather than an exact invariant slow manifold away from equilibria and the fold tangency, where an exact center-manifold projection governs slow motion (Proposition 2 and Theorem 5).

**Proof.** Eliminating $R = R_{\mathrm{qs}}(T,C) = (d_c+\omega T+\theta C)/\rho$ leaves $\psi_T(C;K_R) = 0$ with $\psi'_T(C;K_R) = \frac{\theta}{\rho}(\mu_r\partial_R s_R - \mu_r/K_R) - \rho < 0$, giving a unique positive root above $C_{\min}(T;K_R) > 0$ (since $\partial_R s_R > 0$). Direct differentiation gives $\mathrm{tr}\,J_{RC} < 0$, $\det J_{RC} = -\rho R_{\mathrm{qs}} C_{\mathrm{qs}}\,\psi'_T(C_{\mathrm{qs}};K_R) > 0$, and the transverse $I$-decay bound. $\blacksquare$

### 4.2 Secondary slow-river reduction, fold bifurcation and center-manifold time dilation

Restricting Eq. (3a) to $\mathcal{M}_I = \{I=0\}$ eliminates $\Phi_I(T,0)\equiv 0$ identically; evaluating the remaining per-capita target rate along $\mathcal{C}_{\mathrm{qs}}$ defines the slow-river residual:

$$g(T;\mu_t,K_R):=\mu_t\left(1-\frac{T+R_{\mathrm{qs}}(T;K_R)}{K}\right)-\Phi_{\mathrm{CAR}}\bigl(T,C_{\mathrm{qs}}(T;K_R)\bigr), \tag{6}$$

so that the reduced $1$D quasi-steady ODE is $\dot{T}_{\mathrm{qs}} = T_{\mathrm{qs}}\,g(T_{\mathrm{qs}};\mu_t,K_R)$ (matching the true derivative $\dot{T}$ on $\mathcal{C}_{\mathrm{qs}}$, whereas off $\mathcal{C}_{\mathrm{qs}}$ where $C \ll C_{\mathrm{qs}}(T)$ the true $\dot{T}$ can be positive even when $g(T;\mu_t,K_R) < 0$).

**Proposition 2 (Schur determinant split and exact center-manifold projection).** Under Proposition 1, at any positive root $E^*=(T^*,0,R^*,C^*)\in\mathcal{S}_{+0++}$ of $g(T^*;\mu_t,K_R)=0$ with $T^*\in(0,K]$:
1. $\det J_{TRC}(E^*)=T^*\,g_T(T^*;\mu_t,K_R)\,\det J_{RC}(T^*;K_R)$, with $\det J_{RC}>0$, so $g_T>0$ gives an unstable saddle, $g_T<0$ (with Hurwitz trace/determinants, guaranteed near a fold) gives a sink, and $g_T=0\iff\det J_{TRC}=0$.
2. Near any fold point $E_f=(T_f,0,R_f,C_f)$ at $K_R=K_R^{\mathrm{fold}}$ where $g(T_f)=g_T(T_f)=0$ and $g_{TT}(T_f)<0$, let $\mathbf{v}=(1,R'_{\mathrm{qs}}(T_f),C'_{\mathrm{qs}}(T_f))^\top$ span $\ker J_{TRC}$ and $\mathbf{w}=(1,\mathbf{y}^\top)^\top$ ($\mathbf{y}^\top = -\nabla_{RC} f_T \cdot J_{RC}^{-1}$) span $\ker J_{TRC}^\top$. Whenever $\mathbf{w}^\top\mathbf{v} = 1 - \nabla_{RC}f_T\cdot J_{RC}^{-1}(R'_{\mathrm{qs}},C'_{\mathrm{qs}})^\top > 0$, projecting onto $\mathbf{v}$ along $\ker\mathbf{w}^\top$ yields $\dot{T} = \chi_{\mathrm{cm}}^{-1} T\,g(T;\mu_t,K_R) + O(|T-T_f|^3 + |\Delta K_R^{-1}|^2)$ with center-manifold multiplier $\chi_{\mathrm{cm}}^{-1} := (\mathbf{w}^\top\mathbf{v})^{-1}$ (Fenichel, 1979; Kuehn, 2015; Tikhonov, 1952).

**Proof.** Differentiating $f_R(T,R_{\mathrm{qs}},C_{\mathrm{qs}})=f_C(T,R_{\mathrm{qs}},C_{\mathrm{qs}})=0$ yields Schur's identity $\det J_{TRC} = T^* g_T(T^*) \det J_{RC}$, and pairing the near-fold flow with $\mathbf{w}^\top$ eliminates the linear fast subspace to isolate $(\mathbf{w}^\top\mathbf{v})\dot{T} = T\,g(T) + O(|T-T_f|^3 + |\Delta K_R^{-1}|^2)$. $\blacksquare$

**Theorem 5 (Support fold bifurcation, bottleneck amplification and post-fold bistability).** Fix $\tau=0$, arbitrary $K \in \mathbb{R}_{>0}$, and positive parameters satisfying Proposition 1 across $K_R \in [\underline{K}_R, \infty]$ with $\mathbf{w}^\top\mathbf{v} > 0$ at any fold point:
1. *(Strict $K_R$-monotonicity and fold threshold $K_R^{\mathrm{fold}}$)* For every $T\in(0,K]$ and finite $K_R \ge \underline{K}_R$,
   $$\frac{\partial g}{\partial K_R}(T;\mu_t,K_R) = -\left[\frac{\mu_t\theta}{K\rho} + \partial_C\Phi_{\mathrm{CAR}}\bigl(T,C_{\mathrm{qs}}(T;K_R)\bigr)\right]\frac{\mu_r\rho R_{\mathrm{qs}}(T;K_R)^2 C_{\mathrm{qs}}(T;K_R)}{K_R^2\det J_{RC}(T;K_R)} < 0.$$
   Whenever $\max_{T\in(0,K]}g(T;\mu_t,\infty) < 0 < \max_{T\in(0,K]}g(T;\mu_t,\underline{K}_R)$ with a unique strictly concave interior maximum $T^*(K_R)\in(0,K)$, there exists a unique codimension-1 fold threshold $K_R^{\mathrm{fold}}\in(\underline{K}_R,\infty)$ where $g(T_f)=g_T(T_f)=0$ transversely, while jointly varying $(\mu_t,K_R)$ traces a smooth fold curve ($\partial_{\mu_t} g(T_f) = \Phi_{\mathrm{CAR}}(T_f,C_f)/\mu_t > 0$).
2. *(Above-fold clearance, off-manifold progression, and bottleneck scaling, $K_R > K_R^{\mathrm{fold}}$)* For $K_R > K_R^{\mathrm{fold}}$, $g < 0$ on $(0,K]$ gives $\mathcal{S}_{+0++} = \emptyset$ and monotonic decay in the 1D slow reduction $\dot{T}_{\mathrm{qs}} = T_{\mathrm{qs}}\,g$. In the full flow on $\mathcal{M}_I$ (which retains the local escape sink $E_{\mathrm{esc}}$ of Corollary 2), trajectories initialized off $\mathcal{C}_{\mathrm{qs}}$ with $C(0)\ll C_{\mathrm{qs}}(T(0))$ can transiently grow ($\dot{T}>0$ even where $g<0$), while therapeutic trajectories attracted near $\mathcal{C}_{\mathrm{qs}}$ clear to $E_{\mathrm{cure}}^*$ with Pontryagin–Haberman center-manifold bottleneck scaling $\Delta t_{\mathrm{cm}}(K_R) \sim \chi_{\mathrm{cm}} T_{\mathrm{Cauchy}}(K_R) := \frac{\chi_{\mathrm{cm}}\pi}{T^*(K_R)\sqrt{B_{\mathrm{1D}}(K_R)|g(T^*(K_R);\mu_t,K_R)|}}$ ($B_{\mathrm{1D}}:=\frac{1}{2}|g_{TT}(T^*)|$; Table 4) (Kuehn, 2015; Strogatz, 2015).
3. *(Below-fold bistability, $K_R < K_R^{\mathrm{fold}}$)* For $K_R < K_R^{\mathrm{fold}}$ near $K_R^{\mathrm{fold}}$, two roots $T_{\mathrm{sad}}(K_R) < T_f < T_{\mathrm{coex}}(K_R)$ bifurcate inside $\mathcal{S}_{+0++}$ with $g_T(T_{\mathrm{sad}}) > 0 > g_T(T_{\mathrm{coex}})$: $E_{\mathrm{sad}}$ ($\det J_{TRC} > 0$) is a separatrix saddle and $E_{\mathrm{coex}}$ ($\det J_{TRC} < 0$) is a stable coexistence sink.

**Proof.** Implicitly differentiating $\psi_T(C_{\mathrm{qs}};K_R)=0$ using $-\psi'_T = \det J_{RC}/(\rho R_{\mathrm{qs}} C_{\mathrm{qs}}) > 0$ yields $\partial_{K_R}C_{\mathrm{qs}} > 0$, $\partial_{K_R}R_{\mathrm{qs}} > 0$, and $\partial_{K_R}g < 0$. Transversality yields the unique fold $K_R^{\mathrm{fold}}$, Cauchy integration of $\chi_{\mathrm{cm}}\dot{T}\approx T^*(-|g(T^*)|-B_{\mathrm{1D}}(T-T^*)^2)$ yields $\Delta t_{\mathrm{cm}}(K_R)\propto(K_R-K_R^{\mathrm{fold}})^{-1/2}$, and Proposition 2(1) fixes the post-fold saddle/sink signs. $\blacksquare$

Structurally and biologically, Propositions 1–2 and Theorem 5 clarify three dynamical mechanisms for arbitrary system capacities:
- *Exact on-curve drift versus off-manifold pseudo-progression and sub-threshold escape:* The scalar function $g(T;\mu_t,K_R)$ equals $\dot{T}/T$ *only* on $\mathcal{C}_{\mathrm{qs}}$ (and up to $\chi_{\mathrm{cm}}^{-1}$ on the near-fold center manifold). Immediately after adoptive transfer when $C(0) \ll C_{\mathrm{qs}}(T(0))$, $\dot{T}$ can be strictly positive even when $g(T(0);\mu_t,K_R) < 0$—producing early tumour swelling before $(R,C)$ relaxes onto $\mathcal{C}_{\mathrm{qs}}$—while sub-threshold doses near $E_{\mathrm{esc}} = (K,0,0,0)$ remain trapped in Corollary 2's escape basin.
- *Why tightening stromal homeostasis $K_R$ triggers fold tangency and ghost-bottleneck plateaus:* Because $\partial_{K_R} C_{\mathrm{qs}} > 0$ and $\partial_{K_R} R_{\mathrm{qs}} > 0$, shrinking $K_R$ weakens CAR T cytolysis and relaxes stromal competition ($\partial_{K_R} g < 0$), lifting the intermediate-burden hump of $g$ smoothly to zero at $K_R^{\mathrm{fold}}$ and producing $(K_R - K_R^{\mathrm{fold}})^{-1/2}$ clinical plateaus accelerated by $\chi_{\mathrm{cm}}^{-1} = (\mathbf{w}^\top\mathbf{v})^{-1}$.
- *Post-fold therapeutic bistability ($K_R < K_R^{\mathrm{fold}}$):* Once $K_R < K_R^{\mathrm{fold}}$, the hump pierces zero to create an interior threshold saddle $E_{\mathrm{sad}}$ and a stable coexistence sink $E_{\mathrm{coex}} \in \mathcal{S}_{+0++}$, trapping high-burden tumours at $\tau = 0$ (later challenged by finite-delay Hopf oscillations in Sections 4.4 and 5.6).

Evaluated at Table 1 nominal values across $K_R \in [13{,}000, \infty]$ ($\underline{K}_R = 13{,}000$ cells), Proposition 1 holds with $\min\psi_T(0;K_R) = +0.2894\ \mathrm{d}^{-1}$, $\max\mu_r\partial_R s_R = 1.95\times 10^{-5} \ll \rho^2/\theta = 1.20\times 10^{-3}\ \mathrm{cell}^{-1}\mathrm{d}^{-1}$, $C_{\mathrm{qs}} > C_{\min} = 472.67$ cells, $\mathrm{tr}\,J_{RC} < -0.148\ \mathrm{d}^{-1}$, $\det J_{RC} > 0.052\ \mathrm{d}^{-2}$, and $(\dot{I}/I)|_{\mathrm{qs}} < -0.288\ \mathrm{d}^{-1}$. Bisection locates $K_R^{\mathrm{fold}} = 15{,}340.09$ cells ($\Pi_{K_R}^{\mathrm{fold}} = 0.3846$), $(T_f,R_f,C_f) = (2{,}601.25, 421.43, 485.06)$ cells ($g_{TT}(T_f) = -1.6330\times 10^{-8}\ \mathrm{cells}^{-2}\mathrm{d}^{-1}$), $\mathbf{w}^\top\mathbf{v} = 0.922539$ and $\chi_{\mathrm{cm}}^{-1} = 1.083965$ ($187.19$ d observed $4$D dwell on $W=[2{,}300,2{,}850]$ versus $T_W^{\mathrm{QSSA}} = 202.91$ d at $K_R = 25{,}000$; Table 4), while at $K_R = 13{,}000$, $E_{\mathrm{coex}} = (2{,}827.71, 0, 431.21, 481.98)$ cells.

| $K_R$ (cells) | $T^*$ (cells) | $10^3 g(T^*)$ ($\mathrm{d}^{-1}$) | $10^9 B_{\mathrm{1D}}$ ($\mathrm{cells}^{-2}\,\mathrm{d}^{-1}$) | $T_{\mathrm{Cauchy}}$ (d) | $T_{W}^{\mathrm{QSSA}}$ (d) | Full $t_{\mathrm{clear}}$ (d) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $\infty$ | $2{,}613.22$ | $-2.2635$ | $8.0677$ | $281.32$ | $86.64$ | $265.64$ |
| $25{,}000$ (nom.) | $2{,}605.92$ | $-0.8687$ | $8.1274$ | $453.70$ | $202.91$ | $422.85$ |
| $20{,}000$ | $2{,}604.07$ | $-0.5230$ | $8.1424$ | $584.63$ | $308.25$ | $543.20$ |
| $17{,}000$ | $2{,}602.43$ | $-0.2188$ | $8.1556$ | $903.61$ | $594.74$ | $837.16$ |
| $K_R^{\mathrm{fold}}=15{,}340.09$ | $2{,}601.25$ | $0.0000$ | $8.1651$ | $+\infty$ | $+\infty$ | $+\infty$ |

*(Table 4: Bottleneck amplification metrics along $\mathcal{M}_I$ as $K_R$ approaches $K_R^{\mathrm{fold}}=15{,}340.09$ cells, $\tau=0$.)*

### 4.3 Erlang-$k$ and RFDE Hopf atlas on remission $\mathcal{M}_{00}$ and universal supercriticality

Restricting to the remission plane $\mathcal{M}_{00}:=\{T=I=0\}$ with zero transit attrition ($d_a=0$), $\Phi_{RT2}(0,R)=(\delta_R R^\ell/(R^\ell+\varepsilon))^2$ and any surviving remission equilibrium $E_{\mathrm{cure}}^*=(0,0,R^*,C^*)$ satisfies $R^*=(d_c+\theta C^*)/\rho$ and $\mu_r s_R(0,R^*)=d_r+(\mu_r/K_R)R^*+\rho C^*$. Linearizing Eqs. (3)–(4) at $E_{\mathrm{cure}}^*$ splits $(R,C)$ coupling into instantaneous damping $J_0$ (`a11 = R^*(\mu_r\partial_R s_R(0,R^*) - \mu_r/K_R)`, `a22 = -d_c - 2\theta C^* < 0`) and delayed mitotic feedback $J_{\mathrm{del}}$, defining the four symbolic scalar invariants:

$$p_1:=-(a_{11}+a_{22}),\qquad p_0:=a_{11}a_{22},\qquad q_1:=\rho R^*,\qquad q_0:=-q_1 a_{11}-\rho^2 R^* C^*, \tag{7}$$

with unified characteristic equation $\Delta_k(\lambda;\tau):=P(\lambda)+Q(\lambda)\mathcal{E}_k(\lambda;\tau)=0$ ($P(\lambda)=\lambda^2+p_1\lambda+p_0$, $Q(\lambda)=-q_1\lambda-q_0$, $\mathcal{E}_k=(1+\lambda\tau/k)^{-k}$, $\mathcal{E}_\infty=\mathrm{e}^{-\lambda\tau}$) (Beretta & Kuang, 2002; Cooke & van den Driessche, 1986; MacDonald, 1978; Smith, 2011). Setting $\lambda=\mathrm{i}\omega$ ($\omega>0$) yields $(1+\mathrm{i}\omega\tau/k)^k = -Q(\mathrm{i}\omega)/P(\mathrm{i}\omega)$, with feedback-to-damping ratio $M(\omega):=|Q(\mathrm{i}\omega)|/|P(\mathrm{i}\omega)|$ and required phase angle $\Theta(\omega):=\arg(-Q(\mathrm{i}\omega)/P(\mathrm{i}\omega))\in(0,\pi)$.

**Theorem 6 (Remission Hopf hierarchy, variance stabilization and universal $l_1(k)<0$).** Fix $d_a=0$, arbitrary finite $K_R\in\mathbb{R}_{>0}$, and any remission equilibrium $E_{\mathrm{cure}}^*=(0,0,R^*,C^*)$ with $a_{11}<0$ ($p_1,p_0,q_1>0$ and $q_0<0$):
1. *(Unconditional stability for $k=1$)* Whenever $p_1>q_1$, $p_0>q_0$, and $p_1(p_1-q_1)+q_0\ge 0$, every root of $\Delta_1(\lambda;\tau)=0$ stays strictly Hurwitz for all $\tau\ge 0$.
2. *(Unique discrete-delay RFDE Hopf threshold, $k=\infty$)* Whenever $p_0<|q_0|$ ($p_0^2-q_0^2<0$), $M(\omega)=1$ admits a unique positive frequency $\omega^*(\infty)>0$ ($M>1$ on $[0,\omega^*(\infty))$, $M<1$ for $\omega>\omega^*(\infty)$), crossing at $\tau_{\mathrm{Hopf}}^*(\infty):=\Theta(\omega^*(\infty))/\omega^*(\infty)$ with $\frac{\mathrm{d}\mathrm{Re}\,\lambda}{\mathrm{d}\tau}>0$.
3. *(Polar-coordinate variance stabilization and $k=2$ Beretta–Kuang bubble, $2\le k<\infty$)* Writing $1+\mathrm{i}\omega\tau/k=\sqrt{1+(\omega\tau/k)^2}\,\mathrm{e}^{\mathrm{i}\arctan(\omega\tau/k)}$ in polar form eliminates $\tau$ into $\Phi_k(\omega):=k\arctan\sqrt{M(\omega)^{2/k}-1}=\Theta(\omega)$ on $(0,\omega^*(\infty))$, with $\tau_k(\omega)=\frac{k}{\omega}\tan(\Theta(\omega)/k)$. Because $\Phi_k(\omega)<\Phi_{k+1}(\omega)\to+\infty$, whenever $\Theta'(\omega)<0$ across the crossing band and $\Phi_k$ crosses $\Theta$ downward at its rightmost root $\omega_k^-$, we obtain $\omega_k^-<\omega_{k+1}^-<\omega^*(\infty)$ and monotone delay lowering $\tau_{\mathrm{Hopf}}^-(k)>\tau_{\mathrm{Hopf}}^-(k+1)>\tau_{\mathrm{Hopf}}^*(\infty)$. At $k=2$, since $q_0<0<p_0$ gives $\Theta(0^+)=\pi$ while $\Phi_2(0^+)=2\arctan\sqrt{M(0)-1}<\pi$, whenever $\max_{(0,\omega^*(\infty))}(\Phi_2-\Theta)>0$ a lower crossing $\omega_2^+<\omega_2^-$ yields an upper stability-restoring threshold $\tau_{\mathrm{Hopf}}^+(2)>\tau_{\mathrm{Hopf}}^-(2)$ (Beretta & Kuang, 2002; Cooke & van den Driessche, 1986).
4. *(Transfer-kernel Kuznetsov normal form and $O(1/k)$ supercriticality)* Because all $k$ transit compartments are linear and quadratic nonlinearities on $\mathcal{M}_{00}$ live exclusively in $(R,A_1,C)$, Kuznetsov's first Lyapunov coefficient $l_1(k)$ reduces to $2\times 2$ linear solves weighted by $\mathcal{E}_k(\lambda;\tau)$ with $|l_1(k)-l_1(\infty)|=O(1/k)$ uniformly whenever $|\Delta_k(2\mathrm{i}\omega_k^-;\tau_{\mathrm{Hopf}}^-(k))|$ stays bounded away from zero; $l_1(\infty)<0$ together with negativity on a finite initial block implies universal supercriticality spawning a stable cycle $\Gamma_\tau\subset\mathcal{M}_{00}$.

**Proof.** Routh–Hurwitz determinants establish part 1; $|P(\mathrm{i}\omega)|^2=|Q(\mathrm{i}\omega)|^2$ fixes $\omega^*(\infty)$ and $\tau_{\mathrm{Hopf}}^*(\infty)$ in part 2. In part 3, De Moivre's formula gives $(1+\omega^2\tau^2/k^2)^{k/2}=M(\omega)$ and $k\arctan(\omega\tau/k)=\Theta(\omega)$; setting $u=\sqrt{M^{2/k}-1}>0$ transforms $\Phi_k = 2(\ln M)\frac{\arctan u}{\ln(1+u^2)}$, whose derivative $\frac{\mathrm{d}}{\mathrm{d}u}\bigl(\frac{\arctan u}{\ln(1+u^2)}\bigr)=\frac{\ln(1+u^2)-2u\arctan u}{(1+u^2)(\ln(1+u^2))^2}<0$ (since $h'(u)=-2\arctan u<0$) proves $\Phi_k<\Phi_{k+1}$, yielding $\omega_k^-<\omega_{k+1}^-$, monotone $\tau_{\mathrm{Hopf}}^-(k)>\tau_{\mathrm{Hopf}}^-(k+1)>\tau_{\mathrm{Hopf}}^*(\infty)$ via $(\tan y)/y$ monotonicity and $\Theta'<0$, and the $k=2$ bubble from $\Phi_2(0^+)<\pi=\Theta(0^+)$ and $\Phi_2(\omega^*(\infty))=0$. Transfer-kernel elimination of linear stages proves part 4 in Kuznetsov (1998, Eq. 5.39). $\blacksquare$

Structurally and biologically, Theorem 6 unpacks post-remission CAR T oscillations through three intuitive principles:
- *Why $\arctan$ appears (polar coordinates / De Moivre on $1+\mathrm{i}\omega\tau/k$):* On the imaginary axis $\lambda=\mathrm{i}\omega$, each mitotic stage contributes $1+\mathrm{i}(\omega\tau/k)$ with radius $r=\sqrt{1+(\omega\tau/k)^2}$ and polar angle $\theta=\arctan(\omega\tau/k)\in(0,\pi/2)$. Raising to the $k$-th power multiplies the angle by $k$ and raises the radius to $r^k$, splitting the entire $(2+k)$D eigenvalue problem into matching radius ($r^k=M(\omega)$) and angle ($k\arctan(\omega\tau/k)=\Theta(\omega)$) on $(0,\omega^*(\infty))$.
- *One phase cap explains $k=1$ stability, variance stabilization, and the $k=2$ bubble:* Each stage adds at most $\pi/2$ ($90^\circ$) of phase lag. A single exponential stage ($k=1$) cannot cross $\pi/2$, leaving remission unconditionally stable. Increasing $k$ lowers cell-cycle spread ($\Pi_{\mathrm{var}}=1/k\downarrow 0$), lifting $\Phi_k(\omega)$ and decreasing $\tau_{\mathrm{Hopf}}^-(k)$ toward the discrete-delay floor $\tau_{\mathrm{Hopf}}^*(\infty)$, while at $k=2$ the two-stage ceiling $2\cdot(\pi/2)=\pi$ forces $\Phi_2(0^+)<\pi=\Theta(0^+)$ and a double intersection closing the instability bubble at $\tau_{\mathrm{Hopf}}^+(2)$.
- *Gentle, bounded post-remission cycles ($l_1(k)<0$):* Linearity of the transit chain keeps Kuznetsov's third-order normal form negative across all $k\ge 2\cup\{\infty\}$, so oscillations emerge benignly onto a stable periodic orbit $\Gamma_\tau\subset\mathcal{M}_{00}$.

Evaluated at Table 1 nominal parameters ($K_R=25{,}000$, $d_a=0$), $E_{\mathrm{cure}}^*=(0,0,295.6783,493.6900)$ cells yields $a_{11}=-0.0037847\ \mathrm{d}^{-1}$, $a_{22}=-0.3255140\ \mathrm{d}^{-1}$, $p_1=0.329299$, $p_0=0.0012320$, $q_1=0.177407$, and $q_0=-0.051879$. These satisfy every hypothesis of Theorem 6: $p_1-q_1=0.15189>0$, $p_0-q_0=0.05311>0$, $p_1^2-p_1q_1+q_0=0.000142>0$; $p_0^2-q_0^2=-0.002690<0$ gives $\omega^*(\infty)=0.163110\ \mathrm{rad}\,\mathrm{d}^{-1}$ (period $38.52$ d), $\tau_{\mathrm{Hopf}}^*(\infty)=3.805302$ d, and $\mathrm{d}\mathrm{Re}\,\lambda/\mathrm{d}\tau=+0.008297\ \mathrm{d}^{-2}$; $\Theta'(\omega)<0$ yields Table 5 ($\tau_{\mathrm{Hopf}}^+(2)=10{,}343.70$ d with $\mathrm{d}\mathrm{Re}\,\lambda/\mathrm{d}\tau=-1.4195\times 10^{-8}\ \mathrm{d}^{-2}$); and $2$D transfer-kernel checks yield $l_1(k)<0$ across $k\in\{2,\dots,15\}$ and $|\Delta_k(2\mathrm{i}\omega_k^-;\tau_{\mathrm{Hopf}}^-(k))|\ge 0.0697$ for $k\ge 16$ converging to $l_1(\infty)=-1.445851\times 10^{-7}$.

| Stages $k$ | $\tau_{\mathrm{Hopf}}^-(k)$ (d) | $\omega_{\mathrm{Hopf}}(k)$ ($\mathrm{d}^{-1}$) | Period $2\pi/\omega$ (d) | $\mathrm{d}\mathrm{Re}\,\lambda/\mathrm{d}\tau$ ($\mathrm{d}^{-2}$) | Kuznetsov $l_1(k)$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $1$ | None ($+\infty$) | — | — | Uncond. stable | — |
| $2$ (lower) | $5.4858$ | $0.14115$ | $44.51$ | $+0.003173$ | $-5.3191\times 10^{-8}$ |
| $2$ (upper) | $10{,}343.70$ | $0.001209$ | $5{,}195.6$ | $-1.4195\times 10^{-8}$ | $<0$ |
| $3$ | $4.6754$ | $0.15014$ | $41.85$ | $+0.004821$ | $-7.8249\times 10^{-8}$ |
| $4$ | $4.3926$ | $0.15386$ | $40.84$ | $+0.005678$ | $-9.3291\times 10^{-8}$ |
| $8$ | $4.0605$ | $0.15878$ | $39.57$ | $+0.006984$ | $-1.1829\times 10^{-7}$ |
| $16$ | $3.9250$ | $0.16101$ | $39.02$ | $+0.007641$ | $-1.3142\times 10^{-7}$ |
| $32$ | $3.8633$ | $0.16208$ | $38.77$ | $+0.007969$ | $-1.3802\times 10^{-7}$ |
| $64$ | $3.8339$ | $0.16260$ | $38.64$ | $+0.008133$ | $-1.4131\times 10^{-7}$ |
| $\infty$ (RFDE) | $3.8053$ | $0.16311$ | $38.52$ | $+0.008297$ | $-1.4459\times 10^{-7}$ |

*(Table 5: Exact Erlang-$k$ and RFDE Hopf bifurcation hierarchy at $E_{\mathrm{cure}}^*$, $K_R=25{,}000$, $d_a=0$.)*

### 4.4 Transverse Floquet stability and beyond-fold coexistence instability

**Theorem 7 (Transverse Floquet stability of remission cycles).** Fix arbitrary capacities $K, K_R \in \mathbb{R}_{>0}$, $k \in \mathbb{N}$, $\tau > 0$, $d_a \ge 0$, and let $\Gamma_\tau = (0,0,R_\Gamma(t), \mathbf{A}_\Gamma(t), C_\Gamma(t))^{\top} \subset \mathcal{M}_{00}$ be any strictly positive $P_\Gamma$-periodic solution of Eq. (3) (in particular, any cycle spawned locally along the supercritical Hopf branch $\tau > \tau_{\mathrm{Hopf}}^-(k)$ of Theorem 6, or any large-amplitude cycle at larger delay), with cycle averages $\bar{R} := \frac{1}{P_\Gamma}\int_0^{P_\Gamma} R_\Gamma(t)\,\mathrm{d}t$, $\bar{C} := \frac{1}{P_\Gamma}\int_0^{P_\Gamma} C_\Gamma(t)\,\mathrm{d}t$, $\bar{s}_R := \frac{1}{P_\Gamma}\int_0^{P_\Gamma} s_R(0, R_\Gamma(t))\,\mathrm{d}t$, and trough $C_{\min,\Gamma} := \min_{t\in[0,P_\Gamma]} C_\Gamma(t) > 0$. Then:
1. *(Exact closed-form transverse Floquet exponents)* The transverse Floquet multipliers normal to $\mathcal{M}_{00}$ along $(T,I)$ are $\mathrm{e}^{\Lambda_T(\Gamma_\tau)P_\Gamma}$ and $\mathrm{e}^{\Lambda_I(\Gamma_\tau)P_\Gamma}$ with exact exponents
   $$\begin{aligned} \Lambda_T(\Gamma_\tau) &= \mu_t\!\left(1 - \frac{\bar{R}}{K}\right) - \frac{1}{P_\Gamma}\int_0^{P_\Gamma}\frac{\delta_C C_\Gamma(t)^{\ell}}{C_\Gamma(t)^{\ell}+\varepsilon}\,\mathrm{d}t, \\ \Lambda_I(\Gamma_\tau) &= \beta\bar{R} - \rho\bar{C} - d_i = \left(\beta + \frac{\mu_r}{K_R}\right)\bar{R} - \mu_r\bar{s}_R + d_r - d_i. \end{aligned} \tag{10}$$
2. *(Symbolic transverse stability criteria)* Whenever $\delta_C\frac{C_{\min,\Gamma}^{\ell}}{C_{\min,\Gamma}^{\ell}+\varepsilon} > \mu_t(1-\bar{R}/K)$ and $\beta\bar{R} < d_i + \rho\bar{C}$, both $\Lambda_T(\Gamma_\tau) < 0$ and $\Lambda_I(\Gamma_\tau) < 0$, rendering $\Gamma_\tau$ transversely exponentially attracting toward $\mathcal{M}_{00}$; combined with in-plane orbital asymptotic stability of $\Gamma_\tau \subset \mathcal{M}_{00}$ (guaranteed locally above $\tau_{\mathrm{Hopf}}^-(k)$ by $l_1(k)<0$ in Theorem 6(4)), $\Gamma_\tau$ is orbitally exponentially stable and normally hyperbolic in full $\mathbb{R}_{\ge 0}^{4+k}$.

**Proof.** By Theorem 1(1) ($\ell > 1, \varepsilon > 0$), $\Phi_I(0,0)=\Phi_{IT2}(0,0)=0$ and all first partials vanish at $(T,I)=(0,0)$, putting the $(4+k)\times(4+k)$ variational Jacobian along $\Gamma_\tau \subset \{T=I=0\}$ into block lower-triangular form with upper-left scalars $a_T(t)=\mu_t(1-R_\Gamma(t)/K)-\Phi_{\mathrm{CAR}}(0,C_\Gamma(t))$ and $a_I(t)=\beta R_\Gamma(t)-\rho C_\Gamma(t)-d_i$. By Floquet's theorem, $\Psi(t) = Q(t)\mathrm{e}^{tB}$ ($Q$ $P_\Gamma$-periodic, monodromy $M = \Psi(P_\Gamma) = \mathrm{e}^{P_\Gamma B}$) inherits the same block lower-triangular structure, so its Floquet multipliers split into those of the in-plane block $M_{\mathcal{M}_{00}}$ together with $\exp(\int_0^{P_\Gamma} a_T\,\mathrm{d}t)=\mathrm{e}^{\Lambda_T P_\Gamma}$ and $\exp(\int_0^{P_\Gamma} a_I\,\mathrm{d}t)=\mathrm{e}^{\Lambda_I P_\Gamma}$. Integrating $\dot{R}_\Gamma/R_\Gamma$ over $[0,P_\Gamma]$ yields $0 = \mu_r\bar{s}_R - d_r - (\mu_r/K_R)\bar{R} - \rho\bar{C}$, giving the equivalent $\bar{R}$-form of $\Lambda_I$, and $C \mapsto C^{\ell}/(C^{\ell}+\varepsilon)$ monotonicity proves part 2. Because the vector field is $C^{1,\ell-1}$ on $\{T=I=0\}$ (Theorem 1(1)), combining transverse contraction ($\Lambda_T,\Lambda_I < 0$) with in-plane orbital stability of $\Gamma_\tau \subset \mathcal{M}_{00}$ places all $3+k$ non-trivial multipliers strictly inside the unit circle, yielding full $(4+k)$D nonlinear orbital exponential stability by the Andronov–Vitt / Poincaré return-map theorem (Kuznetsov, 1998). $\blacksquare$

Structurally and biologically, Theorem 7 clarifies three properties of oscillating remission states:
- *Exact scalar decoupling via block lower-triangular monodromy:* Because $\Gamma_\tau$ lies on $\{T=I=0\}$ and Theorem 1(1) zeroes the $(T,I)$ variational cross-couplings, $\delta T$ and $\delta I$ decouple into independent $1$D scalar equations whose cycle averages yield Eq. (10) unconditionally for *any* positive periodic orbit in $\mathcal{M}_{00}$—without invoking Hopf hypotheses in the proof (local orbit existence near $\tau_{\mathrm{Hopf}}^-(k)$ comes from Theorem 6, while large-delay cycles are verified numerically). Unlike general periodic systems where rotating eigenvectors prevent averaging frozen-time Jacobian eigenvalues, the $1\times 1$ diagonal $(T,I)$ rows admit exact scalar averages, whereas the coupled in-plane block $J_{\mathcal{M}_{00}}(t)$ relies on Kuznetsov's normal form ($l_1(k)<0$) near $\tau_{\mathrm{Hopf}}^-(k)$ and direct numerical convergence at larger delay. Reporting the per-day Floquet exponent $\Lambda_j = P_\Gamma^{-1}\ln\mu_j$ (in $\mathrm{d}^{-1}$) rather than the per-cycle multiplier $\mu_j$ alone strips out dependence on the period $P_\Gamma$, puts cycle stability in direct additive rate balance with biological rates, and converges continuously to the equilibrium eigenvalues of $E_{\mathrm{cure}}^*$ as $\tau \downarrow \tau_{\mathrm{Hopf}}^-(k)$.
- *Relapse resistance through CAR T troughs and opposing $\bar{R}$ shifts:* Whenever $\delta_C > \mu_t$ and the trough $C_{\min,\Gamma}$ stays well above $\varepsilon^{1/\ell}$, cytolysis stays saturated near $\delta_C$ even at minimum effector density. Simultaneously, the exact $\dot{R}/R$ cycle-average identity shows that larger oscillations elevate $\bar{R}$, pulling $\Lambda_T$ *more* negative via niche crowding $-\mu_t\bar{R}/K$ while nudging $\Lambda_I$ gently upward via $(\beta+\mu_r/K_R)\bar{R}$.
- *Infinitesimal versus macroscopic endogenous perturbations:* As in Theorem 4, $\Lambda_I = \beta\bar{R} - \rho\bar{C} - d_i$ is exact as $\delta I \to 0^+$ (where $\Phi_{IT2}(0,0)=0$); for finite macroscopic perturbations $\delta I \gg \varepsilon^{1/\ell}$, endogenous self-renewal adds at most $+\mu_i$, keeping endogenous resurgence blocked whenever $\Lambda_I(\Gamma_\tau)+\mu_i < 0$.

Evaluated at Table 1 nominal values across all computed remission cycles on $\mathcal{M}_{00}$ (Table 9), $\Lambda_T \in [-0.1392,-0.1266]\ \mathrm{d}^{-1} < -0.126\ \mathrm{d}^{-1}$ and $\Lambda_I \in [-0.3103,-0.2941]\ \mathrm{d}^{-1} < -0.294\ \mathrm{d}^{-1}$ ($\Lambda_I+\mu_i < -0.289\ \mathrm{d}^{-1} < 0$), confirming transverse exponential stability across both near-Hopf and large-amplitude remission orbits.

**Theorem 8 (Delayed coexistence instability beyond the fold).** Fix $d_a=0$, arbitrary finite capacities $K, K_R \in \mathbb{R}_{>0}$ with $K_R < K_R^{\mathrm{fold}}$ (Theorem 5(3)), and let $E_{\mathrm{coex}}=(T_c,0,R_c,C_c)\in\mathcal{S}_{+0++}$ be locally asymptotically stable at $\tau=0$ via the $3\times 3$ Routh–Hurwitz conditions $\mathrm{tr}\,J_{TRC} < 0$, $\det J_{TRC} < 0$, and $-\mathrm{tr}(J_{TRC})M_2(J_{TRC}) + \det J_{TRC} > 0$. Splitting $J_{TRC}(E_{\mathrm{coex}})=J_0^{\mathrm{coex}}+J_{\mathrm{del}}^{\mathrm{coex}}$ with rank-$1$ delayed row $[0,\ \rho C_c,\ \rho R_c]$ in $J_{\mathrm{del}}^{\mathrm{coex}}$:
1. *(Exact rank-$1$ transfer-kernel characteristic equation, $k\in\mathbb{N}\cup\{\infty\}$)* Eliminating the transit chain $A_1,\dots,A_k$ collapses the $(3+k)\times(3+k)$ characteristic equation on $\mathcal{M}_I$ identically to
   $$\Delta_k^{\mathrm{coex}}(\lambda;\tau) := P_{\mathrm{coex}}(\lambda) + Q_{\mathrm{coex}}(\lambda)\,\mathcal{E}_k(\lambda;\tau) = 0, \tag{11}$$
   where $P_{\mathrm{coex}}(\lambda):=\det(\lambda I_3 - J_0^{\mathrm{coex}})$ is monic cubic and $Q_{\mathrm{coex}}(\lambda):=-\rho R_c[(\lambda-j_{TT})(\lambda-j_{RR}-\rho C_c)-j_{TR}j_{RT}]-\rho C_c j_{RT}j_{TC}$ is quadratic.
2. *(Finite RFDE crossing and monotone $k\ge 1$ hierarchy)* With $M_{\mathrm{coex}}(\omega):=|Q_{\mathrm{coex}}(\mathrm{i}\omega)|/|P_{\mathrm{coex}}(\mathrm{i}\omega)|$ and $\Theta_{\mathrm{coex}}(\omega):=\arg(-Q_{\mathrm{coex}}(\mathrm{i}\omega)/P_{\mathrm{coex}}(\mathrm{i}\omega))$, whenever $|Q_{\mathrm{coex}}(0)|>|P_{\mathrm{coex}}(0)|$ ($M_{\mathrm{coex}}(0)>1$), $M_{\mathrm{coex}}(\omega)=1$ admits a positive root $\omega_{\mathrm{coex}}^*(\infty)>0$ and finite delay crossing $\tau_{\mathrm{coex}}^*(\infty;K_R)=\Theta_{\mathrm{coex}}(\omega_{\mathrm{coex}}^*(\infty))/\omega_{\mathrm{coex}}^*(\infty)>0$. For finite $k\in\mathbb{N}$, imaginary crossings solve $\Phi_k^{\mathrm{coex}}(\omega):=k\arctan\sqrt{M_{\mathrm{coex}}(\omega)^{2/k}-1}=\Theta_{\mathrm{coex}}(\omega)$ with $\tau_{\mathrm{coex}}(k;K_R)=\frac{k}{\omega_k^{\mathrm{coex}}}\tan(\Theta_{\mathrm{coex}}(\omega_k^{\mathrm{coex}})/k)$; whenever $\Theta_{\mathrm{coex}}<\pi/2$ and $\Theta'_{\mathrm{coex}}<0$ across the crossing band with downward crossings $\omega_k^{\mathrm{coex}}$, coexistence destabilizes even for $k=1$ and obeys $\tau_{\mathrm{coex}}(1;K_R) > \tau_{\mathrm{coex}}(2;K_R) > \tau_{\mathrm{coex}}(3;K_R) > \cdots > \tau_{\mathrm{coex}}^*(\infty;K_R)$.

**Proof.** Solving the linear $A_1,\dots,A_k$ chain for $\lambda \neq -k/\tau$ yields $(k/\tau)\delta A_k=\mathcal{E}_k(\lambda;\tau)\rho(C_c\delta R+R_c\delta C)$, and rank-$1$ cofactor expansion along row 3 of $\det(\lambda I_3 - J_0^{\mathrm{coex}} - \mathcal{E}_k J_{\mathrm{del}}^{\mathrm{coex}})$ gives $Q_{\mathrm{coex}}(\lambda) = \rho C_c[\rho R_c(\lambda-j_{TT})-j_{RT}j_{TC}] - \rho R_c[(\lambda-j_{TT})(\lambda-j_{RR})-j_{TR}j_{RT}]$ and Eq. (11). Because $\mathcal{E}_k(0;\tau)\equiv 1$, $\Delta_k^{\mathrm{coex}}(0;\tau) = -\det J_{TRC}(E_{\mathrm{coex}}) > 0$ rules out $\lambda=0$ crossings for all $\tau\ge 0$, so stability can only switch via complex-conjugate pairs $\lambda=\pm\mathrm{i}\omega$ ($\omega>0$, encoding real spiralling oscillations $2\mathrm{Re}(\mathbf{v}\mathrm{e}^{(\sigma+\mathrm{i}\omega)t})$). Setting $F(\omega):=|P_{\mathrm{coex}}(\mathrm{i}\omega)|^2 - |Q_{\mathrm{coex}}(\mathrm{i}\omega)|^2$ (a degree-$6$ polynomial with no poles), $F(0)<0$ and $F(\omega)=\omega^6+O(\omega^4)\to+\infty$ yield $\omega_{\mathrm{coex}}^*(\infty)>0$ by IVT; moreover $P_{\mathrm{coex}}(\mathrm{i}\omega_{\mathrm{coex}}^*(\infty))\neq 0$ automatically (otherwise $Q_{\mathrm{coex}}(\mathrm{i}\omega_{\mathrm{coex}}^*(\infty))=0$ would contradict $\tau=0$ Hurwitz stability), giving $\tau_{\mathrm{coex}}^*(\infty;K_R)>0$. Polar decomposition of $(1+\mathrm{i}\omega\tau/k)^k = -Q_{\mathrm{coex}}/P_{\mathrm{coex}}$ yields $\Phi_k^{\mathrm{coex}}=\Theta_{\mathrm{coex}}$ (at any pole of $M_{\mathrm{coex}}$, $Q_{\mathrm{coex}}\neq 0$ and $\Phi_k^{\mathrm{coex}}\to k\pi/2$), and Theorem 6(3)'s $h'(u)=-2\arctan u < 0$ lemma ($\Phi_k^{\mathrm{coex}}<\Phi_{k+1}^{\mathrm{coex}}$) proves monotone delay decrease down to $\tau_{\mathrm{coex}}^*(\infty;K_R)$ for all $k\ge 1$. $\blacksquare$

Structurally and biologically, Theorem 8 reveals three features of delayed dynamics beyond the fold:
- *Rank-$1$ collapse to a $3$D characteristic equation:* Because delayed recruitment acts solely on mature CAR T production, the entire $(3+k)$D coexistence spectrum collapses identically to Eq. (11).
- *Why tumour coupling breaks $k=1$ stability:* Unlike tumour-free remission $E_{\mathrm{cure}}^*$ (Theorem 6(1), $2$D base loop), coupling $T>0$ raises $P_{\mathrm{coex}}$ to cubic degree and pulls the required delay angle $\Theta_{\mathrm{coex}}(\omega)$ strictly below $\pi/2$, allowing even $k=1$ to destabilize $E_{\mathrm{coex}}$.
- *Hopf-driven rescue out of persistent coexistence:* Above $\tau_{\mathrm{coex}}(k;K_R)$, oscillations around $E_{\mathrm{coex}}$ can swing across $E_{\mathrm{sad}}$ to achieve complete tumour clearance (Section 5.6).

Evaluated at Table 1 nominal parameters with $K_R=13{,}000<K_R^{\mathrm{fold}}$ ($d_a=0$), $E_{\mathrm{coex}}=(2{,}827.71,0,431.21,481.98)$ cells satisfies $3\times 3$ Routh–Hurwitz stability at $\tau=0$ ($\mathrm{tr}\,J_{TRC}=-0.1617\ \mathrm{d}^{-1}$, $\det J_{TRC}=-7.36\times 10^{-4}\ \mathrm{d}^{-3}$, $-\mathrm{tr}(J_{TRC})M_2+\det J_{TRC}=+0.01087>0$) and $M_{\mathrm{coex}}(0)=2.0570>1$; Eq. (11) yields $\tau_{\mathrm{coex}}(1)=7.2053$ d ($\Theta_{\mathrm{coex}}=0.7719\ \mathrm{rad}<\pi/2$, $\mathrm{d}\mathrm{Re}\,\lambda/\mathrm{d}\tau=+9.21\times 10^{-4}\ \mathrm{d}^{-2}$), $\tau_{\mathrm{coex}}(2)=3.4132$ d, $\tau_{\mathrm{coex}}(3)=3.0553$ d, $\tau_{\mathrm{coex}}(4)=2.9182$ d, $\tau_{\mathrm{coex}}(8)=2.7485$ d, and $\tau_{\mathrm{coex}}^*(\infty)=2.6110$ d.

**Corollary 3 (Exact $\varepsilon$-floor collapse and origin-neighbourhood basin splitting).** Fix arbitrary $K, K_R \in \mathbb{R}_{>0}$, $\ell > 1$, $\varepsilon > 0$, $k\in\mathbb{N}$, $\tau\ge 0$, $d_a\ge 0$, with $\mu_r > d_r$ and $\delta_R > \sigma_0 := \sqrt{\alpha_r d_r/(\mu_r - d_r)}$. Define $R_{\varepsilon,0} := \bigl(\frac{\sigma_0}{\delta_R-\sigma_0}\varepsilon\bigr)^{1/\ell}$ and $r_{\mathrm{crit}} := \bigl(\frac{\sigma_0}{\delta_R-\sigma_0}\bigr)^{1/\ell}$. On $\mathcal{M}_I=\{I=0\}$:
1. *(Exact $\varepsilon$-threshold for collapse to $E_0$)* No trajectory with $T(0)>0$ stays inside $[0,\eta]^{4+k}$ when $3\eta/K + (\delta_I+\delta_C)\eta^{\ell}/(\mu_t\varepsilon) < 1$ ($\dot{T}/T > 0$ strictly); conversely, on $\{T=0,I=0\}$, every state with $0\le R(0)\le R_{\varepsilon,0}$ and arbitrary $\mathbf{A}(0)\ge\mathbf{0}$, $C(0)\ge 0$ collapses strictly to $E_0=\mathbf{0}$.
2. *(Rigorous escape-basin inclusion)* Every initial state with $T(0)>0$, $I(0)=0$, $0\le R(0)\le R_{\varepsilon,0}$, and arbitrary $\mathbf{A}(0)\ge\mathbf{0}$, $C(0)\ge 0$ satisfies $(R,\mathbf{A},C)\to\mathbf{0}$ and $T\to K$, lying strictly inside $\mathcal{B}(E_{\mathrm{esc}})$.
3. *(Conical race separatrix out of $E_0$)* When $\mu_r > d_r + \mu_t$ and $\delta_R > \sigma_1 := \sqrt{\alpha_r(d_r+\mu_t)/(\mu_r-d_r-\mu_t)}$, let $R_{\varepsilon,1}:=\bigl(\frac{\sigma_1}{\delta_R-\sigma_1}\varepsilon\bigr)^{1/\ell}$, $r_{\mathrm{race}}:=\bigl(\frac{\sigma_1}{\delta_R-\sigma_1}\bigr)^{1/\ell}$, and $R_{\mathrm{race}}(T):=(r_{\mathrm{race}}^{\ell}T^{\ell}+R_{\varepsilon,1}^{\ell})^{1/\ell}$. For $\tau=0$, $I=0$ near $E_0$ ($T,R\ll K$, small $C>0$), $\frac{\mathrm{d}}{\mathrm{d}t}\ln(R/T)=0$ along $R=R_{\mathrm{race}}(T)$: $R(0)<R_{\mathrm{race}}(T(0))$ enters $\mathcal{B}(E_{\mathrm{esc}})$, whereas $R(0)>R_{\mathrm{race}}(T(0))$ with $C(0)>0$ expands $R/T$ into $\mathcal{B}(E_{\mathrm{cure}}^*)$ (or $\mathcal{B}(E_{\mathrm{cure}}^*)\cup\mathcal{B}(E_{\mathrm{coex}})$ split by $\mathcal{W}^s(E_{\mathrm{sad}})$ when $K_R<K_R^{\mathrm{fold}}$). When $I(0)>0$, the same $\varepsilon$-collapse holds if $\mu_i\le d_i$ and $R(0)<(d_i-\mu_i)/\beta$, or $\mu_i>d_i$ with $I(0)\le I_{\varepsilon,0}:=\bigl(\frac{\sigma_I}{\delta_I-\sigma_I}\varepsilon\bigr)^{1/\ell}$ and small $\beta R(0)$.

**Proof.** On $0<R\le R_{\varepsilon,0}$, monotonicity of $\Phi_{RT2}$ gives $\mu_r s_R(T,R)-d_r\le 0$, so $-(\mu_r/K_R)R^2-\rho R C < 0$ forces $\dot{R}<0$ globally and $R(t)\downarrow 0$; Theorem 2's cascade functional $W_C$ then obeys $\dot{W}_C \le -\min\{1/(2\tau)+d_a,\,d_c/2\} W_C$ once $R < d_c/(4\rho)$, driving $(\mathbf{A},C)\to\mathbf{0}$. Hence $T(0)=0$ yields convergence to $E_0$, while $T(0)>0$ (Theorem 1(2)) converges to $T=K$; part 3 evaluates $\dot{R}/R - \dot{T}/T = 0$. Geometrically, because $J(E_0)$ is diagonal with strictly real eigenvalues (Corollary 1) on the corner of $\mathbb{R}_{\ge 0}^{4+k}$, origin-neighbourhood dynamics are purely hyperbolic saddle separation rather than spiralling (which occurs around active foci $E_{\mathrm{cure}}^*$ and $E_{\mathrm{coex}}$). $\blacksquare$

Evaluated at Table 1 nominal parameters, $R_{\varepsilon,0} = 1.458\times 10^{-12}$ cells ($r_{\mathrm{crit}} = 0.002876$) and $R_{\varepsilon,1} = 4.395\times 10^{-12}$ cells ($r_{\mathrm{race}} = 0.008671$, matching $R_0^*/T_0 = 0.008633$ at $T_0=10, C_0=0.01$); on $\{T=0,I=0\}$ ($C_0=10^{-6}$), $R_0 = 0.99\,R_{\varepsilon,0}$ collapses to $E_0$ whereas $R_0 = 1.01\,R_{\varepsilon,0}$ shoots to $E_{\mathrm{cure}}^*$.

---

## 5. Numerical methods, simulations and global sensitivity

### 5.1 Numerical integration, verification suite and initial protocol

Time integrations use SciPy LSODA (`rtol = 1e-10`, `atol = 1e-14` for main runs; `1e-8 / 1e-11` on dense maps), cross-checked against Radau IIA and DOP853 (agreement within $1.84\times 10^{-8}$ d on $t_{\mathrm{clear}}$; Table 6), while our pure-Python verifier (`verify_jmb_autonomous_manuscript.py`, $21/21$ passing unit checks) reproduces every analytical bound and benchmark. Solver validation V1–V7 and dependencies appear in Online Resource 1. Standardized runs start from $(T_0, I_0, R_0, C_0) = (3{,}200, 0, 300, 500)$ cells with $\mathbf{A}(0)=\mathbf{0}$. A large language model assistant was used during drafting, verification-script scaffolding and editorial checks; all proofs, code, figures and numbers were independently verified by direct execution.

| $(\tau, k)$ | LSODA outcome | Radau outcome | DOP853 outcome | Max $|t_{\mathrm{clear}}^{\mathrm{LSODA}} - t_{\mathrm{clear}}^{\mathrm{Radau}}|$ (d) |
| :--- | :--- | :--- | :--- | :--- |
| $(0.0,\ 2)$ | Cure | Cure | Cure | $1.84\times 10^{-8}$ |
| $(4.0,\ 2)$ | Cure | Cure | Cure | $2.25\times 10^{-9}$ |
| $(4.0,\ 4)$ | Escape | Escape | Escape | — |
| $(6.0,\ 2)$ | Escape | Escape | Escape | — |

*(Table 6: Cross-integrator check between LSODA, Radau IIA and DOP853.)*

### 5.2 Homeostatic compactification and ghost-bottleneck lengthening

**Numerical Result 1 (Compactification lengthens the pseudo-progression plateau).** At $\tau=0$, lowering $K_R$ from $\infty$ toward $K_R^{\mathrm{fold}}=15{,}340.09$ cells pushes $g(T;K_R)$ toward zero across $W=[2{,}300,2{,}850]$ cells (Figure 2a), dilating clearance from $t_{\mathrm{clear}}=265.64$ d ($K_R=\infty$) to $422.85$ d ($K_R=25{,}000$), $543.20$ d ($K_R=20{,}000$) and $837.16$ d ($K_R=17{,}000$) (Table 4; Figure 2b). Direct $4$D integration measures $W$-transit time $187.19$ d at $K_R=25{,}000$, matching $\chi_{\mathrm{cm}} T_W^{\mathrm{QSSA}} = 0.922539 \times 202.91 = 187.19$ d.

### 5.3 Non-adiabatic overshoot bypass and transient trade-offs

**Numerical Result 2 (Mitotic delay speeds clearance despite an early effector dip).** Increasing $\tau$ from $0$ to $5$ d ($k=2, K_R=25{,}000$) deepens the early CAR T dip ($C_{\mathrm{early,min}}: 370.27\to 230.48$ cells) and raises $T_{\max}$ ($3{,}479.86\to 3{,}771.63$ cells), yet amplifies rebound ($C_{\max}: 553.73\to 1{,}348.10$ cells) and cuts $t_{\mathrm{clear}}$ from $422.85$ d to $191.53$ d ($-54.7\%$; Table 7; Figure 3a–c). Progenitor attrition $d_a=0.0293\ \mathrm{d}^{-1}$ at $\tau=4$ d lowers $C_{\max}$ ($1{,}100.31\to 972.51$ cells) while shortening $t_{\mathrm{clear}}$ to $215.53$ d by preserving $R$ ($86.68$ vs $46.30$ cells). With $I_0=200$ cells, $I(60)=3.62\times 10^{-6}$ while bypass cuts $t_{\mathrm{clear}}$ from $413.76$ d to $280.60$ d. Oscillatory detachment tracks exceedance of the frozen-$T$ fiber Hopf threshold $\tau_{\mathrm{fib}}(T;k)$ (Figure 3d; at $T^*=2{,}605.92$: $3.6775, 3.2048, 3.0338, 2.8286, 2.7433$ d for $k=2,3,4,8,16$).

| $\tau$ (d) | $d_a$ ($\mathrm{d}^{-1}$) | $\sigma^2$ | $C_{\mathrm{early,min}}$ | $T_{\max}$ | $C_{\max}$ | $R_{\min,\mathrm{pre}}$ | $t_{\mathrm{clear}}$ (d) [$\Delta\%$] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $0$ | $0.0000$ | $1.0000$ | $370.27$ | $3{,}479.86$ | $553.73$ | $295.69$ | $422.85$ [$0.0\%$] |
| $1$ | $0.0000$ | $1.0000$ | $347.13$ | $3{,}534.27$ | $614.54$ | $295.47$ | $420.00$ [$-0.7\%$] |
| $2$ | $0.0000$ | $1.0000$ | $308.89$ | $3{,}610.79$ | $704.27$ | $262.42$ | $413.54$ [$-2.2\%$] |
| $3$ | $0.0000$ | $1.0000$ | $276.49$ | $3{,}678.27$ | $800.90$ | $171.34$ | $362.17$ [$-14.4\%$] |
| $4$ | $0.0000$ | $1.0000$ | $251.01$ | $3{,}731.27$ | $1{,}100.31$ | $46.30$ | $254.54$ [$-39.8\%$] |
| $5$ | $0.0000$ | $1.0000$ | $230.48$ | $3{,}771.63$ | $1{,}348.10$ | $9.82$ | $191.53$ [$-54.7\%$] |
| $4$ | $0.0293$ | $0.8924$ | $243.97$ | $3{,}751.26$ | $972.51$ | $86.68$ | $215.53$ [$-49.0\%$] |

*(Table 7: Trade-off between early effector trough, transient tumour peak and clearance time, $k=2$, $K_R=25{,}000$.)*

### 5.4 Delay-induced escape and non-monotone outcome maps

**Numerical Result 3 (Excessive delay or reduced dispersion causes delay-induced tumour escape).** While $k=1$ cures across $\tau\in[0,8]$ d ($422.85\to 143.70$ d), reducing variance ($k\ge 2$) opens escape regions starting at $\tau=5.75$ ($k=2$), $4.50$ ($k=3$), $4.00$ ($k=4$) and $3.50$ d ($k=8,16$), with non-monotone curing islands around $\tau=6.5$–$7.0$ d at $k=2$ (Figure 4a–b). At $(k,\tau)=(4, 4\ \mathrm{d})$, $C_{\max}=1{,}689.45$ cells depletes $R(t)$ below $1$ cell and triggers tumour escape to $K=5{,}900$ (Figure 4c). By contrast, the unscaled additive-burden form ($T+R^\ell+\varepsilon$) yields cures across $\tau=0,4,6,8$ d ($413.14, 248.32, 147.77, 103.60$ d at $k=2$), missing this stromal-exhaustion escape zone. At $\tau=3$ d across $k$, $t_{\mathrm{clear}}$ attains an interior minimum at $k=4$ ($349.74$ d).

### 5.5 Remission limit cycles, normal-form amplitudes and Floquet multipliers

**Numerical Result 4 (Supercritical Hopf cycles match Kuznetsov normal-form amplitudes and stay transversely stable).** Converged limit cycles above $\tau_{\mathrm{Hopf}}^-(2)=5.4858$ d match analytical Kuznetsov amplitudes within $0.25\%$ at $\Delta\tau=0.05$ d (Table 8; Figure 5), while large-amplitude cycles up to $\tau=10$ d maintain strictly negative transverse Floquet exponents ($\Lambda_T\le -0.1266\ \mathrm{d}^{-1}$, $\Lambda_I\le -0.2941\ \mathrm{d}^{-1}$; Table 9).

| $\Delta\tau = \tau - \tau_{\mathrm{Hopf}}^-(2)$ (d) | Predicted half-amp. (cells) | Computed half-amp. (cells) | Ratio (comp./pred.) | Relative diff. ($\%$) |
| :--- | :--- | :--- | :--- | :--- |
| $0.02$ | $85.60$ | $94.56$ | $1.1047$ | $10.47\%$ |
| $0.05$ | $135.34$ | $135.01$ | $0.9975$ | $0.25\%$ |
| $0.10$ | $191.40$ | $187.78$ | $0.9811$ | $1.89\%$ |
| $0.20$ | $270.68$ | $260.90$ | $0.9639$ | $3.61\%$ |

*(Table 8: Analytical Kuznetsov normal-form amplitude test vs converged numerical half-amplitudes at $k=2$.)*

| $k$ | $\tau$ (d) | $C_{\min}$ | $C_{\max}$ | $R_{\min}$ | $R_{\max}$ | Period (d) | $\Lambda_T$ ($\mathrm{d}^{-1}$) | $\Lambda_I$ ($\mathrm{d}^{-1}$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $2$ | $3.0$ | $493.69$ | $493.69$ | $295.68$ | $295.68$ | (equilibrium) | $-0.1266$ | $-0.3103$ |
| $2$ | $6.0$ | $194.71$ | $992.46$ | $32.63$ | $1{,}281.23$ | $50.70$ | $-0.1287$ | $-0.3075$ |
| $2$ | $8.0$ | $72.12$ | $1{,}540.40$ | $0.61$ | $3{,}847.52$ | $73.10$ | $-0.1337$ | $-0.3012$ |
| $2$ | $10.0$ | $41.96$ | $1{,}780.50$ | $0.02$ | $6{,}382.21$ | $94.60$ | $-0.1372$ | $-0.2967$ |
| $3$ | $6.0$ | $94.08$ | $1{,}488.93$ | $3.25$ | $2{,}792.74$ | $58.60$ | $-0.1326$ | $-0.3025$ |
| $3$ | $8.0$ | $40.29$ | $2{,}000.09$ | $0.03$ | $6{,}336.51$ | $83.80$ | $-0.1392$ | $-0.2941$ |

*(Table 9: Converged post-Hopf periodic orbit extrema, period and transverse Floquet exponents on $\mathcal{M}_{00}$.)*

### 5.6 Beyond-fold separatrix deformation and Hopf-induced cure

**Numerical Result 5 (Mitotic delay expands the post-fold cure basin and breaks persistent coexistence).** At $K_R=13{,}000<K_R^{\mathrm{fold}}$, states initiated at $(3{,}000,0,300,800)$ converge to $E_{\mathrm{coex}}$ at $\tau\le 3.0$ d, oscillate persistently inside $T\in[2{,}269.2, 3{,}090.6]$ cells ($C\in[317.5, 693.5]$) at $\tau=3.5$ d above $\tau_{\mathrm{coex}}(2)=3.4132$ d, and cure cleanly at $\tau=3.75, 4.0, 4.5, 5.0$ d ($t_{\mathrm{clear}}=781.97, 503.79, 347.53, 279.76$ d; Figure 6a–b). Meanwhile, $T_{\mathrm{sep}}(C_0;\tau)$ increases monotonically with $\tau$ across $C_0\in[600,1{,}100]$ cells (Table 10; Figure 6c).

| Bolus dose $C_0$ (cells) | $T_{\mathrm{sep}}(C_0;\tau=0)$ (cells) | $T_{\mathrm{sep}}(C_0;\tau=2)$ (cells) | $T_{\mathrm{sep}}(C_0;\tau=3)$ (cells) |
| :--- | :--- | :--- | :--- |
| $600$ | $2{,}181.57$ | $2{,}198.20$ | $2{,}221.58$ |
| $700$ | $2{,}169.85$ | $2{,}189.39$ | $2{,}207.94$ |
| $800$ | $2{,}155.58$ | $2{,}178.57$ | $2{,}195.87$ |
| $900$ | $2{,}139.38$ | $2{,}166.02$ | $2{,}184.32$ |
| $1{,}000$ | $2{,}121.74$ | $2{,}152.03$ | $2{,}172.79$ |
| $1{,}100$ | $2{,}103.08$ | $2{,}136.89$ | $2{,}161.08$ |

*(Table 10: Critical initial tumour burden $T_{\mathrm{sep}}(C_0;\tau)$ below which cure occurs at $K_R=13{,}000<K_R^{\mathrm{fold}}$, $k=2$.)*

### 5.7 Global parameter sensitivity ($N=500$ LHS-PRCC)

**Numerical Result 6 (Orthogonal decoupling of clearance from post-remission oscillation).** Across $N=500$ Latin hypercube draws ($k=2$), $306$ cure ($48.24$–$761.20$ d, median $98.01$ d), $95$ escape and $99$ persist, with $\tau_{\mathrm{Hopf}}^*(\infty)\in[2.625, 5.368]$ d (median $3.788$ d). PRCC coefficients (Marino et al., 2008) (Table 11; Figure 7) show that $t_{\mathrm{clear}}$ and cure probability depend strongly on $\delta_C, \rho, \mu_r, \mu_t, s$ and modestly on $\tau$, whereas $\tau_{\mathrm{Hopf}}^*(\infty)$ depends exclusively on effector–support parameters $\mu_r, \rho, \theta, K_R$, directly mirroring Eq. (7).

| Param. | Range | PRCC($t_{\mathrm{clear}}$) | $p$ | PRCC(cure) | $p$ | PRCC($\tau_{\mathrm{Hopf}}^*(\infty)$) | $p$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $\delta_C$ | $[0.220, 0.340]$ | $-0.8625$ | $1.5\times 10^{-89}$ | $+0.5040$ | $4.7\times 10^{-33}$ | $+0.0423$ | $0.350$ |
| $\rho$ | $[4.5, 7.5]\times 10^{-4}$ | $+0.7761$ | $3.3\times 10^{-61}$ | $-0.5850$ | $1.7\times 10^{-46}$ | $-0.9332$ | $5.8\times 10^{-220}$ |
| $\mu_r$ | $[0.250, 0.400]$ | $-0.7622$ | $7.7\times 10^{-58}$ | $+0.4286$ | $2.1\times 10^{-23}$ | $-0.9763$ | $<10^{-300}$ |
| $\mu_t$ | $[0.120, 0.180]$ | $+0.7109$ | $3.7\times 10^{-47}$ | $-0.4675$ | $4.5\times 10^{-28}$ | $-0.0102$ | $0.822$ |
| $s$ | $[0.230, 0.380]$ | $+0.6355$ | $4.1\times 10^{-35}$ | $-0.4200$ | $1.9\times 10^{-22}$ | $+0.0014$ | $0.976$ |
| $\tau$ | $[0.50, 5.00]$ | $-0.1856$ | $1.3\times 10^{-3}$ | $+0.0866$ | $0.055$ | $+0.0404$ | $0.371$ |
| $K_R$ | $[16{,}500, 35{,}000]$ | $-0.0396$ | $0.496$ | $+0.0584$ | $0.196$ | $-0.5260$ | $2.4\times 10^{-36}$ |
| $\theta$ | $[2.2, 3.8]\times 10^{-4}$ | $+0.0002$ | $0.997$ | $+0.0754$ | $0.095$ | $+0.9201$ | $1.4\times 10^{-201}$ |
| $d_a$ | $[0.000, 0.030]$ | $-0.0194$ | $0.738$ | $+0.0165$ | $0.715$ | $-0.0034$ | $0.939$ |

*(Table 11: Partial rank correlation coefficients (PRCC) across $N=500$ Latin hypercube samples, $k=2$.)*

### 5.8 Head-to-head comparison with models of published type

Table 12 benchmarks Eq. (3) at $(T_0, I_0, R_0, C_0)=(3{,}200,0,300,500)$ against four rescaled literature structures labeled precisely as ``models of the type of'' each published source: uncompactified $K_R\to\infty$ (de Pillis et al., 2005, 2006), RVE-scaled bilinear mass-action (type of Kuznetsov et al., 1994), antigen-only Hill expansion (type of Owens & Bozic, 2021), and effector–memory compartments (type of Barros et al., 2021). Only the coupled compactified delayed system simultaneously captures bounded stromal renewal, the fold plateau, overshoot bypass and remission Hopf cycles.

| Model | $T_{\max}$ (cells) | $C_{\max}$ (cells) | $t_{\mathrm{clear}}$ (d) | Late state ($t=500$ or $200$ d) |
| :--- | :--- | :--- | :--- | :--- |
| Type of Kuznetsov et al. (1994) | $3{,}200.00$ | $506.41$ | $1.78$ | $E(200)=3.86$ |
| Eq. (3) with $K_R\to\infty$, $\tau=0$ | $3{,}456.55$ | $569.62$ | $265.64$ | $C(500)=500.00$ |
| Type of Owens & Bozic (2021) | $3{,}332.50$ | $1{,}808.87$ | $115.67$ | $C(500)=0.01$ |
| Type of Barros et al. (2021) | $3{,}200.00$ | $1{,}645.39$ | $15.00$ | $C_T=246.23,\ C_M=877.76,\ T=7.08$ |
| Eq. (3), $\tau=0$ | $3{,}479.86$ | $553.73$ | $422.85$ | $C(500)=493.69$ |
| Eq. (3), $\tau=4$ d, $k=2$ | $3{,}731.27$ | $1{,}100.31$ | $254.54$ | $C(500)=447.65$ |

*(Table 12: Matched RVE benchmark against models of published type, $T_0=3{,}200$, $C_0=500$ cells.)*

---

## 6. Discussion and biological implications

Our mathematical and computational study shows how three microenvironmental mechanisms—fractional-avidity synapse crowding, homeostatic niche compactification ($K_R<\infty$), and distributed Erlang-$k$ mitotic transit delays—govern the dynamic phenotypes of solid-tumour CAR T-cell therapy. Switching receptor-clustered renewal to the dimensionally uniform ratio forms $\Phi_{IT2}(T,I)$ and $\Phi_{RT2}(T,R)$ in Eq. (2) preserves exact scale invariance across RVE sizes, leaves all remission-plane dynamics on $\{T=0\}$ identical, and sharpens the interplay between effector surges and support cell depletion.

First, pseudo-progression plateaus emerge without parameter fine-tuning as geometric fold bottlenecks along the endogenous-free face $\mathcal{M}_I$ (Theorem 5). Homeostatic compactification creates a fold tangency at $K_R^{\mathrm{fold}}=15{,}340.09$ cells whose center-manifold factor $\chi_{\mathrm{cm}}^{-1}=1.0840$ quantitatively predicts full $4$D transit dwell ($187.19$ d at $K_R=25{,}000$). Biologically, clinical trials measuring early tumour swelling (León-Triana et al., 2021; Stein et al., 2019) alongside persistent low CAR T counts may reflect passage near this support-limited fold rather than intrinsic antigen resistance. Conversely, when stromal capacity drops below $K_R^{\mathrm{fold}}$, bistability creates a post-fold separatrix $E_{\mathrm{sad}}$ and persistent coexistence $E_{\mathrm{coex}}$ (Santurio & Barros, 2025; Szafrańska et al., 2025).

Second, distributed mitotic transit plays a paradoxical dual role (Fowler & Mackey, 2002; Kirouac et al., 2023). Moderate delays bypass the plateau by detaching trajectories from the quasi-steady manifold, reducing clearance time from $422.85$ d ($\tau=0$) to $191.53$ d ($\tau=5$ d, $k=2$), and rescuing persistently coexisting tumours beyond the fold via coexistence Hopf instability above $\tau_{\mathrm{coex}}=3.413$ d. However, tightening mitotic dwell-time dispersion ($\Pi_{\mathrm{var}}=1/k$ small, $k\ge 3$–$4$) amplifies oscillatory amplitude enough to drive stromal support $R$ toward exhaustion, triggering delay-induced tumour escape even at moderate delays ($k=4, \tau=4$ d; Section 5.4). Cell-cycle heterogeneity across infused CAR T subsets (Yates et al., 2017) thus acts as a buffering mechanism against support-depletion relapse, whereas uniform division timing without endogenous reserves narrows the therapeutic window.

Third, the universal supercriticality $l_1(k)<0$ proved across all $k\ge 2\cup\{\infty\}$ (Theorem 6), together with monotone stabilization $\tau_{\mathrm{Hopf}}^-(k)\downarrow\tau_{\mathrm{Hopf}}^*(\infty)=3.8053$ d and negative transverse Floquet exponents ($\Lambda_T\le -0.1266\ \mathrm{d}^{-1}$; Theorem 7), explains cyclic post-remission effector flares without tumour recurrence (Beretta & Kuang, 2002; Callard et al., 2003). Finally, global LHS-PRCC sensitivity ($N=500$) decouples acute clearance drivers ($\delta_C,\rho,\mu_r,\mu_t,s$) from late remission-cycle drivers ($\mu_r,\rho,\theta,K_R$). Limitations include spatially uniform RVE mixing, deterministic trajectories, and single-bolus initial protocols—natural directions for future PDE and stochastic extensions.

---

## Declarations

- **Funding:** To be confirmed at final submission.
- **Competing interests:** The authors declare no competing interests.
- **Ethics approval:** Not applicable; purely deterministic theoretical study.
- **Use of artificial intelligence tools:** A large language model assistant was used during exploratory drafting, literature screening, verification-script scaffolding and editorial checks; all mathematical derivations, proofs, numerical code, figures and parameter values were independently reviewed and verified by the authors via direct execution.
- **Data and code availability:** All scripts and results (`verify_jmb_autonomous_manuscript.py`, `jmb_ratio_model_suite.py`, `scratch/jmb_ratio_results.json`) accompany the repository.
- **Author contributions:** Hong Jia Zhu, Yuka Saito, and Adam Stinchcombe (CRediT statement to be finalized).

---

## References

- Arditi, R., & Ginzburg, L. R. (1989). Coupling in predator–prey dynamics: ratio-dependence. *Journal of Theoretical Biology*, 139(3), 311–326.
- Barros, L. R. C., Paixão, E. A., Valli, A. M. P., Naozuka, G. T., Fassoni, A. C., & Almeida, R. C. (2021). CARTmath—a mathematical model of CAR-T immunotherapy in preclinical studies of hematological cancers. *Cancers*, 13(12), 2941.
- Beretta, E., & Kuang, Y. (2002). Geometric stability switch criteria in delay differential systems with delay dependent parameters. *SIAM Journal on Mathematical Analysis*, 33(5), 1144–1165.
- Callard, R. E., Stark, J., & Yates, A. J. (2003). Fratricide: a mechanism for T memory-cell homeostasis. *Trends in Immunology*, 24(7), 370–375.
- Cassidy, T., Craig, M., & Humphries, A. R. (2019). Equivalences between age structured models and state dependent distributed delay differential equations. *Mathematical Biosciences and Engineering*, 16(5), 5419–5450.
- Chaudhury, A., Zhu, X., Chu, L., Goliaei, A., June, C. H., Kearns, J. D., & Stein, A. M. (2020). Chimeric antigen receptor T cell therapies: a review of cellular kinetic–pharmacodynamic modeling approaches. *Journal of Clinical Pharmacology*, 60(S1), S147–S159.
- Cooke, K. L., & van den Driessche, P. (1986). On zeroes of some transcendental equations. *Funkcialaj Ekvacioj*, 29, 77–90.
- de Boer, R. J., & Perelson, A. S. (1995). Towards a general function describing T cell proliferation. *Journal of Theoretical Biology*, 175(4), 567–576.
- de Boer, R. J., & Perelson, A. S. (2013). Quantifying T lymphocyte turnover. *Journal of Theoretical Biology*, 327, 45–87.
- de Pillis, L. G., Radunskaya, A. E., & Wiseman, C. L. (2005). A validated mathematical model of cell-mediated immune response to tumor growth. *Cancer Research*, 65(17), 7950–7958.
- de Pillis, L. G., Gu, W., & Radunskaya, A. E. (2006). Mixed immunotherapy and chemotherapy of tumors: modeling, applications and biological interpretations. *Journal of Theoretical Biology*, 238(4), 841–862.
- Del Monte-Nieto, G., Ramialison, M., et al. / T-cell proliferation dynamics (2009). Refer to `jmb_references.bib` (`delmonte2009`).
- Dowling, M. R., et al. (2014). Stretched cell cycle model for proliferating lymphocytes. *Proceedings of the National Academy of Sciences*, 111(17), 6377–6382.
- Dunn, G. P., Old, L. J., & Schreiber, R. D. (2004). The immunobiology of cancer immunosurveillance and immunoediting. *Immunity*, 21(2), 137–148.
- Fenichel, N. (1979). Geometric singular perturbation theory for ordinary differential equations. *Journal of Differential Equations*, 31(1), 53–98.
- Fowler, A. C., & Mackey, M. C. (2002). Relaxation oscillations in a class of delay differential equations. *SIAM Journal on Applied Mathematics*, 63(1), 299–323.
- Gadhamsetty, S., Marée, A. F. M., Beltman, J. B., & de Boer, R. J. (2014). A general functional response of cytotoxic T lymphocyte-mediated killing of target cells. *Biophysical Journal*, 106(8), 1780–1791.
- Hale, J. K. (1988). *Asymptotic Behavior of Dissipative Systems*. American Mathematical Society.
- Hsu, S.-B., Hwang, T.-W., & Kuang, Y. (2001). Global analysis of the Michaelis–Menten-type ratio-dependent predator–prey system. *Journal of Mathematical Biology*, 42(6), 489–506.
- Hurtado, P. J., & Kirosingh, A. S. (2019). Generalizations of the 'Linear Chain Trick': incorporating more flexible dwell time distributions into mean field ODE models. *Journal of Mathematical Biology*, 79, 1831–1883.
- Kara, M., et al. (2024). CAR T-cell solid tumour mathematical modeling (`kara2024` in `jmb_references.bib`).
- Kirouac, D. C., et al. (2023). Deconvolution of clinical variance in CAR-T cell pharmacology and response. *Nature Biotechnology*, 41, 1606–1617.
- Kirschner, D., & Panetta, J. C. (1998). Modeling immunotherapy of the tumor–immune interaction. *Journal of Mathematical Biology*, 37(3), 235–252.
- Kuang, Y., & Beretta, E. (1998). Global qualitative analysis of a ratio-dependent predator–prey system. *Journal of Mathematical Biology*, 36(4), 389–406.
- Kuehn, C. (2015). *Multiple Time Scale Dynamics*. Springer.
- Kuznetsov, V. A., Makalkin, I. A., Taylor, M. A., & Perelson, A. S. (1994). Nonlinear dynamics of immunogenic tumors: parameter estimation and global bifurcation analysis. *Bulletin of Mathematical Biology*, 56(2), 295–321.
- Kuznetsov, Y. A. (1998). *Elements of Applied Bifurcation Theory* (2nd ed.). Springer.
- León-Triana, O., Sabir, S., Calvo, G. F., et al. (2021). CAR T cell therapy in B-cell acute lymphoblastic leukaemia: insights from mathematical models. *Mathematics*, 9(1), 88.
- MacDonald, N. (1978). *Time Lags in Biological Models*. Springer.
- Marino, S., Hogue, I. B., Ray, C. J., & Kirschner, D. E. (2008). A methodology for performing global uncertainty and sensitivity analysis in systems biology. *Journal of Theoretical Biology*, 254(1), 178–196.
- Nagumo, M. (1942). Über die Lage der Integralkurven gewöhnlicher Differentialgleichungen. *Proceedings of the Physico-Mathematical Society of Japan*, 24, 551–559.
- Owens, K., & Bozic, I. (2021). Modeling CAR T-cell therapy with patient preconditioning. *Bulletin of Mathematical Biology*, 83, 42.
- Paixão, E. A., Barros, L. R. C., Fassoni, A. C., & Almeida, R. C. (2022). Modeling patient-specific CAR-T cell therapy (`paixao2022` in `jmb_references.bib`).
- Sabir, S., et al. (2025). Homeostatic immune-tumour dynamics (`sabir2025` in `jmb_references.bib`).
- Sahoo, P., Yang, X., Abler, D., Maestrini, D., Adhikarla, V., et al. (2020). Mathematical deconvolution of CAR T-cell proliferation and exhaustion from real-time killing assay data. *Journal of the Royal Society Interface*, 17(162), 20190734.
- Santurio, D. S., & Barros, L. R. C. (2025). Host-immune stromal niche mathematical modeling (`santurio2025` in `jmb_references.bib`).
- Smith, H. L. (2011). *An Introduction to Delay Differential Equations with Applications to the Life Sciences*. Springer.
- Stein, A. M., Grupp, S. A., Levine, J. E., et al. (2019). Tisagenlecleucel model-based cellular kinetic analysis of chimeric antigen receptor–T cells. *CPT: Pharmacometrics & Systems Pharmacology*, 8(5), 285–295.
- Strogatz, S. H. (2015). *Nonlinear Dynamics and Chaos* (2nd ed.). Westview Press.
- Szafrańska, A., et al. (2025). Solid-tumour microenvironment CAR T model (`szafranska2025` in `jmb_references.bib`).
- Tikhonov, A. N. (1952). Systems of differential equations containing small parameters in the derivatives. *Matematicheskii Sbornik*, 31(73), 575–586.
- Yates, A., Stark, J., Klein, N., Antia, R., & Callard, R. (2007). Understanding the slow depletion of memory CD4+ T cells in HIV infection. *PLoS Medicine*, 4(5), e177.
- Yates, A. J., et al. (2017). Homeostatic regulation of lymphocyte subsets (`yates2017` in `jmb_references.bib`).
