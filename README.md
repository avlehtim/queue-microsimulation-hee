# Queue-Augmented Cohort Microsimulation for Health Economic Evaluation

Reproducible simulation code, empirical waiting-time inputs, cross-language verification engine, and figure generation scripts accompanying the manuscript:

> *Modeling Queue-Based Capacity Constraints in Cohort Microsimulation for Health Economic Evaluation: Methodology, Sensitivity Boundaries, and Decision-Metric Implications*
>
> **Authors:** Aku-Ville Lehtimäki ([ORCID 0000-0003-0995-3935](https://orcid.org/0000-0003-0995-3935)), Janne Martikainen ([ORCID 0000-0003-0855-3921](https://orcid.org/0000-0003-0855-3921))
> **Affiliation:** School of Pharmacy, Faculty of Health Sciences, Kuopio Campus, University of Eastern Finland, 70211 Kuopio, Finland

## Overview

Conventional state-transition Markov models and individual-level cohort microsimulations typically assume unlimited health-system capacity and immediate initiation of care. This repository implements a daily-cycle **queue-augmented four-state Sick–Sicker microsimulation** (`N_I = 100,000` individuals per arm, 30-year base horizon, deterministic per-individual SplitMix64 Common Random Numbers) with post-wait resolution (`p_eff = 0.50`) parameterized to routinely published waiting-time access benchmarks, alongside an apples-to-apples living-cohort **endogenous shared-capacity FIFO queue** comparator (`5 replicate cohorts x N_I = 40,000`).

### Key Methodological Components

1. **Tail-Consistent Distributional Queue Calibration:**
   - **Primary Health Care (PHC, state `S1` entry):** Piecewise discrete uniform wait draws matching statutory cumulative benchmarks `(p_0, p_7, p_14, p_90)` across `{0}`, `{1..7}`, `{8..14}`, `{15..90}`, and `{91..180}` days.
   - **Specialized Health Care (SHC, state `S2` entry):** Exponential survival calibration $\lambda = -\ln(P_{>H}) / H$ (for statutory horizon $H$, e.g., 180 days) with ceiling discretization $W_{\text{SHC}} = \lceil T \rceil = \lceil -\ln(u)/\lambda \rceil$, guaranteeing $P(W_{\text{SHC}} > H) = P_{>H}$ identically without integer rounding bias or cumulative inversion error. Under constant exponential hazard in a stationary queue, elapsed (backward recurrence) queue stock $P_{\text{stock}}(>H) = \int_H^\infty S(t)\,dt / E[T]$ coincides identically with completed waiting flow $S(H)$.
2. **Three Intervention–Constraint Archetypes:**
   - **Archetype 1 (*Constrained-Pathway Symptomatic Therapy*):** Both arms experience PHC and SHC queues; therapy adds `€12,000/yr` in `S1` and `S2` with utility gain (`0.75 -> 0.95`) in `S1` only (quality-limiting bottleneck erosion).
   - **Archetype 2 (*Access-Delayed / Gated Initiation*):** Costs and proportional utility benefits (`+0.20` in both `S1` and `S2`) commence only when waiting counters clear (`w = 0`), yielding **analytical ICER invariance** (`€60,000/QALY`) while generating positive **Value of Queue Removal** (`€503,834` per 1,000 patients over 30 years at High congestion, adapting Fenwick et al. 2008).
   - **Archetype 3 (*Queue-Bypassing / Throughput-Alleviating Therapy*):** Intervention bypasses the SHC queue (`W_SHC = 0` at zero bypass cost and uncapped capacity), providing an upper-bound **Bottleneck-Relief Surplus** and reversing 100-year asymptotic adoption decisions.
3. **Comprehensive Sensitivity & Cross-Verification Suite:**
   - Continuous SHC tail congestion sweep (`P(>180 d)` from `0%` to `40%`, PHC anchored at Medium).
   - Time-horizon sensitivity (`30-year` base case, `60-year` horizon covering ages 25–85, `100-year` asymptotic constant-mortality bound, and `30-year` with a `5-year` finite congestion window).
   - Apples-to-apples endogenous shared-capacity FIFO benchmark (Medium PHC anchored in both models, 5-seed bisection hitting empirical tails within ±0.07 pp, plus 5-year calendar-block completed-wait trajectories tracking transient warm-up/drift) across demand-neutral, queue-bypassing, and an **unconfounded non-disease-worsening external referral sweep** (`+0%`, `+2%`, `+5%`, `+10%`, `+15%` extra slots keeping `p_S1S2` fixed) under Moderate-Buffer (`rho_0 = 0.902`) and Near-Saturated (`rho_0 = 0.992`) regimes.
   - **Flow- and stationary-stock-calibrated** Weibull SHC shape checks (`k = 0.7`, `k = 1.5` vs. `k = 1.0`), Archetype 2 non-proportionality perturbations, paired CRN cross-profile MCSE computation, and 500-draw second-order Probabilistic Sensitivity Analysis (`N_PSA = 500` × `5,000` inner pairs).
   - Independent multithreaded **C++17** cross-verification across all 12 archetype-by-profile scenarios.

---

## Repository Structure

```text
.
├── data/
│   └── THLdata.xlsx                       # Aggregated THL access benchmarks (22 areas)
├── src/
│   ├── run_simulation.py                  # Base verification, 3 archetypes, sweep & horizon analyses
│   ├── run_fifo_calibration.py            # Calibrated FIFO benchmark, wait trajectory & pure referral sweep
│   ├── run_sensitivity_extensions.py      # Flow/stock Weibull shape, Arch 2 non-prop, 60y, CRN MCSE & 500-draw PSA
│   └── cross_verify_cpp.cpp               # Independent multithreaded C++17 verification engine
├── plots/
│   ├── plot_architecture.py               # Generates figures/fig_model_architecture.png
│   ├── plot_validation.py                 # Generates figures/fig_validation.png
│   ├── plot_congestion_sweep.py           # Generates figures/fig_congestion_sweep.png
│   └── plot_sensitivity.py                # Generates figures/fig_sensitivity.png
├── results/
│   ├── thl_region_classification.csv      # Low (n=7), Medium (n=10), High (n=5) congestion grouping
│   ├── validation_profiles.csv            # PHC RMSE/KS and SHC >180d verification accuracy
│   ├── ecdf_data.json                     # Empirical & theoretical waiting-time curves for Figure 2
│   ├── main_results_archetypes.csv        # 30-year base-case results across Archetypes 1–3
│   ├── congestion_sweep.csv               # 10-point SHC congestion sweep (0%–40%)
│   ├── sensitivity_horizon.csv            # 30y, 100y asymptotic & 5y finite congestion results
│   ├── sensitivity_horizon_60y.csv        # 60-year horizon (ages 25–85) results
│   ├── cross_profile_mcse.csv             # CRN-paired cross-profile SEs vs. No-waiting
│   ├── sensitivity_fifo.csv               # Apples-to-apples distributional vs. endogenous FIFO results
│   ├── sensitivity_fifo_demand_sweep.csv  # +0% to +15% pure non-disease-worsening referral sweep
│   ├── fifo_wait_trajectory.csv           # 5-year calendar-block completed SHC wait drift trajectories
│   ├── sensitivity_shc_shape.csv          # Flow- and stock-calibrated Weibull (k=0.7, 1.5) vs. k=1.0
│   ├── sensitivity_arch2_nonprop.csv      # Archetype 2 non-proportionality tests
│   ├── sensitivity_psa.csv                # 500-draw PSA summary (ratio-of-means, mean-of-ratios, 95% CrI)
│   └── cpp_cross_verification.csv         # C++17 verification output across all 12 base scenarios
├── figures/
│   ├── fig_model_architecture.png         # Conceptual diagram (Figure 1)
│   ├── fig_validation.png                 # Waiting-time calibration verification (Figure 2)
│   ├── fig_congestion_sweep.png           # Nonlinear congestion sweep curves (Figure 3)
│   └── fig_sensitivity.png                # Horizon & pure FIFO queue divergence (Figure 4)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Requirements & Setup

- **Python:** 3.10+ (tested on Python 3.12)
- **C++ Compiler (optional, for cross-verification):** GCC / Clang / MSVC supporting C++17 and `<thread>`
- **Packages:** Install Python dependencies with:

```bash
pip install -r requirements.txt
```

---

## Reproducing All Results & Figures

Run all commands from the repository root directory:

### 1. Core Simulation Suite (Verification, Base Case, Sweep, Horizon Sensitivity)
```bash
python src/run_simulation.py
```
Outputs `validation_profiles.csv`, `ecdf_data.json`, `main_results_archetypes.csv`, `congestion_sweep.csv`, `sensitivity_horizon.csv`, and `thl_region_classification.csv` to `results/`.

### 2. Endogenous Shared-Capacity FIFO Benchmark & Pure Referral-Growth Sweep
```bash
python src/run_fifo_calibration.py
```
Calibrates `c_SHC` via 5-seed bisection (`N_I = 40,000 × 5`, Medium PHC anchored in both models) and runs the unconfounded `+0%` to `+15%` external SHC referral sweep under Moderate-Buffer (`rho_0 = 0.902`) and Near-Saturated (`rho_0 = 0.992`) regimes, writing `results/sensitivity_fifo.csv`, `results/sensitivity_fifo_demand_sweep.csv`, and `results/fifo_wait_trajectory.csv`.

### 3. Additional Sensitivity Analyses
```bash
python src/run_sensitivity_extensions.py
```
Generates `results/sensitivity_shc_shape.csv` (both flow- and stationary-stock-calibrated), `results/sensitivity_arch2_nonprop.csv`, `results/sensitivity_horizon_60y.csv`, `results/cross_profile_mcse.csv`, and `results/sensitivity_psa.csv` (`500` outer draws).

### 4. Independent C++17 Cross-Verification
```bash
g++ -O3 -std=c++17 -pthread src/cross_verify_cpp.cpp -o cross_verify_cpp
./cross_verify_cpp
```
Writes `results/cpp_cross_verification.csv`, replicating Python/Numba mean costs, QALYs, and ICERs across all 12 base-case archetype-by-profile combinations to four decimal places.

### 5. Regenerate All Figures
```bash
python plots/plot_architecture.py
python plots/plot_validation.py
python plots/plot_congestion_sweep.py
python plots/plot_sensitivity.py
```

---

## Summary of Key Quantitative Findings

| Archetype / Analysis | Regime | ICER (EUR/QALY) | INMB @ €100k (EUR) | Key Decision Implication |
| :--- | :--- | :---: | :---: | :--- |
| **Arch 1: Constrained-Pathway** | No-waiting → High | €88,785 → €89,873 | €3,459 → €3,182 | Bottleneck erosion (+€1,087/QALY; VQR €276,432 / 1,000) |
| **Arch 2: Access-Delayed** | No-waiting → High | €60,000 → €60,000 | €18,255 → €17,752 | Analytical invariance; VQR €503,834 / 1,000 missed by ICER |
| **Arch 3: Queue-Bypassing** | No-waiting → High | €88,785 → €81,212 | €3,459 → €6,407 | Upper-bound surplus; reverses 100y decision (€101,321 → €90,200) |
| **Moderate Buffer (`rho_0 = 0.902`)** | +0% to +15% extra refs | Flat Dist €88,793 vs. FIFO €88,853–€106,979 | +€3,517 vs. −€1,884 at +15% | Rapid relaxation; crosses €100k/QALY at +15% (`rho=1.034`) |
| **Near-Saturated (`rho_0 = 0.992`)** | +2% to +15% extra refs | Flat Dist €89,678 vs. FIFO €93,324–€121,657 | +€3,231 vs. −€5,304 at +15% | Pure queue divergence (`+€3,646` to `+€31,979/QALY`) once `rho > 1` |

---

## Data Attribution & Citation

- **Baseline Transition, Cost & Utility Parameters:** Adapted to a 1-day cycle from Krijkamp EM, Alarid-Escudero F, Enns EA, Jalal HJ, Hunink MGM, Pechlivanoglou P. *Microsimulation Modeling for Health Decision Sciences Using R: A Tutorial*. Medical Decision Making. 2018;38(3):400–422.
- **C++17 Cohort Microsimulation Architecture:** Lehtimäki AV, Martikainen J. *Microsimulation Modeling for Health Decision Sciences Using C++: A Tutorial*. PharmacoEconomics. 2026;44(4):379–387.
- **Empirical Waiting-Time Benchmarks (`data/THLdata.xlsx`):** Aggregated from publicly available national monitoring reports of the Finnish Institute for Health and Welfare (THL):
  - Marttila T, Mahkonen R. *Hoitoon pääsy perusterveydenhuollossa 2024* [Access to primary health care in 2024]. THL Statistical Report 24/2025.
  - Tuominen P. *Erikoissairaanhoidon hoitoon pääsy 2024* [Access to specialized health care in 2024]. THL Statistical Report 19/2025.

## License

This project is released under the MIT License (see `LICENSE`).
