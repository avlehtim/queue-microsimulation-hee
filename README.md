# Queue-Augmented Cohort Microsimulation for Health Economic Evaluation

Reproducible simulation code, empirical waiting-time inputs, cross-language verification engine, and figure generation scripts accompanying the manuscript:

> *Modeling Queue-Based Capacity Constraints in Cohort Microsimulation for Health Economic Evaluation: Methodology, Validation, and Decision-Metric Implications*

## Overview

Conventional state-transition Markov models and individual-level cohort microsimulations typically assume unlimited health-system capacity and immediate initiation of care. This repository implements a mathematically unbiased, daily-cycle **queue-augmented four-state Sick–Sicker microsimulation** (`N_I = 100,000` individuals per arm, 30-year base horizon, deterministic per-individual SplitMix64 Common Random Numbers) parameterized to routinely published waiting-time access benchmarks, alongside a stationary living-cohort **endogenous shared-capacity FIFO queue** comparator (`5 replicate cohorts x N_I = 40,000`).

### Key Methodological Components

1. **Zero-Bias Distributional Queue Calibration:**
   - **Primary Health Care (PHC, state `S1` entry):** Piecewise discrete uniform wait draws matching statutory cumulative benchmarks `(p_0, p_7, p_14, p_90)` across `{0}`, `{1..7}`, `{8..14}`, `{15..90}`, and `{91..180}` days.
   - **Specialized Health Care (SHC, state `S2` entry):** Exact exponential survival calibration $\lambda = -\ln(P_{>H}) / H$ (for statutory horizon $H$, e.g., 180 days) with ceiling discretization $W_{\text{SHC}} = \lceil T \rceil = \lceil -\ln(u)/\lambda \rceil$, guaranteeing $P(W_{\text{SHC}} > H) = P_{>H}$ identically without integer discretization bias or algebraic inversion error.
2. **Three Intervention–Constraint Archetypes:**
   - **Archetype 1 (*Constrained-Pathway Symptomatic Therapy*):** Both arms experience PHC and SHC queues; therapy adds `€12,000/yr` in `S1` and `S2` with utility gain (`0.75 -> 0.95`) in `S1` only (quality-limiting bottleneck erosion).
   - **Archetype 2 (*Access-Delayed / Gated Initiation*):** Costs and proportional utility benefits (`+0.20` in both `S1` and `S2`) commence only when waiting counters clear (`w = 0`), illustrating analytical ICER invariance paired with positive **Value of Implementation**.
   - **Archetype 3 (*Queue-Bypassing / Throughput-Alleviating Therapy*):** Intervention bypasses the SHC queue (`W_SHC = 0`), generating progressive **Bottleneck-Relief Surplus** and reversing adoption decisions over a 100-year lifetime horizon.
3. **Comprehensive Sensitivity & Cross-Verification Suite:**
   - Continuous SHC tail congestion sweep (`P(>180 d)` from `0%` to `40%`, PHC anchored at Medium).
   - Time-horizon sensitivity (`30-year` base case, `100-year` lifetime horizon, `30-year` with a `5-year` finite congestion window).
   - Stationary living-population endogenous FIFO benchmark (`c_SHC * n_alive`) across demand-neutral, queue-bypassing, and `+15%` referral-surge regimes.
   - Non-exponential Weibull SHC shape checks (`k = 0.7`, `k = 1.5` vs. `k = 1.0`), Archetype 2 non-proportionality perturbations, and second-order Probabilistic Sensitivity Analysis (`N_PSA = 200` outer draws).
   - Independent multithreaded **C++17** cross-verification across all 12 archetype-by-profile scenarios.

---

## Repository Structure

```text
.
├── data/
│   └── THLdata.xlsx                   # Aggregated THL access benchmarks (22 areas)
├── src/
│   ├── run_simulation.py              # Base validation, 3 archetypes, sweep & horizon analyses
│   ├── run_fifo_calibration.py        # Stationary endogenous FIFO calibration (5 replicates x 40k)
│   ├── run_sensitivity_extensions.py  # Weibull shape checks, Arch 2 non-prop & 2nd-order PSA
│   └── cross_verify_cpp.cpp           # Independent multithreaded C++17 verification engine
├── plots/
│   ├── plot_architecture.py           # Generates figures/fig_model_architecture.png
│   ├── plot_validation.py             # Generates figures/fig_validation.png
│   ├── plot_congestion_sweep.py       # Generates figures/fig_congestion_sweep.png
│   └── plot_sensitivity.py            # Generates figures/fig_sensitivity.png
├── results/
│   ├── thl_region_classification.csv  # Low (n=7), Medium (n=10), High (n=5) congestion grouping
│   ├── validation_profiles.csv        # PHC RMSE/KS and SHC >180d validation accuracy
│   ├── ecdf_data.json                 # Empirical & theoretical waiting-time curves for Figure 2
│   ├── main_results_archetypes.csv    # 30-year base-case results across Archetypes 1–3
│   ├── congestion_sweep.csv           # 10-point SHC congestion sweep (0%–40%)
│   ├── sensitivity_horizon.csv        # 30y, 100y lifetime & 5y finite congestion results
│   ├── sensitivity_fifo.csv           # Distributional vs. stationary endogenous FIFO results
│   ├── sensitivity_shc_shape.csv      # Weibull (k=0.7, 1.5) vs. exponential (k=1.0) results
│   ├── sensitivity_arch2_nonprop.csv  # Archetype 2 non-proportionality tests
│   ├── sensitivity_psa.csv            # Second-order PSA summary (95% CrI, Prob CE)
│   └── cpp_cross_verification.csv     # C++17 verification output across all 12 base scenarios
├── figures/
│   ├── fig_model_architecture.png     # Conceptual diagram (Figure 1)
│   ├── fig_validation.png             # Waiting-time calibration verification (Figure 2)
│   ├── fig_congestion_sweep.png       # Nonlinear congestion sweep curves (Figure 3)
│   └── fig_sensitivity.png            # Horizon & endogenous FIFO sensitivity (Figure 4)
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

### 1. Core Simulation Suite (Validation, Base Case, Sweep, Horizon Sensitivity)
```bash
python src/run_simulation.py
```
Outputs `validation_profiles.csv`, `ecdf_data.json`, `main_results_archetypes.csv`, `congestion_sweep.csv`, `sensitivity_horizon.csv`, and `thl_region_classification.csv` to `results/`.

### 2. Stationary Endogenous Shared-Capacity FIFO Benchmark
```bash
python src/run_fifo_calibration.py
```
Calibrates living-population daily per-capita SHC slot supply (`c_SHC`) via bisection across 5 replicate cohorts (`N_I = 40,000` each) and evaluates demand-neutral, queue-bypassing, and `+15%` referral-surge regimes, writing `results/sensitivity_fifo.csv`.

### 3. Additional Sensitivity Analyses (Weibull Shape, Non-Proportionality, Second-Order PSA)
```bash
python src/run_sensitivity_extensions.py
```
Generates `results/sensitivity_shc_shape.csv`, `results/sensitivity_arch2_nonprop.csv`, and `results/sensitivity_psa.csv`.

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

| Archetype | Congestion Regime | ICER (EUR/QALY) | INMB @ €100k (EUR) | Key Decision Implication |
| :--- | :--- | :---: | :---: | :--- |
| **Arch 1: Constrained-Pathway** | No-waiting → High | €88,785 → €89,873 | €3,459 → €3,182 | Bottleneck erosion (+€1,087/QALY; VoI €276,432 / 1,000) |
| **Arch 2: Access-Delayed** | No-waiting → High | €60,000 → €60,000 | €18,255 → €17,752 | Ratio invariant; VoI €503,834 / 1,000 missed by ICER |
| **Arch 3: Queue-Bypassing** | No-waiting → High | €88,785 → €81,212 | €3,459 → €6,407 | Rescue effect; reverses 100y decision (€101,321 → €90,200) |
| **+15% Referral Surge (High)** | Distributional vs. FIFO | €134,563 vs. €198,786 | −€7,720 vs. −€15,716 | Supercritical overload (`rho_Trt = 1.115`; mean wait 482.8 d) |

---

## Data Attribution & Citation

- **Baseline Transition, Cost & Utility Parameters:** Adapted to a 1-day cycle from Krijkamp EM, Alarid-Escudero F, Enns EA, Jalal HJ, Hunink MGM, Pechlivanoglou P. *Microsimulation Modeling for Health Decision Sciences Using R: A Tutorial*. Medical Decision Making. 2018;38(3):400–422.
- **Empirical Waiting-Time Benchmarks (`data/THLdata.xlsx`):** Aggregated from publicly available national monitoring reports of the Finnish Institute for Health and Welfare (THL):
  - Marttila T, Mahkonen R. *Hoitoon pääsy perusterveydenhuollossa 2024* [Access to primary health care in 2024]. THL Statistical Report 24/2025.
  - Tuominen P. *Erikoissairaanhoidon hoitoon pääsy 2024* [Access to specialized health care in 2024]. THL Statistical Report 19/2025.

## License

This project is released under the MIT License (see `LICENSE`).
