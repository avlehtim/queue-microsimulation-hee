#!/usr/bin/env python3
"""
Apples-to-Apples Endogenous FIFO vs. Distributional Delay Benchmark & Referral-Growth Sweep
- Holds PHC profile fixed at Medium in BOTH Distributional and Endogenous FIFO models across
  Low, Medium, and High SHC congestion tiers (N_I = 40,000 x 5 replicate seeds = 200,000/tier).
- Uses calibrated stationary per-capita capacities per 10,000 alive person-days:
  Low = 0.2702 (rho ~ 0.984), Medium = 0.2681 (rho ~ 0.992), High = 0.2668 (rho ~ 0.995).
- Runs a 5-point referral-growth sensitivity sweep (+0%, +2%, +5%, +10%, +15% on p_S1S2_day)
  under both Moderate Buffer (c_SHC = 0.2950, rho_0 = 0.902) and Near-Saturated (c_SHC = 0.2681, rho_0 = 0.992).
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from run_simulation import (
    DATA_PATH,
    RESULTS_DIR,
    P_S1S2_DAY,
    load_thl_profiles,
    simulate_cohort_numba,
    simulate_fifo_cohort_numba,
)

SEEDS = [202601, 202602, 202603, 202604, 202605]
CALIBRATED_CAPS = {
    "No-waiting": 0.0,
    "Low": 0.00002702,
    "Medium": 0.00002681,
    "High": 0.00002668,
}


def run_fifo_parallel(n_i, n_t, p_phc, cap_rate, treatment, archetype, p_s1s2_override=-1.0):
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as ex:
        futs = [
            ex.submit(
                simulate_fifo_cohort_numba,
                n_i, n_t, p_phc["p0"], p_phc["p7"], p_phc["p14"], p_phc["p90"],
                cap_rate, treatment, archetype, s, p_s1s2_override
            )
            for s in SEEDS
        ]
        return [f.result() for f in futs]


def run_dist_parallel(n_i, n_t, p_phc, shc_gt180, treatment, archetype, p_s1s2_override=-1.0):
    return [
        simulate_cohort_numba(
            n_i, n_t, p_phc["p0"], p_phc["p7"], p_phc["p14"], p_phc["p90"], shc_gt180,
            treatment, archetype, n_t, s, True, p_s1s2_override
        )
        for s in SEEDS
    ]


def summarize_replicates(arm_no_list, arm_tr_list):
    d_costs, d_qalys, inmb_100k, icers_rep = [], [], [], []
    for (cn, qn), (ct, qt) in zip(arm_no_list, arm_tr_list):
        dc = float(np.mean(ct) - np.mean(cn))
        dq = float(np.mean(qt) - np.mean(qn))
        d_costs.append(dc)
        d_qalys.append(dq)
        inmb_100k.append(100000.0 * dq - dc)
        icers_rep.append(dc / dq if dq > 0 else float("nan"))

    n_rep = len(d_costs)
    dc_m = float(np.mean(d_costs))
    dq_m = float(np.mean(d_qalys))
    dc_se = float(np.std(d_costs, ddof=1) / math.sqrt(n_rep))
    dq_se = float(np.std(d_qalys, ddof=1) / math.sqrt(n_rep))
    inmb_m = float(np.mean(inmb_100k))
    inmb_se = float(np.std(inmb_100k, ddof=1) / math.sqrt(n_rep))
    icer = dc_m / dq_m
    icer_se = float(np.std(icers_rep, ddof=1) / math.sqrt(n_rep))
    return {
        "inc_cost": dc_m,
        "rep_se_inc_cost": dc_se,
        "inc_qaly": dq_m,
        "rep_se_inc_qaly": dq_se,
        "icer": icer,
        "rep_se_icer": icer_se,
        "inmb_100k": inmb_m,
        "rep_se_inmb_100k": inmb_se,
        "inmb_50k": 50000.0 * dq_m - dc_m,
        "inhb_100k": dq_m - dc_m / 100000.0,
    }


def extract_dist_wait(reps):
    mean_w = float(np.mean([np.sum(r[10]) / np.sum(r[8]) if np.sum(r[8]) > 0 else 0.0 for r in reps]))
    gt180 = float(np.mean([np.sum(r[9]) / np.sum(r[8]) if np.sum(r[8]) > 0 else 0.0 for r in reps])) * 100.0
    return gt180, mean_w


def main():
    t0 = time.time()
    N_I_FIFO = 40_000
    N_T_30Y = 30 * 365

    _, profiles = load_thl_profiles(DATA_PATH)
    p_phc_anchor = profiles["Medium"]
    fifo_rows = []

    # Apples-to-apples baseline SHC=0 with Medium PHC for reference
    d_zero_no = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, 0.0, False, 1)
    d_zero_tr = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, 0.0, True, 1)
    zero_icer = summarize_replicates([r[:2] for r in d_zero_no], [r[:2] for r in d_zero_tr])["icer"]
    print(f"Apples-to-apples SHC=0% (Med PHC) Arch 1/3 ICER = {zero_icer:.1f}", flush=True)

    # 1. Apples-to-apples tier comparisons (Low, Medium, High; PHC = Medium in BOTH models)
    for pname in ["No-waiting", "Low", "Medium", "High"]:
        p = profiles[pname]
        p_phc = p if pname == "No-waiting" else p_phc_anchor
        cap_rate = CALIBRATED_CAPS[pname]
        cap_10k = round(cap_rate * 10000.0, 4)

        f_no_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, False, 1)
        f_tr1_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 1)
        f_tr3_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 3)

        d_no_reps = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc, p["shc_gt180"], False, 1)
        d_tr1_reps = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc, p["shc_gt180"], True, 1)
        d_tr3_reps = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc, p["shc_gt180"], True, 3)

        arr_no = float(np.mean([r[5] for r in f_no_reps]))

        for scen_lbl, d_tr, f_tr, aid in [
            ("Archetype 1 (Demand-neutral)", d_tr1_reps, f_tr1_reps, 1),
            ("Archetype 3 (Queue-bypassing)", d_tr3_reps, f_tr3_reps, 3),
        ]:
            r_d = summarize_replicates([r[:2] for r in d_no_reps], [r[:2] for r in d_tr])
            d_g0, d_w0 = extract_dist_wait(d_no_reps)
            d_g1, d_w1 = extract_dist_wait(d_tr)
            if aid == 3 and pname != "No-waiting":
                d_g1, d_w1 = 0.0, 0.0
            r_d.update({
                "Model": "Distributional Delay",
                "Scenario": scen_lbl,
                "Profile": pname,
                "cap_per_10k_day": 0.0,
                "arr_notrt_10k_day": round(arr_no, 4),
                "arr_trt_10k_day": 0.0 if aid == 3 else round(arr_no, 4),
                "rho_notrt": 0.0,
                "rho_trt": 0.0,
                "sim_shc_gt180_notrt_pct": round(d_g0, 2),
                "sim_shc_gt180_trt_pct": round(d_g1, 2),
                "sim_mean_wait_notrt_d": round(d_w0, 1),
                "sim_mean_wait_trt_d": round(d_w1, 1),
            })
            fifo_rows.append(r_d)

            if pname != "No-waiting":
                r_f = summarize_replicates([r[:2] for r in f_no_reps], [r[:2] for r in f_tr])
                arr_tr = 0.0 if aid == 3 else float(np.mean([r[5] for r in f_tr]))
                r_f.update({
                    "Model": "Endogenous FIFO",
                    "Scenario": scen_lbl,
                    "Profile": pname,
                    "cap_per_10k_day": cap_10k,
                    "arr_notrt_10k_day": round(arr_no, 4),
                    "arr_trt_10k_day": round(arr_tr, 4),
                    "rho_notrt": round(arr_no / (cap_rate * 10000.0), 3),
                    "rho_trt": 0.0 if aid == 3 else round(arr_tr / (cap_rate * 10000.0), 3),
                    "sim_shc_gt180_notrt_pct": round(float(np.mean([r[2] for r in f_no_reps])) * 100.0, 2),
                    "sim_shc_gt180_trt_pct": 0.0 if aid == 3 else round(float(np.mean([r[2] for r in f_tr])) * 100.0, 2),
                    "sim_mean_wait_notrt_d": round(float(np.mean([r[3] for r in f_no_reps])), 1),
                    "sim_mean_wait_trt_d": 0.0 if aid == 3 else round(float(np.mean([r[3] for r in f_tr])), 1),
                })
                fifo_rows.append(r_f)

        # +15% Referral Surge in Low, Medium, High
        if pname in ("Low", "Medium", "High"):
            p_s1s2_up = P_S1S2_DAY * 1.15
            d_tr_up = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc, p["shc_gt180"], True, 1, p_s1s2_up)
            r_dup = summarize_replicates([r[:2] for r in d_no_reps], [r[:2] for r in d_tr_up])
            d_g0, d_w0 = extract_dist_wait(d_no_reps)
            d_g1, d_w1 = extract_dist_wait(d_tr_up)
            r_dup.update({
                "Model": "Distributional Delay",
                "Scenario": "Demand-increasing (+15% SHC referral)",
                "Profile": pname,
                "cap_per_10k_day": 0.0,
                "arr_notrt_10k_day": round(arr_no, 4),
                "arr_trt_10k_day": round(arr_no * 1.15, 4),
                "rho_notrt": 0.0,
                "rho_trt": 0.0,
                "sim_shc_gt180_notrt_pct": round(d_g0, 2),
                "sim_shc_gt180_trt_pct": round(d_g1, 2),
                "sim_mean_wait_notrt_d": round(d_w0, 1),
                "sim_mean_wait_trt_d": round(d_w1, 1),
            })
            fifo_rows.append(r_dup)

            f_tr_up = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 1, p_s1s2_up)
            r_fup = summarize_replicates([r[:2] for r in f_no_reps], [r[:2] for r in f_tr_up])
            arr_up = float(np.mean([r[5] for r in f_tr_up]))
            r_fup.update({
                "Model": "Endogenous FIFO",
                "Scenario": "Demand-increasing (+15% SHC referral)",
                "Profile": pname,
                "cap_per_10k_day": cap_10k,
                "arr_notrt_10k_day": round(arr_no, 4),
                "arr_trt_10k_day": round(arr_up, 4),
                "rho_notrt": round(arr_no / (cap_rate * 10000.0), 3),
                "rho_trt": round(arr_up / (cap_rate * 10000.0), 3),
                "sim_shc_gt180_notrt_pct": round(float(np.mean([r[2] for r in f_no_reps])) * 100.0, 2),
                "sim_shc_gt180_trt_pct": round(float(np.mean([r[2] for r in f_tr_up])) * 100.0, 2),
                "sim_mean_wait_notrt_d": round(float(np.mean([r[3] for r in f_no_reps])), 1),
                "sim_mean_wait_trt_d": round(float(np.mean([r[3] for r in f_tr_up])), 1),
            })
            fifo_rows.append(r_fup)

    df_fifo = pd.DataFrame(fifo_rows)
    df_fifo.to_csv(RESULTS_DIR / "sensitivity_fifo.csv", index=False)

    # 2. Referral-growth sensitivity sweep (+0%, +2%, +5%, +10%, +15%)
    sweep_rows = []
    regimes = [
        ("Moderate Buffer (rho0 ~ 0.90)", 0.00002950),
        ("Near-Saturated (rho0 ~ 0.991)", 0.00002681),
    ]
    for reg_lbl, cap_rate in regimes:
        cap_10k = round(cap_rate * 10000.0, 4)
        f_no = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, cap_rate, False, 1)
        arr_no = float(np.mean([r[5] for r in f_no]))
        base_shc_gt180 = float(np.mean([r[2] for r in f_no]))
        d_no = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, base_shc_gt180, False, 1)

        for mult_pct in [0, 2, 5, 10, 15]:
            p_s1s2_m = P_S1S2_DAY * (1.0 + mult_pct / 100.0)
            d_tr = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, base_shc_gt180, True, 1, p_s1s2_m)
            f_tr = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, cap_rate, True, 1, p_s1s2_m)

            rd = summarize_replicates([r[:2] for r in d_no], [r[:2] for r in d_tr])
            rf = summarize_replicates([r[:2] for r in f_no], [r[:2] for r in f_tr])
            arr_tr_f = float(np.mean([r[5] for r in f_tr]))
            _, dw_tr = extract_dist_wait(d_tr)
            sweep_rows.append({
                "Regime": reg_lbl,
                "cap_per_10k_day": cap_10k,
                "referral_growth_pct": mult_pct,
                "rho_notrt": round(arr_no / cap_10k, 3),
                "rho_trt": round(arr_tr_f / cap_10k, 3),
                "dist_gt180_pct": round(base_shc_gt180 * 100.0, 2),
                "fifo_gt180_trt_pct": round(float(np.mean([r[2] for r in f_tr])) * 100.0, 2),
                "dist_mean_wait_d": round(dw_tr, 1),
                "fifo_mean_wait_trt_d": round(float(np.mean([r[3] for r in f_tr])), 1),
                "dist_icer": round(rd["icer"], 1),
                "dist_rep_se": round(rd["rep_se_icer"], 1),
                "fifo_icer": round(rf["icer"], 1),
                "fifo_rep_se": round(rf["rep_se_icer"], 1),
                "dist_inmb_100k": round(rd["inmb_100k"], 0),
                "fifo_inmb_100k": round(rf["inmb_100k"], 0),
            })

    df_sw = pd.DataFrame(sweep_rows)
    df_sw.to_csv(RESULTS_DIR / "sensitivity_fifo_demand_sweep.csv", index=False)
    print(f"All FIFO apples-to-apples + demand sweep checks finished in {time.time() - t0:.2f} s", flush=True)


if __name__ == "__main__":
    main()
