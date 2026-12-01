#!/usr/bin/env python3
"""
Stationary Endogenous Shared-Capacity FIFO Sensitivity Calibration & Run
- Holds PHC profile at Medium across Low/Medium/High SHC congestion tiers so arrival rates (lambda_arr)
  remain constant, isolating pure SHC server capacity (c_SHC) and traffic intensity (rho = lambda_arr / c_SHC).
- Uses living-population per-capita daily SHC capacity + per-individual CRN SplitMix64 RNG at N_I = 40,000.
- Calibrates SHC capacity across all 5 replicate seeds via bisection to match 5.41%, 17.37%, and 23.58% targets.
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


def calibrate_fifo_stationary(p_phc, target_gt180, n_i=40000, n_t=30 * 365):
    if target_gt180 <= 1e-6:
        return 0.0, None
    lo, hi = 0.0000255, 0.0000285
    best_rate = 0.5 * (lo + hi)
    best_err = 999.0
    best_reps = None
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        reps = run_fifo_parallel(n_i, n_t, p_phc, mid, False, 1)
        p_mean = float(np.mean([r[2] for r in reps]))
        err = abs(p_mean - target_gt180)
        if err < best_err:
            best_err = err
            best_rate = mid
            best_reps = reps
        if p_mean > target_gt180:
            lo = mid
        else:
            hi = mid
    return best_rate, best_reps


def summarize_replicates(arm_no_list, arm_tr_list):
    d_costs, d_qalys, inmb_100k = [], [], []
    for (cn, qn), (ct, qt) in zip(arm_no_list, arm_tr_list):
        dc = float(np.mean(ct) - np.mean(cn))
        dq = float(np.mean(qt) - np.mean(qn))
        d_costs.append(dc)
        d_qalys.append(dq)
        inmb_100k.append(100000.0 * dq - dc)

    n_rep = len(d_costs)
    dc_m = float(np.mean(d_costs))
    dq_m = float(np.mean(d_qalys))
    dc_se = float(np.std(d_costs, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else 0.0
    dq_se = float(np.std(d_qalys, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else 0.0
    inmb_m = float(np.mean(inmb_100k))
    inmb_se = float(np.std(inmb_100k, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else 0.0
    icer = dc_m / dq_m
    icers_rep = [dc / dq for dc, dq in zip(d_costs, d_qalys)]
    icer_se = float(np.std(icers_rep, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else 0.0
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


def main():
    t0 = time.time()
    N_I_FIFO = 40_000
    N_T_30Y = 30 * 365

    _, profiles = load_thl_profiles(DATA_PATH)
    p_phc_anchor = profiles["Medium"]
    fifo_rows = []

    for pname in ["No-waiting", "Low", "Medium", "High"]:
        p = profiles[pname]
        p_phc = p if pname == "No-waiting" else p_phc_anchor
        cap_rate, f_no_reps = calibrate_fifo_stationary(
            p_phc, p["shc_gt180"], n_i=N_I_FIFO, n_t=N_T_30Y
        )
        if f_no_reps is None:
            f_no_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, False, 1)

        cap_10k = round(cap_rate * 10000.0, 4)
        print(
            f"Calibrated {pname}: cap={cap_10k:.4f}/10k | sim>180={np.mean([r[2] for r in f_no_reps])*100:.2f}% | mean={np.mean([r[3] for r in f_no_reps]):.1f}d",
            flush=True,
        )

        # 1. Demand-neutral (Archetype 1)
        f_tr1_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 1)
        row_f1 = summarize_replicates([r[:2] for r in f_no_reps], [r[:2] for r in f_tr1_reps])
        arr_no = float(np.mean([r[5] for r in f_no_reps]))
        arr_tr1 = float(np.mean([r[5] for r in f_tr1_reps]))
        row_f1.update({
            "Model": "Endogenous FIFO",
            "Scenario": "Archetype 1 (Demand-neutral)",
            "Profile": pname,
            "cap_per_10k_day": cap_10k,
            "arr_notrt_10k_day": round(arr_no, 4),
            "arr_trt_10k_day": round(arr_tr1, 4),
            "rho_notrt": round(arr_no / (cap_rate * 10000.0), 3) if cap_rate > 0 else 0.0,
            "rho_trt": round(arr_tr1 / (cap_rate * 10000.0), 3) if cap_rate > 0 else 0.0,
            "sim_shc_gt180_notrt_pct": round(float(np.mean([r[2] for r in f_no_reps])) * 100.0, 2),
            "sim_shc_gt180_trt_pct": round(float(np.mean([r[2] for r in f_tr1_reps])) * 100.0, 2),
            "sim_mean_wait_notrt_d": round(float(np.mean([r[3] for r in f_no_reps])), 1),
            "sim_mean_wait_trt_d": round(float(np.mean([r[3] for r in f_tr1_reps])), 1),
        })
        fifo_rows.append(row_f1)

        # 2. Queue-bypassing (Archetype 3)
        f_tr3_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 3)
        row_f3 = summarize_replicates([r[:2] for r in f_no_reps], [r[:2] for r in f_tr3_reps])
        row_f3.update({
            "Model": "Endogenous FIFO",
            "Scenario": "Archetype 3 (Queue-bypassing)",
            "Profile": pname,
            "cap_per_10k_day": cap_10k,
            "arr_notrt_10k_day": round(arr_no, 4),
            "arr_trt_10k_day": 0.0,
            "rho_notrt": round(arr_no / (cap_rate * 10000.0), 3) if cap_rate > 0 else 0.0,
            "rho_trt": 0.0,
            "sim_shc_gt180_notrt_pct": round(float(np.mean([r[2] for r in f_no_reps])) * 100.0, 2),
            "sim_shc_gt180_trt_pct": 0.0,
            "sim_mean_wait_notrt_d": round(float(np.mean([r[3] for r in f_no_reps])), 1),
            "sim_mean_wait_trt_d": 0.0,
        })
        fifo_rows.append(row_f3)

        # 3. Demand-increasing (+15% SHC referral rate) across Low, Medium, High
        if pname in ("Low", "Medium", "High"):
            p_s1s2_up = P_S1S2_DAY * 1.15
            d_no_reps = [
                simulate_cohort_numba(
                    N_I_FIFO, N_T_30Y, p_phc["p0"], p_phc["p7"], p_phc["p14"], p_phc["p90"], p["shc_gt180"],
                    False, 1, N_T_30Y, s, True
                )
                for s in SEEDS
            ]
            d_tr_reps = [
                simulate_cohort_numba(
                    N_I_FIFO, N_T_30Y, p_phc["p0"], p_phc["p7"], p_phc["p14"], p_phc["p90"], p["shc_gt180"],
                    True, 1, N_T_30Y, s, True, p_s1s2_up
                )
                for s in SEEDS
            ]
            r_dup = summarize_replicates([r[:2] for r in d_no_reps], [r[:2] for r in d_tr_reps])
            d_w_no = float(np.mean([np.sum(r[10]) / np.sum(r[8]) for r in d_no_reps]))
            d_w_tr = float(np.mean([np.sum(r[10]) / np.sum(r[8]) for r in d_tr_reps]))
            r_dup.update({
                "Model": "Distributional Delay",
                "Scenario": "Demand-increasing (+15% SHC referral)",
                "Profile": pname,
                "cap_per_10k_day": 0.0,
                "arr_notrt_10k_day": round(arr_no, 4),
                "arr_trt_10k_day": round(arr_no * 1.15, 4),
                "rho_notrt": 0.0,
                "rho_trt": 0.0,
                "sim_shc_gt180_notrt_pct": round(p["shc_gt180"] * 100.0, 2),
                "sim_shc_gt180_trt_pct": round(p["shc_gt180"] * 100.0, 2),
                "sim_mean_wait_notrt_d": round(d_w_no, 1),
                "sim_mean_wait_trt_d": round(d_w_tr, 1),
            })
            fifo_rows.append(r_dup)

            f_up_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 1, p_s1s2_up)
            r_fup = summarize_replicates([r[:2] for r in f_no_reps], [r[:2] for r in f_up_reps])
            arr_up = float(np.mean([r[5] for r in f_up_reps]))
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
                "sim_shc_gt180_trt_pct": round(float(np.mean([r[2] for r in f_up_reps])) * 100.0, 2),
                "sim_mean_wait_notrt_d": round(float(np.mean([r[3] for r in f_no_reps])), 1),
                "sim_mean_wait_trt_d": round(float(np.mean([r[3] for r in f_up_reps])), 1),
            })
            fifo_rows.append(r_fup)

    df_fifo = pd.DataFrame(fifo_rows)
    df_fifo.to_csv(RESULTS_DIR / "sensitivity_fifo.csv", index=False)
    print(f"Done in {time.time() - t0:.2f} s", flush=True)
    print(df_fifo[[
        "Model", "Scenario", "Profile", "cap_per_10k_day", "arr_notrt_10k_day",
        "rho_notrt", "rho_trt", "sim_shc_gt180_notrt_pct", "sim_shc_gt180_trt_pct",
        "sim_mean_wait_notrt_d", "sim_mean_wait_trt_d", "icer", "rep_se_icer", "inmb_100k"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
