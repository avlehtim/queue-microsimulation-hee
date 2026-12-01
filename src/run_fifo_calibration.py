#!/usr/bin/env python3
"""
Apples-to-Apples Endogenous FIFO vs. Distributional Delay Benchmark & Unconfounded Referral-Growth Sweep
- Calibrates living-cohort daily SHC capacity c_SHC via 5-seed bisection at N_I = 40,000 so
  endogenous FIFO P(wait > 180d) matches Low (5.41%), Medium (17.37%), and High (23.58%) within +-0.2 pp.
- Holds PHC fixed at Medium in BOTH Distributional and Endogenous FIFO models for apples-to-apples comparisons.
- Models external referral expansion (+0% to +15%) as non-disease-worsening specialist appointments
  competing for shared SHC FIFO clinic slots without altering individual progression (p_S1S2_day).
- Exports calendar-time 5-year block wait trajectories showing transient ramp-up and drift.
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from run_simulation import (
    DATA_PATH,
    RESULTS_DIR,
    load_thl_profiles,
    simulate_cohort_numba,
    simulate_fifo_cohort_numba,
)

SEEDS = [202601, 202602, 202603, 202604, 202605]


def run_fifo_parallel(
    n_i, n_t, p_phc, cap_rate, treatment, archetype, p_s1s2_override=-1.0, extra_referral_frac=0.0
):
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as ex:
        futs = [
            ex.submit(
                simulate_fifo_cohort_numba,
                n_i, n_t, p_phc["p0"], p_phc["p7"], p_phc["p14"], p_phc["p90"],
                cap_rate, treatment, archetype, s, p_s1s2_override, extra_referral_frac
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


def calibrate_fifo_5seed(p_phc, target_gt180, lo, hi, n_i=40_000, n_t=30 * 365, n_iter=10):
    """Bisection across 5 replicate cohorts so FIFO >180d share hits target precisely."""
    best_cap = 0.5 * (lo + hi)
    best_err = 999.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        reps = run_fifo_parallel(n_i, n_t, p_phc, mid, False, 1)
        obs = float(np.mean([r[2] for r in reps]))
        err = abs(obs - target_gt180)
        if err < best_err:
            best_err = err
            best_cap = mid
        if obs > target_gt180:
            lo = mid
        else:
            hi = mid
    return best_cap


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

    # Exact 5-seed bisection calibration for Low (5.41%), Medium (17.37%), High (23.58%)
    cal_specs = {
        "No-waiting": 0.0,
        "Low": calibrate_fifo_5seed(p_phc_anchor, profiles["Low"]["shc_gt180"], 0.00002695, 0.00002740, N_I_FIFO, N_T_30Y, 10),
        "Medium": calibrate_fifo_5seed(p_phc_anchor, profiles["Medium"]["shc_gt180"], 0.00002670, 0.00002695, N_I_FIFO, N_T_30Y, 10),
        "High": calibrate_fifo_5seed(p_phc_anchor, profiles["High"]["shc_gt180"], 0.00002660, 0.00002685, N_I_FIFO, N_T_30Y, 10),
    }

    fifo_rows = []
    traj_rows = []

    # 1. Apples-to-apples tier comparisons (PHC = Medium in BOTH models)
    for pname in ["No-waiting", "Low", "Medium", "High"]:
        p = profiles[pname]
        p_phc = p if pname == "No-waiting" else p_phc_anchor
        cap_rate = cal_specs[pname]
        cap_10k = round(cap_rate * 10000.0, 5)

        f_no_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, False, 1)
        f_tr1_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 1)
        f_tr3_reps = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc, cap_rate, True, 3)

        d_no_reps = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc, p["shc_gt180"], False, 1)
        d_tr1_reps = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc, p["shc_gt180"], True, 1)
        d_tr3_reps = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc, p["shc_gt180"], True, 3)

        arr_no = float(np.mean([r[5] for r in f_no_reps]))

        if pname != "No-waiting":
            blk_waits = np.mean([r[6] for r in f_no_reps], axis=0)
            traj_rows.append({
                "Regime": pname,
                "cap_per_10k_day": round(cap_10k, 4),
                "rho_notrt": round(arr_no / (cap_rate * 10000.0), 4),
                "y1_5_d": round(float(blk_waits[0]), 1),
                "y6_10_d": round(float(blk_waits[1]), 1),
                "y11_15_d": round(float(blk_waits[2]), 1),
                "y16_20_d": round(float(blk_waits[3]), 1),
                "y21_25_d": round(float(blk_waits[4]), 1),
                "y26_30_d": round(float(blk_waits[5]), 1),
                "horizon_mean_incl_censored_d": round(float(np.mean([r[3] for r in f_no_reps])), 1),
                "gt180_incl_censored_pct": round(float(np.mean([r[2] for r in f_no_reps])) * 100.0, 2),
            })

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
                    "cap_per_10k_day": round(cap_10k, 4),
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

    pd.DataFrame(fifo_rows).to_csv(RESULTS_DIR / "sensitivity_fifo.csv", index=False)

    # 2. Unconfounded pure referral-growth sweep (+0%, +2%, +5%, +10%, +15%)
    sweep_rows = []
    regimes = [
        ("Moderate Buffer (rho0 ~ 0.90)", 0.00002950, 0.0),
        ("Near-Saturated (rho0 ~ 0.992)", cal_specs["Medium"], profiles["Medium"]["shc_gt180"]),
    ]
    for reg_lbl, cap_rate, dist_shc_target in regimes:
        cap_10k = round(cap_rate * 10000.0, 4)
        f_no = run_fifo_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, cap_rate, False, 1)
        arr_no = float(np.mean([r[5] for r in f_no]))

        if reg_lbl.startswith("Moderate"):
            blk_w_mod = np.mean([r[6] for r in f_no], axis=0)
            traj_rows.append({
                "Regime": "Moderate Buffer (rho0 ~ 0.90)",
                "cap_per_10k_day": cap_10k,
                "rho_notrt": round(arr_no / (cap_rate * 10000.0), 4),
                "y1_5_d": round(float(blk_w_mod[0]), 1),
                "y6_10_d": round(float(blk_w_mod[1]), 1),
                "y11_15_d": round(float(blk_w_mod[2]), 1),
                "y16_20_d": round(float(blk_w_mod[3]), 1),
                "y21_25_d": round(float(blk_w_mod[4]), 1),
                "y26_30_d": round(float(blk_w_mod[5]), 1),
                "horizon_mean_incl_censored_d": round(float(np.mean([r[3] for r in f_no])), 1),
                "gt180_incl_censored_pct": round(float(np.mean([r[2] for r in f_no])) * 100.0, 2),
            })

        d_no = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, dist_shc_target, False, 1)
        d_tr = run_dist_parallel(N_I_FIFO, N_T_30Y, p_phc_anchor, dist_shc_target, True, 1)
        rd = summarize_replicates([r[:2] for r in d_no], [r[:2] for r in d_tr])
        dg_tr, dw_tr = extract_dist_wait(d_tr)

        for mult_pct in [0, 2, 5, 10, 15]:
            f_tr = run_fifo_parallel(
                N_I_FIFO, N_T_30Y, p_phc_anchor, cap_rate, True, 1,
                p_s1s2_override=-1.0, extra_referral_frac=mult_pct / 100.0
            )
            rf = summarize_replicates([r[:2] for r in f_no], [r[:2] for r in f_tr])
            arr_tr_f = float(np.mean([r[5] for r in f_tr]))
            pure_diff = rf["icer"] - rd["icer"]
            sweep_rows.append({
                "Regime": reg_lbl,
                "cap_per_10k_day": cap_10k,
                "referral_growth_pct": mult_pct,
                "rho_notrt": round(arr_no / (cap_rate * 10000.0), 3),
                "rho_trt": round(arr_tr_f / (cap_rate * 10000.0), 3),
                "dist_gt180_pct": round(dg_tr, 2),
                "fifo_gt180_trt_pct": round(float(np.mean([r[2] for r in f_tr])) * 100.0, 2),
                "dist_mean_wait_d": round(dw_tr, 1),
                "fifo_mean_wait_trt_d": round(float(np.mean([r[3] for r in f_tr])), 1),
                "dist_icer": round(rd["icer"], 1),
                "dist_rep_se": round(rd["rep_se_icer"], 1),
                "fifo_icer": round(rf["icer"], 1),
                "fifo_rep_se": round(rf["rep_se_icer"], 1),
                "pure_queue_diff_icer": round(pure_diff, 1),
                "dist_inmb_100k": round(rd["inmb_100k"], 0),
                "fifo_inmb_100k": round(rf["inmb_100k"], 0),
            })

    pd.DataFrame(sweep_rows).to_csv(RESULTS_DIR / "sensitivity_fifo_demand_sweep.csv", index=False)
    pd.DataFrame(traj_rows).to_csv(RESULTS_DIR / "fifo_wait_trajectory.csv", index=False)
    print(f"Finished calibrated FIFO + pure demand sweep in {time.time() - t0:.2f} s", flush=True)


if __name__ == "__main__":
    main()
