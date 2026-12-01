#!/usr/bin/env python3
"""
Sensitivity Extensions: Weibull SHC Shape, Archetype 2 Non-Proportionality, 60-Year Horizon,
Cross-Profile Paired MCSEs, and Second-Order Probabilistic Sensitivity Analysis
"""
import math
import time
import numba as nb
import numpy as np
import pandas as pd

from run_simulation import (
    DATA_PATH,
    RESULTS_DIR,
    DAILY_DISCOUNT,
    P_HD_DAY,
    P_HS1_DAY,
    P_S1H_DAY,
    P_S1S2_DAY,
    P_S1D_DAY,
    P_S2D_DAY,
    C_H,
    C_S1,
    C_S2,
    C_TRT,
    U_H,
    U_S1,
    U_S2,
    U_TRT,
    U_S2_TRT,
    _next_u64,
    _rand01,
    load_thl_profiles,
    simulate_cohort_numba,
    summarize_pair,
)


@nb.njit(parallel=True)
def simulate_general_numba(
    n_i: int,
    n_t: int,
    p0: float,
    p7: float,
    p14: float,
    p90: float,
    shc_gt180: float,
    shc_k: float,
    treatment: bool,
    archetype: int,
    base_seed: int,
    c_trt_day: float,
    u_s1_trt_day: float,
    u_s2_trt_day: float,
    p_eff: float,
    init_fee: float,
):
    v_dw = np.empty(n_t + 1, dtype=np.float64)
    inv_disc = 1.0 / (1.0 + DAILY_DISCOUNT)
    cur_dw = 1.0
    for t in range(n_t + 1):
        v_dw[t] = cur_dw
        cur_dw *= inv_disc

    shc_scale = 0.0
    if shc_gt180 > 1e-9:
        shc_scale = 180.0 / ((-math.log(shc_gt180)) ** (1.0 / shc_k))

    costs = np.empty(n_i, dtype=np.float64)
    qalys = np.empty(n_i, dtype=np.float64)
    shc_cnt = np.zeros(n_i, dtype=np.int32)
    shc_sum_w = np.zeros(n_i, dtype=np.int64)

    for i in nb.prange(n_i):
        rng = np.uint64(base_seed + i * 104729 + 1)
        rng, _ = _next_u64(rng)
        rng, _ = _next_u64(rng)

        state = 0
        phc_wt = 0
        shc_wt = 0
        phc_success = False
        shc_success = False
        initiated = False
        s_cnt = 0
        s_sum = 0

        ind_cost = C_H * v_dw[0]
        ind_qaly = U_H * v_dw[0]

        for t in range(n_t):
            if state == 3:
                break

            rng, u_trans = _rand01(rng)
            rng, u_w1 = _rand01(rng)
            rng, u_w2 = _rand01(rng)
            rng, u_eff = _rand01(rng)

            if state == 0:
                p0_t = 1.0 - P_HS1_DAY - P_HD_DAY
                p1_t = P_HS1_DAY
                p2_t = 0.0
            elif state == 1:
                if phc_wt == 0 and phc_success:
                    p0_t = 1.0 - P_S1S2_DAY - P_S1D_DAY
                    p1_t = 0.0
                    p2_t = P_S1S2_DAY
                else:
                    p0_t = P_S1H_DAY
                    p1_t = 1.0 - P_S1H_DAY - P_S1S2_DAY - P_S1D_DAY
                    p2_t = P_S1S2_DAY
                    if phc_wt > 0:
                        phc_wt -= 1
            else:
                if shc_wt == 0 and shc_success:
                    p0_t = 0.0
                    p1_t = 1.0 - P_S2D_DAY
                    p2_t = 0.0
                else:
                    p0_t = 0.0
                    p1_t = 0.0
                    p2_t = 1.0 - P_S2D_DAY
                    if shc_wt > 0:
                        shc_wt -= 1

            if u_trans < p0_t:
                nst = 0
            elif u_trans < p0_t + p1_t:
                nst = 1
            elif u_trans < p0_t + p1_t + p2_t:
                nst = 2
            else:
                nst = 3

            if nst == 1 and (state == 0 or state == 2):
                if u_w1 <= p0:
                    w_p = 0
                elif u_w1 <= p7:
                    w_p = min(7, 1 + int(u_w2 * 7.0))
                elif u_w1 <= p14:
                    w_p = min(14, 8 + int(u_w2 * 7.0))
                elif u_w1 <= p90:
                    w_p = min(90, 15 + int(u_w2 * 76.0))
                else:
                    w_p = min(180, 91 + int(u_w2 * 90.0))
                phc_wt = w_p
                phc_success = (u_eff <= p_eff)
            elif nst == 2 and state == 1:
                if shc_scale <= 0.0 or (archetype == 3 and treatment):
                    shc_wt = 0
                else:
                    t_c = shc_scale * ((-math.log(u_w1)) ** (1.0 / shc_k))
                    w_s = int(math.ceil(t_c))
                    shc_wt = w_s if w_s >= 1 else 1
                s_cnt += 1
                s_sum += shc_wt
                shc_success = (u_eff <= p_eff)

            state = nst

            if state == 0:
                sc, su = C_H, U_H
            elif state == 1:
                if archetype == 2:
                    act = treatment and (phc_wt == 0)
                    sc = C_S1 + (c_trt_day if act else 0.0)
                    su = u_s1_trt_day if act else U_S1
                    if act and (not initiated):
                        sc += init_fee
                        initiated = True
                else:
                    sc = C_S1 + (c_trt_day if treatment else 0.0)
                    su = u_s1_trt_day if treatment else U_S1
            elif state == 2:
                if archetype == 2:
                    act = treatment and (shc_wt == 0)
                    sc = C_S2 + (c_trt_day if act else 0.0)
                    su = u_s2_trt_day if act else U_S2
                    if act and (not initiated):
                        sc += init_fee
                        initiated = True
                else:
                    sc = C_S2 + (c_trt_day if treatment else 0.0)
                    su = U_S2
            else:
                sc, su = 0.0, 0.0

            ind_cost += sc * v_dw[t + 1]
            ind_qaly += su * v_dw[t + 1]

        costs[i] = ind_cost
        qalys[i] = ind_qaly
        shc_cnt[i] = s_cnt
        shc_sum_w[i] = s_sum

    return costs, qalys, shc_cnt, shc_sum_w


def paired_ratio_se(x, y):
    n = len(x)
    mx = float(np.mean(x))
    my = float(np.mean(y))
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    cxy = float(np.cov(x, y, ddof=1)[0, 1])
    var_r = (vx / (my * my) - 2.0 * mx * cxy / (my ** 3) + (mx * mx) * vy / (my ** 4)) / n
    return math.sqrt(max(0.0, var_r))


def weibull_stock_gt_h(H: float, beta: float, k_val: float) -> float:
    """
    Stationary renewal stock tail probability P_stock(T_elapsed > H) = int_H^inf S(t) dt / E[T]
    = (1 / Gamma(1/k)) * int_{x0}^inf u^(1/k - 1) exp(-u) du, evaluated via u = x0 + s^2 on [0, 8].
    """
    x0 = (H / beta) ** k_val
    p = 1.0 / k_val
    M = 2000
    a, b = 0.0, 8.0
    h = (b - a) / M

    def f(s):
        u = x0 + s * s
        return 2.0 * s * (u ** (p - 1.0)) * math.exp(-u)

    total = f(a) + f(b)
    for j in range(1, M):
        s_j = a + j * h
        total += (4.0 if j % 2 == 1 else 2.0) * f(s_j)
    return ((h / 3.0) * total) / math.gamma(p)


def calibrate_weibull_stock_flow_eq(H: float, k_val: float, target_stock_gt_h: float) -> float:
    """Invert P_stock(>H; beta, k) = target via bisection, returning equivalent P_flow(>H) = exp(-(H/beta)^k)."""
    if abs(k_val - 1.0) < 1e-12:
        return target_stock_gt_h
    lo, hi = 5.0, 1200.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if weibull_stock_gt_h(H, mid, k_val) > target_stock_gt_h:
            hi = mid
        else:
            lo = mid
    beta_star = 0.5 * (lo + hi)
    return math.exp(-((H / beta_star) ** k_val))


def main():
    t0 = time.time()
    N_T_30Y = 30 * 365
    N_T_60Y = 60 * 365
    SEED = 202601
    _, profiles = load_thl_profiles(DATA_PATH)

    # 1. Weibull SHC shape sensitivity: BOTH Flow-calibrated and Stationary-Stock-calibrated
    shape_rows = []
    for pname in ["Medium", "High"]:
        p = profiles[pname]
        target_p = p["shc_gt180"]
        for k_val, shape_lbl, cv in [
            (0.7, "Weibull (k=0.7, heavy-tail)", 1.46),
            (1.0, "Exponential (k=1.0, base)", 1.00),
            (1.5, "Weibull (k=1.5, clearance)", 0.68),
        ]:
            cal_modes = [("Flow tail P_flow(>180)", target_p)]
            if abs(k_val - 1.0) > 1e-12:
                cal_modes.append(("Stock tail P_stock(>180)", calibrate_weibull_stock_flow_eq(180.0, k_val, target_p)))
            for cal_lbl, p_flow_arg in cal_modes:
                beta_val = 180.0 / ((-math.log(p_flow_arg)) ** (1.0 / k_val))
                mean_theory = beta_val * math.gamma(1.0 + 1.0 / k_val)
                p_stock_val = weibull_stock_gt_h(180.0, beta_val, k_val)
                for aid in [1, 2, 3]:
                    u_s2_t = U_S2_TRT if aid == 2 else U_S2
                    r_no = simulate_general_numba(
                        100_000, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p_flow_arg, k_val,
                        False, aid, SEED, C_TRT, U_TRT, u_s2_t, 0.50, 0.0
                    )
                    r_tr = simulate_general_numba(
                        100_000, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p_flow_arg, k_val,
                        True, aid, SEED, C_TRT, U_TRT, u_s2_t, 0.50, 0.0
                    )
                    sim_w = float(np.sum(r_no[3])) / float(np.sum(r_no[2]))
                    s = summarize_pair(r_no[:2], r_tr[:2])
                    s.update({
                        "Profile": pname,
                        "Archetype_ID": aid,
                        "Calibration": cal_lbl,
                        "SHC_Shape": shape_lbl,
                        "weibull_k": k_val,
                        "scale_beta_d": round(beta_val, 2),
                        "flow_gt180_pct": round(p_flow_arg * 100.0, 2),
                        "stock_gt180_pct": round(p_stock_val * 100.0, 2),
                        "theoretical_cv": cv,
                        "theoretical_mean_wait_d": round(mean_theory, 1),
                        "sim_mean_wait_d": round(sim_w, 1),
                    })
                    shape_rows.append(s)
    pd.DataFrame(shape_rows).to_csv(RESULTS_DIR / "sensitivity_shc_shape.csv", index=False)

    # 2. Archetype 2 Non-Proportionality Sensitivity (N_I = 100,000)
    np_rows = []
    for pname in ["No-waiting", "Low", "Medium", "High"]:
        p = profiles[pname]
        for scen_lbl, u_s2_t, fee in [
            ("Proportional (+0.20 in S2, no fee)", U_S2_TRT, 0.0),
            ("No S2 utility gain (uS2,Trt=0.50)", U_S2, 0.0),
            ("Upfront EUR 2,000 initiation fee", U_S2_TRT, 2000.0),
        ]:
            r_no = simulate_general_numba(
                100_000, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], 1.0,
                False, 2, SEED, C_TRT, U_TRT, u_s2_t, 0.50, fee
            )
            r_tr = simulate_general_numba(
                100_000, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], 1.0,
                True, 2, SEED, C_TRT, U_TRT, u_s2_t, 0.50, fee
            )
            s = summarize_pair(r_no[:2], r_tr[:2])
            s.update({"Profile": pname, "Scenario": scen_lbl})
            np_rows.append(s)
    pd.DataFrame(np_rows).to_csv(RESULTS_DIR / "sensitivity_arch2_nonprop.csv", index=False)

    # 3. 60-year horizon (age 25 to 85) across all 4 profiles x 3 archetypes (N_I = 100,000)
    h60_rows = []
    for pname in ["No-waiting", "Low", "Medium", "High"]:
        p = profiles[pname]
        for aid in [1, 2, 3]:
            r_no = simulate_cohort_numba(
                100_000, N_T_60Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
                False, aid, N_T_60Y, SEED, False
            )
            r_tr = simulate_cohort_numba(
                100_000, N_T_60Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
                True, aid, N_T_60Y, SEED, False
            )
            s = summarize_pair(r_no, r_tr)
            s.update({"Horizon": "60y (Age 25-85)", "Profile": pname, "Archetype_ID": aid})
            h60_rows.append(s)
    pd.DataFrame(h60_rows).to_csv(RESULTS_DIR / "sensitivity_horizon_60y.csv", index=False)

    # 4. CRN-paired cross-profile MCSE for (Profile - No-waiting) at N_I = 100,000
    cp_rows = []
    p_nw = profiles["No-waiting"]
    base_nw = {}
    for aid in [1, 2, 3]:
        rn = simulate_cohort_numba(100_000, N_T_30Y, p_nw["p0"], p_nw["p7"], p_nw["p14"], p_nw["p90"], 0.0, False, aid, N_T_30Y, SEED, False)
        rt = simulate_cohort_numba(100_000, N_T_30Y, p_nw["p0"], p_nw["p7"], p_nw["p14"], p_nw["p90"], 0.0, True, aid, N_T_30Y, SEED, False)
        base_nw[aid] = (rt[0] - rn[0], rt[1] - rn[1])

    for pname in ["Low", "Medium", "High"]:
        p = profiles[pname]
        for aid in [1, 2, 3]:
            rn = simulate_cohort_numba(100_000, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], False, aid, N_T_30Y, SEED, False)
            rt = simulate_cohort_numba(100_000, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], True, aid, N_T_30Y, SEED, False)
            dc_p = rt[0] - rn[0]
            dq_p = rt[1] - rn[1]
            dc_0, dq_0 = base_nw[aid]

            diff_dc = dc_p - dc_0
            diff_dq = dq_p - dq_0
            diff_inmb = (100000.0 * dq_p - dc_p) - (100000.0 * dq_0 - dc_0)

            icer_p = float(np.mean(dc_p) / np.mean(dq_p))
            icer_0 = float(np.mean(dc_0) / np.mean(dq_0))
            delta_icer = icer_p - icer_0

            z_p = (dc_p - icer_p * dq_p) / float(np.mean(dq_p))
            z_0 = (dc_0 - icer_0 * dq_0) / float(np.mean(dq_0))
            se_delta_icer = float(np.std(z_p - z_0, ddof=1) / math.sqrt(len(z_p)))
            se_unpaired_icer = math.sqrt(paired_ratio_se(dc_p, dq_p) ** 2 + paired_ratio_se(dc_0, dq_0) ** 2)

            cp_rows.append({
                "Archetype_ID": aid,
                "Profile": pname,
                "delta_inc_cost": round(float(np.mean(diff_dc)), 2),
                "paired_se_delta_inc_cost": round(float(np.std(diff_dc, ddof=1) / math.sqrt(len(diff_dc))), 2),
                "delta_inc_qaly": round(float(np.mean(diff_dq)), 5),
                "paired_se_delta_inc_qaly": round(float(np.std(diff_dq, ddof=1) / math.sqrt(len(diff_dq))), 5),
                "delta_icer": round(delta_icer, 1),
                "paired_se_delta_icer": round(se_delta_icer, 1),
                "unpaired_se_delta_icer": round(se_unpaired_icer, 1),
                "delta_inmb_100k": round(float(np.mean(diff_inmb)), 2),
                "paired_se_delta_inmb_100k": round(float(np.std(diff_inmb, ddof=1) / math.sqrt(len(diff_inmb))), 2),
            })
    pd.DataFrame(cp_rows).to_csv(RESULTS_DIR / "cross_profile_mcse.csv", index=False)

    # 5. Second-order PSA (N_PSA = 500 outer draws x N_I = 5,000 inner pairs)
    rng_psa = np.random.default_rng(202612)
    N_PSA = 500
    N_I_INNER = 5_000
    psa_records = []

    def beta_params(mean, sd):
        v = sd * sd
        a = mean * (mean * (1.0 - mean) / v - 1.0)
        b = (1.0 - mean) * (mean * (1.0 - mean) / v - 1.0)
        return a, b

    a_eff, b_eff = beta_params(0.50, 0.08)
    a_du, b_du = beta_params(0.80, 0.12)
    k_cost = (12000.0 / 1800.0) ** 2
    th_cost = (1800.0 ** 2) / 12000.0

    for m in range(N_PSA):
        c_trt_yr = float(rng_psa.gamma(k_cost, th_cost))
        du_trt = 0.25 * float(rng_psa.beta(a_du, b_du))
        p_eff_m = float(rng_psa.beta(a_eff, b_eff))
        shc_high_m = float(rng_psa.uniform(0.202, 0.276))

        c_trt_d = c_trt_yr / 365.0
        u_s1_t_d = (0.75 + du_trt) / 365.0
        u_s2_t_d = (0.50 + du_trt) / 365.0

        for pname in ["No-waiting", "High"]:
            p = profiles[pname]
            shc_val = 0.0 if pname == "No-waiting" else shc_high_m
            r_no = simulate_general_numba(
                N_I_INNER, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], shc_val, 1.0,
                False, 1, SEED + m * 17, c_trt_d, u_s1_t_d, u_s2_t_d, p_eff_m, 0.0
            )
            mc_no = float(np.mean(r_no[0]))
            mq_no = float(np.mean(r_no[1]))

            for aid in [1, 2, 3]:
                u_s2_arg = u_s2_t_d if aid == 2 else U_S2
                r_tr = simulate_general_numba(
                    N_I_INNER, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], shc_val, 1.0,
                    True, aid, SEED + m * 17, c_trt_d, u_s1_t_d, u_s2_arg, p_eff_m, 0.0
                )
                dc = float(np.mean(r_tr[0])) - mc_no
                dq = float(np.mean(r_tr[1])) - mq_no
                psa_records.append({
                    "draw": m,
                    "Profile": pname,
                    "Archetype_ID": aid,
                    "inc_cost": dc,
                    "inc_qaly": dq,
                    "icer": dc / dq if dq > 0 else np.nan,
                    "inmb_100k": 100000.0 * dq - dc,
                })

    df_psa_raw = pd.DataFrame(psa_records)
    summary_psa = []
    for aid in [1, 2, 3]:
        s_nw = df_psa_raw[(df_psa_raw["Profile"] == "No-waiting") & (df_psa_raw["Archetype_ID"] == aid)].sort_values("draw")
        s_hi = df_psa_raw[(df_psa_raw["Profile"] == "High") & (df_psa_raw["Archetype_ID"] == aid)].sort_values("draw")
        ce_diff_pct = float(((s_hi["inmb_100k"].values > 0).astype(int) - (s_nw["inmb_100k"].values > 0).astype(int)).mean()) * 100.0
        for pname, sub in [("No-waiting", s_nw), ("High", s_hi)]:
            summary_psa.append({
                "Profile": pname,
                "Archetype_ID": aid,
                "n_psa": N_PSA,
                "ratio_of_means_icer": round(float(sub["inc_cost"].mean() / sub["inc_qaly"].mean()), 0),
                "mean_of_ratios_icer": round(float(sub["icer"].mean()), 0),
                "median_icer": round(float(sub["icer"].median()), 0),
                "icer_q025": round(float(sub["icer"].quantile(0.025)), 0),
                "icer_q975": round(float(sub["icer"].quantile(0.975)), 0),
                "mean_inmb_100k": round(float(sub["inmb_100k"].mean()), 0),
                "inmb_q025": round(float(sub["inmb_100k"].quantile(0.025)), 0),
                "inmb_q975": round(float(sub["inmb_100k"].quantile(0.975)), 0),
                "prob_ce_100k_pct": round(float((sub["inmb_100k"] > 0).mean()) * 100.0, 1),
                "paired_ce_shift_vs_nw_pp": 0.0 if pname == "No-waiting" else round(ce_diff_pct, 1),
            })
    pd.DataFrame(summary_psa).to_csv(RESULTS_DIR / "sensitivity_psa.csv", index=False)
    print(f"Extended sensitivity checks finished in {time.time() - t0:.2f} s", flush=True)


if __name__ == "__main__":
    main()
