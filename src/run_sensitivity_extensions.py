#!/usr/bin/env python3
"""
Sensitivity Extensions: Weibull SHC Shape, Archetype 2 Non-Proportionality, and Second-Order PSA
1. Non-exponential SHC waiting-time shape check (Weibull k=0.7 [triage] & k=1.5 [clearance] vs k=1.0)
2. Archetype 2 non-proportionality sensitivity (no S2 utility add-on; €2,000 initiation cost)
3. Second-order Probabilistic Sensitivity Analysis (PSA, N_PSA = 200 outer draws x N_I = 5,000 inner pairs)
"""
import math
import time
import numba as nb
import numpy as np
import pandas as pd

from run_simulation import (
    DATA_PATH,
    RESULTS_DIR,
    ANNUAL_DISCOUNT,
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
    PHC_EFF_PROB,
    SHC_EFF_PROB,
    _next_u64,
    _rand01,
    _draw_phc_wait,
    load_thl_profiles,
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
                # Draw PHC wait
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

    return costs, qalys


def main():
    t0 = time.time()
    N_T = 30 * 365
    SEED = 202601
    _, profiles = load_thl_profiles(DATA_PATH)

    # 1. Weibull SHC shape sensitivity (N_I = 100,000, Medium & High, Arch 1-3)
    shape_rows = []
    for pname in ["Medium", "High"]:
        p = profiles[pname]
        for k_val, shape_lbl, cv in [
            (0.7, "Weibull (k=0.7, heavy-tail)", 1.46),
            (1.0, "Exponential (k=1.0, base)", 1.00),
            (1.5, "Weibull (k=1.5, clearance)", 0.68),
        ]:
            mean_theory = (180.0 / ((-math.log(p["shc_gt180"])) ** (1.0 / k_val))) * math.gamma(1.0 + 1.0 / k_val)
            for aid in [1, 2, 3]:
                u_s2_t = U_S2_TRT if aid == 2 else U_S2
                r_no = simulate_general_numba(
                    100_000, N_T, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], k_val,
                    False, aid, SEED, C_TRT, U_TRT, u_s2_t, 0.50, 0.0
                )
                r_tr = simulate_general_numba(
                    100_000, N_T, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], k_val,
                    True, aid, SEED, C_TRT, U_TRT, u_s2_t, 0.50, 0.0
                )
                s = summarize_pair(r_no, r_tr)
                s.update({
                    "Profile": pname,
                    "Archetype_ID": aid,
                    "SHC_Shape": shape_lbl,
                    "weibull_k": k_val,
                    "theoretical_cv": cv,
                    "theoretical_mean_wait_d": round(mean_theory, 1),
                })
                shape_rows.append(s)
    df_shape = pd.DataFrame(shape_rows)
    df_shape.to_csv(RESULTS_DIR / "sensitivity_shc_shape.csv", index=False)
    print("SHC shape check finished in", round(time.time() - t0, 1), "s", flush=True)

    # 2. Archetype 2 Non-Proportionality Sensitivity (N_I = 100,000)
    t1 = time.time()
    np_rows = []
    for pname in ["No-waiting", "Low", "Medium", "High"]:
        p = profiles[pname]
        for scen_lbl, u_s2_t, fee in [
            ("Proportional (+0.20 in S2, no fee)", U_S2_TRT, 0.0),
            ("No S2 utility gain (uS2,Trt=0.50)", U_S2, 0.0),
            ("Upfront €2,000 initiation fee", U_S2_TRT, 2000.0),
        ]:
            r_no = simulate_general_numba(
                100_000, N_T, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], 1.0,
                False, 2, SEED, C_TRT, U_TRT, u_s2_t, 0.50, fee
            )
            r_tr = simulate_general_numba(
                100_000, N_T, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"], 1.0,
                True, 2, SEED, C_TRT, U_TRT, u_s2_t, 0.50, fee
            )
            s = summarize_pair(r_no, r_tr)
            s.update({"Profile": pname, "Scenario": scen_lbl})
            np_rows.append(s)
    df_np = pd.DataFrame(np_rows)
    df_np.to_csv(RESULTS_DIR / "sensitivity_arch2_nonprop.csv", index=False)
    print("Arch 2 non-prop check finished in", round(time.time() - t1, 1), "s", flush=True)

    # 3. Second-order PSA (N_PSA = 200 outer draws x N_I = 5,000 inner pairs; High vs No-waiting, Arch 1-3)
    t2 = time.time()
    rng_psa = np.random.default_rng(202612)
    N_PSA = 200
    N_I_INNER = 5_000
    psa_records = []

    def beta_params(mean, sd):
        v = sd * sd
        a = mean * (mean * (1.0 - mean) / v - 1.0)
        b = (1.0 - mean) * (mean * (1.0 - mean) / v - 1.0)
        return a, b

    a_eff, b_eff = beta_params(0.50, 0.08)
    # Scale du in (0, 0.25) via Beta on du/0.25 (mean 0.80, sd 0.12)
    a_du, b_du = beta_params(0.80, 0.12)
    # Gamma shape/scale for c_trt (mean 12000, sd 1800)
    k_cost = (12000.0 / 1800.0) ** 2
    th_cost = (1800.0 ** 2) / 12000.0

    for m in range(N_PSA):
        c_trt_yr = float(rng_psa.gamma(k_cost, th_cost))
        du_trt = 0.25 * float(rng_psa.beta(a_du, b_du))
        p_eff_m = float(rng_psa.beta(a_eff, b_eff))
        shc_high_m = float(rng_psa.uniform(0.202, 0.276))

        c_trt_d = c_trt_yr / 365.0
        u_s1_t_d = (0.75 + du_trt) / 365.0

        for pname in ["No-waiting", "High"]:
            p = profiles[pname]
            shc_val = 0.0 if pname == "No-waiting" else shc_high_m
            for aid in [1, 2, 3]:
                u_s2_t_d = ((0.50 + du_trt) / 365.0) if aid == 2 else U_S2
                r_no = simulate_general_numba(
                    N_I_INNER, N_T, p["p0"], p["p7"], p["p14"], p["p90"], shc_val, 1.0,
                    False, aid, SEED + m * 17, c_trt_d, u_s1_t_d, u_s2_t_d, p_eff_m, 0.0
                )
                r_tr = simulate_general_numba(
                    N_I_INNER, N_T, p["p0"], p["p7"], p["p14"], p["p90"], shc_val, 1.0,
                    True, aid, SEED + m * 17, c_trt_d, u_s1_t_d, u_s2_t_d, p_eff_m, 0.0
                )
                dc = float(np.mean(r_tr[0]) - np.mean(r_no[0]))
                dq = float(np.mean(r_tr[1]) - np.mean(r_no[1]))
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
    for pname in ["No-waiting", "High"]:
        for aid in [1, 2, 3]:
            sub = df_psa_raw[(df_psa_raw["Profile"] == pname) & (df_psa_raw["Archetype_ID"] == aid)]
            summary_psa.append({
                "Profile": pname,
                "Archetype_ID": aid,
                "mean_icer": round(float(sub["inc_cost"].mean() / sub["inc_qaly"].mean()), 0),
                "icer_q025": round(float(sub["icer"].quantile(0.025)), 0),
                "icer_q975": round(float(sub["icer"].quantile(0.975)), 0),
                "mean_inmb_100k": round(float(sub["inmb_100k"].mean()), 0),
                "inmb_q025": round(float(sub["inmb_100k"].quantile(0.025)), 0),
                "inmb_q975": round(float(sub["inmb_100k"].quantile(0.975)), 0),
                "prob_ce_100k_pct": round(float((sub["inmb_100k"] > 0).mean()) * 100.0, 1),
            })
    df_psa = pd.DataFrame(summary_psa)
    df_psa.to_csv(RESULTS_DIR / "sensitivity_psa.csv", index=False)
    print("PSA finished in", round(time.time() - t2, 1), "s (total", round(time.time() - t0, 1), "s)", flush=True)
    print("=== SHC Shape Sensitivity ===")
    print(df_shape[["Profile", "Archetype_ID", "SHC_Shape", "theoretical_mean_wait_d", "icer", "inmb_100k"]].to_string(index=False))
    print("=== Arch 2 Non-Proportionality ===")
    print(df_np[["Scenario", "Profile", "inc_cost", "inc_qaly", "icer", "inmb_100k"]].to_string(index=False))
    print("=== Second-Order PSA Summary ===")
    print(df_psa.to_string(index=False))


if __name__ == "__main__":
    main()
