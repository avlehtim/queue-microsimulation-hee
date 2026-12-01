#!/usr/bin/env python3
"""
Corrected Queue-Augmented Microsimulation Suite for PharmacoEconomics
=====================================================================
Core implementation features:
1. Exact exponential survival calibration: lambda = -ln(P_over180) / 180.
2. Exact PHC treatment recovery transition: S1 -> H when phc_wt == 0 & phc_success.
3. Zero-bias integer wait-time discretization:
   - PHC: exact piecewise discrete uniform over {0}, {1..7}, {8..14}, {15..90}, {91..180}.
   - SHC: ceil(Exp(lambda)), so P(ceil(T) > 180) = P(T > 180) = P_over180 exactly.
4. Large cohort (N_I = 100,000) with deterministic per-individual RNG streams
   (Common Random Numbers across arms) for paired MCSE computation.
5. Three intervention-constraint archetypes + continuous congestion sweep +
   horizon sensitivity (30y, 100y, 5y finite congestion) + endogenous FIFO queue comparison.
"""

import json
import math
import time
from pathlib import Path

import numba as nb
import numpy as np
import openpyxl
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "THLdata.xlsx"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load empirical THL registry benchmarks & construct Low/Medium/High profiles
# ---------------------------------------------------------------------------

def load_thl_profiles(xlsx_path: Path):
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws_pth = wb["PTH"]
    ws_esh = wb["ESH"]

    pth_rows = {}
    for row in list(ws_pth.iter_rows(values_only=True))[1:]:
        if row and row[0]:
            pth_rows[str(row[0]).strip()] = (
                float(row[1]),
                float(row[2]),
                float(row[3]),
                1.0,  # rounded 3-month cumulative to 1.0 as in original protocol, wait: keep raw for table?
                float(row[4]),
            )

    records = []
    for row in list(ws_esh.iter_rows(values_only=True))[1:]:
        if row and row[0]:
            name = str(row[0]).strip()
            p0, p7, p14, _, p90_raw = pth_rows[name]
            records.append(
                {
                    "region": name,
                    "p0": p0,
                    "p7": p7,
                    "p14": p14,
                    "p90": p90_raw,
                    "shc_gt180": float(row[1]),
                }
            )
    df = pd.DataFrame(records).sort_values("shc_gt180").reset_index(drop=True)
    # Empirical SHC congestion tiers:
    # Low: shc_gt180 < 0.10 (n=7: 2.5% to 9.1%)
    # Medium: 0.10 <= shc_gt180 < 0.20 (n=10: 11.1% to 19.6%)
    # High: shc_gt180 >= 0.20 (n=5: 20.2% to 27.6%)
    def assign_group(v):
        if v < 0.10:
            return "Low"
        elif v < 0.20:
            return "Medium"
        return "High"

    df["profile"] = df["shc_gt180"].apply(assign_group)
    profiles = {}
    profiles["No-waiting"] = {
        "name": "No-waiting",
        "n_areas": 0,
        "shc_gt180": 0.0,
        "shc_min": 0.0,
        "shc_max": 0.0,
        "p0": 1.0,
        "p7": 1.0,
        "p14": 1.0,
        "p90": 1.0,
    }
    for prof in ["Low", "Medium", "High"]:
        sub = df[df["profile"] == prof]
        profiles[prof] = {
            "name": prof,
            "n_areas": int(len(sub)),
            "shc_gt180": float(sub["shc_gt180"].mean()),
            "shc_min": float(sub["shc_gt180"].min()),
            "shc_max": float(sub["shc_gt180"].max()),
            "p0": float(sub["p0"].mean()),
            "p7": float(sub["p7"].mean()),
            "p14": float(sub["p14"].mean()),
            "p90": float(sub["p90"].mean()),
        }
    return df, profiles


# ---------------------------------------------------------------------------
# 2. Krijkamp et al. (2018) Daily Parameters
# ---------------------------------------------------------------------------

ANNUAL_DISCOUNT = 0.03
DAILY_DISCOUNT = (1.0 + ANNUAL_DISCOUNT) ** (1.0 / 365.0) - 1.0

P_HD_YEAR = 0.005
P_HS1_YEAR = 0.15
P_S1H_YEAR = 0.50
P_S1S2_YEAR = 0.105
RR_S1 = 3.0
RR_S2 = 10.0

P_HD_DAY = 1.0 - (1.0 - P_HD_YEAR) ** (1.0 / 365.0)
P_HS1_DAY = 1.0 - (1.0 - P_HS1_YEAR) ** (1.0 / 365.0)
P_S1H_DAY = 1.0 - (1.0 - P_S1H_YEAR) ** (1.0 / 365.0)
P_S1S2_DAY = 1.0 - (1.0 - P_S1S2_YEAR) ** (1.0 / 365.0)

R_HD_DAY = -math.log(1.0 - P_HD_DAY)
P_S1D_DAY = 1.0 - math.exp(-RR_S1 * R_HD_DAY)
P_S2D_DAY = 1.0 - math.exp(-RR_S2 * R_HD_DAY)

C_H = 2000.0 / 365.0
C_S1 = 4000.0 / 365.0
C_S2 = 15000.0 / 365.0
C_TRT = 12000.0 / 365.0

U_H = 1.0 / 365.0
U_S1 = 0.75 / 365.0
U_S2 = 0.50 / 365.0
U_TRT = 0.95 / 365.0
U_S2_TRT = 0.70 / 365.0  # Used in Archetype 2 (specialist-gated add-on utility post-SHC access)

PHC_EFF_PROB = 0.50
SHC_EFF_PROB = 0.50

# Archetype codes:
# 1 = Constrained-Pathway Symptomatic Therapy (Krijkamp tutorial base case; queues in both arms)
# 2 = Access-Delayed / Gated Initiation (cost & benefit gated until PHC/SHC access completed)
# 3 = Queue-Bypassing / Throughput-Alleviating Therapy (Trt bypasses SHC queue: shc_wt = 0)


# ---------------------------------------------------------------------------
# 3. Fast Thread-Safe Deterministic PRNG inside Numba (SplitMix64)
# ---------------------------------------------------------------------------

@nb.njit(inline="always")
def _next_u64(state: np.uint64) -> tuple:
    state = np.uint64(state + np.uint64(0x9E3779B97F4A7C15))
    z = state
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    z = np.uint64(z ^ (z >> np.uint64(31)))
    return state, z


@nb.njit(inline="always")
def _rand01(state: np.uint64) -> tuple:
    state, z = _next_u64(state)
    # 53-bit precision float in (0, 1)
    u = ((z >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)
    return state, u


@nb.njit(inline="always")
def _draw_phc_wait(state: np.uint64, p0: float, p7: float, p14: float, p90: float) -> tuple:
    state, r = _rand01(state)
    state, u_within = _rand01(state)
    if r <= p0:
        w = 0
    elif r <= p7:
        # Uniform integer in {1, ..., 7}
        w = 1 + int(u_within * 7.0)
        if w > 7:
            w = 7
    elif r <= p14:
        # Uniform integer in {8, ..., 14}
        w = 8 + int(u_within * 7.0)
        if w > 14:
            w = 14
    elif r <= p90:
        # Uniform integer in {15, ..., 90}
        w = 15 + int(u_within * 76.0)
        if w > 90:
            w = 90
    else:
        # Tail above 90 days: {91, ..., 180}
        w = 91 + int(u_within * 90.0)
        if w > 180:
            w = 180
    return state, w


@nb.njit(inline="always")
def _draw_shc_wait(state: np.uint64, shc_lambda: float) -> tuple:
    if shc_lambda <= 0.0:
        return state, 0
    state, u = _rand01(state)
    t_cont = -math.log(u) / shc_lambda
    w = int(math.ceil(t_cont))
    if w < 1:
        w = 1
    return state, w


@nb.njit(parallel=True)
def simulate_cohort_numba(
    n_i: int,
    n_t: int,
    p0: float,
    p7: float,
    p14: float,
    p90: float,
    shc_gt180: float,
    treatment: bool,
    archetype: int,
    congestion_cutoff_day: int,
    base_seed: int,
    record_waits: bool,
    p_s1s2_override: float = -1.0,
):
    """
    Simulate n_i individuals over n_t days with Common Random Numbers per individual.
    congestion_cutoff_day: if < n_t, queues become 0 (unconstrained) for t >= congestion_cutoff_day.
    """
    p_s1s2_use = P_S1S2_DAY if p_s1s2_override < 0.0 else p_s1s2_override
    shc_lambda = -math.log(shc_gt180) / 180.0 if shc_gt180 > 1e-9 else 0.0

    v_dw = np.empty(n_t + 1, dtype=np.float64)
    inv_disc = 1.0 / (1.0 + DAILY_DISCOUNT)
    cur_dw = 1.0
    for t in range(n_t + 1):
        v_dw[t] = cur_dw
        cur_dw *= inv_disc

    costs = np.empty(n_i, dtype=np.float64)
    qalys = np.empty(n_i, dtype=np.float64)

    # Per-individual wait counters for exact validation (flattened buffers if needed)
    phc_counts = np.zeros(n_i, dtype=np.int64)
    phc_le0 = np.zeros(n_i, dtype=np.int64)
    phc_le7 = np.zeros(n_i, dtype=np.int64)
    phc_le14 = np.zeros(n_i, dtype=np.int64)
    phc_le90 = np.zeros(n_i, dtype=np.int64)
    phc_sum_w = np.zeros(n_i, dtype=np.int64)

    shc_counts = np.zeros(n_i, dtype=np.int64)
    shc_gt180_cnt = np.zeros(n_i, dtype=np.int64)
    shc_sum_w = np.zeros(n_i, dtype=np.int64)

    # Store up to first 200,000 wait draws (from first 50k individuals, 4 draws max) for ECDF/KS
    max_store = 200000 if record_waits else 1
    phc_sample_waits = np.full((n_i, 8), -1, dtype=np.int32) if record_waits else np.empty((1, 1), dtype=np.int32)
    shc_sample_waits = np.full((n_i, 8), -1, dtype=np.int32) if record_waits else np.empty((1, 1), dtype=np.int32)

    for i in nb.prange(n_i):
        # Deterministic per-individual seed -> exact CRN across arms!
        rng = np.uint64(base_seed + i * 104729 + 1)
        # Warm up RNG
        rng, _ = _next_u64(rng)
        rng, _ = _next_u64(rng)

        state = 0  # 0=H, 1=S1, 2=S2, 3=D
        ind_cost = C_H * v_dw[0]
        ind_qaly = U_H * v_dw[0]

        phc_wt = 0
        shc_wt = 0
        phc_success = False
        shc_success = False

        p_cnt = 0
        p_0 = 0
        p_7 = 0
        p_14 = 0
        p_90 = 0
        p_sum = 0

        s_cnt = 0
        s_180 = 0
        s_sum = 0

        for t in range(n_t):
            if state == 3:
                break

            # Draw 4 uniform numbers per step consistently for CRN alignment
            rng, u_trans = _rand01(rng)
            rng, u_wait1 = _rand01(rng)
            rng, u_wait2 = _rand01(rng)
            rng, u_eff = _rand01(rng)

            # Determine transition probabilities for current state
            if state == 0:  # H
                p0_t = 1.0 - P_HS1_DAY - P_HD_DAY
                p1_t = P_HS1_DAY
                p2_t = 0.0
            elif state == 1:  # S1
                if phc_wt == 0 and phc_success:
                    p0_t = 1.0 - p_s1s2_use - P_S1D_DAY
                    p1_t = 0.0
                    p2_t = p_s1s2_use
                else:
                    p0_t = P_S1H_DAY
                    p1_t = 1.0 - P_S1H_DAY - p_s1s2_use - P_S1D_DAY
                    p2_t = p_s1s2_use
                    if phc_wt > 0:
                        phc_wt -= 1
            else:  # S2 (state == 2)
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

            # Sample next state
            if u_trans < p0_t:
                next_state = 0
            elif u_trans < p0_t + p1_t:
                next_state = 1
            elif u_trans < p0_t + p1_t + p2_t:
                next_state = 2
            else:
                next_state = 3

            # Handle queue entry on state transition
            queues_active = t < congestion_cutoff_day
            if next_state == 1 and (state == 0 or state == 2):
                if not queues_active:
                    w_phc = 0
                else:
                    if u_wait1 <= p0:
                        w_phc = 0
                    elif u_wait1 <= p7:
                        w_phc = 1 + int(u_wait2 * 7.0)
                        if w_phc > 7:
                            w_phc = 7
                    elif u_wait1 <= p14:
                        w_phc = 8 + int(u_wait2 * 7.0)
                        if w_phc > 14:
                            w_phc = 14
                    elif u_wait1 <= p90:
                        w_phc = 15 + int(u_wait2 * 76.0)
                        if w_phc > 90:
                            w_phc = 90
                    else:
                        w_phc = 91 + int(u_wait2 * 90.0)
                        if w_phc > 180:
                            w_phc = 180
                phc_wt = w_phc
                phc_success = (u_eff <= PHC_EFF_PROB)

                if record_waits:
                    if p_cnt < 8:
                        phc_sample_waits[i, p_cnt] = w_phc
                    p_cnt += 1
                    p_sum += w_phc
                    if w_phc <= 0:
                        p_0 += 1
                    if w_phc <= 7:
                        p_7 += 1
                    if w_phc <= 14:
                        p_14 += 1
                    if w_phc <= 90:
                        p_90 += 1

            elif next_state == 2 and state == 1:
                if (not queues_active) or shc_lambda <= 0.0 or (archetype == 3 and treatment):
                    w_shc = 0
                else:
                    w_shc = int(math.ceil(-math.log(u_wait1) / shc_lambda))
                    if w_shc < 1:
                        w_shc = 1
                shc_wt = w_shc
                shc_success = (u_eff <= SHC_EFF_PROB)

                if record_waits:
                    if s_cnt < 8:
                        shc_sample_waits[i, s_cnt] = w_shc
                    s_cnt += 1
                    s_sum += w_shc
                    if w_shc > 180:
                        s_180 += 1

            state = next_state

            # Accrue costs and QALYs for cycle t + 1
            if state == 0:
                sc = C_H
                su = U_H
            elif state == 1:
                if archetype == 2:
                    # Gated by PHC access completion
                    trt_active_s1 = treatment and (phc_wt == 0)
                    sc = C_S1 + (C_TRT if trt_active_s1 else 0.0)
                    su = U_TRT if trt_active_s1 else U_S1
                else:
                    sc = C_S1 + (C_TRT if treatment else 0.0)
                    su = U_TRT if treatment else U_S1
            elif state == 2:
                if archetype == 2:
                    # Gated by SHC access completion
                    trt_active_s2 = treatment and (shc_wt == 0)
                    sc = C_S2 + (C_TRT if trt_active_s2 else 0.0)
                    su = U_S2_TRT if trt_active_s2 else U_S2
                else:
                    sc = C_S2 + (C_TRT if treatment else 0.0)
                    su = U_S2
            else:
                sc = 0.0
                su = 0.0

            ind_cost += sc * v_dw[t + 1]
            ind_qaly += su * v_dw[t + 1]

        costs[i] = ind_cost
        qalys[i] = ind_qaly
        if record_waits:
            phc_counts[i] = p_cnt
            phc_le0[i] = p_0
            phc_le7[i] = p_7
            phc_le14[i] = p_14
            phc_le90[i] = p_90
            phc_sum_w[i] = p_sum
            shc_counts[i] = s_cnt
            shc_gt180_cnt[i] = s_180
            shc_sum_w[i] = s_sum

    return (
        costs,
        qalys,
        phc_counts,
        phc_le0,
        phc_le7,
        phc_le14,
        phc_le90,
        phc_sum_w,
        shc_counts,
        shc_gt180_cnt,
        shc_sum_w,
        phc_sample_waits,
        shc_sample_waits,
    )


# ---------------------------------------------------------------------------
# 4. Endogenous Shared-Capacity FIFO Queue Simulator (Sensitivity Model)
# ---------------------------------------------------------------------------

@nb.njit(nogil=True)
def simulate_fifo_cohort_numba(
    n_i: int,
    n_t: int,
    p0: float,
    p7: float,
    p14: float,
    p90: float,
    shc_daily_rate_per_ind: float,
    treatment: bool,
    archetype: int,
    base_seed: int,
    p_s1s2_override: float = -1.0,
    extra_referral_frac: float = 0.0,
):
    """
    Cohort-coupled daily FIFO queue for SHC (state S2 entry) with proportional living-population
    daily service capacity (slots/day = shc_daily_rate_per_ind * n_alive using fractional accumulator)
    and per-individual SplitMix64 CRN states for strict pair correlation across arms/profiles.
    When extra_referral_frac > 0, non-disease-worsening referrals compete for FIFO clinic slots
    without changing individual disease transition probabilities.
    """
    p_s1s2_use = P_S1S2_DAY if p_s1s2_override < 0.0 else p_s1s2_override

    v_dw = np.empty(n_t + 1, dtype=np.float64)
    inv_disc = 1.0 / (1.0 + DAILY_DISCOUNT)
    cur_dw = 1.0
    for t in range(n_t + 1):
        v_dw[t] = cur_dw
        cur_dw *= inv_disc

    states = np.zeros(n_i, dtype=np.int8)
    phc_wt = np.zeros(n_i, dtype=np.int32)
    phc_success = np.zeros(n_i, dtype=np.bool_)
    shc_waiting = np.zeros(n_i, dtype=np.bool_)
    shc_treated = np.zeros(n_i, dtype=np.bool_)
    shc_success = np.zeros(n_i, dtype=np.bool_)
    shc_enter_day = np.full(n_i, -1, dtype=np.int32)

    costs = np.full(n_i, C_H * v_dw[0], dtype=np.float64)
    qalys = np.full(n_i, U_H * v_dw[0], dtype=np.float64)

    # Ring-buffer FIFO queue for SHC (pid >= 0 cohort patient; pid == -1 external slot request)
    queue = np.empty(n_i * 16, dtype=np.int32)
    q_head = 0
    q_tail = 0

    shc_waits_completed = np.empty(n_i * 8, dtype=np.int32)
    n_shc_completed = 0
    blk_wait_sum = np.zeros(6, dtype=np.float64)
    blk_wait_cnt = np.zeros(6, dtype=np.int64)

    # Per-individual SplitMix64 streams (strictly CRN-aligned across arms/profiles)
    rngs = np.empty(n_i, dtype=np.uint64)
    for i in range(n_i):
        s = np.uint64(base_seed + np.uint64(i) * np.uint64(104729) + np.uint64(1))
        s, _ = _next_u64(s)
        s, _ = _next_u64(s)
        rngs[i] = s

    rng_q = np.uint64(base_seed) * np.uint64(1315423911) + np.uint64(77777)
    rng_q, _ = _next_u64(rng_q)
    rng_q, _ = _next_u64(rng_q)

    cap_accum = 0.0
    n_alive = n_i
    total_shc_arrivals = 0
    total_alive_days = 0

    for t in range(n_t):
        total_alive_days += n_alive
        # 1. Serve SHC FIFO queue using living-population per-capita capacity slots
        cap_accum += shc_daily_rate_per_ind * float(n_alive)
        slots = int(math.floor(cap_accum))
        cap_accum -= slots

        served_today = 0
        while served_today < slots and q_head < q_tail:
            pid = queue[q_head]
            q_head += 1
            if pid == -1:
                served_today += 1
            elif states[pid] == 2 and shc_waiting[pid]:
                shc_waiting[pid] = False
                shc_treated[pid] = True
                w_days = t - shc_enter_day[pid]
                if n_shc_completed < shc_waits_completed.shape[0]:
                    shc_waits_completed[n_shc_completed] = w_days
                    n_shc_completed += 1
                blk = t // (5 * 365)
                if blk > 5:
                    blk = 5
                blk_wait_sum[blk] += float(w_days)
                blk_wait_cnt[blk] += 1
                served_today += 1

        # 2. Daily transitions across all alive individuals
        n_s1 = 0
        for i in range(n_i):
            st = states[i]
            if st == 3:
                continue
            if st == 1:
                n_s1 += 1

            rng_i = rngs[i]
            rng_i, u_trans = _rand01(rng_i)
            rng_i, u_w1 = _rand01(rng_i)
            rng_i, u_w2 = _rand01(rng_i)
            rng_i, u_eff = _rand01(rng_i)
            rngs[i] = rng_i

            if st == 0:
                p0_t = 1.0 - P_HS1_DAY - P_HD_DAY
                p1_t = P_HS1_DAY
                p2_t = 0.0
            elif st == 1:
                if phc_wt[i] == 0 and phc_success[i]:
                    p0_t = 1.0 - p_s1s2_use - P_S1D_DAY
                    p1_t = 0.0
                    p2_t = p_s1s2_use
                else:
                    p0_t = P_S1H_DAY
                    p1_t = 1.0 - P_S1H_DAY - p_s1s2_use - P_S1D_DAY
                    p2_t = p_s1s2_use
                    if phc_wt[i] > 0:
                        phc_wt[i] -= 1
            else:  # st == 2
                if shc_treated[i] and shc_success[i]:
                    p0_t = 0.0
                    p1_t = 1.0 - P_S2D_DAY
                    p2_t = 0.0
                else:
                    p0_t = 0.0
                    p1_t = 0.0
                    p2_t = 1.0 - P_S2D_DAY

            if u_trans < p0_t:
                nst = 0
            elif u_trans < p0_t + p1_t:
                nst = 1
            elif u_trans < p0_t + p1_t + p2_t:
                nst = 2
            else:
                nst = 3
                n_alive -= 1

            if nst == 1 and (st == 0 or st == 2):
                if u_w1 <= p0:
                    w_phc = 0
                elif u_w1 <= p7:
                    w_phc = min(7, 1 + int(u_w2 * 7.0))
                elif u_w1 <= p14:
                    w_phc = min(14, 8 + int(u_w2 * 7.0))
                elif u_w1 <= p90:
                    w_phc = min(90, 15 + int(u_w2 * 76.0))
                else:
                    w_phc = min(180, 91 + int(u_w2 * 90.0))
                phc_wt[i] = w_phc
                phc_success[i] = (u_eff <= PHC_EFF_PROB)
                shc_waiting[i] = False
                shc_treated[i] = False
            elif nst == 2 and st == 1:
                shc_success[i] = (u_eff <= SHC_EFF_PROB)
                if shc_daily_rate_per_ind <= 0.0 or (archetype == 3 and treatment):
                    shc_waiting[i] = False
                    shc_treated[i] = True
                else:
                    total_shc_arrivals += 1
                    shc_waiting[i] = True
                    shc_treated[i] = False
                    shc_enter_day[i] = t
                    if q_tail < queue.shape[0]:
                        queue[q_tail] = i
                        q_tail += 1
            elif nst == 3 and st == 2:
                shc_waiting[i] = False
                shc_treated[i] = False

            states[i] = nst

            if nst == 0:
                sc, su = C_H, U_H
            elif nst == 1:
                if archetype == 2:
                    act = treatment and (phc_wt[i] == 0)
                    sc = C_S1 + (C_TRT if act else 0.0)
                    su = U_TRT if act else U_S1
                else:
                    sc = C_S1 + (C_TRT if treatment else 0.0)
                    su = U_TRT if treatment else U_S1
            elif nst == 2:
                if archetype == 2:
                    act = treatment and shc_treated[i]
                    sc = C_S2 + (C_TRT if act else 0.0)
                    su = U_S2_TRT if act else U_S2
                else:
                    sc = C_S2 + (C_TRT if treatment else 0.0)
                    su = U_S2
            else:
                sc, su = 0.0, 0.0

            costs[i] += sc * v_dw[t + 1]
            qalys[i] += su * v_dw[t + 1]

        # 3. Enqueue non-disease-worsening external specialist referrals if enabled
        if extra_referral_frac > 0.0 and shc_daily_rate_per_ind > 0.0 and not (archetype == 3 and treatment):
            lam_ext = extra_referral_frac * P_S1S2_DAY * float(n_s1)
            if lam_ext > 0.0:
                exp_neg = math.exp(-lam_ext)
                k_ext = 0
                prod = 1.0
                while True:
                    rng_q, u_q = _rand01(rng_q)
                    prod *= u_q
                    if prod <= exp_neg:
                        break
                    k_ext += 1
                for _k in range(k_ext):
                    total_shc_arrivals += 1
                    if q_tail < queue.shape[0]:
                        queue[q_tail] = -1
                        q_tail += 1

    # Include censored backlog waits at horizon end for validation comparability
    backlog_waits = []
    for idx_q in range(q_head, q_tail):
        pid = queue[idx_q]
        if pid >= 0 and states[pid] == 2 and shc_waiting[pid]:
            backlog_waits.append(n_t - shc_enter_day[pid])

    n_back = len(backlog_waits)
    all_waits = np.empty(n_shc_completed + n_back, dtype=np.int32)
    all_waits[:n_shc_completed] = shc_waits_completed[:n_shc_completed]
    for k in range(n_back):
        all_waits[n_shc_completed + k] = backlog_waits[k]

    p_gt180 = np.mean(all_waits > 180) if len(all_waits) > 0 else 0.0
    mean_wait = np.mean(all_waits) if len(all_waits) > 0 else 0.0
    arr_per_10k_day = (10000.0 * total_shc_arrivals / total_alive_days) if total_alive_days > 0 else 0.0
    blk_mean_waits = np.zeros(6, dtype=np.float64)
    for b in range(6):
        if blk_wait_cnt[b] > 0:
            blk_mean_waits[b] = blk_wait_sum[b] / float(blk_wait_cnt[b])
    return costs, qalys, p_gt180, mean_wait, len(all_waits), arr_per_10k_day, blk_mean_waits


def calibrate_fifo_capacity(p0, p7, p14, p90, target_gt180, n_i=20000, n_t=30 * 365):
    """Find daily per-capita SHC service capacity via bisection so FIFO P(wait>180d) matches target."""
    if target_gt180 <= 1e-6:
        return 0.0
    # Steady-state S2 entry rate is ~3e-4 to 4e-4 per person-day; search bracket [1e-4, 6e-4]
    lo, hi = 0.00010, 0.00050
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        res_cal = simulate_fifo_cohort_numba(
            n_i, n_t, p0, p7, p14, p90, mid, False, 1, 9001
        )
        p_obs = res_cal[2]
        if p_obs > target_gt180:
            # Too congested -> increase capacity
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 5. Summary Helper Functions
# ---------------------------------------------------------------------------

def summarize_pair(res_no, res_trt, wtp_list=(50000.0, 100000.0, 120000.0)):
    c0, q0 = res_no[0], res_no[1]
    c1, q1 = res_trt[0], res_trt[1]
    n_i = len(c0)
    dc = c1 - c0
    dq = q1 - q0

    mean_c0, se_c0 = float(np.mean(c0)), float(np.std(c0, ddof=1) / math.sqrt(n_i))
    mean_q0, se_q0 = float(np.mean(q0)), float(np.std(q0, ddof=1) / math.sqrt(n_i))
    mean_c1, se_c1 = float(np.mean(c1)), float(np.std(c1, ddof=1) / math.sqrt(n_i))
    mean_q1, se_q1 = float(np.mean(q1)), float(np.std(q1, ddof=1) / math.sqrt(n_i))

    inc_c = float(np.mean(dc))
    se_inc_c = float(np.std(dc, ddof=1) / math.sqrt(n_i))
    inc_q = float(np.mean(dq))
    se_inc_q = float(np.std(dq, ddof=1) / math.sqrt(n_i))
    icer = inc_c / inc_q if abs(inc_q) > 1e-12 else float("nan")

    out = {
        "cost_notrt": mean_c0,
        "mcse_cost_notrt": se_c0,
        "qaly_notrt": mean_q0,
        "mcse_qaly_notrt": se_q0,
        "cost_trt": mean_c1,
        "mcse_cost_trt": se_c1,
        "qaly_trt": mean_q1,
        "mcse_qaly_trt": se_q1,
        "inc_cost": inc_c,
        "mcse_inc_cost": se_inc_c,
        "inc_qaly": inc_q,
        "mcse_inc_qaly": se_inc_q,
        "icer": icer,
    }
    for wtp in wtp_list:
        tag = int(wtp // 1000)
        inmb = wtp * inc_q - inc_c
        inhb = inc_q - inc_c / wtp
        out[f"inmb_{tag}k"] = float(inmb)
        out[f"inhb_{tag}k"] = float(inhb)
    return out


def theoretical_phc_cdf(t, p0, p7, p14, p90):
    if t < 0:
        return 0.0
    if t < 1:
        return p0
    if t <= 7:
        return p0 + (p7 - p0) * (t / 7.0)
    if t <= 14:
        return p7 + (p14 - p7) * ((t - 7.0) / 7.0)
    if t <= 90:
        return p14 + (p90 - p14) * ((t - 14.0) / 76.0)
    if t <= 180:
        return p90 + (1.0 - p90) * ((t - 90.0) / 90.0)
    return 1.0


def main():
    t_start = time.time()
    N_I = 100_000
    N_T_30Y = 30 * 365
    N_T_100Y = 100 * 365
    N_T_5Y = 5 * 365
    SEED = 202601

    df_regions, profiles = load_thl_profiles(DATA_PATH)
    df_regions.to_csv(RESULTS_DIR / "thl_region_classification.csv", index=False)

    print("Loaded THL profiles:")
    for k, p in profiles.items():
        print(f"  {k:12s}: n={p['n_areas']:2d}, SHC>180={p['shc_gt180']*100:5.2f}%, PHC=(0d:{p['p0']*100:4.1f}%, 7d:{p['p7']*100:4.1f}%, 14d:{p['p14']*100:4.1f}%, 90d:{p['p90']*100:5.2f}%)")

    # Warm up Numba JIT
    _ = simulate_cohort_numba(100, 365, 1.0, 1.0, 1.0, 1.0, 0.0, False, 1, 365, 1, True)

    # -----------------------------------------------------------------------
    # A. Validation & Base-case (30-year horizon) across 4 profiles x 3 archetypes
    # -----------------------------------------------------------------------
    validation_rows = []
    main_rows = []
    ecdf_export = {}

    profile_order = ["No-waiting", "Low", "Medium", "High"]
    archetype_names = {
        1: "Archetype 1: Constrained-Pathway",
        2: "Archetype 2: Access-Delayed",
        3: "Archetype 3: Queue-Bypassing",
    }

    for pname in profile_order:
        p = profiles[pname]
        # Run Archetype 1 first with record_waits=True to extract validation & ECDFs
        res_no_1 = simulate_cohort_numba(
            N_I, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
            False, 1, N_T_30Y, SEED, True
        )
        res_trt_1 = simulate_cohort_numba(
            N_I, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
            True, 1, N_T_30Y, SEED, False
        )

        # Validation metrics from res_no_1
        phc_n = int(np.sum(res_no_1[2]))
        phc_sim_0 = float(np.sum(res_no_1[3]) / phc_n)
        phc_sim_7 = float(np.sum(res_no_1[4]) / phc_n)
        phc_sim_14 = float(np.sum(res_no_1[5]) / phc_n)
        phc_sim_90 = float(np.sum(res_no_1[6]) / phc_n)
        phc_mean_wait = float(np.sum(res_no_1[7]) / phc_n)

        errs_pp = [
            100.0 * (phc_sim_0 - p["p0"]),
            100.0 * (phc_sim_7 - p["p7"]),
            100.0 * (phc_sim_14 - p["p14"]),
            100.0 * (phc_sim_90 - p["p90"]),
        ]
        phc_rmse_pp = float(math.sqrt(sum(e * e for e in errs_pp) / 4.0))

        shc_n = int(np.sum(res_no_1[8]))
        shc_sim_gt180 = float(np.sum(res_no_1[9]) / shc_n)
        shc_mean_wait = float(np.sum(res_no_1[10]) / shc_n)
        shc_err_pp = 100.0 * abs(shc_sim_gt180 - p["shc_gt180"])
        shc_se = math.sqrt(shc_sim_gt180 * (1.0 - shc_sim_gt180) / shc_n) if shc_n > 0 else 0.0
        shc_ci_lo = max(0.0, shc_sim_gt180 - 1.96 * shc_se)
        shc_ci_hi = min(1.0, shc_sim_gt180 + 1.96 * shc_se)

        # Exact KS distance on PHC & SHC sample draws
        phc_draws = res_no_1[11].ravel()
        phc_draws = phc_draws[phc_draws >= 0]
        shc_draws = res_no_1[12].ravel()
        shc_draws = shc_draws[shc_draws >= 0]

        phc_ks = 0.0
        if len(phc_draws) > 0:
            if pname == "No-waiting":
                phc_ks = 0.0 if np.all(phc_draws == 0) else 1.0
            else:
                grid = np.arange(0, 181)
                ecdf_vals = np.searchsorted(np.sort(phc_draws), grid, side="right") / len(phc_draws)
                theo_vals = np.array([theoretical_phc_cdf(t, p["p0"], p["p7"], p["p14"], p["p90"]) for t in grid])
                phc_ks = float(np.max(np.abs(ecdf_vals - theo_vals)))

        shc_ks = 0.0
        shc_median_wait = 0.0
        if len(shc_draws) > 0:
            shc_median_wait = float(np.median(shc_draws))
            if p["shc_gt180"] > 0:
                lam = -math.log(p["shc_gt180"]) / 180.0
                s_sorted = np.sort(shc_draws)
                grid_s = np.arange(1, 366)
                ecdf_s = np.searchsorted(s_sorted, grid_s, side="right") / len(s_sorted)
                theo_s = 1.0 - np.exp(-lam * grid_s)
                shc_ks = float(np.max(np.abs(ecdf_s - theo_s)))

        # Save ECDF/Survival curves for plotting
        phc_grid = np.arange(0, 95)
        phc_sorted = np.sort(phc_draws)
        shc_grid = np.arange(0, 366, 5)
        shc_sorted = np.sort(shc_draws)
        ecdf_export[pname] = {
            "phc_grid": phc_grid.tolist(),
            "phc_ecdf": (np.searchsorted(phc_sorted, phc_grid, side="right") / len(phc_sorted)).tolist(),
            "shc_grid": shc_grid.tolist(),
            "shc_surv": (1.0 - np.searchsorted(shc_sorted, shc_grid, side="right") / len(shc_sorted)).tolist(),
            "shc_theo_surv": (np.exp(-(-math.log(p["shc_gt180"]) / 180.0) * shc_grid) if p["shc_gt180"] > 0 else np.zeros_like(shc_grid, dtype=float)).tolist(),
        }

        validation_rows.append(
            {
                "Profile": pname,
                "n_areas": p["n_areas"],
                "PHC_n": phc_n,
                "PHC_Target_0d": round(p["p0"] * 100, 2),
                "PHC_Sim_0d": round(phc_sim_0 * 100, 2),
                "PHC_AbsErr_0d_pp": round(abs(errs_pp[0]), 3),
                "PHC_Target_7d": round(p["p7"] * 100, 2),
                "PHC_Sim_7d": round(phc_sim_7 * 100, 2),
                "PHC_AbsErr_7d_pp": round(abs(errs_pp[1]), 3),
                "PHC_Target_14d": round(p["p14"] * 100, 2),
                "PHC_Sim_14d": round(phc_sim_14 * 100, 2),
                "PHC_AbsErr_14d_pp": round(abs(errs_pp[2]), 3),
                "PHC_Target_90d": round(p["p90"] * 100, 2),
                "PHC_Sim_90d": round(phc_sim_90 * 100, 2),
                "PHC_AbsErr_90d_pp": round(abs(errs_pp[3]), 3),
                "PHC_RMSE_pp": round(phc_rmse_pp, 3),
                "PHC_KS": round(phc_ks, 4),
                "PHC_MeanWait_d": round(phc_mean_wait, 2),
                "SHC_n": shc_n,
                "SHC_Target_gt180d": round(p["shc_gt180"] * 100, 2),
                "SHC_Sim_gt180d": round(shc_sim_gt180 * 100, 2),
                "SHC_AbsErr_gt180d_pp": round(shc_err_pp, 3),
                "SHC_MCSE_pct": round(shc_se * 100, 3),
                "SHC_95CI_low": round(shc_ci_lo * 100, 2),
                "SHC_95CI_high": round(shc_ci_hi * 100, 2),
                "SHC_KS": round(shc_ks, 4),
                "SHC_MeanWait_d": round(shc_mean_wait, 1),
                "SHC_MedianWait_d": round(shc_median_wait, 1),
            }
        )

        # Store Archetype 1
        row1 = summarize_pair(res_no_1, res_trt_1)
        row1["Profile"] = pname
        row1["Archetype_ID"] = 1
        row1["Archetype"] = archetype_names[1]
        main_rows.append(row1)

        # Archetype 2 & 3
        for arch_id in (2, 3):
            res_no_a = simulate_cohort_numba(
                N_I, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
                False, arch_id, N_T_30Y, SEED, False
            )
            res_trt_a = simulate_cohort_numba(
                N_I, N_T_30Y, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
                True, arch_id, N_T_30Y, SEED, False
            )
            row_a = summarize_pair(res_no_a, res_trt_a)
            row_a["Profile"] = pname
            row_a["Archetype_ID"] = arch_id
            row_a["Archetype"] = archetype_names[arch_id]
            main_rows.append(row_a)

    df_val = pd.DataFrame(validation_rows)
    df_val.to_csv(RESULTS_DIR / "validation_profiles.csv", index=False)

    df_main = pd.DataFrame(main_rows)
    # Compute Delta vs No-waiting baseline and Value of Implementation per 1,000 patients
    base_lookup = df_main[df_main["Profile"] == "No-waiting"].set_index("Archetype_ID")
    df_main["delta_icer_vs_nowait"] = df_main.apply(
        lambda r: r["icer"] - base_lookup.loc[r["Archetype_ID"], "icer"], axis=1
    )
    df_main["delta_inc_cost_vs_nowait"] = df_main.apply(
        lambda r: r["inc_cost"] - base_lookup.loc[r["Archetype_ID"], "inc_cost"], axis=1
    )
    df_main["delta_inc_qaly_vs_nowait"] = df_main.apply(
        lambda r: r["inc_qaly"] - base_lookup.loc[r["Archetype_ID"], "inc_qaly"], axis=1
    )
    df_main["voi_per1000_100k"] = df_main.apply(
        lambda r: 1000.0 * (base_lookup.loc[r["Archetype_ID"], "inmb_100k"] - r["inmb_100k"]), axis=1
    )
    df_main["pop_inmb_1000_100k"] = df_main["inmb_100k"] * 1000.0
    df_main.to_csv(RESULTS_DIR / "main_results_archetypes.csv", index=False)

    with open(RESULTS_DIR / "ecdf_data.json", "w", encoding="utf-8") as f:
        json.dump(ecdf_export, f)

    # -----------------------------------------------------------------------
    # B. Continuous SHC Congestion Sweep (0% to 40% >180d, PHC held at Medium)
    # -----------------------------------------------------------------------
    sweep_probs = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    p_med = profiles["Medium"]
    sweep_rows = []
    for sp in sweep_probs:
        for arch_id in (1, 2, 3):
            res_no_s = simulate_cohort_numba(
                N_I, N_T_30Y, p_med["p0"], p_med["p7"], p_med["p14"], p_med["p90"], sp,
                False, arch_id, N_T_30Y, SEED, False
            )
            res_trt_s = simulate_cohort_numba(
                N_I, N_T_30Y, p_med["p0"], p_med["p7"], p_med["p14"], p_med["p90"], sp,
                True, arch_id, N_T_30Y, SEED, False
            )
            rs = summarize_pair(res_no_s, res_trt_s)
            rs["shc_gt180_pct"] = round(sp * 100.0, 1)
            rs["mean_shc_wait_d"] = (-180.0 / math.log(sp)) if sp > 0 else 0.0
            rs["Archetype_ID"] = arch_id
            rs["Archetype"] = archetype_names[arch_id]
            sweep_rows.append(rs)
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(RESULTS_DIR / "congestion_sweep.csv", index=False)

    # -----------------------------------------------------------------------
    # C. Horizon Sensitivity Analysis (30y vs 100y Lifetime vs 5y Finite Congestion)
    # -----------------------------------------------------------------------
    horizon_rows = []
    horizon_specs = [
        ("30y Base Case", N_T_30Y, N_T_30Y),
        ("100y Lifetime", N_T_100Y, N_T_100Y),
        ("30y (5y Finite Congestion)", N_T_30Y, N_T_5Y),
    ]
    for h_label, nt_h, cutoff_h in horizon_specs:
        for pname in profile_order:
            p = profiles[pname]
            for arch_id in (1, 2, 3):
                r_no = simulate_cohort_numba(
                    N_I, nt_h, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
                    False, arch_id, cutoff_h, SEED, False
                )
                r_tr = simulate_cohort_numba(
                    N_I, nt_h, p["p0"], p["p7"], p["p14"], p["p90"], p["shc_gt180"],
                    True, arch_id, cutoff_h, SEED, False
                )
                rh = summarize_pair(r_no, r_tr)
                rh["Horizon"] = h_label
                rh["Profile"] = pname
                rh["Archetype_ID"] = arch_id
                horizon_rows.append(rh)
    df_hor = pd.DataFrame(horizon_rows)
    df_hor.to_csv(RESULTS_DIR / "sensitivity_horizon.csv", index=False)

    # Stationary endogenous FIFO sensitivity is executed via src/run_fifo_calibration.py

    elapsed = time.time() - t_start
    meta = {
        "runtime_seconds": round(elapsed, 2),
        "n_i_main": N_I,
        "base_horizon_years": 30,
        "seed": SEED,
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nCompleted all simulations in {elapsed:.2f} s.")
    print("\n--- Validation Summary ---")
    print(df_val[["Profile", "PHC_RMSE_pp", "PHC_KS", "SHC_Target_gt180d", "SHC_Sim_gt180d", "SHC_AbsErr_gt180d_pp", "SHC_95CI_low", "SHC_95CI_high", "SHC_KS"]].to_string(index=False))
    print("\n--- Main Results (30-Year Base Case) ---")
    print(df_main[["Archetype_ID", "Profile", "inc_cost", "inc_qaly", "icer", "delta_icer_vs_nowait", "inmb_100k", "voi_per1000_100k"]].to_string(index=False))
    print("\n--- Endogenous FIFO Comparison ---")
    print(df_fifo[["Model", "Scenario", "Profile", "sim_shc_gt180_notrt_pct", "sim_shc_gt180_trt_pct", "inc_qaly", "icer", "inmb_100k"]].to_string(index=False))


if __name__ == "__main__":
    main()
