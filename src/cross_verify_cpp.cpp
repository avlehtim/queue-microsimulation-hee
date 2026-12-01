// Multithreaded C++17 Cross-Verification Engine for Queue-Augmented Sick-Sicker Microsimulation
// Evaluates Archetypes 1, 2, and 3 across No-waiting, Low, Medium, and High profiles (N_I = 100,000, 30y)
// Features:
// 1. Exact exponential survival calibration: shc_lambda = -std::log(shc_prob_over_180) / 180.0
// 2. Exact PHC recovery transition: p_trans[0] = 1 - p_S1S2_day - p_S1D_day (to State::H)
// 3. Zero-bias integer wait discretization: ceil(-ln(u)/lambda) for SHC, discrete uniform for PHC
// 4. Deterministic per-individual SplitMix64 RNG for Common Random Numbers (N_I = 100,000, 30y)

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <thread>
#include <thread>

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next_u64() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline double rand01() {
        return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
};

constexpr int N_I = 100000;
constexpr int N_T = 30 * 365;
constexpr uint64_t BASE_SEED = 202601ULL;

constexpr double DISCOUNT_RATE = 0.03;
constexpr double C_H   = 2000.0 / 365.0;
constexpr double C_S1  = 4000.0 / 365.0;
constexpr double C_S2  = 15000.0 / 365.0;
constexpr double C_TRT = 12000.0 / 365.0;

constexpr double U_H      = 1.0 / 365.0;
constexpr double U_S1     = 0.75 / 365.0;
constexpr double U_S2     = 0.50 / 365.0;
constexpr double U_TRT    = 0.95 / 365.0;
constexpr double U_S2_TRT = 0.70 / 365.0;

constexpr double PHC_EFF_PROB = 0.50;
constexpr double SHC_EFF_PROB = 0.50;

struct Profile {
    std::string name;
    double p0, p7, p14, p90;
    double shc_gt180;
};

struct SimSummary {
    double mean_cost;
    double mean_qaly;
};

int main() {
    double p_HD_day   = 1.0 - std::pow(1.0 - 0.005, 1.0 / 365.0);
    double p_HS1_day  = 1.0 - std::pow(1.0 - 0.15,  1.0 / 365.0);
    double p_S1H_day  = 1.0 - std::pow(1.0 - 0.50,  1.0 / 365.0);
    double p_S1S2_day = 1.0 - std::pow(1.0 - 0.105, 1.0 / 365.0);
    double r_HD = -std::log(1.0 - p_HD_day);
    double p_S1D_day = 1.0 - std::exp(-3.0 * r_HD);
    double p_S2D_day = 1.0 - std::exp(-10.0 * r_HD);

    double daily_disc = std::pow(1.0 + DISCOUNT_RATE, 1.0 / 365.0) - 1.0;
    std::vector<double> v_dw(N_T + 1, 1.0);
    for (int t = 1; t <= N_T; ++t) {
        v_dw[t] = v_dw[t - 1] / (1.0 + daily_disc);
    }

    std::vector<Profile> profiles = {
        {"No-waiting", 1.000000, 1.000000, 1.000000, 1.000000, 0.000000},
        {"Low",        0.621429, 0.791429, 0.878571, 1.000000, 0.054143},
        {"Medium",     0.673000, 0.806000, 0.870000, 0.995000, 0.173700},
        {"High",       0.548000, 0.752000, 0.834000, 0.990000, 0.235800}
    };

    auto run_arm = [&](const Profile& prof, bool trt, int archetype) -> SimSummary {
        double shc_lambda = (prof.shc_gt180 > 1e-9) ? (-std::log(prof.shc_gt180) / 180.0) : 0.0;
        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<double> t_c(n_threads, 0.0), t_q(n_threads, 0.0);
        std::vector<std::thread> threads;
        threads.reserve(n_threads);

        for (unsigned int tid = 0; tid < n_threads; ++tid) {
            int i_start = static_cast<int>((static_cast<long long>(tid) * N_I) / n_threads);
            int i_end   = static_cast<int>((static_cast<long long>(tid + 1) * N_I) / n_threads);
            threads.emplace_back([&, tid, i_start, i_end]() {
                double local_c = 0.0, local_q = 0.0;
                for (int i = i_start; i < i_end; ++i) {
            SplitMix64 rng(BASE_SEED + static_cast<uint64_t>(i) * 104729ULL + 1ULL);
            rng.next_u64();
            rng.next_u64();

            int state = 0;
            double ic = C_H * v_dw[0];
            double iq = U_H * v_dw[0];
            int phc_wt = 0, shc_wt = 0;
            bool phc_succ = false, shc_succ = false;

            for (int t = 0; t < N_T; ++t) {
                if (state == 3) break;

                double u_trans = rng.rand01();
                double u_w1    = rng.rand01();
                double u_w2    = rng.rand01();
                double u_eff   = rng.rand01();

                double p0_t = 0.0, p1_t = 0.0, p2_t = 0.0;
                if (state == 0) {
                    p0_t = 1.0 - p_HS1_day - p_HD_day;
                    p1_t = p_HS1_day;
                } else if (state == 1) {
                    if (phc_wt == 0 && phc_succ) {
                        p0_t = 1.0 - p_S1S2_day - p_S1D_day;
                        p2_t = p_S1S2_day;
                    } else {
                        p0_t = p_S1H_day;
                        p1_t = 1.0 - p_S1H_day - p_S1S2_day - p_S1D_day;
                        p2_t = p_S1S2_day;
                        if (phc_wt > 0) --phc_wt;
                    }
                } else {
                    if (shc_wt == 0 && shc_succ) {
                        p1_t = 1.0 - p_S2D_day;
                    } else {
                        p2_t = 1.0 - p_S2D_day;
                        if (shc_wt > 0) --shc_wt;
                    }
                }

                int next_state = 3;
                if (u_trans < p0_t) next_state = 0;
                else if (u_trans < p0_t + p1_t) next_state = 1;
                else if (u_trans < p0_t + p1_t + p2_t) next_state = 2;

                if (next_state == 1 && (state == 0 || state == 2)) {
                    int w = 0;
                    if (u_w1 <= prof.p0) w = 0;
                    else if (u_w1 <= prof.p7)  w = std::min(7,  1 + static_cast<int>(u_w2 * 7.0));
                    else if (u_w1 <= prof.p14) w = std::min(14, 8 + static_cast<int>(u_w2 * 7.0));
                    else if (u_w1 <= prof.p90) w = std::min(90, 15 + static_cast<int>(u_w2 * 76.0));
                    else w = std::min(180, 91 + static_cast<int>(u_w2 * 90.0));
                    phc_wt = w;
                    phc_succ = (u_eff <= PHC_EFF_PROB);
                } else if (next_state == 2 && state == 1) {
                    int w = (shc_lambda <= 0.0 || (archetype == 3 && trt))
                        ? 0
                        : std::max(1, static_cast<int>(std::ceil(-std::log(u_w1) / shc_lambda)));
                    shc_wt = w;
                    shc_succ = (u_eff <= SHC_EFF_PROB);
                }

                state = next_state;
                double sc = 0.0, su = 0.0;
                if (state == 0) {
                    sc = C_H; su = U_H;
                } else if (state == 1) {
                    bool act = (archetype == 2) ? (trt && phc_wt == 0) : trt;
                    sc = C_S1 + (act ? C_TRT : 0.0);
                    su = act ? U_TRT : U_S1;
                } else if (state == 2) {
                    if (archetype == 2) {
                        bool act = (trt && shc_wt == 0);
                        sc = C_S2 + (act ? C_TRT : 0.0);
                        su = act ? U_S2_TRT : U_S2;
                    } else {
                        sc = C_S2 + (trt ? C_TRT : 0.0);
                        su = U_S2;
                    }
                }

                ic += sc * v_dw[t + 1];
                iq += su * v_dw[t + 1];
            }
                    local_c += ic;
                    local_q += iq;
                }
                t_c[tid] = local_c;
                t_q[tid] = local_q;
            });
        }
        double sum_c = 0.0, sum_q = 0.0;
        for (unsigned int tid = 0; tid < n_threads; ++tid) {
            threads[tid].join();
            sum_c += t_c[tid];
            sum_q += t_q[tid];
        }
        return {sum_c / N_I, sum_q / N_I};
    };

    std::ofstream out("results/cpp_cross_verification.csv");
    out << "Archetype_ID,Profile,Cost_NoTrt,QALY_NoTrt,Cost_Trt,QALY_Trt,Inc_Cost,Inc_QALY,ICER\n";
    out << std::fixed << std::setprecision(4);

    for (int aid = 1; aid <= 3; ++aid) {
        for (const auto& p : profiles) {
            SimSummary no_t = run_arm(p, false, aid);
            SimSummary trt  = run_arm(p, true, aid);
            double dc = trt.mean_cost - no_t.mean_cost;
            double dq = trt.mean_qaly - no_t.mean_qaly;
            double icer = dc / dq;
            out << aid << "," << p.name << "," << no_t.mean_cost << "," << no_t.mean_qaly << ","
                << trt.mean_cost << "," << trt.mean_qaly << ","
                << dc << "," << dq << "," << icer << "\n";
            std::cout << "Arch " << aid << " | " << p.name
                      << " | IncCost=" << dc << " | IncQALY=" << dq << " | ICER=" << icer << "\n";
        }
    }
    return 0;
}
