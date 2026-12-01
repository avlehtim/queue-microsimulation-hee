"""Generate Figure 2: Waiting-Time Calibration Validation (PHC ECDF & SHC Survival)."""
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

with open("results/ecdf_data.json", "r", encoding="utf-8") as f:
    ecdf = json.load(f)
val_df = pd.read_csv("results/validation_profiles.csv").set_index("Profile")

colors = {"Low": "#009E73", "Medium": "#0072B2", "High": "#D55E00"}
styles = {"Low": "-", "Medium": "--", "High": "-."}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
fig.patch.set_facecolor("white")

# Panel (a): PHC ECDF vs Statutory Target Benchmarks
for prof in ["Low", "Medium", "High"]:
    x = np.array(ecdf[prof]["phc_grid"])
    y = np.array(ecdf[prof]["phc_ecdf"]) * 100.0
    rmse = val_df.loc[prof, "PHC_RMSE_pp"]
    ax1.step(x, y, where="post", color=colors[prof], linestyle=styles[prof], linewidth=2.0,
             label=f"{prof} sim (RMSE = {rmse:.3f} pp)")
    tx = [0, 7, 14, 90]
    ty = [
        val_df.loc[prof, "PHC_Target_0d"],
        val_df.loc[prof, "PHC_Target_7d"],
        val_df.loc[prof, "PHC_Target_14d"],
        val_df.loc[prof, "PHC_Target_90d"],
    ]
    ax1.scatter(tx, ty, color=colors[prof], edgecolor="white", s=55, zorder=5)

ax1.scatter([], [], color="#374151", edgecolor="white", s=55, label="Registry targets (0, 7, 14, 90d)")
ax1.set_xlabel("Primary Care Waiting Time (days)")
ax1.set_ylabel("Cumulative Proportion Seen (%)")
ax1.set_title("(a) Primary Care (PHC) ECDF vs. Targets", fontweight="bold", loc="left", pad=10)
ax1.set_xlim(-2, 92)
ax1.set_ylim(45, 103)
ax1.set_xticks([0, 7, 14, 30, 60, 90])
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)

# Panel (b): SHC Survival Curves vs 180-Day Tail Targets
for prof in ["Low", "Medium", "High"]:
    x = np.array(ecdf[prof]["shc_grid"])
    y_sim = np.array(ecdf[prof]["shc_surv"]) * 100.0
    y_theo = np.array(ecdf[prof]["shc_theo_surv"]) * 100.0
    ax2.plot(x, y_theo, color=colors[prof], linestyle=":", linewidth=1.6, alpha=0.85)
    sim180 = val_df.loc[prof, "SHC_Sim_gt180d"]
    tgt180 = val_df.loc[prof, "SHC_Target_gt180d"]
    ax2.plot(x, y_sim, color=colors[prof], linestyle=styles[prof], linewidth=2.2,
             label=f"{prof}: {sim180:.2f}% vs {tgt180:.2f}% target")
    ax2.scatter([180], [tgt180], color=colors[prof], edgecolor="black", marker="D", s=55, zorder=6)

ax2.axvline(180, color="#6B7280", linestyle="--", linewidth=1.2, alpha=0.8)
ax2.text(174, 42, "180-day\nbenchmark", ha="right", va="center", fontsize=8.5, color="#374151")
ax2.plot([], [], color="#374151", linestyle=":", linewidth=1.6, label="Theoretical Exp(λ) curve")
ax2.scatter([], [], color="white", edgecolor="black", marker="D", s=50, label="Empirical >180d target")

ax2.set_xlabel("Specialized Care Waiting Time (days)")
ax2.set_ylabel("Proportion Still Waiting, P(wait > t) (%)")
ax2.set_title("(b) Specialized Care (SHC) Survival Curves", fontweight="bold", loc="left", pad=10)
ax2.set_xlim(0, 365)
ax2.set_ylim(0, 102)
ax2.set_xticks([0, 60, 120, 180, 240, 300, 360])
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

plt.tight_layout(pad=1.3)
plt.savefig("figures/fig_validation.png", dpi=300, bbox_inches="tight")
