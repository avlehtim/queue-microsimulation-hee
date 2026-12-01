"""Generate Figure 4: Structural Sensitivity Analysis (Horizons & Pure FIFO Utilization)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

df_h_base = pd.read_csv("results/sensitivity_horizon.csv")
df_h_60 = pd.read_csv("results/sensitivity_horizon_60y.csv")
df_h = pd.concat([df_h_base, df_h_60], ignore_index=True)
df_sweep = pd.read_csv("results/sensitivity_fifo_demand_sweep.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
fig.patch.set_facecolor("white")

# --- Panel (a): Horizon & 5-year Finite Congestion Sensitivity (Archetypes 1 & 3) ---
profs = ["No-waiting", "Low", "Medium", "High"]
x = np.arange(len(profs))

hor_specs = [
    ("30y (5y Finite Congestion)", 1, "Arch 1: 5y Window", "#56B4E9", "s", "--"),
    ("30y Base Case", 1, "Arch 1: 30y Base", "#0072B2", "o", "-"),
    ("60y (Age 25-85)", 1, "Arch 1: 60y (Age 25-85)", "#2B5C8F", "^", "-."),
    ("100y Lifetime", 1, "Arch 1: 100y Asymptotic", "#003B5C", "D", ":"),
    ("30y (5y Finite Congestion)", 3, "Arch 3: 5y Window", "#66C2A5", "v", "--"),
    ("30y Base Case", 3, "Arch 3: 30y Base", "#009E73", "P", "-"),
    ("60y (Age 25-85)", 3, "Arch 3: 60y (Age 25-85)", "#1B7837", "*", "-."),
    ("100y Lifetime", 3, "Arch 3: 100y Asymptotic", "#00441B", "X", ":"),
]

for h_name, aid, lbl, col, mk, ls in hor_specs:
    sub = df_h[(df_h["Horizon"] == h_name) & (df_h["Archetype_ID"] == aid)].set_index("Profile")
    vals = [sub.loc[p, "icer"] / 1000.0 for p in profs]
    ms = 6.8 if mk == "*" else 5.2
    ax1.plot(x, vals, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=ms, label=lbl)

ax1.axhline(100.0, color="#D55E00", linestyle="--", linewidth=1.4, label="EUR 100k/QALY WTP")
ax1.set_xticks(x)
ax1.set_xticklabels(profs)
ax1.set_xlabel("Congestion Profile")
ax1.set_ylabel("ICER (EUR thousands / QALY)")
ax1.set_title("(a) Time Horizon & Finite-Congestion Window", fontweight="bold", loc="left", pad=10)
ax1.set_ylim(66, 108)
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=7.3, columnspacing=0.9)

# --- Panel (b): Unconfounded Pure Non-Disease-Worsening Referral Expansion ---
growth_vals = sorted(df_sweep["referral_growth_pct"].unique())

mod = df_sweep[df_sweep["Regime"].str.startswith("Moderate")].sort_values("referral_growth_pct")
sat = df_sweep[df_sweep["Regime"].str.startswith("Near-Saturated")].sort_values("referral_growth_pct")

ax2.plot(
    mod["referral_growth_pct"], mod["dist_icer"] / 1000.0,
    color="#0072B2", linestyle="--", marker="s", linewidth=1.8, markersize=5.0,
    label="Moderate Buffer (rho0 = 0.90): Distributional (Flat)",
)
ax2.plot(
    mod["referral_growth_pct"], mod["fifo_icer"] / 1000.0,
    color="#0072B2", linestyle="-", marker="o", linewidth=2.2, markersize=5.8,
    label="Moderate Buffer (rho0 = 0.90): Endogenous FIFO",
)
ax2.plot(
    sat["referral_growth_pct"], sat["dist_icer"] / 1000.0,
    color="#D55E00", linestyle="--", marker="^", linewidth=1.8, markersize=5.2,
    label="Near-Saturated (rho0 = 0.992): Distributional (Flat)",
)
ax2.plot(
    sat["referral_growth_pct"], sat["fifo_icer"] / 1000.0,
    color="#D55E00", linestyle="-", marker="D", linewidth=2.2, markersize=5.5,
    label="Near-Saturated (rho0 = 0.992): Endogenous FIFO",
)

for _, row in sat.iterrows():
    g = row["referral_growth_pct"]
    y_val = row["fifo_icer"] / 1000.0
    if g in (2, 5, 10, 15):
        offset_y = 2.0 if g < 15 else 2.2
        offset_x = 0.0 if g < 15 else -0.6
        ax2.annotate(
            f"rho={row['rho_trt']:.2f}",
            xy=(g, y_val), xytext=(g + offset_x, y_val + offset_y),
            fontsize=7.5, color="#9A3412", ha="center",
        )

for _, row in mod.iterrows():
    g = row["referral_growth_pct"]
    y_val = row["fifo_icer"] / 1000.0
    if g in (10, 15):
        offset_y = 2.0
        offset_x = 0.1 if g == 10 else -0.5
        ax2.annotate(
            f"rho={row['rho_trt']:.2f}",
            xy=(g, y_val), xytext=(g + offset_x, y_val + offset_y),
            fontsize=7.5, color="#004D7A", ha="center",
        )

ax2.axhline(100.0, color="#4B5563", linestyle="--", linewidth=1.2, label="EUR 100k/QALY WTP")
ax2.set_xticks(growth_vals)
ax2.set_xticklabels([f"+{g}%" for g in growth_vals])
ax2.set_xlabel("Added Non-Disease-Worsening SHC Referrals (%)")
ax2.set_ylabel("ICER (EUR thousands / QALY)")
ax2.set_title("(b) Pure Queue Divergence Under Referral Growth", fontweight="bold", loc="left", pad=10)
ax2.set_xlim(-0.8, 16.0)
ax2.set_ylim(85, 130)
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5)

plt.tight_layout(pad=1.3)
plt.savefig("figures/fig_sensitivity.png", dpi=300, bbox_inches="tight")
