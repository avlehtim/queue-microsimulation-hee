"""Generate Figure 4: Structural Sensitivity Analysis (Horizons & Endogenous FIFO)."""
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

df_h = pd.read_csv("results/sensitivity_horizon.csv")
df_f = pd.read_csv("results/sensitivity_fifo.csv")
df_m = pd.read_csv("results/main_results_archetypes.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
fig.patch.set_facecolor("white")

# --- Panel (a): Horizon & 5-year Finite Congestion Sensitivity (Archetypes 1 & 3) ---
profs = ["No-waiting", "Low", "Medium", "High"]
x = np.arange(len(profs))

hor_specs = [
    ("30y Base Case", 1, "Arch 1: 30y Base", "#0072B2", "o", "-"),
    ("30y (5y Finite Congestion)", 1, "Arch 1: 5y Congestion", "#56B4E9", "s", "--"),
    ("100y Lifetime", 1, "Arch 1: 100y Lifetime", "#004D7A", "D", ":"),
    ("30y Base Case", 3, "Arch 3: 30y Base", "#009E73", "^", "-"),
    ("30y (5y Finite Congestion)", 3, "Arch 3: 5y Congestion", "#66C2A5", "v", "--"),
    ("100y Lifetime", 3, "Arch 3: 100y Lifetime", "#005A40", "P", ":"),
]

for h_name, aid, lbl, col, mk, ls in hor_specs:
    sub = df_h[(df_h["Horizon"] == h_name) & (df_h["Archetype_ID"] == aid)].set_index("Profile")
    vals = [sub.loc[p, "icer"] / 1000.0 for p in profs]
    ax1.plot(x, vals, color=col, marker=mk, linestyle=ls, linewidth=1.9, markersize=5.5, label=lbl)

ax1.axhline(100.0, color="#D55E00", linestyle="--", linewidth=1.4, label="€100k/QALY WTP threshold")
ax1.set_xticks(x)
ax1.set_xticklabels(profs)
ax1.set_xlabel("Congestion Profile")
ax1.set_ylabel("ICER (EUR thousands / QALY)")
ax1.set_title("(a) Time Horizon & Finite-Congestion Window", fontweight="bold", loc="left", pad=10)
ax1.set_ylim(75, 112)
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.6)

# --- Panel (b): Distributional Delay vs. Endogenous FIFO (Medium & High Profiles) ---
categories = [
    "Arch 1\n(Neutral)\nMed",
    "Arch 1\n(Neutral)\nHigh",
    "Arch 3\n(Bypass)\nMed",
    "Arch 3\n(Bypass)\nHigh",
    "+15% Ref\n(Spillover)\nMed",
    "+15% Ref\n(Spillover)\nHigh",
]

def get_dist(aid, prof):
    return df_m[(df_m["Archetype_ID"] == aid) & (df_m["Profile"] == prof)]["icer"].values[0] / 1000.0

def get_fifo(scen, prof):
    return df_f[(df_f["Model"] == "Endogenous FIFO") & (df_f["Scenario"] == scen) & (df_f["Profile"] == prof)]["icer"].values[0] / 1000.0

def get_dist_up(prof):
    return df_f[(df_f["Model"] == "Distributional Delay") & (df_f["Scenario"] == "Demand-increasing (+15% SHC referral)") & (df_f["Profile"] == prof)]["icer"].values[0] / 1000.0

dist_vals = [
    get_dist(1, "Medium"),
    get_dist(1, "High"),
    get_dist(3, "Medium"),
    get_dist(3, "High"),
    get_dist_up("Medium"),
    get_dist_up("High"),
]
fifo_vals = [
    get_fifo("Archetype 1 (Demand-neutral)", "Medium"),
    get_fifo("Archetype 1 (Demand-neutral)", "High"),
    get_fifo("Archetype 3 (Queue-bypassing)", "Medium"),
    get_fifo("Archetype 3 (Queue-bypassing)", "High"),
    get_fifo("Demand-increasing (+15% SHC referral)", "Medium"),
    get_fifo("Demand-increasing (+15% SHC referral)", "High"),
]

xb = np.arange(len(categories))
w = 0.36
b1 = ax2.bar(xb - w / 2, dist_vals, width=w, color="#0072B2", edgecolor="white", label="Distributional Delay")
b2 = ax2.bar(xb + w / 2, fifo_vals, width=w, color="#D55E00", edgecolor="white", hatch="//", label="Endogenous Shared FIFO")

for rect in b1:
    h = rect.get_height()
    ax2.text(rect.get_x() + rect.get_width() / 2, h + 3, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color="#004D7A")
for rect in b2:
    h = rect.get_height()
    ax2.text(rect.get_x() + rect.get_width() / 2, h + 3, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color="#9A3412")

ax2.axhline(100.0, color="#4B5563", linestyle="--", linewidth=1.1, label="€100k/QALY WTP")
ax2.set_xticks(xb)
ax2.set_xticklabels(categories, fontsize=8.3)
ax2.set_ylabel("ICER (EUR thousands / QALY)")
ax2.set_title("(b) Distributional Delay vs. Endogenous FIFO Queue", fontweight="bold", loc="left", pad=10)
ax2.set_ylim(0, max(max(dist_vals), max(fifo_vals)) * 1.16)
ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.3)

plt.tight_layout(pad=1.2)
plt.savefig("figures/fig_sensitivity.png", dpi=300, bbox_inches="tight")
