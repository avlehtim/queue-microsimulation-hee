"""Generate Figure 3: Continuous Congestion Sweep (ICER & INMB Across Archetypes)."""
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

df = pd.read_csv("results/congestion_sweep.csv")

arch_cfg = {
    1: ("Archetype 1: Constrained-Pathway", "#0072B2", "o", "-"),
    2: ("Archetype 2: Access-Delayed", "#E69F00", "s", "--"),
    3: ("Archetype 3: Queue-Bypassing", "#009E73", "^", "-."),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
fig.patch.set_facecolor("white")

for aid, (lbl, col, mk, ls) in arch_cfg.items():
    sub = df[df["Archetype_ID"] == aid].sort_values("shc_gt180_pct")
    ax1.plot(sub["shc_gt180_pct"], sub["icer"] / 1000.0, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.5, label=lbl)
    ax2.plot(sub["shc_gt180_pct"], sub["inmb_100k"] / 1000.0, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.5, label=lbl)

# Annotate key directional contrasts
ax1.axhline(88.854, color="#6B7280", linestyle=":", linewidth=1.1, label="Arch. 1/3 unconstrained baseline")
ax1.set_xlabel("Specialized Care Tail Congestion, P(wait > 180 days) (%)")
ax1.set_ylabel("ICER (EUR thousands / QALY)")
ax1.set_title("(a) ICER Trajectory Across Congestion Severity", fontweight="bold", loc="left", pad=10)
ax1.set_xlim(-1, 41)
ax1.set_ylim(55, 95)
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.38), frameon=True, framealpha=0.95, fontsize=8.3)

ax2.set_xlabel("Specialized Care Tail Congestion, P(wait > 180 days) (%)")
ax2.set_ylabel("Incremental NMB per Patient (EUR thousands, WTP=100k)")
ax2.set_title("(b) Incremental Net Monetary Benefit (WTP = €100k/QALY)", fontweight="bold", loc="left", pad=10)
ax2.set_xlim(-1, 41)
ax2.set_ylim(1.5, 20.5)
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=8.4)

plt.tight_layout(pad=1.3)
plt.savefig("figures/fig_congestion_sweep.png", dpi=300, bbox_inches="tight")
