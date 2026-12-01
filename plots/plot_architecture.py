"""Generate Figure 1: Queue-Augmented Sick-Sicker Microsimulation & Three Archetypes."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
fig.patch.set_facecolor("white")

# --- Panel (a): Daily-Cycle Queue-Augmented State-Transition Architecture ---
ax1.set_xlim(0, 10.2)
ax1.set_ylim(0, 7.6)
ax1.axis("off")
ax1.text(0.1, 7.3, "(a) Queue-Augmented Daily-Cycle Microsimulation", fontsize=11, fontweight="bold", color="#111827")

def box(ax, x, y, w, h, title, sub, fc="#F3F4F6", ec="#374151", lw=1.6, tc="#111827"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.16", facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=7.8, color="#374151")

def arrow(ax, x1, y1, x2, y2, label="", rad=0.0, col="#374151", lw=1.4, lx=0.0, ly=0.0, ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=5.5,head_width=3.2", color=col, linewidth=lw, linestyle=ls)
    ax.add_patch(arr)
    if label:
        mx, my = 0.5 * (x1 + x2) + lx, 0.5 * (y1 + y2) + ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.8, color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

# Queue callouts ABOVE S1 and S2 so mortality arrows below never cross any box
box(ax1, 3.65, 5.55, 2.85, 1.05, "PHC Wait Draw W_PHC", "Piecewise Uniform (0,7,14,90d)\nPost-wait S1->H if p_eff=0.50", fc="#FEF9C3", ec="#B45309", lw=1.2)
box(ax1, 7.10, 5.55, 2.85, 1.05, "SHC Wait Draw W_SHC", "Exp(λ): λ = -ln(P>180)/180\nW = ceil(T); post-wait S2->S1", fc="#FEE2E2", ec="#B91C1C", lw=1.2)

# Health states along middle row
box(ax1, 0.25, 3.10, 2.05, 1.40, "Healthy (H)", "u = 1.00 | c = €2k/yr", fc="#E8F4F8", ec="#0072B2")
box(ax1, 3.80, 3.10, 2.55, 1.40, "Sick (S1)\nPHC Queue Step", "u = 0.75 (Trt: 0.95)\nc = €4k (+€12k Trt)", fc="#FFF7E6", ec="#E69F00")
box(ax1, 7.35, 3.10, 2.45, 1.40, "Sicker (S2)\nSHC Queue Step", "u = 0.50 | c = €15k\n(+€12k Trt)", fc="#FDECE6", ec="#D55E00")
box(ax1, 3.80, 0.45, 2.55, 1.10, "Dead (D)", "Absorbing state\n(RR_S1=3, RR_S2=10)", fc="#F3F4F6", ec="#4B5563")

# Horizontal transitions
arrow(ax1, 2.40, 4.02, 3.70, 4.02, "p_HS1 (PHC queue)", col="#0072B2", ly=0.35)
arrow(ax1, 3.70, 3.48, 2.40, 3.48, "S1->H (post-wait)", col="#009E73", ly=-0.35)
arrow(ax1, 6.45, 4.02, 7.25, 4.02, "p_S1S2", col="#D55E00", ly=0.32)
arrow(ax1, 7.25, 3.48, 6.45, 3.48, "S2->S1", col="#009E73", ly=-0.32)

# Links from Queue Draw boxes down to S1/S2
arrow(ax1, 5.07, 5.45, 5.07, 4.60, "", col="#B45309", ls="--")
arrow(ax1, 8.52, 5.45, 8.52, 4.60, "", col="#B91C1C", ls="--")

# Mortality arrows cleanly below
arrow(ax1, 1.28, 3.00, 3.70, 1.00, "p_HD", rad=0.16, col="#4B5563", lx=-0.25, ly=-0.10)
arrow(ax1, 5.07, 3.00, 5.07, 1.65, "p_S1D", col="#4B5563", lx=0.36, ly=0.0)
arrow(ax1, 8.58, 3.00, 6.45, 1.00, "p_S2D", rad=-0.16, col="#4B5563", lx=0.25, ly=-0.10)

# --- Panel (b): Three Intervention-Constraint Archetypes ---
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 7.6)
ax2.axis("off")
ax2.text(0.1, 7.3, "(b) Three Intervention-Constraint Archetypes", fontsize=11, fontweight="bold", color="#111827")

box(ax2, 0.25, 5.00, 9.5, 1.78,
    "Archetype 1: Constrained-Pathway Symptomatic Therapy",
    "• Both arms face PHC & SHC queues; Trt adds €12k/yr in S1 & S2\n"
    "• Utility gain (+0.20) in S1 only -> Quality-limiting bottleneck erosion\n"
    "• Congestion effect: ICER increases, INMB decreases",
    fc="#EFF6FF", ec="#0072B2", lw=1.6)

box(ax2, 0.25, 2.75, 9.5, 1.78,
    "Archetype 2: Access-Delayed / Gated Initiation",
    "• Trt cost & benefit gated until wait = 0 (PHC in S1; SHC in S2: +0.20)\n"
    "• Constant benefit-to-cost ratio -> Access-limiting constraint\n"
    "• Congestion effect: ICER invariant (€60k/QALY), INMB drops (VoI > 0)",
    fc="#FFFBEB", ec="#E69F00", lw=1.6)

box(ax2, 0.25, 0.50, 9.5, 1.78,
    "Archetype 3: Queue-Bypassing / Throughput-Alleviating",
    "• Trt bypasses SHC bottleneck (W_SHC = 0 in Trt arm; SoC waits)\n"
    "• Faster recovery from S2 avoids prolonged low-utility detention\n"
    "• Congestion effect: Rescue effect -> ICER decreases, INMB increases",
    fc="#ECFDF5", ec="#009E73", lw=1.6)

plt.tight_layout(pad=1.0)
plt.savefig("figures/fig_model_architecture.png", dpi=300, bbox_inches="tight")
