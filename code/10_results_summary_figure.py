"""
Script 10: Results Summary Figure
Generates figures/final/results_summary.png — a two-panel bar chart
showing RUL RMSE and FDD Macro F1 across all models.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Output path ────────────────────────────────────────────────────────────────
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "figures", "final")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "results_summary.png")

# ── UW brand colours ───────────────────────────────────────────────────────────
UW_PURPLE = "#4b2e83"
UW_GOLD   = "#b7a57a"
GREY      = "#888888"

# ── Data (from results CSVs) ───────────────────────────────────────────────────
rul_models = ["Random\nForest", "Std\nLSTM", "Censored\nLSTM", "Quantile\nLSTM", "GRU",   "1D-CNN"]
rul_rmse   = [108.05,            93.93,        95.46,             98.17,            88.34,   116.22]

fdd_models = ["Random\nForest", "Weighted\nLSTM", "GRU",  "1D-CNN"]
fdd_f1     = [0.891,             0.891,             0.883,   0.789]

# ── Colours: highlight the best bar in gold, rest in purple ──────────────────
def bar_colours(values, lower_is_better=True):
    """Return list of colours; best bar gets UW_GOLD."""
    if lower_is_better:
        best = min(values)
    else:
        best = max(values)
    return [UW_GOLD if abs(v - best) < 1e-9 else UW_PURPLE for v in values]

rul_colours = bar_colours(rul_rmse, lower_is_better=True)
fdd_colours = bar_colours(fdd_f1,   lower_is_better=False)

# ── Figure: stacked portrait (fits column on slide) ───────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), constrained_layout=True)
fig.patch.set_facecolor("white")

# ── Panel 1: RUL RMSE ─────────────────────────────────────────────────────────
x1 = np.arange(len(rul_models))
bars1 = ax1.bar(x1, rul_rmse, color=rul_colours, width=0.55,
                edgecolor="white", linewidth=0.8, zorder=3)

for bar, val in zip(bars1, rul_rmse):
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 1.5,
             f"{val:.1f}", ha="center", va="bottom",
             fontsize=9, fontweight="bold", color="#222222")

ax1.set_xticks(x1)
ax1.set_xticklabels(rul_models, fontsize=9)
ax1.set_ylabel("RMSE (cycles)", fontsize=10)
ax1.set_title("RUL — Uncensored RMSE  (lower is better)",
              fontsize=11, fontweight="bold", pad=8)
ax1.set_ylim(0, 140)
ax1.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
ax1.set_axisbelow(True)
ax1.spines[["top", "right"]].set_visible(False)

best_idx1 = rul_rmse.index(min(rul_rmse))
ax1.annotate("Best", xy=(x1[best_idx1], rul_rmse[best_idx1]),
             xytext=(x1[best_idx1] + 0.7, rul_rmse[best_idx1] + 12),
             fontsize=8, color=UW_GOLD, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=UW_GOLD, lw=1.2))

# ── Panel 2: FDD Macro F1 ─────────────────────────────────────────────────────
x2 = np.arange(len(fdd_models))
bars2 = ax2.bar(x2, fdd_f1, color=fdd_colours, width=0.45,
                edgecolor="white", linewidth=0.8, zorder=3)

for bar, val in zip(bars2, fdd_f1):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.005,
             f"{val:.3f}", ha="center", va="bottom",
             fontsize=9, fontweight="bold", color="#222222")

ax2.set_xticks(x2)
ax2.set_xticklabels(fdd_models, fontsize=9)
ax2.set_ylabel("Macro F1", fontsize=10)
ax2.set_title("FDD Classification — Macro F1  (higher is better)",
              fontsize=11, fontweight="bold", pad=8)
ax2.set_ylim(0, 1.02)
ax2.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
ax2.set_axisbelow(True)
ax2.spines[["top", "right"]].set_visible(False)

ax2.axhline(0.891, color=GREY, linestyle=":", lw=1.4, label="RF baseline (0.891)")
ax2.legend(fontsize=8, loc="lower right")

# ── Legend ────────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(color=UW_PURPLE, label="Model"),
    mpatches.Patch(color=UW_GOLD,   label="Best"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=2,
           fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.01))

plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved: {OUT_PATH}")
