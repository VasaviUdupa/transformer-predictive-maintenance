"""Regenerate EDA figures 05 and 14 with correct mathtext gas labels."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT  = os.path.join(ROOT, "figures", "eda")

GAS_NAMES = ["H2", "CO", "C2H4", "C2H2"]

data     = np.load(os.path.join(ROOT, "data", "processed_train.npz"), allow_pickle=True)
seqs_raw = data["sequences_raw"]   # (2100, 420, 4)
fdd      = data["fdd_labels"]
timesteps = np.arange(seqs_raw.shape[1])

# ── Figure 05: example sequences by class ────────────────────────────────────
fig, axes = plt.subplots(4, 1, figsize=(10, 10), constrained_layout=True)
for cls_idx, cls in enumerate([1, 2, 3, 4]):
    idx = np.where(fdd == cls)[0][0]
    ax  = axes[cls_idx]
    for i, gas_name in enumerate(GAS_NAMES):
        ax.plot(timesteps, seqs_raw[idx, :, i], label=gas_name,
                linewidth=1.5, alpha=0.8)
    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("Concentration", fontsize=11)
    ax.set_title(f"FDD Class {cls} - Example Sequence", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

fig.savefig(os.path.join(OUT, "05_example_sequences_by_class.png"),
            bbox_inches="tight", dpi=150)
plt.close(fig)
print("Saved: 05_example_sequences_by_class.png")

# ── Figure 14: rolling statistics ────────────────────────────────────────────
WINDOWS = [10, 30, 60]
# Use a Class 3 transformer — has more variation so lines separate clearly
idx_example = np.where(fdd == 3)[0][2]

fig, axes = plt.subplots(4, 1, figsize=(12, 10), constrained_layout=True)
for g, (gas_name, ax) in enumerate(zip(GAS_NAMES, axes)):
    gas_values = seqs_raw[idx_example, :, g]
    ax.plot(timesteps, gas_values, label="Raw Signal",
            linewidth=1, alpha=0.6, color="gray")
    colors = ["steelblue", "darkorange", "forestgreen"]
    for w, color in zip(WINDOWS, colors):
        rolling_mean = pd.Series(gas_values).rolling(window=w, center=True).mean()
        ax.plot(timesteps, rolling_mean,
                label=f"{w}-step Rolling Mean", linewidth=1.8, color=color)
    ax.set_ylabel(f"{gas_name} Concentration", fontsize=11)
    ax.set_xlabel("Timestep", fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

fig.suptitle("Rolling Statistics — Example Fault Transformer (Class 3)", fontsize=13)
fig.savefig(os.path.join(OUT, "14_rolling_statistics.png"),
            bbox_inches="tight", dpi=150)
plt.close(fig)
print("Saved: 14_rolling_statistics.png")
