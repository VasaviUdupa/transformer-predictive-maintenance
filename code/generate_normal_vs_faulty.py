"""
Generate Normal vs Faulty Transformer Comparison
For Presentation Slide 7

Shows two side-by-side plots:
- Left: Normal transformer (Class 1) with rolling statistics
- Right: Faulty transformer (Class 3/4) with rolling statistics
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_transformer_data

DATA_DIR = '../data'
OUTPUT_DIR = '../figures/eda'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Gas names
GAS_NAMES = [r'$H_2$', 'CO', r'$C_2H_4$', r'$C_2H_2$']

def compute_rolling_stats(sequence, windows=[10, 30, 60]):
    """Compute rolling mean for given windows"""
    rolling_means = {}
    for w in windows:
        rolling_means[w] = np.convolve(sequence, np.ones(w)/w, mode='same')
    return rolling_means

# Load data
train_seqs, train_rul, train_fdd, train_ids, train_censored = load_transformer_data(
    DATA_DIR, 'train'
)

print(f"Loaded {len(train_seqs)} transformers")
print(f"Class distribution: {np.bincount(train_fdd)}")

# Find example normal transformer (Class 1)
normal_idx = np.where(train_fdd == 1)[0][0]
print(f"\nNormal example: index {normal_idx}, RUL={train_rul[normal_idx]}")

# Find example faulty transformer (Class 3 or 4 with clear pattern)
# Try Class 4 first (low-temperature overheating)
faulty_candidates = np.where(train_fdd == 4)[0]
if len(faulty_candidates) == 0:
    faulty_candidates = np.where(train_fdd == 3)[0]
faulty_idx = faulty_candidates[5]  # Pick one with interesting pattern
print(f"Faulty example: index {faulty_idx}, Class {train_fdd[faulty_idx]}, RUL={train_rul[faulty_idx]}")

# Create figure
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Normal vs. Faulty Transformer Gas Evolution', fontsize=16, fontweight='bold', y=0.995)

windows = [10, 30, 60]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
window_labels = ['10-step', '30-step', '60-step']

# Plot Normal (top row)
normal_seq = train_seqs[normal_idx]
for gas_idx, ax in enumerate(axes[0]):
    gas_values = normal_seq[:, gas_idx]

    # Plot raw signal (gray)
    ax.plot(gas_values, color='gray', alpha=0.4, linewidth=1, label='Raw')

    # Plot rolling means
    rolling = compute_rolling_stats(gas_values, windows)
    for w, color, label in zip(windows, colors, window_labels):
        ax.plot(rolling[w], color=color, linewidth=1.5, label=label)

    ax.set_title(f'{GAS_NAMES[gas_idx]} (Normal, Class 1)', fontweight='bold', fontsize=11)
    ax.set_xlabel('Timestep', fontsize=9)
    ax.set_ylabel('Concentration', fontsize=9)
    ax.grid(True, alpha=0.3)
    if gas_idx == 3:  # Only show legend on last subplot
        ax.legend(fontsize=8, loc='best')

# Plot Faulty (bottom row)
faulty_seq = train_seqs[faulty_idx]
for gas_idx, ax in enumerate(axes[1]):
    gas_values = faulty_seq[:, gas_idx]

    # Plot raw signal (gray)
    ax.plot(gas_values, color='gray', alpha=0.4, linewidth=1, label='Raw')

    # Plot rolling means
    rolling = compute_rolling_stats(gas_values, windows)
    for w, color, label in zip(windows, colors, window_labels):
        ax.plot(rolling[w], color=color, linewidth=1.5, label=label)

    ax.set_title(f'{GAS_NAMES[gas_idx]} (Faulty, Class {train_fdd[faulty_idx]})',
                 fontweight='bold', fontsize=11, color='darkred')
    ax.set_xlabel('Timestep', fontsize=9)
    ax.set_ylabel('Concentration', fontsize=9)
    ax.grid(True, alpha=0.3)
    if gas_idx == 3:  # Only show legend on last subplot
        ax.legend(fontsize=8, loc='best')

plt.tight_layout()
save_path = f'{OUTPUT_DIR}/15_normal_vs_faulty_comparison.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: {save_path}")
plt.close()

print("\n✓ Done!")
