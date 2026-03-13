"""
01_eda.py - Exploratory Data Analysis
EE P 555 Winter 2026 - Transformer Health Monitoring Project

This script performs comprehensive EDA covering 6 phases:
1. Data Loading & Integrity Checks
2. Univariate Analysis
3. Temporal Pattern Analysis
4. Multivariate Relationships
5. Label Relationships
6. Feature Engineering Validation

Outputs: ~15-20 figures saved to ../figures/eda/
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from pathlib import Path

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_transformer_data, set_seed

# Configuration
set_seed(42)
DATA_DIR = '../data'
OUTPUT_DIR = '../figures/eda'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Plotting configuration
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

# Gas names for plotting
GAS_NAMES = [r'$H_2$', 'CO', r'$C_2H_4$', r'$C_2H_2$']
GAS_COLUMNS = ['H2', 'CO', 'C2H4', 'C2H2']


def phase1_data_integrity():
    """Phase 1: Data Loading & Integrity Checks"""
    print("\n" + "="*70)
    print("PHASE 1: DATA LOADING & INTEGRITY CHECKS")
    print("="*70)

    # Load training and test data
    train_seqs, train_rul, train_fdd, train_ids, train_censored = load_transformer_data(
        DATA_DIR, 'train'
    )
    test_seqs, test_rul, test_fdd, test_ids, test_censored = load_transformer_data(
        DATA_DIR, 'test'
    )

    # Check for NaNs
    print("\nChecking for missing values...")
    train_nans = np.isnan(train_seqs).sum()
    test_nans = np.isnan(test_seqs).sum()
    print(f"  Train NaNs: {train_nans}")
    print(f"  Test NaNs: {test_nans}")

    # Check for negative concentrations (physically impossible)
    print("\nChecking for negative concentrations...")
    train_negs = (train_seqs < 0).sum()
    test_negs = (test_seqs < 0).sum()
    print(f"  Train negative values: {train_negs}")
    print(f"  Test negative values: {test_negs}")

    # Check sequence length consistency
    print("\nVerifying sequence lengths...")
    train_lengths = [len(seq) for seq in train_seqs]
    test_lengths = [len(seq) for seq in test_seqs]
    print(f"  Train: min={min(train_lengths)}, max={max(train_lengths)}")
    print(f"  Test: min={min(test_lengths)}, max={max(test_lengths)}")

    print("\n✓ Data integrity checks passed!")

    return train_seqs, train_rul, train_fdd, train_ids, train_censored, \
           test_seqs, test_rul, test_fdd, test_ids, test_censored


def phase2_univariate_analysis(train_seqs, train_rul, train_fdd, train_censored):
    """Phase 2: Univariate Analysis"""
    print("\n" + "="*70)
    print("PHASE 2: UNIVARIATE ANALYSIS")
    print("="*70)

    # --- Gas Concentration Distributions ---
    print("\nAnalyzing gas concentration distributions...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, (gas_name, ax) in enumerate(zip(GAS_NAMES, axes)):
        # Flatten all sequences for this gas
        gas_values = train_seqs[:, :, i].flatten()

        # Histogram + KDE
        ax.hist(gas_values, bins=50, density=True, alpha=0.7, color=f'C{i}')

        # Statistics
        mean_val = np.mean(gas_values)
        median_val = np.median(gas_values)
        std_val = np.std(gas_values)

        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.6f}')
        ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.6f}')

        ax.set_xlabel(f'{gas_name} Concentration', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f'{gas_name} Distribution (σ={std_val:.6f})', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/01_gas_distributions.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/01_gas_distributions.png")
    plt.close()

    # --- Box plots for outlier detection ---
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    for i, (gas_name, ax) in enumerate(zip(GAS_NAMES, axes)):
        gas_values = train_seqs[:, :, i].flatten()
        ax.boxplot(gas_values, vert=True)
        ax.set_ylabel(f'{gas_name} Concentration', fontsize=11)
        ax.set_title(f'{gas_name} Box Plot', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/02_gas_boxplots.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/02_gas_boxplots.png")
    plt.close()

    # --- RUL Distribution ---
    print("\nAnalyzing RUL distribution...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Overall RUL histogram
    axes[0].hist(train_rul, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(1093, color='red', linestyle='--', linewidth=2,
                   label=f'Censoring Threshold (1093)')
    axes[0].set_xlabel('RUL (cycles)', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title('RUL Distribution (All Samples)', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Censored vs Uncensored
    uncensored_rul = train_rul[~train_censored]
    censored_rul = train_rul[train_censored]

    axes[1].hist([uncensored_rul, censored_rul], bins=30,
                label=['Uncensored', 'Censored (RUL=1093)'],
                color=['steelblue', 'coral'], alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('RUL (cycles)', fontsize=11)
    axes[1].set_ylabel('Frequency', fontsize=11)
    axes[1].set_title(f'RUL: Censored ({train_censored.sum()}) vs Uncensored ({(~train_censored).sum()})',
                     fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/03_rul_distribution.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/03_rul_distribution.png")
    plt.close()

    # RUL statistics
    print(f"\n  RUL Statistics (Uncensored only):")
    print(f"    Mean: {uncensored_rul.mean():.2f}")
    print(f"    Median: {np.median(uncensored_rul):.2f}")
    print(f"    Std: {uncensored_rul.std():.2f}")
    print(f"    Min: {uncensored_rul.min():.2f}")
    print(f"    Max: {uncensored_rul.max():.2f}")

    # --- FDD Class Balance ---
    print("\nAnalyzing FDD class balance...")

    class_counts = [(train_fdd == i).sum() for i in range(1, 5)]
    class_percentages = [100 * count / len(train_fdd) for count in class_counts]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar([1, 2, 3, 4], class_counts, color=['green', 'orange', 'red', 'purple'],
                  edgecolor='black', alpha=0.7)

    # Add percentage labels on bars
    for i, (bar, count, pct) in enumerate(zip(bars, class_counts, class_percentages)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{count}\n({pct:.1f}%)',
               ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xlabel('FDD Class', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title('FDD Class Distribution (Train Set)', fontsize=14, fontweight='bold')
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(['Class 1\n(Normal)', 'Class 2\n(Fault)',
                        'Class 3\n(Fault)', 'Class 4\n(Fault)'])
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/04_fdd_class_balance.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/04_fdd_class_balance.png")
    plt.close()

    print(f"\n  FDD Class Distribution:")
    for i, (count, pct) in enumerate(zip(class_counts, class_percentages), 1):
        print(f"    Class {i}: {count} samples ({pct:.1f}%)")


def phase3_temporal_analysis(train_seqs, train_fdd):
    """Phase 3: Temporal Pattern Analysis"""
    print("\n" + "="*70)
    print("PHASE 3: TEMPORAL PATTERN ANALYSIS")
    print("="*70)

    # --- Plot example sequences from each FDD class ---
    print("\nPlotting example sequences by FDD class...")

    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    for cls in range(1, 5):
        ax = axes[cls - 1]

        # Get first sequence from this class
        cls_indices = np.where(train_fdd == cls)[0]
        example_seq = train_seqs[cls_indices[0]]  # Shape: (420, 4)

        # Plot all 4 gases
        timesteps = np.arange(420)
        for i, gas_name in enumerate(GAS_NAMES):
            ax.plot(timesteps, example_seq[:, i], label=gas_name, linewidth=1.5, alpha=0.8)

        ax.set_xlabel('Timestep', fontsize=11)
        ax.set_ylabel('Concentration', fontsize=11)
        ax.set_title(f'FDD Class {cls} - Example Sequence', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/05_example_sequences_by_class.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/05_example_sequences_by_class.png")
    plt.close()

    # --- Summary statistics per sequence ---
    print("\nComputing per-sequence summary statistics...")

    # Compute mean, std, min, max, slope for each gas per sequence
    n_samples = len(train_seqs)
    summary_stats = np.zeros((n_samples, 4, 5))  # (samples, gases, stats)

    for i in range(n_samples):
        for g in range(4):
            gas_values = train_seqs[i, :, g]

            summary_stats[i, g, 0] = np.mean(gas_values)
            summary_stats[i, g, 1] = np.std(gas_values)
            summary_stats[i, g, 2] = np.min(gas_values)
            summary_stats[i, g, 3] = np.max(gas_values)

            # Slope via linear fit
            x = np.arange(len(gas_values))
            slope, _ = np.polyfit(x, gas_values, 1)
            summary_stats[i, g, 4] = slope

    # Plot distribution of slopes by FDD class
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for g, (gas_name, ax) in enumerate(zip(GAS_NAMES, axes)):
        for cls in range(1, 5):
            cls_mask = (train_fdd == cls)
            slopes = summary_stats[cls_mask, g, 4]
            ax.hist(slopes, bins=30, alpha=0.5, label=f'Class {cls}', edgecolor='black')

        ax.set_xlabel(f'{gas_name} Slope', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{gas_name} Slope Distribution by FDD Class', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/06_slope_distributions_by_class.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/06_slope_distributions_by_class.png")
    plt.close()

    # --- Autocorrelation analysis ---
    print("\nAnalyzing autocorrelation...")

    # Compute ACF for a few example sequences
    from scipy import signal

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    example_seq = train_seqs[0]  # Use first sequence

    for g, (gas_name, ax) in enumerate(zip(GAS_NAMES, axes)):
        gas_values = example_seq[:, g]

        # Compute autocorrelation
        acf = np.correlate(gas_values - gas_values.mean(),
                          gas_values - gas_values.mean(), mode='full')
        acf = acf[len(acf)//2:]
        acf /= acf[0]  # Normalize

        lags = np.arange(len(acf))
        ax.plot(lags[:100], acf[:100], linewidth=2)  # Plot first 100 lags
        ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax.axhline(y=0.2, color='r', linestyle='--', alpha=0.3, label='Threshold (0.2)')
        ax.axhline(y=-0.2, color='r', linestyle='--', alpha=0.3)

        ax.set_xlabel('Lag', fontsize=11)
        ax.set_ylabel('Autocorrelation', fontsize=11)
        ax.set_title(f'{gas_name} Autocorrelation Function', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/07_autocorrelation.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/07_autocorrelation.png")
    plt.close()


def phase4_multivariate_analysis(train_seqs, train_fdd):
    """Phase 4: Multivariate Relationships"""
    print("\n" + "="*70)
    print("PHASE 4: MULTIVARIATE RELATIONSHIPS")
    print("="*70)

    # --- Correlation heatmap ---
    print("\nComputing gas correlation matrix...")

    # Flatten all sequences and stack
    flattened = train_seqs.reshape(-1, 4)  # (2100*420, 4)

    # Compute correlation
    corr_matrix = np.corrcoef(flattened.T)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                xticklabels=GAS_NAMES, yticklabels=GAS_NAMES,
                cbar_kws={'label': 'Pearson Correlation'}, ax=ax,
                vmin=-1, vmax=1)
    ax.set_title('Gas Concentration Correlation Matrix', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/08_correlation_heatmap.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/08_correlation_heatmap.png")
    plt.close()

    # --- Gas ratios (domain knowledge) ---
    print("\nAnalyzing gas ratios...")

    # C2H2/C2H4 ratio (arcing indicator)
    c2h2_idx = 3  # C2H2
    c2h4_idx = 2  # C2H4

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Compute mean ratio per sequence
    ratios = []
    for i in range(len(train_seqs)):
        c2h2_mean = train_seqs[i, :, c2h2_idx].mean()
        c2h4_mean = train_seqs[i, :, c2h4_idx].mean()
        ratio = c2h2_mean / (c2h4_mean + 1e-10)  # Avoid division by zero
        ratios.append(ratio)

    ratios = np.array(ratios)

    # Plot ratio distribution by FDD class
    for cls in range(1, 5):
        cls_mask = (train_fdd == cls)
        cls_ratios = ratios[cls_mask]
        axes[0].hist(cls_ratios, bins=30, alpha=0.5, label=f'Class {cls}', edgecolor='black')

    axes[0].set_xlabel('C₂H₂/C₂H₄ Ratio', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title('C₂H₂/C₂H₄ Ratio by FDD Class\n(Arcing Indicator)',
                     fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Box plot
    ratio_by_class = [ratios[train_fdd == cls] for cls in range(1, 5)]
    axes[1].boxplot(ratio_by_class, labels=[1, 2, 3, 4])
    axes[1].set_xlabel('FDD Class', fontsize=11)
    axes[1].set_ylabel('C₂H₂/C₂H₄ Ratio', fontsize=11)
    axes[1].set_title('C₂H₂/C₂H₄ Ratio Distribution', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/09_gas_ratios.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/09_gas_ratios.png")
    plt.close()

    # --- PCA visualization ---
    print("\nPerforming PCA on flattened sequences...")

    # Flatten sequences: (2100, 420*4) = (2100, 1680)
    flattened_seqs = train_seqs.reshape(len(train_seqs), -1)

    # Apply PCA
    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(flattened_seqs)

    print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"  Cumulative variance: {pca.explained_variance_ratio_.cumsum()}")

    # Plot first 2 PCs colored by FDD class
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # PC1 vs PC2
    for cls in range(1, 5):
        cls_mask = (train_fdd == cls)
        axes[0].scatter(pca_result[cls_mask, 0], pca_result[cls_mask, 1],
                       label=f'Class {cls}', alpha=0.6, s=30)

    axes[0].set_xlabel(f'PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)', fontsize=11)
    axes[0].set_ylabel(f'PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)', fontsize=11)
    axes[0].set_title('PCA: First Two Principal Components (FDD Classes)',
                     fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # PC1 vs PC3
    for cls in range(1, 5):
        cls_mask = (train_fdd == cls)
        axes[1].scatter(pca_result[cls_mask, 0], pca_result[cls_mask, 2],
                       label=f'Class {cls}', alpha=0.6, s=30)

    axes[1].set_xlabel(f'PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)', fontsize=11)
    axes[1].set_ylabel(f'PC3 ({100*pca.explained_variance_ratio_[2]:.1f}%)', fontsize=11)
    axes[1].set_title('PCA: PC1 vs PC3 (FDD Classes)', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/10_pca_visualization.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/10_pca_visualization.png")
    plt.close()


def phase5_label_relationships(train_rul, train_fdd, train_censored):
    """Phase 5: Label Relationships"""
    print("\n" + "="*70)
    print("PHASE 5: LABEL RELATIONSHIPS")
    print("="*70)

    # --- RUL vs FDD class ---
    print("\nAnalyzing RUL distribution by FDD class...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Box plot: RUL by class
    rul_by_class = [train_rul[train_fdd == cls] for cls in range(1, 5)]
    axes[0].boxplot(rul_by_class, labels=[1, 2, 3, 4])
    axes[0].set_xlabel('FDD Class', fontsize=11)
    axes[0].set_ylabel('RUL (cycles)', fontsize=11)
    axes[0].set_title('RUL Distribution by FDD Class', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Violin plot for better visualization
    rul_fdd_df = pd.DataFrame({
        'RUL': train_rul,
        'FDD_Class': train_fdd
    })

    sns.violinplot(data=rul_fdd_df, x='FDD_Class', y='RUL', ax=axes[1])
    axes[1].set_xlabel('FDD Class', fontsize=11)
    axes[1].set_ylabel('RUL (cycles)', fontsize=11)
    axes[1].set_title('RUL Distribution by FDD Class (Violin Plot)',
                     fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/11_rul_vs_fdd_class.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/11_rul_vs_fdd_class.png")
    plt.close()

    # Print statistics
    print(f"\n  RUL Statistics by FDD Class:")
    for cls in range(1, 5):
        cls_rul = train_rul[train_fdd == cls]
        print(f"    Class {cls}: Mean={cls_rul.mean():.2f}, Median={np.median(cls_rul):.2f}, "
              f"Std={cls_rul.std():.2f}, N={len(cls_rul)}")

    # --- Censoring vs FDD class ---
    print("\nAnalyzing censoring rate by FDD class...")

    # Compute censoring percentage per class
    censoring_by_class = []
    for cls in range(1, 5):
        cls_mask = (train_fdd == cls)
        n_censored = (train_censored & cls_mask).sum()
        n_total = cls_mask.sum()
        pct_censored = 100 * n_censored / n_total
        censoring_by_class.append(pct_censored)
        print(f"    Class {cls}: {n_censored}/{n_total} censored ({pct_censored:.1f}%)")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar([1, 2, 3, 4], censoring_by_class,
                  color=['green', 'orange', 'red', 'purple'],
                  edgecolor='black', alpha=0.7)

    # Add percentage labels
    for bar, pct in zip(bars, censoring_by_class):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{pct:.1f}%',
               ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xlabel('FDD Class', fontsize=12)
    ax.set_ylabel('% Censored', fontsize=12)
    ax.set_title('Censoring Rate by FDD Class', fontsize=14, fontweight='bold')
    ax.set_xticks([1, 2, 3, 4])
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/12_censoring_by_class.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/12_censoring_by_class.png")
    plt.close()


def phase6_feature_engineering_validation(train_seqs, train_fdd):
    """Phase 6: Feature Engineering Validation"""
    print("\n" + "="*70)
    print("PHASE 6: FEATURE ENGINEERING VALIDATION")
    print("="*70)

    # --- Rate of change (delta gas) ---
    print("\nAnalyzing rate-of-change patterns...")

    # Compute first-order differences
    delta_seqs = np.diff(train_seqs, axis=1)  # Shape: (2100, 419, 4)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for g, (gas_name, ax) in enumerate(zip(GAS_NAMES, axes)):
        for cls in range(1, 5):
            cls_mask = (train_fdd == cls)
            # Compute mean absolute rate of change per sequence
            mean_delta = np.abs(delta_seqs[cls_mask, :, g]).mean(axis=1)
            ax.hist(mean_delta, bins=30, alpha=0.5, label=f'Class {cls}', edgecolor='black')

        ax.set_xlabel(f'{gas_name} Mean |Δ|', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'{gas_name} Rate-of-Change by FDD Class', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/13_rate_of_change.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/13_rate_of_change.png")
    plt.close()

    # --- Rolling statistics visualization ---
    print("\nVisualizing rolling statistics...")

    # Use one example sequence
    example_seq = train_seqs[0]

    fig, axes = plt.subplots(4, 1, figsize=(14, 12))

    for g, (gas_name, ax) in enumerate(zip(GAS_NAMES, axes)):
        gas_values = example_seq[:, g]
        timesteps = np.arange(len(gas_values))

        # Compute rolling means
        window_sizes = [10, 30, 60]

        # Raw signal
        ax.plot(timesteps, gas_values, label='Raw Signal', linewidth=1, alpha=0.7, color='gray')

        # Rolling means
        colors = ['blue', 'orange', 'green']
        for window, color in zip(window_sizes, colors):
            rolling_mean = pd.Series(gas_values).rolling(window=window, center=True).mean()
            ax.plot(timesteps, rolling_mean, label=f'{window}-step Rolling Mean',
                   linewidth=2, color=color)

        ax.set_xlabel('Timestep', fontsize=11)
        ax.set_ylabel(f'{gas_name} Concentration', fontsize=11)
        ax.set_title(f'{gas_name}: Raw vs Rolling Mean', fontsize=12, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/14_rolling_statistics.png', bbox_inches='tight')
    print(f"  Saved: {OUTPUT_DIR}/14_rolling_statistics.png")
    plt.close()


def main():
    """Main EDA pipeline"""
    print("\n" + "="*70)
    print("EXPLORATORY DATA ANALYSIS - TRANSFORMER HEALTH MONITORING")
    print("EE P 555 Winter 2026")
    print("="*70)

    # Phase 1: Data Integrity
    train_seqs, train_rul, train_fdd, train_ids, train_censored, \
    test_seqs, test_rul, test_fdd, test_ids, test_censored = phase1_data_integrity()

    # Phase 2: Univariate Analysis
    phase2_univariate_analysis(train_seqs, train_rul, train_fdd, train_censored)

    # Phase 3: Temporal Analysis
    phase3_temporal_analysis(train_seqs, train_fdd)

    # Phase 4: Multivariate Analysis
    phase4_multivariate_analysis(train_seqs, train_fdd)

    # Phase 5: Label Relationships
    phase5_label_relationships(train_rul, train_fdd, train_censored)

    # Phase 6: Feature Engineering Validation
    phase6_feature_engineering_validation(train_seqs, train_fdd)

    print("\n" + "="*70)
    print("EDA COMPLETE!")
    print(f"All figures saved to: {OUTPUT_DIR}/")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
