"""
02_preprocessing.py - Data Preprocessing Pipeline
EE P 555 Winter 2026 - Transformer Health Monitoring Project

This script preprocesses the raw time-series data:
1. Robust scaling (median/IQR) per gas feature
2. Compute first-order differences (Δgas)
3. Compute rolling statistics (mean, std) for windows 10, 30, 60
4. Flag censored samples (RUL == 1093)

Outputs: processed_train.npz, processed_test.npz
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_transformer_data, set_seed

# Configuration
set_seed(42)
DATA_DIR = '../data'
OUTPUT_DIR = '../data'  # Save processed data in data directory

# Gas names
GAS_NAMES = ['H₂', 'CO', 'C₂H₄', 'C₂H₂']


def compute_robust_scaler_params(train_seqs):
    """
    Compute median and IQR for each gas feature (robust scaling).

    Parameters:
    -----------
    train_seqs : np.ndarray
        Training sequences, shape (n_train, 420, 4)

    Returns:
    --------
    medians : np.ndarray
        Median for each gas, shape (4,)
    iqrs : np.ndarray
        IQR for each gas, shape (4,)
    """
    # Flatten all sequences across samples and timesteps: (n_train * 420, 4)
    flattened = train_seqs.reshape(-1, 4)

    medians = np.median(flattened, axis=0)
    q25 = np.percentile(flattened, 25, axis=0)
    q75 = np.percentile(flattened, 75, axis=0)
    iqrs = q75 - q25

    print("\nRobust Scaling Parameters:")
    for i, gas in enumerate(GAS_NAMES):
        print(f"  {gas}: median={medians[i]:.6f}, IQR={iqrs[i]:.6f}")

    return medians, iqrs


def apply_robust_scaling(sequences, medians, iqrs):
    """
    Apply robust scaling to sequences.

    scaled = (value - median) / IQR

    Parameters:
    -----------
    sequences : np.ndarray
        Shape (n_samples, 420, 4)
    medians : np.ndarray
        Shape (4,)
    iqrs : np.ndarray
        Shape (4,)

    Returns:
    --------
    scaled_seqs : np.ndarray
        Scaled sequences, same shape as input
    """
    # Broadcast medians and iqrs to match sequence shape
    scaled_seqs = (sequences - medians) / (iqrs + 1e-10)  # Add small epsilon to avoid division by zero
    return scaled_seqs


def compute_delta_features(sequences):
    """
    Compute first-order differences (rate of change).

    Δgas[t] = gas[t] - gas[t-1]

    Parameters:
    -----------
    sequences : np.ndarray
        Shape (n_samples, 420, 4)

    Returns:
    --------
    delta_seqs : np.ndarray
        Shape (n_samples, 419, 4) - one less timestep
    """
    delta_seqs = np.diff(sequences, axis=1)
    print(f"  Computed Δgas features: shape {delta_seqs.shape}")
    return delta_seqs


def compute_rolling_statistics(sequences, windows=[10, 30, 60]):
    """
    Compute rolling mean and std for multiple window sizes.

    Parameters:
    -----------
    sequences : np.ndarray
        Shape (n_samples, 420, 4)
    windows : list
        Window sizes for rolling statistics

    Returns:
    --------
    rolling_features : dict
        Dictionary with keys like 'rolling_mean_10', 'rolling_std_10', etc.
        Each value has shape (n_samples, 420, 4)
    """
    n_samples, n_timesteps, n_features = sequences.shape
    rolling_features = {}

    for window in windows:
        print(f"  Computing rolling statistics for window={window}...")

        # Initialize arrays
        rolling_mean = np.zeros_like(sequences)
        rolling_std = np.zeros_like(sequences)

        # Compute rolling stats for each sample and feature
        for i in range(n_samples):
            for g in range(n_features):
                series = pd.Series(sequences[i, :, g])

                # Rolling mean (center=True for symmetric window)
                rolling_mean[i, :, g] = series.rolling(window=window, center=True, min_periods=1).mean()

                # Rolling std
                rolling_std[i, :, g] = series.rolling(window=window, center=True, min_periods=1).std()

        rolling_features[f'rolling_mean_{window}'] = rolling_mean
        rolling_features[f'rolling_std_{window}'] = rolling_std

    return rolling_features


def preprocess_split(split='train', train_medians=None, train_iqrs=None):
    """
    Preprocess a data split (train or test).

    Parameters:
    -----------
    split : str
        'train' or 'test'
    train_medians : np.ndarray or None
        Median values from training set (for test set scaling)
    train_iqrs : np.ndarray or None
        IQR values from training set (for test set scaling)

    Returns:
    --------
    processed_data : dict
        Dictionary containing all preprocessed features and labels
    scaler_params : dict or None
        Scaler parameters (only returned for train split)
    """
    print(f"\n{'='*70}")
    print(f"PREPROCESSING {split.upper()} SET")
    print(f"{'='*70}")

    # Load raw data
    sequences, rul_labels, fdd_labels, ids, censored_mask = load_transformer_data(
        DATA_DIR, split
    )

    # 1. Robust Scaling
    print("\n1. Applying robust scaling...")
    if split == 'train':
        medians, iqrs = compute_robust_scaler_params(sequences)
        scaler_params = {'medians': medians, 'iqrs': iqrs}
    else:
        medians, iqrs = train_medians, train_iqrs
        scaler_params = None

    scaled_seqs = apply_robust_scaling(sequences, medians, iqrs)
    print(f"  Scaled sequences: shape {scaled_seqs.shape}")

    # 2. Compute Δgas (rate of change)
    print("\n2. Computing first-order differences (Δgas)...")
    delta_seqs = compute_delta_features(scaled_seqs)

    # Pad delta_seqs to match original length (prepend zeros)
    delta_seqs_padded = np.zeros_like(scaled_seqs)
    delta_seqs_padded[:, 1:, :] = delta_seqs
    print(f"  Padded Δgas to match length: shape {delta_seqs_padded.shape}")

    # 3. Compute rolling statistics
    print("\n3. Computing rolling statistics...")
    rolling_features = compute_rolling_statistics(scaled_seqs, windows=[10, 30, 60])

    # 4. Combine all features
    print("\n4. Combining all features...")

    # Stack features along last dimension
    # Original scaled: (n, 420, 4)
    # Delta: (n, 420, 4)
    # Rolling mean (3 windows): (n, 420, 4) x 3
    # Rolling std (3 windows): (n, 420, 4) x 3
    # Total features: 4 + 4 + 12 + 12 = 32

    all_features = [
        scaled_seqs,           # 4 features
        delta_seqs_padded,     # 4 features
    ]

    # Add rolling features
    for window in [10, 30, 60]:
        all_features.append(rolling_features[f'rolling_mean_{window}'])  # 4 features each
        all_features.append(rolling_features[f'rolling_std_{window}'])   # 4 features each

    # Concatenate along feature dimension
    combined_features = np.concatenate(all_features, axis=2)  # (n, 420, 32)

    print(f"  Combined feature shape: {combined_features.shape}")
    print(f"  Feature breakdown:")
    print(f"    - Original (scaled): 4")
    print(f"    - Delta (Δgas): 4")
    print(f"    - Rolling mean (10, 30, 60): 12")
    print(f"    - Rolling std (10, 30, 60): 12")
    print(f"    Total: {combined_features.shape[2]}")

    # 5. Package processed data
    processed_data = {
        # Sequences
        'sequences_raw': sequences,
        'sequences_scaled': scaled_seqs,
        'sequences_delta': delta_seqs_padded,
        'sequences_combined': combined_features,

        # Labels
        'rul_labels': rul_labels,
        'fdd_labels': fdd_labels,

        # Metadata
        'ids': ids,
        'censored_mask': censored_mask,

        # Rolling features (store separately for flexibility)
        **rolling_features
    }

    return processed_data, scaler_params


def save_processed_data(processed_data, filename):
    """Save processed data to .npz file."""
    filepath = os.path.join(OUTPUT_DIR, filename)

    # Convert string IDs to array for npz storage
    processed_data['ids'] = np.array(processed_data['ids'], dtype=object)

    np.savez_compressed(filepath, **processed_data)
    print(f"\n✓ Saved processed data: {filepath}")

    # Print file size
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.2f} MB")


def main():
    """Main preprocessing pipeline"""
    print("\n" + "="*70)
    print("DATA PREPROCESSING PIPELINE - TRANSFORMER HEALTH MONITORING")
    print("EE P 555 Winter 2026")
    print("="*70)

    # Preprocess training set
    train_data, scaler_params = preprocess_split('train')
    save_processed_data(train_data, 'processed_train.npz')

    # Preprocess test set (using training set scaler parameters)
    test_data, _ = preprocess_split('test',
                                    train_medians=scaler_params['medians'],
                                    train_iqrs=scaler_params['iqrs'])
    save_processed_data(test_data, 'processed_test.npz')

    # Save scaler parameters separately
    scaler_path = os.path.join(OUTPUT_DIR, 'scaler_params.npz')
    np.savez(scaler_path, **scaler_params)
    print(f"\n✓ Saved scaler parameters: {scaler_path}")

    print("\n" + "="*70)
    print("PREPROCESSING COMPLETE!")
    print("="*70)
    print("\nOutput files:")
    print(f"  - {OUTPUT_DIR}/processed_train.npz")
    print(f"  - {OUTPUT_DIR}/processed_test.npz")
    print(f"  - {OUTPUT_DIR}/scaler_params.npz")
    print("\nFeature summary:")
    print("  - sequences_raw: Original sequences (420, 4)")
    print("  - sequences_scaled: Robust scaled (420, 4)")
    print("  - sequences_delta: First-order differences (420, 4)")
    print("  - sequences_combined: All features combined (420, 32)")
    print("  - rul_labels, fdd_labels, censored_mask, ids")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
