"""
compute_rf_ece.py - Compute ECE for Random Forest FDD Baseline
EE P 555 Winter 2026 - Transformer Health Monitoring Project

Computes Expected Calibration Error for the Random Forest baseline
to compare with LSTM calibration metrics.
"""

import sys, os
import numpy as np
import pickle

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import set_seed

set_seed(42)

DATA_DIR    = '../data'
RESULTS_DIR = '../results'


def compute_ece(y_true, proba, n_bins=10):
    """
    Expected Calibration Error.
    y_true: true labels (1-indexed: 1, 2, 3, 4)
    proba: (N, C) predicted probabilities
    """
    # Convert to 0-indexed
    y_true_0idx = y_true - 1

    # Confidence = max predicted probability
    confidence = proba.max(axis=1)
    predicted  = proba.argmax(axis=1)
    correct    = (predicted == y_true_0idx).astype(float)

    bins       = np.linspace(0, 1, n_bins + 1)
    ece        = 0.0
    bin_accs   = []
    bin_confs  = []
    bin_counts = []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask   = (confidence > lo) & (confidence <= hi)
        if mask.sum() == 0:
            bin_accs.append(0)
            bin_confs.append((lo+hi)/2)
            bin_counts.append(0)
            continue
        acc  = correct[mask].mean()
        conf = confidence[mask].mean()
        n    = mask.sum()
        ece += (n / len(y_true_0idx)) * abs(acc - conf)
        bin_accs.append(acc)
        bin_confs.append(conf)
        bin_counts.append(int(n))

    return ece, np.array(bin_accs), np.array(bin_confs), np.array(bin_counts)


def main():
    print("\n" + "="*70)
    print("COMPUTING RANDOM FOREST ECE FOR FDD")
    print("="*70)

    # Load test data
    test_data = np.load(f'{DATA_DIR}/processed_test.npz', allow_pickle=True)
    y_test_fdd = test_data['fdd_labels']

    # Load Random Forest model
    model_path = f'{RESULTS_DIR}/baseline_fdd_model.pkl'
    with open(model_path, 'rb') as f:
        rf_model = pickle.load(f)
    print(f"\n✓ Loaded model: {model_path}")

    # Extract summary features (same as 03_baseline_models.py)
    sequences = test_data['sequences_scaled'].astype(np.float32)
    n_samples, n_timesteps, n_gases = sequences.shape
    n_features = n_gases * 5  # 5 stats per gas

    X_test = np.zeros((n_samples, n_features))
    for i in range(n_samples):
        for g in range(n_gases):
            gas_values = sequences[i, :, g]
            mean_val = np.mean(gas_values)
            std_val = np.std(gas_values)
            min_val = np.min(gas_values)
            max_val = np.max(gas_values)
            x = np.arange(len(gas_values))
            slope, _ = np.polyfit(x, gas_values, 1)
            idx = g * 5
            X_test[i, idx:idx+5] = [mean_val, std_val, min_val, max_val, slope]

    print(f"✓ Extracted features: {X_test.shape}")

    # Get predictions and probabilities
    y_test_proba = rf_model.predict_proba(X_test)
    y_test_pred = rf_model.predict(X_test)

    # Compute ECE
    ece, bin_accs, bin_confs, bin_counts = compute_ece(y_test_fdd, y_test_proba, n_bins=10)

    # Print results
    print(f"\n{'='*70}")
    print(f"RANDOM FOREST FDD CALIBRATION")
    print(f"{'='*70}")
    print(f"  Test samples           : {len(y_test_fdd)}")
    print(f"  Accuracy               : {(y_test_pred == y_test_fdd).mean():.4f}")
    print(f"  ECE (10 bins)          : {ece:.4f}")
    print(f"\n  Bin-wise calibration:")
    print(f"  {'Bin':>3} {'Confidence':>12} {'Accuracy':>10} {'Count':>8} {'|Gap|':>8}")
    print(f"  {'-'*60}")
    for i in range(10):
        if bin_counts[i] > 0:
            gap = abs(bin_confs[i] - bin_accs[i])
            print(f"  {i+1:3d} {bin_confs[i]:12.4f} {bin_accs[i]:10.4f} {bin_counts[i]:8d} {gap:8.4f}")
    print(f"{'='*70}")

    # Save result
    import pandas as pd
    result = pd.DataFrame([{
        'model': 'RandomForest',
        'ece': round(float(ece), 4),
        'accuracy': round(float((y_test_pred == y_test_fdd).mean()), 4),
        'n_samples': len(y_test_fdd)
    }])
    out_path = f'{RESULTS_DIR}/baseline_fdd_ece.csv'
    result.to_csv(out_path, index=False)
    print(f"\n✓ Saved: {out_path}\n")

    # Compare to LSTM
    cal_metrics_path = f'{RESULTS_DIR}/calibration_metrics.csv'
    if os.path.exists(cal_metrics_path):
        cal_df = pd.read_csv(cal_metrics_path)
        lstm_ece = cal_df['fdd_ece'].values[0]
        print(f"{'='*70}")
        print(f"COMPARISON")
        print(f"{'='*70}")
        print(f"  LSTM ECE          : {lstm_ece:.4f}")
        print(f"  Random Forest ECE : {ece:.4f}")
        print(f"  Difference        : {abs(ece - lstm_ece):.4f}  ({'LSTM better' if lstm_ece < ece else 'RF better'})")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
