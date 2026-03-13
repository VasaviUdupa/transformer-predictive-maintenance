"""
07_uncertainty_calibration.py - Uncertainty & Calibration Analysis
EE P 555 Winter 2026 - Transformer Health Monitoring Project

Per professor feedback (Week 7):
1. Quantile regression coverage verification (should be ~80% for 10th-90th CI)
2. MC Dropout uncertainty for RUL
3. FDD reliability diagrams + ECE (Expected Calibration Error)

Outputs: figures/calibration/*.png, results/calibration_metrics.csv
"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import set_seed, get_device

set_seed(42)
device = get_device()

DATA_DIR    = '../data'
OUTPUT_DIR  = '../figures/calibration'
RESULTS_DIR = '../results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── replicate model definitions from 04_rul_models.py ──────────────────────

class TransformerDataset(Dataset):
    def __init__(self, sequences, labels, censored_mask):
        self.sequences    = torch.FloatTensor(sequences)
        self.labels       = torch.FloatTensor(labels)
        self.censored_mask = torch.BoolTensor(censored_mask)
    def __len__(self): return len(self.sequences)
    def __getitem__(self, i):
        return self.sequences[i], self.labels[i], self.censored_mask[i]


class LSTM_Quantile(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 3)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.dropout(h[-1]))


class LSTM_RUL(nn.Module):
    """Standard single-output LSTM (used for MC Dropout)."""
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.dropout(h[-1])).squeeze(1)


# ── FDD model (for calibration) ────────────────────────────────────────────
class LSTM_FDD(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2,
                 dropout=0.3, num_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.dropout(h[-1]))


class FDDDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y - 1)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ============================================================================
# 1. QUANTILE COVERAGE VERIFICATION
# ============================================================================

def check_quantile_coverage(model, loader, y_true, censored_mask, y_mean, y_std):
    """
    For each prediction interval level, compute empirical coverage.
    The quantile model outputs [q10, q50, q90].
    80% CI = (q10, q90) should contain ~80% of true values.
    """
    model.eval()
    all_preds = []
    with torch.no_grad():
        for X, y, mask in loader:
            out = model(X.to(device)).cpu().numpy()
            all_preds.append(out)
    preds_norm = np.concatenate(all_preds)  # (N, 3) — normalised scale

    # Inverse transform
    q10 = preds_norm[:, 0] * y_std + y_mean
    q50 = preds_norm[:, 1] * y_std + y_mean
    q90 = preds_norm[:, 2] * y_std + y_mean
    y   = y_true

    # Coverage on uncensored only (censored have y=1093, not meaningful)
    unc = ~censored_mask

    # 80% CI: [q10, q90]
    in_80 = ((y[unc] >= q10[unc]) & (y[unc] <= q90[unc])).mean()
    # Median error
    median_err = np.abs(y[unc] - q50[unc]).mean()
    # Mean interval width
    width = (q90[unc] - q10[unc]).mean()

    print(f"\n{'='*60}")
    print(f"QUANTILE COVERAGE (uncensored test samples, n={unc.sum()})")
    print(f"{'='*60}")
    print(f"  Target 80% CI coverage : {in_80*100:.1f}%  (target ≥ 80%)")
    print(f"  Mean interval width    : {width:.1f} cycles")
    print(f"  Median absolute error  : {median_err:.1f} cycles")

    # Coverage at multiple levels (check monotonicity)
    print(f"\n  Quantile calibration check:")
    for q_lo, q_hi, level in [(q10, q90, 0.80)]:
        cov = ((y[unc] >= q_lo[unc]) & (y[unc] <= q_hi[unc])).mean()
        print(f"    [{int(q_lo.mean())} – {int(q_hi.mean())}] level={level:.0%}  empirical={cov:.1%}")

    return q10, q50, q90, in_80, width


def plot_prediction_intervals(y_true, q10, q50, q90, censored_mask, save_path):
    """Plot RUL predictions with 80% CI error bars."""
    unc = ~censored_mask
    y_u   = y_true[unc]
    q10_u = q10[unc]
    q50_u = q50[unc]
    q90_u = q90[unc]

    # Sort by true RUL for a cleaner plot
    order = np.argsort(y_u)
    n_show = min(200, len(order))
    idx = order[::max(1, len(order)//n_show)]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(range(len(idx)), q10_u[idx], q90_u[idx],
                    alpha=0.3, color='steelblue', label='80% CI')
    ax.plot(q50_u[idx], color='steelblue', linewidth=1.5, label='Median (q50)')
    ax.scatter(range(len(idx)), y_u[idx], s=10, color='red', alpha=0.6,
               label='True RUL', zorder=5)
    ax.set_xlabel('Sample (sorted by true RUL)', fontsize=11)
    ax.set_ylabel('RUL (cycles)', fontsize=11)
    ax.set_title('Quantile LSTM — RUL Prediction Intervals (80% CI)', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ============================================================================
# 2. MC DROPOUT UNCERTAINTY
# ============================================================================

def mc_dropout_predict(model, loader, n_passes=50):
    """
    Run inference with dropout ACTIVE (train mode for dropout only).
    Returns mean and std across passes.
    """
    # Enable dropout at inference
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    all_pass_preds = []
    with torch.no_grad():
        for _ in range(n_passes):
            pass_preds = []
            for X, y, mask in loader:
                out = model(X.to(device)).cpu().numpy()
                pass_preds.append(out)
            all_pass_preds.append(np.concatenate(pass_preds))

    all_pass_preds = np.stack(all_pass_preds)  # (n_passes, N)
    mean_pred = all_pass_preds.mean(axis=0)
    std_pred  = all_pass_preds.std(axis=0)
    return mean_pred, std_pred


def plot_mc_dropout(y_true, mean_pred, std_pred, censored_mask,
                    y_mean, y_std, save_path):
    """Plot MC Dropout mean ± 1σ vs true RUL."""
    unc = ~censored_mask
    y_u    = y_true[unc]
    mu     = mean_pred[unc] * y_std + y_mean
    sigma  = std_pred[unc]  * y_std          # std in cycle scale

    order  = np.argsort(y_u)
    n_show = min(200, len(order))
    idx    = order[::max(1, len(order)//n_show)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: sorted predictions with ±1σ
    ax = axes[0]
    ax.fill_between(range(len(idx)), mu[idx]-sigma[idx], mu[idx]+sigma[idx],
                    alpha=0.3, color='orange', label='±1σ (MC Dropout)')
    ax.plot(mu[idx], color='darkorange', linewidth=1.5, label='MC mean')
    ax.scatter(range(len(idx)), y_u[idx], s=10, color='blue', alpha=0.6,
               label='True RUL', zorder=5)
    ax.set_xlabel('Sample (sorted by true RUL)', fontsize=11)
    ax.set_ylabel('RUL (cycles)', fontsize=11)
    ax.set_title('MC Dropout — RUL with Uncertainty', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: uncertainty vs prediction error
    ax = axes[1]
    error = np.abs(mu - y_u)
    ax.scatter(sigma, error, alpha=0.3, s=15, color='steelblue')
    ax.set_xlabel('MC Dropout σ (cycles)', fontsize=11)
    ax.set_ylabel('|Prediction Error| (cycles)', fontsize=11)
    ax.set_title('Uncertainty vs Error Calibration', fontsize=12, fontweight='bold')
    # Trend line
    z = np.polyfit(sigma, error, 1)
    xs = np.linspace(sigma.min(), sigma.max(), 100)
    ax.plot(xs, np.polyval(z, xs), 'r--', linewidth=1.5, label='Trend')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    corr = np.corrcoef(sigma, error)[0, 1]
    print(f"\n  MC Dropout: σ–error correlation = {corr:.3f}  "
          f"(positive = uncertainty is meaningful)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
    return corr


# ============================================================================
# 3. FDD CALIBRATION (Reliability Diagram + ECE)
# ============================================================================

def compute_ece(y_true_0idx, proba, n_bins=10):
    """
    Expected Calibration Error.
    y_true_0idx: 0-indexed true labels
    proba: (N, C) predicted probabilities
    """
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
            bin_accs.append(0); bin_confs.append((lo+hi)/2); bin_counts.append(0)
            continue
        acc  = correct[mask].mean()
        conf = confidence[mask].mean()
        n    = mask.sum()
        ece += (n / len(y_true_0idx)) * abs(acc - conf)
        bin_accs.append(acc)
        bin_confs.append(conf)
        bin_counts.append(n)

    return ece, np.array(bin_accs), np.array(bin_confs), np.array(bin_counts)


def fdd_predict_proba(model, loader):
    model.eval()
    all_proba, all_true = [], []
    with torch.no_grad():
        for X, y in loader:
            logits = model(X.to(device))
            proba  = torch.softmax(logits, dim=1).cpu().numpy()
            all_proba.append(proba)
            all_true.append(y.numpy())
    return np.concatenate(all_proba), np.concatenate(all_true)


def plot_reliability_diagram(bin_accs, bin_confs, bin_counts, ece, save_path, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Reliability diagram
    ax = axes[0]
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    valid = bin_counts > 0
    ax.bar(bin_confs[valid], bin_accs[valid], width=0.08,
           alpha=0.7, color='steelblue', label='Model')
    ax.set_xlabel('Confidence', fontsize=11)
    ax.set_ylabel('Accuracy', fontsize=11)
    ax.set_title(f'Reliability Diagram\nECE = {ece:.4f}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # Confidence histogram
    ax = axes[1]
    ax.bar(bin_confs[valid], bin_counts[valid], width=0.08,
           alpha=0.7, color='coral')
    ax.set_xlabel('Confidence', fontsize=11)
    ax.set_ylabel('Sample count', fontsize=11)
    ax.set_title('Confidence Distribution', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*70)
    print("UNCERTAINTY & CALIBRATION ANALYSIS")
    print("EE P 555 Winter 2026")
    print("="*70)
    print(f"Device: {device}")

    # ── Load data ──────────────────────────────────────────────────────────
    train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)
    test_data  = np.load(f'{DATA_DIR}/processed_test.npz',  allow_pickle=True)

    X_test_rul = test_data['sequences_combined'].astype(np.float32)
    y_test_rul = test_data['rul_labels'].astype(np.float32)
    mask_test  = test_data['censored_mask']

    y_mean = float(train_data['rul_labels'].mean())
    y_std  = float(train_data['rul_labels'].std())
    y_test_norm = (y_test_rul - y_mean) / y_std

    X_test_fdd = test_data['sequences_scaled'].astype(np.float32)
    y_test_fdd = test_data['fdd_labels']

    rul_dataset = TransformerDataset(X_test_rul, y_test_norm, mask_test)
    rul_loader  = DataLoader(rul_dataset, batch_size=64, shuffle=False, num_workers=2)

    fdd_dataset = FDDDataset(X_test_fdd, y_test_fdd)
    fdd_loader  = DataLoader(fdd_dataset, batch_size=64, shuffle=False, num_workers=2)

    input_rul = X_test_rul.shape[2]
    input_fdd = X_test_fdd.shape[2]

    metrics = {}

    # ──────────────────────────────────────────────────────────────────────
    # 1. QUANTILE COVERAGE
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("1. QUANTILE REGRESSION COVERAGE")
    print("="*70)

    q_model = LSTM_Quantile(input_rul).to(device)
    q_model.load_state_dict(torch.load(f'{RESULTS_DIR}/rul_quantile_lstm.pth',
                                        map_location=device))

    q10, q50, q90, coverage_80, width = check_quantile_coverage(
        q_model, rul_loader, y_test_rul, mask_test, y_mean, y_std)

    plot_prediction_intervals(y_test_rul, q10, q50, q90, mask_test,
                               f'{OUTPUT_DIR}/quantile_intervals.png')

    metrics['quantile_80pct_coverage'] = round(float(coverage_80), 4)
    metrics['quantile_mean_ci_width']  = round(float(width), 2)

    # ──────────────────────────────────────────────────────────────────────
    # 2. MC DROPOUT
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("2. MC DROPOUT UNCERTAINTY (50 forward passes)")
    print("="*70)

    mc_model = LSTM_RUL(input_rul).to(device)
    mc_model.load_state_dict(torch.load(f'{RESULTS_DIR}/rul_standard_lstm.pth',
                                         map_location=device))

    print("  Running 50 stochastic forward passes...")
    mean_pred, std_pred = mc_dropout_predict(mc_model, rul_loader, n_passes=50)

    # RMSE using MC mean
    unc = ~mask_test
    mu_cycles = mean_pred * y_std + y_mean
    rmse_mc   = np.sqrt(np.mean((mu_cycles[unc] - y_test_rul[unc])**2))
    print(f"\n  MC Dropout RMSE (uncensored): {rmse_mc:.2f} cycles")
    print(f"  Mean uncertainty (σ):         {(std_pred[unc]*y_std).mean():.2f} cycles")

    corr = plot_mc_dropout(y_test_rul, mean_pred, std_pred, mask_test,
                            y_mean, y_std,
                            f'{OUTPUT_DIR}/mc_dropout_uncertainty.png')

    metrics['mc_dropout_rmse_uncensored'] = round(float(rmse_mc), 2)
    metrics['mc_dropout_sigma_mean']      = round(float((std_pred[unc]*y_std).mean()), 2)
    metrics['mc_dropout_sigma_error_corr']= round(float(corr), 3)

    # ──────────────────────────────────────────────────────────────────────
    # 3. FDD CALIBRATION (ECE + Reliability Diagram)
    # ──────────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("3. FDD CALIBRATION (ECE + Reliability Diagram)")
    print("="*70)

    fdd_model = LSTM_FDD(input_fdd).to(device)
    fdd_model.load_state_dict(torch.load(f'{RESULTS_DIR}/fdd_weighted.pth',
                                          map_location=device))

    proba, y_true_0idx = fdd_predict_proba(fdd_model, fdd_loader)

    ece, bin_accs, bin_confs, bin_counts = compute_ece(y_true_0idx, proba)
    print(f"\n  ECE (Expected Calibration Error): {ece:.4f}  (target < 0.10)")
    print(f"  Overall accuracy: {(proba.argmax(axis=1) == y_true_0idx).mean():.4f}")

    plot_reliability_diagram(bin_accs, bin_confs, bin_counts, ece,
                              f'{OUTPUT_DIR}/fdd_reliability_diagram.png',
                              'FDD Weighted LSTM — Calibration')

    metrics['fdd_ece'] = round(float(ece), 4)

    # ── Save calibration metrics ──────────────────────────────────────────
    cal_df = pd.DataFrame([metrics])
    cal_df.to_csv(f'{RESULTS_DIR}/calibration_metrics.csv', index=False)
    print(f"\n✓ Saved: {RESULTS_DIR}/calibration_metrics.csv")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("CALIBRATION SUMMARY")
    print("="*70)
    print(f"  80% CI empirical coverage : {coverage_80*100:.1f}%  (target ≥ 80%)")
    print(f"  Mean CI width             : {width:.1f} cycles")
    print(f"  MC Dropout RMSE           : {rmse_mc:.2f} cycles")
    print(f"  σ–error correlation       : {corr:.3f}")
    print(f"  FDD ECE                   : {ece:.4f}  (target < 0.10)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
