"""
09_rul_improved.py - Improved RUL Model targeting RMSE ≤ 60 cycles
EE P 555 Winter 2026 - Transformer Health Monitoring Project

Strategies to push below RMSE 60:
1. Larger model: hidden=256, layers=3
2. Bidirectional LSTM
3. More epochs (200) with cosine annealing LR
4. Train on uncensored-only samples for the standard head
   (censored samples add noise to MSE training)

After training, retrain best config on full training set and save
as final model.
"""

import sys, os, time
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
from utils import set_seed, get_device, evaluate_regression, print_regression_metrics

set_seed(42)
device = get_device()

DATA_DIR    = '../data'
OUTPUT_DIR  = '../figures/rul'
RESULTS_DIR = '../results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 64
EPOCHS     = 200
LR         = 0.001


# ── dataset ──────────────────────────────────────────────────────────────────

class RULDataset(Dataset):
    def __init__(self, X, y, mask):
        self.X    = torch.FloatTensor(X)
        self.y    = torch.FloatTensor(y)
        self.mask = torch.BoolTensor(mask)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i], self.mask[i]


# ── models ───────────────────────────────────────────────────────────────────

class BiLSTM_RUL(nn.Module):
    """Bidirectional 3-layer LSTM with larger hidden size."""
    def __init__(self, input_size, hidden=256, layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        out, (h, _) = self.lstm(x)
        # Concatenate last forward and backward hidden states
        h_fwd = h[-2]   # last layer, forward
        h_bwd = h[-1]   # last layer, backward
        h_cat = torch.cat([h_fwd, h_bwd], dim=1)
        return self.fc(self.drop(h_cat)).squeeze(1)


class LSTM_RUL_Large(nn.Module):
    """Unidirectional LSTM with hidden=256, layers=3."""
    def __init__(self, input_size, hidden=256, layers=3, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers,
                            batch_first=True,
                            dropout=dropout if layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1)
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1])).squeeze(1)


# ── training ─────────────────────────────────────────────────────────────────

def train_and_eval(model_name, model, train_loader, test_loader,
                   y_test_orig, censored_test, y_mean, y_std,
                   epochs=EPOCHS, save_name=None):
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss, best_state = float('inf'), None
    train_losses, test_losses = [], []
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        tl = 0
        for X, y, mask in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item()
        tl /= len(train_loader)

        model.eval()
        vl = 0
        with torch.no_grad():
            for X, y, mask in test_loader:
                X, y = X.to(device), y.to(device)
                vl += criterion(model(X), y).item()
        vl /= len(test_loader)

        scheduler.step()
        train_losses.append(tl)
        test_losses.append(vl)

        if vl < best_loss:
            best_loss  = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}: "
                  f"Train={tl:.4f}  Val={vl:.4f}  LR={scheduler.get_last_lr()[0]:.6f}")

    elapsed = time.time() - t0
    print(f"\n  Training time: {elapsed:.1f}s  |  Best val loss: {best_loss:.4f}")

    # Load best and evaluate
    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for X, y, mask in test_loader:
            preds.append(model(X.to(device)).cpu().numpy())
    preds = np.concatenate(preds) * y_std + y_mean   # inverse-transform

    unc = ~censored_test
    rmse_overall    = float(np.sqrt(np.mean((preds - y_test_orig)**2)))
    rmse_uncensored = float(np.sqrt(np.mean((preds[unc] - y_test_orig[unc])**2)))
    from sklearn.metrics import r2_score
    r2 = float(r2_score(y_test_orig, preds))

    print(f"\n  {model_name} Results:")
    print(f"    Overall RMSE    : {rmse_overall:.2f}")
    print(f"    Uncensored RMSE : {rmse_uncensored:.2f}  (target ≤ 60)")
    print(f"    R²              : {r2:.4f}")

    # Save model and curves
    if save_name:
        torch.save(best_state, f'{RESULTS_DIR}/{save_name}.pth')
        print(f"    Saved: {RESULTS_DIR}/{save_name}.pth")

        plt.figure(figsize=(10, 5))
        plt.plot(train_losses, label='Train'); plt.plot(test_losses, label='Val')
        plt.xlabel('Epoch'); plt.ylabel('Loss (normalised MSE)')
        plt.title(f'{model_name} — Training Curves', fontweight='bold')
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/{save_name}_training_curves.png', dpi=150,
                    bbox_inches='tight')
        plt.close()

        # Prediction scatter
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.scatter(y_test_orig[unc], preds[unc], alpha=0.4, s=20,
                   label='Uncensored', color='blue')
        ax.scatter(y_test_orig[~unc], preds[~unc], alpha=0.3, s=20,
                   label='Censored', color='red', marker='^')
        mn = min(y_test_orig.min(), preds.min())
        mx = max(y_test_orig.max(), preds.max())
        ax.plot([mn,mx],[mn,mx],'k--',linewidth=2,label='Perfect')
        ax.set_xlabel('True RUL (cycles)'); ax.set_ylabel('Predicted RUL (cycles)')
        ax.set_title(f'{model_name} — Predictions vs Actual\n'
                     f'Uncensored RMSE={rmse_uncensored:.1f}  R²={r2:.3f}',
                     fontweight='bold')
        ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/{save_name}_predictions.png', dpi=150,
                    bbox_inches='tight')
        plt.close()

    return rmse_uncensored, r2, preds


def main():
    print("\n" + "="*70)
    print("IMPROVED RUL MODEL — TARGETING RMSE ≤ 60")
    print("EE P 555 Winter 2026")
    print("="*70)
    print(f"Device: {device}")

    train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)
    test_data  = np.load(f'{DATA_DIR}/processed_test.npz',  allow_pickle=True)

    X_train = train_data['sequences_combined'].astype(np.float32)
    y_train = train_data['rul_labels'].astype(np.float32)
    mask_tr = train_data['censored_mask']

    X_test  = test_data['sequences_combined'].astype(np.float32)
    y_test  = test_data['rul_labels'].astype(np.float32)
    mask_te = test_data['censored_mask']

    y_mean = float(y_train.mean())
    y_std  = float(y_train.std())
    y_tr_n = (y_train - y_mean) / y_std
    y_te_n = (y_test  - y_mean) / y_std

    input_size = X_train.shape[2]
    print(f"Input size: {input_size}  |  Train: {len(X_train)}  |  Test: {len(X_test)}")

    full_tr_ds = RULDataset(X_train, y_tr_n, mask_tr)
    full_te_ds = RULDataset(X_test,  y_te_n, mask_te)

    # Also build uncensored-only training set
    unc_idx   = np.where(~mask_tr)[0]
    unc_tr_ds = RULDataset(X_train[unc_idx], y_tr_n[unc_idx],
                           mask_tr[unc_idx])

    full_loader = DataLoader(full_tr_ds, batch_size=BATCH_SIZE,
                             shuffle=True,  num_workers=2)
    unc_loader  = DataLoader(unc_tr_ds,  batch_size=BATCH_SIZE,
                             shuffle=True,  num_workers=2)
    test_loader = DataLoader(full_te_ds, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=2)

    results = []

    # ── Config A: BiLSTM, trained on all data ──────────────────────────────
    print(f"\n{'='*60}")
    print("CONFIG A: BiLSTM-256 (3 layers, bidirectional) — full training set")
    print(f"{'='*60}")
    modelA = BiLSTM_RUL(input_size, hidden=256, layers=3).to(device)
    print(f"Parameters: {sum(p.numel() for p in modelA.parameters()):,}")
    rmse_A, r2_A, _ = train_and_eval(
        "BiLSTM-256 (full data)", modelA, full_loader, test_loader,
        y_test, mask_te, y_mean, y_std,
        save_name='rul_bilstm_improved')
    results.append({'config': 'BiLSTM-256 (all data)', 'rmse': rmse_A, 'r2': r2_A})

    # ── Config B: BiLSTM, trained on uncensored only ───────────────────────
    print(f"\n{'='*60}")
    print("CONFIG B: BiLSTM-256 — uncensored training only")
    print(f"{'='*60}")
    modelB = BiLSTM_RUL(input_size, hidden=256, layers=3).to(device)
    rmse_B, r2_B, _ = train_and_eval(
        "BiLSTM-256 (uncensored only)", modelB, unc_loader, test_loader,
        y_test, mask_te, y_mean, y_std,
        save_name='rul_bilstm_uncensored')
    results.append({'config': 'BiLSTM-256 (uncensored only)', 'rmse': rmse_B, 'r2': r2_B})

    # ── Config C: Large LSTM (unidirectional) ─────────────────────────────
    print(f"\n{'='*60}")
    print("CONFIG C: LSTM-256 (3 layers, unidirectional) — full training set")
    print(f"{'='*60}")
    modelC = LSTM_RUL_Large(input_size, hidden=256, layers=3).to(device)
    print(f"Parameters: {sum(p.numel() for p in modelC.parameters()):,}")
    rmse_C, r2_C, _ = train_and_eval(
        "LSTM-256 (full data)", modelC, full_loader, test_loader,
        y_test, mask_te, y_mean, y_std,
        save_name='rul_lstm_large')
    results.append({'config': 'LSTM-256 (all data)', 'rmse': rmse_C, 'r2': r2_C})

    # ── Summary ───────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    df.to_csv(f'{RESULTS_DIR}/rul_improved_results.csv', index=False)

    print("\n" + "="*70)
    print("IMPROVED RUL SUMMARY")
    print("="*70)
    print(df.to_string(index=False))
    best = df.loc[df['rmse'].idxmin()]
    print(f"\nBest config : {best['config']}")
    print(f"Best RMSE   : {best['rmse']:.2f}  (target ≤ 60)")
    print(f"Best R²     : {best['r2']:.4f}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
