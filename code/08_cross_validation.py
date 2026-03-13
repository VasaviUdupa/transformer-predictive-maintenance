"""
08_cross_validation.py - 5-Fold Cross-Validation for Model Selection
EE P 555 Winter 2026 - Transformer Health Monitoring Project

Per professor feedback (Week 8):
- 5-fold CV on training set for both RUL and FDD tasks
- Reports mean ± std for each fold
- Identifies best hyperparameters

Outputs: results/cv_results.csv, figures/final/cv_boxplots.png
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
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import set_seed, get_device

set_seed(42)
device = get_device()

DATA_DIR    = '../data'
OUTPUT_DIR  = '../figures/final'
RESULTS_DIR = '../results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

EPOCHS     = 50      # per fold — enough to compare architectures fairly
BATCH_SIZE = 64
LR         = 0.001
N_FOLDS    = 5


# ── datasets ─────────────────────────────────────────────────────────────────

class RULDataset(Dataset):
    def __init__(self, X, y_norm, mask):
        self.X    = torch.FloatTensor(X)
        self.y    = torch.FloatTensor(y_norm)
        self.mask = torch.BoolTensor(mask)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i], self.mask[i]


class FDDDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y - 1)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ── models ───────────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, in_size, out_size, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.rnn  = nn.LSTM(in_size, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, out_size)
    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return self.fc(self.drop(h[-1]))


class GRUModel(nn.Module):
    def __init__(self, in_size, out_size, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.rnn  = nn.GRU(in_size, hidden, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, out_size)
    def forward(self, x):
        _, h = self.rnn(x)
        return self.fc(self.drop(h[-1]))


def make_model(arch, in_size, out_size):
    if arch == 'LSTM': return LSTMModel(in_size, out_size).to(device)
    return GRUModel(in_size, out_size).to(device)


# ── training helpers ─────────────────────────────────────────────────────────

def train_fold_rul(arch, train_idx, val_idx, dataset, y_mean, y_std):
    tr_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE,
                           shuffle=True, num_workers=2)
    va_loader = DataLoader(Subset(dataset, val_idx),   batch_size=BATCH_SIZE,
                           shuffle=False, num_workers=2)

    model     = make_model(arch, dataset[0][0].shape[1], 1)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)
    best_loss, best_state = float('inf'), None

    for _ in range(EPOCHS):
        model.train()
        for X, y, mask in tr_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X).squeeze(1), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        vl = 0
        with torch.no_grad():
            for X, y, mask in va_loader:
                X, y = X.to(device), y.to(device)
                vl += criterion(model(X).squeeze(1), y).item()
        vl /= len(va_loader)
        scheduler.step(vl)
        if vl < best_loss:
            best_loss  = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds, trues, masks = [], [], []
    with torch.no_grad():
        for X, y, mask in va_loader:
            preds.append(model(X.to(device)).squeeze(1).cpu().numpy())
            trues.append(y.numpy())
            masks.append(mask.numpy())
    preds = np.concatenate(preds) * y_std + y_mean
    trues = np.concatenate(trues) * y_std + y_mean
    masks = np.concatenate(masks).astype(bool)
    unc   = ~masks
    if unc.sum() == 0: return float('nan')
    return float(np.sqrt(np.mean((preds[unc] - trues[unc])**2)))


def train_fold_fdd(arch, train_idx, val_idx, dataset, class_weights):
    tr_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE,
                           shuffle=True, num_workers=2)
    va_loader = DataLoader(Subset(dataset, val_idx),   batch_size=BATCH_SIZE,
                           shuffle=False, num_workers=2)

    model     = make_model(arch, dataset[0][0].shape[1], 4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)
    best_loss, best_state = float('inf'), None

    for _ in range(EPOCHS):
        model.train()
        for X, y in tr_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        vl = 0
        with torch.no_grad():
            for X, y in va_loader:
                X, y = X.to(device), y.to(device)
                vl += criterion(model(X), y).item()
        vl /= len(va_loader)
        scheduler.step(vl)
        if vl < best_loss:
            best_loss  = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in va_loader:
            preds.append(model(X.to(device)).argmax(dim=1).cpu().numpy())
            trues.append(y.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    return float(f1_score(trues, preds, average='macro'))


# ── plot ─────────────────────────────────────────────────────────────────────

def plot_cv_results(cv_df, save_path):
    archs = cv_df['architecture'].unique().tolist()
    rul_data = [cv_df[cv_df['architecture']==a]['rul_rmse'].tolist() for a in archs]
    fdd_data = [cv_df[cv_df['architecture']==a]['fdd_f1'].tolist()  for a in archs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#2196F3', '#FF9800']

    ax = axes[0]
    bp = ax.boxplot(rul_data, labels=archs, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.axhline(108, color='red', linestyle='--', linewidth=1.5, label='RF baseline (108)')
    ax.set_title('5-Fold CV — RUL RMSE (uncensored)', fontweight='bold')
    ax.set_ylabel('RMSE (cycles)')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    bp = ax.boxplot(fdd_data, labels=archs, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.axhline(0.89, color='red', linestyle='--', linewidth=1.5, label='RF baseline (0.89)')
    ax.set_title('5-Fold CV — FDD Macro F1', fontweight='bold')
    ax.set_ylabel('Macro F1')
    ax.set_ylim(0.5, 1.0); ax.legend(); ax.grid(True, alpha=0.3)

    plt.suptitle('5-Fold Cross-Validation Results', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*70)
    print("5-FOLD CROSS-VALIDATION")
    print("EE P 555 Winter 2026")
    print("="*70)
    print(f"Device: {device}  |  Folds: {N_FOLDS}  |  Epochs/fold: {EPOCHS}")

    train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)

    X_rul  = train_data['sequences_combined'].astype(np.float32)
    y_rul  = train_data['rul_labels'].astype(np.float32)
    mask   = train_data['censored_mask']
    y_mean = float(y_rul.mean()); y_std = float(y_rul.std())
    y_norm = (y_rul - y_mean) / y_std
    rul_ds = RULDataset(X_rul, y_norm, mask)

    X_fdd  = train_data['sequences_scaled'].astype(np.float32)
    y_fdd  = train_data['fdd_labels']
    counts = np.array([(y_fdd==c).sum() for c in range(1,5)], dtype=float)
    cw     = torch.FloatTensor(1.0/counts).to(device)
    cw     = cw / cw.sum() * 4
    fdd_ds = FDDDataset(X_fdd, y_fdd)

    kf   = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    rows = []

    for arch in ['LSTM', 'GRU']:
        print(f"\n{'='*60}")
        print(f"  {arch}")
        print(f"{'='*60}")
        rul_scores, fdd_scores = [], []

        for fold, (tr_idx, va_idx) in enumerate(kf.split(range(len(rul_ds)))):
            print(f"  Fold {fold+1}/{N_FOLDS}  ", end='', flush=True)
            rmse = train_fold_rul(arch, tr_idx, va_idx, rul_ds, y_mean, y_std)
            f1   = train_fold_fdd(arch, tr_idx, va_idx, fdd_ds, cw)
            print(f"RUL RMSE={rmse:.1f}  FDD F1={f1:.3f}")
            rul_scores.append(rmse)
            fdd_scores.append(f1)
            rows.append({'architecture': arch, 'fold': fold+1,
                         'rul_rmse': round(rmse,2), 'fdd_f1': round(f1,4)})

        print(f"\n  {arch} summary:")
        print(f"    RUL RMSE : {np.mean(rul_scores):.1f} ± {np.std(rul_scores):.1f}")
        print(f"    FDD F1   : {np.mean(fdd_scores):.3f} ± {np.std(fdd_scores):.3f}")

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(f'{RESULTS_DIR}/cv_results.csv', index=False)
    print(f"\n✓ Saved: {RESULTS_DIR}/cv_results.csv")

    # Summary table
    summary = cv_df.groupby('architecture').agg(
        rul_mean=('rul_rmse','mean'), rul_std=('rul_rmse','std'),
        fdd_mean=('fdd_f1','mean'),  fdd_std=('fdd_f1','std')
    ).round(3)
    print(f"\n{summary}\n")

    plot_cv_results(cv_df, f'{OUTPUT_DIR}/cv_boxplots.png')

    print("\n" + "="*70)
    print("CROSS-VALIDATION COMPLETE!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
