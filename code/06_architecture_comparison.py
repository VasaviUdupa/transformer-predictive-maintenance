"""
06_architecture_comparison.py - LSTM vs GRU vs 1D-CNN
EE P 555 Winter 2026 - Transformer Health Monitoring Project

Trains all three architectures on both RUL and FDD tasks (50 epochs each),
records RMSE / Macro-F1, training time, and parameter count.

Outputs:
  results/architecture_comparison.csv
  figures/comparison/architecture_comparison.png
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
from sklearn.metrics import f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import set_seed, get_device

set_seed(42)
device = get_device()

DATA_DIR    = '../data'
OUTPUT_DIR  = '../figures/comparison'
RESULTS_DIR = '../results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

EPOCHS      = 50
BATCH_SIZE  = 64
LR          = 0.001
HIDDEN      = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3
NUM_CLASSES = 4


# ============================================================================
# DATASETS
# ============================================================================

class RULDataset(Dataset):
    def __init__(self, X, y, mask):
        self.X    = torch.FloatTensor(X)
        self.y    = torch.FloatTensor(y)
        self.mask = torch.BoolTensor(mask)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i], self.mask[i]


class FDDDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y - 1)   # 1-indexed → 0-indexed
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ============================================================================
# ARCHITECTURES
# ============================================================================

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden=HIDDEN, layers=NUM_LAYERS,
                 dropout=DROPOUT, output_size=1):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, output_size)

    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return self.fc(self.drop(h[-1]))


class GRUModel(nn.Module):
    def __init__(self, input_size, hidden=HIDDEN, layers=NUM_LAYERS,
                 dropout=DROPOUT, output_size=1):
        super().__init__()
        self.rnn = nn.GRU(input_size, hidden, layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, output_size)

    def forward(self, x):
        _, h = self.rnn(x)
        return self.fc(self.drop(h[-1]))


class CNN1DModel(nn.Module):
    def __init__(self, input_size, hidden=HIDDEN, dropout=DROPOUT, output_size=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_size, hidden, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(hidden, output_size)

    def forward(self, x):
        # x: (B, T, C) → conv expects (B, C, T)
        out = self.conv(x.permute(0, 2, 1))   # (B, hidden, T)
        out = out.mean(dim=2)                  # global average pool → (B, hidden)
        return self.fc(self.drop(out))


def make_model(arch, input_size, output_size):
    if arch == 'LSTM':
        return LSTMModel(input_size, output_size=output_size).to(device)
    elif arch == 'GRU':
        return GRUModel(input_size, output_size=output_size).to(device)
    else:
        return CNN1DModel(input_size, output_size=output_size).to(device)


# ============================================================================
# TRAINING LOOPS
# ============================================================================

def train_rul(arch, train_loader, test_loader, input_size, y_mean, y_std):
    model     = make_model(arch, input_size, output_size=1)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)

    best_loss = float('inf')
    t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        for X, y, mask in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(X).squeeze(1)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y, mask in test_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X).squeeze(1)
                val_loss += criterion(pred, y).item()
        val_loss /= len(test_loader)
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0

    # Evaluate best model
    model.load_state_dict(best_state)
    model.eval()
    preds, trues, masks = [], [], []
    with torch.no_grad():
        for X, y, mask in test_loader:
            p = model(X.to(device)).squeeze(1).cpu().numpy()
            preds.append(p * y_std + y_mean)   # inverse-transform
            trues.append(y.numpy() * y_std + y_mean)
            masks.append(mask.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    masks = np.concatenate(masks).astype(bool)

    uncensored = ~masks
    rmse = np.sqrt(np.mean((preds[uncensored] - trues[uncensored]) ** 2))
    n_params = sum(p.numel() for p in model.parameters())
    return rmse, elapsed, n_params


def train_fdd(arch, train_loader, test_loader, input_size, class_weights):
    model     = make_model(arch, input_size, output_size=NUM_CLASSES)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)

    best_loss  = float('inf')
    best_state = None
    t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                val_loss += criterion(model(X), y).item()
        val_loss /= len(test_loader)
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss  = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0

    model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in test_loader:
            p = model(X.to(device)).argmax(dim=1).cpu().numpy()
            preds.append(p)
            trues.append(y.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    macro_f1 = f1_score(trues, preds, average='macro')
    n_params  = sum(p.numel() for p in model.parameters())
    return macro_f1, elapsed, n_params


# ============================================================================
# PLOTTING
# ============================================================================

def plot_comparison(df, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    archs  = df['architecture'].tolist()
    colors = ['#2196F3', '#FF9800', '#4CAF50']

    # RUL RMSE
    ax = axes[0]
    bars = ax.bar(archs, df['rul_rmse_uncensored'], color=colors, alpha=0.85)
    ax.axhline(108, color='red', linestyle='--', linewidth=1.5, label='RF baseline (108)')
    ax.set_title('RUL — Uncensored RMSE', fontweight='bold')
    ax.set_ylabel('RMSE (cycles)')
    ax.legend()
    for b, v in zip(bars, df['rul_rmse_uncensored']):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1, f'{v:.1f}',
                ha='center', va='bottom', fontsize=10)

    # FDD Macro F1
    ax = axes[1]
    bars = ax.bar(archs, df['fdd_macro_f1'], color=colors, alpha=0.85)
    ax.axhline(0.89, color='red', linestyle='--', linewidth=1.5, label='RF baseline (0.89)')
    ax.set_title('FDD — Macro F1', fontweight='bold')
    ax.set_ylabel('Macro F1')
    ax.set_ylim(0, 1.05)
    ax.legend()
    for b, v in zip(bars, df['fdd_macro_f1']):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005, f'{v:.3f}',
                ha='center', va='bottom', fontsize=10)

    # Training time
    ax = axes[2]
    rul_times = df['rul_train_sec'].values
    fdd_times = df['fdd_train_sec'].values
    x = range(len(archs))
    w = 0.35
    ax.bar([i - w/2 for i in x], rul_times, w, label='RUL', color='#2196F3', alpha=0.85)
    ax.bar([i + w/2 for i in x], fdd_times, w, label='FDD', color='#FF5722', alpha=0.85)
    ax.set_xticks(list(x)); ax.set_xticklabels(archs)
    ax.set_title('Training Time (50 epochs)', fontweight='bold')
    ax.set_ylabel('Seconds')
    ax.legend()

    plt.suptitle('Architecture Comparison: LSTM vs GRU vs 1D-CNN',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*70)
    print("ARCHITECTURE COMPARISON: LSTM vs GRU vs 1D-CNN")
    print("EE P 555 Winter 2026")
    print("="*70)
    print(f"Device: {device}  |  Epochs: {EPOCHS}")

    # ---- Load data ----
    train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)
    test_data  = np.load(f'{DATA_DIR}/processed_test.npz',  allow_pickle=True)

    X_train_rul = train_data['sequences_combined'].astype(np.float32)
    X_test_rul  = test_data['sequences_combined'].astype(np.float32)
    y_train_rul = train_data['rul_labels'].astype(np.float32)
    y_test_rul  = test_data['rul_labels'].astype(np.float32)
    mask_train  = train_data['censored_mask']
    mask_test   = test_data['censored_mask']

    y_mean = float(y_train_rul.mean())
    y_std  = float(y_train_rul.std())
    y_train_norm = (y_train_rul - y_mean) / y_std
    y_test_norm  = (y_test_rul  - y_mean) / y_std

    X_train_fdd = train_data['sequences_scaled'].astype(np.float32)
    X_test_fdd  = test_data['sequences_scaled'].astype(np.float32)
    y_train_fdd = train_data['fdd_labels']
    y_test_fdd  = test_data['fdd_labels']

    # Class weights for FDD
    counts = np.array([(y_train_fdd == c).sum() for c in range(1, 5)], dtype=float)
    cw = torch.FloatTensor(1.0 / counts).to(device)
    cw = cw / cw.sum() * NUM_CLASSES

    # DataLoaders
    rul_train_loader = DataLoader(RULDataset(X_train_rul, y_train_norm, mask_train),
                                  batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    rul_test_loader  = DataLoader(RULDataset(X_test_rul,  y_test_norm,  mask_test),
                                  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    fdd_train_loader = DataLoader(FDDDataset(X_train_fdd, y_train_fdd),
                                  batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    fdd_test_loader  = DataLoader(FDDDataset(X_test_fdd,  y_test_fdd),
                                  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    input_rul = X_train_rul.shape[2]
    input_fdd = X_train_fdd.shape[2]

    rows = []
    for arch in ['LSTM', 'GRU', '1D-CNN']:
        print(f"\n{'='*60}")
        print(f"  {arch}")
        print(f"{'='*60}")

        print(f"  Training RUL ({EPOCHS} epochs)...")
        rul_rmse, rul_time, rul_params = train_rul(
            arch, rul_train_loader, rul_test_loader, input_rul, y_mean, y_std)
        print(f"    RMSE (uncensored) = {rul_rmse:.2f}   time = {rul_time:.1f}s   params = {rul_params:,}")

        print(f"  Training FDD ({EPOCHS} epochs)...")
        fdd_f1, fdd_time, fdd_params = train_fdd(
            arch, fdd_train_loader, fdd_test_loader, input_fdd, cw)
        print(f"    Macro F1 = {fdd_f1:.4f}   time = {fdd_time:.1f}s   params = {fdd_params:,}")

        rows.append({
            'architecture':          arch,
            'rul_rmse_uncensored':   round(rul_rmse, 2),
            'rul_params':            rul_params,
            'rul_train_sec':         round(rul_time, 1),
            'fdd_macro_f1':          round(fdd_f1, 4),
            'fdd_params':            fdd_params,
            'fdd_train_sec':         round(fdd_time, 1),
        })

    df = pd.DataFrame(rows)
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    print(df.to_string(index=False))

    csv_path = f'{RESULTS_DIR}/architecture_comparison.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    plot_comparison(df, f'{OUTPUT_DIR}/architecture_comparison.png')

    print("\n" + "="*70)
    print("ARCHITECTURE COMPARISON COMPLETE!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
