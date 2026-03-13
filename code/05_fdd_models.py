"""
05_fdd_models.py - LSTM Models for Fault Detection & Diagnosis (FDD)
EE P 555 Winter 2026 - Transformer Health Monitoring Project

Trains three LSTM classification strategies:
1. Weighted CrossEntropy LSTM  - inverse-frequency class weights
2. Focal Loss LSTM             - reuses FocalLoss from utils.py
3. Balanced Sampler LSTM       - WeightedRandomSampler for balanced batches

All models: 2-layer LSTM, 128 hidden units, dropout=0.3
Labels are 1-indexed (1-4); internally shifted to 0-indexed for CrossEntropy.

Outputs: results/fdd_*.pth, results/fdd_*_metrics.csv, figures/fdd/*.png
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    set_seed, get_device,
    FocalLoss,
    evaluate_classification, print_classification_metrics,
    plot_confusion_matrix
)

# Configuration
set_seed(42)
device = get_device()
DATA_DIR = '../data'
OUTPUT_DIR = '../figures/fdd'
RESULTS_DIR = '../results'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
NUM_CLASSES = 4


# ============================================================================
# DATASET
# ============================================================================

class FDDDataset(Dataset):
    """Dataset for FDD classification. Labels are stored 0-indexed internally."""

    def __init__(self, sequences, labels):
        self.sequences = torch.FloatTensor(sequences)
        # Convert 1-indexed labels (1-4) to 0-indexed (0-3)
        self.labels = torch.LongTensor(labels - 1)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


# ============================================================================
# MODEL
# ============================================================================

class LSTM_FDD(nn.Module):
    """2-layer LSTM classifier for 4-class FDD."""

    def __init__(self, input_size, hidden_size=128, num_layers=2,
                 dropout=0.3, num_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        out = self.dropout(h_n[-1])
        return self.fc(out)  # (batch, num_classes) logits


# ============================================================================
# TRAINING HELPERS
# ============================================================================

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    for seqs, labels in loader:
        seqs, labels = seqs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(seqs)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for seqs, labels in loader:
            seqs, labels = seqs.to(device), labels.to(device)
            logits = model(seqs)
            total_loss += criterion(logits, labels).item()
    return total_loss / len(loader)


def predict(model, loader):
    model.eval()
    all_preds, all_proba = [], []
    with torch.no_grad():
        for seqs, _ in loader:
            seqs = seqs.to(device)
            logits = model(seqs)
            proba = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_proba.append(proba)
    return np.concatenate(all_preds) + 1, np.concatenate(all_proba, axis=0)


def plot_training_curves(train_losses, val_losses, save_path, title):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(f'{title} - Training Curves', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def run_training(model_name, model, train_loader, test_loader, criterion,
                 save_stem, y_test_1idx):
    """Generic training loop. Returns (y_pred, y_proba, metrics)."""
    print(f"\n{'='*70}")
    print(f"{model_name}")
    print(f"{'='*70}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=7)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_macro_f1 = 0.0

    for epoch in range(EPOCHS):
        tl = train_epoch(model, train_loader, criterion, optimizer)
        vl = evaluate_epoch(model, test_loader, criterion)
        train_losses.append(tl)
        val_losses.append(vl)
        scheduler.step(vl)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS}: Train={tl:.4f}  Val={vl:.4f}")

        if vl < best_val_loss:
            best_val_loss = vl
            torch.save(model.state_dict(), f'{RESULTS_DIR}/{save_stem}.pth')

    print(f"\n✓ Best val loss: {best_val_loss:.4f}")
    print(f"✓ Model saved: {RESULTS_DIR}/{save_stem}.pth")

    # Load best model and evaluate
    model.load_state_dict(torch.load(f'{RESULTS_DIR}/{save_stem}.pth'))
    y_pred, y_proba = predict(model, test_loader)

    metrics = evaluate_classification(y_test_1idx, y_pred, y_proba)
    print_classification_metrics(metrics)

    # Save metrics CSV
    rows = []
    for i in range(NUM_CLASSES):
        rows.append({
            'class': i + 1,
            'precision': metrics['per_class_precision'][i],
            'recall': metrics['per_class_recall'][i],
            'f1': metrics['per_class_f1'][i],
            'support': metrics['per_class_support'][i],
        })
    rows.append({'class': 'macro', 'f1': metrics['macro_f1'],
                 'precision': '', 'recall': '', 'support': ''})
    pd.DataFrame(rows).to_csv(f'{RESULTS_DIR}/{save_stem}_metrics.csv', index=False)
    print(f"✓ Metrics saved: {RESULTS_DIR}/{save_stem}_metrics.csv")

    # Plot training curves
    plot_training_curves(train_losses, val_losses,
                         f'{OUTPUT_DIR}/{save_stem}_training_curves.png',
                         model_name)

    # Confusion matrix
    plot_confusion_matrix(y_test_1idx, y_pred,
                          save_path=f'{OUTPUT_DIR}/{save_stem}_confusion.png')

    return y_pred, y_proba, metrics


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*70)
    print("FDD CLASSIFICATION WITH LSTM - TRANSFORMER HEALTH MONITORING")
    print("EE P 555 Winter 2026")
    print("="*70)
    print(f"\nDevice: {device}")

    # Load data
    print("\nLoading data...")
    train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)
    test_data  = np.load(f'{DATA_DIR}/processed_test.npz',  allow_pickle=True)

    X_train = train_data['sequences_scaled']
    y_train = train_data['fdd_labels']
    X_test  = test_data['sequences_scaled']
    y_test  = test_data['fdd_labels']

    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Test:  X={X_test.shape},  y={y_test.shape}")
    print(f"Class distribution (train): { {c: (y_train==c).sum() for c in range(1,5)} }")

    input_size = X_train.shape[2]

    # Class weights (inverse frequency, 1-indexed → 0-indexed)
    class_counts = np.array([(y_train == c).sum() for c in range(1, NUM_CLASSES + 1)],
                             dtype=float)
    class_weights = torch.FloatTensor(1.0 / class_counts).to(device)
    class_weights = class_weights / class_weights.sum() * NUM_CLASSES  # normalise

    # ---- Strategy 1: Weighted CrossEntropy ----
    train_ds1 = FDDDataset(X_train, y_train)
    test_ds   = FDDDataset(X_test,  y_test)
    train_loader1 = DataLoader(train_ds1, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    test_loader   = DataLoader(test_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model1 = LSTM_FDD(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, NUM_CLASSES).to(device)
    crit1  = nn.CrossEntropyLoss(weight=class_weights)
    run_training("STRATEGY 1: Weighted CrossEntropy LSTM",
                 model1, train_loader1, test_loader, crit1,
                 'fdd_weighted', y_test)

    # ---- Strategy 2: Focal Loss ----
    model2 = LSTM_FDD(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, NUM_CLASSES).to(device)
    alpha  = (class_weights / class_weights.sum()).to(device)
    crit2  = FocalLoss(alpha=alpha, gamma=2.0)
    run_training("STRATEGY 2: Focal Loss LSTM",
                 model2, train_loader1, test_loader, crit2,
                 'fdd_focal', y_test)

    # ---- Strategy 3: Balanced Sampler ----
    sample_weights = np.array([1.0 / class_counts[y - 1] for y in y_train])
    sampler = WeightedRandomSampler(
        torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )
    train_loader3 = DataLoader(train_ds1, batch_size=BATCH_SIZE,
                               sampler=sampler, num_workers=2)

    model3 = LSTM_FDD(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, NUM_CLASSES).to(device)
    crit3  = nn.CrossEntropyLoss()
    run_training("STRATEGY 3: Balanced Sampler LSTM",
                 model3, train_loader3, test_loader, crit3,
                 'fdd_balanced', y_test)

    print("\n" + "="*70)
    print("FDD LSTM TRAINING COMPLETE!")
    print(f"Models:  {RESULTS_DIR}/fdd_*.pth")
    print(f"Metrics: {RESULTS_DIR}/fdd_*_metrics.csv")
    print(f"Figures: {OUTPUT_DIR}/")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
