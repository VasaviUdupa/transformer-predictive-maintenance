"""
04_rul_models.py - LSTM Models for RUL with Uncertainty Quantification
EE P 555 Winter 2026 - Transformer Health Monitoring Project

This script trains three LSTM models for RUL prediction:
1. Standard LSTM with MSE loss (baseline deep learning)
2. Quantile Regression LSTM (prediction intervals) - PRIMARY
3. Censored-Aware LSTM (Tobit loss for censored samples)

All models use the same architecture (2-layer LSTM, 128 units, dropout=0.3)
and are evaluated with stratified metrics (censored vs uncensored).

Outputs: results/rul_*.pth, figures/rul/*.png, metrics CSVs
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    set_seed, get_device,
    CensoredMSELoss, PinballLoss,
    evaluate_regression, print_regression_metrics,
    plot_predictions_vs_actual
)

# Configuration
set_seed(42)
device = get_device()
DATA_DIR = '../data'
OUTPUT_DIR = '../figures/rul'
RESULTS_DIR = '../results'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Training hyperparameters
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3


# ============================================================================
# DATASET CLASS
# ============================================================================

class TransformerDataset(Dataset):
    """PyTorch Dataset for transformer sequences."""

    def __init__(self, sequences, labels, censored_mask=None):
        """
        Parameters:
        -----------
        sequences : np.ndarray
            Shape (n_samples, 420, n_features)
        labels : np.ndarray
            Shape (n_samples,)
        censored_mask : np.ndarray or None
            Boolean mask for censored samples
        """
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.FloatTensor(labels)
        self.censored_mask = torch.BoolTensor(censored_mask) if censored_mask is not None else None

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        if self.censored_mask is not None:
            return self.sequences[idx], self.labels[idx], self.censored_mask[idx]
        return self.sequences[idx], self.labels[idx]


# ============================================================================
# MODEL ARCHITECTURES
# ============================================================================

class LSTM_RUL(nn.Module):
    """Standard LSTM for RUL prediction (single output)."""

    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super(LSTM_RUL, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """
        Parameters:
        -----------
        x : torch.Tensor
            Shape (batch_size, seq_len, input_size)

        Returns:
        --------
        out : torch.Tensor
            Shape (batch_size, 1)
        """
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use last hidden state
        last_hidden = h_n[-1]  # Shape: (batch_size, hidden_size)

        # Dropout + fully connected
        out = self.dropout(last_hidden)
        out = self.fc(out)  # Shape: (batch_size, 1)

        return out.squeeze(1)  # Shape: (batch_size,)


class LSTM_Quantile(nn.Module):
    """LSTM for quantile regression (3 outputs: 10th, 50th, 90th percentile)."""

    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super(LSTM_Quantile, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 3)  # 3 quantiles: 0.1, 0.5, 0.9

    def forward(self, x):
        """
        Returns:
        --------
        out : torch.Tensor
            Shape (batch_size, 3) - [10th, 50th, 90th percentile]
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]
        out = self.dropout(last_hidden)
        out = self.fc(out)  # Shape: (batch_size, 3)
        return out


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, loader, criterion, optimizer, censored_aware=False):
    """Train for one epoch."""
    model.train()
    total_loss = 0

    for batch in loader:
        # Dataset always returns 3 values (sequences, labels, censored_mask)
        sequences, labels, censored_mask = batch
        sequences = sequences.to(device)
        labels = labels.to(device)
        censored_mask = censored_mask.to(device)

        optimizer.zero_grad()
        outputs = model(sequences)

        # Compute loss
        if censored_aware:
            loss = criterion(outputs, labels, censored_mask)
        else:
            loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate_epoch(model, loader, criterion, censored_aware=False):
    """Evaluate for one epoch."""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            # Dataset always returns 3 values (sequences, labels, censored_mask)
            sequences, labels, censored_mask = batch
            sequences = sequences.to(device)
            labels = labels.to(device)
            censored_mask = censored_mask.to(device)

            outputs = model(sequences)

            # Compute loss
            if censored_aware:
                loss = criterion(outputs, labels, censored_mask)
            else:
                loss = criterion(outputs, labels)

            total_loss += loss.item()

    return total_loss / len(loader)


def predict(model, loader, return_quantiles=False):
    """Make predictions on a dataset."""
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in loader:
            # Dataset always returns 3 values
            sequences, _, _ = batch
            sequences = sequences.to(device)
            outputs = model(sequences)
            predictions.append(outputs.cpu().numpy())

    predictions = np.concatenate(predictions, axis=0)
    return predictions


# ============================================================================
# TRAINING STRATEGY 1: STANDARD MSE LOSS
# ============================================================================

def train_standard_lstm(train_loader, test_loader, input_size):
    """Train LSTM with standard MSE loss."""
    print("\n" + "="*70)
    print("STRATEGY 1: STANDARD LSTM (MSE Loss)")
    print("="*70)

    model = LSTM_RUL(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=15)

    print(f"\nModel architecture:")
    print(f"  Input size: {input_size}")
    print(f"  Hidden size: {HIDDEN_SIZE}")
    print(f"  Num layers: {NUM_LAYERS}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\nTraining for {EPOCHS} epochs...")

    train_losses = []
    test_losses = []
    best_test_loss = float('inf')

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        test_loss = evaluate_epoch(model, test_loader, criterion)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        scheduler.step(test_loss)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS}: Train Loss = {train_loss:.2f}, Test Loss = {test_loss:.2f}")

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            torch.save(model.state_dict(), f'{RESULTS_DIR}/rul_standard_lstm.pth')

    print(f"\n✓ Best test loss: {best_test_loss:.2f}")
    print(f"✓ Model saved: {RESULTS_DIR}/rul_standard_lstm.pth")

    # Plot training curves
    plot_training_curves(train_losses, test_losses,
                         f'{OUTPUT_DIR}/rul_standard_training_curves.png',
                         'Standard LSTM')

    return model, train_losses, test_losses


# ============================================================================
# TRAINING STRATEGY 2: QUANTILE REGRESSION (PRIMARY - UNCERTAINTY)
# ============================================================================

def train_quantile_lstm(train_loader, test_loader, input_size):
    """Train LSTM with quantile regression for uncertainty quantification."""
    print("\n" + "="*70)
    print("STRATEGY 2: QUANTILE REGRESSION LSTM (Prediction Intervals)")
    print("="*70)

    model = LSTM_Quantile(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    criterion = PinballLoss(quantiles=[0.1, 0.5, 0.9])
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=15)

    print(f"\nModel outputs: 3 quantiles (10th, 50th, 90th percentile)")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\nTraining for {EPOCHS} epochs...")

    train_losses = []
    test_losses = []
    best_test_loss = float('inf')

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        test_loss = evaluate_epoch(model, test_loader, criterion)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        scheduler.step(test_loss)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS}: Train Loss = {train_loss:.2f}, Test Loss = {test_loss:.2f}")

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            torch.save(model.state_dict(), f'{RESULTS_DIR}/rul_quantile_lstm.pth')

    print(f"\n✓ Best test loss: {best_test_loss:.2f}")
    print(f"✓ Model saved: {RESULTS_DIR}/rul_quantile_lstm.pth")

    # Plot training curves
    plot_training_curves(train_losses, test_losses,
                         f'{OUTPUT_DIR}/rul_quantile_training_curves.png',
                         'Quantile Regression LSTM')

    return model, train_losses, test_losses


# ============================================================================
# TRAINING STRATEGY 3: CENSORED-AWARE LOSS (TOBIT)
# ============================================================================

def train_censored_lstm(train_loader, test_loader, input_size, threshold=1093):
    """Train LSTM with censored-aware (Tobit) loss."""
    print("\n" + "="*70)
    print("STRATEGY 3: CENSORED-AWARE LSTM (Tobit Loss)")
    print("="*70)

    model = LSTM_RUL(input_size, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    criterion = CensoredMSELoss(threshold=threshold)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=15)

    print(f"\nCensoring threshold: 1093 cycles")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\nTraining for {EPOCHS} epochs...")

    train_losses = []
    test_losses = []
    best_test_loss = float('inf')

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, censored_aware=True)
        test_loss = evaluate_epoch(model, test_loader, criterion, censored_aware=True)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        scheduler.step(test_loss)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS}: Train Loss = {train_loss:.2f}, Test Loss = {test_loss:.2f}")

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            torch.save(model.state_dict(), f'{RESULTS_DIR}/rul_censored_lstm.pth')

    print(f"\n✓ Best test loss: {best_test_loss:.2f}")
    print(f"✓ Model saved: {RESULTS_DIR}/rul_censored_lstm.pth")

    # Plot training curves
    plot_training_curves(train_losses, test_losses,
                         f'{OUTPUT_DIR}/rul_censored_training_curves.png',
                         'Censored-Aware LSTM')

    return model, train_losses, test_losses


# ============================================================================
# EVALUATION & VISUALIZATION
# ============================================================================

def plot_training_curves(train_losses, test_losses, save_path, title):
    """Plot training and test loss curves."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(test_losses, label='Test Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(f'{title} - Training Curves', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved training curves: {save_path}")
    plt.close()


def evaluate_all_models(models_dict, test_data):
    """Evaluate all trained models and compare results."""
    print("\n" + "="*70)
    print("FINAL EVALUATION - ALL MODELS")
    print("="*70)

    y_test = test_data['rul_labels']          # original cycle scale
    censored_test = test_data['censored_mask']
    # Retrieve normalisation params if present (may be ndarray scalars)
    y_mean = float(test_data.get('y_mean', 0.0)) if hasattr(test_data, 'get') else 0.0
    y_std  = float(test_data.get('y_std',  1.0)) if hasattr(test_data, 'get') else 1.0

    results = {}

    for model_name, (model, loader) in models_dict.items():
        print(f"\n--- {model_name} ---")

        if 'quantile' in model_name.lower():
            # Quantile regression: get all 3 outputs
            preds = predict(model, loader, return_quantiles=True)
            # Inverse-transform from normalised scale to cycle scale
            y_pred_10 = preds[:, 0] * y_std + y_mean
            y_pred_50 = preds[:, 1] * y_std + y_mean
            y_pred_90 = preds[:, 2] * y_std + y_mean

            # Use median for metrics
            y_pred = y_pred_50

            # Store intervals
            results[model_name] = {
                'predictions': y_pred,
                'lower': y_pred_10,
                'upper': y_pred_90
            }
        else:
            preds = predict(model, loader)
            # Inverse-transform
            y_pred = preds * y_std + y_mean

            results[model_name] = {
                'predictions': y_pred
            }

        # Evaluate stratified metrics
        metrics_overall = evaluate_regression(y_test, y_pred, name=f"{model_name} - Overall")
        metrics_uncensored = evaluate_regression(
            y_test[~censored_test], y_pred[~censored_test],
            name=f"{model_name} - Uncensored"
        )
        metrics_censored = evaluate_regression(
            y_test[censored_test], y_pred[censored_test],
            name=f"{model_name} - Censored"
        )

        print_regression_metrics([metrics_overall, metrics_uncensored, metrics_censored])

        # Save metrics
        metrics_df = pd.DataFrame([metrics_overall, metrics_uncensored, metrics_censored])
        csv_name = model_name.lower().replace(' ', '_').replace('-', '_')
        metrics_df.to_csv(f'{RESULTS_DIR}/{csv_name}_metrics.csv', index=False)

        # Plot predictions
        if 'quantile' in model_name.lower():
            plot_predictions_vs_actual(
                y_test, y_pred,
                y_lower=y_pred_10, y_upper=y_pred_90,
                censored_mask=censored_test,
                save_path=f'{OUTPUT_DIR}/{csv_name}_predictions.png'
            )
        else:
            plot_predictions_vs_actual(
                y_test, y_pred,
                censored_mask=censored_test,
                save_path=f'{OUTPUT_DIR}/{csv_name}_predictions.png'
            )

    return results


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main RUL training pipeline."""
    print("\n" + "="*70)
    print("RUL PREDICTION WITH LSTM - TRANSFORMER HEALTH MONITORING")
    print("EE P 555 Winter 2026")
    print("="*70)
    print(f"\nDevice: {device}")

    # Load preprocessed data
    print("\n" + "="*70)
    print("LOADING DATA")
    print("="*70)

    train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)
    test_data = np.load(f'{DATA_DIR}/processed_test.npz', allow_pickle=True)

    # Use combined features (32-dim: scaled + delta + rolling stats)
    X_train = train_data['sequences_combined']
    y_train = train_data['rul_labels']
    censored_train = train_data['censored_mask']

    X_test = test_data['sequences_combined']
    y_test = test_data['rul_labels']
    censored_test = test_data['censored_mask']

    print(f"\nTrain: X={X_train.shape}, y={y_train.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")
    print(f"Input features: {X_train.shape[2]}")

    input_size = X_train.shape[2]

    # Normalize RUL labels (z-score) so loss is O(1) not O(700^2)
    y_mean = float(y_train.mean())
    y_std  = float(y_train.std())
    y_train_norm = (y_train - y_mean) / y_std
    y_test_norm  = (y_test  - y_mean) / y_std
    # Normalised censoring threshold for CensoredMSELoss
    threshold_norm = (1093.0 - y_mean) / y_std
    print(f"\nRUL normalisation: mean={y_mean:.1f}, std={y_std:.1f}")
    print(f"Normalised censoring threshold: {threshold_norm:.4f}")

    # Create datasets (trained on normalised labels)
    train_dataset = TransformerDataset(X_train, y_train_norm, censored_train)
    test_dataset  = TransformerDataset(X_test,  y_test_norm,  censored_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Pass normalisation params so CensoredMSELoss uses right threshold
    # and evaluation can inverse-transform
    norm_params = {'y_mean': y_mean, 'y_std': y_std, 'threshold_norm': threshold_norm}

    # Train Strategy 1: Standard MSE
    model_standard, _, _ = train_standard_lstm(train_loader, test_loader, input_size)

    # Train Strategy 2: Quantile Regression (PRIMARY)
    model_quantile, _, _ = train_quantile_lstm(train_loader, test_loader, input_size)

    # Train Strategy 3: Censored-Aware (use normalised threshold)
    model_censored, _, _ = train_censored_lstm(train_loader, test_loader, input_size,
                                                threshold=threshold_norm)

    # Final evaluation — inverse-transform predictions back to cycle scale
    # Store normalisation in test_data for evaluate_all_models
    test_data_dict = dict(test_data)
    test_data_dict['rul_labels'] = y_test          # original scale
    test_data_dict['rul_labels_norm'] = y_test_norm
    test_data_dict['y_mean'] = np.array(y_mean)
    test_data_dict['y_std']  = np.array(y_std)

    models_dict = {
        'Standard LSTM': (model_standard, test_loader),
        'Quantile LSTM': (model_quantile, test_loader),
        'Censored LSTM': (model_censored, test_loader)
    }

    results = evaluate_all_models(models_dict, test_data_dict)

    print("\n" + "="*70)
    print("RUL LSTM TRAINING COMPLETE!")
    print("="*70)
    print(f"\nModels saved: {RESULTS_DIR}/rul_*.pth")
    print(f"Figures: {OUTPUT_DIR}/rul_*.png")
    print(f"Metrics: {RESULTS_DIR}/*_metrics.csv")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
