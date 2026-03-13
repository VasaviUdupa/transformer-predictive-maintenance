"""
Utility functions for Transformer Health Monitoring Project
EE P 555 Winter 2026
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
import torch.nn as nn
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report, f1_score,
    precision_recall_fscore_support, roc_auc_score
)

# Set random seeds for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)

# Configure plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

def load_transformer_data(data_dir='data', split='train'):
    """
    Load transformer sequence data and labels.

    Parameters:
    -----------
    data_dir : str
        Path to data directory
    split : str
        'train' or 'test'

    Returns:
    --------
    sequences : np.ndarray
        Shape (n_samples, 420, 4) - gas concentration sequences
    rul_labels : np.ndarray
        Shape (n_samples,) - RUL values
    fdd_labels : np.ndarray
        Shape (n_samples,) - FDD class labels (1-4)
    ids : list
        List of transformer IDs (filenames)
    censored_mask : np.ndarray
        Boolean array indicating censored samples (RUL == 1093)
    """
    # Load label files
    rul_df = pd.read_csv(f'{data_dir}/labels_rul_{split}.csv')
    fdd_df = pd.read_csv(f'{data_dir}/labels_fdd_{split}.csv')

    # Verify alignment
    assert (rul_df['id'] == fdd_df['id']).all(), "RUL and FDD labels not aligned!"

    ids = rul_df['id'].tolist()
    rul_labels = rul_df['predicted'].values
    fdd_labels = fdd_df['category'].values

    # Load sequences
    sequences = []
    data_subdir = f'{data_dir}/data_{split}'

    for file_id in ids:
        filepath = os.path.join(data_subdir, file_id)
        seq = pd.read_csv(filepath).values  # Shape: (420, 4)
        sequences.append(seq)

    sequences = np.array(sequences)  # Shape: (n_samples, 420, 4)

    # Identify censored samples (RUL capped at 1093)
    censored_mask = (rul_labels == 1093)

    print(f"\n{'='*60}")
    print(f"Loaded {split.upper()} data:")
    print(f"  Sequences: {sequences.shape}")
    print(f"  RUL range: {rul_labels.min()} - {rul_labels.max()}")
    print(f"  Censored samples: {censored_mask.sum()} ({100*censored_mask.mean():.1f}%)")
    print(f"  FDD class distribution:")
    for cls in range(1, 5):
        count = (fdd_labels == cls).sum()
        print(f"    Class {cls}: {count} ({100*count/len(fdd_labels):.1f}%)")
    print(f"{'='*60}\n")

    return sequences, rul_labels, fdd_labels, ids, censored_mask


# ============================================================================
# CUSTOM LOSS FUNCTIONS
# ============================================================================

class CensoredMSELoss(nn.Module):
    """
    Tobit-style censored MSE loss for RUL prediction.

    For uncensored samples: standard squared error
    For censored samples: only penalize if prediction < threshold
    """
    def __init__(self, threshold=1093):
        super().__init__()
        self.threshold = threshold

    def forward(self, predictions, targets, censored_mask):
        """
        Parameters:
        -----------
        predictions : torch.Tensor
            Predicted RUL values
        targets : torch.Tensor
            True RUL values (1093 for censored)
        censored_mask : torch.Tensor
            Boolean mask indicating censored samples
        """
        # Uncensored: standard squared error
        uncensored_loss = ((predictions - targets) ** 2) * (~censored_mask)

        # Censored: only penalize predictions below threshold
        censored_penalty = torch.clamp(self.threshold - predictions, min=0) ** 2
        censored_loss = censored_penalty * censored_mask

        return (uncensored_loss + censored_loss).mean()


class PinballLoss(nn.Module):
    """
    Pinball loss for quantile regression.

    Used to train models that predict specific quantiles (e.g., 10th, 50th, 90th percentile)
    """
    def __init__(self, quantiles=[0.1, 0.5, 0.9]):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, predictions, targets):
        """
        Parameters:
        -----------
        predictions : torch.Tensor
            Shape (batch_size, n_quantiles)
        targets : torch.Tensor
            Shape (batch_size,)
        """
        targets = targets.unsqueeze(1)  # (batch_size, 1)
        errors = targets - predictions  # (batch_size, n_quantiles)

        loss = 0
        for i, q in enumerate(self.quantiles):
            loss_q = torch.max(q * errors[:, i], (q - 1) * errors[:, i])
            loss += loss_q.mean()

        return loss / len(self.quantiles)


class FocalLoss(nn.Module):
    """
    Focal loss for addressing class imbalance.

    Focuses learning on hard-to-classify examples by down-weighting easy examples.
    """
    def __init__(self, alpha=None, gamma=2.0):
        """
        Parameters:
        -----------
        alpha : list or None
            Class weights (if None, use uniform)
        gamma : float
            Focusing parameter (higher = more focus on hard examples)
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        """
        Parameters:
        -----------
        inputs : torch.Tensor
            Logits (before softmax), shape (batch_size, n_classes)
        targets : torch.Tensor
            True class labels, shape (batch_size,)
        """
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = ((1 - p_t) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        return focal_loss.mean()


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def evaluate_regression(y_true, y_pred, censored_mask=None, name="Overall"):
    """
    Compute regression metrics (RMSE, MAE, R²).

    Parameters:
    -----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
    censored_mask : np.ndarray or None
        Boolean mask for censored samples
    name : str
        Name for the metric set (for printing)

    Returns:
    --------
    metrics : dict
        Dictionary of computed metrics
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    metrics = {
        'name': name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'n_samples': len(y_true)
    }

    return metrics


def evaluate_classification(y_true, y_pred, y_proba=None):
    """
    Compute classification metrics (accuracy, precision, recall, F1, macro F1).

    Parameters:
    -----------
    y_true : np.ndarray
        True class labels
    y_pred : np.ndarray
        Predicted class labels
    y_proba : np.ndarray or None
        Predicted probabilities (for ROC-AUC)

    Returns:
    --------
    metrics : dict
        Dictionary of computed metrics
    """
    # Overall metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[1, 2, 3, 4]
    )
    macro_f1 = f1_score(y_true, y_pred, average='macro')

    metrics = {
        'macro_f1': macro_f1,
        'per_class_precision': precision,
        'per_class_recall': recall,
        'per_class_f1': f1,
        'per_class_support': support
    }

    # ROC-AUC (if probabilities provided)
    if y_proba is not None:
        try:
            auc = roc_auc_score(y_true, y_proba, multi_class='ovr', labels=[1, 2, 3, 4])
            metrics['roc_auc'] = auc
        except:
            metrics['roc_auc'] = None

    return metrics


def print_regression_metrics(metrics_list):
    """Pretty print regression metrics."""
    print("\n" + "="*70)
    print("REGRESSION METRICS (RUL Prediction)")
    print("="*70)
    print(f"{'Subset':<20} {'N':>8} {'RMSE':>12} {'MAE':>12} {'R²':>12}")
    print("-"*70)
    for m in metrics_list:
        print(f"{m['name']:<20} {m['n_samples']:>8} {m['rmse']:>12.2f} "
              f"{m['mae']:>12.2f} {m['r2']:>12.4f}")
    print("="*70 + "\n")


def print_classification_metrics(metrics):
    """Pretty print classification metrics."""
    print("\n" + "="*70)
    print("CLASSIFICATION METRICS (FDD)")
    print("="*70)
    print(f"Macro F1-Score: {metrics['macro_f1']:.4f}")
    if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
        print(f"ROC-AUC:        {metrics['roc_auc']:.4f}")
    print("\nPer-Class Metrics:")
    print(f"{'Class':<10} {'Precision':>12} {'Recall':>12} {'F1':>12} {'Support':>12}")
    print("-"*70)
    for i in range(4):
        print(f"{i+1:<10} {metrics['per_class_precision'][i]:>12.4f} "
              f"{metrics['per_class_recall'][i]:>12.4f} "
              f"{metrics['per_class_f1'][i]:>12.4f} "
              f"{metrics['per_class_support'][i]:>12}")
    print("="*70 + "\n")


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4])

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[1, 2, 3, 4], yticklabels=[1, 2, 3, 4])
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.title('Confusion Matrix - Fault Detection & Diagnosis')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix: {save_path}")
    plt.close()


def plot_predictions_vs_actual(y_true, y_pred, y_lower=None, y_upper=None,
                                censored_mask=None, save_path=None):
    """
    Plot predicted vs actual RUL with optional uncertainty intervals.

    Parameters:
    -----------
    y_true : np.ndarray
        True RUL values
    y_pred : np.ndarray
        Predicted RUL values
    y_lower : np.ndarray or None
        Lower bound of prediction interval
    y_upper : np.ndarray or None
        Upper bound of prediction interval
    censored_mask : np.ndarray or None
        Boolean mask for censored samples
    save_path : str or None
        Path to save figure
    """
    plt.figure(figsize=(10, 8))

    if censored_mask is not None:
        # Plot uncensored and censored separately
        uncensored = ~censored_mask
        plt.scatter(y_true[uncensored], y_pred[uncensored],
                   alpha=0.5, s=30, label='Uncensored', color='blue')
        plt.scatter(y_true[censored_mask], y_pred[censored_mask],
                   alpha=0.5, s=30, label='Censored (RUL=1093)',
                   color='red', marker='^')
    else:
        plt.scatter(y_true, y_pred, alpha=0.5, s=30)

    # Plot error bars if uncertainty provided
    if y_lower is not None and y_upper is not None:
        # Sample a subset for clarity
        n_samples = min(100, len(y_true))
        indices = np.random.choice(len(y_true), n_samples, replace=False)
        plt.errorbar(y_true[indices], y_pred[indices],
                    yerr=[y_pred[indices] - y_lower[indices],
                          y_upper[indices] - y_pred[indices]],
                    fmt='none', alpha=0.3, color='gray', label='80% CI')

    # Diagonal line (perfect prediction)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val],
            'k--', linewidth=2, label='Perfect Prediction')

    plt.xlabel('True RUL (cycles)', fontsize=12)
    plt.ylabel('Predicted RUL (cycles)', fontsize=12)
    plt.title('RUL Prediction: Actual vs Predicted', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved prediction plot: {save_path}")
    plt.close()


def save_metrics_to_csv(metrics_dict, save_path):
    """Save metrics dictionary to CSV file."""
    df = pd.DataFrame([metrics_dict])
    df.to_csv(save_path, index=False)
    print(f"Saved metrics: {save_path}")


# ============================================================================
# PYTORCH UTILITIES
# ============================================================================

def get_device():
    """Get PyTorch device (GPU if available, else CPU)."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True


# ============================================================================
# MAIN (for testing)
# ============================================================================

if __name__ == "__main__":
    print("Testing utility functions...")

    # Test data loading
    sequences, rul_labels, fdd_labels, ids, censored_mask = load_transformer_data(
        data_dir='data', split='train'
    )

    print("\nUtility functions loaded successfully!")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Device: {get_device()}")
