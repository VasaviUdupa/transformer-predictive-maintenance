"""
03_baseline_models.py - Random Forest Baseline Models
EE P 555 Winter 2026 - Transformer Health Monitoring Project

This script trains Random Forest baselines for both RUL and FDD tasks.
These non-temporal models serve as performance floor to quantify the
value added by deep learning sequence models.

Approach:
- Extract summary statistics per sequence (mean, std, min, max, slope × 4 gases = 20 features)
- Train RF for RUL (standard MSE)
- Train RF for FDD (class-weighted to handle imbalance)
- Evaluate with stratified metrics (censored vs uncensored for RUL)

Outputs: results/baseline_metrics.csv, figures/baseline/*.png
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from pathlib import Path
import pickle

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    set_seed, evaluate_regression, evaluate_classification,
    print_regression_metrics, print_classification_metrics,
    plot_confusion_matrix, plot_predictions_vs_actual,
    save_metrics_to_csv
)

# Configuration
set_seed(42)
DATA_DIR = '../data'
OUTPUT_DIR = '../figures/baseline'
RESULTS_DIR = '../results'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Gas names
GAS_NAMES = ['H₂', 'CO', 'C₂H₄', 'C₂H₂']


def load_preprocessed_data(split='train'):
    """Load preprocessed data from .npz file."""
    filepath = os.path.join(DATA_DIR, f'processed_{split}.npz')
    data = np.load(filepath, allow_pickle=True)

    print(f"\nLoaded preprocessed {split} data:")
    print(f"  Shape: {data['sequences_scaled'].shape}")

    return data


def extract_summary_features(sequences):
    """
    Extract summary statistics per sequence for non-temporal baseline.

    For each gas, compute: mean, std, min, max, slope
    Total features: 4 gases × 5 stats = 20 features

    Parameters:
    -----------
    sequences : np.ndarray
        Shape (n_samples, 420, 4) - scaled sequences

    Returns:
    --------
    features : np.ndarray
        Shape (n_samples, 20) - summary features
    """
    n_samples, n_timesteps, n_gases = sequences.shape
    n_features = n_gases * 5  # 5 stats per gas

    features = np.zeros((n_samples, n_features))

    for i in range(n_samples):
        for g in range(n_gases):
            gas_values = sequences[i, :, g]

            # Compute statistics
            mean_val = np.mean(gas_values)
            std_val = np.std(gas_values)
            min_val = np.min(gas_values)
            max_val = np.max(gas_values)

            # Slope via linear fit
            x = np.arange(len(gas_values))
            slope, _ = np.polyfit(x, gas_values, 1)

            # Store in feature vector
            idx = g * 5
            features[i, idx:idx+5] = [mean_val, std_val, min_val, max_val, slope]

    return features


def train_rul_baseline(X_train, y_train, censored_train, X_test, y_test, censored_test):
    """
    Train Random Forest for RUL regression.

    Parameters:
    -----------
    X_train, X_test : np.ndarray
        Summary features
    y_train, y_test : np.ndarray
        RUL labels
    censored_train, censored_test : np.ndarray
        Boolean masks for censored samples

    Returns:
    --------
    model : RandomForestRegressor
        Trained model
    metrics : dict
        Performance metrics
    """
    print("\n" + "="*70)
    print("TRAINING RUL BASELINE (Random Forest Regressor)")
    print("="*70)

    # Hyperparameter tuning with GridSearchCV
    print("\nPerforming hyperparameter tuning...")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='neg_mean_squared_error',
                              verbose=1, n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV MSE: {-grid_search.best_score_:.2f}")

    # Train predictions
    y_train_pred = best_model.predict(X_train)

    # Test predictions
    y_test_pred = best_model.predict(X_test)

    # Evaluate overall
    train_metrics_overall = evaluate_regression(y_train, y_train_pred, name="Train Overall")
    test_metrics_overall = evaluate_regression(y_test, y_test_pred, name="Test Overall")

    # Evaluate stratified by censored/uncensored
    train_metrics_uncensored = evaluate_regression(
        y_train[~censored_train], y_train_pred[~censored_train], name="Train Uncensored"
    )
    train_metrics_censored = evaluate_regression(
        y_train[censored_train], y_train_pred[censored_train], name="Train Censored"
    )

    test_metrics_uncensored = evaluate_regression(
        y_test[~censored_test], y_test_pred[~censored_test], name="Test Uncensored"
    )
    test_metrics_censored = evaluate_regression(
        y_test[censored_test], y_test_pred[censored_test], name="Test Censored"
    )

    # Print all metrics
    all_metrics = [
        train_metrics_overall, test_metrics_overall,
        train_metrics_uncensored, test_metrics_uncensored,
        train_metrics_censored, test_metrics_censored
    ]
    print_regression_metrics(all_metrics)

    # Plot predictions vs actual
    plot_predictions_vs_actual(
        y_test, y_test_pred,
        censored_mask=censored_test,
        save_path=f'{OUTPUT_DIR}/rul_baseline_predictions.png'
    )

    # Feature importance
    plot_feature_importance(best_model, f'{OUTPUT_DIR}/rul_baseline_feature_importance.png')

    # Save metrics to CSV
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(f'{RESULTS_DIR}/baseline_rul_metrics.csv', index=False)
    print(f"\n✓ Saved metrics: {RESULTS_DIR}/baseline_rul_metrics.csv")

    # Save model
    model_path = f'{RESULTS_DIR}/baseline_rul_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"✓ Saved model: {model_path}")

    return best_model, all_metrics


def train_fdd_baseline(X_train, y_train, X_test, y_test):
    """
    Train Random Forest for FDD classification (class-weighted).

    Parameters:
    -----------
    X_train, X_test : np.ndarray
        Summary features
    y_train, y_test : np.ndarray
        FDD class labels (1-4)

    Returns:
    --------
    model : RandomForestClassifier
        Trained model
    metrics : dict
        Performance metrics
    """
    print("\n" + "="*70)
    print("TRAINING FDD BASELINE (Random Forest Classifier)")
    print("="*70)

    # Hyperparameter tuning with GridSearchCV
    print("\nPerforming hyperparameter tuning...")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'  # Handle class imbalance
    )

    grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='f1_macro',
                              verbose=1, n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV F1-macro: {grid_search.best_score_:.4f}")

    # Train predictions
    y_train_pred = best_model.predict(X_train)
    y_train_proba = best_model.predict_proba(X_train)

    # Test predictions
    y_test_pred = best_model.predict(X_test)
    y_test_proba = best_model.predict_proba(X_test)

    # Evaluate
    train_metrics = evaluate_classification(y_train, y_train_pred, y_train_proba)
    test_metrics = evaluate_classification(y_test, y_test_pred, y_test_proba)

    print("\n--- TRAIN SET ---")
    print_classification_metrics(train_metrics)

    print("\n--- TEST SET ---")
    print_classification_metrics(test_metrics)

    # Plot confusion matrices
    plot_confusion_matrix(y_train, y_train_pred,
                         save_path=f'{OUTPUT_DIR}/fdd_baseline_confusion_train.png')
    plot_confusion_matrix(y_test, y_test_pred,
                         save_path=f'{OUTPUT_DIR}/fdd_baseline_confusion_test.png')

    # Feature importance
    plot_feature_importance(best_model, f'{OUTPUT_DIR}/fdd_baseline_feature_importance.png')

    # Save metrics to CSV
    metrics_summary = {
        'split': ['train', 'test'],
        'macro_f1': [train_metrics['macro_f1'], test_metrics['macro_f1']],
        'roc_auc': [train_metrics.get('roc_auc', None), test_metrics.get('roc_auc', None)]
    }
    metrics_df = pd.DataFrame(metrics_summary)
    metrics_df.to_csv(f'{RESULTS_DIR}/baseline_fdd_metrics.csv', index=False)
    print(f"\n✓ Saved metrics: {RESULTS_DIR}/baseline_fdd_metrics.csv")

    # Save model
    model_path = f'{RESULTS_DIR}/baseline_fdd_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"✓ Saved model: {model_path}")

    return best_model, train_metrics, test_metrics


def plot_feature_importance(model, save_path):
    """Plot feature importance from Random Forest."""
    importances = model.feature_importances_

    # Create feature names
    feature_names = []
    stats = ['mean', 'std', 'min', 'max', 'slope']
    for gas in GAS_NAMES:
        for stat in stats:
            feature_names.append(f'{gas}_{stat}')

    # Sort by importance
    indices = np.argsort(importances)[::-1]

    # Plot top 15 features
    top_n = 15
    plt.figure(figsize=(10, 6))
    plt.barh(range(top_n), importances[indices[:top_n]], color='steelblue', edgecolor='black')
    plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved feature importance: {save_path}")
    plt.close()


def main():
    """Main baseline pipeline"""
    print("\n" + "="*70)
    print("BASELINE MODELS (Random Forest) - TRANSFORMER HEALTH MONITORING")
    print("EE P 555 Winter 2026")
    print("="*70)

    # Load preprocessed data
    print("\n" + "="*70)
    print("LOADING DATA")
    print("="*70)

    train_data = load_preprocessed_data('train')
    test_data = load_preprocessed_data('test')

    # Extract summary features
    print("\n" + "="*70)
    print("EXTRACTING SUMMARY FEATURES")
    print("="*70)

    print("\nExtracting summary statistics from sequences...")
    print("  Features: mean, std, min, max, slope × 4 gases = 20 features")

    X_train = extract_summary_features(train_data['sequences_scaled'])
    X_test = extract_summary_features(test_data['sequences_scaled'])

    print(f"\n  Train features: {X_train.shape}")
    print(f"  Test features: {X_test.shape}")

    # RUL labels
    y_rul_train = train_data['rul_labels']
    y_rul_test = test_data['rul_labels']
    censored_train = train_data['censored_mask']
    censored_test = test_data['censored_mask']

    # FDD labels
    y_fdd_train = train_data['fdd_labels']
    y_fdd_test = test_data['fdd_labels']

    # Train RUL baseline
    rul_model, rul_metrics = train_rul_baseline(
        X_train, y_rul_train, censored_train,
        X_test, y_rul_test, censored_test
    )

    # Train FDD baseline
    fdd_model, fdd_train_metrics, fdd_test_metrics = train_fdd_baseline(
        X_train, y_fdd_train,
        X_test, y_fdd_test
    )

    print("\n" + "="*70)
    print("BASELINE MODELS TRAINING COMPLETE!")
    print("="*70)
    print("\nKey Results:")
    print(f"  RUL (Test Uncensored): RMSE = {rul_metrics[3]['rmse']:.2f} cycles")
    print(f"  FDD (Test): Macro F1 = {fdd_test_metrics['macro_f1']:.4f}")
    print("\nOutput files:")
    print(f"  - {RESULTS_DIR}/baseline_rul_metrics.csv")
    print(f"  - {RESULTS_DIR}/baseline_fdd_metrics.csv")
    print(f"  - {RESULTS_DIR}/baseline_rul_model.pkl")
    print(f"  - {RESULTS_DIR}/baseline_fdd_model.pkl")
    print(f"  - {OUTPUT_DIR}/*.png (5 figures)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
