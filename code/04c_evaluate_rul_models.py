"""
Evaluate all 3 trained RUL LSTM models and generate comparison results
"""
import sys
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    set_seed, get_device,
    evaluate_regression, print_regression_metrics,
    plot_predictions_vs_actual
)

# Import model classes from main script
exec(open('04_rul_models.py').read().split('if __name__')[0])

set_seed(42)
device = get_device()
DATA_DIR = '../data'
RESULTS_DIR = '../results'
OUTPUT_DIR = '../figures/rul'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n" + "="*70)
print("EVALUATING ALL 3 RUL LSTM MODELS")
print("="*70)

# Load test data
train_data = np.load(f'{DATA_DIR}/processed_train.npz', allow_pickle=True)
test_data  = np.load(f'{DATA_DIR}/processed_test.npz',  allow_pickle=True)

# Must match 04_rul_models.py: 32-feature combined input, normalised labels
X_test        = test_data['sequences_combined']
y_test        = test_data['rul_labels']
censored_test = test_data['censored_mask']

y_mean = float(train_data['rul_labels'].mean())
y_std  = float(train_data['rul_labels'].std())
y_test_norm = (y_test - y_mean) / y_std

test_dataset = TransformerDataset(X_test, y_test_norm, censored_test)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

input_size = 32

# Load all models
print("\nLoading models...")
model_standard = LSTM_RUL(input_size).to(device)
model_standard.load_state_dict(torch.load(f'{RESULTS_DIR}/rul_standard_lstm.pth'))
print("  ✓ Standard LSTM loaded")

model_quantile = LSTM_Quantile(input_size).to(device)
model_quantile.load_state_dict(torch.load(f'{RESULTS_DIR}/rul_quantile_lstm.pth'))
print("  ✓ Quantile LSTM loaded")

model_censored = LSTM_RUL(input_size).to(device)
model_censored.load_state_dict(torch.load(f'{RESULTS_DIR}/rul_censored_lstm.pth'))
print("  ✓ Censored LSTM loaded")

# Make predictions and inverse-transform to cycle scale
print("\nMaking predictions...")
preds_standard = predict(model_standard, test_loader) * y_std + y_mean
preds_quantile = predict(model_quantile, test_loader)
preds_censored = predict(model_censored, test_loader) * y_std + y_mean

# Quantile predictions (inverse-transform each quantile)
y_pred_10 = preds_quantile[:, 0] * y_std + y_mean
y_pred_50 = preds_quantile[:, 1] * y_std + y_mean
y_pred_90 = preds_quantile[:, 2] * y_std + y_mean

# Evaluate each model
models = [
    ("Standard LSTM", preds_standard, None, None),
    ("Quantile LSTM", y_pred_50, y_pred_10, y_pred_90),
    ("Censored LSTM", preds_censored, None, None)
]

all_metrics = []

for model_name, y_pred, y_lower, y_upper in models:
    print(f"\n{'='*70}")
    print(f"{model_name.upper()}")
    print(f"{'='*70}")

    # Overall metrics
    m_overall = evaluate_regression(y_test, y_pred, name=f"{model_name} - Overall")
    m_uncensored = evaluate_regression(
        y_test[~censored_test], y_pred[~censored_test],
        name=f"{model_name} - Uncensored"
    )
    m_censored = evaluate_regression(
        y_test[censored_test], y_pred[censored_test],
        name=f"{model_name} - Censored"
    )

    print_regression_metrics([m_overall, m_uncensored, m_censored])

    # Save metrics
    metrics_df = pd.DataFrame([m_overall, m_uncensored, m_censored])
    csv_name = model_name.lower().replace(' ', '_')
    metrics_df.to_csv(f'{RESULTS_DIR}/{csv_name}_metrics.csv', index=False)

    all_metrics.extend([m_overall, m_uncensored, m_censored])

    # Plot predictions
    plot_predictions_vs_actual(
        y_test, y_pred,
        y_lower=y_lower, y_upper=y_upper,
        censored_mask=censored_test,
        save_path=f'{OUTPUT_DIR}/{csv_name}_predictions.png'
    )

# Summary comparison
print("\n" + "="*70)
print("SUMMARY COMPARISON (Test Uncensored RMSE)")
print("="*70)
for i, (model_name, _, _, _) in enumerate(models):
    uncensored_rmse = all_metrics[i*3 + 1]['rmse']
    print(f"  {model_name:20s}: RMSE = {uncensored_rmse:.2f} cycles")

baseline_rmse = 108.05  # From Random Forest baseline
print(f"\n  {'Baseline (RF)':20s}: RMSE = {baseline_rmse:.2f} cycles")

print("\n" + "="*70)
print("EVALUATION COMPLETE!")
print("="*70)
print(f"\nMetrics saved: {RESULTS_DIR}/*_lstm_metrics.csv")
print(f"Figures saved: {OUTPUT_DIR}/*_predictions.png")
print("="*70 + "\n")
