# Predictive Maintenance for Power Transformers

Deep learning on DGA (Dissolved Gas Analysis) sequences for transformer health monitoring.

**Course**: EE P 555 - Data Science for Power Systems
**Author**: Vasavi Udupa
**Date**: March 2026

## Dataset

Download from Kaggle: [Transformer DGA Dataset](https://www.kaggle.com/datasets/rupakroy/lstm-datasets-multivariate-univariate)

```bash
python3 download_data.py
```

Place `train.csv` and `test.csv` in `data/` directory.

## Setup

```bash
pip3 install -r code/requirements.txt
```

## Usage

Run scripts in order:

```bash
python3 code/01_eda.py
python3 code/02_preprocessing.py
python3 code/03_baseline_models.py
python3 code/04_rul_models.py
python3 code/05_fdd_models.py
python3 code/06_architecture_comparison.py
python3 code/07_uncertainty_calibration.py
python3 code/08_cross_validation.py
```

## Results

| Model | RUL RMSE | FDD Macro F1 | Parameters |
|-------|----------|--------------|------------|
| Random Forest | 108.05 | 0.890 | - |
| **GRU** | **88.34** | 0.883 | 161k |
| LSTM | 94.40 | 0.852 | 215k |
| 1D-CNN | 116.22 | 0.789 | 160k |
