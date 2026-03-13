"""
download_data.py - Download and prepare transformer DGA dataset

This script downloads the dataset from Kaggle and prepares it for use.
Replace <DATASET_ID> with the actual Kaggle dataset identifier.
"""

import os
import sys
import subprocess

# Kaggle dataset identifier
DATASET_ID = "rupakroy/lstm-datasets-multivariate-univariate"  # Replace with actual dataset

def download_kaggle_dataset():
    """Download dataset using Kaggle API"""
    print("Downloading dataset from Kaggle...")
    print(f"Dataset ID: {DATASET_ID}")

    # Check if kaggle CLI is installed
    try:
        subprocess.run(["kaggle", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("\nERROR: Kaggle CLI not found.")
        print("Install with: pip install kaggle")
        print("\nThen configure your API credentials:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Create new API token (downloads kaggle.json)")
        print("3. Place kaggle.json in ~/.kaggle/")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)

    # Create data directory
    os.makedirs("data", exist_ok=True)

    # Download dataset
    try:
        subprocess.run([
            "kaggle", "datasets", "download",
            "-d", DATASET_ID,
            "-p", "data/",
            "--unzip"
        ], check=True)
        print("\n✓ Dataset downloaded successfully to data/")
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Failed to download dataset: {e}")
        print("\nAlternative: Download manually from:")
        print(f"https://www.kaggle.com/datasets/{DATASET_ID}")
        sys.exit(1)


def verify_files():
    """Verify required files exist"""
    required_files = ["data/train.csv", "data/test.csv"]

    print("\nVerifying files...")
    for f in required_files:
        if os.path.exists(f):
            size_mb = os.path.getsize(f) / (1024 * 1024)
            print(f"✓ {f} ({size_mb:.1f} MB)")
        else:
            print(f"✗ {f} NOT FOUND")
            return False

    return True


if __name__ == "__main__":
    print("=" * 70)
    print("TRANSFORMER DGA DATASET DOWNLOADER")
    print("=" * 70)

    download_kaggle_dataset()

    if verify_files():
        print("\n" + "=" * 70)
        print("SUCCESS! Dataset ready.")
        print("Next step: python3 code/02_preprocessing.py")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("WARNING: Some files missing. Check dataset structure.")
        print("=" * 70)
