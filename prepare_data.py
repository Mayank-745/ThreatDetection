"""Data preparation script for Zeek threat detection.
Parses raw Zeek logs, extracts features, splits into train/test CSV files.
"""
import argparse
import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Import the parser utilities
from data_pipeline.zeek_parser import walk_dataset

def main(root_dir: Path, out_dir: Path, test_size: float = 0.2, random_state: int = 42):
    # Parse all logs into a DataFrame
    print(f"[+] Parsing Zeek logs under {root_dir} ...")
    df = walk_dataset(root_dir)
    print(f"[+] Parsed {len(df)} rows with {len(df.columns)} columns.")
    # Shuffle and split
    X = df.drop(columns=["label"], errors='ignore')
    y = df["label"] if "label" in df.columns else None
    attack = df["attack_type"] if "attack_type" in df.columns else None
    # Perform split preserving label distribution if possible
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        train_df = X_train.copy()
        train_df["label"] = y_train
        if attack is not None:
            train_df["attack_type"] = attack.loc[X_train.index]

        test_df = X_test.copy()
        test_df["label"] = y_test
        if attack is not None:
            test_df["attack_type"] = attack.loc[X_test.index]
    else:
        # No label column – just split features
        X_train, X_test = train_test_split(
            X, test_size=test_size, random_state=random_state
        )
        train_df = X_train
        test_df = X_test
    # Ensure output directory exists
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "processed_train.csv"
    test_path = out_dir / "processed_test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"[+] Saved training data to {train_path} ({len(train_df)} rows)")
    print(f"[+] Saved test data to {test_path} ({len(test_df)} rows)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Zeek dataset for model training.")
    parser.add_argument("--root", required=True, help="Root directory of the Zeek dataset.")
    parser.add_argument("--out", default=".", help="Directory to save processed CSV files.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of data for test set.")
    args = parser.parse_args()
    main(Path(args.root), Path(args.out), test_size=args.test_size)
