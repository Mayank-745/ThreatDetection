"""
main.py
=======
CLI entry point for the CICIDS 2017 data preprocessing pipeline.

Usage
-----
    python main.py [OPTIONS]

Options
-------
    --data-dir       Directory containing raw CICIDS 2017 CSV files
                     (default: data/)
    --output-dir     Directory where processed files will be saved
                     (default: output/)
    --test-size      Fraction of data reserved for testing (default: 0.2)
    --random-state   Random seed for reproducibility (default: 42)
    --chunk-size     Rows per chunk when reading CSVs (default: 100000)
    --null-thresh    Max fraction of NaN before a column is dropped
                     (default: 0.5)
    --target-col     Name of the label column (default: Label)

Output
------
    output/processed_train.csv
    output/processed_test.csv
    output/preprocessing_pipeline.pkl
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Local modules (same package directory)
from . import data_loader
from . import data_cleaner
from . import pipeline as pipeline_module


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="CICIDS 2017 — Data Preprocessing Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        default="data/",
        metavar="DIR",
        help="Directory containing raw CICIDS 2017 CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default="output/",
        metavar="DIR",
        help="Directory for output CSV files and pipeline pickle.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        metavar="FLOAT",
        help="Fraction of data held out as the test set.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        metavar="INT",
        help="Seed for train/test split reproducibility.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        metavar="INT",
        help="Number of rows per chunk when reading CSVs.",
    )
    parser.add_argument(
        "--null-thresh",
        type=float,
        default=0.5,
        metavar="FLOAT",
        help="Columns with NaN ratio above this are dropped.",
    )
    parser.add_argument(
        "--target-col",
        default="Label",
        metavar="STR",
        help="Name of the target / label column.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1 — Load
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1/5  Loading dataset …")
    logger.info("=" * 60)
    df = data_loader.load_dataset(
        data_dir=args.data_dir,
        chunk_size=args.chunk_size,
    )

    # ------------------------------------------------------------------
    # Step 2 — Clean
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 2/5  Cleaning dataset …")
    logger.info("=" * 60)
    df = data_cleaner.clean_dataset(
        df,
        target_column=args.target_col,
        null_threshold=args.null_thresh,
    )

    # ------------------------------------------------------------------
    # Step 3 — Train / test split
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3/5  Splitting into train / test …")
    logger.info("=" * 60)
    X = df.drop(columns=[args.target_col])
    y = df[args.target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,          # preserve class distribution
    )
    logger.info(
        f"  Train: {len(X_train):,} rows | Test: {len(X_test):,} rows"
    )

    # ------------------------------------------------------------------
    # Step 4 — Fit pipeline & transform
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4/5  Fitting and transforming …")
    logger.info("=" * 60)
    processed_split, feature_spec = pipeline_module.fit_and_transform(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        target_column=args.target_col,
    )

    # ------------------------------------------------------------------
    # Step 5 — Save outputs
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 5/5  Saving outputs …")
    logger.info("=" * 60)

    train_csv = output_dir / "processed_train.csv"
    test_csv  = output_dir / "processed_test.csv"

    # Reconstruct CSVs with the encoded label appended
    train_df = processed_split.X_train.copy()
    train_df[args.target_col] = processed_split.y_train

    test_df = processed_split.X_test.copy()
    test_df[args.target_col] = processed_split.y_test

    logger.info(f"  Writing '{train_csv}' …")
    train_df.to_csv(train_csv, index=False)

    logger.info(f"  Writing '{test_csv}' …")
    test_df.to_csv(test_csv, index=False)

    pkl_path = pipeline_module.save_pipeline(
        feature_spec=feature_spec,
        output_dir=output_dir,
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("DONE  Preprocessing complete.")
    logger.info(f"  processed_train.csv  → {train_csv}  ({len(train_df):,} rows)")
    logger.info(f"  processed_test.csv   → {test_csv}  ({len(test_df):,} rows)")
    logger.info(f"  pipeline pickle      → {pkl_path}")
    logger.info(
        f"  Classes ({len(processed_split.label_classes)}): "
        f"{processed_split.label_classes.tolist()}"
    )
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()
    run(args)
