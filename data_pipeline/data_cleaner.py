"""
data_cleaner.py
===============
Cleans the raw CICIDS 2017 DataFrame:

  1. Replace ±Inf with NaN
  2. Drop constant columns (zero variance)
  3. Drop columns with > threshold missing values
  4. Remove duplicate rows
  5. Validate the target column exists
  6. Downcast numeric columns to float32

All steps are logged so progress can be traced for large datasets.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Column that holds the attack / benign label in CICIDS 2017
TARGET_COLUMN = "Label"

# Columns with more than this fraction of NaN values will be dropped
DEFAULT_NULL_THRESHOLD = 0.50


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean_dataset(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> pd.DataFrame:
    """Apply all cleaning steps to *df* and return the cleaned copy.

    Parameters
    ----------
    df:
        Raw DataFrame as returned by :func:`data_loader.load_dataset`.
    target_column:
        Name of the label / target column (default ``'Label'``).
    null_threshold:
        Columns with a missing-value ratio above this threshold are dropped
        (default ``0.5`` → 50 %).

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    df = df.copy()

    initial_rows, initial_cols = df.shape
    logger.info(
        f"Cleaning started — {initial_rows:,} rows × {initial_cols:,} columns."
    )

    df = _replace_infinities(df)
    df = _drop_constant_columns(df, target_column)
    df = _drop_high_null_columns(df, null_threshold, target_column)
    df = _remove_duplicates(df)
    df = _validate_target(df, target_column)
    df = _downcast_numerics(df, target_column)

    final_rows, final_cols = df.shape
    logger.info(
        f"Cleaning complete — {final_rows:,} rows × {final_cols:,} columns "
        f"(removed {initial_rows - final_rows:,} rows, "
        f"{initial_cols - final_cols:,} columns)."
    )
    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _replace_infinities(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +Inf and -Inf with NaN so that sklearn doesn't choke."""
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    if inf_count > 0:
        logger.info(f"  Replacing {inf_count:,} ±Inf value(s) with NaN.")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def _drop_constant_columns(
    df: pd.DataFrame, target_column: str
) -> pd.DataFrame:
    """Drop columns whose unique value count is 1 (carry no information)."""
    feature_cols = [c for c in df.columns if c != target_column]
    nunique = df[feature_cols].nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    if constant_cols:
        logger.info(
            f"  Dropping {len(constant_cols)} constant column(s): "
            f"{constant_cols}"
        )
        df = df.drop(columns=constant_cols)
    return df


def _drop_high_null_columns(
    df: pd.DataFrame, threshold: float, target_column: str
) -> pd.DataFrame:
    """Drop feature columns that exceed the null ratio *threshold*."""
    feature_cols = [c for c in df.columns if c != target_column]
    null_ratio = df[feature_cols].isnull().mean()
    high_null_cols = null_ratio[null_ratio > threshold].index.tolist()
    if high_null_cols:
        logger.info(
            f"  Dropping {len(high_null_cols)} high-null column(s) "
            f"(>{threshold:.0%} missing): {high_null_cols}"
        )
        df = df.drop(columns=high_null_cols)
    return df


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows."""
    n_before = len(df)
    df = df.drop_duplicates()
    n_removed = n_before - len(df)
    if n_removed:
        logger.info(f"  Removed {n_removed:,} duplicate row(s).")
    return df.reset_index(drop=True)


def _validate_target(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Ensure the target column is present and has no null values."""
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )
    n_null = df[target_column].isnull().sum()
    if n_null > 0:
        logger.warning(
            f"  Target column '{target_column}' has {n_null:,} null(s). "
            "Dropping those rows."
        )
        df = df.dropna(subset=[target_column]).reset_index(drop=True)
    return df


def _downcast_numerics(
    df: pd.DataFrame, target_column: str
) -> pd.DataFrame:
    """Downcast all numeric feature columns to float32 to save memory."""
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != target_column
    ]
    df[numeric_cols] = df[numeric_cols].astype(np.float32)
    logger.info(
        f"  Downcast {len(numeric_cols):,} numeric column(s) to float32."
    )
    return df
