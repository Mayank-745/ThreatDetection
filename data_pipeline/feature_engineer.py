"""
feature_engineer.py
===================
Builds the sklearn ColumnTransformer that describes how each feature type
should be imputed, encoded, and scaled, plus a standalone LabelEncoder for
the target column.

Design choices
--------------
* **RobustScaler** — network traffic features (packet sizes, flow durations,
  byte counts) are extremely right-skewed with many outliers.  RobustScaler
  uses the median and IQR rather than mean/std, making it far more stable.

* **SimpleImputer(strategy='median')** for numerics — the median is robust
  to outliers and appropriate for skewed distributions.

* **OneHotEncoder(handle_unknown='ignore')** — ensures the pipeline
  gracefully handles label categories seen at test time but not at train time.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    RobustScaler,
)

logger = logging.getLogger(__name__)

TARGET_COLUMN = "Label"


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class FeatureSpec(NamedTuple):
    """Holds the ColumnTransformer and the target LabelEncoder."""

    column_transformer: ColumnTransformer
    label_encoder: LabelEncoder
    numeric_cols: list[str]
    categorical_cols: list[str]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_feature_spec(df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> FeatureSpec:
    """Inspect *df* and build the ColumnTransformer + LabelEncoder.

    Parameters
    ----------
    df:
        Cleaned DataFrame (output of :func:`data_cleaner.clean_dataset`).
    target_column:
        Name of the label column (default ``'Label'``).

    Returns
    -------
    FeatureSpec
        Named tuple containing the unfitted ColumnTransformer and a fresh
        LabelEncoder.
    """
    feature_df = df.drop(columns=[target_column])

    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    logger.info(
        f"Feature spec: {len(numeric_cols)} numeric, "
        f"{len(categorical_cols)} categorical column(s)."
    )
    if categorical_cols:
        logger.info(f"  Categorical columns: {categorical_cols}")

    # ---- Numeric sub-pipeline ------------------------------------------------
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    # ---- Categorical sub-pipeline --------------------------------------------
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    # ---- Assemble ColumnTransformer ------------------------------------------
    transformers = [("num", numeric_pipeline, numeric_cols)]
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",   # discard any column not explicitly handled
        n_jobs=-1,          # parallelise across all CPU cores
    )

    label_encoder = LabelEncoder()

    return FeatureSpec(
        column_transformer=column_transformer,
        label_encoder=label_encoder,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )


def get_output_feature_names(
    column_transformer: ColumnTransformer,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[str]:
    """Return ordered feature names after the ColumnTransformer has been fit.

    Numeric column names are preserved; OHE categorical columns get the
    standard ``{col}__{category}`` suffix.

    Parameters
    ----------
    column_transformer:
        A **fitted** ColumnTransformer.
    numeric_cols:
        Original numeric column names (passed to the transformer).
    categorical_cols:
        Original categorical column names (passed to the transformer).

    Returns
    -------
    list[str]
        Output feature names in the same order as transformer output columns.
    """
    output_names: list[str] = list(numeric_cols)

    if categorical_cols:
        ohe: OneHotEncoder = (
            column_transformer.named_transformers_["cat"]["encoder"]
        )
        cat_feature_names = ohe.get_feature_names_out(categorical_cols).tolist()
        output_names.extend(cat_feature_names)

    return output_names
