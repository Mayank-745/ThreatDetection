"""
pipeline.py
===========
Assembles, fits, and serialises the full sklearn preprocessing pipeline.

Workflow
--------
1. Build the FeatureSpec (ColumnTransformer + LabelEncoder) from training data
2. Fit the ColumnTransformer on X_train, transform X_train and X_test
3. Encode y_train and y_test with the LabelEncoder
4. Save the fitted pipeline artefact to disk as a pickle file

The pickle contains everything needed to preprocess new data at inference time:
  - fitted ColumnTransformer (imputers, scaler, OHE)
  - fitted LabelEncoder
  - output feature names
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .feature_engineer import FeatureSpec, build_feature_spec, get_output_feature_names

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class ProcessedSplit(NamedTuple):
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    label_classes: np.ndarray


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fit_and_transform(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target_column: str = "Label",
) -> tuple[ProcessedSplit, FeatureSpec]:
    """Fit the preprocessing pipeline on train data, transform both splits.

    Parameters
    ----------
    X_train, X_test:
        Feature DataFrames (target column already removed).
    y_train, y_test:
        Target Series (raw string labels).
    target_column:
        Name kept for logging context.

    Returns
    -------
    tuple[ProcessedSplit, FeatureSpec]
        Ready-to-use arrays/DataFrames and the fitted spec for serialisation.
    """
    # Reconstruct a temporary df so build_feature_spec can inspect dtypes
    tmp_train = X_train.copy()
    tmp_train[target_column] = y_train.values

    feature_spec = build_feature_spec(tmp_train, target_column=target_column)
    ct = feature_spec.column_transformer
    le = feature_spec.label_encoder

    logger.info("Fitting ColumnTransformer on training data …")
    X_train_arr = ct.fit_transform(X_train)

    logger.info("Transforming test data …")
    X_test_arr = ct.transform(X_test)

    logger.info("Encoding target labels …")
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    feature_names = get_output_feature_names(
        ct,
        feature_spec.numeric_cols,
        feature_spec.categorical_cols,
    )

    logger.info(
        f"Pipeline fitted — "
        f"{X_train_arr.shape[1]} output feature(s), "
        f"{len(le.classes_)} class(es): {le.classes_.tolist()}"
    )

    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names, dtype=np.float32)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names, dtype=np.float32)

    split = ProcessedSplit(
        X_train=X_train_df,
        X_test=X_test_df,
        y_train=y_train_enc,
        y_test=y_test_enc,
        feature_names=feature_names,
        label_classes=le.classes_,
    )
    return split, feature_spec


def save_pipeline(
    feature_spec: FeatureSpec,
    output_dir: str | Path,
    filename: str = "preprocessing_pipeline.pkl",
) -> Path:
    """Persist the fitted preprocessing pipeline to *output_dir*.

    Parameters
    ----------
    feature_spec:
        Fitted :class:`feature_engineer.FeatureSpec` (ColumnTransformer +
        LabelEncoder + column name lists).
    output_dir:
        Directory where the pickle file will be written.
    filename:
        Name of the output pickle file.

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = output_dir / filename

    artefact = {
        "column_transformer": feature_spec.column_transformer,
        "label_encoder": feature_spec.label_encoder,
        "numeric_cols": feature_spec.numeric_cols,
        "categorical_cols": feature_spec.categorical_cols,
    }

    with open(pkl_path, "wb") as fh:
        pickle.dump(artefact, fh, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info(f"Preprocessing pipeline saved → '{pkl_path}'")
    return pkl_path


def load_pipeline(pkl_path: str | Path) -> dict:
    """Load a previously serialised preprocessing pipeline.

    Parameters
    ----------
    pkl_path:
        Path to the ``.pkl`` file created by :func:`save_pipeline`.

    Returns
    -------
    dict
        Dictionary with keys ``column_transformer``, ``label_encoder``,
        ``numeric_cols``, ``categorical_cols``.
    """
    with open(pkl_path, "rb") as fh:
        artefact = pickle.load(fh)
    logger.info(f"Preprocessing pipeline loaded from '{pkl_path}'.")
    return artefact
