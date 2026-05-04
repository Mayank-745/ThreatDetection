"""
data_loader.py
==============
Responsible for discovering and loading CICIDS 2017 CSV files from a
directory.  Uses chunked reading so even directories containing hundreds
of million-row CSVs are handled without OOM issues.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_dataset(
    data_dir: str | Path,
    chunk_size: int = 100_000,
    file_pattern: str = "*.csv",
) -> pd.DataFrame:
    """Load all CSV files in *data_dir* into a single DataFrame.

    Parameters
    ----------
    data_dir:
        Directory that contains one or more raw CICIDS 2017 CSV files.
    chunk_size:
        Number of rows per chunk when reading each file (default 100 000).
        Reduce this value if you encounter memory pressure.
    file_pattern:
        Glob pattern used to discover files (default ``*.csv``).

    Returns
    -------
    pd.DataFrame
        Concatenated, column-name-cleaned DataFrame of all discovered files.

    Raises
    ------
    FileNotFoundError
        If *data_dir* does not exist or contains no matching files.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    csv_files = sorted(data_dir.glob(file_pattern))
    if not csv_files:
        raise FileNotFoundError(
            f"No files matching '{file_pattern}' found in {data_dir}"
        )

    logger.info(f"Found {len(csv_files)} file(s) in '{data_dir}'.")

    all_frames: list[pd.DataFrame] = []
    for csv_path in csv_files:
        logger.info(f"  Loading '{csv_path.name}' …")
        chunk_frames = _read_file_in_chunks(csv_path, chunk_size)
        all_frames.extend(chunk_frames)

    df = pd.concat(all_frames, ignore_index=True, copy=False)
    df = _clean_column_names(df)

    logger.info(
        f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]:,} columns."
    )
    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _read_file_in_chunks(
    csv_path: Path,
    chunk_size: int,
) -> list[pd.DataFrame]:
    """Read a single CSV in chunks and return them as a list of DataFrames."""
    chunks: list[pd.DataFrame] = []
    try:
        reader = pd.read_csv(
            csv_path,
            chunksize=chunk_size,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace",   # handle rare non-UTF8 bytes
        )
        for i, chunk in enumerate(reader):
            chunks.append(chunk)
            if (i + 1) % 10 == 0:
                logger.debug(f"    … processed {(i + 1) * chunk_size:,} rows")
    except Exception as exc:
        logger.error(f"Failed to read '{csv_path}': {exc}")
        raise

    return chunks


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalise column names from CICIDS headers.

    CICIDS 2017 CSVs have leading/trailing spaces in many column headers,
    e.g. ' Destination Port' instead of 'Destination Port'.
    """
    df.columns = [c.strip() for c in df.columns]
    return df
