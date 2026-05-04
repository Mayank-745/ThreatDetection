"""
prepare_ids2018.py
==================
One-shot preparation script for the CSE-CIC-IDS2018 dataset.

Memory strategy: each daily CSV is loaded, cleaned, and immediately
appended to the output file — no global in-memory merge.  This keeps
peak RAM to ~1 file at a time regardless of total dataset size.

Label normalisation
-------------------
  Raw label                     → Normalised
  FTP-BruteForce / SSH-Bruteforce / Brute Force -*  → Bruteforce
  DoS attacks-*                 → DoS
  DDoS attacks-* / DDOS attack-*→ DDoS
  Infilteration                 → Infiltration
  SQL Injection                 → Webattack
  Bot                           → Botnet
  Benign                        → Benign

Usage
-----
    python prepare_ids2018.py
    python prepare_ids2018.py --input D:\\AntiG\\CSE-CIC-IDS2018 --output data_pipeline/ids2018_cleaned.csv
    python prepare_ids2018.py --sample 200000   # quick smoke-test

After this finishes, train with:
    python train_dl_anomaly.py --data data_pipeline/ids2018_cleaned.csv --arch vae --epochs 30 --normal-label Benign
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("prepare_ids2018")

# ─────────────────────────────────────────────────────────────────────────────
# Label map
# ─────────────────────────────────────────────────────────────────────────────
LABEL_MAP: dict[str, str] = {
    "Benign":                    "Benign",
    "FTP-BruteForce":            "Bruteforce",
    "SSH-Bruteforce":            "Bruteforce",
    "Brute Force -Web":          "Bruteforce",
    "Brute Force -XSS":          "Bruteforce",
    "DoS attacks-GoldenEye":     "DoS",
    "DoS attacks-Slowloris":     "DoS",
    "DoS attacks-Hulk":          "DoS",
    "DoS attacks-SlowHTTPTest":  "DoS",
    "DDoS attacks-LOIC-HTTP":    "DDoS",
    "DDOS attack-HOIC":          "DDoS",
    "DDOS attack-LOIC-UDP":      "DDoS",
    "Infilteration":             "Infiltration",
    "SQL Injection":             "Webattack",
    "Bot":                       "Botnet",
}

DROP_COLS = ["Timestamp"]


# ─────────────────────────────────────────────────────────────────────────────
# Per-file helpers
# ─────────────────────────────────────────────────────────────────────────────

def _process_file(
    path: Path,
    chunk_size: int,
    sample_n: int | None,
    output_path: Path,
    write_header: bool,
) -> dict[str, int]:
    """
    Stream-read one CSV, clean it, and append to output_path.
    Returns label counts for this file.
    """
    label_counts: dict[str, int] = {}
    rows_written = 0
    first_chunk = True

    reader = pd.read_csv(
        path,
        chunksize=chunk_size,
        low_memory=False,
        encoding="utf-8",
        encoding_errors="replace",
        dtype=str,           # read everything as str first → avoids int64 OOM spike
    )

    for chunk in reader:
        # ── Normalise column names ────────────────────────────────────────────
        chunk.columns = [c.strip() for c in chunk.columns]

        # ── Drop stray header rows ───────────────────────────────────────────
        if "Label" in chunk.columns:
            chunk = chunk[chunk["Label"].str.strip() != "Label"]

        if chunk.empty:
            continue

        # ── Drop unwanted columns ────────────────────────────────────────────
        for col in DROP_COLS:
            if col in chunk.columns:
                chunk = chunk.drop(columns=[col])

        # ── Normalise labels ─────────────────────────────────────────────────
        raw_labels = chunk["Label"].str.strip()
        chunk["Label"] = raw_labels.map(LABEL_MAP)
        chunk = chunk.dropna(subset=["Label"])

        if chunk.empty:
            continue

        # ── Convert numerics (was read as str) ───────────────────────────────
        feature_cols = [c for c in chunk.columns if c != "Label"]
        chunk[feature_cols] = chunk[feature_cols].apply(
            pd.to_numeric, errors="coerce"
        ).astype(np.float32)

        # ── Replace ±Inf with NaN, then fill NaN with 0 ──────────────────────
        chunk[feature_cols] = chunk[feature_cols].replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0.0)

        # ── Track label counts ────────────────────────────────────────────────
        for lbl, cnt in chunk["Label"].value_counts().items():
            label_counts[lbl] = label_counts.get(lbl, 0) + int(cnt)

        # ── Append to output CSV ──────────────────────────────────────────────
        header = write_header and first_chunk
        mode   = "w" if (write_header and first_chunk) else "a"
        chunk.to_csv(output_path, index=False, mode=mode, header=header)
        first_chunk = False

        rows_written += len(chunk)

        # ── Honour --sample cap ───────────────────────────────────────────────
        if sample_n and rows_written >= sample_n:
            break

    return label_counts


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare CSE-CIC-IDS2018 → clean merged CSV (streaming)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        default=r"D:\AntiG\CSE-CIC-IDS2018",
        help="Folder containing the raw daily CSV files.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join("data_pipeline", "ids2018_cleaned.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Rows per chunk (reduce if still OOM).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Max rows per file (for quick smoke-tests).",
    )
    args = parser.parse_args()

    input_dir   = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        log.error(f"No CSV files found in {input_dir}")
        sys.exit(1)

    log.info(f"Found {len(csv_files)} CSV files in {input_dir}")
    log.info(f"Output  → {output_path}")
    log.info(f"Chunk   → {args.chunk_size:,} rows")
    log.info("=" * 60)

    t0 = time.time()
    global_counts: dict[str, int] = {}
    total_rows = 0

    for i, csv_path in enumerate(csv_files, 1):
        file_t0  = time.time()
        size_mb  = csv_path.stat().st_size / 1_048_576
        is_first = (i == 1)

        log.info(f"[{i}/{len(csv_files)}] {csv_path.name}  ({size_mb:.0f} MB) …")

        counts = _process_file(
            path        = csv_path,
            chunk_size  = args.chunk_size,
            sample_n    = args.sample,
            output_path = output_path,
            write_header= is_first,          # header only on first file
        )

        file_rows = sum(counts.values())
        total_rows += file_rows
        elapsed   = time.time() - file_t0

        log.info(f"  → {file_rows:,} rows written  |  {elapsed:.1f}s")
        log.info(f"  Labels: {counts}")

        for lbl, cnt in counts.items():
            global_counts[lbl] = global_counts.get(lbl, 0) + cnt

        # Free memory before next file
        gc.collect()

    # ── Summary ──────────────────────────────────────────────────────────────
    total_time = time.time() - t0
    out_mb     = output_path.stat().st_size / 1_048_576

    log.info("=" * 60)
    log.info(f"All files processed in {total_time:.0f}s")
    log.info(f"Output size : {out_mb:.0f} MB")
    log.info(f"Total rows  : {total_rows:,}")
    log.info("Label distribution:")
    for lbl, cnt in sorted(global_counts.items(), key=lambda x: -x[1]):
        pct = cnt / total_rows * 100
        log.info(f"  {lbl:<20} {cnt:>10,}  ({pct:.1f}%)")

    log.info("=" * 60)
    log.info("Next step — train the model:")
    log.info(
        f"  python train_dl_anomaly.py "
        f"--data {output_path} "
        f"--arch vae --epochs 30 --normal-label Benign"
    )


if __name__ == "__main__":
    main()
