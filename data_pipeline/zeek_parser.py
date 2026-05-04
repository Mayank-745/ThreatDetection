import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple

# Logs and features we want
LOG_FEATURES = {
    "conn.log": [
        "duration",
        "proto",
        "service",
        "orig_bytes",
        "resp_bytes",
        "conn_state",
        "orig_pkts",
        "resp_pkts",
        "history",
    ],
    "dns.log": [
        "query",
        "qtype_name",
        "rcode_name",
    ],
    "http.log": [
        "method",
        "status_code",
        "request_body_len",
        "response_body_len",
    ],
    "ssl.log": [
        "version",
        "cipher",
        "resumed",
    ],
}


# --------------------------------------------------------
# Zeek Log Reader
# --------------------------------------------------------

def _read_log(file_path: Path) -> pd.DataFrame:
    """
    Robust Zeek log reader supporting multiple header formats.
    """

    try:
        fields = None

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("#fields"):
                    fields = line.strip().split()[1:]   # works for tabs OR spaces
                    break

        # If header not found → skip file instead of crashing
        if fields is None:
            print(f"[!] Skipping {file_path} (no #fields header)")
            return pd.DataFrame()

        df = pd.read_csv(
            file_path,
            sep="\t",
            comment="#",
            names=fields,
            engine="python",
            on_bad_lines="skip"
        )

        return df

    except Exception as e:
        print(f"[!] Failed to read {file_path}: {e}")
        return pd.DataFrame()


# --------------------------------------------------------
# Feature Extractors
# --------------------------------------------------------

def _extract_features_from_conn(df: pd.DataFrame) -> pd.DataFrame:

    numeric_cols = [
        "duration",
        "orig_bytes",
        "resp_bytes",
        "orig_pkts",
        "resp_pkts"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[[c for c in LOG_FEATURES["conn.log"] if c in df.columns]]


def _extract_features_from_dns(df: pd.DataFrame) -> pd.DataFrame:

    if "query" in df.columns:
        df["query_len"] = df["query"].astype(str).apply(len)

    return df[[c for c in ["query_len", "qtype_name", "rcode_name"] if c in df.columns]]


def _extract_features_from_http(df: pd.DataFrame) -> pd.DataFrame:

    numeric_cols = ["status_code", "request_body_len", "response_body_len"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[[c for c in ["method", "status_code", "request_body_len", "response_body_len"] if c in df.columns]]


def _extract_features_from_ssl(df: pd.DataFrame) -> pd.DataFrame:

    if "resumed" in df.columns:
        df["resumed"] = pd.to_numeric(df["resumed"], errors="coerce")

    return df[[c for c in ["version", "cipher", "resumed"] if c in df.columns]]


# --------------------------------------------------------
# Encoding
# --------------------------------------------------------

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:

    cat_cols = df.select_dtypes(include="object").columns

    for col in cat_cols:
        df[col] = df[col].astype("category").cat.codes

    return df


# --------------------------------------------------------
# Folder Parser
# --------------------------------------------------------

def parse_zeek_folder(folder_path: Path) -> Tuple[pd.DataFrame, int, str]:

    parts = folder_path.parts

    if "normal_Bro" in parts:
        label = 0
        attack_type = "BENIGN"

    else:
        label = 1

        try:
            idx = parts.index("normal_attack_Bro")
            attack_type = parts[idx + 1]

            # remove prefix "normal_"
            attack_type = attack_type.replace("normal_", "")
        except Exception:
            attack_type = "UNKNOWN"

    feature_frames: List[pd.DataFrame] = []

    for log_name in LOG_FEATURES.keys():

        log_path = folder_path / log_name

        if not log_path.is_file():
            continue

        df = _read_log(log_path)

        if df.empty:
            continue

        if log_name == "conn.log":
            feat = _extract_features_from_conn(df)

        elif log_name == "dns.log":
            feat = _extract_features_from_dns(df)

        elif log_name == "http.log":
            feat = _extract_features_from_http(df)

        elif log_name == "ssl.log":
            feat = _extract_features_from_ssl(df)

        else:
            continue

        feature_frames.append(feat)

    if not feature_frames:
        return pd.DataFrame(), label, attack_type

    combined = pd.concat(feature_frames, axis=0, ignore_index=True)

    combined["label"] = label
    combined["attack_type"] = attack_type

    return combined, label, attack_type


# --------------------------------------------------------
# Dataset Walker
# --------------------------------------------------------

def balance_dataset(df: pd.DataFrame, cap: int = 150000) -> pd.DataFrame:
    """
    Balances the dataset using Pandas random sampling.
    Oversamples minority classes and undersamples the majority class 
    to a fixed `cap` to prevent memory overflow while maintaining balance.
    """
    print(f"[+] Balancing dataset (Initial size: {len(df)})...")
    counts = df["attack_type"].value_counts()
    print("[+] Original class distribution:")
    for k, v in counts.items(): 
        print(f"    {k}: {v}")

    target_count = min(counts.max(), cap)
    print(f"[+] Target samples per class: {target_count}")

    balanced_dfs = []
    for attack_type, group in df.groupby("attack_type"):
        if len(group) > target_count:
            balanced_dfs.append(group.sample(n=target_count, random_state=42))
        else:
            balanced_dfs.append(group.sample(n=target_count, replace=True, random_state=42))
            
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"[+] Balanced dataset size: {len(balanced_df)}")
    return balanced_df


def walk_dataset(root_dir: Path) -> pd.DataFrame:

    all_rows: List[pd.DataFrame] = []

    for subdir, dirs, files in os.walk(root_dir):

        sub_path = Path(subdir)

        if any((sub_path / log).is_file() for log in LOG_FEATURES.keys()):

            df, _, _ = parse_zeek_folder(sub_path)

            if not df.empty:
                all_rows.append(df)

    if not all_rows:
        raise RuntimeError(f"No Zeek logs found under {root_dir}")

    full_df = pd.concat(all_rows, ignore_index=True)

    # ------------------------------------------------
    # Cleaning
    # ------------------------------------------------

    full_df = full_df.replace("-", np.nan)
    full_df = full_df.fillna(0)

    # ------------------------------------------------
    # Balance Dataset
    # ------------------------------------------------
    
    full_df = balance_dataset(full_df)

    # ------------------------------------------------
    # Encode categorical
    # ------------------------------------------------

    full_df = encode_categorical(full_df)

    return full_df


# --------------------------------------------------------
# CLI Entry
# --------------------------------------------------------

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Parse Zeek logs into ML-ready dataset"
    )

    parser.add_argument(
        "--root",
        required=True,
        help="Root directory containing normal_Bro and normal_attack_Bro"
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Output CSV path"
    )

    args = parser.parse_args()

    df = walk_dataset(Path(args.root))

    df.to_csv(args.out, index=False)

    print(f"[+] Saved {len(df)} rows to {args.out}")