"""
debug_dl_features.py
Inspect what feature columns the DL model expects vs what the PCAP extractor produces.
"""
import torch
from pathlib import Path
import numpy as np

bundle = torch.load("dl_anomaly_pipeline.pt", map_location="cpu", weights_only=False)

model_features = bundle.get("feature_columns", [])
print(f"\n=== DL Model Feature Columns ({len(model_features)}) ===")
for i, f in enumerate(model_features):
    print(f"  [{i:3d}] {f}")

print(f"\n=== Model Metadata ===")
print(f"  arch       : {bundle.get('arch')}")
print(f"  input_dim  : {bundle.get('input_dim')}")
print(f"  threshold  : {bundle.get('threshold'):.8f}")
print(f"  scaler_min : {bundle.get('scaler_min') is not None}")

# Now compare with scapy extractor columns
scapy_cols = [
    "duration", "proto", "service", "orig_bytes", "resp_bytes", "conn_state",
    "orig_pkts", "resp_pkts", "history",
    "query_len", "qtype_name", "rcode_name",
    "method", "status_code", "request_body_len", "response_body_len",
    "version", "cipher", "resumed",
]

print(f"\n=== Scapy Extractor Columns ({len(scapy_cols)}) ===")
for f in scapy_cols:
    print(f"  {f}")

overlap = set(scapy_cols) & set(model_features)
only_in_model = set(model_features) - set(scapy_cols)
only_in_scapy = set(scapy_cols) - set(model_features)

print(f"\n=== OVERLAP: {len(overlap)} ===")
for f in sorted(overlap): print(f"  ✓ {f}")

print(f"\n=== ONLY IN MODEL (zeroed at inference — CAUSE of zero errors): {len(only_in_model)} ===")
for f in sorted(only_in_model): print(f"  ✗ {f}")

print(f"\n=== ONLY IN SCAPY (ignored by model): {len(only_in_scapy)} ===")
for f in sorted(only_in_scapy): print(f"  ? {f}")

print(f"\n=== DIAGNOSIS ===")
if len(overlap) < len(model_features) * 0.5:
    print("  !! CRITICAL: Less than 50% feature overlap — model receives mostly zeros → zero reconstruction error")
elif len(overlap) == len(model_features):
    print("  ✓ Perfect overlap — feature mismatch is NOT the issue")
else:
    print(f"  ! Partial overlap: {len(overlap)}/{len(model_features)} features match")

# Check if scaler range explains zero errors
scaler_min = bundle.get("scaler_min")
scaler_max = bundle.get("scaler_max")
if scaler_min and scaler_max:
    mins = np.array(scaler_min)
    maxs = np.array(scaler_max)
    print(f"\n=== Scaler Range Check ===")
    print(f"  Any feature where min==max (zero variance, causes all-same scaling): {np.sum(mins == maxs)}")
    print(f"  Features with zero range: {[model_features[i] for i in range(len(mins)) if mins[i] == maxs[i]]}")
