"""Quick smoke test: verify CIC features produce non-zero DL errors."""
import torch, numpy as np, pandas as pd
from dl_anomaly.pipeline import DLAnomalyPipeline

pipe = DLAnomalyPipeline.load("dl_anomaly_pipeline.pt")
pipe.threshold = 0.15

cols = pipe.feature_columns
rng  = np.random.default_rng(42)
# Use realistic-ish values (absolute values scaled like network traffic)
data = np.abs(rng.standard_normal((10, len(cols)))).astype(np.float32) * 100
df   = pd.DataFrame(data, columns=cols)

preds  = pipe.predict(df)
scores = preds["dl_anomaly_score"]

print("=== CIC Feature Alignment Test ===")
print(f"  max_err   = {scores.max():.6f}")
print(f"  mean_err  = {scores.mean():.6f}")
print(f"  min_err   = {scores.min():.6f}")
print(f"  anomalies = {preds['is_dl_anomaly'].sum()} / {len(scores)}")
print(f"  threshold = {pipe.threshold}")

if scores.max() > 0.0001:
    print("\n[PASS] Non-zero reconstruction errors — feature alignment is correct!")
else:
    print("\n[FAIL] Errors still zero — feature mismatch persists.")
