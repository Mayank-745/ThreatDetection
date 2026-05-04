"""
test_dl_pipeline.py
====================
End-to-end integration test for the DL anomaly detection pipeline.
Uses synthetic data — no real dataset required.

Run:
    python test_dl_pipeline.py
"""
import os
import sys
import logging
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dl_anomaly.pipeline import DLAnomalyPipeline
from dl_anomaly_inference import predict_dl_anomaly, get_dl_pipeline_info, reload_dl_pipeline

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
HEAD = "\033[94m"
END  = "\033[0m"


def make_dataset(n_normal=2000, n_attack=400, n_features=20, seed=42):
    rng = np.random.default_rng(seed)
    X_normal = rng.standard_normal((n_normal, n_features)).astype("float32")
    X_attack = (rng.standard_normal((n_attack, n_features)) * 3 + 5).astype("float32")
    X = np.vstack([X_normal, X_attack])
    y = ["BENIGN"] * n_normal + ["DDoS"] * n_attack
    cols = [f"feat_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["Label"] = y
    return df, cols


def run_arch_test(arch, df, cols, epochs=20, **kwargs):
    print(f"\n{HEAD}=== {arch.upper()} ==={END}")
    pipe = DLAnomalyPipeline(
        arch=arch,
        hidden_dims=[64, 32],
        latent_dim=16,
        device="cpu",
        **kwargs,
    )
    meta = pipe.fit(df, epochs=epochs, batch_size=128, lr=1e-3)
    print(f"  Threshold : {meta['threshold']:.6f}")
    print(f"  n_params  : {meta['n_params']:,}")

    metrics = pipe.evaluate(df)
    f1  = metrics["f1"]
    auc = metrics["auc_roc"]
    print(f"  F1={f1:.4f}  AUC={auc:.4f}  "
          f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}")

    status = PASS if f1 > 0.3 else FAIL
    print(f"  Result: {status}")

    # Save / Load round-trip
    tmp = os.path.join(ROOT, f"_test_{arch}.pt")
    pipe.save(tmp)
    pipe2 = DLAnomalyPipeline.load(tmp)
    m2 = pipe2.evaluate(df)
    rt_status = PASS if abs(m2["f1"] - f1) < 0.01 else FAIL
    print(f"  Save/Load round-trip: {rt_status}")
    os.remove(tmp)

    return pipe, metrics


def run_inference_api_test(pipe, df, cols):
    print(f"\n{HEAD}=== Inference API ==={END}")
    tmp = os.path.join(ROOT, "_test_api.pt")
    pipe.save(tmp)

    # Reload via module-level API
    reload_dl_pipeline(tmp)
    info = get_dl_pipeline_info()
    print(f"  Available : {info.get('available')}")
    print(f"  Arch      : {info.get('arch')}")
    print(f"  Threshold : {info.get('threshold', 0):.6f}")
    print(f"  Features  : {info.get('n_features')}")

    # Single dict
    row = {c: 0.0 for c in cols}
    result = predict_dl_anomaly(row)
    assert len(result) == 1, "Expected 1 result for single dict"
    r = result[0]
    print(f"  Single dict → score={r['dl_anomaly_score']:.6f}  arch={r['dl_arch']}")

    # Batch DataFrame
    rng = np.random.default_rng(7)
    sample = pd.DataFrame(
        rng.standard_normal((10, len(cols))).astype("float32"),
        columns=cols,
    )
    results = predict_dl_anomaly(sample)
    assert len(results) == 10, f"Expected 10 results, got {len(results)}"
    detected = sum(1 for r in results if r["is_dl_anomaly"])
    print(f"  Batch (10 normal-ish rows) → {detected}/10 flagged as anomaly")

    # High-anomaly batch
    sample_attack = pd.DataFrame(
        (rng.standard_normal((10, len(cols))) * 4 + 8).astype("float32"),
        columns=cols,
    )
    results_attack = predict_dl_anomaly(sample_attack)
    detected_attack = sum(1 for r in results_attack if r["is_dl_anomaly"])
    print(f"  Batch (10 attack-like rows)  → {detected_attack}/10 flagged as anomaly")

    api_status = PASS if detected_attack >= detected else FAIL
    print(f"  Attack rows more flagged than normal: {api_status}")

    os.remove(tmp)


def main():
    print(f"\n{'='*62}")
    print("  DL ANOMALY PIPELINE — INTEGRATION TEST")
    print(f"{'='*62}")

    df, cols = make_dataset()
    print(f"Dataset: {len(df)} rows × {len(cols)} features")
    print(f"Classes: {df['Label'].value_counts().to_dict()}")

    results = {}

    # 1. Dense Autoencoder
    pipe_ae, m_ae = run_arch_test("autoencoder", df, cols, epochs=25)
    results["autoencoder"] = m_ae

    # 2. Variational Autoencoder
    pipe_vae, m_vae = run_arch_test("vae", df, cols, epochs=25, beta=0.5)
    results["vae"] = m_vae

    # 3. LSTM Autoencoder
    pipe_lstm, m_lstm = run_arch_test("lstm_autoencoder", df, cols, epochs=15, seq_len=5)
    results["lstm_autoencoder"] = m_lstm

    # 4. Inference API
    run_inference_api_test(pipe_vae, df, cols)

    # Summary
    print(f"\n{'='*62}")
    print("  SUMMARY")
    print(f"{'='*62}")
    print(f"  {'Architecture':<22} {'F1':>8} {'AUC-ROC':>10} {'Precision':>12} {'Recall':>10}")
    print(f"  {'-'*62}")
    for arch, m in results.items():
        print(f"  {arch:<22} {m['f1']:>8.4f} {m['auc_roc']:>10.4f} {m['precision']:>12.4f} {m['recall']:>10.4f}")
    print(f"{'='*62}")
    print(f"\n  {PASS} All tests completed.\n")


if __name__ == "__main__":
    main()
