"""
dl_anomaly/pipeline.py
======================
End-to-end Deep Learning anomaly detection pipeline.

Stages
------
1. Preprocessing   — Standard scaling, NaN/Inf cleaning, column alignment
2. Training        — Train Autoencoder or VAE on BENIGN (normal) traffic only
3. Threshold       — Compute anomaly threshold from validation errors (95th-pct)
4. Inference       — Score new samples; flag if score > threshold
5. Serialization   — Save/load entire pipeline (scaler + model + threshold) as .pt bundle

Supported architectures: 'autoencoder', 'vae', 'lstm_autoencoder'
"""

from __future__ import annotations

import os
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from dl_anomaly.models import DenseAutoencoder, VariationalAutoencoder, LSTMAutoencoder

logger = logging.getLogger(__name__)

# Supported architecture strings
ArchType = Literal["autoencoder", "vae", "lstm_autoencoder"]

# ─────────────────────────────────────────────────────────────────────────────
# Label-column candidates (same as the rest of the pipeline)
# ─────────────────────────────────────────────────────────────────────────────
_LABEL_COLS = [
    "Label", "label", "Class", "class",
    "attack_cat", "Attack", "ClassLabel", "attack_type",
]


# ─────────────────────────────────────────────────────────────────────────────
# Helper — detect device
# ─────────────────────────────────────────────────────────────────────────────
def _get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        logger.info(f"[DL] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        logger.info("[DL] Using CPU (no CUDA detected)")
    return dev


# ─────────────────────────────────────────────────────────────────────────────
# Sliding-window helper for LSTM
# ─────────────────────────────────────────────────────────────────────────────
def _make_sequences(X: np.ndarray, seq_len: int) -> np.ndarray:
    """
    Reshape (N, F) → (N - seq_len + 1, seq_len, F) using a sliding window.
    """
    n, f = X.shape
    seqs = np.stack([X[i:i + seq_len] for i in range(n - seq_len + 1)])
    return seqs  # (n_seqs, seq_len, f)


# ─────────────────────────────────────────────────────────────────────────────
# DL Anomaly Pipeline
# ─────────────────────────────────────────────────────────────────────────────
class DLAnomalyPipeline:
    """
    Complete DL anomaly detection pipeline.

    Parameters
    ----------
    arch           : 'autoencoder' | 'vae' | 'lstm_autoencoder'
    hidden_dims    : hidden layer sizes for encoder (Dense/VAE only)
    latent_dim     : bottleneck dimension
    beta           : KL weight for VAE
    seq_len        : sequence length for LSTM (ignored for Dense/VAE)
    dropout        : dropout rate
    threshold_pct  : percentile of normal-sample errors used as anomaly threshold
    device         : 'auto', 'cuda', or 'cpu'
    """

    def __init__(
        self,
        arch: ArchType = "vae",
        hidden_dims: list[int] | None = None,
        latent_dim: int = 32,
        beta: float = 1.0,
        seq_len: int = 10,
        dropout: float = 0.2,
        threshold_pct: float = 95.0,
        device: str = "auto",
    ):
        self.arch          = arch
        self.hidden_dims   = hidden_dims or [256, 128]
        self.latent_dim    = latent_dim
        self.beta          = beta
        self.seq_len       = seq_len
        self.dropout       = dropout
        self.threshold_pct = threshold_pct

        # These are set after fit()
        self.scaler: Optional[MinMaxScaler] = None
        self.model:  Optional[nn.Module]      = None
        self.threshold: float                 = 0.0
        self.feature_columns: List[str]       = []
        self.input_dim: int                   = 0
        self.is_fitted: bool                  = False

        if device == "auto":
            self.device = _get_device()
        else:
            self.device = torch.device(device)

    # ──────────────────────────────────────────────────────────────────────
    # Internal: build model
    # ──────────────────────────────────────────────────────────────────────
    def _build_model(self) -> nn.Module:
        if self.arch == "autoencoder":
            return DenseAutoencoder(
                input_dim=self.input_dim,
                hidden_dims=self.hidden_dims,
                latent_dim=self.latent_dim,
                dropout=self.dropout,
            )
        elif self.arch == "vae":
            return VariationalAutoencoder(
                input_dim=self.input_dim,
                hidden_dims=self.hidden_dims,
                latent_dim=self.latent_dim,
                beta=self.beta,
                dropout=self.dropout,
            )
        elif self.arch == "lstm_autoencoder":
            return LSTMAutoencoder(
                input_dim=self.input_dim,
                hidden_dim=self.hidden_dims[0] if self.hidden_dims else 64,
                num_layers=2,
                latent_dim=self.latent_dim,
                dropout=self.dropout,
            )
        else:
            raise ValueError(f"Unknown architecture: {self.arch!r}. Choose from: autoencoder, vae, lstm_autoencoder")

    # ──────────────────────────────────────────────────────────────────────
    # Internal: preprocessing
    # ──────────────────────────────────────────────────────────────────────
    def _preprocess_df(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Drop labels, non-numeric cols, align features, scale."""
        df = df.copy()

        # Drop label columns
        drop = [c for c in _LABEL_COLS if c in df.columns]
        if drop:
            df = df.drop(columns=drop)

        # Force everything to numeric (crucial for consistency)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Drop columns that are entirely NaN after conversion
        df = df.dropna(axis=1, how='all')

        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

        return df.values.astype(np.float32), list(df.columns)

    def _align_to_features(self, X: np.ndarray, cols: List[str]) -> np.ndarray:
        """Align inference input to training feature columns."""
        df = pd.DataFrame(X, columns=cols)
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0.0
        df = df[self.feature_columns]
        return df.values.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────
    # Internal: training loop
    # ──────────────────────────────────────────────────────────────────────
    def _train_loop(
        self,
        tensor_data: torch.Tensor,
        epochs: int,
        batch_size: int,
        lr: float,
        val_tensor: Optional[torch.Tensor] = None,
    ) -> List[float]:
        """Core training loop; returns list of epoch losses."""
        dataset    = TensorDataset(tensor_data)
        loader     = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        optimizer  = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        losses: List[float] = []
        best_val_loss = float("inf")
        best_state    = None

        self.model.train()
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()

                if self.arch == "vae":
                    x_hat, mu, logvar = self.model(batch)
                    loss = self.model.loss(batch, x_hat, mu, logvar)
                elif self.arch == "lstm_autoencoder":
                    x_hat, _ = self.model(batch)
                    loss = nn.functional.mse_loss(x_hat, batch)
                else:  # autoencoder
                    x_hat, _ = self.model(batch)
                    loss = nn.functional.mse_loss(x_hat, batch)

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            losses.append(avg_loss)

            # Validation
            val_loss = avg_loss
            if val_tensor is not None:
                self.model.eval()
                val_loss_total = 0.0
                n_batches = 0
                with torch.no_grad():
                    for i in range(0, len(val_tensor), batch_size):
                        vb = val_tensor[i:i+batch_size].to(self.device)
                        if self.arch == "vae":
                            xh, mu, lv = self.model(vb)
                            batch_loss = self.model.loss(vb, xh, mu, lv).item()
                        else:
                            xh, _ = self.model(vb)
                            batch_loss = nn.functional.mse_loss(xh, vb).item()
                        val_loss_total += batch_loss
                        n_batches += 1
                val_loss = val_loss_total / max(1, n_batches)
                self.model.train()

            scheduler.step(val_loss)

            # Keep best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

            if epoch % max(1, epochs // 10) == 0 or epoch == epochs:
                elapsed = time.time() - t0
                lr_now = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"    Epoch {epoch:>4}/{epochs} | "
                    f"train_loss={avg_loss:.6f} | "
                    f"val_loss={val_loss:.6f} | "
                    f"lr={lr_now:.2e} | "
                    f"elapsed={elapsed:.1f}s"
                )

        # Restore best
        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info(f"    [✓] Restored best model (val_loss={best_val_loss:.6f})")

        self.model.eval()
        return losses

    # ──────────────────────────────────────────────────────────────────────
    # Public: fit
    # ──────────────────────────────────────────────────────────────────────
    def fit(
        self,
        df: pd.DataFrame,
        label_col: Optional[str] = None,
        normal_label: str = "BENIGN",
        epochs: int = 50,
        batch_size: int = 512,
        lr: float = 1e-3,
        val_split: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Fit the DL anomaly pipeline on a dataset.

        Parameters
        ----------
        df           : Full dataset DataFrame (may include labels)
        label_col    : Name of label column; auto-detected if None
        normal_label : Value used in label_col to identify BENIGN rows
        epochs       : Training epochs
        batch_size   : Mini-batch size
        lr           : Initial learning rate
        val_split    : Fraction of normal data held out as validation

        Returns
        -------
        dict with training metadata and final threshold
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"  DL Anomaly Pipeline  [{self.arch.upper()}]")
        logger.info(f"{'='*60}")

        # ── Find label column ──
        if label_col is None:
            for c in _LABEL_COLS:
                if c in df.columns:
                    label_col = c
                    break

        # ── Extract BENIGN rows for training ──
        if label_col and label_col in df.columns:
            labels = df[label_col].astype(str).str.strip()
            normal_mask = labels.str.upper() == normal_label.upper()
            df_normal = df[normal_mask].copy()
            n_normal  = len(df_normal)
            n_total   = len(df)
            logger.info(f"  BENIGN rows: {n_normal:,} / {n_total:,} ({100*n_normal/max(n_total,1):.1f}%)")
        else:
            logger.warning("  No label column found — training on ALL data (unsupervised).")
            df_normal = df.copy()

        if len(df_normal) < 100:
            raise ValueError(f"Too few BENIGN samples ({len(df_normal)}). Need at least 100.")

        # ── Preprocess ──
        X_raw, feature_cols = self._preprocess_df(df_normal)
        self.feature_columns = feature_cols
        self.input_dim       = X_raw.shape[1]

        logger.info(f"  Features: {self.input_dim}  |  Arch: {self.arch}  |  Device: {self.device}")

        # ── Fit scaler ──
        self.scaler = MinMaxScaler()
        X_scaled   = self.scaler.fit_transform(X_raw).astype(np.float32)

        # ── Train / val split ──
        if self.arch == "lstm_autoencoder":
            n_val = max(1, int(len(X_scaled) * val_split))
            trn_idx = np.arange(len(X_scaled) - n_val)
            val_idx = np.arange(len(X_scaled) - n_val, len(X_scaled))
        else:
            n_val   = max(1, int(len(X_scaled) * val_split))
            idx     = np.random.default_rng(42).permutation(len(X_scaled))
            val_idx = idx[:n_val]
            trn_idx = idx[n_val:]

        X_train = X_scaled[trn_idx]
        X_val   = X_scaled[val_idx]

        logger.info(f"  Train: {len(X_train):,}  |  Val: {len(X_val):,}")

        # ── LSTM: convert to sequences ──
        if self.arch == "lstm_autoencoder":
            X_train_seq = _make_sequences(X_train, self.seq_len)
            X_val_seq   = _make_sequences(X_val,   self.seq_len)
            train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
            val_tensor   = torch.tensor(X_val_seq,   dtype=torch.float32)
        else:
            train_tensor = torch.tensor(X_train, dtype=torch.float32)
            val_tensor   = torch.tensor(X_val,   dtype=torch.float32)

        # ── Build & train model ──
        self.model = self._build_model().to(self.device)
        n_params   = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"  Model parameters: {n_params:,}")

        losses = self._train_loop(
            train_tensor, epochs=epochs, batch_size=batch_size, lr=lr, val_tensor=val_tensor
        )

        # ── Compute threshold on validation set ──
        self.model.eval()
        val_errors_list = []
        with torch.no_grad():
            for i in range(0, len(val_tensor), batch_size):
                vb = val_tensor[i:i+batch_size].to(self.device)
                err = self.model.reconstruction_error(vb).cpu().numpy()
                val_errors_list.append(err)
        val_errors = np.concatenate(val_errors_list)
        self.threshold = float(np.percentile(val_errors, self.threshold_pct))
        logger.info(f"  Threshold (p{self.threshold_pct:.0f}): {self.threshold:.6f}")
        logger.info(f"  Val error mean={val_errors.mean():.6f}  std={val_errors.std():.6f}")

        self.is_fitted = True

        return {
            "arch":            self.arch,
            "input_dim":       self.input_dim,
            "n_params":        n_params,
            "n_train":         len(X_train),
            "n_val":           len(X_val),
            "final_train_loss":losses[-1] if losses else None,
            "threshold":       self.threshold,
            "threshold_pct":   self.threshold_pct,
            "device":          str(self.device),
            "feature_columns": self.feature_columns,
        }

    # ──────────────────────────────────────────────────────────────────────
    # Public: predict
    # ──────────────────────────────────────────────────────────────────────
    def predict(
        self,
        data: Union[pd.DataFrame, np.ndarray, dict, List[dict]],
        batch_size: int = 4096,
    ) -> Dict[str, np.ndarray]:
        """
        Score input data for anomalies.

        Returns
        -------
        dict with keys:
          'dl_anomaly_score'  — float array, higher = more anomalous
          'is_dl_anomaly'     — bool array, True if score > threshold
          'dl_confidence'     — 0–1 normalised score (sigmoid scaled)
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline not fitted. Call fit() or load() first.")

        # ── Convert input to numpy ──
        if isinstance(data, dict):
            data = [data]
        if isinstance(data, list):
            data = pd.DataFrame(data)
        if isinstance(data, pd.DataFrame):
            X_raw, in_cols = self._preprocess_df(data)
            X_raw = self._align_to_features(X_raw, in_cols)
        else:
            X_raw = data.astype(np.float32)

        X_scaled = self.scaler.transform(X_raw).astype(np.float32)

        # ── LSTM: sequences ──
        if self.arch == "lstm_autoencoder":
            n = X_scaled.shape[0]
            if n < self.seq_len:
                # Pad with zeros if too few rows
                pad = np.zeros((self.seq_len - n, X_scaled.shape[1]), dtype=np.float32)
                X_scaled = np.vstack([X_scaled, pad])
            seqs   = _make_sequences(X_scaled, self.seq_len)
            tensor = torch.tensor(seqs, dtype=torch.float32).to(self.device)
        else:
            tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        self.model.eval()
        errors_list = []
        with torch.no_grad():
            for i in range(0, len(tensor), batch_size):
                batch = tensor[i:i+batch_size]
                err = self.model.reconstruction_error(batch).cpu().numpy()
                errors_list.append(err)
        errors = np.concatenate(errors_list)

        # For LSTM the number of outputs = n_seqs, not n_samples
        # Map back: assign each sample the error of the last sequence it appears in
        if self.arch == "lstm_autoencoder":
            n_orig = X_raw.shape[0]
            if len(errors) < n_orig:
                # Pad errors for the first (seq_len-1) samples
                errors = np.concatenate([np.full(self.seq_len - 1, errors[0]), errors])
            errors = errors[:n_orig]

        # ── Normalise to 0–1 using sigmoid centred at threshold ──
        scale = max(self.threshold, 1e-8)
        normalised = 1.0 / (1.0 + np.exp(-8.0 * (errors / scale - 1.0)))

        is_anomaly = errors > self.threshold

        return {
            "dl_anomaly_score": errors.astype(np.float32),
            "is_dl_anomaly":    is_anomaly,
            "dl_confidence":    normalised.astype(np.float32),
        }

    # ──────────────────────────────────────────────────────────────────────
    # Public: evaluate
    # ──────────────────────────────────────────────────────────────────────
    def evaluate(self, df: pd.DataFrame, label_col: Optional[str] = None, normal_label: str = "BENIGN") -> Dict[str, Any]:
        """
        Evaluate anomaly detection on a labelled test DataFrame.

        Returns precision, recall, F1, AUC-ROC.
        """
        from sklearn.metrics import (
            precision_score, recall_score, f1_score,
            roc_auc_score, confusion_matrix, classification_report,
        )

        if label_col is None:
            for c in _LABEL_COLS:
                if c in df.columns:
                    label_col = c
                    break

        if label_col is None or label_col not in df.columns:
            raise ValueError("No label column found for evaluation.")

        labels_raw = df[label_col].astype(str).str.strip().str.upper()
        y_true = (labels_raw != normal_label.upper()).astype(int)

        preds = self.predict(df)
        scores    = preds["dl_anomaly_score"]
        y_pred    = preds["is_dl_anomaly"].astype(int)

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y_true, scores)
        except Exception:
            auc = 0.0

        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=["BENIGN", "ANOMALY"], zero_division=0)

        return {
            "precision": round(prec, 4),
            "recall":    round(rec, 4),
            "f1":        round(f1, 4),
            "auc_roc":   round(auc, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "threshold": self.threshold,
            "n_anomalies_detected": int(y_pred.sum()),
            "n_true_attacks": int(y_true.sum()),
        }

    # ──────────────────────────────────────────────────────────────────────
    # Serialization
    # ──────────────────────────────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        """Save entire pipeline to a .pt bundle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "arch":            self.arch,
            "hidden_dims":     self.hidden_dims,
            "latent_dim":      self.latent_dim,
            "beta":            self.beta,
            "seq_len":         self.seq_len,
            "dropout":         self.dropout,
            "threshold_pct":   self.threshold_pct,
            "threshold":       self.threshold,
            "input_dim":       self.input_dim,
            "feature_columns": self.feature_columns,
            "scaler_min":      self.scaler.data_min_.tolist() if hasattr(self.scaler, "data_min_") else None,
            "scaler_max":      self.scaler.data_max_.tolist() if hasattr(self.scaler, "data_max_") else None,
            "scaler_scale":    self.scaler.scale_.tolist() if hasattr(self.scaler, "scale_") else None,
            "scaler_min_offset": self.scaler.min_.tolist() if hasattr(self.scaler, "min_") else None,
            "scaler_mean":     self.scaler.mean_.tolist() if hasattr(self.scaler, "mean_") else None,
            "scaler_var":      self.scaler.var_.tolist()  if hasattr(self.scaler, "var_") else None,
            "model_state":     self.model.state_dict()    if self.model else None,
        }
        torch.save(bundle, path)
        size_mb = path.stat().st_size / 1_048_576
        logger.info(f"[DL] Pipeline saved → {path}  ({size_mb:.2f} MB)")

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "DLAnomalyPipeline":
        """Load a saved pipeline bundle."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"DL anomaly pipeline not found: {path}")

        bundle = torch.load(path, map_location="cpu", weights_only=False)

        pipe = cls(
            arch          = bundle["arch"],
            hidden_dims   = bundle["hidden_dims"],
            latent_dim    = bundle["latent_dim"],
            beta          = bundle.get("beta", 1.0),
            seq_len       = bundle.get("seq_len", 10),
            dropout       = bundle.get("dropout", 0.2),
            threshold_pct = bundle.get("threshold_pct", 95.0),
            device        = device,
        )
        pipe.threshold       = bundle["threshold"]
        pipe.input_dim       = bundle["input_dim"]
        pipe.feature_columns = bundle["feature_columns"]

        # Restore scaler
        if bundle.get("scaler_min") is not None:
            pipe.scaler = MinMaxScaler()
            pipe.scaler.data_min_ = np.array(bundle["scaler_min"], dtype=np.float64)
            pipe.scaler.data_max_ = np.array(bundle["scaler_max"], dtype=np.float64)
            pipe.scaler.scale_ = np.array(bundle["scaler_scale"], dtype=np.float64)
            pipe.scaler.min_ = np.array(bundle["scaler_min_offset"], dtype=np.float64)
            pipe.scaler.n_features_in_ = len(pipe.scaler.data_min_)
        elif bundle.get("scaler_mean") is not None:
            pipe.scaler = StandardScaler()
            pipe.scaler.mean_ = np.array(bundle["scaler_mean"], dtype=np.float64)
            pipe.scaler.var_  = np.array(bundle["scaler_var"],  dtype=np.float64)
            pipe.scaler.scale_ = np.sqrt(pipe.scaler.var_)
            pipe.scaler.n_features_in_ = len(pipe.scaler.mean_)

        # Restore model
        if bundle.get("model_state") is not None:
            pipe.model = pipe._build_model().to(pipe.device)
            pipe.model.load_state_dict(bundle["model_state"])
            pipe.model.eval()

        pipe.is_fitted = True
        logger.info(f"[DL] Pipeline loaded ← {path}  (arch={pipe.arch}, threshold={pipe.threshold:.6f})")
        return pipe
