"""
dl_anomaly/models.py
====================
Deep Learning model architectures for anomaly detection.

Models
------
1. DenseAutoencoder      — Fast, tabular feature reconstruction
2. VariationalAutoencoder (VAE) — Probabilistic latent space, better anomaly scoring
3. LSTMAutoencoder       — Temporal sequence modelling (sliding window)

All models:
  • input  → latent space → reconstructed input
  • anomaly score = reconstruction error (MSE or ELBO)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dense Autoencoder (Tabular)
# ─────────────────────────────────────────────────────────────────────────────
class DenseAutoencoder(nn.Module):
    """
    Symmetric fully-connected autoencoder.

    Architecture
    ------------
    Encoder: input_dim → h1 → h2 → latent_dim
    Decoder: latent_dim → h2 → h1 → input_dim
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | None = None,
        latent_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        # ── Encoder ──
        enc_layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(dropout)]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # ── Decoder ──
        dec_layers: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(dropout)]
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE reconstruction error (no gradient)."""
        with torch.no_grad():
            x_hat, _ = self.forward(x)
            return F.mse_loss(x_hat, x, reduction="none").mean(dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Variational Autoencoder (VAE)
# ─────────────────────────────────────────────────────────────────────────────
class VAEEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(dropout)]
            prev = h
        self.shared = nn.Sequential(*layers)
        self.mu_head    = nn.Linear(prev, latent_dim)
        self.logvar_head = nn.Linear(prev, latent_dim)

    def forward(self, x):
        h = self.shared(x)
        return self.mu_head(h), self.logvar_head(h)


class VariationalAutoencoder(nn.Module):
    """
    VAE with reparameterisation trick.
    Loss = Reconstruction loss + β·KL divergence (β-VAE).

    Anomaly score = reconstruction error + KL(q(z|x)||p(z))
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | None = None,
        latent_dim: int = 32,
        beta: float = 1.0,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]
        self.beta = beta
        self.latent_dim = latent_dim

        self.encoder = VAEEncoder(input_dim, hidden_dims, latent_dim, dropout)

        # Decoder
        dec_layers: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.LeakyReLU(0.2), nn.Dropout(dropout)]
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        z = self.reparameterise(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar

    def loss(self, x: torch.Tensor, x_hat: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """β-VAE ELBO loss (mean over batch)."""
        recon_loss = F.mse_loss(x_hat, x, reduction="none").sum(dim=1).mean()
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        return recon_loss + self.beta * kl_loss

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample anomaly score = recon MSE + KL term (no gradient)."""
        with torch.no_grad():
            mu, logvar = self.encoder(x)
            z = mu                              # use mean for deterministic inference
            x_hat = self.decoder(z)
            recon = F.mse_loss(x_hat, x, reduction="none").sum(dim=1)
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            return recon + self.beta * kl


# ─────────────────────────────────────────────────────────────────────────────
# 3. LSTM Autoencoder (Temporal Sequences)
# ─────────────────────────────────────────────────────────────────────────────
class LSTMAutoencoder(nn.Module):
    """
    Sequence-to-sequence LSTM autoencoder.

    Input shape : (batch, seq_len, input_dim)
    Output shape: (batch, seq_len, input_dim)  — reconstructed sequence

    Anomaly score = mean MSE across time steps.

    Used for sliding-window streaming detection.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        latent_dim: int = 32,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.latent_dim = latent_dim

        # Encoder LSTM
        self.encoder_lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.encoder_fc = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.decoder_fc   = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.output_fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor):
        """
        x: (batch, seq_len, input_dim)
        """
        batch_size, seq_len, _ = x.shape

        # Encode
        enc_out, (h_n, c_n) = self.encoder_lstm(x)
        # Use last hidden state → bottleneck
        z = self.encoder_fc(enc_out[:, -1, :])          # (batch, latent_dim)

        # Decode: repeat latent vector across sequence length
        dec_in = self.decoder_fc(z).unsqueeze(1).repeat(1, seq_len, 1)  # (batch, seq_len, hidden_dim)
        dec_out, _ = self.decoder_lstm(dec_in)
        x_hat = self.output_fc(dec_out)                 # (batch, seq_len, input_dim)
        return x_hat, z

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample mean MSE over time steps (no gradient)."""
        with torch.no_grad():
            x_hat, _ = self.forward(x)
            return F.mse_loss(x_hat, x, reduction="none").mean(dim=(1, 2))
