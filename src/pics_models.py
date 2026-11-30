import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PICSObservableNet(nn.Module):
    """
    Level 1 Model: Predicts Macroscopic Observables:
    - Active peak count (1)
    - CIE 1931 chromaticity x, y (2)
    - Photon energy centroid (1)
    - 16-band photon energy partition (16)
    Total output = 20 dims
    """
    def __init__(self, in_features=26, out_dim=20):
        super(PICSObservableNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.SiLU(),
            nn.LayerNorm(64),
            nn.Dropout(0.1),
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.LayerNorm(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim)
        )

    def forward(self, x):
        return self.net(x)


class PICSGeneratorNet(nn.Module):
    """
    Level 2 Physics-Informed CNN (PI-CNN) Spectral Generator:
    Maps 26-dim atomic & quantum descriptors f_Z -> 1D visible spectrum I_hat(lambda) in R^2280.

    Architecture combines:
    1. Train-only Periodic Kernel Attention over homologous element shells (registered strictly per fold).
    2. Differentiable 1D Spectral Coordinate Shift Field (via F.grid_sample) to model Z_eff / ionization energy shifts.
    3. Residual 1D Convolutional Upsampler (LayerNorm + GELU + ConvTranspose1d + Conv1d) refining spectral envelopes
       and enforcing sparse, zero-baseline emission lines (eliminating Softplus/BatchNorm flat-floor mode collapse).
    """
    def __init__(self, in_features=26, out_dim=2280):
        super(PICSGeneratorNet, self).__init__()
        self.out_dim = out_dim

        # Metric projection for periodic kernel attention across electron shell similarity
        self.key_proj = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32)
        )
        # Learnable inverse temperature (sharpness) and shift prediction
        self.log_temp = nn.Parameter(torch.tensor(math.log(6.0)))
        self.shift_head = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Tanh()  # Bounded normalized shift in [-0.03, +0.03] (~ +/- 5.7 nm)
        )

        # Residual 1D ConvTranspose upsampler for envelope modulation & additive fine lines
        self.fc_in = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 16 * 285),
            nn.GELU()
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose1d(16, 16, kernel_size=4, stride=2, padding=1),  # 570
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=5, padding=2),
            nn.GELU()
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose1d(16, 12, kernel_size=4, stride=2, padding=1),  # 1140
            nn.GELU(),
            nn.Conv1d(12, 12, kernel_size=5, padding=2),
            nn.GELU()
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose1d(12, 8, kernel_size=4, stride=2, padding=1),   # 2280
            nn.GELU(),
            nn.Conv1d(8, 8, kernel_size=5, padding=2),
            nn.GELU()
        )

        # Two heads: envelope gain gate & sparse additive lines
        self.gate_conv = nn.Conv1d(8, 1, kernel_size=7, padding=3)
        self.res_conv = nn.Conv1d(8, 1, kernel_size=5, padding=2)

        # Learnable baseline noise threshold (keeps background strictly 0.0)
        self.baseline_thresh = nn.Parameter(torch.tensor(0.015))

        # Buffers to hold train-only prototype bank inside each CV fold (or full library when exported)
        self.register_buffer("proto_X", torch.zeros(1, in_features))
        self.register_buffer("proto_S", torch.zeros(1, out_dim))
        self.register_buffer("has_prototypes", torch.tensor(0, dtype=torch.uint8))

        # Fixed [-1, 1] 1D coordinate grid for differentiable spectral shifting
        grid_x = torch.linspace(-1.0, 1.0, out_dim).view(1, 1, out_dim, 1)
        grid_y = torch.zeros_like(grid_x)
        self.register_buffer("base_grid", torch.cat([grid_x, grid_y], dim=-1))  # (1, 1, 2280, 2)

    def set_prototypes(self, X_train_tensor, S_train_tensor):
        """Registers train-split reference bank cleanly on model device."""
        dev = next(self.parameters()).device
        self.proto_X = X_train_tensor.detach().to(dev)
        self.proto_S = S_train_tensor.detach().to(dev)
        self.has_prototypes = torch.tensor(1, dtype=torch.uint8, device=dev)

    def forward(self, x, leave_one_out_idx=None):
        batch_size = x.size(0)

        # Branch A: 1D CNN Upsampler Features
        h = self.fc_in(x).view(batch_size, 16, 285)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)  # (batch, 8, 2280)

        gain = torch.sigmoid(self.gate_conv(h)).squeeze(1) * 1.5  # [0, 1.5]
        res_lines = F.relu(self.res_conv(h).squeeze(1))           # >= 0

        if int(self.has_prototypes.item()) == 1 and self.proto_X.size(0) > 1:
            # Periodic Kernel Attention over training-set shells
            q_emb = F.normalize(self.key_proj(x), p=2, dim=-1)             # (B, 32)
            k_emb = F.normalize(self.key_proj(self.proto_X), p=2, dim=-1)  # (N_tr, 32)
            temp = torch.clamp(torch.exp(self.log_temp), min=1.0, max=30.0)
            logits = torch.matmul(q_emb, k_emb.t()) * temp                 # (B, N_tr)

            # During training, mask self-prototype so network cannot trivially copy identical training row!
            if leave_one_out_idx is not None:
                mask = torch.ones_like(logits)
                mask[torch.arange(batch_size, device=x.device), leave_one_out_idx] = 0.0
                logits = logits.masked_fill(mask == 0, -1e9)

            # Top-k sparse softmax (k=4 closest homologous elements) prevents blurring across unrelated blocks
            k_top = min(4, logits.size(1))
            top_vals, top_idx = torch.topk(logits, k=k_top, dim=-1)
            sparse_weights = torch.zeros_like(logits)
            sparse_weights.scatter_(1, top_idx, F.softmax(top_vals, dim=-1))
            proto_spec = torch.matmul(sparse_weights, self.proto_S)  # (B, 2280)

            # Differentiable wavelength shift modeling ionization / Z_eff screening displacement
            delta_x = self.shift_head(x) * 0.025  # max +/- ~4.7 nm shift across 380 nm band
            grid = self.base_grid.expand(batch_size, -1, -1, -1).clone()
            grid[..., 0] = grid[..., 0] - delta_x.view(batch_size, 1, 1)
            shifted_proto = F.grid_sample(
                proto_spec.view(batch_size, 1, 1, self.out_dim),
                grid,
                mode='bilinear',
                padding_mode='zeros',
                align_corners=True
            ).view(batch_size, self.out_dim)

            raw_out = gain * shifted_proto + 0.35 * res_lines
        else:
            raw_out = res_lines

        # Enforce zero-baseline sparsity gate cleanly
        thresh = torch.clamp(self.baseline_thresh, min=0.005, max=0.08)
        out = F.relu(raw_out - thresh)
        return out

    @torch.no_grad()
    def predict_clean(self, x):
        """
        Inference helper that guarantees strictly zeroed baseline noise floor and
        normalized relative peak intensity in [0, 1].
        """
        self.eval()
        raw = self.forward(x).cpu().numpy()
        out = np.zeros_like(raw)
        for i in range(len(raw)):
            row = raw[i]
            # Suppress negligible low pedestal < 2% of peak
            peak = float(np.max(row))
            if peak > 1e-8:
                row = np.maximum(0.0, row - 0.02 * peak)
                new_peak = float(np.max(row))
                if new_peak > 1e-8:
                    row = row / new_peak
            out[i] = row
        return out


class PICSEncoderNet(nn.Module):
    """
    Inverse & Bidirectional Model: Maps 1D spectrum I(lambda) -> Latent Physics Embedding z_Z (32 dims).
    Constructs a 3-scale Gaussian representation internally (sigma = 1.0, 4.0, 10.0 bins)
    so retrieval remains robust under Voigt broadening, thermal shift, and white noise.
    """
    def __init__(self, in_channels=3, latent_dim=32):
        super(PICSEncoderNet, self).__init__()
        self.in_channels = in_channels

        # Precompute fixed multi-scale Gaussian smoothing kernels (sigma = 1.5, 5.0, 12.0 bins)
        self.sigmas = [1.5, 5.0, 12.0]
        for idx, s in enumerate(self.sigmas):
            radius = int(round(3 * s))
            gx = torch.arange(-radius, radius + 1, dtype=torch.float32)
            ker = torch.exp(-0.5 * (gx / s) ** 2)
            ker = ker / torch.sum(ker)
            self.register_buffer(f"gk_{idx}", ker.view(1, 1, -1))
            setattr(self, f"pad_{idx}", radius)

        self.conv_net = nn.Sequential(
            nn.Conv1d(in_channels, 24, kernel_size=9, stride=2, padding=4),   # 1140
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.MaxPool1d(2),                                                  # 570

            nn.Conv1d(24, 48, kernel_size=7, stride=2, padding=3),            # 285
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.MaxPool1d(2),                                                  # 142

            nn.Conv1d(48, 96, kernel_size=5, stride=2, padding=2),            # 71
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),                                         # 16

            nn.Flatten(),
            nn.Linear(96 * 16, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Linear(160, latent_dim)
        )
        self.z_head = nn.Linear(latent_dim, 1)
        self.prop_head = nn.Linear(latent_dim, 26)

    def _make_multiscale_input(self, spec_2d):
        # spec_2d: (batch, 1, 2280)
        channels = []
        for idx in range(len(self.sigmas)):
            ker = getattr(self, f"gk_{idx}")
            pad = getattr(self, f"pad_{idx}")
            sm = F.conv1d(spec_2d, ker, padding=pad)
            # L2-normalize each scale channel per sample for amplitude/broadening invariance
            norm = torch.sqrt(torch.sum(sm ** 2, dim=-1, keepdim=True) + 1e-8)
            channels.append(sm / norm)
        return torch.cat(channels, dim=1)  # (batch, 3, 2280)

    def forward(self, spec):
        if spec.dim() == 2:
            spec = spec.unsqueeze(1)
        if spec.size(1) == 1 and self.in_channels == 3:
            spec_ms = self._make_multiscale_input(spec)
        else:
            spec_ms = spec

        z = self.conv_net(spec_ms)
        z_norm = F.normalize(z, p=2, dim=-1)
        pred_z = self.z_head(z)
        pred_props = self.prop_head(z)
        return {
            'latent': z,
            'latent_norm': z_norm,
            'pred_z': pred_z.squeeze(-1),
            'pred_props': pred_props
        }


# Need numpy inside predict_clean
import numpy as np
