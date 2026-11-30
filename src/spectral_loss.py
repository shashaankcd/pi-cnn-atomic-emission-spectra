import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class PICSSpectralLoss(nn.Module):
    def __init__(self, wavelengths, lambda_w1=1.0, lambda_ms=2.0, lambda_cie=5.0, lambda_sparse=0.1, device='cpu'):
        super(PICSSpectralLoss, self).__init__()
        self.wavelengths = wavelengths
        self.lambda_w1 = lambda_w1
        self.lambda_ms = lambda_ms
        self.lambda_cie = lambda_cie
        self.lambda_sparse = lambda_sparse
        self.device = device
        
        # Build Gaussian kernels for multi-scale smoothing: sigma = 1.5, 5.0, 15.0 bins
        self.sigmas = [1.5, 5.0, 15.0]
        self.gaussian_kernels = []
        for s in self.sigmas:
            radius = int(round(3 * s))
            x = np.arange(-radius, radius + 1)
            kernel = np.exp(-0.5 * (x / s)**2)
            kernel = kernel / np.sum(kernel)
            k_tensor = torch.tensor(kernel, dtype=torch.float32, device=device).view(1, 1, -1)
            self.gaussian_kernels.append((k_tensor, radius))
            
        # CIE 1931 color matching functions
        x_bar, y_bar, z_bar = self._get_cie_cmf(wavelengths)
        self.x_bar = torch.tensor(x_bar, dtype=torch.float32, device=device)
        self.y_bar = torch.tensor(y_bar, dtype=torch.float32, device=device)
        self.z_bar = torch.tensor(z_bar, dtype=torch.float32, device=device)

    def _get_cie_cmf(self, wl):
        x = 0.362 * np.exp(-0.5 * ((wl - 442.0) / 16.0)**2) + \
            1.056 * np.exp(-0.5 * ((wl - 599.8) / 37.9)**2) - \
            0.065 * np.exp(-0.5 * ((wl - 501.1) / 20.4)**2)
        y = 0.821 * np.exp(-0.5 * ((wl - 568.8) / 46.9)**2) + \
            0.286 * np.exp(-0.5 * ((wl - 530.9) / 16.3)**2)
        z = 1.217 * np.exp(-0.5 * ((wl - 437.0) / 11.8)**2) + \
            0.681 * np.exp(-0.5 * ((wl - 459.0) / 26.0)**2)
        return np.maximum(0.0, x), np.maximum(0.0, y), np.maximum(0.0, z)

    def calc_cie_xy(self, spec):
        # spec is (batch, 2280)
        X = torch.sum(spec * self.x_bar, dim=-1)
        Y = torch.sum(spec * self.y_bar, dim=-1)
        Z = torch.sum(spec * self.z_bar, dim=-1)
        denom = X + Y + Z + 1e-6
        x_coord = X / denom
        y_coord = Y / denom
        return torch.stack([x_coord, y_coord], dim=-1)

    def calc_cie_xyz_norm(self, spec):
        # Returns (x, y) chromaticity and projectively normalized XYZ tristimulus
        X = torch.sum(spec * self.x_bar, dim=-1)
        Y = torch.sum(spec * self.y_bar, dim=-1)
        Z = torch.sum(spec * self.z_bar, dim=-1)
        denom = X + Y + Z + 1e-6
        x_coord = X / denom
        y_coord = Y / denom
        xy = torch.stack([x_coord, y_coord], dim=-1)
        xyz = torch.stack([X, Y, Z], dim=-1) / denom.unsqueeze(-1)
        return xy, xyz

    def calc_wasserstein_1d(self, true_spec, pred_spec):
        # Normalize to probability distributions
        p = true_spec / (torch.sum(true_spec, dim=-1, keepdim=True) + 1e-8)
        q = pred_spec / (torch.sum(pred_spec, dim=-1, keepdim=True) + 1e-8)
        # Cumulative distribution functions
        P = torch.cumsum(p, dim=-1)
        Q = torch.cumsum(q, dim=-1)
        # 1D Earth Mover's distance is the L1 norm between CDFs
        w1 = torch.mean(torch.abs(P - Q))
        return w1

    def calc_multiscale_l1(self, true_spec, pred_spec):
        # true_spec, pred_spec: (batch, 1, 2280)
        ms_loss = 0.0
        for k_tensor, pad in self.gaussian_kernels:
            t_smooth = F.conv1d(true_spec, k_tensor, padding=pad)
            p_smooth = F.conv1d(pred_spec, k_tensor, padding=pad)
            ms_loss += torch.mean(torch.abs(t_smooth - p_smooth))
        return ms_loss

    def forward(self, pred_spec, true_spec):
        # pred_spec, true_spec: (batch, 2280)
        # Ensure non-negative
        pred_clamped = torch.relu(pred_spec)
        
        # 1. 1D Wasserstein distance
        w1_loss = self.calc_wasserstein_1d(true_spec, pred_clamped)
        
        # 2. Multi-Scale Smoothing Loss
        t_3d = true_spec.unsqueeze(1)
        p_3d = pred_clamped.unsqueeze(1)
        ms_loss = self.calc_multiscale_l1(t_3d, p_3d)
        
        # 3. Differentiable Normalized Projective CIE 1931 Colour Loss
        cie_true_xy, xyz_true_norm = self.calc_cie_xyz_norm(true_spec)
        cie_pred_xy, xyz_pred_norm = self.calc_cie_xyz_norm(pred_clamped)
        cie_xy_loss = torch.mean(torch.sum((cie_true_xy - cie_pred_xy)**2, dim=-1))
        cie_xyz_loss = torch.mean(torch.sum((xyz_true_norm - xyz_pred_norm)**2, dim=-1))
        cie_loss = cie_xy_loss + 0.5 * cie_xyz_loss
        
        # 4. Sparsity & flux preservation penalty (prevents constant background offset)
        sparse_loss = torch.mean(torch.abs(pred_clamped))
        flux_loss = torch.mean(torch.abs(torch.sum(pred_clamped, dim=-1) - torch.sum(true_spec, dim=-1))) / 2280.0

        total_loss = (self.lambda_w1 * w1_loss +
                      self.lambda_ms * ms_loss +
                      self.lambda_cie * cie_loss +
                      self.lambda_sparse * sparse_loss +
                      2.0 * flux_loss)

        return {
            'total_loss': total_loss,
            'w1_loss': w1_loss,
            'ms_loss': ms_loss,
            'cie_loss': cie_loss,
            'sparse_loss': sparse_loss
        }
