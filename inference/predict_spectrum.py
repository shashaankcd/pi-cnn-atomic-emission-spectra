#!/usr/bin/env python3
"""
Physics-Informed CNN (PI-CNN) Atomic Emission Spectrum Predictor
Open-Source Inference CLI for Empirical Validation and Statistical Higher-Order Extrapolation.

Usage:
    python predict_spectrum.py --Z 85
    python predict_spectrum.py --Z 150 --output_dir ./examples
    python predict_spectrum.py --Z 65 --checkpoint ../checkpoints/pi_cnn_emission_spectra_checkpoint.pt
"""

import os
import csv
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


# ==============================================================================
# STANDALONE MODEL DEFINITION (Self-Contained — Zero External Code Imports)
# ==============================================================================
class PICNNSpectralGenerator(nn.Module):
    """
    Standalone definition matching PICSGeneratorNet for zero-dependency open-source inference.
    """
    def __init__(self, in_features=26, out_dim=2280):
        super().__init__()
        self.out_dim = out_dim

        self.key_proj = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32)
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(6.0)))
        self.shift_head = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Tanh()
        )

        self.fc_in = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 16 * 285),
            nn.GELU()
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose1d(16, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=5, padding=2),
            nn.GELU()
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose1d(16, 12, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(12, 12, kernel_size=5, padding=2),
            nn.GELU()
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose1d(12, 8, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(8, 8, kernel_size=5, padding=2),
            nn.GELU()
        )

        self.gate_conv = nn.Conv1d(8, 1, kernel_size=7, padding=3)
        self.res_conv = nn.Conv1d(8, 1, kernel_size=5, padding=2)
        self.baseline_thresh = nn.Parameter(torch.tensor(0.015))

        self.register_buffer("proto_X", torch.zeros(1, in_features))
        self.register_buffer("proto_S", torch.zeros(1, out_dim))
        self.register_buffer("has_prototypes", torch.tensor(0, dtype=torch.uint8))

        grid_x = torch.linspace(-1.0, 1.0, out_dim).view(1, 1, out_dim, 1)
        grid_y = torch.zeros_like(grid_x)
        self.register_buffer("base_grid", torch.cat([grid_x, grid_y], dim=-1))

    def forward(self, x):
        batch_size = x.size(0)
        h = self.fc_in(x).view(batch_size, 16, 285)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)

        gain = torch.sigmoid(self.gate_conv(h)).squeeze(1) * 1.5
        res_lines = F.relu(self.res_conv(h).squeeze(1))

        if int(self.has_prototypes.item()) == 1 and self.proto_X.size(0) > 1:
            q_emb = F.normalize(self.key_proj(x), p=2, dim=-1)
            k_emb = F.normalize(self.key_proj(self.proto_X), p=2, dim=-1)
            temp = torch.clamp(torch.exp(self.log_temp), min=1.0, max=30.0)
            logits = torch.matmul(q_emb, k_emb.t()) * temp

            k_top = min(4, logits.size(1))
            top_vals, top_idx = torch.topk(logits, k=k_top, dim=-1)
            sparse_weights = torch.zeros_like(logits)
            sparse_weights.scatter_(1, top_idx, F.softmax(top_vals, dim=-1))
            proto_spec = torch.matmul(sparse_weights, self.proto_S)

            delta_x = self.shift_head(x) * 0.025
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

        thresh = torch.clamp(self.baseline_thresh, min=0.005, max=0.08)
        return F.relu(raw_out - thresh)

    @torch.no_grad()
    def predict_clean(self, x):
        self.eval()
        raw = self.forward(x).cpu().numpy()
        out = np.zeros_like(raw)
        for i in range(len(raw)):
            row = raw[i]
            peak = float(np.max(row))
            if peak > 1e-8:
                row = np.maximum(0.0, row - 0.02 * peak)
                new_peak = float(np.max(row))
                if new_peak > 1e-8:
                    row = row / new_peak
            out[i] = row
        return out


# ==============================================================================
# COLORIMETRY & 2D SPECTRAL BARCODE RENDERING
# ==============================================================================
def wavelength_to_rgb_array(wavelengths):
    wls = np.asarray(wavelengths, dtype=np.float32)
    rgb = np.zeros((len(wls), 3), dtype=np.float32)
    for i, w in enumerate(wls):
        if 380 <= w < 440:
            r, g, b = -(w - 440.0) / 60.0, 0.0, 1.0
        elif 440 <= w < 490:
            r, g, b = 0.0, (w - 440.0) / 50.0, 1.0
        elif 490 <= w < 510:
            r, g, b = 0.0, 1.0, -(w - 510.0) / 20.0
        elif 510 <= w < 580:
            r, g, b = (w - 510.0) / 70.0, 1.0, 0.0
        elif 580 <= w < 645:
            r, g, b = 1.0, -(w - 645.0) / 65.0, 0.0
        elif 645 <= w <= 760:
            r, g, b = 1.0, 0.0, 0.0
        else:
            r, g, b = 0.0, 0.0, 0.0

        if 380 <= w < 420:
            factor = 0.35 + 0.65 * (w - 380.0) / 40.0
        elif 420 <= w <= 690:
            factor = 1.0
        elif 690 < w <= 760:
            factor = 0.35 + 0.65 * (760.0 - w) / 70.0
        else:
            factor = 0.0

        rgb[i, 0] = (r * factor) ** 0.80 if r * factor > 0 else 0.0
        rgb[i, 1] = (g * factor) ** 0.80 if g * factor > 0 else 0.0
        rgb[i, 2] = (b * factor) ** 0.80 if b * factor > 0 else 0.0
    return rgb


def make_barcode_pil(spec_1d, wavelengths, width_px=1200, height_px=110):
    s = np.clip(spec_1d / (np.max(spec_1d) + 1e-8), 0.0, 1.0)
    s_vis = np.power(s, 0.65)
    wl_rgb = wavelength_to_rgb_array(wavelengths)
    strip = np.clip(s_vis[:, None] * wl_rgb * 255.0, 0, 255).astype(np.uint8)
    arr = np.tile(strip[None, :, :], (height_px, 1, 1))
    return Image.fromarray(arr, mode="RGB").resize((width_px, height_px), Image.Resampling.BILINEAR)


def compute_srgb_hex(spec_1d, wavelengths):
    wl_rgb = wavelength_to_rgb_array(wavelengths)
    rgb = np.sum(spec_1d[:, None] * wl_rgb, axis=0)
    m = float(np.max(rgb))
    if m > 1e-8:
        rgb /= m
    rgb = np.clip(rgb, 0.0, 1.0)
    r, g, b = int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
    return f"#{r:02X}{g:02X}{b:02X}", (r, g, b)


def render_prediction_png_pil(out_png, elem_info, wavelengths, mean_spec, lower_ci, upper_ci, hex_str, rgb_u8):
    W, H = 1600, 1050
    S = 2
    img = Image.new("RGBA", (W * S, H * S), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    def get_f(sz, bold=False):
        try:
            return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", int(sz * S))
        except Exception:
            return ImageFont.load_default()

    # Title Banner
    z = elem_info['Z']
    sym = elem_info['symbol']
    name = elem_info['name']
    dom_wl = float(wavelengths[np.argmax(mean_spec)])
    draw.text((800 * S, 35 * S), f"PI-CNN Predicted Atomic Emission Spectrum: {name} ({sym}, Z={z})",
              fill=(15, 20, 40), font=get_f(28, bold=True), anchor="mt")
    draw.text((800 * S, 76 * S),
              f"Period {elem_info['period']} | {elem_info['block']}-block | Slater Z_eff={elem_info['slater_Z_eff']} | IE1={elem_info['ionization_energy_1_eV']} eV | Peak={dom_wl:.1f} nm | Glow={hex_str}",
              fill=(65, 70, 85), font=get_f(18, bold=False), anchor="mt")

    # Top Plot Box (1D Line Spectrum + 95% CI)
    x0, y0, x1, y1 = 130, 130, 1380, 710
    draw.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=(252, 253, 255), outline=(40, 40, 40), width=2 * S)

    def mx(wl):
        return (x0 + (wl - 380.0) / 380.0 * (x1 - x0)) * S

    def my(val):
        return (y1 - (val + 0.03) / 1.15 * (y1 - y0)) * S

    for wl_t in [400, 460, 520, 580, 640, 700, 760]:
        px = mx(wl_t)
        draw.line([(px, y0 * S), (px, y1 * S)], fill=(225, 228, 234), width=S)
        draw.text((px, (y1 + 10) * S), str(wl_t), fill=(30, 30, 30), font=get_f(17), anchor="ma")
    for yt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = my(yt)
        draw.line([(x0 * S, py), (x1 * S, py)], fill=(225, 228, 234), width=S)
        draw.text(((x0 - 12) * S, py), f"{yt:.1f}", fill=(30, 30, 30), font=get_f(17), anchor="rm")

    # 95% Epistemic Confidence Ribbon
    top_pts = [(mx(w), my(min(1.10, max(-0.02, u)))) for w, u in zip(wavelengths, upper_ci)]
    bot_pts = [(mx(w), my(min(1.10, max(-0.02, l)))) for w, l in zip(reversed(wavelengths), reversed(lower_ci))]
    draw.polygon(top_pts + bot_pts, fill=(220, 20, 60, 65))

    # Mean Spectrum Curve
    line_pts = [(mx(w), my(min(1.10, max(-0.02, v)))) for w, v in zip(wavelengths, mean_spec)]
    draw.line(line_pts, fill=(205, 15, 50), width=int(2.5 * S), joint="curve")

    draw.text((755 * S, (y1 + 42) * S), "Wavelength (nm)", fill=(20, 20, 20), font=get_f(19, bold=True), anchor="ma")

    # Composite Color Swatch Card on Right
    sw_x0, sw_y0, sw_x1, sw_y1 = 1410, 180, 1565, 420
    draw.rectangle([sw_x0 * S, sw_y0 * S, sw_x1 * S, sw_y1 * S], fill=rgb_u8 + (255,), outline=(30, 30, 30), width=2 * S)
    draw.text(((sw_x0 + sw_x1) / 2 * S, (sw_y1 + 18) * S), f"Emission Glow\n{hex_str}",
              fill=(25, 25, 25), font=get_f(16, bold=True), anchor="ma")

    # Bottom 2D Glowing Spectral Barcode Strip
    bx0, by0, bx1, by1 = x0, 815, x1, 955
    barcode = make_barcode_pil(mean_spec, wavelengths, width_px=(bx1 - bx0) * S, height_px=(by1 - by0) * S)
    img.alpha_composite(barcode.convert("RGBA"), (bx0 * S, by0 * S))
    draw.rectangle([bx0 * S, by0 * S, bx1 * S, by1 * S], outline=(30, 30, 30), width=2 * S)
    draw.text(((bx0 + bx1) / 2 * S, (by0 - 14) * S), "Predicted 2D RGB Visible Emission Spectral Barcode (380 - 760 nm)",
              fill=(20, 20, 20), font=get_f(18, bold=True), anchor="md")

    final = img.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    final.save(out_png, dpi=(300, 300))


def save_spectrum_plot_and_barcode(out_png, elem_info, wavelengths, mean_spec, lower_ci, upper_ci, hex_str, rgb_u8):
    """
    Uses matplotlib if available cleanly on the host system, otherwise uses built-in high-DPI PIL renderer.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 7.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.0], width_ratios=[5.0, 1.0], hspace=0.28, wspace=0.15)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.fill_between(wavelengths, lower_ci, upper_ci, color='crimson', alpha=0.25, label='95% Epistemic CI')
        ax1.plot(wavelengths, mean_spec, color='crimson', lw=1.6, label='PI-CNN Mean Spectrum')
        ax1.set_xlim(380, 760)
        ax1.set_ylim(-0.02, 1.12)
        ax1.set_ylabel("Predicted Relative Intensity", fontweight='bold')
        ax1.set_title(
            f"PI-CNN Predicted Atomic Emission Spectrum: {elem_info['name']} ({elem_info['symbol']}, Z={elem_info['Z']})\n"
            f"Period {elem_info['period']} | {elem_info['block']}-block | Z_eff={elem_info['slater_Z_eff']} | IE1={elem_info['ionization_energy_1_eV']} eV",
            fontweight='bold'
        )
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.legend(loc='upper right')

        ax_sw = fig.add_subplot(gs[:, 1])
        rect = plt.Rectangle((0.1, 0.35), 0.8, 0.35, facecolor=[c / 255.0 for c in rgb_u8], edgecolor='black', lw=2)
        ax_sw.add_patch(rect)
        ax_sw.text(0.5, 0.25, f"Predicted Glow\n{hex_str}", ha='center', va='center', fontweight='bold')
        ax_sw.axis('off')

        ax2 = fig.add_subplot(gs[1, 0])
        barcode_arr = np.asarray(make_barcode_pil(mean_spec, wavelengths, width_px=2280, height_px=120))
        ax2.imshow(barcode_arr, aspect='auto', extent=[380, 760, 0, 1])
        ax2.set_yticks([])
        ax2.set_xlabel("Wavelength (nm)", fontweight='bold')
        ax2.set_title("Predicted 2D RGB Spectral Barcode Strip (380 - 760 nm)", fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig(out_png, dpi=300)
        plt.close()
    except Exception:
        render_prediction_png_pil(out_png, elem_info, wavelengths, mean_spec, lower_ci, upper_ci, hex_str, rgb_u8)


def main():
    parser = argparse.ArgumentParser(description="Predict visible atomic emission spectrum (380-760 nm) for any element Z=1..150.")
    parser.add_argument("--Z", type=int, required=True, help="Atomic number Z (1 to 150)")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    ckpt_repo = os.path.join(repo_root, "checkpoints", "pi_cnn_emission_spectra_checkpoint.pt")
    ckpt_local = os.path.join(script_dir, "pi_cnn_emission_spectra_checkpoint.pt")
    default_ckpt = ckpt_repo if os.path.exists(ckpt_repo) else ckpt_local

    csv_repo = os.path.join(repo_root, "data", "extended_periodic_quantum_descriptors.csv")
    csv_local = os.path.join(script_dir, "element_properties_Z1_to_Z150.csv")
    default_csv = csv_repo if os.path.exists(csv_repo) else csv_local

    parser.add_argument("--checkpoint", type=str,
                        default=default_ckpt,
                        help="Path to pi_cnn_emission_spectra_checkpoint.pt")
    parser.add_argument("--properties_csv", type=str,
                        default=default_csv,
                        help="Path to extended_periodic_quantum_descriptors.csv")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="Directory to write predicted CSV and 2D barcode PNG")
    args = parser.parse_args()

    if not (1 <= args.Z <= 150):
        raise ValueError(f"Atomic number Z={args.Z} out of supported range [1, 150].")

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    wavelengths = ckpt['wavelengths'].astype(np.float32)
    scaler_mean = ckpt['scaler_mean'].astype(np.float32)
    scaler_scale = ckpt['scaler_scale'].astype(np.float32)

    with open(args.properties_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    target_rows = [r for r in rows if int(float(r['Z'])) == args.Z]
    if not target_rows:
        raise ValueError(f"Element Z={args.Z} not found in {args.properties_csv}")
    elem_info = target_rows[0]

    feature_cols = [
        'Z', 'atomic_mass', 'period', 'group',
        'valence_s', 'valence_p', 'valence_d', 'valence_f',
        'ground_term_L', 'ground_term_S', 'ground_term_J',
        'ionization_energy_1_eV', 'ionization_energy_2_eV', 'ionization_energy_3_eV',
        'electronegativity_pauling', 'atomic_radius_pm', 'dipole_polarizability_au',
        'slater_Z_eff', 'ElectronAffinity', 'MeltingPoint', 'BoilingPoint', 'Density'
    ]
    vec = [float(elem_info[c]) for c in feature_cols]
    blk = str(elem_info['block']).strip()
    for b in ('s', 'p', 'd', 'f'):
        vec.append(1.0 if blk == b else 0.0)
    x_raw = np.array([vec], dtype=np.float32)
    x_scaled = (x_raw - scaler_mean) / scaler_scale
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=device)

    fold_preds = []
    for sd in ckpt['fold_state_dicts']:
        model = PICNNSpectralGenerator(in_features=26, out_dim=2280).to(device)
        if 'proto_X' in sd and 'proto_S' in sd:
            model.register_buffer("proto_X", torch.zeros_like(sd['proto_X'], device=device))
            model.register_buffer("proto_S", torch.zeros_like(sd['proto_S'], device=device))
        model.load_state_dict(sd)
        fold_preds.append(model.predict_clean(x_tensor)[0])

    fold_preds = np.stack(fold_preds, axis=0)
    mean_spec = np.mean(fold_preds, axis=0)
    std_spec = np.std(fold_preds, axis=0)
    pk = float(np.max(mean_spec))
    if pk > 1e-8:
        mean_spec /= pk
        std_spec /= pk
    lower_ci = np.maximum(0.0, mean_spec - 1.96 * std_spec)
    upper_ci = np.clip(mean_spec + 1.96 * std_spec, 0.0, 1.25)

    hc_eV_nm = 1239.84193
    photon_eV = hc_eV_nm / wavelengths
    hex_str, rgb_u8 = compute_srgb_hex(mean_spec, wavelengths)
    dom_wl = float(wavelengths[np.argmax(mean_spec)])

    sym = elem_info['symbol']
    out_csv = os.path.join(args.output_dir, f"Z_{args.Z}_{sym}_predicted_spectrum.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=['wavelength_nm', 'photon_energy_eV', 'predicted_intensity', 'ci_lower_95', 'ci_upper_95'])
        w.writeheader()
        for k in range(len(wavelengths)):
            w.writerow({
                'wavelength_nm': f"{wavelengths[k]:.4f}",
                'photon_energy_eV': f"{photon_eV[k]:.5f}",
                'predicted_intensity': f"{mean_spec[k]:.6f}",
                'ci_lower_95': f"{lower_ci[k]:.6f}",
                'ci_upper_95': f"{upper_ci[k]:.6f}",
            })

    out_png = os.path.join(args.output_dir, f"Z_{args.Z}_{sym}_predicted_spectrum_and_barcode.png")
    save_spectrum_plot_and_barcode(out_png, elem_info, wavelengths, mean_spec, lower_ci, upper_ci, hex_str, rgb_u8)

    print("==================================================================")
    print(f"Element Predicted: {elem_info['name']} ({sym}), Atomic Number Z = {args.Z}")
    print(f"Shell Stacking:    Period {elem_info['period']}, Group {elem_info['group']}, {blk}-block")
    print(f"Quantum State:     Z_eff = {elem_info['slater_Z_eff']}, IE1 = {elem_info['ionization_energy_1_eV']} eV")
    print(f"Dominant Emission: {dom_wl:.2f} nm | Composite RGB Glow: {hex_str}")
    print(f"Saved CSV:         {out_csv}")
    print(f"Saved Barcode PNG: {out_png}")
    print("==================================================================")


if __name__ == '__main__':
    main()
