import os
import sys
import csv
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "03_SRC"))

from pil_plotter import PilFigure, PilAxes, wavelength_to_rgb_array, spectrum_1d_to_rgb_barcode
from spectral_loss import PICSSpectralLoss


def spec_to_integrated_srgb(spec_1d, wavelengths):
    wl_rgb = wavelength_to_rgb_array(wavelengths)
    s = np.maximum(0.0, np.asarray(spec_1d, dtype=np.float32))
    raw_rgb = np.sum(s[:, None] * wl_rgb, axis=0)
    mx = float(np.max(raw_rgb))
    if mx > 1e-8:
        raw_rgb = raw_rgb / mx
    return np.clip(raw_rgb, 0.0, 1.0)


def rgb_to_hex(rgb):
    r, g, b = [int(round(np.clip(c, 0.0, 1.0) * 255)) for c in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def render_predicted_strip_pil(spec_1d, wavelengths, width_px=900, height_px=128):
    """Render 2D predicted emission strip with photographic vertical glow matching raw plates."""
    s = np.maximum(0.0, np.asarray(spec_1d, dtype=np.float32))
    s_max = float(np.max(s))
    if s_max > 1e-8:
        s = np.clip(s / s_max, 0.0, 1.0)
    # Mild optical line spread + perceptual gamma so secondary lines shine legibly
    s_bloom = np.maximum(s, gaussian_filter1d(s, sigma=0.85) * 0.85)
    s_vis = np.power(np.clip(s_bloom, 0.0, 1.0), 0.60)
    wl_rgb = wavelength_to_rgb_array(wavelengths)
    base_line = np.clip(s_vis[:, None] * wl_rgb * 255.0, 0.0, 255.0)  # (2280, 3)

    # Vertical intensity taper (dark margin top/bottom, uniform glowing core)
    y_norm = np.linspace(-1.0, 1.0, height_px, dtype=np.float32)
    v_env = np.exp(-0.5 * (y_norm / 0.58) ** 4)  # flat-top Gaussian vertical beam
    v_env[:8] = 0.0
    v_env[-8:] = 0.0

    arr = np.clip(v_env[:, None, None] * base_line[None, :, :], 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if width_px != len(wavelengths):
        img = img.resize((int(width_px), int(height_px)), Image.Resampling.BILINEAR)
    return img


def render_reworded_fig05(out_dir, fig_dir):
    """Regenerate Fig 06 cleanly without retraining."""
    spec_data = np.load(os.path.join(PROJECT_ROOT, "02_DATA", "processed", "spectra_1d_grayscale.npz"))
    rgb_data = np.load(os.path.join(PROJECT_ROOT, "02_DATA", "processed", "spectra_1d_rgb_tensor.npz"))
    extrap_npz = np.load(os.path.join(out_dir, "extrapolated_profiles_Z85_118_120_137_150.npz"))

    with open(os.path.join(PROJECT_ROOT, "02_DATA", "processed", "master_elemental_quantum_pubchem_features.csv"), "r", encoding="utf-8") as f:
        rows_master = list(csv.DictReader(f))
    sym_master = [str(r["symbol"]).strip() for r in rows_master]

    spectra_1d = spec_data["spectra"].astype(np.float32)
    rgb_tensor = rgb_data["tensor"].astype(np.float32)
    wavelengths = spec_data["wavelengths"].astype(np.float32)
    integrated_rgb = np.sum(rgb_tensor, axis=1)
    max_rgb = np.max(integrated_rgb, axis=1, keepdims=True)
    max_rgb = np.where(max_rgb < 1e-8, 1.0, max_rgb)
    composite_srgb = np.clip(integrated_rgb / max_rgb, 0.0, 1.0).astype(np.float32)

    z_extrap = extrap_npz["Z"]
    mean_extrap = extrap_npz["mean"]
    lower_extrap = extrap_npz["lower"]
    upper_extrap = extrap_npz["upper"]

    at_idx = int(np.where(z_extrap == 85)[0][0])
    at_mean, at_lower, at_upper = mean_extrap[at_idx], lower_extrap[at_idx], upper_extrap[at_idx]

    fig5 = PilFigure(width=2500, height=1900)
    fig5.text(1250, 32, "PI-CNN Higher-Order Element Extrapolation & Predicted 2D Colour Barcodes", size=28, bold=True, anchor="mt")

    ax5A = PilAxes(fig5, (140, 150, 1480, 920), (380, 760), (-0.15, 6.85),
                   title="A. Group 17 Halogen Spectral Cascade (F -> Cl -> Br -> I -> At Z=85)",
                   xlabel="Wavelength (nm)", ylabel="Offset Normalized Intensity",
                   xticks=[400, 460, 520, 580, 640, 700, 760], yticks=[0, 1, 2, 3, 4, 5, 6])
    halogens = [('F', 9, (0, 140, 220)), ('Cl', 17, (34, 155, 34)), ('Br', 35, (230, 120, 0)), ('I', 53, (128, 0, 160))]
    offset = 0.0
    for sym, zv, col in halogens:
        hi = sym_master.index(sym)
        ax5A.plot(wavelengths, spectra_1d[hi] + offset, color=col, width=2.0)
        lbl = f"{sym} (Z={zv})"
        lx, ly = ax5A.mx(753), ax5A.my(offset + 0.52)
        fig5.rect(lx - len(lbl) * 11 - 16, ly - 16, lx + 4, ly + 14, fill=(255, 255, 255, 235), outline=col, width=1.2)
        fig5.text(lx - 6, ly, lbl, size=17, bold=True, color=col, anchor="rm")
        offset += 1.25
    ax5A.fill_between(wavelengths, at_lower + offset, at_upper + offset, fill_rgba=(220, 20, 60, 55))
    ax5A.plot(wavelengths, at_mean + offset, color=(210, 15, 45), width=2.4)
    at_lbl = "At (Z=85) PI-CNN + 95% CI"
    lx, ly = ax5A.mx(753), ax5A.my(offset + 0.52)
    fig5.rect(lx - len(at_lbl) * 10 - 18, ly - 16, lx + 4, ly + 14, fill=(255, 255, 255, 235), outline=(210, 15, 45), width=1.2)
    fig5.text(lx - 6, ly, at_lbl, size=17, bold=True, color=(210, 15, 45), anchor="rm")

    ax5B = PilAxes(fig5, (140, 1080, 1480, 1800), (380, 760), (-0.15, 5.75),
                   title="B. Superheavy & Period 8 Higher-Order Extrapolations",
                   xlabel="Wavelength (nm)", ylabel="Offset Intensity + 95% CI",
                   xticks=[400, 460, 520, 580, 640, 700, 760], yticks=[0, 1, 2, 3, 4, 5])
    sh_specs = [
        (118, "Og (Z=118, 7p6)", (75, 0, 130)),
        (120, "Ubn (Z=120, 8s2)", (0, 110, 200)),
        (137, "Uts (Z=137, 5g17)", (200, 90, 0)),
        (150, "Upn (Z=150, 6f12)", (200, 10, 50)),
    ]
    sh_off = 0.0
    for zv, lbl, col in sh_specs:
        si = int(np.where(z_extrap == zv)[0][0])
        ax5B.fill_between(wavelengths, lower_extrap[si] + sh_off, upper_extrap[si] + sh_off, fill_rgba=col + (55,))
        ax5B.plot(wavelengths, mean_extrap[si] + sh_off, color=col, width=2.2)
        lx, ly = ax5B.mx(753), ax5B.my(sh_off + 0.52)
        fig5.rect(lx - len(lbl) * 10 - 18, ly - 16, lx + 4, ly + 14, fill=(255, 255, 255, 235), outline=col, width=1.2)
        fig5.text(lx - 6, ly, lbl, size=17, bold=True, color=col, anchor="rm")
        sh_off += 1.32

    fig5.text(1990, 120, "C. 2D RGB Spectral Barcodes & Emission Glow", size=22, bold=True, anchor="md")
    strip_items = [
        ("F (Z=9) True", spectra_1d[sym_master.index('F')], composite_srgb[sym_master.index('F')]),
        ("Cl (Z=17) True", spectra_1d[sym_master.index('Cl')], composite_srgb[sym_master.index('Cl')]),
        ("Br (Z=35) True", spectra_1d[sym_master.index('Br')], composite_srgb[sym_master.index('Br')]),
        ("I (Z=53) True", spectra_1d[sym_master.index('I')], composite_srgb[sym_master.index('I')]),
        ("At (Z=85) Pred.", at_mean, spec_to_integrated_srgb(at_mean, wavelengths)),
        ("Og (Z=118) Pred.", mean_extrap[int(np.where(z_extrap == 118)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 118)[0][0])], wavelengths)),
        ("Ubn (Z=120) Pred.", mean_extrap[int(np.where(z_extrap == 120)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 120)[0][0])], wavelengths)),
        ("Uts (Z=137) Pred.", mean_extrap[int(np.where(z_extrap == 137)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 137)[0][0])], wavelengths)),
        ("Upn (Z=150) Pred.", mean_extrap[int(np.where(z_extrap == 150)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 150)[0][0])], wavelengths)),
    ]
    y_cursor, row_h, gap = 170, 110, 65
    for label, prof, sw_rgb in strip_items:
        fig5.text(1570, y_cursor - 26, label, size=18, bold=True, color=(20, 20, 20), anchor="la")
        barcode_img = spectrum_1d_to_rgb_barcode(prof, wavelengths, height=row_h, width=680)
        fig5.paste_pil(barcode_img, 1570, y_cursor, 2250, y_cursor + row_h)
        fig5.rect(1570, y_cursor, 2250, y_cursor + row_h, outline=(40, 40, 40), width=1.5)
        sw_u8 = (int(sw_rgb[0] * 255), int(sw_rgb[1] * 255), int(sw_rgb[2] * 255))
        fig5.rect(2275, y_cursor, 2410, y_cursor + row_h, fill=sw_u8, outline=(30, 30, 30), width=2)
        y_cursor += row_h + gap

    fig5.text(1910, 1785, "380 nm  <---  Visible Spectral Barcode  --->  760 nm", size=17, bold=True, color=(50, 50, 50), anchor="ma")
    fig5.text(2342, 1785, "Glow", size=17, bold=True, color=(50, 50, 50), anchor="ma")

    fig5_path = os.path.join(fig_dir, "fig06_higher_order_extrapolation.png")
    fig5.save(fig5_path, dpi=300)
    print(f"Updated Fig 06: {fig5_path}")


def main():
    out_dir = SCRIPT_DIR
    fig_dir = os.path.join(PROJECT_ROOT, "06_REPORTS", "figures")
    raw_img_dir = os.path.join(PROJECT_ROOT, "00_INCOMING", "Emissions Spectra", "Elements Spectral Images")

    cv_npz = np.load(os.path.join(out_dir, "pics_net_cv_predictions.npz"))
    true_s = cv_npz["true_spectra"].astype(np.float32)
    pred_s = cv_npz["pred_spectra"].astype(np.float32)
    wavelengths = cv_npz["wavelengths"].astype(np.float32)

    with open(os.path.join(PROJECT_ROOT, "02_DATA", "processed", "master_elemental_quantum_pubchem_features.csv"), "r", encoding="utf-8") as f:
        master_rows = list(csv.DictReader(f))

    loss_pics = PICSSpectralLoss(wavelengths=wavelengths, device="cpu")

    # Compute metrics across ALL 98 elements first for transparent reporting
    all_records = []
    for i, r in enumerate(master_rows):
        t = np.maximum(0.0, true_s[i])
        p = np.maximum(0.0, pred_s[i])
        with torch.no_grad():
            tt = torch.tensor(t[None, :], dtype=torch.float32)
            pt = torch.tensor(p[None, :], dtype=torch.float32)
            w1_norm = float(loss_pics.calc_wasserstein_1d(tt, pt).item())
            cie_t = loss_pics.calc_cie_xy(tt).numpy()[0]
            cie_p = loss_pics.calc_cie_xy(pt).numpy()[0]
            cie_d = float(np.sqrt(np.sum((cie_t - cie_p) ** 2)))
        w1_nm = w1_norm * (760.0 - 380.0)
        ts = gaussian_filter1d(t, 4.0)
        ps = gaussian_filter1d(p, 4.0)
        ms_cos = float(np.dot(ts, ps) / (np.linalg.norm(ts) * np.linalg.norm(ps) + 1e-8))
        true_rgb = spec_to_integrated_srgb(t, wavelengths)
        pred_rgb = spec_to_integrated_srgb(p, wavelengths)
        all_records.append({
            "idx": i,
            "Z": int(float(r["Z"])),
            "symbol": r["symbol"].strip(),
            "name": r["name"].strip(),
            "block": r["block"].strip(),
            "w1_norm": round(w1_norm, 4),
            "w1_nm": round(w1_nm, 2),
            "multiscale_cosine": round(ms_cos, 4),
            "cie_delta_xy": round(cie_d, 4),
            "true_srgb_hex": rgb_to_hex(true_rgb),
            "pred_srgb_hex": rgb_to_hex(pred_rgb),
            "true_rgb": true_rgb,
            "pred_rgb": pred_rgb,
        })

    print(
        f"98-Element Out-of-Fold CV Stats -> Median W1={np.median([x['w1_nm'] for x in all_records]):.2f} nm "
        f"(mean {np.mean([x['w1_nm'] for x in all_records]):.2f} nm) | "
        f"Median MS-Cos={np.median([x['multiscale_cosine'] for x in all_records]):.4f} | "
        f"Median CIE_dxy={np.median([x['cie_delta_xy'] for x in all_records]):.4f}"
    )

    # Deterministic stratified random selection (2 per orbital block, excluding Fig 4 showcase)
    rng = np.random.default_rng(2026)
    already_fig4 = {"H", "He", "Na", "Hg"}
    sampled = []
    for blk in ["s", "p", "d", "f"]:
        cands = [x for x in all_records if x["block"] == blk and x["symbol"] not in already_fig4]
        chosen_idx = sorted(rng.choice(len(cands), size=2, replace=False))
        for ci in chosen_idx:
            sampled.append(cands[ci])

    # Export 8-row comparison CSV
    csv_out = os.path.join(out_dir, "random_elements_cv_comparison.csv")
    fieldnames = [
        "Z", "symbol", "name", "block", "w1_norm", "w1_nm",
        "multiscale_cosine", "cie_delta_xy", "true_srgb_hex", "pred_srgb_hex"
    ]
    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in sampled:
            w.writerow({k: rec[k] for k in fieldnames})
    print(f"Saved Random Comparison CSV: {csv_out}")

    # Render Figure 04b (2 cols x 4 rows)
    fig = PilFigure(width=2400, height=2240)
    fig.text(
        1200, 32,
        "Stratified Random-Element Comparison: Existing Reference Plates vs. PI-CNN Predictions",
        size=28, bold=True, anchor="mt"
    )
    fig.text(
        1200, 76,
        "(Deterministic stratified random sample: 2 per s, p, d, f orbital block, seed=2026 | Strictly out-of-fold 5-fold CV)",
        size=19, bold=False, color=(70, 75, 85), anchor="mt"
    )

    col_xs = [80, 1240]
    row_ys = [135, 650, 1165, 1680]
    card_w, card_h = 1080, 465
    block_tints = {
        "s": (65, 105, 225),
        "p": (215, 110, 0),
        "d": (34, 139, 34),
        "f": (185, 20, 60),
    }

    for k, rec in enumerate(sampled):
        row_i = k // 2
        col_i = k % 2
        cx0 = col_xs[col_i]
        cy0 = row_ys[row_i]
        bcol = block_tints[rec["block"]]

        # Card body & top header band
        fig.rect(cx0, cy0, cx0 + card_w, cy0 + card_h, fill=(249, 250, 253), outline=(170, 178, 192), width=2)
        fig.rect(cx0, cy0, cx0 + card_w, cy0 + 54, fill=(236, 240, 248), outline=(170, 178, 192), width=2)
        fig.rect(cx0, cy0, cx0 + 10, cy0 + 54, fill=bcol, outline=bcol, width=1)

        title_txt = f"[{rec['block']}-block] {rec['name']} ({rec['symbol']}, Z={rec['Z']})"
        fig.text(cx0 + 22, cy0 + 27, title_txt, size=20, bold=True, color=(15, 20, 35), anchor="lm")
        metric_txt = f"W1={rec['w1_nm']:.1f}nm | MS-Cos={rec['multiscale_cosine']:.2f} | CIE d={rec['cie_delta_xy']:.3f}"
        fig.text(cx0 + card_w - 16, cy0 + 27, metric_txt, size=16, bold=True, color=(35, 65, 140), anchor="rm")

        sx0, sx1 = cx0 + 20, cx0 + 910
        strip_w = sx1 - sx0  # 890 px

        # Strip 1: Authentic Existing PNG Image
        raw_png_path = os.path.join(raw_img_dir, f"{rec['symbol']}.png")
        if not os.path.exists(raw_png_path):
            raise FileNotFoundError(f"Missing existing spectral image: {raw_png_path}")
        raw_img = Image.open(raw_png_path).convert("RGB")
        fig.text(sx0, cy0 + 66, "Existing Emission Plate (Raw Reference Image)", size=16, bold=True, color=(25, 25, 30), anchor="la")
        s1_y0, s1_y1 = cy0 + 90, cy0 + 216
        fig.paste_pil(raw_img, sx0, s1_y0, sx1, s1_y1)
        fig.rect(sx0, s1_y0, sx1, s1_y1, outline=(40, 40, 45), width=1.5)

        # Strip 2: Predicted Out-of-Fold PI-CNN Barcode
        fig.text(sx0, cy0 + 234, "PI-CNN Held-Out Prediction (5-Fold Out-of-Fold CV)", size=16, bold=True, color=(185, 20, 45), anchor="la")
        s2_y0, s2_y1 = cy0 + 258, cy0 + 384
        pred_img = render_predicted_strip_pil(pred_s[rec["idx"]], wavelengths, width_px=strip_w, height_px=s2_y1 - s2_y0)
        fig.paste_pil(pred_img, sx0, s2_y0, sx1, s2_y1)
        fig.rect(sx0, s2_y0, sx1, s2_y1, outline=(40, 40, 45), width=1.5)

        # Wavelength ruler ticks beneath predicted strip
        for wl_tick in [380, 450, 500, 550, 600, 650, 700, 760]:
            tx = sx0 + ((wl_tick - 380.0) / 380.0) * strip_w
            fig.line([(tx, s2_y1), (tx, s2_y1 + 7)], color=(40, 40, 40), width=1.8)
            anc = "la" if wl_tick == 380 else ("ra" if wl_tick == 760 else "ma")
            fig.text(tx, s2_y1 + 10, f"{wl_tick}", size=14, color=(40, 40, 45), anchor=anc)
        fig.text((sx0 + sx1) / 2, cy0 + 432, "Wavelength (nm)", size=15, bold=True, color=(40, 40, 45), anchor="ma")

        # Swatches column on the right
        sw_x0, sw_x1 = cx0 + 930, cx0 + 1058
        t_u8 = tuple(int(round(c * 255)) for c in rec["true_rgb"])
        p_u8 = tuple(int(round(c * 255)) for c in rec["pred_rgb"])

        fig.text((sw_x0 + sw_x1) / 2, cy0 + 66, "True Glow", size=15, bold=True, color=(30, 30, 35), anchor="ma")
        fig.rect(sw_x0, s1_y0, sw_x1, s1_y0 + 96, fill=t_u8, outline=(30, 30, 30), width=2)
        fig.text((sw_x0 + sw_x1) / 2, s1_y0 + 104, rec["true_srgb_hex"], size=15, bold=True, color=(40, 40, 45), anchor="ma")

        fig.text((sw_x0 + sw_x1) / 2, cy0 + 234, "Pred. Glow", size=15, bold=True, color=(185, 20, 45), anchor="ma")
        fig.rect(sw_x0, s2_y0, sw_x1, s2_y0 + 96, fill=p_u8, outline=(30, 30, 30), width=2)
        fig.text((sw_x0 + sw_x1) / 2, s2_y0 + 104, rec["pred_srgb_hex"], size=15, bold=True, color=(40, 40, 45), anchor="ma")

    fig4b_path = os.path.join(fig_dir, "fig05_random_elements_image_comparison.png")
    fig.save(fig4b_path, dpi=300)
    print(f"Saved Fig 05: {fig4b_path}")

    # Regenerate Fig 06 cleanly
    render_reworded_fig05(out_dir, fig_dir)


if __name__ == "__main__":
    main()
