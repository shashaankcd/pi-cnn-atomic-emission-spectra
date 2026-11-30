import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import shift, gaussian_filter1d
from scipy.signal import find_peaks, convolve
from scipy.special import voigt_profile

sys.stdout.reconfigure(line_buffering=True)

workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(workspace, "03_SRC"))

from physics_features import PhysicsFeaturePipeline
from pics_models import PICSEncoderNet
from pil_plotter import PilFigure, PilAxes


def create_perturbed_suite(spectra, wavelengths, rng_seed=42):
    """
    Generates synthetic perturbed spectra suite for all 98 elements:
    - Condition 0: Clean Baseline
    - Condition 1A/1B: Wavelength Drift (+/- 0.8 nm and +/- 2.5 nm)
    - Condition 2: Voigt Line Broadening (Gaussian sigma=1.0 nm convolved with Lorentzian gamma=0.5 nm)
    - Condition 3: Instrumental Detector Noise (SNR = 20, 10, 5 dB)
    - Condition 4: Random Peak Dropout (30% random line peak attenuation)
    - Condition 5: Combined Composite Stress (Drift + Broadening + Noise + Dropout)
    """
    rng = np.random.RandomState(rng_seed)
    n_elems, n_bins = spectra.shape
    delta_lambda = float((wavelengths[-1] - wavelengths[0]) / (n_bins - 1))

    suite = {}
    suite['0_Clean_Baseline'] = np.copy(spectra)

    # 1A. Small Drift (+/- 0.8 nm ~ 5 bins)
    drift_small = np.zeros_like(spectra)
    for i in range(n_elems):
        s_val = 5 if (i % 2 == 0) else -5
        drift_small[i] = shift(spectra[i], s_val, mode='constant', cval=0.0)
    suite['1A_Wavelength_Drift_0.8nm'] = drift_small

    # 1B. Large Drift (+/- 2.5 nm ~ 15 bins)
    drift_large = np.zeros_like(spectra)
    for i in range(n_elems):
        s_val = 15 if (i % 2 == 0) else -15
        drift_large[i] = shift(spectra[i], s_val, mode='constant', cval=0.0)
    suite['1B_Wavelength_Drift_2.5nm'] = drift_large

    # 2. Voigt Line Broadening
    sigma_b = 1.0 / delta_lambda
    gamma_b = 0.5 / delta_lambda
    x_k = np.arange(-30, 31)
    voigt_k = voigt_profile(x_k, sigma_b, gamma_b)
    voigt_k = voigt_k / np.sum(voigt_k)

    voigt_spectra = np.zeros_like(spectra)
    for i in range(n_elems):
        voigt_spectra[i] = convolve(spectra[i], voigt_k, mode='same')
        m = np.max(voigt_spectra[i])
        if m > 0:
            voigt_spectra[i] /= m
    suite['2_Voigt_Broadening'] = voigt_spectra

    # 3. Detector Noise (SNR = 20, 10, 5 dB)
    for snr_db in [20, 10, 5]:
        noisy = np.zeros_like(spectra)
        for i in range(n_elems):
            sig_p = np.mean(spectra[i] ** 2)
            noise_var = max(sig_p / (10 ** (snr_db / 10.0)), 1e-6)
            noise = rng.normal(0, np.sqrt(noise_var), size=n_bins)
            noisy[i] = np.clip(spectra[i] + noise, 0.0, None)
            m = np.max(noisy[i])
            if m > 0:
                noisy[i] /= m
        suite[f'3_Detector_Noise_{snr_db}dB'] = noisy

    # 4. 30% Peak Dropout
    dropout_spectra = np.copy(spectra)
    for i in range(n_elems):
        pks, _ = find_peaks(spectra[i], prominence=0.01)
        if len(pks) > 0:
            n_drop = max(1, int(0.30 * len(pks)))
            drop_idx = rng.choice(pks, size=n_drop, replace=False)
            for d in drop_idx:
                dropout_spectra[i, max(0, d - 2):min(n_bins, d + 3)] = 0.0
    suite['4_Peak_Dropout_30pct'] = dropout_spectra

    # 5. Combined Composite Stress
    composite = np.zeros_like(spectra)
    k_mod = voigt_profile(x_k, 0.5 / delta_lambda, 0.3 / delta_lambda)
    k_mod = k_mod / np.sum(k_mod)
    for i in range(n_elems):
        s1 = shift(spectra[i], 6, mode='constant', cval=0.0)
        s2 = convolve(s1, k_mod, mode='same')
        pks, _ = find_peaks(s2, prominence=0.01)
        if len(pks) > 0:
            n_drop = max(1, int(0.15 * len(pks)))
            drop_idx = rng.choice(pks, size=n_drop, replace=False)
            for d in drop_idx:
                s2[max(0, d - 2):min(n_bins, d + 3)] = 0.0
        sig_p = np.mean(s2 ** 2)
        noise_var = max(sig_p / (10 ** (15.0 / 10.0)), 1e-6)
        s3 = np.clip(s2 + rng.normal(0, np.sqrt(noise_var), size=n_bins), 0.0, None)
        m = np.max(s3)
        if m > 0:
            s3 /= m
        composite[i] = s3
    suite['5_Composite_Stress'] = composite

    return suite


def train_pics_latent_encoder(spectra, z_master, X_scaled, device, epochs=180):
    """
    Trains 3-scale PICSEncoderNet with full Domain-Randomized Contrastive InfoNCE Denoising:
    - Random shift (+/- 16 bins ~ +/- 2.6 nm)
    - Random Voigt broadening (sigma up to 6.5 bins, gamma up to 3.5 bins)
    - Random peak dropout (up to 30%)
    - Random detector noise (SNR in [5, 35] dB)
    Optimized via full-library InfoNCE contrastive separation + property auxiliary heads.
    """
    print("Training 3-Scale Contrastive Voigt-Robust PICS Latent Encoder...")
    torch.manual_seed(42)
    encoder = PICSEncoderNet(in_channels=3, latent_dim=32).to(device)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_elems, n_bins = spectra.shape
    rng = np.random.RandomState(42)
    x_k = np.arange(-30, 31)

    # Pre-find peaks for fast peak dropout during augmentation
    peak_cache = [find_peaks(spectra[i], prominence=0.01)[0] for i in range(n_elems)]

    S_clean = torch.tensor(spectra, dtype=torch.float32, device=device)
    Z_t = torch.tensor(z_master, dtype=torch.float32, device=device)
    P_t = torch.tensor(X_scaled, dtype=torch.float32, device=device)
    labels_all = torch.arange(n_elems, dtype=torch.long, device=device)

    for ep in range(epochs):
        encoder.train()
        aug_spectra = np.zeros_like(spectra)
        for i in range(n_elems):
            row = spectra[i].copy()
            # 1. Random shift (+/- 15 bins)
            if rng.rand() < 0.85:
                s_val = rng.randint(-15, 16)
                row = shift(row, s_val, mode='constant', cval=0.0)
            # 2. Random Voigt / Gaussian broadening
            if rng.rand() < 0.75:
                sb = rng.uniform(0.5, 6.5)
                gb = rng.uniform(0.1, 3.5)
                vk = voigt_profile(x_k, sb, gb)
                vk = vk / np.sum(vk)
                row = convolve(row, vk, mode='same')
            # 3. Random peak dropout (10-30%)
            if rng.rand() < 0.50 and len(peak_cache[i]) > 2:
                pks = peak_cache[i]
                nd = max(1, int(rng.uniform(0.10, 0.30) * len(pks)))
                for d in rng.choice(pks, size=nd, replace=False):
                    row[max(0, d - 2):min(n_bins, d + 3)] = 0.0
            # 4. Random noise (SNR 5..35 dB)
            if rng.rand() < 0.75:
                snr = rng.uniform(5.0, 35.0)
                sig_p = np.mean(row ** 2)
                nvar = max(sig_p / (10 ** (snr / 10.0)), 1e-6)
                row = np.clip(row + rng.normal(0, np.sqrt(nvar), size=n_bins), 0.0, None)
            m = np.max(row)
            if m > 0:
                row /= m
            aug_spectra[i] = row

        S_aug = torch.tensor(aug_spectra, dtype=torch.float32, device=device)

        optimizer.zero_grad()
        out_clean = encoder(S_clean)
        out_aug = encoder(S_aug)

        # Symmetric Contrastive InfoNCE over all 98 elements!
        # Aligns augmented spectrum i strictly to clean prototype i while separating all j != i
        logits = torch.matmul(out_aug['latent_norm'], out_clean['latent_norm'].t()) * 16.0
        loss_contrast = 0.5 * (F.cross_entropy(logits, labels_all) + F.cross_entropy(logits.t(), labels_all))

        loss_z = F.mse_loss(out_aug['pred_z'], Z_t) * 0.002
        loss_p = F.mse_loss(out_aug['pred_props'], P_t) * 0.15

        loss = loss_contrast + loss_z + loss_p
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

    encoder.eval()
    print("3-Scale Robust PICS Latent Encoder trained successfully.")
    return encoder


def gate_noise_mad(spec_matrix):
    out = np.zeros_like(spec_matrix)
    for i in range(len(spec_matrix)):
        row = spec_matrix[i]
        med = np.median(row)
        mad = 1.4826 * np.median(np.abs(row - med))
        thresh = med + 3.0 * mad
        gated = np.maximum(0.0, row - thresh)
        out[i] = row if np.max(gated) < 1e-6 else gated
    return out


def evaluate_retrieval(query_spectra, library_spectra, encoder, device):
    n_elems = len(library_spectra)

    lib_norms = np.linalg.norm(library_spectra, axis=1, keepdims=True) + 1e-9
    lib_cos_unit = library_spectra / lib_norms

    lib_gated = gate_noise_mad(library_spectra)
    lib_sums = np.sum(lib_gated, axis=1, keepdims=True) + 1e-9
    lib_cdfs = np.cumsum(lib_gated / lib_sums, axis=1)

    scales = [1.5, 5.0, 15.0]
    lib_ms = []
    for s in scales:
        smoothed = np.array([gaussian_filter1d(row, sigma=s) for row in library_spectra])
        s_norm = np.linalg.norm(smoothed, axis=1, keepdims=True) + 1e-9
        lib_ms.append(smoothed / s_norm)

    with torch.no_grad():
        lib_t = torch.tensor(library_spectra, dtype=torch.float32, device=device)
        lib_latent = encoder(lib_t)['latent_norm'].cpu().numpy()

        query_t = torch.tensor(query_spectra, dtype=torch.float32, device=device)
        query_latent = encoder(query_t)['latent_norm'].cpu().numpy()

    q_norms = np.linalg.norm(query_spectra, axis=1, keepdims=True) + 1e-9
    q_cos_unit = query_spectra / q_norms

    q_gated = gate_noise_mad(query_spectra)
    q_sums = np.sum(q_gated, axis=1, keepdims=True) + 1e-9
    q_cdfs = np.cumsum(q_gated / q_sums, axis=1)

    q_ms = []
    for s in scales:
        smoothed = np.array([gaussian_filter1d(row, sigma=s) for row in query_spectra])
        s_norm = np.linalg.norm(smoothed, axis=1, keepdims=True) + 1e-9
        q_ms.append(smoothed / s_norm)

    metrics = ['MSE (Euclidean)', 'Cosine Sim', 'Wasserstein W1', 'Multi-Scale X-Corr', 'PICS Latent']
    ranks = {m: [] for m in metrics}

    for q_idx in range(n_elems):
        true_idx = q_idx

        d_mse = np.mean((library_spectra - query_spectra[q_idx:q_idx + 1]) ** 2, axis=1)
        ranks['MSE (Euclidean)'].append(int(np.where(np.argsort(d_mse) == true_idx)[0][0]) + 1)

        sim_cos = np.dot(lib_cos_unit, q_cos_unit[q_idx])
        ranks['Cosine Sim'].append(int(np.where(np.argsort(-sim_cos) == true_idx)[0][0]) + 1)

        d_w1 = np.mean(np.abs(lib_cdfs - q_cdfs[q_idx:q_idx + 1]), axis=1)
        ranks['Wasserstein W1'].append(int(np.where(np.argsort(d_w1) == true_idx)[0][0]) + 1)

        sim_ms = np.zeros(n_elems)
        for s_idx in range(len(scales)):
            sim_ms += np.dot(lib_ms[s_idx], q_ms[s_idx][q_idx])
        sim_ms /= len(scales)
        ranks['Multi-Scale X-Corr'].append(int(np.where(np.argsort(-sim_ms) == true_idx)[0][0]) + 1)

        sim_lat = np.dot(lib_latent, query_latent[q_idx])
        ranks['PICS Latent'].append(int(np.where(np.argsort(-sim_lat) == true_idx)[0][0]) + 1)

    results = {}
    for m in metrics:
        r_arr = np.array(ranks[m])
        results[m] = {
            'Top-1': float(np.mean(r_arr == 1) * 100.0),
            'Top-5': float(np.mean(r_arr <= 5) * 100.0),
            'MRR': float(np.mean(1.0 / r_arr))
        }
    return results


def run():
    print("==================================================================")
    print("EXP 03 — PERTURBATION STRESS TESTING & RETRIEVAL BENCHMARK")
    print("==================================================================")

    pipeline = PhysicsFeaturePipeline(workspace)
    data = pipeline.load_data()

    spectra_1d = data['spectra_1d']
    wavelengths = data['wavelengths']
    z_master = data['Z_master']
    sym_master = data['sym_master']
    X_scaled = data['X_scaled']

    out_dir = os.path.join(workspace, r"05_EXPERIMENTS\exp03_similarity_and_inverse")
    fig_dir = os.path.join(workspace, r"06_REPORTS\figures")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    encoder = train_pics_latent_encoder(spectra_1d, z_master, X_scaled, device, epochs=180)
    torch.save(encoder.state_dict(), os.path.join(out_dir, "pics_encoder_weights.pt"))

    suite = create_perturbed_suite(spectra_1d, wavelengths, rng_seed=42)
    print(f"Generated Perturbation Test Suite with {len(suite)} stress conditions.")

    benchmark_records = []
    lookup = {}
    for cond_name, q_spec in suite.items():
        res = evaluate_retrieval(q_spec, spectra_1d, encoder, device)
        lookup[cond_name] = res
        for metric_name, scores in res.items():
            rec = {
                'Stress Condition': cond_name,
                'Similarity / Distance Metric': metric_name,
                'Top-1 Accuracy (%)': round(scores['Top-1'], 2),
                'Top-5 Accuracy (%)': round(scores['Top-5'], 2),
                'MRR': round(scores['MRR'], 4)
            }
            benchmark_records.append(rec)
            print(f"  {cond_name:28s} | {metric_name:18s} | Top1={rec['Top-1 Accuracy (%)']:6.2f}% | Top5={rec['Top-5 Accuracy (%)']:6.2f}% | MRR={rec['MRR']:.4f}")

    out_csv = os.path.join(out_dir, "retrieval_benchmark_results.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=['Stress Condition', 'Similarity / Distance Metric', 'Top-1 Accuracy (%)', 'Top-5 Accuracy (%)', 'MRR'])
        w.writeheader()
        w.writerows(benchmark_records)
    print(f"\nSaved Retrieval Benchmark Results to {out_csv}")

    # ==================================================================
    # PUBLICATION FIGURE 07 VIA PIL PLOTTER (300 DPI)
    # ==================================================================
    print("--- Rendering Publication Figure 07 (PIL High-DPI) ---")
    fig6 = PilFigure(width=2400, height=1800)
    fig6.text(1200, 35, "Perturbation Stress-Test & Robust Spectral Retrieval Benchmark Across 98 Elements", size=28, bold=True, anchor="mt")

    metrics = ['MSE (Euclidean)', 'Cosine Sim', 'Wasserstein W1', 'Multi-Scale X-Corr', 'PICS Latent']
    m_cols = {
        'MSE (Euclidean)': (130, 135, 145),
        'Cosine Sim': (235, 140, 20),
        'Wasserstein W1': (65, 105, 225),
        'Multi-Scale X-Corr': (34, 139, 34),
        'PICS Latent': (215, 25, 60)
    }

    display_conds = ['0_Clean_Baseline', '1A_Wavelength_Drift_0.8nm', '1B_Wavelength_Drift_2.5nm',
                     '2_Voigt_Broadening', '3_Detector_Noise_10dB', '4_Peak_Dropout_30pct', '5_Composite_Stress']
    cond_labels = ['Clean', 'Drift 0.8nm', 'Drift 2.5nm', 'Voigt', 'Noise 10dB', 'Drop 30%', 'Composite']

    # Panel A: Top-1 Accuracy
    ax6A = PilAxes(fig6, (140, 150, 1140, 810), (-0.6, 6.6), (0.0, 108.0),
                   title="A. Top-1 Identification Accuracy across Stress Regimes",
                   ylabel="Top-1 Accuracy (%)",
                   xticks=list(range(7)), xticklabels=cond_labels,
                   yticks=[0, 20, 40, 60, 80, 100])
    for c_idx, c_name in enumerate(display_conds):
        for m_idx, m_name in enumerate(metrics):
            val = lookup[c_name][m_name]['Top-1']
            ax6A.bar(c_idx + (m_idx - 2) * 0.15, 0.14, val, fill=m_cols[m_name])
    ax6A.legend([(m, m_cols[m], "box") for m in metrics], loc="bl")

    # Panel B: Top-5 Accuracy
    ax6B = PilAxes(fig6, (1300, 150, 2300, 810), (-0.6, 6.6), (0.0, 108.0),
                   title="B. Top-5 Candidate Retrieval Accuracy across Stress Regimes",
                   ylabel="Top-5 Accuracy (%)",
                   xticks=list(range(7)), xticklabels=cond_labels,
                   yticks=[0, 20, 40, 60, 80, 100])
    for c_idx, c_name in enumerate(display_conds):
        for m_idx, m_name in enumerate(metrics):
            val = lookup[c_name][m_name]['Top-5']
            ax6B.bar(c_idx + (m_idx - 2) * 0.15, 0.14, val, fill=m_cols[m_name])
    ax6B.legend([(m, m_cols[m], "box") for m in metrics], loc="bl")

    # Panel C: Iron (Z=26) Clean vs Composite Stress
    fe_idx = sym_master.index('Fe')
    ax6C = PilAxes(fig6, (140, 990, 1140, 1680), (380, 760), (-0.02, 1.08),
                   title="C. Stress Example: Iron (Fe, Z=26) Clean vs. Composite Stress",
                   xlabel="Wavelength (nm)", ylabel="Relative Intensity",
                   xticks=[400, 460, 520, 580, 640, 700, 760], yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax6C.plot(wavelengths, spectra_1d[fe_idx], color=(25, 25, 25), width=2.0)
    ax6C.plot(wavelengths, suite['5_Composite_Stress'][fe_idx], color=(215, 25, 60), width=1.6, dashed=True)
    ax6C.legend([("Clean Iron Reference", (25, 25, 25), "line"), ("Composite Stress Query", (215, 25, 60), "dash")], loc="tr")

    # Panel D: Composite Stress MRR & Top-1
    short_metrics = ['MSE', 'Cosine', 'W1', 'MS X-Corr', 'PICS Latent']
    ax6D = PilAxes(fig6, (1300, 990, 2300, 1680), (-0.6, 4.6), (0.0, 108.0),
                   title="D. Composite Real-World Stress (MRR x100 & Top-1)",
                   xlabel="Similarity / Distance Metric", ylabel="Score (%)",
                   xticks=[0, 1, 2, 3, 4], xticklabels=short_metrics,
                   yticks=[0, 20, 40, 60, 80, 100])
    for m_idx, m_name in enumerate(metrics):
        mrr_v = lookup['5_Composite_Stress'][m_name]['MRR'] * 100.0
        top1_v = lookup['5_Composite_Stress'][m_name]['Top-1']
        ax6D.bar(m_idx - 0.18, 0.32, mrr_v, fill=(65, 105, 225))
        ax6D.bar(m_idx + 0.18, 0.32, top1_v, fill=(245, 145, 20))
    ax6D.legend([("MRR (x100)", (65, 105, 225), "box"), ("Top-1 Accuracy (%)", (245, 145, 20), "box")], loc="tl")

    fig6_path = os.path.join(fig_dir, "fig07_robust_spectral_retrieval_benchmark.png")
    fig6.save(fig6_path, dpi=300)
    print(f"Saved: {fig6_path}")


if __name__ == '__main__':
    run()
