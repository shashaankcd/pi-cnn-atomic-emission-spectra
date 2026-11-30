import os
import sys
import csv
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.signal import find_peaks
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)

workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(workspace, "03_SRC"))

from physics_features import PhysicsFeaturePipeline
from spectral_loss import PICSSpectralLoss
from pics_models import PICSObservableNet, PICSGeneratorNet
from pil_plotter import (
    PilFigure, PilAxes, wavelength_to_rgb_array,
    spectrum_1d_to_rgb_barcode, colormap_viridis, colormap_magma
)


# ==============================================================================
# PURE NUMPY / SCIPY LEVEL-1 REGRESSORS (Zero sklearn dependency)
# ==============================================================================
def r2_score_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-12)


def mae_np(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def make_stratified_5fold(order_keys, n_splits=5, seed=42):
    rng = np.random.RandomState(seed)
    n = len(order_keys)
    sorted_idx = np.argsort(order_keys)
    folds = [[] for _ in range(n_splits)]
    # Assign in blocks of 5 (each stratum has 1 element per fold, shuffled)
    for start in range(0, n, n_splits):
        chunk = sorted_idx[start:start + n_splits].copy()
        rng.shuffle(chunk)
        for f_idx, elem_idx in enumerate(chunk):
            folds[f_idx].append(int(elem_idx))
    splits = []
    all_idx = set(range(n))
    for f_idx in range(n_splits):
        val_idx = np.array(sorted(folds[f_idx]), dtype=int)
        train_idx = np.array(sorted(all_idx - set(folds[f_idx])), dtype=int)
        splits.append((train_idx, val_idx))
    return splits


class NumpyRidge:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        xm = np.mean(X, axis=0)
        ym = np.mean(y)
        Xc = X - xm
        yc = y - ym
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        self.w = np.linalg.solve(A, Xc.T @ yc)
        self.b = ym - float(xm @ self.w)
        return self

    def predict(self, X):
        return X @ self.w + self.b


class NumpyCART:
    def __init__(self, max_depth=4, min_samples_leaf=2, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.RandomState(42)
        self.tree = None

    def _fit_node(self, X, y, depth):
        n, p = X.shape
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.var(y) < 1e-10:
            return {'leaf': True, 'val': float(np.mean(y))}

        if self.max_features is not None and self.max_features < p:
            feats = self.rng.choice(p, size=self.max_features, replace=False)
        else:
            feats = np.arange(p)

        best_gain = -1.0
        best_feat = None
        best_thresh = None
        total_sum = np.sum(y)
        total_sq = total_sum ** 2 / n

        for f in feats:
            col = X[:, f]
            order = np.argsort(col)
            col_s = col[order]
            y_s = y[order]
            cum_y = np.cumsum(y_s)

            # Valid split indices (different adjacent feature values + min_samples_leaf)
            for i in range(self.min_samples_leaf - 1, n - self.min_samples_leaf):
                if col_s[i] == col_s[i + 1]:
                    continue
                n_l = i + 1
                n_r = n - n_l
                sum_l = cum_y[i]
                sum_r = total_sum - sum_l
                gain = (sum_l ** 2 / n_l) + (sum_r ** 2 / n_r) - total_sq
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = 0.5 * float(col_s[i] + col_s[i + 1])

        if best_feat is None or best_gain <= 1e-10:
            return {'leaf': True, 'val': float(np.mean(y))}

        left_mask = X[:, best_feat] <= best_thresh
        return {
            'leaf': False,
            'feat': best_feat,
            'thresh': best_thresh,
            'left': self._fit_node(X[left_mask], y[left_mask], depth + 1),
            'right': self._fit_node(X[~left_mask], y[~left_mask], depth + 1),
        }

    def fit(self, X, y):
        self.tree = self._fit_node(X, y, 0)
        return self

    def _pred_one(self, row, node):
        while not node['leaf']:
            node = node['left'] if row[node['feat']] <= node['thresh'] else node['right']
        return node['val']

    def predict(self, X):
        return np.array([self._pred_one(X[i], self.tree) for i in range(len(X))], dtype=np.float32)


class NumpyRandomForest:
    def __init__(self, n_estimators=80, max_depth=6, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        n, p = X.shape
        m_feat = max(1, int(round(np.sqrt(p) * 1.5)))
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=n, replace=True)
            t = NumpyCART(max_depth=self.max_depth, min_samples_leaf=2, max_features=m_feat, rng=rng)
            t.fit(X[idx], y[idx])
            self.trees.append(t)
        return self

    def predict(self, X):
        preds = np.mean([t.predict(X) for t in self.trees], axis=0)
        return preds


class NumpyGradientBoosting:
    def __init__(self, n_estimators=80, lr=0.08, max_depth=3, random_state=42):
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.random_state = random_state
        self.init_val = 0.0
        self.trees = []

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        self.init_val = float(np.mean(y))
        resid = y - self.init_val
        self.trees = []
        for _ in range(self.n_estimators):
            t = NumpyCART(max_depth=self.max_depth, min_samples_leaf=3, max_features=None, rng=rng)
            t.fit(X, resid)
            pred = t.predict(X)
            resid = resid - self.lr * pred
            self.trees.append(t)
        return self

    def predict(self, X):
        out = np.full(len(X), self.init_val, dtype=np.float32)
        for t in self.trees:
            out += self.lr * t.predict(X)
        return out


class NumpyGaussianProcessRBF:
    def __init__(self, alpha_noise=0.15):
        self.alpha_noise = alpha_noise
        self.X_tr = None
        self.alpha_vec = None
        self.y_mean = 0.0
        self.ls = 5.0
        self.amp = 1.0

    def _rbf(self, A, B, ls, amp):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return amp * np.exp(-0.5 * d2 / (ls ** 2))

    def fit(self, X, y):
        self.X_tr = X
        self.y_mean = float(np.mean(y))
        yc = y - self.y_mean
        n = len(X)
        d2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        y_var = max(float(np.var(yc)), 1e-4)

        def nll(params):
            log_amp, log_ls = params
            amp = np.exp(log_amp)
            ls = np.exp(log_ls)
            K = amp * np.exp(-0.5 * d2 / (ls ** 2)) + (self.alpha_noise * y_var) * np.eye(n)
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e9
            v = np.linalg.solve(L, yc)
            return float(np.sum(np.log(np.diag(L))) + 0.5 * np.sum(v ** 2))

        res = minimize(nll, [np.log(y_var), np.log(5.0)], method='L-BFGS-B',
                       bounds=[(-8.0, 12.0), (-1.0, 5.0)])
        self.amp = float(np.exp(res.x[0]))
        self.ls = float(np.exp(res.x[1]))
        K = self._rbf(X, X, self.ls, self.amp) + (self.alpha_noise * y_var) * np.eye(n)
        self.alpha_vec = np.linalg.solve(K, yc)
        return self

    def predict(self, X):
        K_star = self._rbf(X, self.X_tr, self.ls, self.amp)
        return K_star @ self.alpha_vec + self.y_mean


def save_dict_list_csv(path, fieldnames, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def spec_to_integrated_srgb(spec_1d, wavelengths):
    wl_rgb = wavelength_to_rgb_array(wavelengths)
    rgb = np.sum(spec_1d[:, None] * wl_rgb, axis=0)
    m = float(np.max(rgb))
    if m > 1e-8:
        rgb = rgb / m
    return np.clip(rgb, 0.0, 1.0)


# ==============================================================================
# MAIN EXPERIMENT EXECUTION
# ==============================================================================
def run():
    print("==================================================================")
    print("EXP 02 — PHYSICS-INFORMED CNN FORWARD EXPERIMENT (Z=1..150)")
    print("==================================================================")

    pipeline = PhysicsFeaturePipeline(workspace)
    data = pipeline.load_data()

    X_scaled = data['X_scaled']         # (98, 26)
    Y_level1 = data['Y_level1']         # (98, 20)
    spectra_1d = data['spectra_1d']     # (98, 2280)
    wavelengths = data['wavelengths']   # (2280,)
    z_master = data['Z_master']
    period_master = data['period_master']
    block_master = data['block_master']
    zeff_master = data['zeff_master']
    sym_master = data['sym_master']

    out_dir = os.path.join(workspace, r"05_EXPERIMENTS\exp02_pics_net_forward")
    fig_dir = os.path.join(workspace, r"06_REPORTS\figures")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Compute device: {device}")

    splits = make_stratified_5fold(period_master * 100 + z_master, n_splits=5, seed=42)

    # ==================================================================
    # 1. LEVEL 1: MACROSCOPIC OBSERVABLES 5-FOLD CV
    # ==================================================================
    print("\n--- Running Level 1: Macroscopic Observables 5-Fold CV ---")
    target_names = ['peak_count', 'cie_x', 'cie_y', 'energy_centroid']
    l1_results = []

    for t_idx, t_name in enumerate(target_names):
        y_target = Y_level1[:, t_idx]
        model_builders = {
            'Ridge': lambda: NumpyRidge(alpha=1.0),
            'Random Forest': lambda: NumpyRandomForest(n_estimators=80, max_depth=6, random_state=42),
            'Gradient Boosting': lambda: NumpyGradientBoosting(n_estimators=80, lr=0.08, max_depth=3, random_state=42),
            'Gaussian Process': lambda: NumpyGaussianProcessRBF(alpha_noise=0.15),
        }
        for m_name, mk in model_builders.items():
            y_preds = np.zeros(len(y_target), dtype=np.float32)
            for tr_idx, val_idx in splits:
                m = mk()
                m.fit(X_scaled[tr_idx], y_target[tr_idx])
                y_preds[val_idx] = m.predict(X_scaled[val_idx])
            r2 = r2_score_np(y_target, y_preds)
            mae = mae_np(y_target, y_preds)
            l1_results.append({
                'Target': t_name,
                'Model': m_name,
                'CV_R2': round(float(r2), 4),
                'CV_MAE': round(float(mae), 4)
            })

    # PICS-Observable-Net (normalized targets during MLP training for numerical stability)
    torch.manual_seed(42)
    y_obs_preds = np.zeros((len(Y_level1), 4), dtype=np.float32)
    for tr_idx, val_idx in splits:
        ym = np.mean(Y_level1[tr_idx], axis=0)
        ys = np.where(np.std(Y_level1[tr_idx], axis=0) < 1e-6, 1.0, np.std(Y_level1[tr_idx], axis=0))
        Y_tr_norm = (Y_level1[tr_idx] - ym) / ys

        net = PICSObservableNet(in_features=X_scaled.shape[1], out_dim=20).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        X_tr_t = torch.tensor(X_scaled[tr_idx], dtype=torch.float32, device=device)
        Y_tr_t = torch.tensor(Y_tr_norm, dtype=torch.float32, device=device)
        X_v_t = torch.tensor(X_scaled[val_idx], dtype=torch.float32, device=device)

        net.train()
        for ep in range(180):
            opt.zero_grad()
            p = net(X_tr_t)
            loss = F.mse_loss(p, Y_tr_t)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            p_val = net(X_v_t).cpu().numpy() * ys + ym
            y_obs_preds[val_idx] = p_val[:, :4]

    for t_idx, t_name in enumerate(target_names):
        r2 = r2_score_np(Y_level1[:, t_idx], y_obs_preds[:, t_idx])
        mae = mae_np(Y_level1[:, t_idx], y_obs_preds[:, t_idx])
        l1_results.append({
            'Target': t_name,
            'Model': 'PICS-Observable-Net',
            'CV_R2': round(float(r2), 4),
            'CV_MAE': round(float(mae), 4)
        })

    l1_csv = os.path.join(out_dir, "level1_observables_benchmark.csv")
    save_dict_list_csv(l1_csv, ['Target', 'Model', 'CV_R2', 'CV_MAE'], l1_results)
    print(f"Saved Level 1 Benchmark to {l1_csv}")
    for row in l1_results:
        if row['Target'] == 'peak_count' or row['Model'] in ('Random Forest', 'Gradient Boosting'):
            print(f"  {row['Target']:16s} | {row['Model']:20s} | R2={row['CV_R2']:7.4f} | MAE={row['CV_MAE']:7.4f}")

    # ==================================================================
    # 2. LEVEL 2: PHYSICS-INFORMED CNN ABLATION STUDY (5-FOLD CV)
    # ==================================================================
    print("\n--- Running Level 2: PI-CNN Spectral Generator Ablation Study ---")
    loss_pics = PICSSpectralLoss(
        wavelengths, lambda_w1=1.5, lambda_ms=2.5, lambda_cie=3.0, lambda_sparse=0.25, device=device
    )

    ablation_configs = [
        ('Variant 1 (Baseline MSE)', {'mode': 'mse', 'proto': False, 'sparse': False, 'cie': False}),
        ('Variant 2 (MSE + Sparsity)', {'mode': 'mse', 'proto': False, 'sparse': True, 'cie': False}),
        ('Variant 3 (MSE + CIE Loss)', {'mode': 'mse', 'proto': True, 'sparse': True, 'cie': True}),
        ('Variant 4 (Full PI-CNN)', {'mode': 'pics', 'proto': True, 'sparse': True, 'cie': True}),
    ]

    ablation_results = []
    trained_full_ensemble = []
    full_cv_predictions = np.zeros_like(spectra_1d)

    for var_name, cfg in ablation_configs:
        print(f"Training {var_name}...")
        torch.manual_seed(42)
        all_pred = np.zeros_like(spectra_1d)
        fold_models = []

        for fold_idx, (tr_idx, val_idx) in enumerate(splits):
            gen = PICSGeneratorNet(in_features=X_scaled.shape[1], out_dim=2280).to(device)
            X_tr_t = torch.tensor(X_scaled[tr_idx], dtype=torch.float32, device=device)
            S_tr_t = torch.tensor(spectra_1d[tr_idx], dtype=torch.float32, device=device)
            X_v_t = torch.tensor(X_scaled[val_idx], dtype=torch.float32, device=device)

            if cfg['proto']:
                gen.set_prototypes(X_tr_t, S_tr_t)

            optimizer = torch.optim.AdamW(gen.parameters(), lr=4e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=140)
            loo_idx = torch.arange(len(tr_idx), device=device) if cfg['proto'] else None

            gen.train()
            for ep in range(140):
                optimizer.zero_grad()
                pred = gen(X_tr_t, leave_one_out_idx=loo_idx)

                if cfg['mode'] == 'mse':
                    loss = F.mse_loss(pred, S_tr_t) * 5.0
                    if cfg['sparse']:
                        loss = loss + 0.25 * torch.mean(torch.abs(pred))
                    if cfg['cie']:
                        cie_t, xyz_t = loss_pics.calc_cie_xyz_norm(S_tr_t)
                        cie_p, xyz_p = loss_pics.calc_cie_xyz_norm(pred)
                        loss = loss + 3.0 * (torch.mean(torch.sum((cie_t - cie_p) ** 2, dim=-1))
                                             + 0.5 * torch.mean(torch.sum((xyz_t - xyz_p) ** 2, dim=-1)))
                else:
                    loss_dict = loss_pics(pred, S_tr_t)
                    # Anchor amplitude scale cleanly alongside optimal transport + multi-scale + CIE
                    loss = loss_dict['total_loss'] + 2.0 * loss_dict['ms_loss'] + 4.0 * F.mse_loss(pred, S_tr_t)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

            # Strictly held-out evaluation on val_idx (zero baseline + peak normalization)
            pred_val = gen.predict_clean(X_v_t)
            all_pred[val_idx] = pred_val
            fold_models.append(gen)

        if var_name == 'Variant 4 (Full PI-CNN)':
            trained_full_ensemble = fold_models
            full_cv_predictions = all_pred.copy()

        t_tensor = torch.tensor(spectra_1d, dtype=torch.float32, device=device)
        p_tensor = torch.tensor(all_pred, dtype=torch.float32, device=device)
        with torch.no_grad():
            w1_val = loss_pics.calc_wasserstein_1d(t_tensor, p_tensor).item()
            ms_val = loss_pics.calc_multiscale_l1(t_tensor.unsqueeze(1), p_tensor.unsqueeze(1)).item()
            cie_t = loss_pics.calc_cie_xy(t_tensor)
            cie_p = loss_pics.calc_cie_xy(p_tensor)
            cie_dist = torch.mean(torch.sqrt(torch.sum((cie_t - cie_p) ** 2, dim=-1))).item()
            point_mse = F.mse_loss(p_tensor, t_tensor).item()

        ablation_results.append({
            'Architecture / Loss Formulation': var_name,
            'Wasserstein W1': round(float(w1_val), 4),
            'Multi-Scale L1': round(float(ms_val), 4),
            'CIE Delta-xy': round(float(cie_dist), 4),
            'Pointwise MSE': round(float(point_mse), 4)
        })
        print(f"  -> W1={w1_val:.4f} | MS_L1={ms_val:.4f} | CIE_d={cie_dist:.4f} | MSE={point_mse:.4f}")

    ablation_csv = os.path.join(out_dir, "level2_ablation_results.csv")
    save_dict_list_csv(
        ablation_csv,
        ['Architecture / Loss Formulation', 'Wasserstein W1', 'Multi-Scale L1', 'CIE Delta-xy', 'Pointwise MSE'],
        ablation_results
    )
    print(f"Saved Level 2 Ablation to {ablation_csv}")

    np.savez_compressed(
        os.path.join(out_dir, "pics_net_cv_predictions.npz"),
        true_spectra=spectra_1d, pred_spectra=full_cv_predictions, wavelengths=wavelengths
    )

    # Save fold models and train full-library prototype reference model for open-source export
    torch.save({
        'fold_state_dicts': [m.state_dict() for m in trained_full_ensemble],
        'scaler_mean': pipeline.scaler.mean_,
        'scaler_scale': pipeline.scaler.scale_,
        'wavelengths': wavelengths,
        'feature_names': data['feature_names'],
        'full_X_scaled': X_scaled,
        'full_spectra_1d': spectra_1d
    }, os.path.join(out_dir, "pi_cnn_ensemble_weights.pt"))

    # ==================================================================
    # 3. LEVEL 3: HIGHER & HYPOTHETICAL ELEMENT EXTRAPOLATION (Z=85..150)
    # ==================================================================
    print("\n--- Running Level 3: Extrapolation for Z=85 and Period 8 Elements (Z=100..150) ---")
    X_extrap_scaled = data['X_extrap_scaled']
    z_extrap = data['Z_extrap']
    sym_extrap = data['sym_extrap']
    name_extrap = data['name_extrap']

    X_ext_t = torch.tensor(X_extrap_scaled, dtype=torch.float32, device=device)
    ens_preds = []
    for m in trained_full_ensemble:
        ens_preds.append(m.predict_clean(X_ext_t))  # (52, 2280) per fold
    ens_preds = np.stack(ens_preds, axis=0)          # (5, 52, 2280)

    mean_extrap = np.mean(ens_preds, axis=0)         # (52, 2280)
    std_extrap = np.std(ens_preds, axis=0)           # (52, 2280)

    # Zero residual uncertainty pedestal cleanly and normalize ensemble mean to peak 1
    for i in range(len(mean_extrap)):
        pk = float(np.max(mean_extrap[i]))
        if pk > 1e-8:
            mean_extrap[i] /= pk
            std_extrap[i] /= pk

    upper_extrap = np.clip(mean_extrap + 1.96 * std_extrap, 0.0, 1.25)
    lower_extrap = np.maximum(0.0, mean_extrap - 1.96 * std_extrap)

    # Save Astatine (Z=85) detailed profile CSV
    at_row_idx = int(np.where(z_extrap == 85)[0][0])
    at_mean = mean_extrap[at_row_idx]
    at_std = std_extrap[at_row_idx]
    at_lower = lower_extrap[at_row_idx]
    at_upper = upper_extrap[at_row_idx]

    at_csv = os.path.join(out_dir, "astatine_Z85_predicted_spectrum.csv")
    at_rows_csv = [
        {
            'wavelength_nm': f"{wavelengths[k]:.4f}",
            'predicted_intensity': f"{at_mean[k]:.6f}",
            'std_uncertainty': f"{at_std[k]:.6f}",
            'ci_lower_95': f"{at_lower[k]:.6f}",
            'ci_upper_95': f"{at_upper[k]:.6f}"
        }
        for k in range(len(wavelengths))
    ]
    save_dict_list_csv(at_csv, ['wavelength_nm', 'predicted_intensity', 'std_uncertainty', 'ci_lower_95', 'ci_upper_95'], at_rows_csv)

    # Build summary CSV across all 52 extrapolation elements (Z=85, 100..150)
    extrap_summary_rows = []
    hc_eV_nm = 1239.84193
    for i, z_val in enumerate(z_extrap):
        prof = mean_extrap[i]
        pks, _ = find_peaks(prof, height=0.05, prominence=0.04, distance=5)
        dom_wl = float(wavelengths[np.argmax(prof)])
        dom_ev = hc_eV_nm / dom_wl
        s_sum = float(np.sum(prof)) + 1e-9
        wl_cent = float(np.sum((prof / s_sum) * wavelengths))
        with torch.no_grad():
            xy = loss_pics.calc_cie_xy(torch.tensor(prof[None, :], dtype=torch.float32, device=device)).cpu().numpy()[0]
        rgb = spec_to_integrated_srgb(prof, wavelengths)
        r_i, g_i, b_i = int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
        hex_str = f"#{r_i:02X}{g_i:02X}{b_i:02X}"
        extrap_summary_rows.append({
            'Z': int(z_val),
            'symbol': sym_extrap[i],
            'name': name_extrap[i],
            'predicted_peaks': int(len(pks)),
            'dominant_wl_nm': round(dom_wl, 2),
            'dominant_eV': round(dom_ev, 3),
            'wavelength_centroid_nm': round(wl_cent, 2),
            'cie_x': round(float(xy[0]), 4),
            'cie_y': round(float(xy[1]), 4),
            'srgb_hex': hex_str
        })

    ext_sum_csv = os.path.join(out_dir, "extrapolated_spectra_Z85_to_Z150.csv")
    save_dict_list_csv(
        ext_sum_csv,
        ['Z', 'symbol', 'name', 'predicted_peaks', 'dominant_wl_nm', 'dominant_eV',
         'wavelength_centroid_nm', 'cie_x', 'cie_y', 'srgb_hex'],
        extrap_summary_rows
    )
    print(f"Saved Extrapolation Summary up to Z=150: {ext_sum_csv}")
    for row in extrap_summary_rows:
        if row['Z'] in (85, 118, 120, 137, 150):
            print(f"  Z={row['Z']:3d} ({row['symbol']:3s}): Peaks={row['predicted_peaks']:3d}, PeakWl={row['dominant_wl_nm']:.2f} nm, Centroid={row['wavelength_centroid_nm']:.2f} nm, CIE=({row['cie_x']:.3f},{row['cie_y']:.3f}), sRGB={row['srgb_hex']}")

    # Save detailed showcase array for Z=85, 118, 120, 137, 150
    showcase_zs = [85, 118, 120, 137, 150]
    showcase_idx = [int(np.where(z_extrap == zv)[0][0]) for zv in showcase_zs]
    np.savez_compressed(
        os.path.join(out_dir, "extrapolated_profiles_Z85_118_120_137_150.npz"),
        Z=np.array(showcase_zs),
        mean=mean_extrap[showcase_idx],
        lower=lower_extrap[showcase_idx],
        upper=upper_extrap[showcase_idx],
        wavelengths=wavelengths
    )

    # ==================================================================
    # 4. PUBLICATION FIGURES 03, 04, 05 VIA PIL PLOTTER (300 DPI)
    # ==================================================================
    print("\n--- Rendering Publication Figures 03, 04, 05 (PIL High-DPI) ---")

    # FIGURE 03: Periodic Spectral Physics Atlas
    fig3 = PilFigure(width=2400, height=1800)
    fig3.text(1200, 38, "Periodic Spectral Physics Atlas Across 98 Empirical Elements", size=30, bold=True, anchor="mt")

    # Panel A: Peak count vs Z by block
    axA = PilAxes(fig3, (150, 145, 1090, 800), (0, 102), (0, 325),
                  title="A. Spectral Complexity (Active Lines vs. Atomic Number Z)",
                  xlabel="Atomic Number Z", ylabel="Active Emission Lines",
                  xticks=[1, 20, 40, 60, 80, 99], yticks=[0, 50, 100, 150, 200, 250, 300])
    blk_cols = {'s': (65, 105, 225), 'p': (255, 140, 0), 'd': (34, 139, 34), 'f': (220, 20, 60)}
    for blk in ['s', 'p', 'd', 'f']:
        mask = (block_master == blk)
        axA.scatter(z_master[mask], data['targets_dict']['peak_count'][mask], colors=blk_cols[blk], radius=7)
    axA.legend([(f"{b}-block", blk_cols[b], "dot") for b in ['s', 'p', 'd', 'f']], loc="tl")

    # Panel B: Shannon Entropy vs Slater Z_eff (ALL POSITIVE Z_eff in [1.0, 10.5])
    z_min_b = float(np.floor(np.min(zeff_master)))
    z_max_b = float(np.ceil(np.max(zeff_master)))
    axB = PilAxes(fig3, (1330, 145, 2200, 800), (0.0, z_max_b + 0.5), (3.0, 10.6),
                  title="B. Spectral Entropy vs. Effective Nuclear Charge Z_eff",
                  xlabel="Slater Effective Nuclear Charge Z_eff", ylabel="Spectral Entropy (bits)",
                  xticks=np.linspace(0, 10, 6), yticks=[3.5, 5.0, 6.5, 8.0, 9.5])
    per_norm = (period_master - 1.0) / 6.0
    per_cols = [colormap_viridis(float(t)) for t in per_norm]
    axB.scatter(zeff_master, data['targets_dict']['spectral_entropy'], colors=per_cols, radius=7)
    # Colorbar for Period 1..7
    cb_x0, cb_x1, cb_y0, cb_y1 = 2230, 2265, 145, 800
    for py in range(cb_y0, cb_y1 + 1):
        frac = 1.0 - (py - cb_y0) / float(cb_y1 - cb_y0)
        fig3.line([(cb_x0, py), (cb_x1, py)], color=colormap_viridis(frac), width=1)
    fig3.rect(cb_x0, cb_y0, cb_x1, cb_y1, outline=(40, 40, 40), width=1.5)
    for p_val in range(1, 8):
        cy = cb_y1 - ((p_val - 1.0) / 6.0) * (cb_y1 - cb_y0)
        fig3.text(cb_x1 + 10, cy, f"{p_val}", size=16, anchor="lm")
    fig3.rotated_text(2335, (cb_y0 + cb_y1) // 2, "Period", angle=90, size=18, bold=True)

    # Panel C: CIE 1931 Chromaticity Diagram
    axC = PilAxes(fig3, (150, 965, 1090, 1660), (0.05, 0.72), (0.05, 0.85),
                  title="C. CIE 1931 Chromaticity (x, y) of Atomic Emissions",
                  xlabel="CIE x", ylabel="CIE y",
                  xticks=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], yticks=[0.1, 0.3, 0.5, 0.7])
    cmf_x, cmf_y, cmf_z = loss_pics._get_cie_cmf(np.linspace(380, 700, 120))
    tot_cmf = cmf_x + cmf_y + cmf_z + 1e-8
    axC.plot(cmf_x / tot_cmf, cmf_y / tot_cmf, color=(120, 120, 120), width=2.5, dashed=True)
    cie_xy = data['targets_dict']['cie_xy']
    true_rgb_u8 = [(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)) for c in data['targets_dict']['composite_srgb']]
    axC.scatter(cie_xy[:, 0], cie_xy[:, 1], colors=true_rgb_u8, radius=8)
    for sym_lbl in ['H', 'He', 'Na', 'Hg', 'Fe', 'Ne', 'Cu', 'Au']:
        if sym_lbl in sym_master:
            idx = sym_master.index(sym_lbl)
            px, py = axC.mx(cie_xy[idx, 0]), axC.my(cie_xy[idx, 1])
            fig3.rect(px + 8, py - 24, px + 48, py - 2, fill=(255, 255, 255, 210), outline=(140, 140, 140), width=1)
            fig3.text(px + 28, py - 13, sym_lbl, size=15, bold=True, anchor="mm")

    # Panel D: 16-Band Photon Energy Heatmap
    axD = PilAxes(fig3, (1330, 965, 2200, 1660), (1, 99), (1.63, 3.26),
                  title="D. 16-Band Photon Energy Distribution (Z=1..99)",
                  xlabel="Atomic Number Z", ylabel="Photon Energy (eV)",
                  xticks=[1, 20, 40, 60, 80, 99], yticks=[1.8, 2.1, 2.4, 2.7, 3.0])
    bands = data['targets_dict']['energy_bands']  # (98, 16)
    hm_arr = np.zeros((16, 98, 3), dtype=np.uint8)
    bmax = max(float(np.max(bands)), 1e-4)
    for b_i in range(16):
        for e_i in range(98):
            col = colormap_magma(float(bands[e_i, 15 - b_i] / (0.65 * bmax)))
            hm_arr[b_i, e_i] = col
    hm_img = Image.fromarray(hm_arr, mode="RGB").resize((2200 - 1330, 1660 - 965), Image.Resampling.NEAREST)
    fig3.paste_pil(hm_img, 1330, 965, 2200, 1660)
    # Redraw panel D box outline cleanly
    fig3.rect(1330, 965, 2200, 1660, outline=(40, 40, 40), width=2)
    cb2_x0, cb2_x1, cb2_y0, cb2_y1 = 2230, 2265, 965, 1660
    for py in range(cb2_y0, cb2_y1 + 1):
        frac = 1.0 - (py - cb2_y0) / float(cb2_y1 - cb2_y0)
        fig3.line([(cb2_x0, py), (cb2_x1, py)], color=colormap_magma(frac), width=1)
    fig3.rect(cb2_x0, cb2_y0, cb2_x1, cb2_y1, outline=(40, 40, 40), width=1.5)
    fig3.text(cb2_x1 + 10, cb2_y0 + 10, "High", size=15, anchor="lt")
    fig3.text(cb2_x1 + 10, cb2_y1 - 10, "0.0", size=15, anchor="lb")
    fig3.rotated_text(2335, (cb2_y0 + cb2_y1) // 2, "Energy Fraction", angle=90, size=18, bold=True)

    fig3_path = os.path.join(fig_dir, "fig03_periodic_spectral_physics_atlas.png")
    fig3.save(fig3_path, dpi=300)
    print(f"Saved: {fig3_path}")

    # FIGURE 04: PI-CNN Ablation & Out-of-Fold Predictions
    fig4 = PilFigure(width=2400, height=2050)
    fig4.text(1200, 32, "Physics-Informed CNN Forward Generator Ablation & Out-of-Fold CV Reconstructions", size=28, bold=True, anchor="mt")
    fig4.text(1200, 72, "(Panels C-F show held-out 5-fold cross-validation predictions for unseen test elements with clean zeroed baselines)", size=20, bold=False, color=(70, 70, 80), anchor="mt")

    var_labels = ['V1: MSE', 'V2: +Sparse', 'V3: +CIE', 'V4: Full PI-CNN']
    w1_vals = [r['Wasserstein W1'] for r in ablation_results]
    ms_vals = [r['Multi-Scale L1'] for r in ablation_results]
    cie_vals = [r['CIE Delta-xy'] for r in ablation_results]

    max_y_a = max(max(w1_vals), max(ms_vals)) * 1.25
    ax4A = PilAxes(fig4, (150, 165, 1100, 620), (-0.6, 3.6), (0.0, max_y_a),
                   title="A. Loss Ablation: Earth Mover's W1 & Multi-Scale L1",
                   ylabel="Loss Error (Lower = Better)",
                   xticks=[0, 1, 2, 3], xticklabels=var_labels)
    for idx in range(4):
        ax4A.bar(idx - 0.18, 0.32, w1_vals[idx], fill=(65, 105, 225))
        ax4A.bar(idx + 0.18, 0.32, ms_vals[idx], fill=(215, 45, 70))
    ax4A.legend([("Wasserstein W1", (65, 105, 225), "box"), ("Multi-Scale L1", (215, 45, 70), "box")], loc="tr")

    min_c, max_c = min(cie_vals) * 0.85, max(cie_vals) * 1.12
    ax4B = PilAxes(fig4, (1320, 165, 2270, 620), (-0.4, 3.4), (min_c, max_c),
                   title="B. Colour Fidelity: CIE 1931 Error Delta(x, y)",
                   ylabel="CIE Chromaticity Error",
                   xticks=[0, 1, 2, 3], xticklabels=var_labels)
    ax4B.plot([0, 1, 2, 3], cie_vals, color=(20, 120, 50), width=3.5)
    ax4B.scatter([0, 1, 2, 3], cie_vals, colors=(20, 120, 50), radius=8)

    sample_elems = [('C', 'H', 1), ('D', 'He', 2), ('E', 'Na', 11), ('F', 'Hg', 80)]
    boxes_cdef = [
        (150, 770, 1100, 1280),
        (1320, 770, 2270, 1280),
        (150, 1430, 1100, 1940),
        (1320, 1430, 2270, 1940),
    ]
    for (p_let, sym, z_val), bx in zip(sample_elems, boxes_cdef):
        e_idx = sym_master.index(sym)
        y_t = spectra_1d[e_idx]
        y_p = full_cv_predictions[e_idx]
        ax_s = PilAxes(fig4, bx, (380, 760), (-0.03, 1.08),
                       title=f"{p_let}. Held-Out CV Reconstruction: {sym} (Z={z_val})",
                       xlabel="Wavelength (nm)", ylabel="Norm. Intensity",
                       xticks=[400, 460, 520, 580, 640, 700, 760], yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_s.plot(wavelengths, y_t, color=(25, 25, 25), width=2.2)
        ax_s.plot(wavelengths, y_p, color=(220, 20, 60), width=2.0, dashed=True)
        ax_s.legend([("True Emission Lines", (25, 25, 25), "line"), ("PI-CNN Held-Out Pred.", (220, 20, 60), "dash")], loc="tr")

    fig4_path = os.path.join(fig_dir, "fig04_pics_net_forward_ablation_and_predictions.png")
    fig4.save(fig4_path, dpi=300)
    print(f"Saved: {fig4_path}")

    # FIGURE 06: Higher-Order Element Extrapolation & 2D RGB Barcodes
    fig5 = PilFigure(width=2500, height=1900)
    fig5.text(1250, 32, "PI-CNN Higher-Order Element Extrapolation & Predicted 2D Colour Barcodes", size=28, bold=True, anchor="mt")

    # Left Top: Group 17 Halogen Cascade F -> Cl -> Br -> I -> At (Z=85)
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

    # Left Bottom: Hypothetical Period 8 Superheavy Extrapolation Z=118, 120, 137, 150
    ax5B = PilAxes(fig5, (140, 1080, 1480, 1800), (380, 760), (-0.15, 5.75),
                   title="B. Superheavy & Period 8 Extrapolations (Z=118 to Z=150)",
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

    # Right Panel: Reconstructed 2D Glowing RGB Spectral Barcodes & Integrated Swatches
    fig5.text(1990, 120, "C. 2D RGB Spectral Barcodes & Emission Glow", size=22, bold=True, anchor="md")
    strip_items = [
        ("F (Z=9) True", spectra_1d[sym_master.index('F')], data['targets_dict']['composite_srgb'][sym_master.index('F')]),
        ("Cl (Z=17) True", spectra_1d[sym_master.index('Cl')], data['targets_dict']['composite_srgb'][sym_master.index('Cl')]),
        ("Br (Z=35) True", spectra_1d[sym_master.index('Br')], data['targets_dict']['composite_srgb'][sym_master.index('Br')]),
        ("I (Z=53) True", spectra_1d[sym_master.index('I')], data['targets_dict']['composite_srgb'][sym_master.index('I')]),
        ("At (Z=85) Pred.", at_mean, spec_to_integrated_srgb(at_mean, wavelengths)),
        ("Og (Z=118) Pred.", mean_extrap[int(np.where(z_extrap == 118)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 118)[0][0])], wavelengths)),
        ("Ubn (Z=120) Pred.", mean_extrap[int(np.where(z_extrap == 120)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 120)[0][0])], wavelengths)),
        ("Uts (Z=137) Pred.", mean_extrap[int(np.where(z_extrap == 137)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 137)[0][0])], wavelengths)),
        ("Upn (Z=150) Pred.", mean_extrap[int(np.where(z_extrap == 150)[0][0])], spec_to_integrated_srgb(mean_extrap[int(np.where(z_extrap == 150)[0][0])], wavelengths)),
    ]
    y_cursor = 170
    row_h = 110
    gap = 65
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
    print(f"Saved: {fig5_path}")


if __name__ == '__main__':
    run()
