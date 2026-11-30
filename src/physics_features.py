import os
import csv
import numpy as np


class NumpyStandardScaler:
    """Drop-in numpy replacement for sklearn.preprocessing.StandardScaler."""
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit_transform(self, X):
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        return (X - self.mean_) / self.scale_

    def transform(self, X):
        return (X - self.mean_) / self.scale_


def _read_csv_dicts(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class PhysicsFeaturePipeline:
    def __init__(self, workspace_path):
        self.workspace = workspace_path
        self.master_csv = os.path.join(workspace_path, r"02_DATA\processed\master_elemental_quantum_pubchem_features.csv")
        self.extrap_csv = os.path.join(workspace_path, r"02_DATA\processed\elemental_quantum_properties_extrapolation.csv")
        self.all_150_csv = os.path.join(workspace_path, r"data\extended_periodic_quantum_descriptors.csv")
        self.targets_csv = os.path.join(workspace_path, r"02_DATA\processed\elemental_spectral_summary_targets.csv")
        self.spectra_npz = os.path.join(workspace_path, r"02_DATA\processed\spectra_1d_grayscale.npz")
        self.rgb_npz = os.path.join(workspace_path, r"02_DATA\processed\spectra_1d_rgb_tensor.npz")

        self.feature_cols = [
            'Z', 'atomic_mass', 'period', 'group',
            'valence_s', 'valence_p', 'valence_d', 'valence_f',
            'ground_term_L', 'ground_term_S', 'ground_term_J',
            'ionization_energy_1_eV', 'ionization_energy_2_eV', 'ionization_energy_3_eV',
            'electronegativity_pauling', 'atomic_radius_pm', 'dipole_polarizability_au',
            'slater_Z_eff', 'ElectronAffinity', 'MeltingPoint', 'BoilingPoint', 'Density'
        ]
        self.scaler = NumpyStandardScaler()
        self.hc_eV_nm = 1239.84193
        self.n_energy_bands = 16
        self.energy_bins = np.linspace(1.63, 3.26, self.n_energy_bands + 1)

    def _rows_to_matrix(self, rows):
        blocks = ['s', 'p', 'd', 'f']
        cols = self.feature_cols
        mat = np.zeros((len(rows), len(cols) + len(blocks)), dtype=np.float32)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                mat[i, j] = float(r[c])
            b = str(r['block']).strip()
            for bj, bk in enumerate(blocks):
                mat[i, len(cols) + bj] = 1.0 if b == bk else 0.0
        return mat

    def load_data(self):
        rows_master = _read_csv_dicts(self.master_csv)
        rows_extrap = _read_csv_dicts(self.extrap_csv)
        rows_targets = _read_csv_dicts(self.targets_csv)

        spec_data = np.load(self.spectra_npz)
        rgb_data = np.load(self.rgb_npz)

        wavelengths = spec_data['wavelengths'].astype(np.float32)  # (2280,)
        spectra_1d = spec_data['spectra'].astype(np.float32)       # (98, 2280)
        rgb_tensor = rgb_data['tensor'].astype(np.float32)         # (98, 2280, 3)

        full_feature_cols = self.feature_cols + ['block_s', 'block_p', 'block_d', 'block_f']

        X_raw = self._rows_to_matrix(rows_master)
        X_scaled = self.scaler.fit_transform(X_raw)

        X_extrap_raw = self._rows_to_matrix(rows_extrap)
        X_extrap_scaled = self.scaler.transform(X_extrap_raw)

        # Compute 16-band photon-energy distribution for each element
        photon_energies = self.hc_eV_nm / wavelengths
        band_distributions = np.zeros((len(spectra_1d), self.n_energy_bands), dtype=np.float32)
        for i in range(len(spectra_1d)):
            prof = spectra_1d[i]
            for b in range(self.n_energy_bands):
                low_e, high_e = self.energy_bins[b], self.energy_bins[b + 1]
                mask = (photon_energies >= low_e) & (photon_energies < high_e)
                band_distributions[i, b] = np.sum(prof[mask])
            tot = np.sum(band_distributions[i])
            if tot > 0:
                band_distributions[i] /= tot

        peak_count = np.array([float(r['active_peak_count']) for r in rows_targets], dtype=np.float32)
        cie_xy = np.array([[float(r['cie_x']), float(r['cie_y'])] for r in rows_targets], dtype=np.float32)
        energy_centroid = np.array([float(r['energy_centroid_eV']) for r in rows_targets], dtype=np.float32)
        spectral_entropy = np.array([float(r['spectral_entropy_bits']) for r in rows_targets], dtype=np.float32)

        # True average optical RGB colour directly integrated from the 2280x3 RGB tensor
        # Normalized to peak channel luminosity [0, 1] so colour swatches faithfully match RGB emission lines
        integrated_rgb = np.sum(rgb_tensor, axis=1)  # (98, 3)
        max_rgb = np.max(integrated_rgb, axis=1, keepdims=True)
        max_rgb = np.where(max_rgb < 1e-8, 1.0, max_rgb)
        composite_srgb_true = np.clip(integrated_rgb / max_rgb, 0.0, 1.0).astype(np.float32)

        targets_dict = {
            'peak_count': peak_count,
            'cie_xy': cie_xy,
            'energy_centroid': energy_centroid,
            'spectral_entropy': spectral_entropy,
            'energy_bands': band_distributions,
            'composite_srgb': composite_srgb_true,
        }

        Y_level1 = np.column_stack([
            peak_count,
            cie_xy,
            energy_centroid,
            band_distributions,
        ]).astype(np.float32)

        block_map = {'s': 0, 'p': 1, 'd': 2, 'f': 3}
        z_master = np.array([int(float(r['Z'])) for r in rows_master], dtype=np.int32)
        period_master = np.array([int(float(r['period'])) for r in rows_master], dtype=np.int32)
        block_master = np.array([str(r['block']).strip() for r in rows_master])
        zeff_master = np.array([float(r['slater_Z_eff']) for r in rows_master], dtype=np.float32)
        sym_master = [str(r['symbol']).strip() for r in rows_master]
        name_master = [str(r['name']).strip() for r in rows_master]

        z_extrap = np.array([int(float(r['Z'])) for r in rows_extrap], dtype=np.int32)
        sym_extrap = [str(r['symbol']).strip() for r in rows_extrap]
        name_extrap = [str(r['name']).strip() for r in rows_extrap]

        strat_labels = period_master * 10 + np.array([block_map[b] for b in block_master], dtype=np.int32)

        return {
            'rows_master': rows_master,
            'rows_extrap': rows_extrap,
            'rows_targets': rows_targets,
            'Z_master': z_master,
            'period_master': period_master,
            'block_master': block_master,
            'zeff_master': zeff_master,
            'sym_master': sym_master,
            'name_master': name_master,
            'Z_extrap': z_extrap,
            'sym_extrap': sym_extrap,
            'name_extrap': name_extrap,
            'X_scaled': X_scaled,
            'X_raw': X_raw,
            'X_extrap_scaled': X_extrap_scaled,
            'X_extrap_raw': X_extrap_raw,
            'scaler': self.scaler,
            'feature_names': full_feature_cols,
            'wavelengths': wavelengths,
            'photon_energies': photon_energies,
            'spectra_1d': spectra_1d,
            'rgb_tensor': rgb_tensor,
            'targets_dict': targets_dict,
            'Y_level1': Y_level1,
            'strat_labels': strat_labels,
            'energy_bins': self.energy_bins,
        }
