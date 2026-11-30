# Physics-Informed Convolutional Neural Networks for Atomic Emission Spectra Prediction and Higher-Order Element Extrapolation

**Author:** Shashaank CD  
**Affiliation:** School of Mechanical Engineering, Manipal Institute of Technology (MIT), Manipal Academy of Higher Education (MAHE), Manipal, Karnataka 576104, India  
**Date:** November 2026  

---

## Overview

This repository provides the full reproducible codebase, trained $5$-fold PyTorch ensemble checkpoints, periodic/quantum descriptor tables, and standalone prediction CLI for **PI-CNN (Physics-Informed Convolutional Neural Networks)** applied to visible atomic emission spectroscopy ($\lambda \in [380.00,\,760.00]\,\text{nm}$, $2280$ bins).

Key validated highlights:
- **NIST Wavelength Calibration:** Sub-pixel alignment across 17 in-band visible NIST Atomic Spectra Database standards with Mean Absolute Error $\bar{\Delta} = 0.0836\,\text{nm}$ ($0.50\text{ bins}$) and zero boundary clamping.
- **Leakage-Free Cross-Validation:** Eliminates $10.05\times$ scanline replication inflation discovered under row-level random splits (`MSE = 100.37` leaked vs. `1008.57` under strict element-grouped `GroupKFold`).
- **Physics-Informed Forward Synthesis:** Pairs Periodic Kernel Attention, differentiable `grid_sample` wavelength shifting, and `LayerNorm`-stabilized 1D transposed convolutions supervised by 1D Wasserstein-1 ($\mathcal{W}_1$), multi-scale Gaussian pyramid loss, and normalized projective CIE~$1931$ colour loss, reducing held-out $\mathcal{W}_1$ by **86.3%** ($0.5765 \to 0.0788$) and CIE chromaticity error $\Delta_{xy}$ by **76.6%** ($0.5824 \to 0.1363$).
- **Stratified Random-Element Image Comparison:** Achieves a $98$-element out-of-fold median $\mathcal{W}_1$ shift of $23.59\,\text{nm}$ and median CIE $\Delta_{xy} = 0.1092$, visually verified side by side against existing emission plates across all four orbital blocks (`s, p, d, f`).
- **Statistical Higher-Order Extrapolation:** Generates statistical non-relativistic shell-periodicity extrapolations, 2D RGB emission barcodes, and $95\%$ epistemic uncertainty bands up to $Z = 150$ (noting explicitly that relativistic QED and Dirac--Fock spin--orbit couplings above $Z > 118$ remain outside empirical $Z \le 99$ training data).
- **Robust Optical Identification:** A $3$-scale contrastive Voigt-robust `PICSEncoderNet` achieves **100.00% Top-1 accuracy** ($\text{MRR} = 1.0000$) across 8 of 9 spectrometer stress regimes ($\pm 0.8\text{ nm}$ and $\pm 2.5\text{ nm}$ wavelength drift, Voigt broadening, $20/10/5\text{ dB}$ noise, and composite stress).

![Stratified Random-Element Visual Comparison](examples/fig05_random_elements_image_comparison.png)

---

## Repository Structure

```text
.
├── checkpoints/
│   ├── pi_cnn_emission_spectra_checkpoint.pt
│   └── pics_encoder_weights.pt
├── data/
│   ├── elemental_spectral_summary_targets.csv
│   ├── extended_periodic_quantum_descriptors.csv
│   ├── higher_order_extrapolated_spectra.csv
│   ├── master_elemental_quantum_pubchem_features.csv
│   ├── nist_calibration_audit.csv
│   ├── random_elements_cv_comparison.csv
│   └── retrieval_benchmark_results.csv
├── examples/
│   ├── fig05_random_elements_image_comparison.png
│   ├── fig06_higher_order_extrapolation.png
│   └── Z_85_At_predicted_spectrum_and_barcode.png
├── experiments/
│   ├── generate_random_element_comparison.py
│   ├── run_forward_experiment.py
│   └── run_retrieval_experiment.py
├── inference/
│   └── predict_spectrum.py
├── src/
│   ├── build_z1_to_z150_properties.py
│   ├── physics_features.py
│   ├── pics_models.py
│   ├── pil_plotter.py
│   └── spectral_loss.py
├── CITATION.cff
├── LICENSE
├── README.md
├── SHA256SUMS.txt
└── requirements.txt
```

---

## Quick Start

Install dependencies:
```bash
pip install -r requirements.txt
```

Predict the visible emission spectrum, $95\%$ epistemic confidence bounds, CSV table, and 2D RGB emission barcode for any element (`1..150`):
```bash
# Example 1: Astatine (Z = 85, unmeasured in reference plates)
python inference/predict_spectrum.py --Z 85 --output_dir ./examples

# Example 2: Higher-order Period 8 statistical extrapolation (Z = 150)
python inference/predict_spectrum.py --Z 150 --output_dir ./examples

# Example 3: Terbium (Z = 65)
python inference/predict_spectrum.py --Z 65 --output_dir ./examples
```

*(Note: Full raw-condensed `$98 \times 2280$` spectral tensors and out-of-fold `.npz` archives are hosted in the linked Zenodo Dataset DOI alongside `pi_cnn_emission_spectra_checkpoint.pt`.)*

---

## Release Cross-Links (Update After Upload)

- **GitHub Code Repository:** `https://github.com/PENDING_GITHUB_USERNAME/atomic-emission-spectra-pi-cnn`
- **Zenodo Dataset & Checkpoints DOI:** `10.5281/zenodo.PENDING_DATASET_DOI` *(Archives condensed spectral tensors, extended descriptor tables, benchmark outputs, and model weights)*
- **Zenodo Preprint DOI:** `10.5281/zenodo.PENDING_PREPRINT_DOI` *(Archives the camera-ready preprint PDF and complete LaTeX source bundle)*
- **Integrity Verification:** Verify all files using `sha256sum -c SHA256SUMS.txt`.
