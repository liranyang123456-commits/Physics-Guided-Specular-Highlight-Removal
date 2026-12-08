# Physics-Guided Multi-View Specular Highlight Removal via Light–Surface Reflectance Disentanglement

Official code, benchmark generator (`MV-Endo-v2`), training/evaluation scripts, and archived metric JSON files for the paper:

> **Physics-Guided Multi-View Specular Highlight Removal via Light–Surface Reflectance Disentanglement**  
> Ranyang Li\*, Nan Wei, Zhipeng Lin, Wufeng Liu, Chao Fan, Junjun Pan\*  
> *Submitted to Pattern Recognition (Elsevier)*

---

## Overview

**MVBRDF-SHR** unifies calibrated 3D world-space reflectance inversion, pose-free multi-frame correspondence fusion, and single-image intrinsic restoration through progressive **light–surface reflectance disentanglement** (`f = f_d + f_s`):

1. **Regime I — Calibrated 3D World-Space Reflectance Inversion (`mvbrdf_shr/world/`, `mv_endo_v2/albedo_solve.py`):**
   - Fits anisotropic 3D Gaussian microfacet primitives coupled on a partition-of-unity simplex (`w_d + rho_s + a = 1`) under an SSIM-free RGB photometric objective (`lambda_SSIM = 0`, resolving the `6.7–10.7x` early SSIM-to-L1 gradient bottleneck), extracting view-consistent diffuse views deterministically by disabling the Cook–Torrance specular lobe (`f_s -> 0`).
   - On calibrated dense triangle meshes, solves dense vertex albedo in seconds via **10-round proximal trimmed-ridge lower-envelope inversion** (`albedo_solve.py`), paired with $K=3$-fold unseen-view cross-fitted confidence gating (`train_fusion_crossfit.py`) and an unsupervised training-view fit check (`PSNR_T >= 40 dB`, `fit_check.py`).
2. **Four-Knob Anatomical Benchmark (`MV-Endo-v2`, `mv_endo_v2/`):**
   - A 48-sequence (`24,576`-frame, `512x512`) multi-view anatomical reflectance dataset built on real colonoscopy C3VD meshes with `7x7` sub-pixel microfacet footprint integration, non-canceling GGX polynomial shading, realistic camera ISP noise/auto-exposure, three trajectories (`orbit`, handheld `video`, axial `approach`), and 18 fixed-exposure station brackets decoupling **source intensity**, **optical polarization** (off-axis linear vs. coaxial crossed polarization), **light direction**, and **camera trajectory** (validated by 50 automated physical/radiometric verification gates in `selftest.py` and `selftest_v2.py`).
3. **Regime II — Pose-Free Multi-Frame Correspondence Fusion (`MVSR`, `mvsr/mv2_model.py`, `mvsr/mv2_train.py`):**
   - Distills 3D surface projections into a glare-immune 4-scale local-correlation correspondence and soft-visibility network (`FlowNet`) whose flow/visibility outputs are detached (`stop-gradient`) from photometric fusion, feeding an identity-initialized residual `Fusion` U-Net trained with an additive non-diluting background penalty (`bg_weight = 0.25`) to eliminate border haze without test-time poses, depth, or light metadata.
4. **Regime III — Intrinsic-Guided Single-Image Restoration (`mvbrdf_shr/models/pipeline_pro.py`, `mvsr/lrc_train.py`, `mvsr/extra_prior.py`, `mvsr/pub_train.py`):**
   - Injects screen-space intrinsic BRDF and lighting cues (7-channel prior or 16-channel explicit dichromatic formation prior `X1_prior`) into either a lightweight 13-channel Res-SE U-Net or a `DHAN+Physics` Transformer trained under synchronized dihedral $D_4$ augmentation, `L1 + 0.5 LPIPS + 0.15 FFT` supervision, and 8-way dihedral test-time augmentation (`+d8`), with overlapped `200x200` Hann-window tiling (`mvsr/tiled.py`) to eliminate full-frame darkening bias.

---

## Consolidated Benchmark Results (Strictly Leak-Free Protocols)

All checkpoints are selected exclusively on validation splits and evaluated once on strictly disjoint held-out views, unseen 3D anatomical meshes, or unseen test splits:

| Regime & Benchmark Suite | Split & Fair Protocol | Raw Input | TSHRNet | Best Prior 2D SOTA | **Ours (PSNR / SSIM)** | **Net Gain** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Regime I: `world_benchmark_v2` Primary** | 10 scenes, 30 unseen views (3k FT 2D) | 35.00 / .975 | 35.59 / .981 | 37.45 / .987 (DHAN FT) | **55.14** (3D: **53.91 / .999**) | **+17.69 dB** |
| **Regime I: `world_benchmark_v2` Untouched** | 10 scenes, 30 unseen views (one-shot) | 36.15 | 35.65 | 37.75 (DHAN FT) | **55.44** (3D: **53.87**) | **+17.69 dB** |
| **Regime I: `world_benchmark_material`** | 8 `(r, m)` scenes, 24 unseen views | 32.37 | 33.14 | 33.64 (DHAN FT) | **53.26** (3D: **51.63**) | **+19.62 dB** |
| **Regime I: Unknown Light / Cross-BRDF** | 10 scenes: Joint Light / Aniso / Coat | 16.7–41.8 | 35.59 (clean) | 37.45 (DHAN, clean) | **53.06 / 48.72 / 52.71** | **+11–16 dB** |
| **Regime I: `MV-Endo-v1` Lower Envelope** | 11 C3VD val/test seqs (8 stereo frames) | 26.89 (HDR) | — | 31.02 (fixed guess) | **49.14–57.48** (8/11) / **43.44** HDR | **Sub-LSB** |
| **Regime II: `MV-Endo-v2` Highlight Crops** | 187 val crops (`200^2`, 4k FT 2D) | 30.24 | 41.35 | 44.19 (DHAN FT) | **44.91** (Ours-Single) | **+0.72 dB** |
| **Regime II: `MV-Endo-v2` Validation** | 234 frames, 9 seqs (`200^2` win / `512^2`) | 30.40 / .855 | 40.51 / .957 | 43.75 / .961 (DHAN FT) | **46.15 / .993** (**46.13** full) | **+2.41 dB** |
| **Regime II: `MV-Endo-v2` Unseen-Mesh Test** | 234 frames, unseen `cecum2/sig2/tube` | 32.06 / .889 | 39.80 / .964 | 43.34 / .969 (DHAN FT) | **44.03 / .990** (**43.99** full) | **+0.69 dB** |
| **Regime III: SHIQ Unseen Test** | 500 unseen (`14501–15000`, val-sel.) | 26.26 / .921 | 32.82 / .955 | 34.50 / **.979** (Neural DRM) | **35.19** / .967 (**34.93** 1x) | **+0.69 dB** |
| **Regime III: NSH Real Paired** | 360 test pairs (`256^2`, val-sel. FT) | 33.22 / .972 | 32.46 / .902 | 38.92 / .984 (DHAN FT) | **41.50 / .988** (1k: 38.91) | **+2.58 dB** |
| **Regime III: ICTPolarReal Strong Glare** | 45 strongest-glare real OLAT sums (ZS) | 15.66 / .667 | 19.39 / .695 | 20.06 / .728 (DHAN ZS) | **20.47 / .734** (**20.37** 1x) | **+0.41 dB** |
| **Regime III: ICTPolarReal Static / OLAT** | 18 all-lights-on / 270 relit real (ZS) | 17.40 / 18.15 | 20.01 / 21.29 | 20.14 / **22.56** (DHAN ZS) | **20.55 / .801** \| 22.30 / **.797** | **+0.41** / -0.26 |
| **Regime III: PSD `ft_test` / SSHR** | 420 `ft_test` / 2,000 test (`256^2`, FT) | 27.76 / 29.56 | 28.63 / 34.56 | **31.93** / **35.98** (DHAN FT) | 31.53 / .974 \| 35.17 / .958 | -0.40 / -0.81 |

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `mvbrdf_shr/` | Core Python package: 3D Gaussian BRDF field, differentiable Cook–Torrance splatting (`gsplat` / PyTorch), cross-fitted Gate CNN, training-view fit check, and modular `MVBRDFSHRPro` single-image pipeline |
| `mv_endo_v2/` | `MV-Endo-v2` 4-knob `512x512` anatomical benchmark generator (`mvds/`), 50-gate physical/radiometric verifier (`selftest.py`, `selftest_v2.py`, `verify.py`), and closed-form proximal trimmed-ridge lower-envelope albedo solver (`albedo_solve.py`) |
| `mvsr/` | Pose-free multi-frame correspondence & fusion network (`mv2_model.py`, `mv2_train.py`, `mv2_data.py`), overlapped Hann tiling (`tiled.py`), 4-knob physical probes (`oracle_fusion_v2.py`, `crossed_probe.py`, `intensity_probe.py`, `spec_fit.py`), domain-matched baseline fine-tuning (`ft_baseline_sim.py`), 16-ch formation prior (`extra_prior.py`), and public dataset training/TTA (`lrc_train.py`, `pub_train.py`, `tta_eval.py`) |
| `scripts/` | Reproducible world-space 3D optimization, 5-axis sensitivity, unknown lighting / geometry estimation, Mitsuba 3 ray-tracing check, non-GGX reflectance probes, and real-MVS / ICTPolarReal evaluation scripts |
| `configs/` | YAML configurations for world-space scenes and single-image training |
| `outputs/` | Archived JSON metric files behind every table and figure in the paper (`outputs/v2/` for calibrated 3D experiments; `outputs/pr_v2_metrics/` for `MV-Endo-v2`, `MVSR`, `SHIQ`, `NSH`, `SSHR`, `PSD`, and `ICTPolarReal`) |
| `tests/` | Automated unit test suite (`22 passed` via `pytest tests -q`) |

---

## Installation & Quick Verification

```bash
pip install -r requirements.txt
# Run all 22 core unit tests:
python -m pytest tests -q
```

For `MV-Endo-v2` mesh rendering and sub-pixel `7x7` footprint supersampling, install `nvdiffrast` (CUDA) and run the 50 automated physical/radiometric verification gates:

```bash
python mv_endo_v2/selftest.py
python mv_endo_v2/selftest_v2.py
```

---

## Key Reproduction Commands

### 1. Calibrated 3D World-Space Reflectance Inversion & Cross-Fitted Fusion (Regime I)

```bash
# Regenerate the 20-scene synthetic 3D benchmark and 8-scene material benchmark
python scripts/generate_world_benchmark.py --out data/world_benchmark_v2
python scripts/generate_material_study.py --out data/world_benchmark_material

# RGB-only world-space 3D Gaussian BRDF optimization (SSIM-free recipe, zero diffuse GT)
python scripts/run_v2_world.py --suite ten
python scripts/run_v2_world.py --suite holdout2
python scripts/run_v2_world.py --suite material

# K=3-fold unseen-view cross-fitted confidence gate & unsupervised fit check (tau_fit = 40 dB)
python scripts/run_v2_fusion_calibration.py
python scripts/run_v2_fit_check.py

# Joint lighting / adaptive geometry estimation & non-GGX reflectance probes
python scripts/run_v2_estimate.py
python scripts/run_reflectance_study.py

# Closed-form trimmed-ridge lower-envelope vertex albedo solver on dense C3VD meshes
python mv_endo_v2/albedo_solve.py <mv_endo_seq_dir> --variants L0,L2r --fit 8 --observation rgb
python mvsr/spec_fit.py <mv_endo_seq_dir> --albedo est --variants L0,L2r,L5
```

### 2. `MV-Endo-v2` Four-Knob Physical Probes & Pose-Free Multi-Frame `MVSR` (Regime II)

```bash
# Generate MV-Endo-v2 sequence with 18 station brackets & clean-view recoverability maps
python mv_endo_v2/generate.py --out <data_v2_root> --split all
python mv_endo_v2/recover.py <data_v2_root>

# Four-knob inverse-variance geometric baseline, crossed-polarization probe, and exposure probe
python mvsr/oracle_fusion_v2.py <data_v2_root>/val
python mvsr/crossed_probe.py
python mvsr/intensity_probe.py

# Train & evaluate pose-free 5-frame MVSR (FlowNet + detached identity-init Fusion U-Net)
python mvsr/mv2_train.py --run MF_final --steps 28000 --batch 4 --bg-weight 0.25 --paths orbit,video,approach
python mvsr/mv2_train.py --eval outputs/MF_final/best.pt --split val --every 4 --window
python mvsr/mv2_train.py --eval outputs/MF_final/best.pt --split test --every 4 --window
```

### 3. Single-Image Intrinsic Restoration & Public Benchmark Adaptation (Regime III)

```bash
# Aligned-D4 perceptual-frequency training & 8-way dihedral TTA on SHIQ (unseen test 14501-15000)
python mvsr/lrc_train.py --run R1_geo --steps 12000 --d4-aligned
python mvsr/tta_eval.py --ckpt outputs/C0b_shiq/best.pt --split test --d8

# Matched 1,000-step (FTm) and full 6,000-step (FTf) adaptation on NSH, SSHR, and PSD
python mvsr/pub_train.py --dataset nsh --recipe full --steps 6000
python mvsr/pub_train.py --dataset sshr --recipe full --steps 6000
python mvsr/pub_train.py --dataset psd --recipe full --steps 6000

# Zero-shot evaluation on real light-stage polarization captures (ICTPolarReal)
python scripts/eval_ictpolarreal.py --checkpoint outputs/C0b_shiq/best.pt
```

---

## License

Released under the [MIT License](LICENSE). Third-party datasets (C3VD, SHIQ/MIW, NSH, SSHR, PSD, ICTPolarReal, DTU, BlendedMVS) and external baselines remain subject to their respective original licenses.

## Citation

```bibtex
@unpublished{li2026mvbrdfshr,
  title  = {Physics-Guided Multi-View Specular Highlight Removal via Light--Surface Reflectance Disentanglement},
  author = {Li, Ranyang and Wei, Nan and Lin, Zhipeng and Liu, Wufeng and Fan, Chao and Pan, Junjun},
  note   = {Manuscript submitted to Pattern Recognition},
  year   = {2026}
}
```
