# MicroCT-INR-Pilot — Real-Hardware Sim2Real & Physics-Coupled Dynamic Flow-INR

A self-contained, GPU-accelerated PyTorch research pilot exploring **Implicit Neural Representations (INRs)** for X-ray micro-computed tomography ($\mu$CT):

1. **Experiment 1 — Real Hardware Sparse-View Sim2Real (`CWI FleX-ray`, `Zenodo 19933727`):** Exact physical millimeter fan-beam reconstruction of a real laser-cut PMMA Shepp–Logan phantom (`901 × 478` real projections, `cwi-flexray-2022-10-28` calibration profile) comparing `CGLS`, `FISTA-TV`, `Fourier-INR`, `SIREN-INR`, and **`SelfCalib-INR`** (jointly differentiable Center-of-Rotation shift $\Delta u$ and air-baseline flux-drift offset $b_{\text{air}}$) across matched synthetic (`y_sim`) and real experimental (`y_exp`) 12- and 24-view sparse scans, plus a `+0.60 mm` uncalibrated detector stress test.
2. **Experiment 2 — Continuous 2D+t Dynamic $\mu$CT & Direct Flow-Field Reconstruction:** Anti-inverse-crime continuous-rotation porous-media fluid-invasion phantom (`3` rotations × `60` continuous-timestamp views, $2\times$ analytical ray supersampling + Poisson photon noise $I_0 = 2.5\times 10^4$) comparing `Windowed-FBP`, `Frame-SIRT-TV`, `Plain Space-Time INR`, and **`Physics-Coupled Flow-INR`** — jointly optimizing a physically decomposed attenuation field $f_\theta(x,y,t) = f_{\text{static}}(x,y) + f_{\text{dyn}}(x,y,t)$ and a continuous pore-space velocity field $\mathbf{v}_\phi(x,y)$ directly from raw projections via exact autograd advection ($\partial_t f_{\text{dyn}} + \mathbf{v}_\phi \cdot \nabla f_{\text{dyn}} = 0$), incompressibility ($\nabla \cdot \mathbf{v}_\phi = 0$), and no-slip wall boundary conditions.

- **Zero heavy CT library dependencies:** Pure `PyTorch (CUDA) + NumPy + SciPy + Pillow + Matplotlib`.
- **Verified hardware footprint:** Reproduces cleanly on an **NVIDIA GeForce GTX 1650 (4 GB VRAM)** with **`8/8 pytest`** physics, adjoint, autograd, and CUDA unit tests passing.

---

## Visual Highlights

### Experiment 1 — Real CWI FleX-ray Raw Data, Flux Drift, & 24-View Sim2Real Comparison

![Experiment 1 — Real CWI FleX-ray Dataset & Full-View Reference](outputs/fig1_cwi_real_geometry_and_fullview.png)

![Experiment 1 — 24-View Sparse-View Sim2Real Comparison & Line Profile](outputs/fig2_cwi_sim2real_sparse_comparison.png)

### Experiment 2 — Continuous 2D+t Dynamic $\mu$CT, Arrival-Time Maps ($t^*$), & Direct Flow Recovery

![Experiment 2 — Dynamic 2D+t Reconstruction, Arrival Times, & Direct Flow Field](outputs/fig3_dynamic_2dt_reconstruction_and_flow.png)

### Quantitative Dashboard & Representation Memory Compression

![Quantitative Summary & Memory Compression Dashboard](outputs/fig4_metrics_and_memory_compression.png)

---

## Verified Quantitative Results (`outputs/benchmark_results.json`)

### Experiment 1 — Real CWI FleX-ray Sparse-View Sim2Real (`128 × 128`, `160` ray samples)

Full-view `901`-angle `CGLS` reference (`x_orig`): relative sinogram residual **`0.03335`** (`30.41 s`). Raw scanner diagnostics: **`+1.456%` X-ray tube flux drift** between pre- and post-flat-fields, producing a real outer air-ray optical depth mean of **`-0.01212`** (`63.13%` negative sinogram pixels).

| Regime | Method | PSNR (dB) | SSIM | NRMSE | Runtime (s) | Learned Calibration ($\Delta u$, $b_{\text{air}}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **12 views — `y_sim`** | `CGLS` | 17.17 | 0.4022 | 0.2506 | 0.44 | — |
| | `FISTA-TV` | **23.35** | **0.8402** | **0.1231** | 5.96 | — |
| | `Fourier-INR` | 21.93 | 0.7259 | 0.1449 | 42.91 | — |
| | `SIREN-INR` | 18.56 | 0.6946 | 0.2138 | 28.91 | — |
| | `SelfCalib-INR` | 21.89 | 0.7233 | 0.1457 | 47.26 | $\Delta u = -0.0050\text{ mm}$, $b = -0.00003$ |
| **12 views — Real `y_exp`** | `CGLS` | 16.53 | 0.3885 | 0.2699 | 0.43 | — |
| | `FISTA-TV` | **23.37** | **0.8721** | **0.1228** | 5.98 | — |
| | `Fourier-INR` | 22.89 | 0.7634 | 0.1298 | 36.55 | — |
| | `SIREN-INR` | 18.50 | 0.7134 | 0.2152 | 28.86 | — |
| | `SelfCalib-INR` | 22.12 | 0.7308 | 0.1418 | 46.68 | $\Delta u = -0.0700\text{ mm}$, $b = -0.01344$ |
| **24 views — `y_sim`** | `CGLS` | 20.75 | 0.4591 | 0.1660 | 0.67 | — |
| | `FISTA-TV` | 23.24 | **0.8587** | 0.1246 | 6.94 | — |
| | `Fourier-INR` | **24.22** | 0.7747 | **0.1114** | 36.84 | — |
| | `SIREN-INR` | 20.14 | 0.7096 | 0.1781 | 33.75 | — |
| | `SelfCalib-INR` | 24.19 | 0.7733 | 0.1118 | 46.72 | $\Delta u = +0.0004\text{ mm}$, $b = -0.00010$ |
| **24 views — Real `y_exp`** | `CGLS` | 20.18 | 0.4565 | 0.1773 | 0.66 | — |
| | `FISTA-TV` | 23.29 | **0.8867** | 0.1240 | 6.80 | — |
| | `Fourier-INR` | **24.79** | 0.8054 | **0.1043** | 36.66 | — |
| | `SIREN-INR` | 20.23 | 0.7321 | 0.1764 | 28.85 | — |
| | `SelfCalib-INR` | 24.15 | 0.7792 | 0.1122 | 46.68 | $\Delta u = -0.0597\text{ mm}$, $b = -0.01252$ |

#### Real-Data `+0.60 mm` Uncalibrated Detector Stress Test (`24 views`, Real `y_exp`)

| Method | PSNR (dB) | SSIM | NRMSE | Recovered Geometry & Flux Drift |
| :--- | :---: | :---: | :---: | :--- |
| `Fixed-Geom INR` (+0.60 mm error) | 21.82 | 0.7335 | 0.1468 | Fixed (uncalibrated) |
| **`SelfCalib-INR`** (+0.60 mm error) | **23.97** (+2.15 dB) | **0.7767** | **0.1146** | $\Delta u = \mathbf{-0.6581\text{ mm}}$ *(expected $-0.6597\text{ mm}$: **1.6 $\mu$m precision**)*, $b = \mathbf{-0.01254}$ *(true air mean $-0.01212$)* |

**Key findings from Exp 1:**
- At **24 sparse real views**, `Fourier-INR` (**24.79 dB**, NRMSE **0.1043**) outperforms `FISTA-TV` (23.29 dB, NRMSE 0.1240) by **+1.50 dB** and preserves subtle internal low-contrast inserts that isotropic TV over-flattens (see central line profile in Fig. 2).
- At **ultra-sparse 12 views**, piecewise-constant `FISTA-TV` (23.37 dB) retains a narrow lead over `Fourier-INR` (22.89 dB) because the laser-cut PMMA plate is physically piecewise-constant — echoing experimental sparse-view CT findings that classical variational priors remain strong under extreme angular sparsity.
- `SelfCalib-INR` exhibits **zero false drift** on clean `y_sim` ($\Delta u = +0.0004\text{ mm}$, $b = -0.00010$), while on real `y_exp` it autonomously recovers both the real tube flux drift ($b = -0.01252$ vs. measured $-0.01212$) and an injected $+0.60\text{ mm}$ COR offset to **1.6 $\mu$m** consistency.

---

### Experiment 2 — Continuous 2D+t Dynamic $\mu$CT & Direct Flow-Field Reconstruction

Setup: `96 × 96` evaluation grid, `3` rotations × `60` continuous-timestamp views (`180` projections, `128` detectors), anti-inverse-crime `256`-step analytical ray integration + Poisson noise ($I_0 = 2.5\times 10^4$).

| Method | Multi-Frame PSNR (dB) | Multi-Frame SSIM | Arrival-Time $t^*$ MAE (CT rotations) | Valid Pore Coverage | Direct Flow Field $\mathbf{v}_\phi$ | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `Windowed-FBP` (3 frames) | 17.96 | 0.6347 | 0.3419 | 99.6% | — | 0.42 |
| `Frame-SIRT-TV` (3 frames) | **19.15** | 0.7775 | 0.3498 | 100.0% | — | 17.37 |
| `Plain Space-Time INR` | 18.95 | **0.8088** | 0.1084 | 100.0% | — | 106.70 |
| **`Physics-Coupled Flow-INR`** | 19.06 | 0.8084 | **0.1049** (**3.3× finer**) | 100.0% | **EPE = 0.346**, **Ang = 14.9°**, Rel. Mag = 34.3% | 142.21 |

**Memory Compression Footprint:**
- **2D+t (`180 × 96 × 96` float32):** `34,404` total INR parameters (**134.4 KB**) vs. **6,480.0 KB** dense voxel grid = **`48.2×` compression**.
- **Extrapolated 4D (`100 × 1024³` float32):** `~500k` INR parameters (**1.91 MB**) vs. **400.0 GB** dense 4D grid = **`~214,748×` compression**.

---

## Quick Start & Reproduction

```bash
# 1. Install minimal dependencies (PyTorch with CUDA recommended)
pip install -r requirements.txt

# 2. Download the public CWI FleX-ray dataset (Zenodo 19933727, ~1.2 MB, CC-BY-4.0)
python scripts/download_cwi_data.py

# 3. Run all 8 physics, adjoint, autograd, and CUDA unit tests
pytest tests -v

# 4. Reproduce the full GPU benchmark & regenerate fig1..fig4 (~15 min on GTX 1650)
python -u experiments/run_benchmark.py
```

---

## Repository Structure

```text
microct-inr-pilot/
├── README.md                          # Visual highlights, quantitative tables, & reproduction guide
├── LICENSE                            # MIT license + CC-BY-4.0 dataset attribution
├── requirements.txt                   # Minimal pure-PyTorch dependency specification
├── notes/
│   └── 01_ct_inr_physics_and_math.md  # First-principles derivations (Beer-Lambert, fan-beam, INRs, PDE coupling)
├── scripts/
│   └── download_cwi_data.py           # Automatic downloader for Zenodo 19933727 (~1.2 MB)
├── src/
│   ├── cwi_data.py                    # Zenodo 19933727 TIFF loader, Beer-Lambert calibration & FleX-ray parser
│   ├── forward_ct.py                  # Differentiable 2D fan-beam & 2D+t dynamic Radon GPU ray-marching projectors
│   ├── dynamic_phantom.py             # Anti-inverse-crime analytical Poiseuille porous-media flow phantom
│   ├── solvers_classical.py           # CGLS, FISTA-TV (Chambolle dual projection), & Ramp-FBP
│   ├── solver_inr.py                  # Fourier-INR, SIREN-INR, SelfCalib-INR, & Static+Dynamic Flow-INR
│   └── metrics.py                     # PSNR, SSIM, NRMSE, t* MAE, flow EPE/angular error, compression
├── tests/
│   └── test_ct_physics_and_inr.py     # 8 deterministic physics, autograd, & CUDA smoke tests (8/8 PASS)
├── experiments/
│   └── run_benchmark.py               # Reproduces outputs/benchmark_results.json and outputs/fig1..fig4.png
└── outputs/
    ├── benchmark_results.json
    └── fig1..fig4.png
```

---

## References & Data Attribution

- **Real Experimental CT Dataset (CC-BY-4.0):** Thomsen, S., Wang, Z., Lucka, F., & Demircan-Türeyen, E. (2026). *Experimental 2D fan-beam X-ray CT dataset of a laser-cut Shepp–Logan-like phantom* (Zenodo record [19933727](https://zenodo.org/records/19933727); IEEE ICIP 2026 / `arXiv:2602.12755`).
- **Continuous-Time Dynamic $\mu$CT (`DYRECT`):** Goethals, W., Bultreys, T., Berg, S., Boone, M. N., & Aelterman, J. (2025). *DYRECT: Dynamic Reconstruction of Events in Computed Tomography*, IEEE Transactions on Computational Imaging (`arXiv:2412.00065`).
- **Differentiable CT Ray Tracing & Direct Motion Reconstruction (`CTrex` / `CTracks`):** Desplenter et al. (2026, `arXiv:2609.30166`); van der Merwe et al. (2026, `arXiv:2609.16838`).
- **Coordinate-Based Neural Representations:** Tancik et al. (NeurIPS 2020, *Fourier Features*); Sitzmann et al. (NeurIPS 2020, *SIREN*); Friis et al. (Communications Physics 2025, *NeCT*).
