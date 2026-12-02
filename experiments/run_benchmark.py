"""End-to-End GPU Benchmark & Publication Figure Generator for MicroCT-INR-Pilot.

Runs:
  - Experiment 1 (Real Hardware Sim2Real — CWI FleX-ray Zenodo 19933727, Lucka et al. ICIP 2026):
      Full-view 901-angle CGLS reference + 12-view & 24-view Sim2Real comparison across:
      CGLS, FISTA-TV (SIRT-TV), Fourier-INR, SIREN-INR, and Self-Calibrated Fourier-INR,
      plus a misaligned-COR (+0.60 mm) real-data self-calibration stress test.
  - Experiment 2 (Continuous 2D+t Dynamic micro-CT & Direct Flow Field — FWO G072826N / DYRECT / CTracks):
      Anti-inverse-crime continuous-rotation porous-media fluid-invasion benchmark comparing:
      Windowed-FBP, Frame-by-Frame FISTA-TV, Plain Space-Time INR, and Physics-Coupled Flow-INR.

Saves:
  - outputs/benchmark_results.json
  - outputs/fig1_cwi_real_geometry_and_fullview.png
  - outputs/fig2_cwi_sim2real_sparse_comparison.png
  - outputs/fig3_dynamic_2dt_reconstruction_and_flow.png
  - outputs/fig4_metrics_and_memory_compression.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PILOT_ROOT = Path(__file__).resolve().parents[1]
if str(PILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(PILOT_ROOT))

from src.cwi_data import (
    get_sparse_view_indices,
    load_cwi_experimental_sinogram,
)
from src.dynamic_phantom import AnalyticalPorousFlowPhantom
from src.forward_ct import (
    DifferentiableDynamicRadonProjector,
    DifferentiableFanBeamProjector,
)
from src.metrics import (
    compute_cwi_metrics,
    compute_flow_metrics,
    compute_memory_compression_stats,
    compute_psnr,
    compute_ssim,
    compute_transition_time_metrics,
    extract_transition_time_map,
    normalize_minmax,
)
from src.solver_inr import train_dynamic_inr, train_fanbeam_inr
from src.solvers_classical import (
    estimate_operator_norm_sq,
    reconstruct_cgls,
    reconstruct_fista_tv,
    reconstruct_ramp_fbp,
)

OUT_DIR = PILOT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def run_experiment_1(device: torch.device) -> tuple[dict, dict]:
    """Real CWI FleX-ray Sim2Real Sparse-View Benchmark (12 & 24 views)."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 1: Real CWI FleX-ray Hardware Sim2Real (Zenodo 19933727)")
    print("=" * 72)

    img_size = 128
    n_ray_samples = 160
    sino_np, angles_deg, geom, diag = load_cwi_experimental_sinogram()
    sino_full = torch.from_numpy(sino_np).to(device)
    angles_full_rad = torch.from_numpy(np.deg2rad(angles_deg)).to(device)

    proj = DifferentiableFanBeamProjector(
        geom=geom, img_size=img_size, n_ray_samples=n_ray_samples, device=device
    )

    # 1. Full-view 901-angle CGLS reference reconstruction (x_orig)
    t0 = time.perf_counter()
    fwd_full = lambda x: proj.project_volume(x, angles_full_rad, chunk_views=128)
    adj_full = lambda y: proj.backproject(y, angles_full_rad, chunk_views=128)
    x_ref_t = reconstruct_cgls(fwd_full, adj_full, sino_full, (img_size, img_size), n_iter=20, non_negative=True)
    ref_time = time.perf_counter() - t0
    with torch.no_grad():
        y_sim_full = fwd_full(x_ref_t)
        full_rel_res = float((torch.norm(y_sim_full - sino_full) / torch.norm(sino_full)).item())
    x_ref_np = x_ref_t.detach().cpu().numpy()
    print(f"[Ref] 901-view CGLS ({img_size}x{img_size}) done in {ref_time:.2f}s | rel_res={full_rel_res:.4f}")

    results_exp1: dict = {
        "img_size": img_size,
        "n_ray_samples": n_ray_samples,
        "diagnostics": diag,
        "geometry_mm": {
            "sod_mm": round(geom.sod_mm, 3),
            "sdd_mm": round(geom.sdd_mm, 3),
            "odd_mm": round(geom.odd_mm, 3),
            "det_cols": geom.det_cols,
            "det_pixel_mm": geom.det_pixel_mm,
            "vol_width_mm": round(geom.vol_width_mm, 3),
            "tra_det_mm": round(geom.tra_det_mm, 4),
            "tra_obj_mm": round(geom.tra_obj_mm, 4),
        },
        "full_view_reference": {
            "n_views": 901,
            "rel_sinogram_residual": round(full_rel_res, 5),
            "runtime_s": round(ref_time, 2),
        },
        "benchmarks": {},
        "cor_misalignment_ablation": {},
    }

    vis_cache: dict = {
        "sino_full": sino_np,
        "diag": diag,
        "x_ref": x_ref_np,
        "y_sim_24": {},
        "y_exp_24": {},
    }

    for n_views in [12, 24]:
        idx_np, _ = get_sparse_view_indices(geom.num_full_views, n_views, mode="SV-CT")
        idx_t = torch.from_numpy(idx_np).long().to(device)
        ang_sub = angles_full_rad[idx_t]

        datasets = {
            "y_sim": y_sim_full[idx_t].detach(),
            "y_exp": sino_full[idx_t].detach(),
        }

        fwd_sub = lambda x, a=ang_sub: proj.project_volume(x, a, chunk_views=64)
        adj_sub = lambda y, a=ang_sub: proj.backproject(y, a, chunk_views=64)
        L_sub = estimate_operator_norm_sq(fwd_sub, adj_sub, (img_size, img_size), device=device)

        results_exp1["benchmarks"][f"{n_views}_views"] = {}

        for data_key, y_sub in datasets.items():
            print(f"\n--- Exp 1 | {n_views} views | {data_key} (L={L_sub:.1f}) ---")
            row_res = {}

            # Solver 1: CGLS
            t0 = time.perf_counter()
            x_cgls = reconstruct_cgls(
                fwd_sub, adj_sub, y_sub, (img_size, img_size), n_iter=15, tikhonov_lam=0.0, non_negative=True
            )
            dt = time.perf_counter() - t0
            x_cgls_np = x_cgls.detach().cpu().numpy()
            m_cgls = compute_cwi_metrics(x_ref_np, x_cgls_np)
            m_cgls["runtime_s"] = round(dt, 2)
            row_res["CGLS"] = m_cgls
            print(f"  CGLS            : PSNR={m_cgls['psnr_db']:5.2f} dB | SSIM={m_cgls['ssim']:.4f} | NRMSE={m_cgls['nrmse']:.4f} | {dt:.2f}s")

            # Solver 2: FISTA-TV (SIRT-TV) — tv_weight scaled to operator norm L_sub & mu scale (~0.035)
            t0 = time.perf_counter()
            tv_w = (5.0e-4 if data_key == "y_exp" else 3.5e-4) * L_sub
            x_tv = reconstruct_fista_tv(
                fwd_sub, adj_sub, y_sub, (img_size, img_size), n_iter=65, tv_weight=tv_w, tv_inner_iters=15, non_negative=True
            )
            dt = time.perf_counter() - t0
            x_tv_np = x_tv.detach().cpu().numpy()
            m_tv = compute_cwi_metrics(x_ref_np, x_tv_np)
            m_tv["runtime_s"] = round(dt, 2)
            row_res["FISTA-TV"] = m_tv
            print(f"  FISTA-TV        : PSNR={m_tv['psnr_db']:5.2f} dB | SSIM={m_tv['ssim']:.4f} | NRMSE={m_tv['nrmse']:.4f} | {dt:.2f}s")

            # Solver 3: Fourier-INR (fixed geometry)
            t0 = time.perf_counter()
            inr_f, _ = train_fanbeam_inr(
                proj, y_sub, ang_sub, arch="fourier", learn_calibration=False,
                n_steps=500, lr=3.0e-3, tv_weight=1.5e-4, hidden_dim=64, num_layers=4,
                sigma=2.0, ray_batch_size=320, out_scale=0.05, seed=42
            )
            dt = time.perf_counter() - t0
            x_f_np = inr_f.render_grid(img_size, device).detach().cpu().numpy()
            m_f = compute_cwi_metrics(x_ref_np, x_f_np)
            m_f["runtime_s"] = round(dt, 2)
            row_res["Fourier-INR"] = m_f
            print(f"  Fourier-INR     : PSNR={m_f['psnr_db']:5.2f} dB | SSIM={m_f['ssim']:.4f} | NRMSE={m_f['nrmse']:.4f} | {dt:.2f}s")

            # Solver 4: SIREN-INR (fixed geometry)
            t0 = time.perf_counter()
            inr_s, _ = train_fanbeam_inr(
                proj, y_sub, ang_sub, arch="siren", learn_calibration=False,
                n_steps=500, lr=1.5e-3, tv_weight=1.5e-4, hidden_dim=64, num_layers=4,
                omega_0=7.5, ray_batch_size=320, out_scale=0.05, seed=42
            )
            dt = time.perf_counter() - t0
            x_s_np = inr_s.render_grid(img_size, device).detach().cpu().numpy()
            m_s = compute_cwi_metrics(x_ref_np, x_s_np)
            m_s["runtime_s"] = round(dt, 2)
            row_res["SIREN-INR"] = m_s
            print(f"  SIREN-INR       : PSNR={m_s['psnr_db']:5.2f} dB | SSIM={m_s['ssim']:.4f} | NRMSE={m_s['nrmse']:.4f} | {dt:.2f}s")

            # Solver 5: Self-Calibrated Fourier-INR (jointly learns COR shift delta_u_mm & air_offset_b)
            t0 = time.perf_counter()
            inr_sc, _ = train_fanbeam_inr(
                proj, y_sub, ang_sub, arch="fourier", learn_calibration=True,
                n_steps=500, lr=3.0e-3, tv_weight=1.5e-4, hidden_dim=64, num_layers=4,
                sigma=2.0, ray_batch_size=320, out_scale=0.05, seed=42
            )
            dt = time.perf_counter() - t0
            x_sc_np = inr_sc.render_grid(img_size, device).detach().cpu().numpy()
            m_sc = compute_cwi_metrics(x_ref_np, x_sc_np)
            m_sc["runtime_s"] = round(dt, 2)
            m_sc["learned_delta_u_mm"] = round(float(inr_sc.delta_u_mm.item()), 4)
            m_sc["learned_air_offset_b"] = round(float(inr_sc.air_offset_b.item()), 5)
            row_res["SelfCalib-INR"] = m_sc
            print(
                f"  SelfCalib-INR   : PSNR={m_sc['psnr_db']:5.2f} dB | SSIM={m_sc['ssim']:.4f} | NRMSE={m_sc['nrmse']:.4f} "
                f"| du={m_sc['learned_delta_u_mm']:+.4f} mm, b={m_sc['learned_air_offset_b']:+.5f} | {dt:.2f}s"
            )

            results_exp1["benchmarks"][f"{n_views}_views"][data_key] = row_res

            if n_views == 24:
                vis_cache[f"{data_key}_24"] = {
                    "CGLS": x_cgls_np,
                    "FISTA-TV": x_tv_np,
                    "Fourier-INR": x_f_np,
                    "SIREN-INR": x_s_np,
                    "SelfCalib-INR": x_sc_np,
                }

    # COR Misalignment Stress Test on Real 24-view y_exp (+0.60 mm simulated uncalibrated detector offset)
    print("\n--- Exp 1 Stress Test: Real 24-view y_exp with +0.60 mm Uncalibrated Detector Error ---")
    import dataclasses
    injected_err_mm = 0.60
    geom_bad = dataclasses.replace(geom, tra_det_mm=geom.tra_det_mm + injected_err_mm)
    proj_bad = DifferentiableFanBeamProjector(
        geom=geom_bad, img_size=img_size, n_ray_samples=n_ray_samples, device=device
    )
    idx24, _ = get_sparse_view_indices(geom.num_full_views, 24, mode="SV-CT")
    idx24_t = torch.from_numpy(idx24).long().to(device)
    ang24 = angles_full_rad[idx24_t]
    y_exp_24 = sino_full[idx24_t].detach()

    inr_uncal, _ = train_fanbeam_inr(
        proj_bad, y_exp_24, ang24, arch="fourier", learn_calibration=False,
        n_steps=500, lr=3.0e-3, tv_weight=1.5e-4, hidden_dim=64, num_layers=4,
        sigma=2.0, ray_batch_size=320, out_scale=0.05, seed=42
    )
    m_uncal = compute_cwi_metrics(x_ref_np, inr_uncal.render_grid(img_size, device).detach().cpu().numpy())

    inr_recov, _ = train_fanbeam_inr(
        proj_bad, y_exp_24, ang24, arch="fourier", learn_calibration=True,
        n_steps=500, lr=3.0e-3, tv_weight=1.5e-4, hidden_dim=64, num_layers=4,
        sigma=2.0, ray_batch_size=320, out_scale=0.05, seed=42
    )
    m_recov = compute_cwi_metrics(x_ref_np, inr_recov.render_grid(img_size, device).detach().cpu().numpy())
    m_recov["learned_delta_u_mm"] = round(float(inr_recov.delta_u_mm.item()), 4)
    m_recov["expected_delta_u_mm"] = round(-injected_err_mm, 4)
    m_recov["learned_air_offset_b"] = round(float(inr_recov.air_offset_b.item()), 5)

    results_exp1["cor_misalignment_ablation"] = {
        "injected_detector_error_mm": injected_err_mm,
        "fixed_geometry_inr": m_uncal,
        "self_calibrated_inr": m_recov,
    }
    print(f"  Fixed-Geom INR  (+0.60mm err): PSNR={m_uncal['psnr_db']:5.2f} dB | SSIM={m_uncal['ssim']:.4f}")
    print(
        f"  SelfCalib-INR   (+0.60mm err): PSNR={m_recov['psnr_db']:5.2f} dB | SSIM={m_recov['ssim']:.4f} "
        f"| recovered du={m_recov['learned_delta_u_mm']:+.4f} mm (expected {-injected_err_mm:+.2f} mm), b={m_recov['learned_air_offset_b']:+.5f}"
    )

    return results_exp1, vis_cache


def _interpolate_3frames_to_times(frames_3: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    """Linearly interpolate 3 rotation-averaged frames (centered at t=1/6, 3/6, 5/6) to arbitrary times."""
    src_t = np.array([1.0 / 6.0, 3.0 / 6.0, 5.0 / 6.0], dtype=np.float64)
    out = np.zeros((len(target_times), frames_3.shape[1], frames_3.shape[2]), dtype=np.float64)
    for i, tk in enumerate(target_times):
        if tk <= src_t[0]:
            out[i] = frames_3[0]
        elif tk >= src_t[-1]:
            out[i] = frames_3[-1]
        elif tk <= src_t[1]:
            a = (tk - src_t[0]) / (src_t[1] - src_t[0])
            out[i] = (1.0 - a) * frames_3[0] + a * frames_3[1]
        else:
            a = (tk - src_t[1]) / (src_t[2] - src_t[1])
            out[i] = (1.0 - a) * frames_3[1] + a * frames_3[2]
    return out


def run_experiment_2(device: torch.device) -> tuple[dict, dict]:
    """Continuous 2D+t Dynamic Porous-Media Fluid-Invasion & Direct Flow Reconstruction."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: Continuous 2D+t Dynamic micro-CT & Flow-INR (FWO G072826N)")
    print("=" * 72)

    grid_size = 96
    n_rotations = 3
    views_per_rot = 60
    n_det = 128

    phantom = AnalyticalPorousFlowPhantom()
    gt = phantom.sample_ground_truth_grid(grid_size=grid_size, n_frames=9, device="cpu")
    gt_frames = gt["frames"].numpy()
    eval_times = gt["times"].numpy()
    pore_mask_np = gt["pore_mask"].numpy()
    vx_gt_np = gt["vx"].numpy()
    vy_gt_np = gt["vy"].numpy()
    t_star_gt_np = gt["t_star"].numpy()
    t_valid_np = gt["t_valid"].numpy()

    # Anti-inverse-crime continuous-rotation projection simulation (2x supersampled + Poisson noise)
    sim = phantom.simulate_continuous_rotation_sinogram(
        n_rotations=n_rotations,
        views_per_rotation=views_per_rot,
        n_det=n_det,
        supersample_ray_steps=256,
        photon_count_i0=2.5e4,
        seed=42,
        device=device,
    )
    angles_rad = sim["angles_rad"]
    times_proj = sim["times"]
    sino_obs = sim["sino_noisy"]

    proj = DifferentiableDynamicRadonProjector(
        n_det=n_det, n_ray_samples=128, fov_width=2.0, device=device
    )

    dense_times = np.linspace(0.0, 1.0, 21, dtype=np.float32)
    dense_times_t = torch.from_numpy(dense_times).to(device)
    eval_times_t = torch.from_numpy(eval_times.astype(np.float32)).to(device)

    data_range = float(gt_frames.max())
    results_exp2: dict = {
        "setup": {
            "grid_size": grid_size,
            "n_rotations": n_rotations,
            "views_per_rotation": views_per_rot,
            "total_projections": n_rotations * views_per_rot,
            "n_detectors": n_det,
            "anti_inverse_crime_ray_steps": 256,
            "poisson_photon_count_i0": 25000,
        },
        "methods": {},
    }

    # 1. Windowed-FBP (3 rotation frames)
    t0 = time.perf_counter()
    fbp_frames_3 = []
    for r in range(n_rotations):
        s_i, e_i = r * views_per_rot, (r + 1) * views_per_rot
        a_r = angles_rad[s_i:e_i]
        y_r = sino_obs[s_i:e_i]
        adj_r = lambda y, a=a_r: proj.backproject_static(y, a, grid_size)
        rec = reconstruct_ramp_fbp(adj_r, y_r, n_views=views_per_rot, non_negative=True)
        fbp_frames_3.append(rec.detach().cpu().numpy())
    dt_fbp = time.perf_counter() - t0
    fbp_frames_3 = np.stack(fbp_frames_3, axis=0)
    # Rescale FBP amplitude to match discrete integral gain cleanly (standard FBP calibration)
    scale_fbp = float(np.dot(fbp_frames_3[1].ravel(), gt_frames[4].ravel()) / (np.dot(fbp_frames_3[1].ravel(), fbp_frames_3[1].ravel()) + 1e-12))
    fbp_frames_3 = np.clip(fbp_frames_3 * scale_fbp, 0.0, None)
    fbp_eval = _interpolate_3frames_to_times(fbp_frames_3, eval_times)
    fbp_dense = _interpolate_3frames_to_times(fbp_frames_3, dense_times)
    t_fbp = extract_transition_time_map(fbp_dense, dense_times)
    m_fbp_t = compute_transition_time_metrics(t_star_gt_np, t_fbp, t_valid_np, n_rotations=n_rotations)
    results_exp2["methods"]["Windowed-FBP"] = {
        "psnr_db": round(compute_psnr(gt_frames, fbp_eval, data_range=data_range), 2),
        "ssim": round(compute_ssim(gt_frames, fbp_eval, data_range=data_range), 4),
        "transition_time": m_fbp_t,
        "runtime_s": round(dt_fbp, 2),
    }
    print(
        f"  Windowed-FBP         : PSNR={results_exp2['methods']['Windowed-FBP']['psnr_db']:5.2f} dB "
        f"| SSIM={results_exp2['methods']['Windowed-FBP']['ssim']:.4f} "
        f"| t* MAE={m_fbp_t['mae_rotations']:.3f} rot (cov={m_fbp_t['valid_coverage']:.2f}) | {dt_fbp:.2f}s"
    )

    # 2. Frame-by-Frame FISTA-TV (SIRT-TV, 3 rotation frames)
    t0 = time.perf_counter()
    tv_frames_3 = []
    for r in range(n_rotations):
        s_i, e_i = r * views_per_rot, (r + 1) * views_per_rot
        a_r = angles_rad[s_i:e_i]
        y_r = sino_obs[s_i:e_i]
        fwd_r = lambda x, a=a_r: proj.project_static_volume(x, a)
        adj_r = lambda y, a=a_r: proj.backproject_static(y, a, grid_size)
        L_r = estimate_operator_norm_sq(fwd_r, adj_r, (grid_size, grid_size), device=device)
        rec = reconstruct_fista_tv(
            fwd_r, adj_r, y_r, (grid_size, grid_size), n_iter=70, tv_weight=0.004 * L_r, tv_inner_iters=15, non_negative=True
        )
        tv_frames_3.append(rec.detach().cpu().numpy())
    dt_tv = time.perf_counter() - t0
    tv_frames_3 = np.stack(tv_frames_3, axis=0)
    tv_eval = _interpolate_3frames_to_times(tv_frames_3, eval_times)
    tv_dense = _interpolate_3frames_to_times(tv_frames_3, dense_times)
    t_tv = extract_transition_time_map(tv_dense, dense_times)
    m_tv_t = compute_transition_time_metrics(t_star_gt_np, t_tv, t_valid_np, n_rotations=n_rotations)
    results_exp2["methods"]["Frame-SIRT-TV"] = {
        "psnr_db": round(compute_psnr(gt_frames, tv_eval, data_range=data_range), 2),
        "ssim": round(compute_ssim(gt_frames, tv_eval, data_range=data_range), 4),
        "transition_time": m_tv_t,
        "runtime_s": round(dt_tv, 2),
    }
    print(
        f"  Frame-by-Frame TV    : PSNR={results_exp2['methods']['Frame-SIRT-TV']['psnr_db']:5.2f} dB "
        f"| SSIM={results_exp2['methods']['Frame-SIRT-TV']['ssim']:.4f} "
        f"| t* MAE={m_tv_t['mae_rotations']:.3f} rot (cov={m_tv_t['valid_coverage']:.2f}) | {dt_tv:.2f}s"
    )

    # 3. Plain Space-Time INR (continuous 2D+t, NO flow PDE coupling)
    t0 = time.perf_counter()
    plain_inr, _ = train_dynamic_inr(
        proj, sino_obs, angles_rad, times_proj,
        pore_mask_grid=gt["pore_mask"], use_physics_flow=False,
        n_steps=900, ray_batch_size=320, lr_mu=4.5e-3, lam_tv=2.5e-4, seed=42
    )
    dt_plain = time.perf_counter() - t0
    plain_eval = plain_inr.render_sequence(grid_size, eval_times_t, device).detach().cpu().numpy()
    plain_dense = plain_inr.render_sequence(grid_size, dense_times_t, device).detach().cpu().numpy()
    t_plain = extract_transition_time_map(plain_dense, dense_times)
    m_plain_t = compute_transition_time_metrics(t_star_gt_np, t_plain, t_valid_np, n_rotations=n_rotations)
    results_exp2["methods"]["Plain-SpaceTime-INR"] = {
        "psnr_db": round(compute_psnr(gt_frames, plain_eval, data_range=data_range), 2),
        "ssim": round(compute_ssim(gt_frames, plain_eval, data_range=data_range), 4),
        "transition_time": m_plain_t,
        "runtime_s": round(dt_plain, 2),
    }
    print(
        f"  Plain Space-Time INR : PSNR={results_exp2['methods']['Plain-SpaceTime-INR']['psnr_db']:5.2f} dB "
        f"| SSIM={results_exp2['methods']['Plain-SpaceTime-INR']['ssim']:.4f} "
        f"| t* MAE={m_plain_t['mae_rotations']:.3f} rot (cov={m_plain_t['valid_coverage']:.2f}) | {dt_plain:.2f}s"
    )

    # 4. Physics-Coupled Flow-INR (joint f_theta(x,y,t) + v_phi(x,y) via advection & div-free PDEs)
    t0 = time.perf_counter()
    flow_inr, _ = train_dynamic_inr(
        proj, sino_obs, angles_rad, times_proj,
        pore_mask_grid=gt["pore_mask"], use_physics_flow=True,
        n_steps=900, ray_batch_size=320, lr_mu=4.5e-3, lr_vel=6e-3,
        lam_adv_mu=1.0e-3, lam_div=0.03, lam_bc=0.05, lam_tv=2.5e-4, seed=42
    )
    dt_flow = time.perf_counter() - t0
    flow_eval = flow_inr.render_sequence(grid_size, eval_times_t, device).detach().cpu().numpy()
    flow_dense = flow_inr.render_sequence(grid_size, dense_times_t, device).detach().cpu().numpy()
    vx_est_t, vy_est_t = flow_inr.render_velocity(grid_size, device)
    vx_est_np = vx_est_t.detach().cpu().numpy()
    vy_est_np = vy_est_t.detach().cpu().numpy()

    t_flow = extract_transition_time_map(flow_dense, dense_times)
    m_flow_t = compute_transition_time_metrics(t_star_gt_np, t_flow, t_valid_np, n_rotations=n_rotations)
    m_flow_v = compute_flow_metrics(vx_gt_np, vy_gt_np, vx_est_np, vy_est_np, pore_mask_np)

    n_params_mu = sum(p.numel() for p in flow_inr.mu_net.parameters())
    n_params_all = sum(p.numel() for p in flow_inr.parameters())
    mem_stats = compute_memory_compression_stats(
        inr_param_count=n_params_all,
        grid_2dt_shape=(n_rotations * views_per_rot, grid_size, grid_size),
    )

    results_exp2["methods"]["Physics-Flow-INR"] = {
        "psnr_db": round(compute_psnr(gt_frames, flow_eval, data_range=data_range), 2),
        "ssim": round(compute_ssim(gt_frames, flow_eval, data_range=data_range), 4),
        "transition_time": m_flow_t,
        "flow_field": m_flow_v,
        "mu_net_params": int(n_params_mu),
        "total_params": int(n_params_all),
        "runtime_s": round(dt_flow, 2),
    }
    results_exp2["memory_compression"] = mem_stats
    print(
        f"  Physics Flow-INR     : PSNR={results_exp2['methods']['Physics-Flow-INR']['psnr_db']:5.2f} dB "
        f"| SSIM={results_exp2['methods']['Physics-Flow-INR']['ssim']:.4f} "
        f"| t* MAE={m_flow_t['mae_rotations']:.3f} rot (cov={m_flow_t['valid_coverage']:.2f}) "
        f"| Flow EPE={m_flow_v['epe']:.3f}, Ang={m_flow_v['angular_err_deg']:.1f} deg | {dt_flow:.2f}s"
    )
    print(
        f"  Memory Compression   : {mem_stats['inr_2dt_kb']:.1f} KB INR vs {mem_stats['discrete_2dt_kb']:.1f} KB grid "
        f"({mem_stats['compression_ratio_2dt']:.1f}x in 2D+t; ~{mem_stats['compression_ratio_4d_est']:.0f}x extrapolated 4D)"
    )

    vis_cache2 = {
        "gt_frames": gt_frames,
        "fbp_eval": fbp_eval,
        "tv_eval": tv_eval,
        "plain_eval": plain_eval,
        "flow_eval": flow_eval,
        "t_star_gt": t_star_gt_np,
        "t_tv": t_tv,
        "t_plain": t_plain,
        "t_flow": t_flow,
        "t_valid": t_valid_np,
        "pore_mask": pore_mask_np,
        "vx_gt": vx_gt_np,
        "vy_gt": vy_gt_np,
        "vx_est": vx_est_np,
        "vy_est": vy_est_np,
        "xx": gt["xx"].numpy(),
        "yy": gt["yy"].numpy(),
    }
    return results_exp2, vis_cache2


def plot_fig1_cwi_overview(res1: dict, vis1: dict) -> None:
    """Figure 1: Real CWI FleX-ray raw sinogram, tube flux-drift air histogram, and full-view CGLS reference."""
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    sino = vis1["sino_full"]
    diag = vis1["diag"]
    x_ref = vis1["x_ref"]

    # (a) Raw Beer-Lambert sinogram
    im0 = axes[0].imshow(sino, aspect="auto", cmap="inferno", extent=[0, sino.shape[1], 360, 0])
    axes[0].set_title("(a) Real CWI FleX-ray Sinogram (901×478)")
    axes[0].set_xlabel("Detector Pixel Index $u$")
    axes[0].set_ylabel("Projection Angle $\\theta$ (deg)")
    cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)
    cbar0.set_label("Optical Depth $-\\ln(I/I_0)$")

    # (b) Air-ray baseline distribution showing real tube flux drift
    air_cols = np.concatenate([sino[:, :40], sino[:, -40:]], axis=1).ravel()
    axes[1].hist(air_cols, bins=60, color="#2b6cb0", alpha=0.82, edgecolor="white", linewidth=0.4)
    axes[1].axvline(0.0, color="#1a202c", linestyle="--", linewidth=1.2, label="Ideal Air = 0.0")
    axes[1].axvline(diag["air_ray_mean"], color="#e53e3e", linestyle="-", linewidth=1.6,
                    label=f"Measured Mean = {diag['air_ray_mean']:.4f}")
    axes[1].set_title(f"(b) Real Air-Ray Drift (Tube Flux +{diag['tube_flux_drift_pct']:.2f}%)")
    axes[1].set_xlabel("Air-Ray Optical Depth (Outer 80 Det. Channels)")
    axes[1].set_ylabel("Ray Count")
    axes[1].legend(loc="upper right", frameon=True)
    axes[1].grid(alpha=0.25)

    # (c) Full-view 901-angle CGLS reference reconstruction
    vmax = float(np.percentile(x_ref, 99.5))
    im2 = axes[2].imshow(x_ref, cmap="gray", vmin=0.0, vmax=vmax)
    profile_row = int(round(x_ref.shape[0] * 0.50))
    axes[2].axhline(profile_row, color="#f6ad55", linestyle="--", linewidth=1.3, label=f"Profile Row y={profile_row}")
    axes[2].set_title(f"(c) Full-View Reference (901 Views, Res={res1['full_view_reference']['rel_sinogram_residual']:.3f})")
    axes[2].set_xlabel("x (FOV = 36.9 mm)")
    axes[2].set_ylabel("y (FOV = 36.9 mm)")
    axes[2].legend(loc="lower right", frameon=True, fontsize=8)
    cbar2 = plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)
    cbar2.set_label("$\\mu$ (mm$^{-1}$)")

    fig.suptitle("Experiment 1 — Real CWI FleX-ray Dataset (Zenodo 19933727, Laser-Cut PMMA Phantom)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig1_cwi_real_geometry_and_fullview.png")
    plt.close(fig)


def plot_fig2_cwi_sim2real(res1: dict, vis1: dict) -> None:
    """Figure 2: 24-view Sim2Real visual comparison (y_sim vs real y_exp) + central line profile."""
    set_plot_style()
    methods = ["CGLS", "FISTA-TV", "Fourier-INR", "SIREN-INR", "SelfCalib-INR"]
    x_ref = normalize_minmax(vis1["x_ref"])

    fig = plt.figure(figsize=(15.5, 8.0))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.72], hspace=0.28, wspace=0.08)

    for row_idx, (data_key, row_label) in enumerate([("y_sim", "Matched Sim y_sim"), ("y_exp", "Real Hardware y_exp")]):
        # Col 0: Reference
        ax0 = fig.add_subplot(gs[row_idx, 0])
        ax0.imshow(x_ref, cmap="gray", vmin=0.0, vmax=1.0)
        ax0.set_title("901-View Ref." if row_idx == 0 else "901-View Ref.")
        ax0.set_ylabel(row_label, fontweight="bold", fontsize=10)
        ax0.set_xticks([])
        ax0.set_yticks([])

        for col_idx, m_name in enumerate(methods, start=1):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            rec = normalize_minmax(vis1[f"{data_key}_24"][m_name])
            met = res1["benchmarks"]["24_views"][data_key][m_name]
            ax.imshow(rec, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(f"{m_name}\nPSNR {met['psnr_db']:.2f} dB | SSIM {met['ssim']:.3f}", fontsize=8.8)
            ax.set_xticks([])
            ax.set_yticks([])

    # Bottom spanning panel: horizontal line profile through central features on real 24-view y_exp
    ax_prof = fig.add_subplot(gs[2, :])
    row_y = int(round(x_ref.shape[0] * 0.50))
    xs = np.arange(x_ref.shape[1])
    ax_prof.plot(xs, x_ref[row_y], color="black", linewidth=2.0, label="901-View Reference")
    palette = {
        "CGLS": ("#a0aec0", ":"),
        "FISTA-TV": ("#3182ce", "--"),
        "Fourier-INR": ("#38a169", "-"),
        "SIREN-INR": ("#d69e2e", "-."),
        "SelfCalib-INR": ("#e53e3e", "-"),
    }
    for m_name in methods:
        rec = normalize_minmax(vis1["y_exp_24"][m_name])
        c, ls = palette[m_name]
        lw = 1.9 if m_name == "SelfCalib-INR" else 1.35
        ax_prof.plot(xs, rec[row_y], color=c, linestyle=ls, linewidth=lw, label=f"{m_name} (Real y_exp)")
    ax_prof.set_title(f"Central Attenuation Line Profile (Row y={row_y}, Real 24-View Hardware Data y_exp)")
    ax_prof.set_xlabel("Horizontal Pixel Index $x$")
    ax_prof.set_ylabel("Normalized Attenuation")
    ax_prof.set_xlim(10, x_ref.shape[1] - 10)
    ax_prof.set_ylim(-0.05, 1.15)
    ax_prof.grid(alpha=0.25)
    ax_prof.legend(loc="lower center", ncol=6, frameon=True, fontsize=8.2)

    fig.suptitle("Experiment 1 — 24-View Sparse-View Sim2Real Comparison on CWI FleX-ray Data", fontsize=12.5, fontweight="bold", y=0.98)
    plt.savefig(OUT_DIR / "fig2_cwi_sim2real_sparse_comparison.png")
    plt.close(fig)


def plot_fig3_dynamic_flow(res2: dict, vis2: dict) -> None:
    """Figure 3: Exp 2 Dynamic 2D+t snapshots, DYRECT transition-time maps, and CTracks-style flow quiver."""
    set_plot_style()
    fig = plt.figure(figsize=(16.5, 7.8))
    gs = fig.add_gridspec(2, 5, hspace=0.32, wspace=0.36)

    mid_idx = 4  # t = 0.50
    vmax = float(vis2["gt_frames"].max())

    # Row 1: Attenuation at t = 0.50
    row1_items = [
        ("Ground Truth (t=0.50)", vis2["gt_frames"][mid_idx], None),
        ("Windowed-FBP", vis2["fbp_eval"][mid_idx], res2["methods"]["Windowed-FBP"]),
        ("Frame SIRT-TV", vis2["tv_eval"][mid_idx], res2["methods"]["Frame-SIRT-TV"]),
        ("Plain Space-Time INR", vis2["plain_eval"][mid_idx], res2["methods"]["Plain-SpaceTime-INR"]),
        ("Physics Flow-INR", vis2["flow_eval"][mid_idx], res2["methods"]["Physics-Flow-INR"]),
    ]
    for c_idx, (title, img, met) in enumerate(row1_items):
        ax = fig.add_subplot(gs[0, c_idx])
        im = ax.imshow(img, cmap="viridis", vmin=0.0, vmax=vmax, origin="lower")
        if met is None:
            ax.set_title(title, fontsize=9.5)
        else:
            ax.set_title(f"{title}\nPSNR {met['psnr_db']:.2f} dB | SSIM {met['ssim']:.3f}", fontsize=8.8)
        ax.set_xticks([])
        ax.set_yticks([])
        if c_idx == 4:
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cbar.set_label("$\\mu(x,y,t)$")

    # Row 2 cols 0..3: DYRECT-style Transition-Time Maps t*(x, y) masked to valid pores
    t_items = [
        ("GT Arrival Time $t^*(x,y)$", vis2["t_star_gt"], None),
        ("Frame SIRT-TV $t^*$", vis2["t_tv"], res2["methods"]["Frame-SIRT-TV"]["transition_time"]),
        ("Plain INR $t^*$", vis2["t_plain"], res2["methods"]["Plain-SpaceTime-INR"]["transition_time"]),
        ("Physics Flow-INR $t^*$", vis2["t_flow"], res2["methods"]["Physics-Flow-INR"]["transition_time"]),
    ]
    valid = vis2["t_valid"]
    for c_idx, (title, tmap, tmet) in enumerate(t_items):
        ax = fig.add_subplot(gs[1, c_idx])
        # Show rock background faintly in dark gray and overlay colored arrival time inside valid pores
        bg = np.where(vis2["pore_mask"], 0.12, 0.25)
        ax.imshow(bg, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
        masked_t = np.where(valid, tmap, np.nan)
        im_t = ax.imshow(masked_t, cmap="plasma", vmin=0.0, vmax=1.0, origin="lower")
        if tmet is None:
            ax.set_title(title, fontsize=9.2)
        else:
            ax.set_title(f"{title}\nMAE = {tmet['mae_rotations']:.3f} CT rot.", fontsize=8.8)
        ax.set_xticks([])
        ax.set_yticks([])
        if c_idx == 3:
            cbar = plt.colorbar(im_t, ax=ax, fraction=0.046, pad=0.03)
            cbar.set_label("Arrival $t^* \\in [0, 1]$")

    # Row 2 col 4: Direct Continuous Flow Field Recovery (GT vs Physics Flow-INR)
    ax_v = fig.add_subplot(gs[1, 4])
    pm = vis2["pore_mask"]
    speed_est = np.where(pm, np.hypot(vis2["vx_est"], vis2["vy_est"]), np.nan)
    bg = np.where(pm, 0.10, 0.28)
    ax_v.imshow(bg, cmap="gray", vmin=0.0, vmax=1.0, origin="lower", extent=[-1, 1, -1, 1])
    im_v = ax_v.imshow(speed_est, cmap="coolwarm", vmin=0.0, vmax=1.8, origin="lower", extent=[-1, 1, -1, 1], alpha=0.88)

    step = 6
    xx_s = vis2["xx"][::step, ::step]
    yy_s = vis2["yy"][::step, ::step]
    pm_s = pm[::step, ::step]
    ax_v.quiver(
        xx_s[pm_s], yy_s[pm_s], vis2["vx_gt"][::step, ::step][pm_s], vis2["vy_gt"][::step, ::step][pm_s],
        color="black", scale=14.0, width=0.009, alpha=0.75, label="GT $\\mathbf{v}$"
    )
    ax_v.quiver(
        xx_s[pm_s], yy_s[pm_s], vis2["vx_est"][::step, ::step][pm_s], vis2["vy_est"][::step, ::step][pm_s],
        color="#ffff00", scale=14.0, width=0.006, alpha=0.95, label="INR $\\mathbf{v}_\\phi$"
    )
    fm = res2["methods"]["Physics-Flow-INR"]["flow_field"]
    ax_v.set_title(f"Direct Flow Field $\\mathbf{{v}}_\\phi(x,y)$\nEPE={fm['epe']:.2f} | Ang={fm['angular_err_deg']:.1f}°", fontsize=8.8)
    ax_v.set_xticks([])
    ax_v.set_yticks([])
    ax_v.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.85)
    cbar_v = plt.colorbar(im_v, ax=ax_v, fraction=0.046, pad=0.03)
    cbar_v.set_label("$|\\mathbf{v}_\\phi|$")

    fig.suptitle("Experiment 2 — Continuous 2D+t Dynamic $\\mu$CT, DYRECT Arrival Times $t^*$, & Direct Flow Reconstruction", fontsize=12.2, fontweight="bold", y=0.99)
    plt.savefig(OUT_DIR / "fig3_dynamic_2dt_reconstruction_and_flow.png")
    plt.close(fig)


def plot_fig4_summary_dashboard(res1: dict, res2: dict) -> None:
    """Figure 4: Quantitative summary — Sim2Real gap, Dynamic PSNR vs t* MAE, and Memory Compression."""
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # (a) Exp 1 Sim2Real PSNR Comparison (24 views: y_sim vs y_exp)
    methods = ["CGLS", "FISTA-TV", "Fourier-INR", "SIREN-INR", "SelfCalib-INR"]
    x_pos = np.arange(len(methods))
    w = 0.36
    sim_psnr = [res1["benchmarks"]["24_views"]["y_sim"][m]["psnr_db"] for m in methods]
    exp_psnr = [res1["benchmarks"]["24_views"]["y_exp"][m]["psnr_db"] for m in methods]

    b1 = axes[0].bar(x_pos - w / 2, sim_psnr, width=w, color="#4299e1", label="Matched Sim $y_{\\mathrm{sim}}$")
    b2 = axes[0].bar(x_pos + w / 2, exp_psnr, width=w, color="#e53e3e", label="Real Hardware $y_{\\mathrm{exp}}$")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(methods, rotation=20, ha="right")
    axes[0].set_ylabel("PSNR vs. 901-View Ref. (dB)")
    axes[0].set_title("(a) Exp 1: 24-View Sim2Real PSNR Gap")
    axes[0].set_ylim(0, max(sim_psnr + exp_psnr) + 5.5)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left", frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    # (b) Exp 2 Dynamic PSNR & DYRECT Transition-Time MAE
    m2_keys = ["Windowed-FBP", "Frame-SIRT-TV", "Plain-SpaceTime-INR", "Physics-Flow-INR"]
    m2_labels = ["Win-FBP", "Frame-TV", "Plain INR", "Flow-INR"]
    x2 = np.arange(len(m2_keys))
    psnr2 = [res2["methods"][k]["psnr_db"] for k in m2_keys]
    mae2 = [res2["methods"][k]["transition_time"]["mae_rotations"] for k in m2_keys]

    ax2 = axes[1]
    ax2_r = ax2.twinx()
    bars_p = ax2.bar(x2 - 0.18, psnr2, width=0.34, color="#3182ce", label="Multi-Frame PSNR (dB)")
    bars_m = ax2_r.bar(x2 + 0.18, mae2, width=0.34, color="#dd6b20", label="$t^*$ MAE (CT rotations)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m2_labels, rotation=15, ha="right")
    ax2.set_ylabel("PSNR (dB) [Higher is Better]", color="#2b6cb0")
    ax2_r.set_ylabel("$t^*$ MAE (Rotations) [Lower is Better]", color="#c05621")
    ax2.set_title("(b) Exp 2: Dynamic Accuracy & Temporal Precision")
    ax2.set_ylim(0, max(psnr2) + 6.0)
    ax2_r.set_ylim(0, max(mae2) * 1.35)
    ax2.grid(axis="y", alpha=0.25)
    for b in bars_p:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, color="#2b6cb0")
    for b in bars_m:
        ax2_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, color="#c05621")
    lines1, lab1 = ax2.get_legend_handles_labels()
    lines2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lab1 + lab2, loc="upper left", fontsize=7.8, frameon=True)

    # (c) Memory Compression Ratio (Log Scale)
    mem = res2["memory_compression"]
    cats = ["2D+t INR\n(This Pilot)", "2D+t Grid\n(180×96²)", "4D INR Est.\n(500k params)", "4D Grid\n(100×1024³)"]
    mb_vals = [
        mem["inr_2dt_kb"] / 1024.0,
        mem["discrete_2dt_kb"] / 1024.0,
        mem["inr_4d_mb_est"],
        mem["discrete_4d_gb_1024cube_x100"] * 1024.0,
    ]
    colors = ["#38a169", "#718096", "#2f855a", "#4a5568"]
    bars_c = axes[2].bar(cats, mb_vals, color=colors, width=0.55)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Float32 Representation Size (MB, log scale)")
    axes[2].set_title(f"(c) Representation Footprint ({mem['compression_ratio_2dt']:.0f}× / {mem['compression_ratio_4d_est']:.0f}×)")
    axes[2].set_ylim(0.05, max(mb_vals) * 8.0)
    axes[2].grid(axis="y", alpha=0.25)
    for b, val in zip(bars_c, mb_vals):
        lbl = f"{val*1024:.0f} KB" if val < 1.0 else (f"{val:.1f} MB" if val < 1024 else f"{val/1024:.0f} GB")
        axes[2].text(b.get_x() + b.get_width() / 2, val * 1.25, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.suptitle("MicroCT-INR-Pilot — Quantitative Summary Across Real CWI Hardware & Dynamic 2D+t Flow", fontsize=12.0, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig4_metrics_and_memory_compression.png")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Running MicroCT-INR-Pilot Benchmark on {device} ({gpu_name})")

    res1, vis1 = run_experiment_1(device)
    res2, vis2 = run_experiment_2(device)

    total_time = time.perf_counter() - t_start
    payload = {
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "total_benchmark_runtime_s": round(total_time, 2),
        },
        "experiment_1_cwi_sim2real": res1,
        "experiment_2_dynamic_flow_inr": res2,
    }

    json_path = OUT_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics JSON -> {json_path}")

    plot_fig1_cwi_overview(res1, vis1)
    plot_fig2_cwi_sim2real(res1, vis1)
    plot_fig3_dynamic_flow(res2, vis2)
    plot_fig4_summary_dashboard(res1, res2)
    print(f"Generated fig1..fig4 in {OUT_DIR} | Total runtime: {total_time:.1f}s")


if __name__ == "__main__":
    main()
