"""Quantitative Evaluation Metrics for Real CWI CT, Dynamic 2D+t CT, Flow Fields, & Compression.

Zero heavy dependencies (NumPy + SciPy only). Includes:
  - PSNR, SSIM (Wang et al. 2004), NRMSE (with CWI min-max normalization protocol)
  - DYRECT-style Transition-Time MAE (in CT rotation fractions)
  - CTracks-style Flow-Field End-Point Error (EPE), Relative Magnitude Error, & Angular Error
  - Exact Memory Compression Ratio (INR weights vs. discrete 2D+t and extrapolated 4D voxel grids)
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def normalize_minmax(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def compute_psnr(gt: np.ndarray, rec: np.ndarray, data_range: float = 1.0) -> float:
    gt_f = np.asarray(gt, dtype=np.float64)
    rec_f = np.asarray(rec, dtype=np.float64)
    mse = float(np.mean((gt_f - rec_f) ** 2))
    if mse < 1e-15:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def compute_nrmse(gt: np.ndarray, rec: np.ndarray) -> float:
    gt_f = np.asarray(gt, dtype=np.float64)
    rec_f = np.asarray(rec, dtype=np.float64)
    return float(np.linalg.norm(gt_f - rec_f) / (np.linalg.norm(gt_f) + 1e-12))


def _ssim_2d(gt: np.ndarray, rec: np.ndarray, data_range: float = 1.0, sigma: float = 1.5) -> float:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mu_x = gaussian_filter(gt, sigma=sigma)
    mu_y = gaussian_filter(rec, sigma=sigma)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    s_x2 = np.maximum(gaussian_filter(gt * gt, sigma=sigma) - mu_x2, 0.0)
    s_y2 = np.maximum(gaussian_filter(rec * rec, sigma=sigma) - mu_y2, 0.0)
    s_xy = gaussian_filter(gt * rec, sigma=sigma) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * s_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (s_x2 + s_y2 + c2)
    return float(np.mean(num / den))


def compute_ssim(gt: np.ndarray, rec: np.ndarray, data_range: float = 1.0) -> float:
    gt_f = np.asarray(gt, dtype=np.float64)
    rec_f = np.asarray(rec, dtype=np.float64)
    if gt_f.ndim == 2:
        return _ssim_2d(gt_f, rec_f, data_range=data_range)
    if gt_f.ndim == 3:
        return float(np.mean([_ssim_2d(gt_f[i], rec_f[i], data_range=data_range) for i in range(gt_f.shape[0])]))
    raise ValueError(f"Expected 2D or 3D array, got {gt_f.shape}")


def compute_cwi_metrics(gt_ref: np.ndarray, rec: np.ndarray) -> dict[str, float]:
    """Match CWI solver_2d.py evaluation protocol (min-max normalized |x| -> PSNR, SSIM, NRMSE)."""
    g = normalize_minmax(np.abs(gt_ref))
    r = normalize_minmax(np.abs(rec))
    return {
        "psnr_db": round(compute_psnr(g, r, data_range=1.0), 2),
        "ssim": round(compute_ssim(g, r, data_range=1.0), 4),
        "nrmse": round(compute_nrmse(g, r), 4),
    }


def extract_transition_time_map(
    frames: np.ndarray,
    times: np.ndarray,
    threshold_frac: float = 0.5,
) -> np.ndarray:
    """Estimate local brine arrival time t*(x, y) via sub-frame linear crossing of 50% peak rise."""
    # frames: (T, H, W)
    mu0 = frames[0]
    mu_max = frames.max(axis=0)
    thresh = mu0 + threshold_frac * np.maximum(mu_max - mu0, 1e-4)

    t_est = np.full(frames.shape[1:], np.nan, dtype=np.float64)
    for k in range(len(times) - 1):
        f0, f1 = frames[k], frames[k + 1]
        crossed = np.isnan(t_est) & (f0 < thresh) & (f1 >= thresh)
        alpha = np.clip((thresh - f0) / np.maximum(f1 - f0, 1e-6), 0.0, 1.0)
        t_cross = times[k] + alpha * (times[k + 1] - times[k])
        t_est = np.where(crossed, t_cross, t_est)
    return t_est


def compute_transition_time_metrics(
    t_gt: np.ndarray,
    t_est: np.ndarray,
    valid_mask: np.ndarray,
    n_rotations: int = 3,
) -> dict[str, float]:
    """Compute DYRECT-style transition-time MAE in both normalized time [0,1] and CT rotation units."""
    m = valid_mask & np.isfinite(t_gt) & np.isfinite(t_est)
    coverage = float(m.sum() / max(1, valid_mask.sum()))
    if m.sum() == 0:
        return {"mae_norm": float("nan"), "mae_rotations": float("nan"), "valid_coverage": 0.0}
    mae_norm = float(np.mean(np.abs(t_est[m] - t_gt[m])))
    return {
        "mae_norm": round(mae_norm, 4),
        "mae_rotations": round(mae_norm * n_rotations, 4),
        "valid_coverage": round(coverage, 4),
    }


def compute_flow_metrics(
    vx_gt: np.ndarray,
    vy_gt: np.ndarray,
    vx_est: np.ndarray,
    vy_est: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Compute End-Point Error (EPE), relative speed error, and mean angular error (deg) inside pore space."""
    m = mask & (np.hypot(vx_gt, vy_gt) > 0.15)
    if m.sum() == 0:
        return {"epe": float("nan"), "rel_mag_err_pct": float("nan"), "angular_err_deg": float("nan")}

    dx = vx_est[m] - vx_gt[m]
    dy = vy_est[m] - vy_gt[m]
    epe = float(np.mean(np.hypot(dx, dy)))

    mag_gt = np.hypot(vx_gt[m], vy_gt[m])
    mag_est = np.hypot(vx_est[m], vy_est[m])
    rel_mag_err_pct = float(100.0 * np.mean(np.abs(mag_est - mag_gt) / (mag_gt + 1e-8)))

    dot = vx_gt[m] * vx_est[m] + vy_gt[m] * vy_est[m]
    cos_ang = np.clip(dot / (mag_gt * mag_est + 1e-8), -1.0, 1.0)
    ang_deg = float(np.mean(np.degrees(np.arccos(cos_ang))))

    return {
        "epe": round(epe, 4),
        "rel_mag_err_pct": round(rel_mag_err_pct, 2),
        "angular_err_deg": round(ang_deg, 2),
    }


def compute_memory_compression_stats(
    inr_param_count: int,
    grid_2dt_shape: tuple[int, int, int] = (180, 128, 128),
    grid_4d_extrap_shape: tuple[int, int, int, int] = (100, 1024, 1024, 1024),
    inr_4d_param_count: int = 500_000,
) -> dict[str, float]:
    """Compare float32 memory footprint of INR parameters vs. discrete 2D+t and 4D voxel grids."""
    bytes_per_float = 4
    inr_kb = (inr_param_count * bytes_per_float) / 1024.0
    grid_2dt_kb = (int(np.prod(grid_2dt_shape)) * bytes_per_float) / 1024.0
    ratio_2dt = grid_2dt_kb / max(inr_kb, 1e-6)

    inr_4d_mb = (inr_4d_param_count * bytes_per_float) / (1024.0 ** 2)
    grid_4d_gb = (int(np.prod(grid_4d_extrap_shape)) * bytes_per_float) / (1024.0 ** 3)
    ratio_4d = (grid_4d_gb * 1024.0) / max(inr_4d_mb, 1e-6)

    return {
        "inr_2dt_params": int(inr_param_count),
        "inr_2dt_kb": round(inr_kb, 2),
        "discrete_2dt_kb": round(grid_2dt_kb, 2),
        "compression_ratio_2dt": round(ratio_2dt, 1),
        "inr_4d_mb_est": round(inr_4d_mb, 2),
        "discrete_4d_gb_1024cube_x100": round(grid_4d_gb, 1),
        "compression_ratio_4d_est": round(ratio_4d, 0),
    }
