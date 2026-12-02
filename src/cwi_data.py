"""Loader & Exact Millimeter Geometry Parser for CWI FleX-ray Dataset (Zenodo 19933727).

Faithfully reproduces the Beer-Lambert calibration (io_ct.py) and FleX-ray scanner geometry
(ts_flexray_orig.py, profile 'cwi-flexray-2022-10-28') from:
  Thomsen, Wang, Lucka, Demircan-Tureyen (ICIP 2026 / arXiv:2602.12755).

Zero heavy dependencies: uses PIL.Image + NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image


CWI_FLEXRAY_PROFILES = {
    "cwi-flexray-2022-10-28": {
        "tra_det": 24.0485,
        "ver_tube": -5.7730,
        "tra_obj": -0.5010,
    },
    "cwi-flexray-2022-05-31": {
        "tra_det": 24.4203,
        "ver_tube": -6.2281,
        "tra_obj": -0.5010,
        "roll_det": -0.262,
    },
}


@dataclass(frozen=True)
class FanBeamGeometry:
    """2D central-slice fan-beam geometry in physical millimeter units."""

    sod_mm: float
    sdd_mm: float
    odd_mm: float
    det_cols: int
    det_pixel_mm: float
    tra_tube_mm: float
    tra_det_mm: float
    tra_obj_mm: float
    vol_width_mm: float
    num_full_views: int
    start_angle_deg: float
    last_angle_deg: float
    voxel_size_orig_mm: float
    profile_name: str


def default_cwi_dataset_dir() -> Path:
    """Locate the extracted Zenodo 19933727 dataset (env var -> standalone data/ -> workspace fallback)."""
    import os

    env_dir = os.environ.get("CWI_DATASET_DIR")
    if env_dir:
        p = Path(env_dir)
        if (p / "scan settings.txt").exists():
            return p
        for match in p.rglob("scan settings.txt"):
            return match.parent

    # 1. Standalone repository location (populated by `python scripts/download_cwi_data.py`)
    local_data = Path(__file__).resolve().parents[1] / "data" / "cwi_zenodo_19933727"
    if local_data.exists():
        if (local_data / "scan settings.txt").exists():
            return local_data
        for match in local_data.rglob("scan settings.txt"):
            return match.parent

    # 2. Monorepo workspace fallback
    base = (
        Path(__file__).resolve().parents[2]
        / "reference_papers_and_code"
        / "cwi_dataset"
        / "extracted"
    )
    if base.exists():
        for match in base.rglob("scan settings.txt"):
            return match.parent

    raise FileNotFoundError(
        "CWI Zenodo 19933727 dataset not found. Run `python scripts/download_cwi_data.py` "
        "or set the `CWI_DATASET_DIR` environment variable."
    )


def parse_flexray_scan_settings(
    settings_path: Path,
    profile: str = "cwi-flexray-2022-10-28",
    fov_pixels: float = 210.0,
) -> FanBeamGeometry:
    """Parse CWI FleX-ray 'scan settings.txt' and apply ROI offset + calibration profile."""
    float_keys = {"Voxel size", "SOD", "SDD", "Start angle", "Last angle", "Binned pixel size"}
    int_keys = {"# projections", "Binning value"}
    pos_keys = {"ver_tube", "tra_tube", "ver_det", "tra_det", "tra_obj"}

    g: dict[str, object] = {"roll_det": 0.0}
    for line in settings_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        if key in float_keys:
            g[key] = float(val.strip())
        elif key in int_keys:
            g[key] = int(val.strip())
        elif key in pos_keys:
            g[key] = float(val.split(";", 1)[0].strip())
        elif key == "ROI (LTRB)":
            g[key] = [int(x.strip()) for x in val.split(",")]

    # Apply ROI offset (exact formula from ts_flexray_orig.py)
    roi = g["ROI (LTRB)"]
    centre_u = (roi[0] + roi[2]) // 2 - 971
    centre_v = (roi[1] + roi[3]) // 2 - 767
    raw_pixel_mm = 0.0748
    g["tra_det"] = float(g["tra_det"]) + centre_u * raw_pixel_mm
    g["ver_det"] = float(g["ver_det"]) + centre_v * raw_pixel_mm

    # Apply FleX-ray calibration profile
    if profile is not None:
        prof = CWI_FLEXRAY_PROFILES[profile]
        for k, delta in prof.items():
            g[k] = float(g.get(k, 0.0)) + float(delta)

    voxel_mm = float(g["Voxel size"]) * 1e-3
    sod = float(g["SOD"])
    sdd = float(g["SDD"])
    odd = sdd - sod
    det_cols = (roi[2] - roi[0] + 1) // int(g["Binning value"])
    det_pixel_mm = float(g["Binned pixel size"])
    vol_width_mm = float(fov_pixels) * voxel_mm

    return FanBeamGeometry(
        sod_mm=sod,
        sdd_mm=sdd,
        odd_mm=odd,
        det_cols=det_cols,
        det_pixel_mm=det_pixel_mm,
        tra_tube_mm=float(g["tra_tube"]),
        tra_det_mm=float(g["tra_det"]),
        tra_obj_mm=float(g["tra_obj"]),
        vol_width_mm=vol_width_mm,
        num_full_views=int(g["# projections"]),
        start_angle_deg=float(g["Start angle"]),
        last_angle_deg=float(g["Last angle"]),
        voxel_size_orig_mm=voxel_mm,
        profile_name=profile,
    )


def get_sparse_view_indices(total_views: int, n_views: int, mode: str = "SV-CT") -> tuple[np.ndarray, np.ndarray]:
    """Exact sparse-view subsampling matching CWI io_ct.py."""
    if n_views > total_views:
        raise ValueError(f"n_views={n_views} > total_views={total_views}")
    if mode == "SV-CT":
        indices = np.linspace(0, total_views - 1, n_views, dtype=int)
    elif mode == "LA-CT":
        limit = (total_views // 2) - 1
        indices = np.linspace(0, limit, n_views, dtype=int)
    else:
        raise ValueError(f"Unknown CT mode: {mode}")
    theta_full = np.linspace(0.0, 360.0, total_views, endpoint=False, dtype=np.float32)
    return indices, theta_full[indices]


def load_cwi_experimental_sinogram(
    dataset_dir: Path | None = None,
    profile: str = "cwi-flexray-2022-10-28",
    fov_pixels: float = 210.0,
) -> tuple[np.ndarray, np.ndarray, FanBeamGeometry, dict]:
    """Load and Beer-Lambert calibrate all 901 real experimental FleX-ray projections.

    Returns:
      sinogram: (901, 478) float32 optical depth p = -ln((I - I_dark) / (I_flat - I_dark))
      angles_deg: (901,) float32 angles in [0, 360)
      geom: parsed FanBeamGeometry in physical mm
      diagnostics: raw scanner flux-drift & air-baseline statistics
    """
    root = default_cwi_dataset_dir() if dataset_dir is None else Path(dataset_dir)
    geom = parse_flexray_scan_settings(root / "scan settings.txt", profile=profile, fov_pixels=fov_pixels)

    dark = np.asarray(Image.open(root / "di000000.tif"), dtype=np.float32).reshape(-1)
    flat_pre = np.asarray(Image.open(root / "io000000.tif"), dtype=np.float32).reshape(-1)
    flat_post = np.asarray(Image.open(root / "io000001.tif"), dtype=np.float32).reshape(-1)
    flat_avg = 0.5 * (flat_pre + flat_post)
    denom = np.maximum(flat_avg - dark, 1e-6)

    tifs = sorted(root.glob("scan_*.tif"))
    if len(tifs) != geom.num_full_views:
        raise RuntimeError(f"Expected {geom.num_full_views} scan TIFFs, found {len(tifs)}")

    rows = []
    for f in tifs:
        img = np.asarray(Image.open(f), dtype=np.float32).reshape(-1)
        trans = np.clip((img - dark) / denom, 1e-6, None)
        rows.append(-np.log(trans))

    sino = np.stack(rows, axis=0).astype(np.float32)
    angles_deg = np.linspace(0.0, 360.0, len(tifs), endpoint=False, dtype=np.float32)

    # Outer 40 detector channels on left and right are pure air rays
    air_cols = np.concatenate([sino[:, :40], sino[:, -40:]], axis=1)
    flux_drift_pct = float(100.0 * (flat_post.mean() - flat_pre.mean()) / (flat_pre.mean() + 1e-12))

    diagnostics = {
        "dataset_dir": root.name,
        "num_views": int(sino.shape[0]),
        "num_detectors": int(sino.shape[1]),
        "flat_pre_mean": round(float(flat_pre.mean()), 2),
        "flat_post_mean": round(float(flat_post.mean()), 2),
        "tube_flux_drift_pct": round(flux_drift_pct, 3),
        "air_ray_mean": round(float(air_cols.mean()), 5),
        "air_ray_std": round(float(air_cols.std()), 5),
        "sino_min": round(float(sino.min()), 5),
        "sino_max": round(float(sino.max()), 5),
        "negative_fraction": round(float((sino < 0).mean()), 4),
    }
    return sino, angles_deg, geom, diagnostics
