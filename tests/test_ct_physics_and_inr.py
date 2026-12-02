"""Deterministic Physics, Geometry, Autograd PDE, and CUDA Unit Tests for MicroCT-INR-Pilot."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cwi_data import get_sparse_view_indices, load_cwi_experimental_sinogram
from src.dynamic_phantom import AnalyticalPorousFlowPhantom
from src.forward_ct import DifferentiableDynamicRadonProjector, DifferentiableFanBeamProjector
from src.solver_inr import (
    FourierFeatureINR,
    PhysicsCoupledFlowINR,
    SelfCalibratedFanBeamINR,
    train_dynamic_inr,
    train_fanbeam_inr,
)
from src.solvers_classical import reconstruct_cgls

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_cwi_dataset_loader_and_settings():
    """Verify all 901 real FleX-ray projections load cleanly with exact CWI mm calibration."""
    sino, angles_deg, geom, diag = load_cwi_experimental_sinogram()
    assert sino.shape == (901, 478)
    assert angles_deg.shape == (901,)
    assert np.isfinite(sino).all()
    assert abs(geom.sod_mm - 234.92) < 0.05
    assert abs(geom.sdd_mm - 400.00) < 0.05
    assert abs(geom.det_pixel_mm - 0.2992) < 1e-4
    assert geom.det_cols == 478
    # Verify real tube flux drift diagnostic is captured
    assert abs(diag["tube_flux_drift_pct"]) > 0.1
    assert diag["sino_max"] > 0.5


def test_fanbeam_adjoint_identity():
    """Verify exact inner-product adjoint identity <A x, y> == <x, A^T y> for fan-beam projector."""
    _, _, geom, _ = load_cwi_experimental_sinogram()
    proj = DifferentiableFanBeamProjector(geom, img_size=64, n_ray_samples=96, device=DEVICE)
    angles = torch.linspace(0.0, 2.0 * math.pi, 16, device=DEVICE)

    gen = torch.Generator(device=DEVICE).manual_seed(7)
    x = torch.rand((64, 64), generator=gen, device=DEVICE)
    y = torch.rand((16, geom.det_cols), generator=gen, device=DEVICE)

    Ax = proj.project_volume(x, angles)
    ATy = proj.backproject(y, angles)

    lhs = float(torch.sum(Ax * y).item())
    rhs = float(torch.sum(x * ATy).item())
    rel_err = abs(lhs - rhs) / (abs(lhs) + 1e-12)
    assert rel_err < 1e-4, f"Adjoint mismatch: lhs={lhs}, rhs={rhs}, rel_err={rel_err}"


def test_radon_mass_conservation():
    """Verify Beer-Lambert line integral conservation across all projection angles."""
    proj = DifferentiableDynamicRadonProjector(n_det=96, n_ray_samples=96, device=DEVICE)
    lin = torch.linspace(-1.0, 1.0, 96, device=DEVICE)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    disk = ((xx ** 2 + yy ** 2) <= 0.45 ** 2).float()

    angles = torch.linspace(0.0, math.pi, 18, device=DEVICE)
    sino = proj.project_static_volume(disk, angles)
    du = float(2.0 / (96 - 1))
    proj_masses = sino.sum(dim=-1) * du
    # Mass should be rotationally invariant across all angles (< 2% discretization variation)
    spread = float((proj_masses.max() - proj_masses.min()) / proj_masses.mean())
    assert spread < 0.02, f"Mass conservation failed across angles: spread={spread:.4f}"


def test_dynamic_phantom_incompressibility_and_advection():
    """Verify analytical porous-media phantom satisfies div(v)=0 and exact advection PDE."""
    phantom = AnalyticalPorousFlowPhantom()
    lin = torch.linspace(-0.7, 0.7, 64)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    pore_mask, vx, vy = phantom.pore_mask_and_velocity(xx, yy)
    assert pore_mask.sum().item() > 200
    assert float(vx[pore_mask].max()) > 1.0
    # vy == 0 and vx depends only on y -> dvx/dx + dvy/dy == 0 identically inside channels
    assert float(vy.abs().max()) == 0.0

    # Check advection PDE numerically inside interior pore points: d(mu)/dt + vx * d(mu)/dx == 0
    eps = 1e-4
    t0 = torch.full_like(xx, 0.45)
    dmu_dt = (phantom.attenuation(xx, yy, t0 + eps) - phantom.attenuation(xx, yy, t0 - eps)) / (2 * eps)
    dmu_dx = (phantom.attenuation(xx + eps, yy, t0) - phantom.attenuation(xx - eps, yy, t0)) / (2 * eps)
    interior = pore_mask & ((xx * xx + yy * yy) < 0.65 ** 2)
    residual = (dmu_dt + vx * dmu_dx)[interior].abs().mean().item()
    assert residual < 1e-2, f"Analytical advection residual too high: {residual}"


def test_inr_autograd_derivatives():
    """Verify exact PyTorch autograd derivatives of 2D+t INR match central finite differences (float64)."""
    net = FourierFeatureINR(in_dim=3, hidden_dim=32, num_layers=3, num_frequencies=16, sigma=2.0, seed=1).to(DEVICE).double()
    pts = torch.tensor([[0.1, -0.2, 0.3], [-0.4, 0.5, 0.7]], dtype=torch.float64, device=DEVICE, requires_grad=True)
    val = net(pts)
    grad_auto = torch.autograd.grad(val.sum(), pts)[0].detach()

    eps = 1e-6
    grad_fd = torch.zeros_like(grad_auto)
    with torch.no_grad():
        for dim in range(3):
            delta = torch.zeros_like(pts)
            delta[:, dim] = eps
            grad_fd[:, dim] = (net(pts + delta) - net(pts - delta)).squeeze(-1) / (2.0 * eps)

    rel_err = float(torch.norm(grad_auto - grad_fd) / (torch.norm(grad_fd) + 1e-12))
    assert rel_err < 1e-6, f"Autograd vs FD mismatch: rel_err={rel_err}"


def test_self_calibrated_cor_gradient():
    """Verify gradients flow cleanly to both delta_u_mm (COR shift) and air_offset_b."""
    _, _, geom, _ = load_cwi_experimental_sinogram()
    proj = DifferentiableFanBeamProjector(geom, img_size=64, n_ray_samples=64, device=DEVICE)
    core = FourierFeatureINR(in_dim=2, hidden_dim=32, num_layers=3, num_frequencies=16).to(DEVICE)
    wrap = SelfCalibratedFanBeamINR(core, learn_calibration=True).to(DEVICE)

    angles = torch.linspace(0.0, math.pi, 6, device=DEVICE)
    det_idx = torch.linspace(0, geom.det_cols - 1, 64, dtype=torch.long, device=DEVICE)
    pred = proj.project_inr(
        wrap.inr, angles, det_indices=det_idx, delta_u_mm=wrap.delta_u_mm, air_offset_b=wrap.air_offset_b
    )
    loss = (pred ** 2).mean()
    loss.backward()

    assert wrap.delta_u_mm.grad is not None and torch.isfinite(wrap.delta_u_mm.grad).all()
    assert wrap.air_offset_b.grad is not None and torch.isfinite(wrap.air_offset_b.grad).all()
    assert float(wrap.air_offset_b.grad.abs().item()) > 0.0


def test_exp1_cwi_cuda_smoke():
    """Smoke test Exp 1 (CGLS + Self-Calibrated Fan-Beam INR) on real CWI experimental projections."""
    sino_np, angles_deg, geom, _ = load_cwi_experimental_sinogram()
    idx, th_sub = get_sparse_view_indices(len(angles_deg), 12, mode="SV-CT")

    sino_t = torch.from_numpy(sino_np[idx]).to(DEVICE)
    ang_t = torch.deg2rad(torch.from_numpy(th_sub).to(DEVICE))
    proj = DifferentiableFanBeamProjector(geom, img_size=64, n_ray_samples=96, device=DEVICE)

    rec_cg = reconstruct_cgls(
        lambda v: proj.project_volume(v, ang_t),
        lambda s: proj.backproject(s, ang_t),
        sino_t,
        vol_shape=(64, 64),
        n_iter=8,
    )
    assert rec_cg.shape == (64, 64) and torch.isfinite(rec_cg).all() and float(rec_cg.max()) > 0.0

    wrap, hist = train_fanbeam_inr(
        proj,
        sino_t,
        ang_t,
        arch="fourier",
        learn_calibration=True,
        n_steps=40,
        hidden_dim=64,
        num_layers=3,
        det_batch_size=128,
    )
    assert hist[-1] < hist[0], f"INR loss did not decrease: {hist[0]} -> {hist[-1]}"
    grid = wrap.render_grid(64, DEVICE)
    assert grid.shape == (64, 64) and torch.isfinite(grid).all()


def test_exp2_flow_inr_cuda_smoke():
    """Smoke test Exp 2 (Physics-Coupled 2D+t Flow-INR) on continuous-rotation dynamic porous phantom."""
    phantom = AnalyticalPorousFlowPhantom()
    sim = phantom.simulate_continuous_rotation_sinogram(
        n_rotations=2, views_per_rotation=24, n_det=64, supersample_ray_steps=96, device=DEVICE
    )
    gt = phantom.sample_ground_truth_grid(grid_size=48, n_frames=5, device=DEVICE)
    proj = DifferentiableDynamicRadonProjector(n_det=64, n_ray_samples=64, device=DEVICE)

    model, hist = train_dynamic_inr(
        proj,
        sim["sino_noisy"],
        sim["angles_rad"],
        sim["times"],
        pore_mask_grid=gt["pore_mask"],
        use_physics_flow=True,
        n_steps=220,
        view_batch_size=12,
    )
    assert hist[-1] < hist[0], f"Dynamic Flow-INR loss did not decrease: {hist[0]} -> {hist[-1]}"
    seq = model.render_sequence(48, gt["times"], DEVICE)
    vx_est, vy_est = model.render_velocity(48, DEVICE)
    assert seq.shape == (5, 48, 48) and torch.isfinite(seq).all()
    assert vx_est.shape == (48, 48) and torch.isfinite(vx_est).all()
    assert vy_est.shape == (48, 48) and torch.isfinite(vy_est).all()
