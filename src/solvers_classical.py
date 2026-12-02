"""Classical CT Reconstruction Baselines (Pure PyTorch CUDA).

Implements:
  1. CGLS (Conjugate Gradient Least Squares) — matches CWI DDS-experimentalCT baseline & full-view reference.
  2. Proximal Gradient / FISTA with Isotropic Total Variation (SIRT-TV) — strong classical convex baseline.
  3. Windowed Ramp-Filtered Backprojection (FBP) — fast analytical baseline illustrating sparse/motion artifacts.
"""

from __future__ import annotations

import torch


def _tv_denoise_2d(img: torch.Tensor, weight: float, n_iter: int = 20) -> torch.Tensor:
    """Chambolle (2004) dual projection algorithm for isotropic 2D Total Variation denoising.

    Solves min_u 0.5 ||u - img||_2^2 + weight * TV(u) via exact dual projection (tau <= 1/8).
    """
    if weight <= 0.0:
        return img
    px = torch.zeros_like(img)
    py = torch.zeros_like(img)
    tau = 0.125
    inv_w = 1.0 / max(weight, 1e-12)
    for _ in range(n_iter):
        # Discrete divergence: (div p)[i, j] = px[i, j] - px[i, j-1] + py[i, j] - py[i-1, j]
        # Satisfies <grad u, p> = -<u, div p>
        div = torch.zeros_like(img)
        div[:, :-1] += px[:, :-1]
        div[:, 1:] -= px[:, :-1]
        div[:-1, :] += py[:-1, :]
        div[1:, :] -= py[:-1, :]

        # Primal iterate u = img + weight * div(p)
        u = img + weight * div
        gx = torch.zeros_like(img)
        gy = torch.zeros_like(img)
        gx[:, :-1] = (u[:, 1:] - u[:, :-1]) * inv_w
        gy[:-1, :] = (u[1:, :] - u[:-1, :]) * inv_w

        norm = torch.sqrt(gx * gx + gy * gy)
        denom = 1.0 + tau * norm
        px = (px + tau * gx) / denom
        py = (py + tau * gy) / denom

    div = torch.zeros_like(img)
    div[:, :-1] += px[:, :-1]
    div[:, 1:] -= px[:, :-1]
    div[:-1, :] += py[:-1, :]
    div[1:, :] -= py[:-1, :]
    return img + weight * div


def reconstruct_cgls(
    forward_fn,
    adjoint_fn,
    sinogram: torch.Tensor,
    vol_shape: tuple[int, int],
    n_iter: int = 20,
    tikhonov_lam: float = 0.0,
    non_negative: bool = True,
) -> torch.Tensor:
    """Conjugate Gradient Least Squares solving min_x 0.5||Ax - y||^2 + 0.5*lam*||x||^2."""
    device = sinogram.device
    x = torch.zeros(vol_shape, dtype=torch.float32, device=device)
    b = adjoint_fn(sinogram)
    r = b.clone()
    p = r.clone()
    rs_old = torch.sum(r * r)

    for _ in range(n_iter):
        Ap = adjoint_fn(forward_fn(p))
        if tikhonov_lam > 0.0:
            Ap = Ap + tikhonov_lam * p
        denom = torch.sum(p * Ap) + 1e-12
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = torch.sum(r * r)
        if rs_new.item() < 1e-14:
            break
        p = r + (rs_new / (rs_old + 1e-12)) * p
        rs_old = rs_new

    if non_negative:
        x = torch.clamp(x, min=0.0)
    return x


def estimate_operator_norm_sq(
    forward_fn,
    adjoint_fn,
    vol_shape: tuple[int, int],
    device: torch.device,
    n_power_iters: int = 8,
) -> float:
    """Power iteration estimate of L = ||A^T A||_2 for guaranteed FISTA step-size stability."""
    g = torch.Generator(device=device)
    g.manual_seed(0)
    v = torch.randn(vol_shape, generator=g, device=device)
    v = v / (torch.norm(v) + 1e-12)
    eig = 1.0
    for _ in range(n_power_iters):
        Av = adjoint_fn(forward_fn(v))
        eig = float(torch.norm(Av).item())
        v = Av / (eig + 1e-12)
    return max(eig, 1e-6)


def reconstruct_fista_tv(
    forward_fn,
    adjoint_fn,
    sinogram: torch.Tensor,
    vol_shape: tuple[int, int],
    n_iter: int = 60,
    tv_weight: float = 0.015,
    tv_inner_iters: int = 15,
    non_negative: bool = True,
) -> torch.Tensor:
    """FISTA with Isotropic Total Variation regularization (strong classical convex baseline)."""
    device = sinogram.device
    L = estimate_operator_norm_sq(forward_fn, adjoint_fn, vol_shape, device=device)
    step = 1.0 / (1.05 * L)

    x = torch.zeros(vol_shape, dtype=torch.float32, device=device)
    y = x.clone()
    t = 1.0

    for _ in range(n_iter):
        grad = adjoint_fn(forward_fn(y) - sinogram)
        z = y - step * grad
        x_next = _tv_denoise_2d(z, weight=step * tv_weight, n_iter=tv_inner_iters)
        if non_negative:
            x_next = torch.clamp(x_next, min=0.0)
        t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next

    return x


def reconstruct_ramp_fbp(
    adjoint_fn,
    sinogram: torch.Tensor,
    n_views: int,
    non_negative: bool = True,
) -> torch.Tensor:
    """Analytical Ramp-Filtered Backprojection (Ram-Lak filter in Fourier domain along detector axis)."""
    n_det = sinogram.shape[-1]
    n_fft = 1 << (2 * n_det - 1).bit_length()
    freqs = torch.fft.rfftfreq(n_fft, device=sinogram.device)
    # Ram-Lak ramp filter with gentle Hann apodization to control high-frequency noise
    ramp = 2.0 * freqs * (0.5 + 0.5 * torch.cos(torch.pi * freqs / (freqs[-1] + 1e-12)))

    sino_pad = torch.nn.functional.pad(sinogram, (0, n_fft - n_det))
    sino_fft = torch.fft.rfft(sino_pad, dim=-1)
    filtered = torch.fft.irfft(sino_fft * ramp.unsqueeze(0), n=n_fft, dim=-1)[:, :n_det]

    rec = adjoint_fn(filtered) * (torch.pi / max(1, n_views))
    if non_negative:
        rec = torch.clamp(rec, min=0.0)
    return rec
