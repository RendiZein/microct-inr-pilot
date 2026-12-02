"""Differentiable GPU CT Forward & Adjoint Operators (Pure PyTorch CUDA).

Implements:
  1. DifferentiableFanBeamProjector: exact physical millimeter 2D fan-beam ray marching
     matching CWI's FleX-ray scanner geometry, with optional differentiable COR/detector
     shift (delta_u_mm) and air-baseline offset (air_offset_b), plus exact autograd adjoint A^T.
  2. DifferentiableDynamicRadonProjector: continuous-time 2D+t ray-marching projector
     where every projection angle theta(t_k) carries a unique continuous timestamp t_k in [0, 1],
     supporting both discrete grid slicing and direct coordinate-based INR evaluation without
     intermediate voxel grids.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cwi_data import FanBeamGeometry


class DifferentiableFanBeamProjector(nn.Module):
    """Exact 2D millimeter fan-beam ray-marching operator for both voxel grids and continuous INRs."""

    def __init__(
        self,
        geom: FanBeamGeometry,
        img_size: int = 128,
        n_ray_samples: int = 192,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        self.geom = geom
        self.img_size = img_size
        self.n_ray_samples = n_ray_samples
        self.device = torch.device(device)

        # Detector lateral coordinates in mm centered around 0 before tra_det offset
        det_idx = torch.arange(geom.det_cols, dtype=torch.float32, device=self.device)
        det_u_base = (det_idx - 0.5 * (geom.det_cols - 1)) * geom.det_pixel_mm
        self.register_buffer("det_u_base", det_u_base)

        # Half-width of square reconstruction FOV in mm
        self.half_fov_mm = 0.5 * geom.vol_width_mm
        # Ray marching span covers circumscribed circle around square FOV: sqrt(2) * half_fov_mm
        self.ray_radius_mm = math.sqrt(2.0) * self.half_fov_mm * 1.05
        s_grid = torch.linspace(
            geom.sod_mm - self.ray_radius_mm,
            geom.sod_mm + self.ray_radius_mm,
            n_ray_samples,
            dtype=torch.float32,
            device=self.device,
        )
        self.register_buffer("s_grid", s_grid)
        self.ds_mm = float((s_grid[-1] - s_grid[0]).item() / (n_ray_samples - 1))

    def build_ray_points(
        self,
        angles_rad: torch.Tensor,
        delta_u_mm: torch.Tensor | float = 0.0,
        det_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute normalized ray sample coordinates in [-1, 1]^2 (object frame) and step length ds_mm.

        Args:
          angles_rad: (V,) projection angles in radians
          delta_u_mm: optional differentiable detector/COR lateral shift in mm
          det_indices: optional subset of detector indices (D_sub,)

        Returns:
          coords_norm: (V, D, S, 2) normalized (x, y) in [-1, 1] for grid_sample / INR
          in_bounds: (V, D, S) float mask (1 inside square FOV, 0 outside)
          ds_eff: (V, D, 1) physical step length in mm along each unit ray
        """
        g = self.geom
        u_vals = self.det_u_base if det_indices is None else self.det_u_base[det_indices]
        # Detector lateral position relative to object center, including learnable shift delta_u_mm
        det_x = (g.tra_det_mm - g.tra_obj_mm) + u_vals + delta_u_mm  # (D,)
        det_y = torch.full_like(det_x, g.odd_mm)

        src_x = torch.tensor(g.tra_tube_mm - g.tra_obj_mm, dtype=torch.float32, device=self.device)
        src_y = torch.tensor(-g.sod_mm, dtype=torch.float32, device=self.device)

        # Unit ray direction in lab frame (D,)
        dx = det_x - src_x
        dy = det_y - src_y
        ray_len = torch.sqrt(dx * dx + dy * dy + 1e-12)
        dir_x = dx / ray_len
        dir_y = dy / ray_len

        # Sample points along each ray in lab frame: (D, S)
        # Note: s_grid is measured along unit ray from source
        s = self.s_grid.view(1, -1)  # (1, S)
        lab_x = src_x + dir_x.unsqueeze(-1) * s  # (D, S)
        lab_y = src_y + dir_y.unsqueeze(-1) * s  # (D, S)

        # Rotate lab ray points into object frame matching FleX-ray / tomosipo gantry rotation
        cos_t = torch.cos(angles_rad).view(-1, 1, 1)  # (V, 1, 1)
        sin_t = torch.sin(angles_rad).view(-1, 1, 1)

        obj_x = cos_t * lab_x.unsqueeze(0) - sin_t * lab_y.unsqueeze(0)   # (V, D, S)
        obj_y = sin_t * lab_x.unsqueeze(0) + cos_t * lab_y.unsqueeze(0)   # (V, D, S)

        # Normalize to [-1, 1] matching reconstruction FOV
        nx = obj_x / self.half_fov_mm
        ny = obj_y / self.half_fov_mm
        coords_norm = torch.stack([nx, ny], dim=-1)  # (V, D, S, 2)

        in_bounds = ((nx.abs() <= 1.0) & (ny.abs() <= 1.0)).float()
        ds_eff = torch.full((angles_rad.shape[0], u_vals.shape[0], 1), self.ds_mm, device=self.device)
        return coords_norm, in_bounds, ds_eff

    def project_volume(
        self,
        vol: torch.Tensor,
        angles_rad: torch.Tensor,
        delta_u_mm: torch.Tensor | float = 0.0,
        air_offset_b: torch.Tensor | float = 0.0,
        chunk_views: int = 128,
    ) -> torch.Tensor:
        """Forward project a 2D volume (H, W) -> sinogram (V, D) via bilinear ray marching."""
        vol_4d = vol.view(1, 1, vol.shape[-2], vol.shape[-1])
        outs = []
        n_views = angles_rad.shape[0]
        for i in range(0, n_views, chunk_views):
            ang_chunk = angles_rad[i : i + chunk_views]
            coords, mask, _ = self.build_ray_points(ang_chunk, delta_u_mm=delta_u_mm)
            v_c, d_c, s_c, _ = coords.shape
            grid = coords.view(1, v_c * d_c, s_c, 2)
            sampled = F.grid_sample(
                vol_4d,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).view(v_c, d_c, s_c)
            proj = (sampled * mask).sum(dim=-1) * self.ds_mm + air_offset_b
            outs.append(proj)
        return torch.cat(outs, dim=0)

    def backproject(
        self,
        sino: torch.Tensor,
        angles_rad: torch.Tensor,
        delta_u_mm: torch.Tensor | float = 0.0,
        chunk_views: int = 128,
    ) -> torch.Tensor:
        """Exact mathematical adjoint A^T(sino) -> (H, W) via autograd VJP."""
        acc = torch.zeros((self.img_size, self.img_size), dtype=torch.float32, device=self.device)
        n_views = angles_rad.shape[0]
        for i in range(0, n_views, chunk_views):
            ang_chunk = angles_rad[i : i + chunk_views]
            sino_chunk = sino[i : i + chunk_views]
            dummy = torch.zeros((self.img_size, self.img_size), dtype=torch.float32, device=self.device, requires_grad=True)
            proj_chunk = self.project_volume(dummy, ang_chunk, delta_u_mm=delta_u_mm, chunk_views=chunk_views)
            grad_vol = torch.autograd.grad(
                outputs=proj_chunk,
                inputs=dummy,
                grad_outputs=sino_chunk,
                create_graph=False,
                retain_graph=False,
            )[0]
            acc = acc + grad_vol
        return acc

    def project_inr(
        self,
        inr_model: nn.Module,
        angles_rad: torch.Tensor,
        det_indices: torch.Tensor | None = None,
        delta_u_mm: torch.Tensor | float = 0.0,
        air_offset_b: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        """Evaluate a continuous 2D INR directly along fan-beam rays (zero intermediate voxel grid)."""
        coords, mask, _ = self.build_ray_points(
            angles_rad, delta_u_mm=delta_u_mm, det_indices=det_indices
        )
        v_c, d_c, s_c, _ = coords.shape
        flat_coords = coords.reshape(-1, 2)
        vals = inr_model(flat_coords).view(v_c, d_c, s_c)
        return (vals * mask).sum(dim=-1) * self.ds_mm + air_offset_b

    def project_inr_ray_pairs(
        self,
        inr_model: nn.Module,
        angles_ray: torch.Tensor,
        det_idx_ray: torch.Tensor,
        delta_u_mm: torch.Tensor | float = 0.0,
        air_offset_b: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        """Evaluate a continuous 2D INR along R independent (angle_r, det_r) stochastic ray pairs."""
        g = self.geom
        u_vals = self.det_u_base[det_idx_ray]  # (R,)
        det_x = (g.tra_det_mm - g.tra_obj_mm) + u_vals + delta_u_mm
        det_y = torch.full_like(det_x, g.odd_mm)

        src_x = torch.tensor(g.tra_tube_mm - g.tra_obj_mm, dtype=torch.float32, device=self.device)
        src_y = torch.tensor(-g.sod_mm, dtype=torch.float32, device=self.device)

        dx = det_x - src_x
        dy = det_y - src_y
        ray_len = torch.sqrt(dx * dx + dy * dy + 1e-12)
        dir_x = dx / ray_len
        dir_y = dy / ray_len

        s = self.s_grid.view(1, -1)  # (1, S)
        lab_x = src_x + dir_x.unsqueeze(-1) * s  # (R, S)
        lab_y = src_y + dir_y.unsqueeze(-1) * s  # (R, S)

        cos_t = torch.cos(angles_ray).unsqueeze(-1)  # (R, 1)
        sin_t = torch.sin(angles_ray).unsqueeze(-1)

        obj_x = cos_t * lab_x - sin_t * lab_y
        obj_y = sin_t * lab_x + cos_t * lab_y

        nx = obj_x / self.half_fov_mm
        ny = obj_y / self.half_fov_mm
        coords = torch.stack([nx, ny], dim=-1)  # (R, S, 2)
        mask = ((nx.abs() <= 1.0) & (ny.abs() <= 1.0)).float()

        r_c, s_c, _ = coords.shape
        vals = inr_model(coords.reshape(-1, 2)).view(r_c, s_c)
        return (vals * mask).sum(dim=-1) * self.ds_mm + air_offset_b


class DifferentiableDynamicRadonProjector(nn.Module):
    """Continuous-time 2D+t parallel-beam Radon projector where view k has angle theta_k & timestamp t_k."""

    def __init__(
        self,
        n_det: int = 128,
        n_ray_samples: int = 128,
        fov_width: float = 2.0,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        self.n_det = n_det
        self.n_ray_samples = n_ray_samples
        self.fov_width = fov_width
        self.half_fov = 0.5 * fov_width
        self.device = torch.device(device)

        u_grid = torch.linspace(-1.0, 1.0, n_det, dtype=torch.float32, device=self.device)
        s_grid = torch.linspace(-1.0, 1.0, n_ray_samples, dtype=torch.float32, device=self.device)
        self.register_buffer("u_grid", u_grid)
        self.register_buffer("s_grid", s_grid)
        self.ds = float(fov_width / (n_ray_samples - 1))

    def build_ray_coords(
        self,
        angles_rad: torch.Tensor,
        det_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ray coordinates (V, D, S, 2) in [-1, 1]^2 for parallel-beam projections."""
        u = self.u_grid if det_indices is None else self.u_grid[det_indices]  # (D,)
        s = self.s_grid  # (S,)
        uu = u.view(1, -1, 1)
        ss = s.view(1, 1, -1)

        cos_t = torch.cos(angles_rad).view(-1, 1, 1)
        sin_t = torch.sin(angles_rad).view(-1, 1, 1)

        # Ray perpendicular to (cos_t, sin_t): x = u cos_t - s sin_t, y = u sin_t + s cos_t
        x = uu * cos_t - ss * sin_t
        y = uu * sin_t + ss * cos_t
        coords = torch.stack([x, y], dim=-1)  # (V, D, S, 2)
        in_bounds = ((x.abs() <= 1.0) & (y.abs() <= 1.0)).float()
        return coords, in_bounds

    def project_static_volume(self, vol: torch.Tensor, angles_rad: torch.Tensor) -> torch.Tensor:
        """Forward project a static 2D grid (H, W) -> (V, D)."""
        vol_4d = vol.view(1, 1, vol.shape[-2], vol.shape[-1])
        coords, mask = self.build_ray_coords(angles_rad)
        v_c, d_c, s_c, _ = coords.shape
        sampled = F.grid_sample(
            vol_4d,
            coords.view(1, v_c * d_c, s_c, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).view(v_c, d_c, s_c)
        return (sampled * mask).sum(dim=-1) * self.ds

    def backproject_static(self, sino: torch.Tensor, angles_rad: torch.Tensor, img_size: int) -> torch.Tensor:
        """Exact adjoint A^T(sino) -> (img_size, img_size)."""
        dummy = torch.zeros((img_size, img_size), dtype=torch.float32, device=self.device, requires_grad=True)
        proj = self.project_static_volume(dummy, angles_rad)
        return torch.autograd.grad(proj, dummy, grad_outputs=sino)[0]

    def project_inr_2dt(
        self,
        inr_model: nn.Module,
        angles_rad: torch.Tensor,
        times: torch.Tensor,
        det_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate a continuous 2D+t INR f_theta(x, y, t) along dynamic rays at exact timestamps t_k."""
        coords_xy, mask = self.build_ray_coords(angles_rad, det_indices=det_indices)
        v_c, d_c, s_c, _ = coords_xy.shape
        t_exp = times.view(v_c, 1, 1, 1).expand(v_c, d_c, s_c, 1)
        coords_xyt = torch.cat([coords_xy, t_exp], dim=-1).reshape(-1, 3)
        vals = inr_model(coords_xyt).view(v_c, d_c, s_c)
        return (vals * mask).sum(dim=-1) * self.ds

    def project_inr_2dt_ray_pairs(
        self,
        inr_model: nn.Module,
        angles_ray: torch.Tensor,
        times_ray: torch.Tensor,
        det_idx_ray: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate a continuous 2D+t INR along R independent stochastic (angle, time, det) rays."""
        u = self.u_grid[det_idx_ray].unsqueeze(-1)  # (R, 1)
        s = self.s_grid.view(1, -1)                 # (1, S)
        cos_t = torch.cos(angles_ray).unsqueeze(-1)
        sin_t = torch.sin(angles_ray).unsqueeze(-1)

        x = u * cos_t - s * sin_t
        y = u * sin_t + s * cos_t
        mask = ((x.abs() <= 1.0) & (y.abs() <= 1.0)).float()
        t_exp = times_ray.unsqueeze(-1).expand_as(x)

        coords_xyt = torch.stack([x, y, t_exp], dim=-1).reshape(-1, 3)
        vals = inr_model(coords_xyt).view(angles_ray.shape[0], s.shape[1])
        return (vals * mask).sum(dim=-1) * self.ds
