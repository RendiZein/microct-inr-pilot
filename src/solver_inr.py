"""Implicit Neural Representation (INR) Solvers for 2D Real Fan-Beam CT & 2D+t Dynamic Flow CT.

Implements:
  1. FourierFeatureINR: Gaussian Random Fourier Features + Residual MLP + Softplus (non-negative mu).
  2. SirenINR: Periodic sine-activation MLP (Sitzmann et al., NeurIPS 2020) with smooth analytical derivatives.
  3. SelfCalibratedFanBeamINR: Wraps any 2D INR with jointly differentiable COR/detector shift (delta_u_mm)
     and air-baseline flux-drift offset (air_offset_b) + continuous coordinate TV regularization.
  4. PhysicsCoupledFlowINR (G072826N Highlight): Simultaneously optimizes continuous space-time attenuation
     f_theta(x, y, t) and continuous pore-space velocity field v_phi(x, y) directly from raw projections
     via exact PyTorch autograd advection-continuity PDE coupling:
       d(f_theta)/dt + v_phi . grad(f_theta) = 0,   div(v_phi) = 0.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierFeatureINR(nn.Module):
    """Coordinate MLP with Random Fourier Feature (RFF) positional encoding."""

    def __init__(
        self,
        in_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_frequencies: int = 64,
        sigma: float | tuple[float, ...] = 4.0,
        seed: int = 42,
        out_dim: int = 1,
        non_negative: bool = True,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.non_negative = non_negative
        self.out_scale = float(out_scale)

        gen = torch.Generator()
        gen.manual_seed(seed)
        if isinstance(sigma, (tuple, list)):
            sig_vec = torch.tensor(sigma, dtype=torch.float32).view(in_dim, 1)
            B = torch.randn((in_dim, num_frequencies), generator=gen) * sig_vec
        else:
            B = torch.randn((in_dim, num_frequencies), generator=gen) * float(sigma)
        self.register_buffer("B", B)

        enc_dim = 2 * num_frequencies + in_dim
        layers: list[nn.Module] = []
        dims = [enc_dim] + [hidden_dim] * (num_layers - 1)
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(d_in, d_out))
            layers.append(nn.SiLU())
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, out_dim)

        # Well-conditioned initialization avoiding Softplus dead-tail vanishing gradients
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, -0.5 if non_negative else 0.0)

    def encode(self, coords: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (coords @ self.B)
        return torch.cat([coords, torch.sin(proj), torch.cos(proj)], dim=-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = self.backbone(self.encode(coords))
        out = self.head(h)
        if self.non_negative:
            return self.out_scale * F.softplus(out, beta=2.0)
        return self.out_scale * out


class SirenLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, omega_0: float = 30.0, is_first: bool = False) -> None:
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                bound = 1.0 / in_f
            else:
                bound = math.sqrt(6.0 / in_f) / omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SirenINR(nn.Module):
    """Sinusoidal Representation Network (SIREN) with smooth higher-order derivatives."""

    def __init__(
        self,
        in_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 4,
        omega_0: float = 15.0,
        out_dim: int = 1,
        non_negative: bool = True,
        out_scale: float = 1.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.non_negative = non_negative
        self.out_scale = float(out_scale)

        layers: list[nn.Module] = [SirenLayer(in_dim, hidden_dim, omega_0=omega_0, is_first=True)]
        for _ in range(num_layers - 2):
            layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0, is_first=False))
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_dim) / omega_0
            self.head.weight.uniform_(-bound, bound)
            nn.init.constant_(self.head.bias, -0.5 if non_negative else 0.0)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        out = self.head(self.net(coords))
        if self.non_negative:
            return self.out_scale * F.softplus(out, beta=2.0)
        return self.out_scale * out


class SelfCalibratedFanBeamINR(nn.Module):
    """2D INR wrapped with jointly differentiable COR shift (delta_u_mm) and air baseline (air_offset_b)."""

    def __init__(self, inr: nn.Module, learn_calibration: bool = True) -> None:
        super().__init__()
        self.inr = inr
        self.learn_calibration = learn_calibration
        self.delta_u_mm = nn.Parameter(torch.zeros(1), requires_grad=learn_calibration)
        self.air_offset_b = nn.Parameter(torch.zeros(1), requires_grad=learn_calibration)

    @torch.no_grad()
    def render_grid(self, img_size: int, device: torch.device) -> torch.Tensor:
        lin = torch.linspace(-1.0, 1.0, img_size, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
        return self.inr(coords).view(img_size, img_size)


def _continuous_spatial_tv_loss(inr: nn.Module, n_samples: int, device: torch.device, eps: float = 1e-4) -> torch.Tensor:
    """Isotropic TV regularization evaluated via exact autograd on random continuous coordinates."""
    coords = (torch.rand((n_samples, 2), device=device) * 2.0 - 1.0).requires_grad_(True)
    vals = inr(coords)
    grads = torch.autograd.grad(
        vals.sum(), coords, create_graph=True, retain_graph=True
    )[0]
    return torch.sqrt((grads ** 2).sum(dim=-1) + eps).mean()


def train_fanbeam_inr(
    projector,
    sinogram_obs: torch.Tensor,
    angles_rad: torch.Tensor,
    arch: str = "fourier",
    learn_calibration: bool = False,
    n_steps: int = 700,
    lr: float = 3e-3,
    tv_weight: float = 2e-4,
    hidden_dim: int = 128,
    num_layers: int = 4,
    sigma: float = 4.5,
    omega_0: float = 14.0,
    det_batch_size: int = 240,
    ray_batch_size: int = 512,
    out_scale: float = 0.05,
    seed: int = 42,
) -> tuple[SelfCalibratedFanBeamINR, list[float]]:
    """Train a 2D fan-beam INR directly on raw projections using stochastic ray-pair batching."""
    device = sinogram_obs.device
    torch.manual_seed(seed)

    if arch == "fourier":
        core = FourierFeatureINR(
            in_dim=2, hidden_dim=hidden_dim, num_layers=num_layers, sigma=sigma,
            out_scale=out_scale, seed=seed
        )
    elif arch == "siren":
        core = SirenINR(
            in_dim=2, hidden_dim=hidden_dim, num_layers=num_layers, omega_0=omega_0,
            out_scale=out_scale, seed=seed
        )
    else:
        raise ValueError(f"Unknown INR arch: {arch}")

    wrapper = SelfCalibratedFanBeamINR(core, learn_calibration=learn_calibration).to(device)
    param_groups = [{"params": wrapper.inr.parameters(), "lr": lr}]
    if learn_calibration:
        param_groups.append({"params": [wrapper.delta_u_mm], "lr": 1.2e-2})
        param_groups.append({"params": [wrapper.air_offset_b], "lr": 2.5e-3})

    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    n_views, n_det = sinogram_obs.shape
    total_rays = n_views * n_det
    use_ray_pairs = hasattr(projector, "project_inr_ray_pairs") and ray_batch_size < total_rays
    history: list[float] = []

    for step in range(n_steps):
        opt.zero_grad()

        # Gentle 80-step warmup before letting COR/air-baseline move freely
        if learn_calibration and step < 80:
            du = wrapper.delta_u_mm.detach()
            b_air = wrapper.air_offset_b.detach()
        else:
            du = wrapper.delta_u_mm
            b_air = wrapper.air_offset_b

        if use_ray_pairs:
            v_idx = torch.randint(0, n_views, (ray_batch_size,), device=device)
            d_idx = torch.randint(0, n_det, (ray_batch_size,), device=device)
            target = sinogram_obs[v_idx, d_idx]
            pred = projector.project_inr_ray_pairs(
                wrapper.inr, angles_rad[v_idx], d_idx, delta_u_mm=du, air_offset_b=b_air
            )
        else:
            if det_batch_size < n_det:
                det_idx = torch.randperm(n_det, device=device)[:det_batch_size]
                target = sinogram_obs[:, det_idx]
            else:
                det_idx = None
                target = sinogram_obs
            pred = projector.project_inr(
                wrapper.inr, angles_rad, det_indices=det_idx, delta_u_mm=du, air_offset_b=b_air
            )

        data_loss = F.mse_loss(pred, target)
        loss = data_loss

        if tv_weight > 0.0 and (step % 2 == 0):
            loss = loss + tv_weight * _continuous_spatial_tv_loss(wrapper.inr, n_samples=768, device=device)

        loss.backward()
        opt.step()
        sched.step()

        # Physical safety clamp on calibration parameters
        if learn_calibration:
            with torch.no_grad():
                wrapper.delta_u_mm.clamp_(-2.0, 2.0)
                wrapper.air_offset_b.clamp_(-0.1, 0.1)

        if step % 25 == 0 or step == n_steps - 1:
            history.append(float(data_loss.item()))

    return wrapper, history


class StaticDynamicAttenuationINR(nn.Module):
    """Physically decomposed 2D+t INR: f_theta(x, y, t) = f_static(x, y) + f_dyn(x, y, t).

    Mirrors dynamic micro-CT of porous media (UGCT / DYRECT / CTracks): the static branch
    leverages full multi-rotation angular coverage for sharp solid rock geometry, while the
    low-temporal-frequency dynamic branch captures continuous fluid invasion & tracer transport.
    """

    def __init__(
        self,
        hidden_dim_static: int = 96,
        hidden_dim_dyn: int = 96,
        num_layers: int = 4,
        sigma_static: float = 3.0,
        sigma_dyn: tuple[float, float, float] = (2.2, 2.2, 0.55),
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.static_net = FourierFeatureINR(
            in_dim=2,
            hidden_dim=hidden_dim_static,
            num_layers=num_layers,
            num_frequencies=48,
            sigma=sigma_static,
            out_dim=1,
            non_negative=True,
            out_scale=0.8,
            seed=seed,
        )
        self.dyn_net = FourierFeatureINR(
            in_dim=3,
            hidden_dim=hidden_dim_dyn,
            num_layers=num_layers,
            num_frequencies=48,
            sigma=sigma_dyn,
            out_dim=1,
            non_negative=True,
            out_scale=0.6,
            seed=seed + 7,
        )
        # Initialize dynamic branch slightly smaller so static geometry locks in cleanly first
        with torch.no_grad():
            self.dyn_net.head.bias.fill_(-1.2)

    def forward_static(self, coords_xy: torch.Tensor) -> torch.Tensor:
        return self.static_net(coords_xy)

    def forward_dynamic(self, coords_xyt: torch.Tensor) -> torch.Tensor:
        return self.dyn_net(coords_xyt)

    def forward(self, coords_xyt: torch.Tensor) -> torch.Tensor:
        return self.static_net(coords_xyt[..., :2]) + self.dyn_net(coords_xyt)


class PhysicsCoupledFlowINR(nn.Module):
    """Joint 2D+t Attenuation INR f_theta(x, y, t) + Continuous Velocity Field INR v_phi(x, y)."""

    def __init__(
        self,
        hidden_dim_mu: int = 64,
        num_layers_mu: int = 4,
        hidden_dim_v: int = 48,
        num_layers_v: int = 3,
        sigma_mu: tuple[float, float, float] = (1.6, 1.6, 0.50),
        sigma_v: float = 1.2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.mu_net = StaticDynamicAttenuationINR(
            hidden_dim_static=hidden_dim_mu,
            hidden_dim_dyn=hidden_dim_mu,
            num_layers=num_layers_mu,
            sigma_static=2.0,
            sigma_dyn=sigma_mu,
            seed=seed,
        )
        self.vel_net = FourierFeatureINR(
            in_dim=2,
            hidden_dim=hidden_dim_v,
            num_layers=num_layers_v,
            num_frequencies=24,
            sigma=sigma_v,
            out_dim=2,
            non_negative=False,
            out_scale=1.0,
            seed=seed + 17,
        )

    def forward_mu(self, coords_xyt: torch.Tensor) -> torch.Tensor:
        return self.mu_net(coords_xyt)

    def forward_velocity(self, coords_xy: torch.Tensor) -> torch.Tensor:
        return self.vel_net(coords_xy)

    def advection_and_divergence_loss(
        self,
        pore_coords_xy: torch.Tensor,
        times: torch.Tensor,
        wall_coords_xy: torch.Tensor | None = None,
        detach_mu_grads: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact autograd PDE residuals inside pore space:
          1) Advection on moving fluid component: d(f_dyn)/dt + v_phi . grad(f_dyn) = 0
             (activity-weighted so moving front/tracer regions dominate over static flat regions)
          2) Incompressibility: d(v_x)/dx + d(v_y)/dy = 0
          3) No-slip boundary on solid pore walls: v(wall) = 0
        """
        xy = pore_coords_xy.detach().clone().requires_grad_(True)
        t = times.detach().clone().requires_grad_(True)
        xyt = torch.cat([xy, t], dim=-1)

        mu_dyn = self.mu_net.forward_dynamic(xyt)
        dmu_dxy, dmu_dt = torch.autograd.grad(
            mu_dyn.sum(), (xy, t), create_graph=not detach_mu_grads, retain_graph=not detach_mu_grads
        )
        if detach_mu_grads:
            dmu_dxy = dmu_dxy.detach()
            dmu_dt = dmu_dt.detach()

        vel = self.vel_net(xy)  # (N, 2)

        # Activity-weighted advection residual: upweight points where the fluid front/tracer is actively moving
        grad_mag = torch.sqrt((dmu_dxy ** 2).sum(dim=-1) + (dmu_dt.squeeze(-1) ** 2) + 1e-6).detach()
        weights = grad_mag / (grad_mag.mean() + 1e-6)
        adv_res = dmu_dt.squeeze(-1) + (vel * dmu_dxy).sum(dim=-1)
        loss_adv = (weights * (adv_res ** 2)).mean()

        # Divergence-free incompressibility residual: dvx/dx + dvy/dy
        dvx_dxy = torch.autograd.grad(vel[:, 0].sum(), xy, create_graph=True, retain_graph=True)[0]
        dvy_dxy = torch.autograd.grad(vel[:, 1].sum(), xy, create_graph=True, retain_graph=True)[0]
        div_v = dvx_dxy[:, 0] + dvy_dxy[:, 1]
        loss_div = (div_v ** 2).mean()

        if wall_coords_xy is not None and wall_coords_xy.numel() > 0:
            v_wall = self.vel_net(wall_coords_xy)
            loss_bc = (v_wall ** 2).mean()
        else:
            loss_bc = torch.zeros((), device=xy.device)

        return loss_adv, loss_div, loss_bc

    @torch.no_grad()
    def render_sequence(self, grid_size: int, times: torch.Tensor, device: torch.device) -> torch.Tensor:
        lin = torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        xy = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
        frames = []
        for tk in times:
            t_col = torch.full((xy.shape[0], 1), float(tk), device=device)
            mu = self.mu_net(torch.cat([xy, t_col], dim=-1)).view(grid_size, grid_size)
            frames.append(mu)
        return torch.stack(frames, dim=0)

    @torch.no_grad()
    def render_velocity(self, grid_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        lin = torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        xy = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
        vel = self.vel_net(xy).view(grid_size, grid_size, 2)
        return vel[..., 0], vel[..., 1]


def train_dynamic_inr(
    projector,
    sino_obs: torch.Tensor,
    angles_rad: torch.Tensor,
    times: torch.Tensor,
    pore_mask_grid: torch.Tensor | None = None,
    use_physics_flow: bool = True,
    n_steps: int = 900,
    view_batch_size: int = 24,
    ray_batch_size: int = 320,
    lr_mu: float = 4.5e-3,
    lr_vel: float = 6e-3,
    lam_adv_mu: float = 1.0e-3,
    lam_div: float = 0.03,
    lam_bc: float = 0.05,
    lam_tv: float = 2.5e-4,
    seed: int = 42,
) -> tuple[PhysicsCoupledFlowINR, list[float]]:
    """Train either Plain Space-Time INR (use_physics_flow=False) or Physics-Coupled Flow-INR.

    Uses a physically conditioned two-phase curriculum to prevent PINN trivial-flatness collapse:
      - Phase 1 (first 40% of steps): Pure Radon + mild TV warmup so f_theta(x,y,t) locks onto
        accurate moving brine fronts & rock walls.
      - Phase 2 (remaining 60%): Jointly optimizes v_phi(x,y) via full-weight advection + div-free
        + no-slip PDEs while coupling gentle advection consistency (lam_adv_mu) back into f_theta.
    """
    device = sino_obs.device
    torch.manual_seed(seed)

    model = PhysicsCoupledFlowINR(seed=seed).to(device)
    opt_mu = torch.optim.Adam(model.mu_net.parameters(), lr=lr_mu)
    sched_mu = torch.optim.lr_scheduler.CosineAnnealingLR(opt_mu, T_max=n_steps, eta_min=lr_mu * 0.05)

    opt_vel = torch.optim.Adam(model.vel_net.parameters(), lr=lr_vel) if use_physics_flow else None
    vel_start = int(0.35 * n_steps)
    couple_start = int(0.55 * n_steps)
    sched_vel = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt_vel, T_max=max(1, n_steps - vel_start), eta_min=lr_vel * 0.05)
        if opt_vel is not None
        else None
    )

    # Precompute continuous pore interior & wall boundary sample pools from static pore segmentation
    # (mirrors UGCT/CTracks workflow where a high-quality static scan defines the pore mask!)
    pore_pool = None
    wall_pool = None
    if pore_mask_grid is not None:
        gsize = pore_mask_grid.shape[0]
        lin = torch.linspace(-1.0, 1.0, gsize, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        pm = pore_mask_grid.bool().to(device)
        pore_pool = torch.stack([xx[pm], yy[pm]], dim=-1)

        # Morphological boundary: solid pixels immediately adjacent to pore space
        pm_f = pm.float().view(1, 1, gsize, gsize)
        dilated = F.max_pool2d(pm_f, kernel_size=3, stride=1, padding=1).view(gsize, gsize) > 0.5
        wall_mask = dilated & (~pm)
        wall_pool = torch.stack([xx[wall_mask], yy[wall_mask]], dim=-1)

    n_views, n_det = sino_obs.shape
    use_ray_pairs = hasattr(projector, "project_inr_2dt_ray_pairs") and ray_batch_size < (n_views * n_det)
    history: list[float] = []

    for step in range(n_steps):
        # 1) Attenuation INR f_theta(x, y, t) update from continuous-time Radon projections
        opt_mu.zero_grad()
        if use_ray_pairs:
            v_idx = torch.randint(0, n_views, (ray_batch_size,), device=device)
            d_idx = torch.randint(0, n_det, (ray_batch_size,), device=device)
            pred = projector.project_inr_2dt_ray_pairs(model.mu_net, angles_rad[v_idx], times[v_idx], d_idx)
            data_loss = F.mse_loss(pred, sino_obs[v_idx, d_idx])
        else:
            idx = torch.randperm(n_views, device=device)[:view_batch_size]
            pred = projector.project_inr_2dt(model.mu_net, angles_rad[idx], times[idx])
            data_loss = F.mse_loss(pred, sino_obs[idx])
        loss_mu = data_loss

        # Mild space-time TV every 2 steps + sparsity on dynamic residual outside moving regions
        if lam_tv > 0.0 and (step % 2 == 0):
            c_tv = (torch.rand((768, 3), device=device) * torch.tensor([2.0, 2.0, 1.0], device=device)
                    + torch.tensor([-1.0, -1.0, 0.0], device=device)).requires_grad_(True)
            v_tv = model.mu_net(c_tv)
            g_tv = torch.autograd.grad(v_tv.sum(), c_tv, create_graph=True, retain_graph=True)[0]
            loss_mu = loss_mu + lam_tv * torch.sqrt((g_tv[:, :2] ** 2).sum(dim=-1) + 0.15 * (g_tv[:, 2] ** 2) + 1e-4).mean()
            # Mild L1 prior on dynamic branch so static rock stays cleanly in static_net
            loss_mu = loss_mu + 1.5e-3 * model.mu_net.forward_dynamic(c_tv).mean()

        # Coupled PDE feedback into f_dyn once v_phi has locked onto the flow field
        if use_physics_flow and pore_pool is not None and step >= couple_start and (step % 2 == 0):
            n_col = min(768, pore_pool.shape[0])
            p_idx = torch.randint(0, pore_pool.shape[0], (n_col,), device=device)
            jitter = (torch.rand((n_col, 2), device=device) - 0.5) * (2.0 / pore_mask_grid.shape[0])
            p_xy = (pore_pool[p_idx] + jitter).detach().requires_grad_(True)
            p_t = (torch.rand((n_col, 1), device=device) * 0.9 + 0.05).requires_grad_(True)
            mu_c = model.mu_net.forward_dynamic(torch.cat([p_xy, p_t], dim=-1))
            dmu_dxy, dmu_dt = torch.autograd.grad(mu_c.sum(), (p_xy, p_t), create_graph=True, retain_graph=True)
            with torch.no_grad():
                v_det = model.vel_net(p_xy)
            adv_mu = ((dmu_dt.squeeze(-1) + (v_det * dmu_dxy).sum(dim=-1)) ** 2).mean()
            loss_mu = loss_mu + lam_adv_mu * adv_mu

        loss_mu.backward()
        opt_mu.step()
        sched_mu.step()

        # 2) Velocity INR v_phi(x, y) update via advection + divergence-free + no-slip PDEs
        if use_physics_flow and opt_vel is not None and pore_pool is not None and step >= vel_start:
            opt_vel.zero_grad()
            n_col = min(1536, pore_pool.shape[0])
            p_idx = torch.randint(0, pore_pool.shape[0], (n_col,), device=device)
            jitter = (torch.rand((n_col, 2), device=device) - 0.5) * (2.0 / pore_mask_grid.shape[0])
            p_xy = pore_pool[p_idx] + jitter
            p_t = torch.rand((n_col, 1), device=device) * 0.9 + 0.05

            w_xy = None
            if wall_pool is not None and wall_pool.shape[0] > 0:
                w_idx = torch.randint(0, wall_pool.shape[0], (min(512, wall_pool.shape[0]),), device=device)
                w_xy = wall_pool[w_idx]

            l_adv, l_div, l_bc = model.advection_and_divergence_loss(
                p_xy, p_t, wall_coords_xy=w_xy, detach_mu_grads=True
            )
            # Smoothness regularization on velocity field for clean Poiseuille recovery
            loss_vel = l_adv + lam_div * l_div + lam_bc * l_bc
            loss_vel.backward()
            opt_vel.step()
            if sched_vel is not None:
                sched_vel.step()

        if step % 30 == 0 or step == n_steps - 1:
            history.append(float(data_loss.item()))

    return model, history
