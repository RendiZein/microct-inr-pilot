"""Continuous-Time 2D+t Porous-Media Fluid-Invasion & Flow Phantom (Anti-Inverse-Crime).

Models a UGCT-inspired porous medium:
  - Static solid rock matrix with 3 parallel/curved pore channels of different widths (yielding
    distinct Poiseuille velocities, mimicking heterogeneous pore-scale flow in sintered glass / sandstone).
  - Exact analytical divergence-free velocity field v_gt(x, y) = (v_x(y), 0) inside each pore channel
    (parabolic Hagen-Poiseuille profile, zero on solid walls -> no-slip & div(v) = 0!).
  - Exact continuous-time fluid invasion front advected by v_gt(x, y):
      mu_fluid(x, y, t) = mu_brine * sigmoid((x_front(y, t) - x) / w) + advected tracer blobs
    giving BOTH an exact ground-truth transition time map t*(x, y) (for DYRECT comparison) AND
    an exact continuous velocity field v_gt(x, y) (for G072826N / CTracks flow-field evaluation).
  - Anti-inverse-crime projection simulator: evaluates ground-truth line integrals at 2x finer
    ray sampling directly from the analytical continuous function (NOT from the reconstruction grid!)
    plus realistic Poisson photon noise.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class PoreChannel:
    """Horizontal pore channel with parabolic Hagen-Poiseuille flow profile."""

    y_center: float
    half_width: float
    v_max: float  # peak velocity in normalized [-1, 1] space per unit time t in [0, 1]
    x_start: float


# 3 heterogeneous pore channels spanning [-0.82, 0.82] inside circular rock core (R = 0.88)
DEFAULT_CHANNELS = (
    PoreChannel(y_center=-0.42, half_width=0.14, v_max=1.35, x_start=-0.75),  # Fast wide pore
    PoreChannel(y_center=0.02, half_width=0.17, v_max=1.65, x_start=-0.80),   # Fastest central throat
    PoreChannel(y_center=0.45, half_width=0.11, v_max=0.95, x_start=-0.70),   # Slower narrow pore
)


class AnalyticalPorousFlowPhantom:
    """Analytical continuous 2D+t porous-media phantom with exact velocity & arrival-time fields."""

    def __init__(
        self,
        channels: tuple[PoreChannel, ...] = DEFAULT_CHANNELS,
        core_radius: float = 0.88,
        mu_rock: float = 0.85,
        mu_brine: float = 0.55,
        mu_tracer: float = 0.35,
        front_width: float = 0.045,
    ) -> None:
        self.channels = channels
        self.core_radius = core_radius
        self.mu_rock = mu_rock
        self.mu_brine = mu_brine
        self.mu_tracer = mu_tracer
        self.front_width = front_width

    def pore_mask_and_velocity(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pore_mask, vx, vy) evaluated analytically at arbitrary continuous coordinates (x, y)."""
        r2 = x * x + y * y
        in_core = r2 <= (self.core_radius ** 2)

        pore_mask = torch.zeros_like(x, dtype=torch.bool)
        vx = torch.zeros_like(x)
        vy = torch.zeros_like(x)

        for ch in self.channels:
            dy = (y - ch.y_center) / ch.half_width
            in_ch = in_core & (dy.abs() < 1.0)
            # Parabolic Poiseuille profile: v_x(y) = v_max * (1 - (dy)^2), v_y = 0 -> exact div(v) = 0!
            prof = ch.v_max * torch.clamp(1.0 - dy * dy, min=0.0)
            vx = torch.where(in_ch, prof, vx)
            pore_mask = pore_mask | in_ch

        return pore_mask, vx, vy

    def attenuation(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Evaluate exact continuous attenuation mu(x, y, t) at coordinates (x, y, t)."""
        r2 = x * x + y * y
        in_core = r2 <= (self.core_radius ** 2)

        pore_mask, vx, _ = self.pore_mask_and_velocity(x, y)
        solid_mask = in_core & (~pore_mask)

        mu = torch.where(solid_mask, torch.full_like(x, self.mu_rock), torch.zeros_like(x))

        # Inside each pore channel, fluid invades from x_start with exact local speed vx(y):
        #   mu_fluid(x, y, t) = f(x - vx(y) * t)  ==> satisfies exact PDE: d(mu)/dt + vx * d(mu)/dx = 0!
        for ch in self.channels:
            dy = (y - ch.y_center) / ch.half_width
            in_ch = in_core & (dy.abs() < 1.0)
            v_local = ch.v_max * torch.clamp(1.0 - dy * dy, min=0.0)
            x_adv = x - v_local * t

            # Smooth brine invasion front + periodic contrast modulation (advected concentration wave
            # so gradient d(mu)/dx is rich across space-time, enabling unambiguous flow identification!)
            front = torch.sigmoid((ch.x_start - x_adv) / self.front_width)
            # Soft localized high-contrast tracer pulses riding inside the brine behind the front
            pulse1 = torch.exp(-0.5 * ((x_adv - (ch.x_start - 0.22)) / 0.075) ** 2)
            pulse2 = torch.exp(-0.5 * ((x_adv - (ch.x_start - 0.55)) / 0.075) ** 2)
            fluid_val = self.mu_brine * front + self.mu_tracer * (pulse1 + pulse2) * torch.clamp(1.0 - dy * dy, min=0.0)
            mu = torch.where(in_ch, fluid_val, mu)

        return mu

    def transition_time_map(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact arrival time t*(x, y) in [0, 1] when the brine front crosses (x, y), plus valid mask."""
        r2 = x * x + y * y
        in_core = r2 <= (self.core_radius ** 2)
        t_star = torch.full_like(x, float("nan"))
        valid = torch.zeros_like(x, dtype=torch.bool)

        for ch in self.channels:
            dy = (y - ch.y_center) / ch.half_width
            in_ch = in_core & (dy.abs() < 0.85)  # exclude near-zero velocity boundary layer
            v_local = ch.v_max * torch.clamp(1.0 - dy * dy, min=1e-4)
            t_arr = (x - ch.x_start) / v_local
            is_valid = in_ch & (t_arr >= 0.05) & (t_arr <= 0.95)
            t_star = torch.where(is_valid, t_arr, t_star)
            valid = valid | is_valid

        return t_star, valid

    def sample_ground_truth_grid(
        self,
        grid_size: int = 96,
        n_frames: int = 9,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Evaluate ground truth volumes, velocity field, and transition map on an evaluation grid."""
        lin = torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        times = torch.linspace(0.0, 1.0, n_frames, dtype=torch.float32, device=device)

        frames = torch.stack([self.attenuation(xx, yy, torch.full_like(xx, float(tk))) for tk in times], dim=0)
        pore_mask, vx, vy = self.pore_mask_and_velocity(xx, yy)
        t_star, t_valid = self.transition_time_map(xx, yy)

        return {
            "xx": xx,
            "yy": yy,
            "times": times,
            "frames": frames,        # (T, H, W)
            "pore_mask": pore_mask,  # (H, W) bool
            "vx": vx,                # (H, W)
            "vy": vy,                # (H, W)
            "t_star": t_star,        # (H, W)
            "t_valid": t_valid,      # (H, W) bool
        }

    @torch.no_grad()
    def simulate_continuous_rotation_sinogram(
        self,
        n_rotations: int = 3,
        views_per_rotation: int = 60,
        n_det: int = 128,
        supersample_ray_steps: int = 256,
        photon_count_i0: float = 2.5e4,
        seed: int = 42,
        device: str | torch.device = "cuda",
    ) -> dict[str, torch.Tensor]:
        """Anti-inverse-crime continuous-rotation dynamic sinogram simulator.

        Evaluates exact analytical attenuation directly along 2x supersampled rays at each
        projection's unique continuous timestamp t_k in [0, 1], then injects realistic
        Poisson photon noise in transmission space before Beer-Lambert log transform.
        """
        dev = torch.device(device)
        n_total = n_rotations * views_per_rotation
        angles_rad = torch.linspace(0.0, n_rotations * 2.0 * np.pi, n_total, dtype=torch.float32, device=dev)
        times = torch.linspace(0.0, 1.0, n_total, dtype=torch.float32, device=dev)

        u = torch.linspace(-1.0, 1.0, n_det, dtype=torch.float32, device=dev)
        s = torch.linspace(-1.0, 1.0, supersample_ray_steps, dtype=torch.float32, device=dev)
        ds = float(2.0 / (supersample_ray_steps - 1))

        clean_rows = []
        for k in range(n_total):
            ct = torch.cos(angles_rad[k])
            st = torch.sin(angles_rad[k])
            uu = u.view(-1, 1)
            ss = s.view(1, -1)
            x = uu * ct - ss * st
            y = uu * st + ss * ct
            mask = ((x.abs() <= 1.0) & (y.abs() <= 1.0)).float()
            tk = torch.full_like(x, float(times[k]))
            mu_vals = self.attenuation(x, y, tk) * mask
            clean_rows.append(mu_vals.sum(dim=-1) * ds)

        sino_clean = torch.stack(clean_rows, dim=0)  # (V, D)

        # Realistic Poisson photon counting noise via Beer-Lambert transmission
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        expected_counts = torch.clamp(photon_count_i0 * torch.exp(-sino_clean), min=1.0)
        noisy_counts = torch.poisson(expected_counts, generator=gen)
        sino_noisy = -torch.log(torch.clamp(noisy_counts / photon_count_i0, min=1e-6))

        return {
            "angles_rad": angles_rad,
            "times": times,
            "sino_clean": sino_clean,
            "sino_noisy": sino_noisy,
            "n_rotations": n_rotations,
            "views_per_rotation": views_per_rotation,
        }
