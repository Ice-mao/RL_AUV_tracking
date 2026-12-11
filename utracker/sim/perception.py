"""Privileged perception for the teacher: a synthetic target detector (what the sonar or the camera would see) and
distance-field ray features for obstacles. Both run on the GPU from the scene distance fields; the student later gets
the rendered sonar / camera images instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..belief3d import BatchedEKF3D


@dataclass
class DetectorCfg:
    # forward-looking sonar (Oculus M750d-like): wide, long, accurate in range, coarse in elevation
    sonar_range: tuple = (0.3, 10.0)
    sonar_hfov: float = 130.0
    sonar_vfov: float = 20.0
    sonar_sd: tuple = (0.05, 0.02, 0.10)  # range [m], azimuth [rad], elevation [rad] (elevation is ambiguous)
    sonar_p_detect: float = 0.9
    # camera: narrower, range limited by water visibility (randomized per env), good angles
    cam_range: tuple = (0.3, 6.0)
    cam_hfov: float = 90.0
    cam_vfov: float = 70.0
    cam_sd: tuple = (0.25, 0.01, 0.01)
    cam_p_detect: float = 0.95
    los_margin: float = 0.15  # line of sight blocked if the distance field drops below this along the ray
    los_samples: int = 32  # 16 left gaps wider than a 0.16 m pole at 10 m
    # burst dropouts (clutter / multipath / glare episodes), independent per sensor: per policy step, a sensor enters
    # a dropout with this probability, lasting dropout_duration seconds, during which it detects nothing (off by
    # default). The old shared 0.5-3 s blackout of both sensors left the teacher blind ~34% of the time at L4.
    dropout_p: float = 0.0
    dropout_duration: tuple = (0.2, 1.0)
    # diagnostic: a detection by the sonar alone carries no elevation (as its image): the measured elevation is the beam
    # centre, with the spread of a uniform distribution over the beam. Default: true elevation + sonar_sd[2] white noise,
    # which the EKF averages to a precise elevation the image does not hold
    sonar_el_blind: bool = False
    sonar_off: bool = False  # diagnostic: no sonar detections
    cam_off: bool = False  # diagnostic: no camera detections


class TargetDetector:
    def __init__(self, cfg: DetectorCfg, device):
        self.cfg, self.device = cfg, device

    def __call__(self, rel_body: torch.Tensor, los_clear: torch.Tensor, cam_range: torch.Tensor,
                 generator: torch.Generator | None = None, los_cam: torch.Tensor | None = None,
                 el_blind: torch.Tensor | None = None):
        """rel_body (E, 3) target offset in the tracker body frame; los_clear (E,) line of sight (sonar; the camera too
        unless ``los_cam`` is given); cam_range (E,) visibility.
        Returns (detected (E,), z (E, 3) noisy (r, az, el), R (E, 3, 3), sonar_seen (E,), cam_seen (E,))."""
        los_cam = los_clear if los_cam is None else los_cam
        c = self.cfg
        z_true = BatchedEKF3D.measure(rel_body)
        r, az, el = z_true.unbind(-1)
        u = lambda: torch.rand(r.shape, device=r.device, generator=generator)  # noqa: E731
        sonar = (r > c.sonar_range[0]) & (r < c.sonar_range[1]) & (az.abs() < math.radians(c.sonar_hfov) / 2) \
            & (el.abs() < math.radians(c.sonar_vfov) / 2) & los_clear & (u() < c.sonar_p_detect)
        cam = (r > c.cam_range[0]) & (r < torch.minimum(cam_range, torch.full_like(r, c.cam_range[1]))) \
            & (az.abs() < math.radians(c.cam_hfov) / 2) & (el.abs() < math.radians(c.cam_vfov) / 2) & los_cam \
            & (u() < c.cam_p_detect)
        if c.sonar_off:
            sonar = torch.zeros_like(sonar)
        if c.cam_off:
            cam = torch.zeros_like(cam)
        sd_s = torch.tensor(c.sonar_sd, device=r.device)
        sd_c = torch.tensor(c.cam_sd, device=r.device)
        # fuse when both see it: per-axis inverse-variance combination
        var_s, var_c = sd_s**2, sd_c**2
        var = torch.where((sonar & cam)[:, None], var_s * var_c / (var_s + var_c), torch.where(sonar[:, None], var_s, var_c).expand(-1, 3))
        z = z_true + var.sqrt() * torch.randn(z_true.shape, device=r.device, generator=generator)
        if c.sonar_el_blind or el_blind is not None:  # (el_blind (E,): the envs where it applies)
            only = sonar & ~cam & (torch.ones_like(sonar) if c.sonar_el_blind else el_blind)
            z[:, 2] = torch.where(only, torch.zeros_like(el), z[:, 2])
            var = var.clone()
            var[:, 2] = torch.where(only, torch.full_like(el, (math.radians(c.sonar_vfov) / 2) ** 2 / 3), var[:, 2])
        return sonar | cam, z, torch.diag_embed(var), sonar, cam


def line_of_sight(dist_fn, a: torch.Tensor, b: torch.Tensor, n: int, margin: float, skip: float = 0.45) -> torch.Tensor:
    """True where the segment a -> b (E, 3), excluding ``skip`` m at both ends (the vehicles themselves), stays at
    least ``margin`` away from scene surfaces."""
    d = b - a
    L = torch.linalg.norm(d, dim=-1, keepdim=True).clamp_min(1e-6)
    t = torch.linspace(0, 1, n, device=a.device)[None, :, None]
    start, span = (skip / L).clamp(max=0.5), (1 - 2 * (skip / L)).clamp_min(0)
    pts = a[:, None] + d[:, None] * (start[:, None] + span[:, None] * t)
    return (dist_fn(pts) > margin).all(-1)


def ray_directions(n_az: int = 16, elevations_deg=(-35.0, 0.0, 35.0), up_down: bool = True, device="cpu") -> torch.Tensor:
    az = torch.arange(n_az, device=device) * (2 * math.pi / n_az)
    dirs = [torch.stack([torch.cos(az) * math.cos(math.radians(e)), torch.sin(az) * math.cos(math.radians(e)),
                         torch.full_like(az, math.sin(math.radians(e)))], -1) for e in elevations_deg]
    if up_down:
        dirs.append(torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], device=device))
    return torch.cat(dirs, 0)  # (K, 3) body frame


def esdf_rays(dist_fn, origin: torch.Tensor, R: torch.Tensor, dirs_body: torch.Tensor, max_range: float = 5.0,
              iters: int = 10, eps: float = 0.05) -> torch.Tensor:
    """Sphere-traced hit distances (E, K) along body-frame rays (heading-only or full attitude via R (E, 3, 3)),
    capped at max_range."""
    dirs = torch.einsum("eij,kj->eki", R, dirs_body)  # (E, K, 3)
    t = torch.zeros(dirs.shape[:2], device=origin.device)
    for _ in range(iters):
        d = dist_fn(origin[:, None] + dirs * t[..., None])
        t = torch.where(d > eps, (t + d).clamp(max=max_range), t)
    return t
