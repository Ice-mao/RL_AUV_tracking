"""Batched 2D geometry: ray casting against circles and the square world boundary."""

from __future__ import annotations

import math

import torch

INF = 1e6


def wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def rot2(yaw: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 2, 2) taking body-frame vectors to the world frame."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def to_body(vec_world: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vectors (E, ..., 2) into the body frame of heading yaw (E,)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    while c.dim() < vec_world.dim() - 1:
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
    x, y = vec_world[..., 0], vec_world[..., 1]
    return torch.stack([c * x + s * y, -s * x + c * y], -1)


def ray_circles(
    origin: torch.Tensor, dirs: torch.Tensor, circles: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """First intersection of rays with circles.

    Args:
        origin: (E, 2) ray origins.
        dirs: (E, R, 2) unit ray directions.
        circles: (E, N, 3) circles as (x, y, radius); radius <= 0 marks an inactive slot.

    Returns:
        dist: (E, R) distance to the first hit (INF when nothing is hit).
        idx: (E, R) index of the circle that was hit (undefined where dist is INF).
    """
    rel = origin[:, None, :] - circles[..., :2]  # (E, N, 2)
    r = circles[..., 2]
    b = torch.einsum("erd,end->ern", dirs, rel)  # (E, R, N)
    c = (rel * rel).sum(-1) - r * r  # (E, N)
    disc = b * b - c[:, None, :]
    sq = torch.sqrt(disc.clamp_min(0.0))
    t = -b - sq
    # Origin inside a circle counts as an immediate hit.
    t = torch.where(c[:, None, :] < 0, torch.zeros_like(t), t)
    valid = (disc >= 0) & (t >= 0) & (r[:, None, :] > 0)
    t = torch.where(valid, t, torch.full_like(t, INF))
    return t.min(-1)


def ray_box(origin: torch.Tensor, dirs: torch.Tensor, half_extent: float) -> torch.Tensor:
    """Distance from points inside the square [-h, h]^2 to its boundary along each ray. Returns (E, R)."""
    o = origin[:, None, :]
    safe = torch.where(dirs.abs() < 1e-9, torch.full_like(dirs, 1e-9), dirs)
    t = torch.where(safe > 0, (half_extent - o) / safe, (-half_extent - o) / safe)
    return t.min(-1).values.clamp_min(0.0)


def circle_clearance(points: torch.Tensor, circles: torch.Tensor) -> torch.Tensor:
    """Signed distance from points (E, 2) to the nearest active circle surface. Returns (E,)."""
    d = torch.linalg.norm(points[:, None, :] - circles[..., :2], dim=-1) - circles[..., 2]
    d = torch.where(circles[..., 2] > 0, d, torch.full_like(d, INF))
    return d.min(-1).values
