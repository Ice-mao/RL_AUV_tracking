"""Batched constant-velocity EKF over the target's planar position and velocity.

State x = (px, py, vx, vy) in the world frame; measurement z = (range, bearing) relative to the tracker,
with bearing measured from the tracker's heading. This mirrors the KF belief that drives UTracker's
reward (-log det Sigma) and the teacher observation.
"""

from __future__ import annotations

import torch

from utracker.geometry import wrap_to_pi


class BatchedEKF:
    def __init__(self, num_envs: int, dt: float, q: float, range_sd: float, bearing_sd: float, device):
        self.x = torch.zeros(num_envs, 4, device=device)
        self.P = torch.eye(4, device=device).repeat(num_envs, 1, 1)
        eye2 = torch.eye(2, device=device)
        zero2 = torch.zeros(2, 2, device=device)
        self.F = torch.cat([torch.cat([eye2, dt * eye2], 1), torch.cat([zero2, eye2], 1)], 0)
        self.Q = q * torch.cat(
            [torch.cat([dt**3 / 3 * eye2, dt**2 / 2 * eye2], 1), torch.cat([dt**2 / 2 * eye2, dt * eye2], 1)], 0
        )
        self.R = torch.diag(torch.tensor([range_sd**2, bearing_sd**2], device=device))
        self.eye4 = torch.eye(4, device=device)

    def reset(self, ids: torch.Tensor, pos: torch.Tensor, init_cov: float) -> None:
        self.x[ids] = 0.0
        self.x[ids, :2] = pos
        self.P[ids] = init_cov * self.eye4

    def predict(self) -> None:
        self.x = self.x @ self.F.T
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: torch.Tensor, agent_xy: torch.Tensor, agent_yaw: torch.Tensor, mask: torch.Tensor) -> None:
        """Masked EKF update; envs where mask is False keep their prior."""
        d = self.x[:, :2] - agent_xy
        r = torch.linalg.norm(d, dim=-1).clamp_min(1e-3)
        z_hat = torch.stack([r, wrap_to_pi(torch.atan2(d[:, 1], d[:, 0]) - agent_yaw)], -1)
        H = torch.zeros(self.x.shape[0], 2, 4, device=self.x.device)
        H[:, 0, 0], H[:, 0, 1] = d[:, 0] / r, d[:, 1] / r
        H[:, 1, 0], H[:, 1, 1] = -d[:, 1] / r**2, d[:, 0] / r**2
        innov = z - z_hat
        innov[:, 1] = wrap_to_pi(innov[:, 1])
        S = H @ self.P @ H.transpose(1, 2) + self.R
        K = self.P @ H.transpose(1, 2) @ torch.linalg.inv(S)
        x_new = self.x + (K @ innov[..., None]).squeeze(-1)
        IKH = self.eye4 - K @ H
        # Joseph form keeps P symmetric positive definite in float32.
        P_new = IKH @ self.P @ IKH.transpose(1, 2) + K @ self.R @ K.transpose(1, 2)
        m = mask[:, None]
        self.x = torch.where(m, x_new, self.x)
        self.P = torch.where(m[..., None], P_new, self.P)

    def logdet_pos(self) -> torch.Tensor:
        return torch.logdet(self.P[:, :2, :2])
