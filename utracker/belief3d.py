"""Batched constant-velocity EKF over the target's 3D position and velocity (world frame).

Measurement z = (range, azimuth, elevation) of the target in the tracker's body frame (FLU: azimuth positive to the
left, elevation positive up), the 3D counterpart of UTracker/MATO's range-bearing KF. The belief drives the teacher's
information reward (-log det Sigma_pos) and its observation.
"""

from __future__ import annotations

import torch


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class BatchedEKF3D:
    def __init__(self, num_envs: int, dt: float, q: float, device):
        self.dt, self.q = dt, q
        self.x = torch.zeros(num_envs, 6, device=device)
        self.P = torch.eye(6, device=device).repeat(num_envs, 1, 1)
        I3, Z3 = torch.eye(3, device=device), torch.zeros(3, 3, device=device)
        self.F = torch.cat([torch.cat([I3, dt * I3], 1), torch.cat([Z3, I3], 1)], 0)
        self.Q = q * torch.cat([torch.cat([dt**3 / 3 * I3, dt**2 / 2 * I3], 1), torch.cat([dt**2 / 2 * I3, dt * I3], 1)], 0)
        self.I6 = torch.eye(6, device=device)

    def reset(self, ids, pos: torch.Tensor, pos_sd: float | torch.Tensor, vel_sd: float = 0.5):
        self.x[ids] = 0
        self.x[ids, :3] = pos
        P = torch.zeros(len(ids), 6, 6, device=self.x.device)
        ps = torch.as_tensor(pos_sd, device=self.x.device, dtype=torch.float32).expand(len(ids))
        P[:, :3, :3] = torch.eye(3, device=self.x.device) * (ps**2)[:, None, None]
        P[:, 3:, 3:] = torch.eye(3, device=self.x.device) * vel_sd**2
        self.P[ids] = P

    def predict(self, steps: int = 1):
        for _ in range(steps):
            self.x = self.x @ self.F.T
            self.P = self.F @ self.P @ self.F.T + self.Q

    @staticmethod
    def measure(rel_body: torch.Tensor) -> torch.Tensor:
        r = torch.linalg.norm(rel_body, dim=-1).clamp_min(1e-3)
        az = torch.atan2(rel_body[:, 1], rel_body[:, 0])
        el = torch.asin((rel_body[:, 2] / r).clamp(-1, 1))
        return torch.stack([r, az, el], -1)

    def update(self, z: torch.Tensor, R_meas: torch.Tensor, agent_pos: torch.Tensor, agent_R: torch.Tensor, mask: torch.Tensor):
        """z (E, 3) measured (r, az, el); R_meas (E, 3, 3) its covariance; agent_R (E, 3, 3) body-to-world."""
        d_w = self.x[:, :3] - agent_pos
        Rt = agent_R.transpose(1, 2)
        d = (Rt @ d_w[..., None])[..., 0]
        x, y, zc = d.unbind(-1)
        rho2 = (x * x + y * y).clamp_min(1e-6)
        r2 = (rho2 + zc * zc).clamp_min(1e-6)
        r, rho = r2.sqrt(), rho2.sqrt()
        J = torch.zeros(d.shape[0], 3, 3, device=d.device)  # d(r, az, el) / d(body offset)
        J[:, 0] = d / r[:, None]
        J[:, 1, 0], J[:, 1, 1] = -y / rho2, x / rho2
        J[:, 2, 0], J[:, 2, 1], J[:, 2, 2] = -x * zc / (r2 * rho), -y * zc / (r2 * rho), rho / r2
        H = torch.zeros(d.shape[0], 3, 6, device=d.device)
        H[:, :, :3] = J @ Rt  # body offset = R^T (p - agent)
        innov = z - self.measure(d)
        innov[:, 1:] = wrap(innov[:, 1:])
        S = H @ self.P @ H.transpose(1, 2) + R_meas
        K = self.P @ H.transpose(1, 2) @ torch.linalg.inv(S)
        x_new = self.x + (K @ innov[..., None])[..., 0]
        IKH = self.I6 - K @ H
        P_new = IKH @ self.P @ IKH.transpose(1, 2) + K @ R_meas @ K.transpose(1, 2)
        self.x = torch.where(mask[:, None], x_new, self.x)
        self.P = torch.where(mask[:, None, None], P_new, self.P)

    def logdet_pos(self) -> torch.Tensor:
        return torch.logdet(self.P[:, :3, :3])
