"""Batched planar Fossen dynamics for BlueROV2-class vehicles.

State per vehicle: pose eta = (x, y, yaw) in the world frame and body velocity nu = (u, v, r).
Equation of motion (Fossen 2011, 3-DOF horizontal plane, diagonal inertia and damping):

    M nu_r_dot + C(nu_r) nu_r + D(nu_r) nu_r = tau,      nu_r = nu - R(yaw)^T v_current
"""

from __future__ import annotations

import torch

from utracker.cfg import DynamicsCfg
from utracker.geometry import to_body, wrap_to_pi


class PlanarFossen:
    def __init__(self, cfg: DynamicsCfg, device: torch.device | str):
        self.cfg = cfg
        self.m = torch.tensor(
            [cfg.mass + cfg.x_udot, cfg.mass + cfg.y_vdot, cfg.iz + cfg.n_rdot], device=device
        )
        self.d_lin = torch.tensor([cfg.x_u, cfg.y_v, cfg.n_r], device=device)
        self.d_quad = torch.tensor([cfg.x_uu, cfg.y_vv, cfg.n_rr], device=device)
        self.tau_max = torch.tensor(cfg.tau_max, device=device)
        self.kp = torch.tensor(cfg.vel_kp, device=device)

    def _coriolis_damping(self, nu_r: torch.Tensor) -> torch.Tensor:
        """C(nu_r) nu_r + D(nu_r) nu_r for (..., 3) relative body velocities."""
        u, v, r = nu_r.unbind(-1)
        m11, m22, _ = self.m.unbind(-1)
        coriolis = torch.stack([-m22 * v * r, m11 * u * r, (m22 - m11) * u * v], -1)
        damping = (self.d_lin + self.d_quad * nu_r.abs()) * nu_r
        return coriolis + damping

    def velocity_control(self, nu: torch.Tensor, nu_des: torch.Tensor, current_body: torch.Tensor) -> torch.Tensor:
        """Feedback-linearizing velocity tracker, saturated at the thruster force limits."""
        nu_r = nu - current_body
        tau = self.m * self.kp * (nu_des - nu) + self._coriolis_damping(nu_r)
        return torch.maximum(torch.minimum(tau, self.tau_max), -self.tau_max)

    def step(
        self, eta: torch.Tensor, nu: torch.Tensor, tau: torch.Tensor, current_world: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Semi-implicit Euler step. Shapes: eta/nu/tau (..., 3), current_world (..., 2)."""
        cur_body = torch.cat([to_body(current_world, eta[..., 2]), torch.zeros_like(eta[..., :1])], -1)
        nu_r = nu - cur_body
        nu = nu + dt * (tau - self._coriolis_damping(nu_r)) / self.m
        yaw = eta[..., 2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        xy_dot = torch.stack([c * nu[..., 0] - s * nu[..., 1], s * nu[..., 0] + c * nu[..., 1]], -1)
        xy = eta[..., :2] + dt * xy_dot
        yaw = wrap_to_pi(yaw + dt * nu[..., 2])
        return torch.cat([xy, yaw[..., None]], -1), nu

    def current_in_body(self, current_world: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        return torch.cat([to_body(current_world, yaw), torch.zeros_like(yaw[..., None])], -1)
