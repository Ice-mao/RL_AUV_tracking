"""BlueROV2 as simulated by HoloOcean 2.0 (control_scheme 0), batched in torch for Isaac Lab.

Plant (HoloOcean 2.0, engine/Source/Holodeck/Agents/Private/BlueROV2.cpp + HolodeckBuoyantAgent.cpp):
  rigid body, 11.5 kg, neutrally buoyant, centre of buoyancy 5 cm above the COM, no hydrodynamic model; the engine's
  per-step ether damping (linear 1.0 /s, angular 0.75 /s, same discrete law as PhysX linear/angular_damping);
  8 thrusters clamped to +-28.75 N at the real BlueROV2 Heavy positions (FLU body frame about the COM).
Controllers (RL_AUV_tracking/auv_control, copied in MATO): LQR and CmdVel PID, ported verbatim, including their
  allocation built on the HoveringAUV thruster geometry with (sqrt2, +-sqrt2, 0) directions; the realized wrench is
  diag(0.5, 0.5, 1, 0.985, 0.484, 0.395) x the commanded one, exactly as in HoloOcean.

Conventions follow HoloOcean's client: world x, y-left, z-up (same as Isaac Lab), body FLU. The controllers' State:
  vec = [p_w, v_w, rpy_deg (extrinsic xyz of R_FLU, (-180, 180]), omega_body_FLU], mat = R_FRD = R_FLU diag(1,-1,-1).
"""

from __future__ import annotations

import math

import numpy as np
import torch

MASS = 11.5
RHO = 997.0
G_PLANT = 9.8  # HoloOcean world gravity
G_CTRL = 9.81  # controllers' constant
COB = (0.0, 0.0, 0.05)
MAX_THRUST = 10 * MASS / 4  # 28.75 N
LINEAR_DAMPING = 1.0
ANGULAR_DAMPING = 0.75
# Principal inertia about the COM [kg m^2], measured in HoloOcean 2.0 (Chaos derives it from the collision hull) with
# 10-tick torque pulses on its BlueROV2; products of inertia < 0.1 % of these.
INERTIA = (0.2966, 0.2357, 0.4236)
IMU_OFFSET = (0.11, 0.0, 0.065)  # IMUSocket (PoseSensor / VelocitySensor) relative to the COM, body FLU [m]

_S = 2**-0.5
THRUSTER_POS = ((0.12, -0.2181, 0.0809), (0.12, 0.2181, 0.0809), (-0.12, 0.2181, 0.0809), (-0.12, -0.2181, 0.0809),
                (0.1562, -0.0988, 0.0), (0.1562, 0.0988, 0.0), (-0.1562, 0.0988, 0.0), (-0.1562, -0.0988, 0.0))
THRUSTER_DIR = ((0, 0, 1),) * 4 + ((_S, _S, 0), (_S, -_S, 0), (_S, _S, 0), (_S, -_S, 0))


def controller_allocation() -> np.ndarray:
    """Minv (8, 6) of auv_control's LQR/PID for robo_type='BlueROV2' (HoveringAUV positions, sqrt2 directions)."""
    p = np.array([[18.18, -22.14, -4], [18.18, 22.14, -4], [-31.43, 22.14, -4], [-31.43, -22.14, -4],
                  [7.39, -18.23, -0.21], [7.39, 18.23, -0.21], [-20.64, 18.23, -0.21], [-20.64, -18.23, -0.21]]) / 100
    com = (p[0] + p[2]) / 2
    com[2] = p[-1][2]
    p = p - com
    r2 = np.sqrt(2)
    d = np.array([[0, 0, 1]] * 4 + [[r2, r2, 0], [r2, -r2, 0], [r2, r2, 0], [r2, -r2, 0]], dtype=float)
    M = np.zeros((6, 8))
    for i in range(8):
        M[:3, i] = d[i]
        M[3:, i] = -np.cross(d[i], p[i])
    return M.T @ np.linalg.inv(M @ M.T)


def lqr_gain(l_p=50, l_v=0.01, l_r=(0.01, 0.01, 0.01), r_f=0.05, r_t=1.0) -> np.ndarray:
    """K (6, 12) of auv_control.control.lqr.LQR(robo_type='BlueROV2')."""
    from scipy.linalg import solve_continuous_are

    A = np.zeros((12, 12))
    A[0:3, 3:6] = np.eye(3)
    A[3:6, 3:6] = -np.eye(3)
    A[6:9, 9:12] = np.eye(3)
    A[9:12, 9:12] = -np.eye(3)
    B = np.zeros((12, 6))
    B[3:6, 0:3] = np.eye(3) / MASS
    B[9:12, 3:6] = np.eye(3)  # J = I
    Q = np.diag([l_p] * 3 + [l_v] * 3 + list(l_r) + [0.01] * 3)
    R = np.diag([r_f] * 3 + [r_t] * 3)
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.inv(R) @ B.T @ P


# gains used in the original projects
LQR_TEACHER_0831 = dict(l_p=200, l_v=0.01, l_r=(0.01, 0.01, 0.05), r_f=0.02, r_t=0.5)  # RL_AUV_tracking 08-31 agent
LQR_TARGET_3D = dict(l_p=10, l_v=0.01, l_r=(0.01, 0.01, 0.005), r_f=0.15, r_t=1.5)  # RL_AUV_tracking target
LQR_TARGET_2D = dict(l_p=50, l_v=0.01, l_r=(0.01, 0.01, 0.005), r_f=0.05, r_t=2.0)  # MATO target


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) xyzw -> (..., 3, 3) body-to-world."""
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def wrap180(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + 180.0, 360.0) - 180.0


class HoloState:
    """Batched auv_control State from the COM root state. HoloOcean's PoseSensor/VelocitySensor sit on the IMUSocket,
    so by default position and velocity are moved there (as the original controllers saw them)."""

    def __init__(self, pos_w, quat_w, lin_vel_w, ang_vel_w, imu_offset=IMU_OFFSET):
        self.R = quat_to_rot(quat_w)  # R_FLU
        R = self.R
        if imu_offset is not None:
            r = R @ torch.tensor(imu_offset, dtype=R.dtype, device=R.device)
            pos_w = pos_w + r
            lin_vel_w = lin_vel_w + torch.cross(ang_vel_w, r, dim=-1)
        rpy = torch.stack([torch.atan2(R[:, 2, 1], R[:, 2, 2]), torch.asin((-R[:, 2, 0]).clamp(-1, 1)),
                           torch.atan2(R[:, 1, 0], R[:, 0, 0])], -1)
        omega_b = (R.transpose(1, 2) @ ang_vel_w[..., None])[..., 0]
        self.vec = torch.cat([pos_w, lin_vel_w, torch.rad2deg(rpy), omega_b], -1)
        self.mat = R * torch.tensor([1.0, -1.0, -1.0], device=R.device)  # R_FRD (column flip)

    @property
    def body_velocity(self):  # State.body_velocity: R_FRD^T v_w
        return (self.mat.transpose(1, 2) @ self.vec[:, 3:6, None])[..., 0]

    @property
    def body_angular_velocity(self):  # State.body_angular_velocity: R_FRD^T omega_body (sic)
        return (self.mat.transpose(1, 2) @ self.vec[:, 9:12, None])[..., 0]


class BatchedLQR:
    """auv_control.control.lqr.LQR.u, batched. Desired state xd (E, 12) = [p, v, rpy_deg, omega]."""

    def __init__(self, device, **gains):
        self.K = torch.tensor(lqr_gain(**gains), dtype=torch.float32, device=device)
        self.Minv = torch.tensor(controller_allocation(), dtype=torch.float32, device=device)
        self.cob = torch.tensor(COB, device=device)

    def __call__(self, x: HoloState, xd: torch.Tensor) -> torch.Tensor:
        xd = xd.clone()
        xd[:, 6:9] = x.vec[:, 6:9] + wrap180(xd[:, 6:9] - x.vec[:, 6:9])
        u = -(x.vec - xd) @ self.K.T
        Rt = x.R.transpose(1, 2)  # (mat @ T_ned_to_nwu)^T = R_FLU^T
        f = (Rt @ u[:, :3, None])[..., 0]
        tau = u[:, 3:] + torch.cross(Rt[:, :, 2], self.cob.expand_as(f), dim=-1) * MASS * G_CTRL
        return torch.cat([f, tau], -1) @ self.Minv.T


class BatchedCmdVelPID:
    """auv_control.control.pid.PID (BlueROV2 gains) == MATO CmdVelPID, batched; cmd (E, 3) = [v_x, v_z, w_z]."""

    KP = (150.0, 100.0, 10.0)
    KI = (0.3, 0.3, 0.05)
    KD = (0.1, 0.1, 0.2)
    INT_LIM = (2.0, 2.0, 1.0)
    DT = 0.01

    def __init__(self, num_envs, device):
        self.Minv = torch.tensor(controller_allocation(), dtype=torch.float32, device=device)
        self.cob = torch.tensor(COB, device=device)
        self.kp, self.ki, self.kd, self.lim = (torch.tensor(v, device=device) for v in (self.KP, self.KI, self.KD, self.INT_LIM))
        self.err_sum = torch.zeros(num_envs, 3, device=device)
        self.last_err = torch.zeros(num_envs, 3, device=device)

    def reset(self, env_ids=None):
        self.err_sum[env_ids if env_ids is not None else slice(None)] = 0
        self.last_err[env_ids if env_ids is not None else slice(None)] = 0

    def __call__(self, x: HoloState, cmd: torch.Tensor) -> torch.Tensor:
        bv, bw = x.body_velocity, x.body_angular_velocity
        err = cmd - torch.stack([bv[:, 0], bv[:, 2], bw[:, 2]], -1)
        dead = torch.zeros_like(err, dtype=torch.bool)
        dead[:, 1:] = err[:, 1:].abs() < 0.005  # z and yaw-rate dead-bands (error and integrator zeroed)
        err = torch.where(dead, torch.zeros_like(err), err)
        self.err_sum = torch.where(dead, torch.zeros_like(err), self.err_sum)
        self.err_sum = torch.maximum(torch.minimum(self.err_sum + err * self.DT, self.lim), -self.lim)
        diff = (err - self.last_err) / self.DT
        self.last_err = err
        out = self.kp * err + self.ki * self.err_sum + self.kd * diff
        u = torch.zeros(err.shape[0], 6, device=err.device)
        u[:, 0] = out[:, 0]
        u[:, 2] = -out[:, 1]  # depth_target is never set in the original projects
        u[:, 5] = -out[:, 2]
        u[:, 3:] += torch.cross(x.mat.transpose(1, 2)[:, :, 2], self.cob.expand(err.shape[0], 3), dim=-1) * MASS * G_CTRL
        return u @ self.Minv.T


class ThrusterPlant:
    """Thruster commands (E, 8) -> body-frame force/torque about the COM, incl. buoyancy restoring torque.

    With the PhysX PGS solver the step is v <- (v + a dt)(1 - c dt), x <- x + v dt: the same recurrence as UE Chaos
    in HoloOcean (identified against HoloOcean 2.0 BlueROV2 recordings). TGS sub-steps the position update and cannot match exactly.
    """

    def __init__(self, device):
        P = torch.tensor(THRUSTER_POS, device=device)
        self.D = torch.tensor(THRUSTER_DIR, dtype=torch.float32, device=device)
        self.PxD = torch.cross(P, self.D, dim=-1)
        self.cob = torch.tensor(COB, device=device)

    def __call__(self, f: torch.Tensor, quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = f.clamp(-MAX_THRUST, MAX_THRUST)
        ez_b = quat_to_rot(quat_w)[:, 2, :]  # R^T e_z
        force = f @ self.D
        torque = f @ self.PxD + torch.cross(self.cob.expand_as(ez_b), MASS * G_PLANT * ez_b, dim=-1)
        return force, torque


class BatchedTrajectory:
    """local_planner.TrajectoryPlanner + TrajectoryBuffer: linear interpolation from the current (x, y, z, yaw) to
    a knot over N ticks; one point consumed per tick, the last point held afterwards."""

    def __init__(self, num_envs, num_steps, device):
        self.n = num_steps
        self.start = torch.zeros(num_envs, 4, device=device)
        self.delta = torch.zeros(num_envs, 4, device=device)
        self.idx = torch.full((num_envs,), num_steps, dtype=torch.long, device=device)

    def set_knot(self, current, knot, env_ids=None):
        ids = env_ids if env_ids is not None else slice(None)
        d = knot - current
        d[:, 3] = torch.remainder(d[:, 3] + math.pi, 2 * math.pi) - math.pi
        self.start[ids], self.delta[ids], self.idx[ids] = current, d, 0

    def plan(self) -> torch.Tensor:
        """All N points of the current segments, (E, N, 4) (point k is what ``next`` returns on tick k)."""
        t = (torch.arange(self.n, device=self.start.device).float() / max(1, self.n - 1))[None, :, None]
        p = self.start[:, None] + t * self.delta[:, None]
        p[..., 3] = torch.remainder(p[..., 3] + math.pi, 2 * math.pi) - math.pi
        return p

    def next(self):
        t = (self.idx.clamp(max=self.n - 1).float() / max(1, self.n - 1))[:, None]
        p = self.start + t * self.delta
        p[:, 3] = torch.remainder(p[:, 3] + math.pi, 2 * math.pi) - math.pi
        self.idx = self.idx + 1
        return p


def teacher_knot(x: HoloState, action: torch.Tensor, scale=(0.5, math.pi / 2, 0.3, math.pi / 20)) -> torch.Tensor:
    """RL_AUV_tracking base_3d.step: action [0,1]x[-1,1]^3 -> knot (x, y, z, yaw_rad) relative to the current pose."""
    r, th, dz, dpsi = (action[:, i] * scale[i] for i in range(4))
    yaw = torch.deg2rad(x.vec[:, 8])
    a = yaw + th
    return torch.stack([x.vec[:, 0] + r * torch.cos(a), x.vec[:, 1] + r * torch.sin(a), x.vec[:, 2] + dz, yaw + dpsi], -1)


def desired_from_waypoint(wp: torch.Tensor) -> torch.Tensor:
    """(x, y, z, yaw_rad) -> LQR desired state [x, y, z, 0, 0, 0, 0, 0, yaw_deg, 0, 0, 0]."""
    xd = torch.zeros(wp.shape[0], 12, device=wp.device)
    xd[:, :3] = wp[:, :3]
    xd[:, 8] = torch.rad2deg(wp[:, 3])
    return xd


class BatchedWaypoints:
    """Original target path following (agent.py AgentAuvTarget3D): advance to the next waypoint once within
    ``radius``; desired yaw = heading of the segment being flown. waypoints (E, K, 3); start (E, 3)."""

    def __init__(self, waypoints: torch.Tensor, start: torch.Tensor, radius: float = 0.5):
        self.wps, self.start, self.radius = waypoints, start, radius
        self.idx = torch.zeros(waypoints.shape[0], dtype=torch.long, device=waypoints.device)

    def reset(self, env_ids, waypoints, start):
        self.wps[env_ids], self.start[env_ids], self.idx[env_ids] = waypoints, start, 0

    def next(self, pos: torch.Tensor) -> torch.Tensor:
        ar = torch.arange(self.wps.shape[0], device=pos.device)
        cur = self.wps[ar, self.idx]
        adv = (torch.linalg.norm(pos - cur, dim=-1) < self.radius) & (self.idx < self.wps.shape[1] - 1)
        self.idx = self.idx + adv.long()
        cur = self.wps[ar, self.idx]
        prev = torch.where((self.idx > 0)[:, None], self.wps[ar, (self.idx - 1).clamp_min(0)], self.start)
        yaw = torch.atan2(cur[:, 1] - prev[:, 1], cur[:, 0] - prev[:, 0])
        return torch.cat([cur, yaw[:, None]], -1)

    @property
    def done(self) -> torch.Tensor:
        return self.idx >= self.wps.shape[1] - 1
