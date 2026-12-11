"""Fused per-tick LQR + plant for batched BlueROV2s (one Warp launch per vehicle group per physics tick).

Same math as rov.HoloState -> rov.BatchedLQR -> rov.ThrusterPlant (tests/test_rov.py checks the equivalence): the
root pose/velocity are moved to the IMUSocket, the State vector [p, v, rpy_deg, omega_body] is formed, the LQR acts
on the desired waypoint (x, y, z, yaw_rad), the original controller allocation gives thruster commands, which are
clamped and mapped through the real BlueROV2 geometry, plus the buoyancy restoring torque.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from . import rov

wp.config.quiet = True
wp.init()


@wp.func
def _wrap180(a: float) -> float:
    return a - 360.0 * wp.floor((a + 180.0) / 360.0)


@wp.kernel
def _lqr_plant_kernel(
    pose: wp.array2d(dtype=float),  # (E, 7) root link pose, world [x y z qx qy qz qw]
    vel: wp.array2d(dtype=float),  # (E, 6) root COM velocity, world [v, omega]
    origin: wp.array2d(dtype=float),  # (E, 3)
    target: wp.array2d(dtype=float),  # (E, 4) desired x, y, z, yaw [rad] (mode 0)
    mode: int,  # 0: target given; 1: follow waypoints (rov.BatchedWaypoints semantics) from this tick's State position
    wps: wp.array3d(dtype=float),  # (E, Kw, 3)
    wp_idx: wp.array(dtype=wp.int32),  # (E,) in/out
    wp_start: wp.array2d(dtype=float),  # (E, 3)
    radius: float,
    K: wp.array2d(dtype=float),  # (6, 12)
    Minv: wp.array2d(dtype=float),  # (8, 6)
    D: wp.array2d(dtype=float),  # (8, 3) thruster directions (plant)
    PxD: wp.array2d(dtype=float),  # (8, 3) thruster moments (plant)
    imu: wp.vec3,
    cob: wp.vec3,
    mg_ctrl: float,
    mg_plant: float,
    max_thrust: float,
    force: wp.array2d(dtype=float),  # (E, 3) body
    torque: wp.array2d(dtype=float),  # (E, 3) body
    thrust: wp.array2d(dtype=float),  # (E, 8)
):
    e = wp.tid()
    q = wp.quat(pose[e, 3], pose[e, 4], pose[e, 5], pose[e, 6])
    R = wp.quat_to_matrix(q)
    Rt = wp.transpose(R)
    w_w = wp.vec3(vel[e, 3], vel[e, 4], vel[e, 5])
    r = R * imu
    p = wp.vec3(pose[e, 0] - origin[e, 0], pose[e, 1] - origin[e, 1], pose[e, 2] - origin[e, 2]) + r
    v = wp.vec3(vel[e, 0], vel[e, 1], vel[e, 2]) + wp.cross(w_w, r)
    deg = 180.0 / wp.pi
    rpy = wp.vec3(wp.atan2(R[2, 1], R[2, 2]), wp.asin(wp.clamp(-R[2, 0], -1.0, 1.0)), wp.atan2(R[1, 0], R[0, 0])) * deg
    w_b = Rt * w_w
    tx = float(0.0)
    ty = float(0.0)
    tz = float(0.0)
    tyaw = float(0.0)
    if mode == 0:
        tx = target[e, 0]
        ty = target[e, 1]
        tz = target[e, 2]
        tyaw = target[e, 3]
    else:
        nk = wps.shape[1]
        k = wp_idx[e]
        cur = wp.vec3(wps[e, k, 0], wps[e, k, 1], wps[e, k, 2])
        if wp.length(p - cur) < radius and k < nk - 1:
            k = k + 1
            wp_idx[e] = k
        cur = wp.vec3(wps[e, k, 0], wps[e, k, 1], wps[e, k, 2])
        prev = wp.vec3(wp_start[e, 0], wp_start[e, 1], wp_start[e, 2])
        if k > 0:
            prev = wp.vec3(wps[e, k - 1, 0], wps[e, k - 1, 1], wps[e, k - 1, 2])
        tx = cur[0]
        ty = cur[1]
        tz = cur[2]
        tyaw = wp.atan2(cur[1] - prev[1], cur[0] - prev[0])
    # error e = x - x_d with x_d = [target_xyz, 0, 0, 0, 0, 0, yaw_deg, 0, 0, 0], desired angles wrapped near x
    err = wp.vector(dtype=float, length=12)
    err[0] = p[0] - tx
    err[1] = p[1] - ty
    err[2] = p[2] - tz
    err[3] = v[0]
    err[4] = v[1]
    err[5] = v[2]
    err[6] = -_wrap180(0.0 - rpy[0])
    err[7] = -_wrap180(0.0 - rpy[1])
    err[8] = -_wrap180(tyaw * deg - rpy[2])
    err[9] = w_b[0]
    err[10] = w_b[1]
    err[11] = w_b[2]
    u = wp.vector(dtype=float, length=6)
    for i in range(6):
        acc = float(0.0)
        for j in range(12):
            acc -= K[i, j] * err[j]
        u[i] = acc
    f = Rt * wp.vec3(u[0], u[1], u[2])
    ez_b = Rt * wp.vec3(0.0, 0.0, 1.0)
    tau = wp.vec3(u[3], u[4], u[5]) + wp.cross(ez_b, cob) * mg_ctrl
    F = wp.vec3(0.0)
    T = wp.cross(cob, ez_b * mg_plant)
    for i in range(8):
        c = Minv[i, 0] * f[0] + Minv[i, 1] * f[1] + Minv[i, 2] * f[2] + Minv[i, 3] * tau[0] + Minv[i, 4] * tau[1] + Minv[i, 5] * tau[2]
        thrust[e, i] = c
        c = wp.clamp(c, -max_thrust, max_thrust)
        F += c * wp.vec3(D[i, 0], D[i, 1], D[i, 2])
        T += c * wp.vec3(PxD[i, 0], PxD[i, 1], PxD[i, 2])
    for k in range(3):
        force[e, k] = F[k]
        torque[e, k] = T[k]


class FusedLQRPlant:
    """(pose (E, 7), vel (E, 6), origins (E, 3), target (E, 4)) -> body force (E, 3), torque (E, 3), thrust (E, 8).

    With ``set_waypoints`` the target is instead taken from per-env waypoint lists (advance radius, segment-heading
    yaw), evaluated inside the kernel on this tick's State position."""

    def __init__(self, num_envs: int, device, **gains):
        self.device = device
        f32 = dict(dtype=torch.float32, device=device)
        self.K = torch.tensor(rov.lqr_gain(**gains), **f32)
        self.Minv = torch.tensor(rov.controller_allocation(), **f32)
        P = np.array(rov.THRUSTER_POS)
        Dn = np.array(rov.THRUSTER_DIR, dtype=np.float64)
        self.D = torch.tensor(Dn, **f32)
        self.PxD = torch.tensor(np.cross(P, Dn), **f32)
        self.force = torch.zeros(num_envs, 3, **f32)
        self.torque = torch.zeros(num_envs, 3, **f32)
        self.thrust = torch.zeros(num_envs, 8, **f32)
        self.wps = torch.zeros(num_envs, 1, 3, **f32)
        self.wp_idx = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self.wp_start = torch.zeros(num_envs, 3, **f32)
        self.radius = 0.5
        self.mode = 0
        self._w = {k: wp.from_torch(getattr(self, k), dtype=wp.float32) for k in ("K", "Minv", "D", "PxD", "force", "torque", "thrust")}
        self._w_wps = self._wp_arrays()
        self._dummy_target = torch.zeros(num_envs, 4, **f32)
        d = torch.device(device)
        if d.type == "cuda" and d.index is None:
            d = torch.device("cuda", torch.cuda.current_device())
        self._dev = wp.device_from_torch(d)

    def _wp_arrays(self):
        return (wp.from_torch(self.wps, dtype=wp.float32), wp.from_torch(self.wp_idx, dtype=wp.int32),
                wp.from_torch(self.wp_start, dtype=wp.float32))

    def set_waypoints(self, waypoints: torch.Tensor, start: torch.Tensor, radius: float = 0.5, env_ids=None):
        """waypoints (E, K, 3) (all envs share K), start (E, 3); switches to waypoint-following mode."""
        if env_ids is None or self.wps.shape[1] != waypoints.shape[1]:
            self.wps = waypoints.float().contiguous().clone()
            self.wp_start = start.float().contiguous().clone()
            self.wp_idx.zero_()
        else:
            self.wps[env_ids], self.wp_start[env_ids], self.wp_idx[env_ids] = waypoints, start, 0
        self.radius, self.mode = radius, 1
        self._w_wps = self._wp_arrays()

    def __call__(self, pose, vel, origins, target=None):
        w = self._w
        target = self._dummy_target if target is None else target
        wp.launch(_lqr_plant_kernel, dim=pose.shape[0], device=self._dev, inputs=[
            wp.from_torch(pose.float().contiguous(), dtype=wp.float32), wp.from_torch(vel.float().contiguous(), dtype=wp.float32),
            wp.from_torch(origins.float().contiguous(), dtype=wp.float32), wp.from_torch(target.float().contiguous(), dtype=wp.float32),
            int(self.mode), *self._w_wps, float(self.radius),
            w["K"], w["Minv"], w["D"], w["PxD"], wp.vec3(*rov.IMU_OFFSET), wp.vec3(*rov.COB),
            float(rov.MASS * rov.G_CTRL), float(rov.MASS * rov.G_PLANT), float(rov.MAX_THRUST),
            w["force"], w["torque"], w["thrust"]])
        return self.force, self.torque, self.thrust
