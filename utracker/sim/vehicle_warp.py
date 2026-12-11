"""Fused Warp kernel for VehicleControl.tick (controller -> mixing -> T200 -> thruster lag -> plant), one launch per
physics tick for all vehicles. Same math as the torch reference in vehicle.py (tests/test_vehicle.py checks it); the
command latency / NE latch and the random draws stay in torch and are passed in."""

from __future__ import annotations

import torch
import warp as wp

from . import rov
from .vehicle import FOSSEN, G, T200_FMAX, T200_NEG, T200_POS

wp.config.quiet = True
wp.init()


@wp.func
def _t200(u: float, db: float) -> float:
    a = wp.abs(u)
    if a < db:
        return 0.0
    if u >= 0.0:
        return wp.max(29.54 * a * a + 26.10 * a - 2.44, 0.0)
    return wp.min(-21.94 * a * a - 21.50 * a + 2.0, 0.0)


@wp.kernel
def _tick(
    pose: wp.array2d(dtype=float), vel: wp.array2d(dtype=float),  # (n, 7), (n, 6) world
    vel_ne: wp.array2d(dtype=float), vz_cmd: wp.array(dtype=float), yaw_rate_cmd: wp.array(dtype=float),
    z_target: wp.array(dtype=float),
    i_xy: wp.array2d(dtype=float), i_z: wp.array(dtype=float), i_yaw: wp.array(dtype=float), i_rp: wp.array2d(dtype=float),
    thrust: wp.array2d(dtype=float),  # (n, 8) state
    B: wp.array2d(dtype=float),  # (6, 8)
    f_lin: wp.array2d(dtype=float), f_rot: wp.array2d(dtype=float),  # (8, 3) each
    angle_max: wp.array(dtype=float), ctrl_s: wp.array(dtype=float), deadband: wp.array(dtype=float),
    gain: wp.array2d(dtype=float), tau: wp.array(dtype=float),
    # plant
    fossen: int, mass_s: wp.array(dtype=float), payload: wp.array(dtype=float), inertia_s: wp.array(dtype=float),
    bw: wp.array(dtype=float), cob: wp.array2d(dtype=float), cg_off: wp.array2d(dtype=float), horiz_z: wp.array(dtype=float),
    added_s: wp.array2d(dtype=float), lin_s: wp.array2d(dtype=float), quad_s: wp.array2d(dtype=float),
    cur: wp.array2d(dtype=float), tether: wp.array2d(dtype=float),
    M_a: wp.array(dtype=float), D_l: wp.array(dtype=float), D_lf: wp.array(dtype=float), D_q: wp.array(dtype=float),
    M_rb: wp.array(dtype=float), physx_M: wp.array(dtype=float),
    # gains (cfg)
    gp: wp.array(dtype=float),  # [vel_xy_p, vel_xy_i, vel_xy_imax, pos_z_p, vel_z_p, vel_z_i, vel_z_imax, yaw_p, yaw_i,
                                #  yaw_imax, ang_p, rate_p, rate_i, rate_imax, nominal_mass, leash_z]
    dt: float,
    out_f: wp.array2d(dtype=float), out_t: wp.array2d(dtype=float),
):
    i = wp.tid()
    q = wp.quat(pose[i, 3], pose[i, 4], pose[i, 5], pose[i, 6])
    R = wp.quat_to_matrix(q)
    Rt = wp.transpose(R)
    roll = wp.atan2(R[2, 1], R[2, 2])
    pitch = wp.asin(wp.clamp(-R[2, 0], -1.0, 1.0))
    yaw = wp.atan2(R[1, 0], R[0, 0])
    v_w = wp.vec3(vel[i, 0], vel[i, 1], vel[i, 2])
    w_w = wp.vec3(vel[i, 3], vel[i, 4], vel[i, 5])
    w_b = Rt * w_w
    k = ctrl_s[i]
    # --- horizontal velocity PID -> lean equivalent -> forward / lateral
    ex = vel_ne[i, 0] - v_w[0]
    ey = vel_ne[i, 1] - v_w[1]
    ix = wp.clamp(i_xy[i, 0] + gp[1] * k * ex * dt, -gp[2], gp[2])
    iy = wp.clamp(i_xy[i, 1] + gp[1] * k * ey * dt, -gp[2], gp[2])
    i_xy[i, 0] = ix
    i_xy[i, 1] = iy
    ax = gp[0] * k * ex + ix
    ay = gp[0] * k * ey + iy
    a_lim = G * wp.tan(angle_max[i])
    an = wp.sqrt(ax * ax + ay * ay)
    s = wp.min(a_lim / wp.max(an, 1.0e-6), 1.0)
    ax = ax * s
    ay = ay * s
    cy = wp.cos(yaw)
    sy = wp.sin(yaw)
    forward = wp.atan((cy * ax + sy * ay) / G) / angle_max[i]
    lateral = wp.atan((-sy * ax + cy * ay) / G) / angle_max[i]
    # --- vertical
    z = pose[i, 2]
    zt = wp.clamp(z_target[i] + vz_cmd[i] * dt, z - gp[15], z + gp[15])
    z_target[i] = zt
    vzt = gp[3] * (zt - z) + vz_cmd[i]
    ez = vzt - v_w[2]
    izz = wp.clamp(i_z[i] + gp[5] * k * ez * dt, -gp[6], gp[6])
    i_z[i] = izz
    throttle = (gp[4] * k * ez + izz) * gp[14] / (4.0 * 51.4)
    # --- attitude
    er0 = -gp[10] * roll - w_b[0]
    er1 = -gp[10] * pitch - w_b[1]
    ir0 = wp.clamp(i_rp[i, 0] + gp[12] * k * er0 * dt, -gp[13], gp[13])
    ir1 = wp.clamp(i_rp[i, 1] + gp[12] * k * er1 * dt, -gp[13], gp[13])
    i_rp[i, 0] = ir0
    i_rp[i, 1] = ir1
    rr = wp.clamp(gp[11] * k * er0 + ir0, -1.0, 1.0)
    rpch = wp.clamp(gp[11] * k * er1 + ir1, -1.0, 1.0)
    eyw = yaw_rate_cmd[i] - w_b[2]
    iyw = wp.clamp(i_yaw[i] + gp[8] * k * eyw * dt, -gp[9], gp[9])
    i_yaw[i] = iyw
    yw = wp.clamp(gp[7] * k * eyw + iyw, -1.0, 1.0)
    thr = wp.clamp(throttle, -1.0, 1.0)
    fw = wp.clamp(forward, -1.0, 1.0)
    lt = wp.clamp(lateral, -1.0, 1.0)
    # --- mixing with attitude priority
    rpy_peak = float(1.0)
    for m in range(8):
        rpy_peak = wp.max(rpy_peak, wp.abs(rr * f_rot[m, 0] + rpch * f_rot[m, 1] + yw * f_rot[m, 2]))
    scale = float(1.0)
    for m in range(8):
        ro = (rr * f_rot[m, 0] + rpch * f_rot[m, 1] + yw * f_rot[m, 2]) / rpy_peak
        lo = thr * f_lin[m, 0] + fw * f_lin[m, 1] + lt * f_lin[m, 2]
        if wp.abs(lo) > 1.0e-6:
            scale = wp.min(scale, wp.max(1.0 - wp.abs(ro), 0.0) / wp.abs(lo))
    F = wp.vec3(0.0)
    T = wp.vec3(0.0)
    a_lag = 1.0 - wp.exp(-dt / tau[i])
    for m in range(8):
        ro = (rr * f_rot[m, 0] + rpch * f_rot[m, 1] + yw * f_rot[m, 2]) / rpy_peak
        lo = thr * f_lin[m, 0] + fw * f_lin[m, 1] + lt * f_lin[m, 2]
        u = wp.clamp(ro + lo * scale, -1.0, 1.0)
        target = _t200(u, deadband[i]) * gain[i, m]
        th = thrust[i, m] + (target - thrust[i, m]) * a_lag
        thrust[i, m] = th
        F += th * wp.vec3(B[0, m], B[1, m], B[2, m])
        T += th * wp.vec3(B[3, m], B[4, m], B[5, m])
    T += horiz_z[i] * wp.vec3(-F[1], F[0], 0.0)
    ez_b = Rt * wp.vec3(0.0, 0.0, 1.0)
    if fossen == 0:
        T += wp.cross(wp.vec3(0.0, 0.0, 0.05), ez_b * (11.5 * 9.8))
        for c in range(3):
            out_f[i, c] = F[c]
            out_t[i, c] = T[c]
        return
    m_tot = 13.5 * mass_s[i] + payload[i]
    W = m_tot * G
    Bf = W * bw[i]
    F += (Bf - W) * ez_b
    T += wp.cross(wp.vec3(cob[i, 0], cob[i, 1], cob[i, 2]), ez_b * Bf) + wp.cross(wp.vec3(cg_off[i, 0], cg_off[i, 1], cg_off[i, 2]), ez_b * (-W))
    c_w = wp.vec3(cur[i, 0], cur[i, 1], cur[i, 2])
    vr = Rt * (v_w - c_w)
    F += Rt * wp.vec3(tether[i, 0], tether[i, 1], tether[i, 2])
    nu = wp.vector(vr[0], vr[1], vr[2], w_b[0], w_b[1], w_b[2])
    ma = wp.vector(dtype=float, length=6)
    for j in range(6):
        ma[j] = M_a[j] * added_s[i, j]
    a1 = ma[0] * nu[0]
    a2 = ma[1] * nu[1]
    a3 = ma[2] * nu[2]
    b1 = ma[3] * nu[3]
    b2 = ma[4] * nu[4]
    b3 = ma[5] * nu[5]
    ca = wp.vector(a3 * nu[4] - a2 * nu[5], -a3 * nu[3] + a1 * nu[5], a2 * nu[3] - a1 * nu[4],
                   a3 * nu[1] - a2 * nu[2] + b3 * nu[4] - b2 * nu[5], -a3 * nu[0] + a1 * nu[2] - b3 * nu[3] + b1 * nu[5],
                   a2 * nu[0] - a1 * nu[1] + b2 * nu[3] - b1 * nu[4])
    tau_all = wp.vector(F[0], F[1], F[2], T[0], T[1], T[2])
    for j in range(6):
        dl = wp.max(D_l[j] * lin_s[i, j], D_lf[j])
        dq = D_q[j] * quad_s[i, j]
        td = -(dl + dq * wp.abs(nu[j])) * nu[j]
        mt = M_rb[j] * inertia_s[i]
        if j < 3:
            mt = M_rb[j] * m_tot / 13.5
        val = (tau_all[j] + td - ca[j]) * physx_M[j] / (mt + ma[j])
        if j < 3:
            out_f[i, j] = val
        else:
            out_t[i, j - 3] = val


GAIN_KEYS = ("vel_xy_p", "vel_xy_i", "vel_xy_imax", "pos_z_p", "vel_z_p", "vel_z_i", "vel_z_imax", "yaw_rate_p", "yaw_rate_i",
             "yaw_rate_imax", "ang_p", "rate_rp_p", "rate_rp_i", "rate_rp_imax", "nominal_mass", "leash_z")


def fused_tick(vc, pose: torch.Tensor, vel: torch.Tensor, dt: float):
    """Run the per-tick physics/controller part of VehicleControl ``vc`` in one Warp launch (after vc._receive and the
    current / tether updates done in torch). Returns body force, torque."""
    n = vc.n
    if not hasattr(vc, "_wp_gp"):
        vc._wp_gp = torch.tensor([getattr(vc.cfg, k) for k in GAIN_KEYS], dtype=torch.float32, device=vc.device)
        vc._wp_out_f = torch.zeros(n, 3, device=vc.device)
        vc._wp_out_t = torch.zeros(n, 3, device=vc.device)
        vc._wp_lin = vc.D_l.clone()
        vc._wp_dev = wp.device_from_torch(pose.device)
    f = lambda t: wp.from_torch(t.contiguous(), dtype=wp.float32)  # noqa: E731
    wp.launch(_tick, dim=n, device=vc._wp_dev, inputs=[
        f(pose), f(vel), wp.from_torch(vc.vel_ne, dtype=wp.float32), wp.from_torch(vc.vz_cmd), wp.from_torch(vc.yaw_rate_cmd),
        wp.from_torch(vc.z_target), wp.from_torch(vc.i_xy), wp.from_torch(vc.i_z), wp.from_torch(vc.i_yaw), wp.from_torch(vc.i_rp),
        wp.from_torch(vc.thrust), f(vc.B), f(vc.f_lin), f(vc.f_rot),
        wp.from_torch(vc.angle_max), wp.from_torch(vc.ctrl_s), wp.from_torch(vc.deadband), wp.from_torch(vc.gain), wp.from_torch(vc.tau),
        int(vc.cfg.plant == "fossen"), wp.from_torch(vc.mass_s), wp.from_torch(vc.payload), wp.from_torch(vc.inertia_s),
        wp.from_torch(vc.bw), wp.from_torch(vc.cob), wp.from_torch(vc.cg_off), wp.from_torch(vc.horiz_z), wp.from_torch(vc.added_s), wp.from_torch(vc.lin_s),
        wp.from_torch(vc.quad_s), wp.from_torch(vc.cur), wp.from_torch(vc.tether),
        f(vc.M_a), f(vc.D_l), f(vc.D_l_floor), f(vc.D_q), f(vc.M_rb), f(vc.physx_M),
        wp.from_torch(vc._wp_gp), float(dt), wp.from_torch(vc._wp_out_f), wp.from_torch(vc._wp_out_t)])
    return vc._wp_out_f, vc._wp_out_t


__all__ = ["fused_tick", "rov", "FOSSEN", "T200_FMAX", "T200_NEG", "T200_POS"]
