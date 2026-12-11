"""BlueROV2 Heavy vehicle model for the tracking env: ArduSub GUIDED-mode velocity control, T200 thrusters and a 6-DOF
plant, batched over all vehicles (tracker + target) with per-vehicle domain randomization.

Sources: von Benzon et al. 2022 (= vB22), Wu 2018, Blue Robotics T200 data, ArduSub source (mode_guided.cpp,
GCS_MAVLink_Sub.cpp, AC_PosControl, AC_AttitudeControl_Sub, AP_Motors6DOF).

Command path, every 10 ms physics tick:
  policy command [vx, vy, vz, yaw_rate] (SET_POSITION_TARGET_LOCAL_NED, body frame, Sub-4.5 semantics)
  -> action latency (ring buffer; a command is "received" when it leaves the buffer)
  -> on receipt: body (vx, vy) rotated to world NE with the heading at that instant and HELD (the vehicle may turn
     before the next command); vz is a world-vertical climb rate; yaw_rate is the rate target
  -> ArduSub controllers: NE velocity PID -> acceleration -> equivalent lean angle (atan(a/g)) / ANGLE_MAX
     -> forward / lateral channels in the heading frame; climb rate -> integrated depth target -> position P ->
     velocity P/I -> throttle; yaw rate PID -> yaw channel; roll/pitch held level: angle P -> rate PID
  -> AP_Motors6DOF vectored_6dof-style mixing (+-1 factors from the Heavy thruster layout), attitude (rpy)
     priority when motors saturate -> linear PWM (1500 +- 400 us)
  -> T200 thrust from PWM (16 V datasheet fit, asymmetric, deadband) x voltage gain x per-thruster wear
  -> first-order thruster lag.
Plant: ``fossen`` (vB22 identified BlueROV2 Heavy model, Heavy thruster geometry: restoring forces with payload and
centre-of-buoyancy offsets, linear + quadratic damping on the velocity relative to the water current, added-mass
Coriolis, tether drag; added mass and the randomized true mass/inertia enter by scaling the wrench with
M_physx (M_true + M_A)^-1 per body axis, stable for Z_wdot > m) or ``holoocean`` (HoloOcean 2.0 BlueROV2:
HoloOcean geometry, buoyancy torque, PhysX engine damping).

Nominal ArduSub gains: the Sub defaults are P = 1.0 / I = 0.5 (NE velocity), yaw rate P = 0.18 / I = 0.018, with
unverified unit conventions and no real parameter file yet; nominal values here are *effective* gains that give
plausible GUIDED tracking on this plant, randomized over a range that contains the defaults. Replace with the
vehicle's .param values when available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import rov

G = 9.81
# vB22 BlueROV2 Heavy (body FLU, magnitudes)
FOSSEN = dict(
    mass=13.5, inertia=(0.26, 0.23, 0.37),
    added=(6.36, 7.12, 18.68, 0.189, 0.135, 0.222),  # X_udot, Y_vdot, Z_wdot, K_pdot, M_qdot, N_rdot
    lin_damp=(13.7, 0.0, 33.0, 0.0, 0.8, 0.0),  # X_u, Y_v, Z_w, K_p, M_q, N_r
    quad_damp=(141.0, 217.0, 190.0, 1.19, 0.47, 1.5),
    lin_damp_floor=(1.0, 2.0, 2.0, 0.05, 0.05, 0.05),
    bw_ratio=0.99, cob=(0.0, 0.0, 0.01),  # B/W (vB22: ~ -0.1 kgf net), CB 1 cm above CG
)
# Heavy thrusters from Blue Robotics' official CAD (BLUEROV2-R4 STEP assembly for the horizontal thruster axes,
# BROV2-HEAVY parts / Heavy mesh for the verticals): x about the verticals' mid-point, FLU. Horizontals at 42 deg (front) / 48 deg
# (rear); their height relative to the CG is unknown (0 to -8.5 cm across sources) -> per-vehicle DR (horiz_z), so the
# table puts them at z = 0 and the plant adds horiz_z x (-Fy, Fx, 0). (Wu 2018 / vB22 used (+-0.156, +-0.111, -0.085) at
# 45 deg, a ~10 % longer yaw arm.)
HEAVY_POS = ((0.135, -0.096, 0.0), (0.135, 0.096, 0.0), (-0.153, 0.098, 0.0), (-0.153, -0.098, 0.0),
             (0.120, -0.2177, 0.0), (0.120, 0.2177, 0.0), (-0.120, 0.2177, 0.0), (-0.120, -0.2177, 0.0))
HEAVY_DIR = ((0.7431, 0.6691, 0), (0.7431, -0.6691, 0), (0.6691, 0.7431, 0), (0.6691, -0.7431, 0),
             (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1))
# T200 @ 16 V (Blue Robotics performance data, quadratic fits in u = (PWM - 1500) / 400)
T200_POS = (29.54, 26.10, -2.44)
T200_NEG = (-21.94, 21.50, 2.0)
T200_FMAX = 51.4


@dataclass
class VehicleCfg:
    plant: str = "fossen"  # "fossen" | "holoocean"
    # --- domain randomization (research report section 4.2) ---
    mass_scale: tuple = (0.85, 1.10)
    payload_kg: tuple = (0.0, 2.0)
    payload_offset: float = 0.1  # [m] payload position offset (x, y, z each) -> CG shift
    inertia_scale: tuple = (0.7, 1.3)
    bw_ratio: tuple = (0.97, 1.05)
    cob_z: tuple = (0.008, 0.05)
    cob_xy: float = 0.005
    horiz_z: tuple = (-0.085, 0.0)  # [m] horizontal thrusters' height relative to the CG (unmeasured)
    added_scale: tuple = (0.5, 1.5)  # per axis
    lin_damp_scale: tuple = (0.5, 1.5)  # per axis
    quad_damp_scale: tuple = (0.6, 1.4)  # per axis
    thrust_gain: tuple = (0.75, 1.10)  # battery voltage
    thruster_wear: tuple = (0.85, 1.0)  # per thruster
    thruster_fail_p: float = 0.02
    thruster_fail_scale: tuple = (0.3, 0.7)
    thrust_tau: tuple = (0.02, 0.08)  # [s]
    deadband: tuple = (0.05, 0.10)  # +-20..40 us of the 400 us half range
    latency_ticks: tuple = (2, 10)  # action latency, 10 ms ticks
    current_speed: tuple = (0.0, 0.1)  # [m/s] mean current (env overrides per scene: pools ~0.1, open water 0.5)
    current_vz: float = 0.05
    current_tau: tuple = (30.0, 120.0)  # [s] Gauss-Markov correlation time
    current_sd: float = 0.05  # [m/s] fluctuation around the mean
    tether_force: tuple = (0.0, 20.0)  # [N]
    tether_tau: float = 5.0  # [s]
    # --- ArduSub-like controller, nominal effective gains (see module doc) x ctrl_gain_scale ---
    angle_max_deg: tuple = (10.0, 30.0)
    vel_xy_p: float = 3.0  # [1/s]
    vel_xy_i: float = 3.0  # [1/s^2]
    vel_xy_imax: float = 6.0  # [m/s^2]
    pos_z_p: float = 3.0  # [1/s] (Sub default)
    vel_z_p: float = 6.0
    vel_z_i: float = 4.0
    vel_z_imax: float = 6.0
    yaw_rate_p: float = 0.6  # normalized channel per rad/s
    yaw_rate_i: float = 0.6
    yaw_rate_imax: float = 0.3
    ang_p: float = 6.0  # Sub default (angle -> rate)
    rate_rp_p: float = 0.4
    rate_rp_i: float = 0.3
    rate_rp_imax: float = 0.444  # Sub default
    ctrl_gain_scale: tuple = (0.6, 1.6)
    nominal_mass: float = 13.5
    leash_z: float = 0.5  # [m] depth-target leash


def thruster_layout(plant: str, device):
    pos, dirs = (rov.THRUSTER_POS, rov.THRUSTER_DIR) if plant == "holoocean" else (HEAVY_POS, HEAVY_DIR)
    P = torch.tensor(pos, dtype=torch.float32, device=device)
    D = torch.tensor(dirs, dtype=torch.float32, device=device)
    return torch.cat([D.T, torch.cross(P, D, dim=-1).T], 0)  # (6, 8) body wrench per newton of thrust


def mixing_factors(B: torch.Tensor):
    """AP_Motors6DOF vectored_6dof-style +-1 factors from the layout: (8, 3) linear [throttle(z), forward(x), lateral(y)]
    and (8, 3) rotational [roll, pitch, yaw]. As in ArduSub, roll / pitch / throttle go to the vertical motors and
    yaw / forward / lateral to the horizontal ones (the horizontals' incidental roll/pitch moment, from sitting below
    the CG, is left to the attitude loop)."""
    vertical = B[2].abs() > 0.5  # (8,)
    f = torch.sign(torch.where(B.abs() > 1e-3 * B.abs().amax(1, keepdim=True), B, torch.zeros_like(B))).T  # (8, 6)
    v = vertical[:, None].float()
    lin = torch.stack([f[:, 2] * v[:, 0], f[:, 0] * (1 - v[:, 0]), f[:, 1] * (1 - v[:, 0])], -1)
    rot = torch.stack([f[:, 3] * v[:, 0], f[:, 4] * v[:, 0], f[:, 5] * (1 - v[:, 0])], -1)
    return lin, rot


def t200(u: torch.Tensor, deadband: torch.Tensor) -> torch.Tensor:
    """PWM fraction u in [-1, 1] -> thrust [N] (16 V fit), zero inside +-deadband."""
    a = u.abs()
    fp = T200_POS[0] * a * a + T200_POS[1] * a + T200_POS[2]
    fn = T200_NEG[0] * a * a + T200_NEG[1] * (-a) + T200_NEG[2]  # the reverse fit is in signed u
    f = torch.where(u >= 0, fp.clamp_min(0), fn.clamp_max(0))
    return torch.where(a < deadband, torch.zeros_like(f), f)


class VehicleControl:
    def __init__(self, n: int, device, cfg: VehicleCfg, generator: torch.Generator | None = None):
        self.n, self.device, self.cfg, self.g = n, device, cfg, generator
        self.B = thruster_layout(cfg.plant, device)
        self.f_lin, self.f_rot = mixing_factors(self.B)
        f = lambda *s: torch.zeros(n, *s, device=device)  # noqa: E731
        # randomized parameters
        self.mass_s, self.payload, self.inertia_s, self.bw = f(), f(), f(), f()
        self.cg_off, self.cob = f(3), f(3)
        self.horiz_z = f()
        self.added_s, self.lin_s, self.quad_s = f(6), f(6), f(6)
        self.gain, self.tau, self.deadband = f(8), f(), f()
        self.angle_max, self.ctrl_s = f(), f()
        self.latency = torch.zeros(n, dtype=torch.long, device=device)
        self.cur_mean, self.cur, self.cur_tau = f(3), f(3), f()
        self.tether_mag, self.tether = f(), f(3)
        # state
        self.L = int(cfg.latency_ticks[1]) + 1
        self.buf = f(self.L, 5)  # [vx, vy, vz, yaw_rate, sequence]
        self.head = 0
        self.seq = f()
        self.last_seq = f()
        self._pending = None
        self.vel_ne, self.vz_cmd, self.yaw_rate_cmd, self.z_target = f(2), f(), f(), f()
        self.i_xy, self.i_z, self.i_yaw, self.i_rp = f(2), f(), f(), f(2)
        self.thrust = f(8)
        fz = FOSSEN
        self.M_rb = torch.tensor([fz["mass"]] * 3 + list(fz["inertia"]), device=device)
        self.M_a = torch.tensor(fz["added"], device=device)
        self.D_l = torch.tensor(fz["lin_damp"], device=device)
        self.D_l_floor = torch.tensor(fz["lin_damp_floor"], device=device)
        self.D_q = torch.tensor(fz["quad_damp"], device=device)
        # what PhysX integrates with (spawn_rov): HoloOcean's mass and inertia
        self.physx_M = torch.tensor([rov.MASS] * 3 + list(rov.INERTIA), device=device)
        self.use_warp = False
        if torch.device(device).type == "cuda":
            try:
                from . import vehicle_warp  # noqa: F401

                self.use_warp = True
            except ImportError:
                pass
        self.reset(torch.arange(n, device=device))

    def _u(self, ids, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(len(ids), *shape, device=self.device, generator=self.g)

    def reset(self, ids: torch.Tensor, current_speed: torch.Tensor | None = None, z_now: torch.Tensor | None = None):
        """Resample the vehicle parameters for ``ids``; ``current_speed`` (len(ids),) overrides the mean current
        magnitude (scene dependent); ``z_now`` initializes the depth target."""
        c, k = self.cfg, len(ids)
        if k == 0:
            return
        self.mass_s[ids] = self._u(ids, *c.mass_scale)
        self.payload[ids] = self._u(ids, *c.payload_kg)
        self.cg_off[ids] = self._u(ids, -c.payload_offset, c.payload_offset, 3) * (self.payload[ids] / (FOSSEN["mass"] * self.mass_s[ids]))[:, None]
        self.inertia_s[ids] = self._u(ids, *c.inertia_scale)
        self.bw[ids] = self._u(ids, *c.bw_ratio)
        self.cob[ids] = torch.cat([self._u(ids, -c.cob_xy, c.cob_xy, 2), self._u(ids, *c.cob_z)[:, None]], -1)
        self.horiz_z[ids] = self._u(ids, *c.horiz_z) if self.cfg.plant == "fossen" else 0.0
        self.added_s[ids] = self._u(ids, *c.added_scale, 6)
        self.lin_s[ids] = self._u(ids, *c.lin_damp_scale, 6)
        self.quad_s[ids] = self._u(ids, *c.quad_damp_scale, 6)
        wear = self._u(ids, *c.thruster_wear, 8)
        fail = torch.rand(k, 8, device=self.device, generator=self.g) < c.thruster_fail_p
        wear = torch.where(fail, wear * self._u(ids, *c.thruster_fail_scale, 8), wear)
        self.gain[ids] = self._u(ids, *c.thrust_gain)[:, None] * wear
        self.tau[ids] = self._u(ids, *c.thrust_tau)
        self.deadband[ids] = self._u(ids, *c.deadband)
        self.angle_max[ids] = torch.deg2rad(self._u(ids, *c.angle_max_deg))
        self.ctrl_s[ids] = self._u(ids, *c.ctrl_gain_scale)
        self.latency[ids] = torch.randint(int(c.latency_ticks[0]), int(c.latency_ticks[1]) + 1, (k,), device=self.device, generator=self.g)
        sp = current_speed if current_speed is not None else self._u(ids, *c.current_speed)
        ang = self._u(ids, -math.pi, math.pi)
        self.cur_mean[ids] = torch.stack([sp * torch.cos(ang), sp * torch.sin(ang), self._u(ids, -c.current_vz, c.current_vz)], -1)
        self.cur[ids] = self.cur_mean[ids]
        self.cur_tau[ids] = self._u(ids, *c.current_tau)
        self.tether_mag[ids] = self._u(ids, *c.tether_force)
        self.tether[ids] = 0
        for t in (self.buf, self.vel_ne, self.vz_cmd, self.yaw_rate_cmd, self.i_xy, self.i_z, self.i_yaw, self.i_rp, self.thrust):
            t[ids] = 0
        self.seq[ids] = 0
        self.last_seq[ids] = 0
        self.z_target[ids] = z_now if z_now is not None else 0.0

    # --------------------------------------------------------------------------------------------- per tick
    def _receive(self, yaw):
        self.head = (self.head + 1) % self.L
        if self._pending is not None:
            self.seq = self.seq + 1
            self.buf[:, self.head] = torch.cat([self._pending, self.seq[:, None]], -1)
        else:
            self.buf[:, self.head] = self.buf[:, (self.head - 1) % self.L]
        self._pending = None
        out = self.buf[torch.arange(self.n, device=self.device), (self.head - self.latency) % self.L]
        new = out[:, 4] != self.last_seq
        self.last_seq = torch.where(new, out[:, 4], self.last_seq)
        c, s = torch.cos(yaw), torch.sin(yaw)
        ne = torch.stack([c * out[:, 0] - s * out[:, 1], s * out[:, 0] + c * out[:, 1]], -1)  # rotate_body_frame_to_NE
        self.vel_ne = torch.where(new[:, None], ne, self.vel_ne)
        self.vz_cmd = torch.where(new, out[:, 2], self.vz_cmd)
        self.yaw_rate_cmd = torch.where(new, out[:, 3], self.yaw_rate_cmd)

    def controller(self, v_w, w_b, rpy, z, dt):
        c = self.cfg
        k = self.ctrl_s
        # horizontal: NE velocity PID -> acceleration -> lean-angle equivalent -> forward / lateral
        e = self.vel_ne - v_w[:, :2]
        self.i_xy = (self.i_xy + c.vel_xy_i * k[:, None] * e * dt).clamp(-c.vel_xy_imax, c.vel_xy_imax)
        a = c.vel_xy_p * k[:, None] * e + self.i_xy
        a_lim = G * torch.tan(self.angle_max)
        a = a * (a_lim / torch.linalg.norm(a, dim=-1).clamp_min(1e-6)).clamp(max=1.0)[:, None]
        cy, sy = torch.cos(rpy[:, 2]), torch.sin(rpy[:, 2])
        a_fwd, a_lat = cy * a[:, 0] + sy * a[:, 1], -sy * a[:, 0] + cy * a[:, 1]
        forward = torch.atan(a_fwd / G) / self.angle_max
        lateral = torch.atan(a_lat / G) / self.angle_max
        # vertical: climb rate -> depth target (leashed) -> position P -> velocity P/I -> throttle
        self.z_target = torch.minimum(torch.maximum(self.z_target + self.vz_cmd * dt, z - c.leash_z), z + c.leash_z)
        vz_t = c.pos_z_p * (self.z_target - z) + self.vz_cmd
        ez = vz_t - v_w[:, 2]
        self.i_z = (self.i_z + c.vel_z_i * k * ez * dt).clamp(-c.vel_z_imax, c.vel_z_imax)
        az = c.vel_z_p * k * ez + self.i_z
        throttle = az * c.nominal_mass / (4 * T200_FMAX)  # bidirectional [-1, 1]
        # attitude: roll / pitch level, yaw rate
        rate_t = -c.ang_p * rpy[:, :2]
        er = rate_t - w_b[:, :2]
        self.i_rp = (self.i_rp + c.rate_rp_i * k[:, None] * er * dt).clamp(-c.rate_rp_imax, c.rate_rp_imax)
        rp = c.rate_rp_p * k[:, None] * er + self.i_rp
        ey = self.yaw_rate_cmd - w_b[:, 2]
        self.i_yaw = (self.i_yaw + c.yaw_rate_i * k * ey * dt).clamp(-c.yaw_rate_imax, c.yaw_rate_imax)
        yaw = c.yaw_rate_p * k * ey + self.i_yaw
        lin = torch.stack([throttle, forward, lateral], -1).clamp(-1, 1)
        rot = torch.cat([rp, yaw[:, None]], -1).clamp(-1, 1)
        return lin, rot

    def mix(self, lin, rot):
        """vectored_6dof-style mixing with attitude priority -> motor outputs in [-1, 1]."""
        rpy_out = rot @ self.f_rot.T  # (n, 8)
        rpy_out = rpy_out / rpy_out.abs().amax(-1, keepdim=True).clamp_min(1.0)
        lin_out = lin @ self.f_lin.T
        head = (1 - rpy_out.abs()).clamp_min(0)
        # common linear scale so that no motor exceeds the headroom left by the attitude demand
        ratio = torch.where(lin_out.abs() > 1e-6, head / lin_out.abs().clamp_min(1e-6), torch.full_like(lin_out, 1e6))
        scale = ratio.amin(-1, keepdim=True).clamp(max=1.0)
        return (rpy_out + lin_out * scale).clamp(-1, 1)

    def plant(self, thrust, R, v_w, w_w, dt):
        Rt = R.transpose(1, 2)
        F = thrust @ self.B[:3].T
        T = thrust @ self.B[3:].T
        # horizontal thrusters at height horiz_z: only they make Fx, Fy -> extra moment horiz_z x (-Fy, Fx, 0)
        T = T + self.horiz_z[:, None] * torch.stack([-F[:, 1], F[:, 0], torch.zeros_like(F[:, 0])], -1)
        ez_b = Rt[:, :, 2]  # world up in body
        if self.cfg.plant == "holoocean":
            T = T + torch.cross(torch.tensor(rov.COB, device=self.device).expand_as(ez_b), rov.MASS * rov.G_PLANT * ez_b, dim=-1)
            return F, T
        self._disturbances(v_w, dt)
        m = FOSSEN["mass"] * self.mass_s + self.payload
        W = m * G
        Bf = W * self.bw
        F = F + (Bf - W)[:, None] * ez_b
        T = T + torch.cross(self.cob, Bf[:, None] * ez_b, dim=-1) + torch.cross(self.cg_off, -W[:, None] * ez_b, dim=-1)
        nu = torch.cat([(Rt @ (v_w - self.cur)[..., None])[..., 0], (Rt @ w_w[..., None])[..., 0]], -1)
        Dl = torch.maximum(self.D_l * self.lin_s, self.D_l_floor)
        Dq = self.D_q * self.quad_s
        tau_d = -(Dl + Dq * nu.abs()) * nu
        Ma = self.M_a * self.added_s
        u, v, w, p, q, r = nu.unbind(-1)
        a1, a2, a3, b1, b2, b3 = Ma[:, 0] * u, Ma[:, 1] * v, Ma[:, 2] * w, Ma[:, 3] * p, Ma[:, 4] * q, Ma[:, 5] * r
        ca = torch.stack([a3 * q - a2 * r, -a3 * p + a1 * r, a2 * p - a1 * q,
                          a3 * v - a2 * w + b3 * q - b2 * r, -a3 * u + a1 * w - b3 * p + b1 * r,
                          a2 * u - a1 * v + b2 * p - b1 * q], -1)
        F = F + (Rt @ self.tether[..., None])[..., 0]
        tau = torch.cat([F, T], -1) + tau_d - ca
        M_true = self.M_rb * torch.cat([(m / FOSSEN["mass"])[:, None].expand(-1, 3), self.inertia_s[:, None].expand(-1, 3)], -1)
        tau = tau * (self.physx_M / (M_true + Ma))
        return tau[:, :3], tau[:, 3:]

    def _disturbances(self, v_w, dt):
        """Slowly varying current (Gauss-Markov around the mean) and tether drag (low-pass random force along the
        relative flow, up to tether_mag)."""
        a = (dt / self.cur_tau)[:, None]
        noise = torch.randn(self.n, 3, device=self.device, generator=self.g) * self.cfg.current_sd * torch.sqrt(2 * a)
        if getattr(self, "pair_halves", False):  # rows i and i + n/2 are two vehicles in the same water
            h = self.n // 2
            noise = torch.cat([noise[:h], noise[:h]])
        self.cur = self.cur + a * (self.cur_mean - self.cur) + noise
        rel_w = v_w - self.cur
        dirn = -rel_w / torch.linalg.norm(rel_w, dim=-1, keepdim=True).clamp_min(0.05)
        tgt = dirn * self.tether_mag[:, None] * torch.rand(self.n, 1, device=self.device, generator=self.g)
        self.tether = self.tether + (dt / self.cfg.tether_tau) * (tgt - self.tether)

    def tick(self, pose: torch.Tensor, vel: torch.Tensor, cmd: torch.Tensor | None, dt: float, fused: bool | None = None):
        """pose (n, 7) world [p, q xyzw], vel (n, 6) world [v, w]; cmd: the new policy command issued this tick (n, 4)
        or None. Returns body-frame force, torque (n, 3) each for PhysX."""
        if cmd is not None:
            self._pending = cmd
        if self.use_warp if fused is None else fused:
            from .vehicle_warp import fused_tick

            q = pose[:, 3:7]
            yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
            self._receive(yaw)
            if self.cfg.plant == "fossen":
                self._disturbances(vel[:, :3], dt)
            return fused_tick(self, pose, vel, dt)
        R = rov.quat_to_rot(pose[:, 3:7])
        rpy = torch.stack([torch.atan2(R[:, 2, 1], R[:, 2, 2]), torch.asin((-R[:, 2, 0]).clamp(-1, 1)),
                           torch.atan2(R[:, 1, 0], R[:, 0, 0])], -1)
        self._receive(rpy[:, 2])
        w_b = (R.transpose(1, 2) @ vel[:, 3:, None])[..., 0]
        lin, rot = self.controller(vel[:, :3], w_b, rpy, pose[:, 2], dt)
        u = self.mix(lin, rot)
        target = t200(u, self.deadband[:, None]) * self.gain
        self.thrust = self.thrust + (target - self.thrust) * (1 - torch.exp(-dt / self.tau))[:, None]
        return self.plant(self.thrust, R, vel[:, :3], vel[:, 3:], dt)

    @staticmethod
    def apply(body, F: torch.Tensor, T: torch.Tensor):
        import warp as wp

        body.root_view.apply_forces_and_torques_at_position(
            force_data=wp.from_torch(F.contiguous().reshape(-1), dtype=wp.float32),
            torque_data=wp.from_torch(T.contiguous().reshape(-1), dtype=wp.float32),
            position_data=None, indices=body._ALL_INDICES, is_global=False)

    def current_body(self, R: torch.Tensor, sl: slice) -> torch.Tensor:
        return (R.transpose(1, 2) @ self.cur[sl, :, None])[..., 0]

    def privileged(self, sl: slice) -> torch.Tensor:
        return torch.stack([self.mass_s[sl] + self.payload[sl] / FOSSEN["mass"], self.bw[sl], self.added_s[sl].mean(-1),
                            self.quad_s[sl].mean(-1), self.gain[sl].mean(-1), self.latency[sl].float() / self.L], -1)
