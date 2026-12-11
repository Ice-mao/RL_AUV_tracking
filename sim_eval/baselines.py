"""Scripted reference controllers for the comparison with classical pipelines, evaluated under the student protocol by

    python sim_eval/eval_student.py --baseline follow --env_args <run dir>/student_args.json --level 4 \
        --num_envs 512 --steps 1500 --seed 1234 --out ...

Perception is the teacher's sensor-aligned front end, idealised: the EKF target belief fed by the synthetic sonar /
camera detectors (a detection model in place of an image tracker), odometry (DVL velocity, gyro yaw rate) and the exact
ranges of the 17 distance rays inside the sonar sector (5 azimuths within +-65 deg at -35 / 0 / +35 deg elevation, plus
straight up / down). Only the first 74 dims of the "policy" observation are read: no privileged target state, no map,
nothing outside the sensors' field of view.

Commands are the forward action mode's normalized [vx, vz, wz] (x action_scale -> 0.8 m/s, 0.5 m/s, 0.8 rad/s; reverse
at most reverse_max), the same interface and limits as the students.

  follow      servo on the belief (the passive tracking pipeline: tracker + visual servo): yaw rate on the bearing,
              surge on the horizontal range error to 1.75 m plus the target's surge velocity (gated by the bearing),
              heave on the height difference plus the target's heave velocity; no obstacle avoidance
  follow_apf  follow + an artificial potential field on the in-sector rays: every return closer than d0 pushes away
              (1 / d - 1 / d0); the push maps to surge / heave and, since the vehicle cannot strafe, its lateral part
              to the yaw rate, with a turn toward the freer side when the obstacle is dead ahead
  mppi        sampling-based receding-horizon planner (MPPI) on the belief: constant-velocity target, first-order
              vehicle model, obstacle points from the in-sector rays of the last steps (carried along by odometry),
              cost = tracking-zone keeping + obstacle clearance + command effort; samples around the last plan and
              around the follow law's command (nominal controller)
"""

from __future__ import annotations

import math

import torch

# layout of the base actor observation (utracker/tasks/track3d.py, Track3DEnv._get_observations)
REL, RNG, VEL, SD, SEEN_S, SEEN_C, SINCE = slice(0, 3), 3, slice(4, 7), slice(7, 10), 11, 12, 13
VB, WZ, RAYS0 = slice(14, 17), 17, 20
D_REF = 1.75  # [m] middle of the ideal range band (1.5-2.0 m)


class _Base:
    def __init__(self, env, k_psi=1.2, k_d=0.8, k_z=1.0):
        self.k_psi, self.k_d, self.k_z = k_psi, k_d, k_z  # follow law gains [1/s]
        cfg = env.cfg
        assert cfg.action_mode == "forward", "the baselines output the forward mode's [vx, vz, wz]"
        self.dev, self.E = env.device, env.num_envs
        self.scale = torch.tensor([cfg.action_scale[0], cfg.action_scale[2], cfg.action_scale[3]], device=self.dev)
        self.vx_min = -cfg.reverse_max
        keep = ~env.ray_blind  # the 17 rays the sensor-aligned actor sees
        self.ray_idx = RAYS0 + torch.nonzero(keep)[:, 0]
        self.ray_dir = env.rays[keep].to(self.dev)  # (17, 3) body frame
        self.ray_range = cfg.ray_range
        self.dt = env.step_dt

    def _belief(self, o):
        p = o[:, REL] * 5.0  # body frame target position (FLU)
        return p, o[:, VEL]

    def _rays(self, o):
        return o[:, self.ray_idx] * self.ray_range  # (E, 17) [m], max range = no return

    def _norm(self, vx, vz, wz):
        v = torch.stack([vx.clamp(self.vx_min, self.scale[0]), vz, wz], -1) / self.scale
        return v.clamp(-1.0, 1.0)

    def _follow(self, o):
        """Desired [vx, vz, wz] in physical units from the belief (P law + target velocity feed-forward)."""
        p, vt = self._belief(o)
        dh = p[:, :2].norm(dim=-1)
        brg = torch.atan2(p[:, 1], p[:, 0])
        wz = self.k_psi * brg + vt[:, 1] / dh.clamp_min(1.0)
        gate = torch.cos(brg).clamp_min(0.0) ** 2  # translate toward it only once it is roughly ahead
        vx = (self.k_d * (dh - D_REF) + vt[:, 0]) * gate
        vz = self.k_z * p[:, 2] + vt[:, 2]
        return vx, vz, wz

    def reset(self, done):  # stateless by default
        pass


class Follow(_Base):
    def __call__(self, obs):
        o = obs["policy"].float()
        return self._norm(*self._follow(o))


class FollowAPF(_Base):
    def __init__(self, env, d0=1.2, k_rep=0.5, k_turn=2.0, k_free=0.6, **gains):
        super().__init__(env, **gains)
        self.d0, self.k_rep, self.k_turn, self.k_free = d0, k_rep, k_turn, k_free
        az = torch.atan2(self.ray_dir[:, 1], self.ray_dir[:, 0])
        side = self.ray_dir[:, 2].abs() < 0.99
        self.left = (side & (az > 0.1)).float()
        self.right = (side & (az < -0.1)).float()

    def __call__(self, obs):
        o = obs["policy"].float()
        vx, vz, wz = self._follow(o)
        d = self._rays(o).clamp_min(0.05)
        w = self.k_rep * (1.0 / d - 1.0 / self.d0).clamp_min(0.0)  # (E, 17)
        rep = -(w[..., None] * self.ray_dir).sum(1)  # (E, 3) body frame push
        # dead ahead the lateral push cancels: turn toward the side with more clearance, in proportion to the push back
        free = (d * self.left).sum(-1) / self.left.sum() - (d * self.right).sum(-1) / self.right.sum()
        wz = wz + self.k_turn * rep[:, 1] + self.k_free * torch.tanh(free) * (-rep[:, 0]).clamp_min(0.0)
        return self._norm(vx + rep[:, 0], vz + rep[:, 2], wz)


class MPPI(_Base):
    def __init__(self, env, samples=128, horizon=15, mem_steps=15, lam=1.0, sigma=(0.35, 0.35, 0.45),
                 tau_v=0.4, tau_w=0.3, r_coll=0.5, w_obs=40.0, w_coll=400.0, w_rng=1.0, w_brg=1.5, w_z=8.0, w_out=3.0,
                 **gains):
        super().__init__(env, **gains)
        self.w_rng, self.w_brg, self.w_z, self.w_out = w_rng, w_brg, w_z, w_out
        self.K, self.T, self.M = samples, horizon, mem_steps
        self.lam, self.sigma = lam, torch.tensor(sigma, device=self.dev)
        self.tau_v, self.tau_w = tau_v, tau_w
        self.r_coll, self.w_obs, self.w_coll = r_coll, w_obs, w_coll
        n_r = self.ray_dir.shape[0]
        self.mem = torch.full((self.E, mem_steps * n_r, 3), 1e3, device=self.dev)  # far away = empty slot
        self.mean = torch.zeros(self.E, horizon, 3, device=self.dev)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(0)
        self.az_half, self.el_half = math.radians(env.cfg.zone.az_half), math.radians(env.cfg.zone.el_half)
        self.r_lo, self.r_hi = env.cfg.zone.range

    def reset(self, done):
        if done.any():
            self.mem[done] = 1e3
            self.mean[done] = 0.0

    def _update_memory(self, o):
        """Carry the stored points along by odometry (yaw-plane, one step), then append this step's returns."""
        v = o[:, VB]
        dpsi = o[:, WZ] * self.dt
        c, s = torch.cos(-dpsi)[:, None], torch.sin(-dpsi)[:, None]
        p = self.mem - v[:, None] * self.dt
        x, y = c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]
        p = torch.stack([x, y, p[..., 2]], -1)
        d = self._rays(o)
        hit = d < self.ray_range - 0.05
        new = torch.where(hit[..., None], d[..., None] * self.ray_dir, torch.full_like(self.ray_dir.expand(self.E, -1, -1), 1e3))
        n_r = new.shape[1]
        self.mem = torch.cat([new, p[:, :-n_r]], 1)

    def __call__(self, obs):
        o = obs["policy"].float()
        self._update_memory(o)
        E, K, T, dev = self.E, self.K, self.T, self.dev
        pg0, vt = self._belief(o)
        # two sampling centres: the warm start (last plan shifted by one step) and the follow law's command held over the
        # horizon (the nominal controller); each centre itself is kept among the samples
        mean = torch.cat([self.mean[:, 1:], self.mean[:, -1:]], 1)
        nominal = self._norm(*self._follow(o))[:, None].expand(E, T, 3)
        centre = torch.cat([mean[:, None].expand(E, K // 2, T, 3), nominal[:, None].expand(E, K - K // 2, T, 3)], 1)
        eps = torch.randn(E, K, T, 3, device=dev, generator=self.gen) * self.sigma
        eps[:, 0] = 0.0
        eps[:, K // 2] = 0.0
        u = (centre + eps).clamp(-1.0, 1.0)
        u[..., 0] = u[..., 0].clamp_min(self.vx_min / float(self.scale[0]))
        cmd = u * self.scale  # [vx, vz, wz] physical
        # rollout in the body frame at decision time (yaw-only)
        pos = torch.zeros(E, K, 3, device=dev)
        psi = torch.zeros(E, K, device=dev)
        vb = o[:, VB]
        vel = torch.stack([vb[:, 0], vb[:, 2], o[:, WZ]], -1)[:, None].expand(E, K, 3).clone()
        cost = torch.zeros(E, K, device=dev)
        av, aw = self.dt / self.tau_v, self.dt / self.tau_w
        mem = self.mem
        for t in range(T):
            vel[..., :2] += (cmd[:, :, t, :2] - vel[..., :2]) * av
            vel[..., 2] += (cmd[:, :, t, 2] - vel[..., 2]) * aw
            psi = psi + vel[..., 2] * self.dt
            pos = pos + torch.stack([vel[..., 0] * torch.cos(psi), vel[..., 0] * torch.sin(psi), vel[..., 1]], -1) * self.dt
            pg = pg0[:, None] + vt[:, None] * (t + 1) * self.dt
            d_w = pg - pos
            c, s = torch.cos(psi), torch.sin(psi)
            rx, ry, rz = c * d_w[..., 0] + s * d_w[..., 1], -s * d_w[..., 0] + c * d_w[..., 1], d_w[..., 2]
            dh = torch.sqrt(rx * rx + ry * ry + 1e-6)
            dist = torch.sqrt(dh * dh + rz * rz)
            brg = torch.atan2(ry, rx)
            el = torch.atan2(rz, dh)
            out = (brg.abs() > self.az_half) | (el.abs() > self.el_half) | (dist < self.r_lo) | (dist > self.r_hi)
            cost += self.w_rng * (dh - D_REF) ** 2 + self.w_brg * brg ** 2 + self.w_z * rz ** 2 + self.w_out * out.float()
            dmin = torch.cdist(pos, mem).amin(-1)  # (E, K) clearance to the remembered returns
            cost += self.w_obs * torch.exp(-(dmin - self.r_coll) / 0.25).clamp(max=20.0) / 20.0 + self.w_coll * (dmin < self.r_coll).float()
        du = torch.diff(torch.cat([mean[:, None, :1].expand(E, K, 1, 3), u], 2), dim=2)
        cost += 0.05 * u.pow(2).sum((-1, -2)) + 0.3 * du.pow(2).sum((-1, -2))
        w = torch.softmax(-(cost - cost.amin(1, keepdim=True)) / self.lam, 1)
        self.mean = (w[..., None, None] * u).sum(1)
        a = self.mean[:, 0].clone()
        return a


def make_baseline(spec: str, env):
    """spec = name[:key=value,...], e.g. "follow_apf" or "follow:k_z=2.0" (keyword arguments of the controller)."""
    name, _, kw = spec.partition(":")
    kwargs = {k: (int(v) if k in ("samples", "horizon", "mem_steps") else float(v))
              for k, v in (item.split("=") for item in kw.split(",") if item)}
    return {"follow": Follow, "follow_apf": FollowAPF, "mppi": MPPI}[name](env, **kwargs)
