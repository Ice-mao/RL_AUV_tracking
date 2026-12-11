"""Batched stochastic "pilot" for the tracked BlueROV2: mimics a person teleoperating it (the real experiments use a
human-driven target), producing body-frame velocity commands [vx, vy, vz, wz] for the same inner loop the tracker uses.

Behaviour = a semi-Markov chain of manoeuvres, each held for a random duration, with stick-like smoothing:
  HOVER (hold still), CRUISE (forward, slight heading drift), TURN (yaw with little forward speed), STRAFE (sideways),
  DEPTH (climb / dive), MIXED (random combination), GOTO (fly to a random free point: yaw towards it, then forward),
  WEAVE (fly close around a nearby obstacle that reaches the swimming depth: alongside it at ``weave_clearance``, then
  behind it, so that a chaser following 1.5-2 m behind has the obstacle between itself and the target and must fly
  around it; needs attach_obstacles).
Per-env style parameters (max speeds, manoeuvre durations, smoothing time constant) are randomized at reset.
A safety layer plays the pilot's reflexes: if the distance field along the direction of motion gets small, the pilot
arcs around the obstacle (the free heading with the smallest deviation, at reduced speed) and only turns on the spot
when boxed in; depth is kept between floor and surface margins; the target never leaves the scene's water volume.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

HOVER, CRUISE, TURN, STRAFE, DEPTH, MIXED, GOTO, ESCAPE, WEAVE = range(9)
N_MODES = 9


@dataclass
class PilotCfg:
    vx_max: tuple = (0.2, 0.8)  # per-env max forward speed range [m/s]
    vy_max: tuple = (0.1, 0.4)
    vz_max: tuple = (0.1, 0.35)
    wz_max: tuple = (0.2, 0.7)  # [rad/s]
    duration: tuple = (1.0, 7.0)  # manoeuvre duration range [s]
    tau: tuple = (0.15, 0.8)  # stick smoothing time constant range [s]
    # transition weights over the manoeuvres (HOVER, CRUISE, TURN, STRAFE, DEPTH, MIXED, GOTO, ESCAPE); ESCAPE = turn
    # away from the tracker and run at full speed (a pilot testing the tracker), off by default
    weights: tuple = (0.06, 0.36, 0.12, 0.08, 0.10, 0.13, 0.15, 0.0, 0.0)
    escape_duration: tuple = (2.0, 5.0)
    lookahead: float = 1.5  # [s] of motion checked against the distance field
    clearance: float = 0.8  # [m] distance at which the safety reflex kicks in
    # the chaser (tracker) counts as an obstacle for the reflexes too (a sphere of chaser_radius): a piloted ROV or a
    # diver does not ram the vehicle following it
    avoid_chaser: bool = False
    chaser_radius: float = 0.5
    z_margin: float = 0.5  # [m] from floor / surface
    goto_radius: float = 0.6
    weave_range: tuple = (1.0, 8.0)  # [m] obstacles considered for WEAVE (horizontal distance from the target)
    weave_time: float = 25.0  # [s] give up a WEAVE after this long


class TargetPilot:
    def __init__(self, num_envs: int, device, cfg: PilotCfg | None = None, generator: torch.Generator | None = None):
        self.cfg = cfg or PilotCfg()
        self.E, self.device, self.g = num_envs, device, generator
        z = lambda *s: torch.zeros(num_envs, *s, device=device)  # noqa: E731
        self.mode = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.timer, self.cmd, self.out, self.goal = z(), z(4), z(4), z(3)
        self.lim, self.tau = z(4), z()
        self.w = torch.tensor(self.cfg.weights, device=device).repeat(num_envs, 1)  # per-env manoeuvre weights
        # per-env limit ranges (curriculum); default from the cfg
        rng = lambda r: torch.tensor(r, device=device, dtype=torch.float32).repeat(num_envs, 1)  # noqa: E731
        self.rng_vx, self.rng_vy, self.rng_vz, self.rng_wz = rng(self.cfg.vx_max), rng(self.cfg.vy_max), rng(self.cfg.vz_max), rng(self.cfg.wz_max)
        self.clearance = torch.full((num_envs,), float(self.cfg.clearance), device=device)  # per-env obstacle reflex distance
        self._offs = torch.tensor([0.52, -0.52, 1.05, -1.05, 1.57, -1.57, 2.18, -2.18, 3.14159], device=device)  # steer-around headings
        self.field = None
        self.home, self.home_frac, self.home_radius = z(3), z(), 5.0  # GOTO goals near the episode's clutter
        self.wp = z(2, 3)  # WEAVE waypoints: alongside, behind
        self.wp_stage = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.weave_clear = torch.full((num_envs,), 1.0, device=device)

    def set_home(self, ids, home, frac):
        """GOTO goals within home_radius of ``home`` (n, 3) with probability ``frac`` (n,): the target keeps returning
        to the obstacle clutter around the start instead of roaming the whole scene."""
        self.home[ids], self.home_frac[ids] = home, frac

    def attach_obstacles(self, field):
        """The env's ObstacleField (pos / rot / half / active per env, local frame), for WEAVE."""
        self.field = field

    def set_difficulty(self, ids, vx_max, vy_max, vz_max, wz_max, weights, clearance=None, weave_clearance=None):
        """Per-env limit ranges (len(ids), 2), manoeuvre weights (len(ids), N_MODES) and obstacle-reflex distance
        (len(ids),: smaller = the target passes closer to obstacles, more occlusions), applied at the next reset."""
        self.rng_vx[ids], self.rng_vy[ids], self.rng_vz[ids], self.rng_wz[ids] = vx_max, vy_max, vz_max, wz_max
        self.w[ids] = weights
        if clearance is not None:
            self.clearance[ids] = clearance
        if weave_clearance is not None:
            self.weave_clear[ids] = weave_clearance

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.g)

    def reset(self, env_ids: torch.Tensor, bounds_lo: torch.Tensor, bounds_hi: torch.Tensor):
        """bounds (E, 3) for ALL envs (indexed by env_ids inside): water volume of each env's scene, local frame."""
        n = len(env_ids)
        c = self.cfg
        u = lambda r: r[:, 0] + (r[:, 1] - r[:, 0]) * torch.rand(n, device=self.device, generator=self.g)  # noqa: E731
        self.lim[env_ids] = torch.stack([u(self.rng_vx[env_ids]), u(self.rng_vy[env_ids]), u(self.rng_vz[env_ids]), u(self.rng_wz[env_ids])], -1)
        self.tau[env_ids] = self._u(n, *c.tau)
        self.cmd[env_ids] = 0
        self.out[env_ids] = 0
        self.timer[env_ids] = 0
        self._new_manoeuvre(env_ids, bounds_lo, bounds_hi)

    def _weave_plan(self, ids, pos, lo, hi):
        """WEAVE waypoints for envs ``ids`` at target positions ``pos`` (n, 3); returns (ok (n,), waypoints (n, 2, 3)).
        Picks an active obstacle 1-8 m away (closer ones more likely) that reaches above the floor margin, then a point
        beside it (random side) and a point behind it, both at the obstacle's clearance radius + weave_clearance."""
        f, c = self.field, self.cfg
        n, dev = len(ids), self.device
        P, A = f.pos[ids], f.active[ids]  # (n, K, 3), (n, K)
        v_half = (f.rot[ids].abs() @ f.half[None, :, :, None])[..., 0][..., 2]  # vertical half extent (n, K)
        r = f.half[:, :2].norm(dim=-1)[None].expand(n, -1) * 0.9  # horizontal radius (upper-ish bound)
        d = (P[..., :2] - pos[:, None, :2]).norm(dim=-1)
        reach = P[..., 2] + v_half > lo[ids][:, None, 2] + c.z_margin + 0.2
        cand = A & reach & (d - r > c.weave_range[0]) & (d < c.weave_range[1])
        w = torch.where(cand, 1.0 / d.clamp_min(0.5), torch.zeros_like(d))
        ok = cand.any(-1)
        k = torch.multinomial(w + (~ok)[:, None].float(), 1, generator=self.g)[:, 0]
        ar = torch.arange(n, device=dev)
        o, rk = P[ar, k], r[ar, k]
        u = o[:, :2] - pos[:, :2]
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        side = torch.where(torch.rand(n, device=dev, generator=self.g) < 0.5, -1.0, 1.0)
        nrm = torch.stack([-u[:, 1], u[:, 0]], -1) * side[:, None]
        gap = (rk + self.weave_clear[ids])[:, None]
        z = torch.minimum(torch.maximum(o[:, 2], lo[ids][:, 2] + c.z_margin + 0.1), hi[ids][:, 2] - c.z_margin)
        w1 = torch.cat([o[:, :2] + nrm * gap, z[:, None]], -1)
        w2 = torch.cat([o[:, :2] + u * gap * 1.05, z[:, None]], -1)  # straight behind it: the arc wraps around
        wp = torch.stack([w1, w2], 1)
        inside = ((wp >= lo[ids][:, None] + c.z_margin) & (wp <= hi[ids][:, None] - c.z_margin)).all(-1).all(-1)
        return ok & inside, wp

    def _new_manoeuvre(self, ids, lo, hi, pos=None):
        n = len(ids)
        if n == 0:
            return
        c = self.cfg
        m = torch.multinomial(self.w[ids], 1, generator=self.g)[:, 0]
        if self.field is not None and pos is not None and (m == WEAVE).any():
            ok, wp = self._weave_plan(ids, pos[ids], lo, hi)
            self.wp[ids] = torch.where(ok[:, None, None], wp, self.wp[ids])
            self.wp_stage[ids] = 0
            m = torch.where((m == WEAVE) & ~ok, torch.full_like(m, GOTO), m)  # no suitable obstacle: plain GOTO
        else:
            m = torch.where(m == WEAVE, torch.full_like(m, CRUISE), m)
        self.mode[ids] = m
        self.timer[ids] = self._u(n, *c.duration)
        lim = self.lim[ids]
        r = lambda: 2 * torch.rand(n, device=self.device, generator=self.g) - 1  # noqa: E731
        sgn = lambda: torch.where(torch.rand(n, device=self.device, generator=self.g) < 0.5, -1.0, 1.0)  # noqa: E731
        cmd = torch.zeros(n, 4, device=self.device)
        frac = lambda a, b: self._u(n, a, b)  # noqa: E731
        cmd = torch.where((m == CRUISE)[:, None], torch.stack([lim[:, 0] * frac(0.3, 1.0), 0 * r(), 0.15 * lim[:, 2] * r(), 0.15 * lim[:, 3] * r()], -1), cmd)
        cmd = torch.where((m == TURN)[:, None], torch.stack([lim[:, 0] * frac(0.0, 0.3), 0 * r(), 0 * r(), sgn() * lim[:, 3] * frac(0.4, 1.0)], -1), cmd)
        cmd = torch.where((m == STRAFE)[:, None], torch.stack([0.2 * lim[:, 0] * r(), sgn() * lim[:, 1] * frac(0.4, 1.0), 0 * r(), 0 * r()], -1), cmd)
        cmd = torch.where((m == DEPTH)[:, None], torch.stack([0.3 * lim[:, 0] * frac(0, 1), 0 * r(), sgn() * lim[:, 2] * frac(0.4, 1.0), 0 * r()], -1), cmd)
        cmd = torch.where((m == MIXED)[:, None], lim * torch.stack([frac(-0.2, 1.0), r(), r(), r()], -1), cmd)
        self.cmd[ids] = cmd
        esc = m == ESCAPE
        if esc.any():
            self.timer[ids] = torch.where(esc, self._u(n, *c.escape_duration), self.timer[ids])
        self.timer[ids] = torch.where(m == WEAVE, torch.full_like(self.timer[ids], c.weave_time), self.timer[ids])
        # GOTO: a random point in the water volume (the safety layer handles obstacles on the way)
        lo_i, hi_i = lo[ids], hi[ids]
        goal = lo_i + (hi_i - lo_i) * torch.rand(n, 3, device=self.device, generator=self.g)
        rr = self.home_radius * torch.rand(n, device=self.device, generator=self.g).sqrt()
        th = 2 * torch.pi * torch.rand(n, device=self.device, generator=self.g)
        near = self.home[ids] + torch.stack([rr * torch.cos(th), rr * torch.sin(th), 0.6 * r()], -1)
        near = torch.minimum(torch.maximum(near, lo_i + c.z_margin), hi_i - c.z_margin)
        use_home = torch.rand(n, device=self.device, generator=self.g) < self.home_frac[ids]
        self.goal[ids] = torch.where(use_home[:, None], near, goal)

    @torch.no_grad()
    def step(self, dt: float, pos: torch.Tensor, yaw: torch.Tensor, bounds_lo: torch.Tensor, bounds_hi: torch.Tensor,
             dist_fn=None, chaser: torch.Tensor | None = None) -> torch.Tensor:
        """pos (E, 3) local frame, yaw (E,) -> smoothed body velocity command (E, 4) = [vx, vy, vz, wz].

        dist_fn(points (E, K, 3)) -> (E, K) distance to the nearest obstacle (e.g. SceneESDF.query bound to the envs'
        scene indices); None disables obstacle reflexes (bounds still apply)."""
        c = self.cfg
        self.timer -= dt
        lo, hi = bounds_lo + c.z_margin, bounds_hi - c.z_margin
        # WEAVE: GOTO through its two waypoints
        weave = self.mode == WEAVE
        if weave.any():
            wp = self.wp[torch.arange(self.E, device=pos.device), self.wp_stage.clamp(max=1)]
            reached = weave & ((wp - pos).norm(dim=-1) < c.goto_radius)
            self.wp_stage = torch.where(reached, self.wp_stage + 1, self.wp_stage)
            wp = self.wp[torch.arange(self.E, device=pos.device), self.wp_stage.clamp(max=1)]
            self.goal = torch.where(weave[:, None], wp, self.goal)
        # GOTO manoeuvre: steer to the goal
        to = self.goal - pos
        d_xy = torch.linalg.norm(to[:, :2], dim=-1)
        bearing = torch.atan2(to[:, 1], to[:, 0]) - yaw
        bearing = torch.atan2(torch.sin(bearing), torch.cos(bearing))
        goto = torch.stack([self.lim[:, 0] * torch.clamp(d_xy, max=1.0) * torch.cos(bearing).clamp_min(0),
                            torch.zeros_like(d_xy), (0.8 * to[:, 2]).clamp(-1, 1) * self.lim[:, 2],
                            (1.5 * bearing).clamp(-1, 1) * self.lim[:, 3]], -1)
        cmd = torch.where(((self.mode == GOTO) | weave)[:, None], goto, self.cmd)
        if chaser is not None:  # ESCAPE: head away from the chaser at full speed
            away = pos - chaser
            b_away = torch.atan2(away[:, 1], away[:, 0]) - yaw
            b_away = torch.atan2(torch.sin(b_away), torch.cos(b_away))
            esc = torch.stack([self.lim[:, 0] * torch.cos(b_away).clamp_min(0.2), torch.zeros_like(yaw),
                               0.5 * self.lim[:, 2] * torch.sign(away[:, 2]), (2.0 * b_away).clamp(-1, 1) * self.lim[:, 3]], -1)
            cmd = torch.where((self.mode == ESCAPE)[:, None], esc, cmd)
        done = (self.timer <= 0) | ((self.mode == GOTO) & (torch.linalg.norm(to, dim=-1) < c.goto_radius)) | (weave & (self.wp_stage >= 2))
        if dist_fn is not None and chaser is not None and c.avoid_chaser:
            scene_fn = dist_fn
            dist_fn = lambda p: torch.minimum(scene_fn(p), torch.linalg.norm(p - chaser[:, None], dim=-1) - c.chaser_radius)  # noqa: E731
        # safety reflexes: obstacles ahead along the commanded horizontal motion, then the volume bounds
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        v_w = torch.stack([cy * cmd[:, 0] - sy * cmd[:, 1], sy * cmd[:, 0] + cy * cmd[:, 1], cmd[:, 2]], -1)
        speed = torch.linalg.norm(v_w, dim=-1).clamp_min(0.15)
        clr = torch.where(weave, torch.minimum(self.clearance, 0.7 * self.weave_clear), self.clearance)  # WEAVE flies close
        ahead = pos + v_w / speed[:, None] * torch.maximum(speed * c.lookahead, clr)[:, None]
        blocked = ((ahead < lo) | (ahead > hi)).any(-1)
        floor_close = ceil_close = torch.zeros_like(blocked)
        if dist_fn is not None:
            dz = torch.zeros_like(pos)
            dz[:, 2] = clr
            d = dist_fn(torch.stack([ahead, pos, pos - dz, pos + dz], 1))  # (E, 4)
            blocked |= (d[:, 0] < clr) | (d[:, 1] < 0.5 * clr)
            floor_close, ceil_close = d[:, 2] < 0.5 * clr, d[:, 3] < 0.5 * clr
        # steer around: probe headings on both sides, take the smallest deviation with enough clearance and arc
        # through it at reduced speed, the way a pilot flies around an obstacle
        offs = self._offs.to(pos.device)
        hd = yaw[:, None] + offs[None]
        L = torch.maximum(speed * c.lookahead, clr)
        probe = pos[:, None] + torch.stack([torch.cos(hd), torch.sin(hd), torch.zeros_like(hd)], -1) * L[:, None, None]
        free = ((probe >= lo[:, None]) & (probe <= hi[:, None]))[..., :2].all(-1)
        if dist_fn is not None:
            free &= dist_fn(probe) >= clr[:, None]
        pick = torch.where(free, -offs.abs()[None].expand_as(free), torch.full_like(hd, -1e3)).argmax(-1)
        off = offs[pick]
        steer = torch.stack([self.lim[:, 0] * 0.6 * torch.cos(off).clamp_min(0), torch.zeros_like(yaw), cmd[:, 2],
                             (2.0 * off).clamp(-1, 1) * self.lim[:, 3]], -1)
        # boxed in: stop translating, turn on the spot (towards the volume centre)
        centre = (bounds_lo + bounds_hi) / 2 - pos
        turn_dir = torch.sign(torch.sin(torch.atan2(centre[:, 1], centre[:, 0]) - yaw) + 1e-3)
        reflex = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.zeros_like(yaw), turn_dir * self.lim[:, 3]], -1)
        cmd = torch.where(blocked[:, None], torch.where(free.any(-1)[:, None], steer, reflex), cmd)
        # depth always kept inside the margins
        up = (pos[:, 2] < lo[:, 2]) | floor_close
        down = (pos[:, 2] > hi[:, 2]) | ceil_close
        cmd[:, 2] = torch.where(up, self.lim[:, 2].abs(), torch.where(down, -self.lim[:, 2].abs(), cmd[:, 2]))
        new = torch.nonzero(done, as_tuple=False)[:, 0]
        self._new_manoeuvre(new, bounds_lo, bounds_hi, pos)
        a = 1 - torch.exp(-dt / self.tau)
        self.out += (cmd - self.out) * a[:, None]
        return self.out.clone()


def heading_of(quat_xyzw: torch.Tensor) -> torch.Tensor:
    x, y, z, w = quat_xyzw.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

