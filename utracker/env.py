"""GPU-batched AUV active target tracking environment (rsl_rl VecEnv).

One tracker and one target BlueROV2 per environment, planar Fossen dynamics, random circular obstacles,
an ocean current, and a synthetic range/bearing detector feeding a CV-EKF belief. The reward is
UTracker/MATO's information gain (-log det Sigma) plus a tracking bonus and safety shaping.

Observation groups:
    policy      teacher input: belief in body frame, belief uncertainty, detection flag, own velocity,
                ESDF sectors, last action
    privileged  critic-only ground truth: target relative position/velocity, current
    proprio     own body velocity (DVL/IMU) and last action

Sensor rendering (camera, imaging sonar) is not done here; it comes from the Isaac Sim / OceanSim backend.
"""

from __future__ import annotations

import math

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from utracker.belief import BatchedEKF
from utracker.cfg import TrackingEnvCfg
from utracker.dynamics import PlanarFossen
from utracker.geometry import circle_clearance, ray_box, ray_circles, to_body, wrap_to_pi


class TrackingEnv(VecEnv):
    def __init__(self, cfg: TrackingEnvCfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.num_envs = E = cfg.num_envs
        self.num_actions = 2
        self.max_episode_length = cfg.max_episode_steps
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(cfg.seed)

        dev = self.device
        self.dyn = PlanarFossen(cfg.dynamics, dev)
        self.ekf = BatchedEKF(E, cfg.control_dt, cfg.kf_q, cfg.sensor.range_sd, cfg.sensor.bearing_sd, dev)

        self.agent_eta = torch.zeros(E, 3, device=dev)
        self.agent_nu = torch.zeros(E, 3, device=dev)
        self.target_eta = torch.zeros(E, 3, device=dev)
        self.target_nu = torch.zeros(E, 3, device=dev)
        self.target_goal = torch.zeros(E, 2, device=dev)
        self.target_speed = torch.zeros(E, device=dev)
        self.goal_timer = torch.zeros(E, device=dev)
        self.current = torch.zeros(E, 2, device=dev)
        self.circles = torch.zeros(E, cfg.obstacles.num, 3, device=dev)
        self.last_action = torch.zeros(E, 2, device=dev)
        self.observed = torch.zeros(E, dtype=torch.bool, device=dev)
        self.esdf = torch.ones(E, cfg.obstacles.num_sectors, device=dev)
        self.episode_length_buf = torch.zeros(E, dtype=torch.long, device=dev)

        ray_ang = torch.arange(cfg.obstacles.num_rays, device=dev) * (2 * math.pi / cfg.obstacles.num_rays) - math.pi
        self.esdf_ray_angles = ray_ang
        self.action_scale = torch.tensor(cfg.action_scale, device=dev)

        self._reset_idx(torch.arange(E, device=dev))
        self._update_esdf()

    # ------------------------------------------------------------------ sampling helpers
    def _uniform(self, n: int, lo: float, hi: float, *shape) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, *shape, device=self.device, generator=self.gen)

    def _reset_idx(self, ids: torch.Tensor) -> None:
        cfg, n = self.cfg, len(ids)
        if n == 0:
            return
        h = cfg.world_half_extent
        agent_xy = self._uniform(n, -h + 5, h - 5, 2)
        agent_yaw = self._uniform(n, -math.pi, math.pi)
        dist = self._uniform(n, *cfg.spawn_dist_range)
        bearing = agent_yaw + self._uniform(n, *cfg.spawn_bearing_range)
        target_xy = agent_xy + dist[:, None] * torch.stack([torch.cos(bearing), torch.sin(bearing)], -1)
        target_yaw = self._uniform(n, -math.pi, math.pi)

        self.agent_eta[ids] = torch.cat([agent_xy, agent_yaw[:, None]], -1)
        self.target_eta[ids] = torch.cat([target_xy, target_yaw[:, None]], -1)
        self.agent_nu[ids] = 0.0
        self.target_nu[ids] = 0.0
        self.target_speed[ids] = self._uniform(n, *cfg.target.speed_range)
        self.target_goal[ids] = self._uniform(n, -h + 2, h - 2, 2)
        self.goal_timer[ids] = 0.0
        cur_mag = self._uniform(n, *cfg.current_range)
        cur_dir = self._uniform(n, -math.pi, math.pi)
        self.current[ids] = cur_mag[:, None] * torch.stack([torch.cos(cur_dir), torch.sin(cur_dir)], -1)

        # Obstacles: a random number per episode, dropped if they overlap either vehicle's spawn.
        oc = cfg.obstacles
        centers = self._uniform(n, -h + 1, h - 1, oc.num, 2)
        radii = self._uniform(n, *oc.radius_range, oc.num)
        num_active = torch.randint(0, oc.num + 1, (n,), device=self.device, generator=self.gen)
        active = torch.arange(oc.num, device=self.device)[None] < num_active[:, None]
        clear_a = torch.linalg.norm(centers - agent_xy[:, None], dim=-1) > radii + 1.5
        clear_t = torch.linalg.norm(centers - target_xy[:, None], dim=-1) > radii + 1.5
        radii = torch.where(active & clear_a & clear_t, radii, torch.zeros_like(radii))
        self.circles[ids] = torch.cat([centers, radii[..., None]], -1)

        off_r = self._uniform(n, *cfg.belief_offset_range)
        off_a = self._uniform(n, -math.pi, math.pi)
        belief_xy = target_xy + off_r[:, None] * torch.stack([torch.cos(off_a), torch.sin(off_a)], -1)
        self.ekf.reset(ids, belief_xy, cfg.kf_init_cov)

        self.last_action[ids] = 0.0
        self.observed[ids] = False
        self.episode_length_buf[ids] = 0

    # ------------------------------------------------------------------ simulation pieces
    def _target_command(self) -> torch.Tensor:
        """Goal-seeking target with obstacle and wall repulsion; returns desired body velocity (E, 3)."""
        tc, h = self.cfg.target, self.cfg.world_half_extent
        xy, yaw = self.target_eta[:, :2], self.target_eta[:, 2]
        to_goal = self.target_goal - xy
        heading = to_goal / torch.linalg.norm(to_goal, dim=-1, keepdim=True).clamp_min(1e-6)
        away = xy[:, None] - self.circles[..., :2]
        gap = torch.linalg.norm(away, dim=-1) - self.circles[..., 2]
        push = ((tc.avoid_radius - gap).clamp_min(0) / tc.avoid_radius) * (self.circles[..., 2] > 0)
        heading = heading + 2.0 * (push[..., None] * away / torch.linalg.norm(away, dim=-1, keepdim=True).clamp_min(1e-6)).sum(1)
        heading = heading - 2.0 * ((xy.abs() - (h - tc.avoid_radius)).clamp_min(0) / tc.avoid_radius) * torch.sign(xy)
        err = wrap_to_pi(torch.atan2(heading[:, 1], heading[:, 0]) - yaw)
        r_des = (tc.heading_gain * err).clamp(-0.5, 0.5)
        u_des = self.target_speed * torch.cos(err).clamp_min(0)
        return torch.stack([u_des, torch.zeros_like(u_des), r_des], -1)

    def _resample_goals(self) -> None:
        tc, h = self.cfg.target, self.cfg.world_half_extent
        self.goal_timer += self.cfg.control_dt
        reached = torch.linalg.norm(self.target_goal - self.target_eta[:, :2], dim=-1) < tc.goal_tolerance
        stale = reached | (self.goal_timer > tc.goal_timeout_s)
        ids = stale.nonzero(as_tuple=False).squeeze(-1)
        if len(ids):
            self.target_goal[ids] = self._uniform(len(ids), -h + 2, h - 2, 2)
            self.goal_timer[ids] = 0.0

    def _cast(self, origin: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        dirs = torch.stack([torch.cos(angles), torch.sin(angles)], -1)
        d_obs, _ = ray_circles(origin, dirs, self.circles)
        return torch.minimum(d_obs, ray_box(origin, dirs, self.cfg.world_half_extent))

    def _update_esdf(self) -> None:
        oc = self.cfg.obstacles
        dist = self._cast(self.agent_eta[:, :2], self.agent_eta[:, 2:3] + self.esdf_ray_angles)
        dist = dist.clamp_max(oc.ray_range) / oc.ray_range
        self.esdf = dist.view(self.num_envs, oc.num_sectors, -1).min(-1).values

    def _detect(self) -> tuple[torch.Tensor, torch.Tensor]:
        sc = self.cfg.sensor
        d = self.target_eta[:, :2] - self.agent_eta[:, :2]
        r = torch.linalg.norm(d, dim=-1)
        bearing = wrap_to_pi(torch.atan2(d[:, 1], d[:, 0]) - self.agent_eta[:, 2])
        los, _ = ray_circles(self.agent_eta[:, :2], (d / r[:, None].clamp_min(1e-6))[:, None], self.circles)
        visible = (r <= sc.range) & (bearing.abs() <= math.radians(sc.fov_deg) / 2) & (los[:, 0] > r)
        noise = torch.randn(self.num_envs, 2, device=self.device, generator=self.gen)
        z = torch.stack([r + sc.range_sd * noise[:, 0], wrap_to_pi(bearing + sc.bearing_sd * noise[:, 1])], -1)
        return visible, z

    # ------------------------------------------------------------------ VecEnv API
    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        cfg = self.cfg
        a = actions.clamp(-1.0, 1.0)
        surge = a[:, 0] * torch.where(a[:, 0] >= 0, 1.0, abs(cfg.surge_min)) * self.action_scale[0]
        nu_des = torch.stack([surge, torch.zeros_like(surge), a[:, 1] * self.action_scale[1]], -1)
        target_des = self._target_command()

        dt = cfg.control_dt / cfg.physics_substeps
        for _ in range(cfg.physics_substeps):
            for eta, nu, des in ((self.agent_eta, self.agent_nu, nu_des), (self.target_eta, self.target_nu, target_des)):
                cur_b = self.dyn.current_in_body(self.current, eta[:, 2])
                tau = self.dyn.velocity_control(nu, des, cur_b)
                eta_new, nu_new = self.dyn.step(eta, nu, tau, self.current, dt)
                eta.copy_(eta_new)
                nu.copy_(nu_new)
        self._resample_goals()

        self.observed, z = self._detect()
        self.ekf.update(z, self.agent_eta[:, :2], self.agent_eta[:, 2], self.observed)
        logdet = self.ekf.logdet_pos()

        rc = cfg.reward
        clearance = circle_clearance(self.agent_eta[:, :2], self.circles)
        dist_target = torch.linalg.norm(self.target_eta[:, :2] - self.agent_eta[:, :2], dim=-1)
        out_of_bounds = (self.agent_eta[:, :2].abs() > cfg.world_half_extent - cfg.margin_wall).any(-1)
        hit_obstacle = clearance < cfg.margin_obstacle
        hit_target = dist_target < cfg.margin_target
        collision = out_of_bounds | hit_obstacle | hit_target
        wall_gap = cfg.world_half_extent - self.agent_eta[:, :2].abs().max(-1).values
        min_gap = torch.minimum(clearance, wall_gap)

        reward = (
            rc.c_info * (-logdet).clamp(*rc.info_clip)
            + rc.tracking_bonus * self.observed.float()
            - rc.clearance_coef * (rc.safe_clearance - min_gap).clamp_min(0) / rc.safe_clearance
            - rc.action_rate_coef * (a - self.last_action).pow(2).sum(-1)
        )
        reward = torch.where(collision, torch.full_like(reward, rc.collision_reward), reward)

        self.ekf.predict()
        self.last_action = a
        self.episode_length_buf += 1
        time_out = self.episode_length_buf >= self.max_episode_length
        dones = collision | time_out

        belief_err = torch.linalg.norm(self.ekf.x[:, :2] - self.target_eta[:, :2], dim=-1)
        extras = {
            "time_outs": time_out,
            "log": {
                "/track/observed_rate": self.observed.float().mean(),
                "/track/belief_err": belief_err.mean(),
                "/track/neg_logdet": (-logdet).mean(),
                "/track/target_dist": dist_target.mean(),
                "/safety/collision_rate": collision.float().mean(),
                "/safety/obstacle_hit": hit_obstacle.float().mean(),
                "/safety/out_of_bounds": out_of_bounds.float().mean(),
                "/safety/target_hit": hit_target.float().mean(),
            },
        }
        self._reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))
        self._update_esdf()
        return self.get_observations(), reward, dones, extras

    def get_observations(self) -> TensorDict:
        cfg = self.cfg
        yaw = self.agent_eta[:, 2]
        rel = to_body(self.ekf.x[:, :2] - self.agent_eta[:, :2], yaw)
        rng = torch.linalg.norm(rel, dim=-1, keepdim=True)
        bel_dir = rel / rng.clamp_min(1e-6)
        bel_vel = to_body(self.ekf.x[:, 2:], yaw)
        logdet = self.ekf.logdet_pos()[:, None] / 10.0
        nu = self.agent_nu / torch.tensor([1.0, 1.0, 0.5], device=self.device)
        policy = torch.cat(
            [rng / 10.0, bel_dir, bel_vel, logdet, self.observed.float()[:, None], nu, self.esdf, self.last_action], -1
        )
        true_rel = to_body(self.target_eta[:, :2] - self.agent_eta[:, :2], yaw) / 10.0
        target_vel_world = to_body(self.target_nu[:, :2], -self.target_eta[:, 2])  # rotate body -> world
        true_vel = to_body(target_vel_world, yaw)
        privileged = torch.cat([true_rel, true_vel, to_body(self.current, yaw)], -1)
        data = {
            "policy": policy,
            "privileged": privileged,
            "proprio": torch.cat([nu, self.last_action], -1),
        }
        return TensorDict(data, batch_size=[self.num_envs], device=self.device)
