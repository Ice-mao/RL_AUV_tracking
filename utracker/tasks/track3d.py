"""3D active target tracking with two BlueROV2s in Isaac Lab (DirectRLEnv), teacher stage.

Per env: one procedural scene (lab pools and seabeds; colliders + distance field), a tracker and a target BlueROV2
(dynamic rigid bodies with box colliders and contact sensors). Both vehicles are driven by body-velocity commands
[vx, vy, vz, wz] through the same inner loop (utracker.sim.vehicle, ArduSub-style velocity control + thruster and
hydrodynamic model, randomized per episode): the tracker's command is the policy action, the target's comes from a
stochastic teleoperation pilot (utracker.sim.target_pilot).

The teacher observes a 3D EKF belief of the target fed by a synthetic sonar/camera detector (FOV, range, line of
sight against the distance field, noise), its own motion, distance-field ray features and its last action; the
critic additionally sees the true target state and the randomized physics. Reward: UTracker's information gain
(-log det Sigma_pos) + detection bonuses + stand-off and safety shaping; episodes end on collision, losing the target
or timeout.
"""

from __future__ import annotations

import glob
import json
import math
import os

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from .. import paths
from ..belief3d import BatchedEKF3D
from ..sim import rov
from ..sim.assets import (spawn_rov, spawn_rov_fossen, spawn_rov_fossen_hidden, spawn_rov_hidden, spawn_target_rov,
                          spawn_target_rov_fossen)
from ..sim.esdf_torch import SceneESDF
from ..sim.obstacles import KINDS, ObstacleCfg, ObstacleField, place, spawn_cfgs
from ..sim.perception import DetectorCfg, TargetDetector, line_of_sight, ray_directions
from ..sim.target_pilot import PilotCfg, TargetPilot
from ..sim.vehicle import VehicleCfg, VehicleControl

SCENE_DIR = paths.sim("scenes_v3")
# BlueROV2 Heavy visual (scripts/build_vehicle_visual.py: the bluerov2_gz mesh with the CAD colours, 198k triangles,
# instanced across envs); the earlier BROV_light_20k.usda was a one-material grey decimation
VEHICLE_USD = paths.sim("assets_light", "BROV_gz_heavy.usda")


def scene_list(scene_dir: str, kinds=("pool", "scene"), collision_only: bool = True, max_per_kind: int | None = None):
    out = []
    for k in kinds:
        base = sorted(p for p in glob.glob(os.path.join(scene_dir, f"{k}_*.usda")) if not p.endswith("_col.usda"))
        out += [(os.path.splitext(p)[0] + "_col.usda") if collision_only else p for p in base[:max_per_kind]]
    return out


# daylight horizontal visibility of each water type at the tabulated coefficients [m] (roughly 4 / beta_D,green)
VISIBILITY = {"pool": (8.0, 15.0), "pool_turbid": (5.0, 9.0), "oceanic_ib": (8.0, 14.0), "oceanic_ii": (5.0, 9.0),
              "oceanic_iii": (2.5, 4.0), "coastal_1c": (4.0, 8.0), "coastal_3c": (2.0, 3.5), "coastal_5c": (1.5, 3.0),
              "coastal_7c": (1.2, 2.5), "coastal_9c": (0.4, 1.2)}
WATER_NAMES = list(VISIBILITY)


def base_path(p: str) -> str:
    return p[: -len("_col.usda")] + ".usda" if p.endswith("_col.usda") else p


@configclass
class RewardCfg:
    info: float = 0.02  # x clip(-log det Sigma_pos); ~ -21 when tracked closely, -5 after losing the target for ~10 s
    info_clip: tuple = (-10.0, 20.0)
    sonar_bonus: float = 0.1
    camera_bonus: float = 0.2
    in_zone: float = 1.0  # target inside the tracking zone (FOV + range window, TrackZoneCfg)
    out_zone: float = -0.5  # per step outside it
    ideal: float = 0.5  # extra inside the ideal range band, fading to 0 at the zone's range limits
    center: float = 0.2  # keep the target near the image centre (azimuth)
    safe_dist: float = 0.8  # [m] distance-field clearance below which shaping starts
    safe_w: float = 0.5
    collision: float = -20.0
    lost: float = -10.0
    action_rate: float = 0.1
    action_mag: float = 0.01


@configclass
class TrackZoneCfg:
    """Where the target has to be: inside both the camera and the sonar field of view and within a range window."""
    az_half: float = 45.0  # [deg] camera horizontal half-FOV (sonar: 65)
    el_half: float = 10.0  # [deg] sonar vertical half-beam (camera: 35)
    range: tuple = (1.0, 2.5)  # [m] valid tracking range
    ideal: tuple = (1.5, 2.0)  # [m] preferred
    max_out_time: float = 5.0  # [s] continuously outside the zone -> episode ends as lost


# Curriculum levels: target pilot limits / manoeuvre mix, detection dropouts, current scale. Envs move up a level after
# a good episode (zone fraction >= promote) and down after a failure (collision / lost / zone fraction < demote).
# spawn = minimum distance-field clearance of the spawn points [m]; avoid = the target pilot's obstacle reflex distance [m]
# (lower = it flies closer to walls / structures -> occlusions and tighter manoeuvring for the tracker). The target's top
# speed stays ~15% below the tracker's (vB22: 0.72 m/s surge) so that a straight escape can still be followed.
LEVELS = (
    dict(vx=(0.10, 0.25), vy=(0.05, 0.15), vz=(0.05, 0.15), wz=(0.15, 0.35), escape=0.00, dropout=0.000, current=0.5, spawn=2.5, avoid=1.5,
         weave=0.00, weave_clear=1.2, clutter=0.0, home=0.0),
    dict(vx=(0.15, 0.35), vy=(0.10, 0.25), vz=(0.10, 0.25), wz=(0.20, 0.50), escape=0.00, dropout=0.005, current=0.7, spawn=2.0, avoid=1.2,
         weave=0.04, weave_clear=1.0, clutter=0.3, home=0.3),
    dict(vx=(0.20, 0.45), vy=(0.10, 0.30), vz=(0.10, 0.30), wz=(0.20, 0.60), escape=0.05, dropout=0.010, current=0.85, spawn=1.5, avoid=1.0,
         weave=0.10, weave_clear=0.9, clutter=0.5, home=0.5),
    dict(vx=(0.25, 0.55), vy=(0.10, 0.35), vz=(0.10, 0.30), wz=(0.25, 0.70), escape=0.08, dropout=0.020, current=1.0, spawn=1.2, avoid=0.8,
         weave=0.16, weave_clear=0.75, clutter=0.7, home=0.6),
    dict(vx=(0.30, 0.60), vy=(0.15, 0.40), vz=(0.10, 0.35), wz=(0.30, 0.80), escape=0.12, dropout=0.030, current=1.0, spawn=0.8, avoid=0.6,
         weave=0.22, weave_clear=0.6, clutter=0.8, home=0.7),
)
BASE_WEIGHTS = (0.06, 0.36, 0.12, 0.08, 0.10, 0.13, 0.15)  # HOVER .. GOTO; ESCAPE weight comes from the level


@configclass
class CurriculumCfg:
    enabled: bool = True
    start_level: int = 0
    fixed_level: int | None = None  # evaluation at one level
    promote: float = 0.8  # zone fraction of a completed episode to move up
    demote: float = 0.4


@configclass
class Track3DEnvCfg(DirectRLEnvCfg):
    decimation: int = 10  # 10 Hz policy, 100 Hz physics / inner loop
    # rates: rewards and the per-step burst-dropout probabilities are defined per reference step (0.1 s); at other policy
    # rates (decimation != 10) dense rewards scale by step_dt / reward_ref_dt (the action-rate term by its inverse, so that
    # a given command slew costs the same per second) and dropout starts by the same ratio. detect_hz: the synthetic
    # detectors (and the EKF update) fire at this rate and their seen flags are held in between (None: every policy
    # step); a 50 Hz teacher keeps the 10 Hz sensor information of the 10 Hz setting
    reward_ref_dt: float = 0.1
    detect_hz: float | None = None
    episode_length_s: float = 90.0
    action_space: int = 4
    observation_space: int = 0  # set in __post_init__
    state_space: int = 0
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.01, render_interval=10, gravity=(0.0, 0.0, 0.0),
        physics=PhysxCfg(solver_type=0, enable_external_forces_every_iteration=False))
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1024, env_spacing=75.0, replicate_physics=True)
    scene_dir: str = SCENE_DIR
    scene_kinds: tuple = ("pool", "scene", "harbor", "dam", "wreck")
    collision_only_scenes: bool = True  # teacher: no visuals
    max_scenes_per_kind: int | None = None
    vehicle_usd: str = VEHICLE_USD
    # the tracked vehicle's visual (None: the tracker's BlueROV2); its envelope (customData "utracker:box") sizes the target's collider and the
    # target-token boxes. Motion is unchanged: the pilot drives it through the same plant
    target_usd: str | None = None
    tracker_visible: bool = True  # the tracker's mesh (its own sensors never see it: the student env hides it)
    # action: body velocity command [vx, vy, vz, wz] in [-1, 1] x scale
    # vx covers the vB22 top surge speed (0.72 m/s) so that the plant, not the action bound, saturates first
    action_scale: tuple = (0.8, 0.5, 0.5, 0.8)
    vehicle: VehicleCfg = VehicleCfg()
    pilot: PilotCfg = PilotCfg(vx_max=(0.15, 0.5), vy_max=(0.1, 0.3), vz_max=(0.1, 0.3), wz_max=(0.2, 0.6))
    current_pool: tuple = (0.0, 0.1)  # [m/s] mean current magnitude by scene kind
    current_open: tuple = (0.0, 0.5)
    # own-state sensing noise (A50 DVL, IMU)
    dvl_sd: float = 0.01
    dvl_scale: float = 0.01
    gyro_sd: float = 0.008
    att_sd: float = 0.01
    altitude_sd: float = 0.02  # DVL altitude
    depth_sd: float = 0.01  # pressure depth
    # also emit the student's non-image groups: "proprio" (14), "aux" (22) supervision targets and "oracle" (22) =
    # aux with the target offset zeroed whenever neither sensor can see the target (V3: perfect perception)
    student_obs: bool = False
    # include the student's own previous action in "proprio" (14 dims; False: 10): what the policy itself output (set by
    # the DAgger algorithm through set_own_actions), not the executed action, which mixes in the teacher's while the
    # action blend is on; without a caller it is the executed action (evaluation: the same thing)
    student_last_action: bool = True
    # teacher v8: privileged target / current information appended to the actor observation (13 dims): true target
    # offset (/5 m) and relative velocity in the body frame, relative heading (sin, cos), current in the body frame and
    # geometric visibility (sonar, camera)
    privileged_actor: bool = False
    # teacher v9: privileged obstacle perception on the actor: the 50 distance rays all around (the actor's own copy is
    # sensor-aligned) and a local distance-field grid (the 3D "height scanner") in the heading frame, map_n x map_n
    # points map_step apart at the depth offsets map_z, distances clipped at map_clip
    privileged_map: bool = False
    map_n: int = 9
    map_step: float = 0.4  # [m]: +-1.6 m around the vehicle
    map_z: tuple = (-0.4, 0.0, 0.4)
    map_clip: float = 1.5
    # teacher v11: the actor's map (rays + grid) holds only the obstacles the student's sensors have seen so far this
    # episode (a face centre or the centre inside the sonar or camera field of view and range at some step; occlusion
    # ignored): the information a student with a perfect memory could have. The critic keeps the full map.
    map_seen_only: bool = False
    # sensor outages in training (online distillation under degraded sensing): with this probability an episode runs
    # with one sensor out (half sonar, half camera). The student's tokens of that sensor are masked while it drives
    # ("sensor_keep" observation), and the teacher's detector loses the same sensor, so its belief holds no more than
    # the student can observe; with the camera out, a sonar detection carries no elevation (as the sonar image)
    sensor_outage_p: float = 0.0
    # "forward": the policy outputs [vx, vz, wz]; the vehicle never strafes (vy = 0) and backs up at most at reverse_max
    # [m/s], so it translates (almost) only into the space its forward sensors cover. "holonomic": [vx, vy, vz, wz]
    action_mode: str = "holonomic"
    reverse_max: float = 0.1  # forward mode: fastest reverse; a hard ban leaves no way to keep the stand-off when the
    # target closes in (contacts with it, too-close losses)
    # first-order low-pass [Hz] between the policy and the inner loop (0: none): the executed command moves toward the
    # policy's by 1 - exp(-2 pi f dt) per step. Its state, the last executed command, is the policy's last-action
    # observation, so the policy learns with the lag in the loop (smoothness regularisers on a memoryless policy can only
    # lower its gain, slow manoeuvring included)
    action_lpf_hz: float = 0.0
    # random disturbance kicks on the tracker (tether yanks, surge of current, bumps): per level (rate [1/s], max
    # equivalent acceleration [m/s^2]), 0.5-2 s each, mostly horizontal
    kicks: bool = False
    # the target pilot's WEAVE manoeuvre (fly close around obstacles that reach the swimming depth; weight and clearance
    # by level): the obstacle ends up between the tracker and the target, so following needs avoidance
    target_weave: bool = False
    # obstacle clutter around the start: per level a fraction of the obstacles is suspended in the swimming layer within
    # 1.2-6 m of a random free centre (>= 0.9 m apart), the tracker starts near it and the pilot's GOTO goals return to it
    clutter: bool = False
    kick_levels: tuple = ((0.0, 0.0), (0.0, 0.0), (0.02, 0.2), (0.04, 0.35), (0.06, 0.5))
    kick_duration: tuple = (0.5, 2.0)
    detector: DetectorCfg = DetectorCfg()
    rewards: RewardCfg = RewardCfg()
    zone: TrackZoneCfg = TrackZoneCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    obstacles: ObstacleCfg = ObstacleCfg()  # per-episode random obstacles (count by curriculum level)
    # perception / belief
    kf_q: float = 0.3
    ray_az: int = 16
    ray_el: tuple = (-35.0, 0.0, 35.0)
    ray_range: float = 5.0
    # the actor's rays only inside +-actor_ray_fov deg of the heading (plus up / down): what the front sonar and the DVL
    # altitude / depth can sense; the others read max range. The critic keeps all rays. None = all rays.
    actor_ray_fov: float | None = None
    # camera detection range = visibility of the scene's water type [m] / per-env clarity factor (same draw as the
    # camera image model, uw_camera.water_from_types); open seabed scenes draw a type from seabed_water_types
    clarity: tuple = (0.35, 1.0)
    seabed_water_types: tuple = ("oceanic_ib", "oceanic_ii", "oceanic_iii", "coastal_1c", "coastal_3c")
    # spawning / termination
    spawn_clearance: float = 1.0
    target_spawn_range: tuple = (1.5, 5.0)
    target_spawn_bearing: float = 40.0  # [deg] half-angle around the tracker heading
    lost_time: float = 10.0  # [s] without detection and with large uncertainty -> lost
    lost_sd: float = 3.0  # [m] belief position std
    max_range: float = 15.0
    contact_threshold: float = 1.0  # [N]

    def __post_init__(self):
        self.observation_space, self.state_space = obs_dims(self)
        self.sim.render_interval = self.decimation


def obs_dims(cfg: Track3DEnvCfg) -> tuple[int, int]:
    """(actor, critic) observation sizes for the cfg's options (see Track3DEnv._get_observations); scripts that change
    the options after construction must set them again."""
    n_rays = cfg.ray_az * len(cfg.ray_el) + 2
    obs = 3 + 1 + 3 + 4 + 3 + 4 + 2 + n_rays + 4
    obs += 13 if cfg.privileged_actor else 0
    obs += n_rays + cfg.map_n ** 2 * len(cfg.map_z) if cfg.privileged_map else 0
    return obs, obs + 6 + 3 + 6 + 1


class Track3DEnv(DirectRLEnv):
    cfg: Track3DEnvCfg

    def __init__(self, cfg: Track3DEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.action_space = 3 if cfg.action_mode == "forward" else 4
        self._scene_paths = scene_list(cfg.scene_dir, cfg.scene_kinds, cfg.collision_only_scenes, cfg.max_scenes_per_kind)
        if not self._scene_paths:
            raise FileNotFoundError(f"no scenes in {cfg.scene_dir}")
        cfg.scene.scene = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene", spawn=sim_utils.MultiUsdFileCfg(usd_path=self._scene_paths))
        fossen = cfg.vehicle.plant == "fossen"
        spawn_tr = (spawn_rov_fossen if fossen else spawn_rov) if cfg.tracker_visible else \
            (spawn_rov_fossen_hidden if fossen else spawn_rov_hidden)
        cfg.scene.tracker = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Tracker", spawn=sim_utils.UsdFileCfg(
            func=spawn_tr, usd_path=cfg.vehicle_usd),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)))
        cfg.scene.target = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Target", spawn=sim_utils.UsdFileCfg(
            func=spawn_target_rov_fossen if fossen else spawn_target_rov, usd_path=cfg.target_usd or cfg.vehicle_usd),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 1.0)))
        cfg.scene.tracker_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Tracker", update_period=0.0, history_length=cfg.decimation)
        cfg.scene.target_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Target", update_period=0.0, history_length=cfg.decimation)
        if cfg.obstacles.enabled:  # one kinematic body per obstacle shape, parked below the scene until placed
            for k, sc in enumerate(spawn_cfgs(cfg.obstacles)):
                setattr(cfg.scene, f"obs{k}", RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Obs{k}", spawn=sc,
                                                             init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0 * k, 0.0, -80.0))))
        self._add_sensors(cfg)
        super().__init__(cfg, render_mode, **kwargs)
        self._init_buffers()

    def _visibility(self, rel, los, cam_range):
        dc = self.cfg.detector
        r_ = torch.linalg.norm(rel, dim=-1)
        az_ = torch.atan2(rel[:, 1], rel[:, 0]).abs()
        el_ = torch.asin((rel[:, 2] / r_.clamp_min(1e-3)).clamp(-1, 1)).abs()
        vs = (r_ > dc.sonar_range[0]) & (r_ < dc.sonar_range[1]) & (az_ < math.radians(dc.sonar_hfov) / 2) \
            & (el_ < math.radians(dc.sonar_vfov) / 2) & los
        vc = (r_ > dc.cam_range[0]) & (r_ < torch.clamp(cam_range, max=dc.cam_range[1])) \
            & (az_ < math.radians(dc.cam_hfov) / 2) & (el_ < math.radians(dc.cam_vfov) / 2) & los
        return vs, vc

    def _update_seen(self, p_tr, R, env_ids=None):
        """map_seen_only: mark the obstacles that are inside the sonar or camera field of view (and range) now."""
        f = self.field
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        n, K = len(ids), f.K
        eye = torch.eye(3, device=self.device)
        off = torch.cat([torch.zeros(1, 3, device=self.device), eye, -eye])[:, None] * 0.9 * f.half[None]  # (7, K, 3)
        pts = f.pos[ids][:, None] + torch.einsum("nkij,mkj->nmki", f.rot[ids], off)  # (n, 7, K, 3)
        rel = torch.einsum("nji,nmkj->nmki", R, pts - p_tr[:, None, None])  # body frame
        cam = self.cam_range[ids][:, None, None].expand(n, 7, K).reshape(-1)
        vs, vc = self._visibility(rel.reshape(-1, 3), torch.ones_like(cam, dtype=torch.bool), cam)
        so = self.sensor_out[ids][:, None, None].expand(n, 7, K).reshape(-1)  # (a sensor that is out sees no obstacles either)
        self.obs_seen[ids] |= ((vs & (so != 1)) | (vc & (so != 2))).view(n, 7, K).any(1) & f.active[ids]

    def _seen_only_map(self, p_tr, Ryaw):
        """The actor's map with the unseen obstacles taken out of the field (map_seen_only)."""
        f, cfg = self.field, self.cfg
        a, ai = f.active, f.active_i
        f.active = a & self.obs_seen
        f.active_i = f.active.int().contiguous()
        try:
            rays = f.rays(p_tr, Ryaw, self.rays, cfg.ray_range) / cfg.ray_range
            sdf = self.dist_fn(p_tr[:, None] + torch.einsum("eij,kj->eki", Ryaw, self.map_offs))
        finally:
            f.active, f.active_i = a, ai
        return torch.cat([rays, sdf.clamp(0.0, cfg.map_clip) / cfg.map_clip], -1)

    def _refresh_geometry(self, env_ids):
        """After a reset, recompute what the first observation reads from geometry (rays, visibility, clearance) at the
        new poses; otherwise it would show the previous episode's (DirectRLEnv perceives before resetting)."""
        cfg = self.cfg
        pt, _, pg, _ = self._local()
        pt, pg, o = pt[env_ids], pg[env_ids], self.origins[env_ids]
        p_tr, p_tg = pt[:, :3] - o, pg[:, :3] - o
        R = rov.quat_to_rot(pt[:, 3:7])
        rel = (R.transpose(1, 2) @ (p_tg - p_tr)[..., None])[..., 0]
        q = lambda x: self.field.query(x, env_ids)  # noqa: E731
        los = line_of_sight(q, p_tr, p_tg, cfg.detector.los_samples, cfg.detector.los_margin)
        vs, vc = self._visibility(rel, los, self.cam_range[env_ids])
        self.vis_sonar[env_ids], self.vis_cam[env_ids] = vs, vc
        self.seen_sonar[env_ids], self.seen_cam[env_ids] = vs, vc
        Ryaw = yaw_rot(rov_yaw(pt[:, 3:7]))
        self.ray_feat[env_ids] = self.field.rays(p_tr, Ryaw, self.rays, cfg.ray_range, env_ids=env_ids) / cfg.ray_range
        if cfg.map_seen_only:
            self.obs_seen[env_ids] = False
            self._update_seen(p_tr, R, env_ids)

    def _update_kicks(self):
        E, dt = self.num_envs, self.step_dt
        rate, amax = self.kick_cfg[self.level, 0], self.kick_cfg[self.level, 1]
        start = (self.kick_left <= 0) & (torch.rand(E, device=self.device, generator=self.gen) < rate * dt)
        d = torch.randn(E, 3, device=self.device, generator=self.gen) * torch.tensor([1.0, 1.0, 0.3], device=self.device)
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        mag = amax * self._uniform(E, 0.3, 1.0)
        self.kick_acc = torch.where(start[:, None], d * mag[:, None], self.kick_acc)
        self.kick_left = torch.where(start, self._uniform(E, *self.cfg.kick_duration), self.kick_left - dt)
        self.kick_acc = torch.where((self.kick_left > 0)[:, None], self.kick_acc, torch.zeros_like(self.kick_acc))

    def _add_sensors(self, cfg):
        """Hook for subclasses: add sensors to cfg.scene after the vehicles (the student env's sonar and camera)."""

    # ------------------------------------------------------------------------------------------------ setup
    def _init_buffers(self):
        cfg, E, dev = self.cfg, self.num_envs, self.device
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(cfg.seed or 0)
        self.tracker, self.target = self.scene["tracker"], self.scene["target"]
        self.origins = self.scene.env_origins
        # which scene each env got, its water volume and distance field
        stage = sim_utils.get_current_stage()
        uniq = sorted({base_path(p) for p in self._scene_paths})
        idx, lo, hi = [], [], []
        for i in range(E):
            layers = [s.layer.identifier for s in stage.GetPrimAtPath(f"/World/envs/env_{i}/Scene").GetPrimStack()]
            p = next(base_path(s) for s in self._scene_paths if any(os.path.basename(s) in lay for lay in layers))
            idx.append(uniq.index(p))
        cur, wt = [], []
        for p in uniq:
            m = json.load(open(os.path.splitext(p)[0] + ".json"))
            if "water" in m:  # pools and themed scenes record their water volume
                w = m["water"]
                lo.append([w["x"][0], w["y"][0], w["z"][0]])
                hi.append([w["x"][1], w["y"][1], w["z"][1]])
            else:  # open procedural seabed: no surface in reach
                h = m["size"] / 2 - 5.0
                lo.append([-h, -h, m["height_range"][0]])
                hi.append([h, h, m["height_range"][1] + 6.0])
            cur.append(m.get("current", list(cfg.current_pool) if m.get("kind") == "pool" else list(cfg.current_open)))
            wt.append(WATER_NAMES.index(m["water_type"]) if "water_type" in m else (-1 if m.get("kind") == "pool" else -2))
        self.scene_idx = torch.tensor(idx, device=dev)
        self.scene_lo = torch.tensor(lo, dtype=torch.float32, device=dev)[self.scene_idx]
        self.scene_hi = torch.tensor(hi, dtype=torch.float32, device=dev)[self.scene_idx]
        self.esdf = SceneESDF(uniq, dev)
        # recording only (UTD_REC_FOCUS=<radius m>): start episodes near the scene's main structure (wreck, pier, dam intake)
        self.rec_focus = None
        if os.environ.get("UTD_REC_FOCUS"):
            foc = []
            for p in uniq:
                ob = json.load(open(os.path.splitext(p)[0] + ".json")).get("obstacles", [])
                c = next((o["center"][:2] for o in ob if o.get("type") == "wreck"), None)
                if c is None:
                    c = next(([(o["aabb"][0] + o["aabb"][3]) / 2, o["aabb"][1]] for o in ob if o.get("type") in ("pier", "intake")), None)
                foc.append(c if c is not None else [float("nan")] * 2)
            self.rec_focus = torch.tensor(foc, dtype=torch.float32, device=dev)[self.scene_idx]
            self.rec_focus_r = float(os.environ["UTD_REC_FOCUS"])
        # scene ESDF + this episode's obstacles: (E, K, 3) local -> (E, K)
        self.field = ObstacleField(self.esdf, self.scene_idx, dev, cfg.obstacles)
        self.dist_fn = lambda pts: self.field.query(pts)  # noqa: E731
        self.obs_seen = torch.zeros(E, self.field.K, dtype=torch.bool, device=dev)  # (map_seen_only)
        kinds = [json.load(open(os.path.splitext(p)[0] + ".json")).get("kind", "scene") for p in uniq]
        self.env_kind = torch.tensor([KINDS.index(k) if k in KINDS else 1 for k in kinds], device=dev)[self.scene_idx]
        self.obs_bodies = [self.scene[f"obs{k}"] for k in range(self.field.K)] if cfg.obstacles.enabled else []

        self.action_scale = torch.tensor(cfg.action_scale, device=dev)
        self.actions = torch.zeros(E, 4, device=dev)  # executed (clipped to [-1, 1])
        self.raw_actions = torch.zeros(E, 4, device=dev)  # as sampled by the policy (the runner must not clip)
        self.prev_raw_actions = torch.zeros(E, 4, device=dev)
        self.own_actions = torch.zeros(E, 4, device=dev)  # the student's own previous action (see student_last_action)
        self._own_pending = None
        g = (torch.arange(cfg.map_n, device=dev) - (cfg.map_n - 1) / 2) * cfg.map_step
        self.map_offs = torch.stack(torch.meshgrid(g, g, torch.tensor(cfg.map_z, device=dev), indexing="ij"), -1).reshape(-1, 3)
        # per-episode action statistics (saturation / chattering show up here before they show up in the reward)
        self.act_abs = torch.zeros(E, 4, device=dev)
        self.act_sat = torch.zeros(E, 4, device=dev)
        self.act_rate = torch.zeros(E, 4, device=dev)
        self.cmd = torch.zeros(2 * E, 4, device=dev)  # [tracker; target] body velocity commands
        self._new_cmd = False
        self.current_range = torch.tensor(cur, dtype=torch.float32, device=dev)[self.scene_idx]  # (E, 2) per scene kind
        self.scene_water = torch.tensor(wt, device=dev)[self.scene_idx]  # water type index, -1 pool, -2 open seabed
        self.vis_lo = torch.tensor([VISIBILITY[w][0] for w in WATER_NAMES], device=dev)
        self.vis_hi = torch.tensor([VISIBILITY[w][1] for w in WATER_NAMES], device=dev)
        self.pool_types = torch.tensor([WATER_NAMES.index("pool"), WATER_NAMES.index("pool_turbid")], device=dev)
        self.seabed_types = torch.tensor([WATER_NAMES.index(w) for w in cfg.seabed_water_types], device=dev)
        self.water_type = torch.zeros(E, dtype=torch.long, device=dev)  # this episode's water (also for rendering)
        self.clarity = torch.ones(E, device=dev)
        self.dvl_scale = torch.ones(E, 3, device=dev)
        self.vehicles = VehicleControl(2 * E, dev, cfg.vehicle, self.gen)
        self.vehicles.pair_halves = True  # tracker rows [0, E), target rows [E, 2E): same current per env
        self.pilot = TargetPilot(E, dev, cfg.pilot, self.gen)
        if cfg.obstacles.enabled:
            self.pilot.attach_obstacles(self.field)
        self.detector = TargetDetector(cfg.detector, dev)
        self.ekf = BatchedEKF3D(E, self.step_dt, cfg.kf_q, dev)
        self.rays = ray_directions(cfg.ray_az, cfg.ray_el, True, dev)
        self.cam_range = torch.zeros(E, device=dev)
        self.since_seen = torch.zeros(E, device=dev)
        self.dropout_left = torch.zeros(E, device=dev)  # sonar
        self.dropout_left_c = torch.zeros(E, device=dev)  # camera
        self.out_time = torch.zeros(E, device=dev)  # seconds the target has been outside the tracking zone
        self.in_zone = torch.zeros(E, dtype=torch.bool, device=dev)
        self.zone_steps = torch.zeros(E, device=dev)
        cc = cfg.curriculum
        lvl0 = cc.fixed_level if cc.fixed_level is not None else cc.start_level
        self.level = torch.full((E,), int(lvl0), dtype=torch.long, device=dev)
        L = LEVELS
        self.lv_vx = torch.tensor([l["vx"] for l in L], device=dev)
        self.lv_vy = torch.tensor([l["vy"] for l in L], device=dev)
        self.lv_vz = torch.tensor([l["vz"] for l in L], device=dev)
        self.lv_wz = torch.tensor([l["wz"] for l in L], device=dev)
        weave_on = 1.0 if cfg.target_weave else 0.0
        self.lv_w = torch.tensor([list(BASE_WEIGHTS) + [l["escape"], weave_on * l["weave"]] for l in L], device=dev)
        self.lv_weave_clear = torch.tensor([l["weave_clear"] for l in L], device=dev)
        self.lv_clutter = torch.tensor([l["clutter"] for l in L], device=dev)
        self.lv_home = torch.tensor([l["home"] for l in L], device=dev)
        self.lv_dropout = torch.tensor([l["dropout"] for l in L], device=dev)
        self.lv_current = torch.tensor([l["current"] for l in L], device=dev)
        self.lv_spawn = torch.tensor([l["spawn"] for l in L], device=dev)
        self.lv_avoid = torch.tensor([l["avoid"] for l in L], device=dev)
        self._scene_difficulty(uniq)
        self.dropout_p = torch.zeros(E, device=dev)
        self.det_clock = torch.zeros(E, device=dev)  # time since the last detector sample (detect_hz)
        self.sensor_out = torch.zeros(E, dtype=torch.long, device=dev)  # this episode: 0 none, 1 sonar, 2 camera out
        self.seen_sonar = torch.zeros(E, dtype=torch.bool, device=dev)
        self.seen_cam = torch.zeros(E, dtype=torch.bool, device=dev)
        self.vis_sonar = torch.zeros(E, dtype=torch.bool, device=dev)
        self.kick_left = torch.zeros(E, device=dev)
        self.kick_acc = torch.zeros(E, 3, device=dev)  # world frame [m/s^2]
        self.kick_cfg = torch.tensor(cfg.kick_levels, device=dev)  # (levels, 2)
        self.vis_cam = torch.zeros(E, dtype=torch.bool, device=dev)
        self.ray_feat = torch.ones(E, self.rays.shape[0], device=dev)
        az = torch.atan2(self.rays[:, 1], self.rays[:, 0]).abs()
        self.ray_blind = (az > math.radians(cfg.actor_ray_fov)) & (self.rays[:, 2].abs() < 0.99) \
            if cfg.actor_ray_fov is not None else torch.zeros(self.rays.shape[0], dtype=torch.bool, device=dev)
        self.min_clear = torch.full((E,), 5.0, device=dev)
        self.collided = torch.zeros(E, dtype=torch.bool, device=dev)
        self.lost = torch.zeros(E, dtype=torch.bool, device=dev)
        self.ep_sums = {}

    def _scene_difficulty(self, uniq):
        """Per-scene difficulty: clutter (fraction of the water volume within 1.5 m of a surface, from the distance
        field) and murkiness (1 / visibility of the scene's water); tiers 0/1/2 by tertiles over the scenes in use."""
        S, dev = len(uniq), self.device
        lo = torch.zeros(S, 3, device=dev)
        hi = torch.zeros(S, 3, device=dev)
        for s_i in range(S):  # water box of each scene (same rule as the per-env bounds)
            e = int((self.scene_idx == s_i).nonzero()[0]) if (self.scene_idx == s_i).any() else None
            if e is not None:
                lo[s_i], hi[s_i] = self.scene_lo[e], self.scene_hi[e]
        g = torch.Generator(device=dev).manual_seed(0)
        pts = lo[:, None] + (hi - lo)[:, None] * torch.rand(S, 4096, 3, device=dev, generator=g)
        clutter = (self.esdf.query(pts, torch.arange(S, device=dev)) < 1.5).float().mean(1)
        wt = torch.zeros(S, dtype=torch.long, device=dev)
        for s_i in range(S):
            m = (self.scene_idx == s_i)
            wt[s_i] = self.scene_water[m][0] if m.any() else -2
        vis_mid = torch.where(wt >= 0, (self.vis_lo[wt.clamp_min(0)] + self.vis_hi[wt.clamp_min(0)]) / 2,
                              torch.where(wt == -1, torch.full_like(clutter, 10.0), torch.full_like(clutter, 6.0)))
        murk = 1.0 / vis_mid
        rank = lambda x: x.argsort().argsort().float() / max(S - 1, 1)  # noqa: E731
        score = 0.6 * rank(clutter) + 0.4 * rank(murk)
        self.scene_clutter, self.scene_score = clutter, score
        self.scene_tier = torch.bucketize(score, torch.quantile(score, torch.tensor([1 / 3, 2 / 3], device=dev)))
        self.env_tier = self.scene_tier[self.scene_idx]

    # ------------------------------------------------------------------------------------------------ helpers
    def _uniform(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, device=self.device, generator=self.gen)

    def _state(self, body):
        pose = body.data.root_link_pose_w
        vel = body.data.root_com_vel_w
        pose = pose.torch if hasattr(pose, "torch") else pose
        vel = vel.torch if hasattr(vel, "torch") else vel
        return pose, vel

    def _local(self):
        pt, vt = self._state(self.tracker)
        pg, vg = self._state(self.target)
        return pt, vt, pg, vg

    # ------------------------------------------------------------------------------------------------ step pieces
    def _forward_cmd(self, a: torch.Tensor) -> torch.Tensor:
        """action_mode "forward": [vx, vz, wz] -> [vx >= -reverse_max, 0, vz, wz] (no strafing, slow reverse only)."""
        vx_min = -self.cfg.reverse_max / self.cfg.action_scale[0]
        return torch.stack([a[:, 0].clamp_min(vx_min), torch.zeros_like(a[:, 0]), a[:, 1], a[:, 2]], -1)

    def _pre_physics_step(self, actions: torch.Tensor):
        E = self.num_envs
        if self.cfg.action_mode == "forward":
            actions = self._forward_cmd(actions)
        self.prev_raw_actions = self.raw_actions.clone()
        self.raw_actions = actions.clone()
        a_new = actions.clamp(-1, 1)
        if self.cfg.action_lpf_hz > 0:  # self.actions still holds the last executed command (0 after a reset)
            k = math.exp(-2.0 * math.pi * self.cfg.action_lpf_hz * self.step_dt)
            a_new = k * self.actions + (1.0 - k) * a_new
        self.actions = a_new
        self.act_abs += self.actions.abs()
        self.act_sat += (actions.abs() > 1.0).float()  # raw sample outside the bounds (clipped)
        self.act_rate += (self.actions - self.prev_raw_actions.clamp(-1, 1)).pow(2)
        self.own_actions = self._own_pending if self._own_pending is not None else self.actions
        self._own_pending = None
        self.cmd[:E] = self.actions * self.action_scale
        if self.cfg.kicks:
            self._update_kicks()
        pg, _ = self._state(self.target)
        yaw = rov_yaw(pg[:, 3:7])
        pt, _ = self._state(self.tracker)
        self.cmd[E:] = self.pilot.step(self.step_dt, pg[:, :3] - self.origins, yaw, self.scene_lo, self.scene_hi, self.dist_fn,
                                       chaser=pt[:, :3] - self.origins)
        self._new_cmd = True

    def set_own_actions(self, actions: torch.Tensor):
        """The acting policy's own action for the coming step, when the env executes a different one (DAgger blend)."""
        actions = actions.to(self.device)
        if self.cfg.action_mode == "forward":
            actions = self._forward_cmd(actions)
        self._own_pending = actions.clamp(-1, 1)

    def _apply_action(self):
        E = self.num_envs
        pt, vt, pg, vg = self._local()
        pose = torch.cat([pt, pg], 0)
        vel = torch.cat([vt, vg], 0)
        F, T = self.vehicles.tick(pose, vel, self.cmd if self._new_cmd else None, self.physics_dt)
        self._new_cmd = False
        if self.cfg.kicks:  # disturbance kicks: an equivalent acceleration on the PhysX body (body-frame force)
            Rt = rov.quat_to_rot(pt[:, 3:7]).transpose(1, 2)
            F = F.clone()
            F[:E] = F[:E] + (Rt @ (rov.MASS * self.kick_acc)[..., None])[..., 0]
        self.vehicles.apply(self.tracker, F[:E], T[:E])
        self.vehicles.apply(self.target, F[E:], T[E:])

    def _perceive(self):
        """Detector -> EKF, ray features, clearance; once per policy step."""
        E, cfg = self.num_envs, self.cfg
        pt, _, pg, _ = self._local()
        p_tr, p_tg = pt[:, :3] - self.origins, pg[:, :3] - self.origins
        R = rov.quat_to_rot(pt[:, 3:7])
        rel = (R.transpose(1, 2) @ (p_tg - p_tr)[..., None])[..., 0]
        los = line_of_sight(self.dist_fn, p_tr, p_tg, cfg.detector.los_samples, cfg.detector.los_margin)
        dc = cfg.detector
        # geometric visibility (field of view, range, line of sight, water visibility; no random misses): supervision
        # targets for the student's perception heads
        self.vis_sonar, self.vis_cam = self._visibility(rel, los, self.cam_range)
        # burst dropouts, independent per sensor
        p_drop = torch.maximum(self.dropout_p, torch.full_like(self.dropout_p, dc.dropout_p)) * (self.step_dt / cfg.reward_ref_dt)
        u = lambda: torch.rand(E, device=self.device, generator=self.gen)  # noqa: E731
        start_s = (self.dropout_left <= 0) & (u() < p_drop)
        start_c = (self.dropout_left_c <= 0) & (u() < p_drop)
        self.dropout_left = torch.where(start_s, self._uniform(E, *dc.dropout_duration), self.dropout_left - self.step_dt)
        self.dropout_left_c = torch.where(start_c, self._uniform(E, *dc.dropout_duration), self.dropout_left_c - self.step_dt)
        det, z, Rm, seen_s, seen_c = self.detector(rel, los & (self.dropout_left <= 0) & (self.sensor_out != 1), self.cam_range, self.gen,
                                                   los_cam=los & (self.dropout_left_c <= 0) & (self.sensor_out != 2),
                                                   el_blind=(self.sensor_out == 2) if cfg.sensor_outage_p > 0 else None)
        if cfg.detect_hz is not None:  # sample-and-hold sensors at detect_hz
            self.det_clock += self.step_dt
            sample = self.det_clock >= 1.0 / cfg.detect_hz - 1e-6
            self.det_clock = torch.where(sample, self.det_clock - 1.0 / cfg.detect_hz, self.det_clock)
            det = det & sample
            seen_s, seen_c = torch.where(sample, seen_s, self.seen_sonar), torch.where(sample, seen_c, self.seen_cam)
        self.seen_sonar, self.seen_cam = seen_s, seen_c
        self.ekf.predict()
        self.ekf.update(z, Rm, p_tr, R, det)
        self.since_seen = torch.where(det, torch.zeros_like(self.since_seen), self.since_seen + self.step_dt)
        Ryaw = yaw_rot(rov_yaw(pt[:, 3:7]))
        self.ray_feat = self.field.rays(p_tr, Ryaw, self.rays, cfg.ray_range) / cfg.ray_range
        if cfg.map_seen_only:
            self._update_seen(p_tr, R)
        # clearance of the tracker box corners + centre
        corners = torch.tensor([[sx * 0.23, sy * 0.29, sz * 0.13] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] + [[0, 0, 0]],
                               device=self.device)
        pts = p_tr[:, None] + torch.einsum("eij,kj->eki", R, corners)
        self.min_clear = self.dist_fn(pts).amin(-1)
        f_tr = self.scene["tracker_contact"].data.net_forces_w_history
        f_tr = f_tr.torch if hasattr(f_tr, "torch") else f_tr
        self.collided = torch.linalg.norm(f_tr.reshape(E, -1, 3), dim=-1).amax(-1) > cfg.contact_threshold
        sd = self.ekf.P[:, :3, :3].diagonal(dim1=1, dim2=2).sum(-1).sqrt()
        far = torch.linalg.norm(p_tg - p_tr, dim=-1) > cfg.max_range
        zc = cfg.zone
        d = torch.linalg.norm(rel, dim=-1)
        az = torch.atan2(rel[:, 1], rel[:, 0]).abs()
        el = torch.asin((rel[:, 2] / d.clamp_min(1e-3)).clamp(-1, 1)).abs()
        self.in_zone = (az <= math.radians(zc.az_half)) & (el <= math.radians(zc.el_half)) & (d >= zc.range[0]) & (d <= zc.range[1])
        self.out_time = torch.where(self.in_zone, torch.zeros_like(self.out_time), self.out_time + self.step_dt)
        self.zone_steps += self.in_zone.float()
        self.lost = ((self.since_seen > cfg.lost_time) & (sd > cfg.lost_sd)) | far | (self.out_time > zc.max_out_time)
        return p_tr, p_tg, R, rel

    def _get_dones(self):
        self._p = self._perceive()
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        # termination reasons of this step, kept after the in-step reset clears collided / lost
        self.term_collided, self.term_lost = self.collided.clone(), self.lost.clone()
        return self.collided | self.lost, time_out

    def _get_rewards(self) -> torch.Tensor:
        rc = self.cfg.rewards
        ks = self.step_dt / self.cfg.reward_ref_dt  # 1 at 10 Hz
        p_tr, p_tg, R, rel = self._p
        logdet = self.ekf.logdet_pos()
        dist = torch.linalg.norm(rel, dim=-1)
        terms = {
            "info": rc.info * (-logdet).clamp(*rc.info_clip),
            "sonar": rc.sonar_bonus * self.seen_sonar.float(),
            "camera": rc.camera_bonus * self.seen_cam.float(),
            "in_zone": rc.in_zone * self.in_zone.float() + rc.out_zone * (~self.in_zone).float(),
            "ideal_range": rc.ideal * self.in_zone.float() * ideal_band(dist, self.cfg.zone),
            "center": rc.center * self.in_zone.float() * (1 - torch.atan2(rel[:, 1], rel[:, 0]).abs() / math.radians(self.cfg.zone.az_half)).clamp_min(0),
            "safety": -rc.safe_w * ((rc.safe_dist - self.min_clear).clamp_min(0) / rc.safe_dist),
            # on the RAW actions: E[a^2] = mu^2 + sigma^2, so a mean drifting past the bounds and a growing std both
            # cost reward (on the clipped actions neither did, and the entropy bonus grew the std without limit)
            "action_rate": -rc.action_rate / ks * (self.raw_actions - self.prev_raw_actions).pow(2).sum(-1),
            "action_mag": -rc.action_mag * self.raw_actions.pow(2).sum(-1),
            "collision": rc.collision * self.collided.float(),
            "lost": rc.lost * self.lost.float(),
        }
        if ks != 1.0:  # dense terms are per reference step; the action-rate term (weight / ks above) already costs a
            # given slew [1/s] the same per second, terminal penalties are per event
            terms = {k: v if k in ("collision", "lost", "action_rate") else v * ks for k, v in terms.items()}
        for k, v in terms.items():
            self.ep_sums[k] = self.ep_sums.get(k, torch.zeros_like(v)) + v
        return sum(terms.values())

    def _get_observations(self):
        cfg = self.cfg
        E = self.num_envs
        pt, vt, pg, vg = self._local()
        p_tr = pt[:, :3] - self.origins
        R = rov.quat_to_rot(pt[:, 3:7])
        Rt = R.transpose(1, 2)
        bel_rel = (Rt @ (self.ekf.x[:, :3] - p_tr)[..., None])[..., 0]
        bel_vel = (Rt @ self.ekf.x[:, 3:6, None])[..., 0]
        Pb = Rt @ self.ekf.P[:, :3, :3] @ R
        bel_sd = Pb.diagonal(dim1=1, dim2=2).clamp_min(1e-6).sqrt()
        n3 = lambda sd: sd * torch.randn(E, 3, device=self.device, generator=self.gen)  # noqa: E731
        v_b = (Rt @ vt[:, :3, None])[..., 0] * self.dvl_scale + n3(cfg.dvl_sd)  # DVL
        w_b = (Rt @ vt[:, 3:, None])[..., 0] + n3(cfg.gyro_sd)
        rpy = rov_rpy(R) + n3(cfg.att_sd)
        rng = torch.linalg.norm(bel_rel, dim=-1, keepdim=True)
        layout = lambda rays: torch.cat([  # noqa: E731
            bel_rel / 5.0, rng / 10.0, bel_vel, torch.cat([bel_sd / 2.0, self.ekf.logdet_pos()[:, None] / 10.0], -1),
            torch.stack([self.seen_sonar.float(), self.seen_cam.float(), (self.since_seen / cfg.lost_time).clamp(max=1.0)], -1),
            torch.cat([v_b, w_b[:, 2:3]], -1), rpy[:, :2],
            rays, self.actions,
            # (keeps the layout of observation_space: 3 + 1 + 3 + 4 + 3 + 4 + 2 + rays + 4)
        ], -1)
        pg_l = pg[:, :3] - self.origins
        true_rel = (Rt @ (pg_l - p_tr)[..., None])[..., 0]
        true_vel = (Rt @ (vg[:, :3] - vt[:, :3])[..., None])[..., 0]
        priv = None
        if cfg.privileged_actor:
            dyaw = rov_yaw(pg[:, 3:7]) - rov_yaw(pt[:, 3:7])
            cur_b = (Rt @ self.vehicles.cur[:E, :, None])[..., 0]
            priv = torch.cat([true_rel / 5.0, true_vel, torch.stack([torch.sin(dyaw), torch.cos(dyaw)], -1), cur_b,
                              self.vis_sonar.float()[:, None], self.vis_cam.float()[:, None]], -1)
        obs = layout(torch.where(self.ray_blind[None], torch.ones_like(self.ray_feat), self.ray_feat))
        full = layout(self.ray_feat) if cfg.actor_ray_fov is not None else obs
        if cfg.privileged_map:
            Ryaw = yaw_rot(rov_yaw(pt[:, 3:7]))
            sdf = self.dist_fn(p_tr[:, None] + torch.einsum("eij,kj->eki", Ryaw, self.map_offs))
            m = torch.cat([self.ray_feat, sdf.clamp(0.0, cfg.map_clip) / cfg.map_clip], -1)
            m_actor = self._seen_only_map(p_tr, Ryaw) if cfg.map_seen_only else m
            self._priv_map = m_actor  # (also the students' "aux_map" target)
            priv_c = m if priv is None else torch.cat([priv, m], -1)
            priv = m_actor if priv is None else torch.cat([priv, m_actor], -1)
        else:
            priv_c = priv
        if priv is not None:
            obs, full = torch.cat([obs, priv], -1), torch.cat([full, priv_c], -1)
        state = torch.cat([full, true_rel / 5.0, true_vel, self.vehicles.current_body(R, slice(0, E)),
                           self.vehicles.privileged(slice(0, E)), self.level[:, None].float() / (len(LEVELS) - 1)], -1)
        out = {"policy": obs, "critic": state}
        if cfg.student_obs:
            out.update(self._student_groups(pt, vt, R, Rt, p_tr, true_rel, true_vel))
            # the teacher's filter state of the target (position, range, velocity, uncertainty, seen flags, time since
            # seen): a function of the detection history, i.e. a target the student's memory can realise
            out["aux_belief"] = obs[:, :14]
        return out

    def _student_groups(self, pt, vt, R, Rt, p_tr, true_rel, true_vel):
        cfg, E = self.cfg, self.num_envs
        n = lambda sd, k: sd * torch.randn(E, k, device=self.device, generator=self.gen)  # noqa: E731
        v_b = (Rt @ vt[:, :3, None])[..., 0] * self.dvl_scale + n(cfg.dvl_sd, 3)
        w_b = (Rt @ vt[:, 3:, None])[..., 0] + n(cfg.gyro_sd, 3)
        rpy = rov_rpy(R) + n(cfg.att_sd, 3)
        # DVL altitude: distance field straight down (scene + obstacles), A50 range
        alt = self.field.rays(p_tr, torch.eye(3, device=self.device).expand(E, 3, 3),
                              torch.tensor([[0.0, 0.0, -1.0]], device=self.device), max_range=50.0, iters=32)[:, :1]
        depth = self.scene_hi[:, 2:3] - p_tr[:, 2:3]
        proprio = [v_b, alt + n(cfg.altitude_sd, 1), w_b, rpy[:, :2], depth + n(cfg.depth_sd, 1)]
        if cfg.student_last_action:
            proprio.append(self.own_actions)
        proprio = torch.cat(proprio, -1)
        vis = torch.stack([self.vis_sonar, self.vis_cam], -1).float()
        rays = self.ray_feat[:, ~self.ray_blind]
        aux = torch.cat([true_rel / 5.0, vis, rays], -1)
        seen = vis.amax(-1, keepdim=True)
        oracle = torch.cat([true_rel / 5.0 * seen, vis, rays], -1)
        # target velocity relative to the tracker (body frame): supervision for the student's motion model while the
        # target is hidden (the teacher's EKF predicts it; an image student has to learn it)
        # the tracker's own true body velocity and the current in the body frame: state-estimation targets
        aux_self = torch.cat([(Rt @ vt[:, :3, None])[..., 0], (Rt @ self.vehicles.cur[:E, :, None])[..., 0]], -1)
        out = {"proprio": proprio, "aux": aux, "oracle": oracle, "aux_vel": true_vel, "aux_self": aux_self,
               "sensor_keep": torch.stack([self.sensor_out != 1, self.sensor_out != 2], -1).float()}
        if cfg.privileged_map:  # the teacher's all-round obstacle map: decoded from the student's memory (aux target)
            out["aux_map"] = self._priv_map
        return out

    # ------------------------------------------------------------------------------------------------ resets
    def _sample_free(self, n, lo, hi, env_ids, clearance, tries=48):
        """n points uniformly in [lo, hi] (n, 3) with distance-field clearance (scene + obstacles); best of ``tries``."""
        cand = lo[:, None] + (hi - lo)[:, None] * torch.rand(n, tries, 3, device=self.device, generator=self.gen)
        d = self.field.query(cand, env_ids)
        ok = d >= torch.as_tensor(clearance, device=self.device).reshape(-1, 1)
        first = torch.where(ok.any(1), ok.float().argmax(1), d.argmax(1))
        return cand[torch.arange(n, device=self.device), first], d.max(1).values

    def _update_curriculum(self, env_ids, ep_len):
        """Move finished envs up / down a level from how their episode went (before the episode buffers reset)."""
        cc = self.cfg.curriculum
        if cc.fixed_level is not None:
            self.level[env_ids] = int(cc.fixed_level)
            return
        if not cc.enabled:
            return
        steps = ep_len.float().clamp_min(1)
        started = ep_len > 0  # skip the initial reset
        frac = self.zone_steps[env_ids] / steps
        failed = self.term_collided[env_ids] | self.term_lost[env_ids] if hasattr(self, "term_collided") else torch.zeros_like(started)
        full = ep_len >= self.max_episode_length - 1
        up = started & full & ~failed & (frac >= cc.promote)
        down = started & (failed | (frac < cc.demote))
        top = len(LEVELS) - 1
        lv = self.level[env_ids] + up.long() - down.long()
        # envs that master the top level are re-spread over all levels (keeps every level in the batch)
        respread = up & (self.level[env_ids] == top)
        lv = torch.where(respread, torch.randint(0, top + 1, lv.shape, device=self.device, generator=self.gen), lv)
        self.level[env_ids] = lv.clamp(0, top)

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device).long()
        ep_len = self.episode_length_buf[env_ids].clone()  # before the base class zeroes it
        super()._reset_idx(env_ids)
        cfg, n = self.cfg, len(env_ids)
        if n == 0:
            return
        if cfg.sensor_outage_p > 0:
            u = torch.rand(n, 2, device=self.device, generator=self.gen)
            self.sensor_out[env_ids] = torch.where(u[:, 0] < cfg.sensor_outage_p, 1 + (u[:, 1] < 0.5).long(), torch.zeros(n, dtype=torch.long, device=self.device))
        if self.ep_sums:
            self.extras["log"] = {f"Episode_Reward/{k}": v[env_ids].mean() / self.max_episode_length_s for k, v in self.ep_sums.items()}
            self.extras["log"].update({"Episode_Termination/collision": self.collided[env_ids].float().mean(),
                                       "Episode_Termination/lost": self.lost[env_ids].float().mean(),
                                       "Track/zone_fraction": (self.zone_steps[env_ids] / ep_len.float().clamp_min(1)).mean(),
                                       "Curriculum/mean_level": self.level.float().mean(),
                                       **{f"Curriculum/level_{k}_frac": (self.level == k).float().mean() for k in range(len(LEVELS))},
                                       **{f"Track/zone_fraction_tier{t}": ((self.zone_steps[env_ids] / ep_len.float().clamp_min(1))[self.env_tier[env_ids] == t]).mean()
                                          for t in range(3) if bool((self.env_tier[env_ids] == t).any())},
                                       "Curriculum/max_level_frac": (self.level == len(LEVELS) - 1).float().mean(),
                                       "Obstacles/active_mean": self.field.active[env_ids].float().sum(-1).mean(),
                                       # (map_seen_only) fraction of the episode's obstacles the sensors saw
                                       "Obstacles/seen_frac": (self.obs_seen[env_ids].float().sum(-1)
                                                               / self.field.active[env_ids].float().sum(-1).clamp_min(1)).mean(),
                                       "Disturb/kick_active_frac": (self.kick_left > 0).float().mean()})
            steps = ep_len.float().clamp_min(1)[:, None]
            for k, name in enumerate(("vx", "vy", "vz", "wz")):
                self.extras["log"][f"Action/abs_{name}"] = (self.act_abs[env_ids, k:k + 1] / steps).mean()
                self.extras["log"][f"Action/sat_{name}"] = (self.act_sat[env_ids, k:k + 1] / steps).mean()
                self.extras["log"][f"Action/rate_{name}"] = (self.act_rate[env_ids, k:k + 1] / steps).mean()
            for v in self.ep_sums.values():
                v[env_ids] = 0
        for t in (self.act_abs, self.act_sat, self.act_rate):
            t[env_ids] = 0
        self._update_curriculum(env_ids, ep_len)
        lo, hi, sidx = self.scene_lo[env_ids], self.scene_hi[env_ids], self.scene_idx[env_ids]
        margin = torch.tensor([0.6, 0.6, 0.5], device=self.device)
        spawn_clear = torch.maximum(self.lv_spawn[self.level[env_ids]], torch.full((n,), cfg.spawn_clearance * 0.8, device=self.device))
        centre = None
        if self.rec_focus is not None:
            f = self.rec_focus[env_ids]
            has = ~torch.isnan(f[:, 0])
            flo, fhi = lo.clone(), hi.clone()
            flo[:, :2] = torch.maximum(lo[:, :2], torch.nan_to_num(f) - self.rec_focus_r)
            fhi[:, :2] = torch.minimum(hi[:, :2], torch.nan_to_num(f) + self.rec_focus_r)
            fhi[:, 2] = torch.minimum(hi[:, 2], lo[:, 2] + 6.0)
            good = has & (fhi > flo + 2 * margin + 0.5).all(1)
            lo, hi = torch.where(good[:, None], flo, lo), torch.where(good[:, None], fhi, hi)
        if cfg.clutter:  # a free point (scene only: the old obstacles are still in the field) to gather obstacles around
            cand = (lo + margin)[:, None] + (hi - lo - 2 * margin)[:, None] * torch.rand(n, 32, 3, device=self.device, generator=self.gen)
            d = self.esdf.query(cand, sidx)
            centre = cand[torch.arange(n, device=self.device), (d >= 1.5).float().argmax(1)]
        if self.obs_bodies:  # this episode's obstacles first, so that the spawn points avoid them
            pos, quat = place(self.field, cfg.obstacles, env_ids, self.env_kind[env_ids], self.level[env_ids], lo, hi, self.gen,
                              center=centre, local_frac=self.lv_clutter[self.level[env_ids]] if centre is not None else None)
            o = self.origins[env_ids]
            for k, body in enumerate(self.obs_bodies):
                body.write_root_pose_to_sim_index(root_pose=torch.cat([pos[:, k] + o, quat[:, k]], -1), env_ids=env_ids)
        if centre is not None:  # start inside the clutter
            p_tr, _ = self._sample_free(n, torch.maximum(lo + margin, centre - 2.5), torch.minimum(hi - margin, centre + 2.5),
                                        env_ids, spawn_clear)
        else:
            p_tr, _ = self._sample_free(n, lo + margin, hi - margin, env_ids, spawn_clear)
        yaw_tr = self._uniform(n, -math.pi, math.pi)
        # target ahead of the tracker within range / bearing; resample a few times for clearance + line of sight
        best = p_tr.clone()
        ok_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        for _ in range(8):
            r = self._uniform(n, *cfg.target_spawn_range)
            b = yaw_tr + self._uniform(n, -1, 1) * math.radians(cfg.target_spawn_bearing)
            el = self._uniform(n, -0.15, 0.15)  # inside the sonar's +-10 deg beam
            cand = p_tr + torch.stack([r * torch.cos(b) * torch.cos(el), r * torch.sin(b) * torch.cos(el), r * torch.sin(el)], -1)
            cand = torch.minimum(torch.maximum(cand, lo + margin), hi - margin)
            d = self.field.query(cand[:, None], env_ids)[:, 0]
            los = line_of_sight(lambda q: self.field.query(q, env_ids), p_tr, cand, cfg.detector.los_samples, cfg.detector.los_margin)
            ok = (d >= torch.minimum(spawn_clear, torch.full_like(spawn_clear, 1.5))) & los & ~ok_any
            best = torch.where(ok[:, None], cand, best)
            ok_any |= ok
        p_tg = torch.where(ok_any[:, None], best, p_tr + torch.stack([torch.cos(yaw_tr), torch.sin(yaw_tr), torch.zeros_like(yaw_tr)], -1) * 1.5)
        yaw_tg = self._uniform(n, -math.pi, math.pi)
        o = self.origins[env_ids]
        for body, p, y in ((self.tracker, p_tr, yaw_tr), (self.target, p_tg, yaw_tg)):
            pose = torch.cat([p + o, torch.zeros(n, 2, device=self.device), torch.sin(y / 2)[:, None], torch.cos(y / 2)[:, None]], -1)
            body.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            body.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids)
        cr = self.current_range[env_ids]
        cur = (cr[:, 0] + (cr[:, 1] - cr[:, 0]) * torch.rand(n, device=self.device, generator=self.gen)) * self.lv_current[self.level[env_ids]]
        both = torch.cat([env_ids, env_ids + self.num_envs])
        self.vehicles.reset(both, current_speed=torch.cat([cur, cur]), z_now=torch.cat([p_tr[:, 2] + o[:, 2], p_tg[:, 2] + o[:, 2]]))
        vc, E2 = self.vehicles, self.num_envs  # both vehicles of an env are in the same water: share the current
        vc.cur_mean[env_ids + E2], vc.cur[env_ids + E2], vc.cur_tau[env_ids + E2] = vc.cur_mean[env_ids], vc.cur[env_ids], vc.cur_tau[env_ids]
        self.dvl_scale[env_ids] = 1 + cfg.dvl_scale * (2 * torch.rand(n, 3, device=self.device, generator=self.gen) - 1)
        lv = self.level[env_ids]
        self.pilot.set_difficulty(env_ids, self.lv_vx[lv], self.lv_vy[lv], self.lv_vz[lv], self.lv_wz[lv], self.lv_w[lv], self.lv_avoid[lv],
                                  self.lv_weave_clear[lv])
        self.dropout_p[env_ids] = self.lv_dropout[lv]
        if centre is not None:
            self.pilot.set_home(env_ids, centre, self.lv_home[lv])
        self.pilot.reset(env_ids, self.scene_lo, self.scene_hi)  # full (E, 3) bounds, indexed inside
        self.ekf.reset(env_ids, p_tg + 0.3 * torch.randn(n, 3, device=self.device, generator=self.gen), 0.5)
        sw = self.scene_water[env_ids]
        pick_pool = self.pool_types[torch.randint(0, 2, (n,), device=self.device, generator=self.gen)]
        pick_sea = self.seabed_types[torch.randint(0, len(self.seabed_types), (n,), device=self.device, generator=self.gen)]
        wt = torch.where(sw >= 0, sw, torch.where(sw == -1, pick_pool, pick_sea))
        self.water_type[env_ids] = wt
        self.clarity[env_ids] = self._uniform(n, *cfg.clarity)
        vis = self.vis_lo[wt] + (self.vis_hi[wt] - self.vis_lo[wt]) * torch.rand(n, device=self.device, generator=self.gen)
        self.cam_range[env_ids] = vis / self.clarity[env_ids]
        self.since_seen[env_ids] = 0
        self.dropout_left[env_ids] = 0
        self.det_clock[env_ids] = 1.0 / self.cfg.detect_hz if self.cfg.detect_hz else 0.0  # sample on the first step
        self.dropout_left_c[env_ids] = 0
        self.actions[env_ids] = 0
        self.raw_actions[env_ids] = 0
        self.prev_raw_actions[env_ids] = 0
        self.own_actions[env_ids] = 0
        self.cmd[env_ids] = 0
        self.cmd[env_ids + self.num_envs] = 0
        self.collided[env_ids] = False
        self.lost[env_ids] = False
        self.out_time[env_ids] = 0
        self.kick_left[env_ids] = 0
        self.kick_acc[env_ids] = 0
        self._refresh_geometry(env_ids)
        self.zone_steps[env_ids] = 0


def ideal_band(d: torch.Tensor, zc: TrackZoneCfg) -> torch.Tensor:
    """1 inside the ideal range band, linear down to 0 at the zone's range limits."""
    lo, hi = zc.range
    a, b = zc.ideal
    up = ((d - lo) / max(a - lo, 1e-6)).clamp(0, 1)
    down = ((hi - d) / max(hi - b, 1e-6)).clamp(0, 1)
    return torch.minimum(up, down)


def rov_yaw(q: torch.Tensor) -> torch.Tensor:
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rov_rpy(R: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.atan2(R[:, 2, 1], R[:, 2, 2]), torch.asin((-R[:, 2, 0]).clamp(-1, 1)), torch.atan2(R[:, 1, 0], R[:, 0, 0])], -1)


def yaw_rot(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(-1, 3, 3)


gym.register(id="UTracker-Track3D-v0", entry_point=f"{__name__}:Track3DEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:Track3DEnvCfg"})
