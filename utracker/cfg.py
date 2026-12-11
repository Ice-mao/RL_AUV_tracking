"""Configuration dataclasses for the batched AUV target-tracking task.

Defaults follow MATO's 10 Hz planar setup (configs/env/2d_training_10hz_nocbf.yaml)
and the HoloOcean scenario used in UTracker (sensor range, FOV, KF noise).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class DynamicsCfg:
    """BlueROV2 Heavy planar (surge, sway, yaw) Fossen model.

    Rigid-body, added-mass and damping coefficients are from von Benzon et al.,
    "An Open-Source Benchmark Simulator: Control of a BlueROV2 Underwater Robot", JMSE 2022.
    """

    mass: float = 13.5
    iz: float = 0.37
    x_udot: float = 6.36
    y_vdot: float = 7.12
    n_rdot: float = 0.222
    x_u: float = 13.7
    y_v: float = 0.0
    n_r: float = 0.0
    x_uu: float = 141.0
    y_vv: float = 217.0
    n_rr: float = 1.5
    # Generalized force limits (4 vectored T200 thrusters at 45 deg).
    tau_max: tuple[float, float, float] = (120.0, 120.0, 30.0)
    # Velocity-tracking controller gain (1/s), applied after feedback linearization.
    vel_kp: tuple[float, float, float] = (4.0, 4.0, 6.0)


@dataclass
class TargetCfg:
    speed_range: tuple[float, float] = (0.15, 0.45)
    goal_tolerance: float = 1.0
    goal_timeout_s: float = 30.0
    heading_gain: float = 1.5
    avoid_radius: float = 2.0
    radius: float = 0.35  # collision footprint of the target vehicle


@dataclass
class SensorCfg:
    """Synthetic target detector used to drive the teacher's KF belief (as in UTracker/MATO)."""

    range: float = 4.0
    fov_deg: float = 100.0
    range_sd: float = 0.2
    bearing_sd: float = 0.01


@dataclass
class ObstacleCfg:
    num: int = 6
    radius_range: tuple[float, float] = (0.5, 1.5)
    num_rays: int = 48  # rangefinder rays, reduced to ESDF sectors
    num_sectors: int = 16
    ray_range: float = 5.0


@dataclass
class RewardCfg:
    c_info: float = 0.2  # weight on -log det(Sigma_pos)
    info_clip: tuple[float, float] = (-10.0, 6.0)
    tracking_bonus: float = 0.5
    safe_clearance: float = 1.0
    clearance_coef: float = 0.5
    collision_reward: float = -20.0
    action_rate_coef: float = 0.05


@dataclass
class TrackingEnvCfg:
    num_envs: int = 4096
    device: str = "cuda"
    seed: int = 0

    control_dt: float = 0.1
    physics_substeps: int = 2
    max_episode_steps: int = 400

    world_half_extent: float = 20.0
    spawn_dist_range: tuple[float, float] = (1.0, 4.0)
    spawn_bearing_range: tuple[float, float] = (-0.628, 0.628)
    belief_offset_range: tuple[float, float] = (0.0, 2.0)
    margin_obstacle: float = 0.5
    margin_target: float = 0.6
    margin_wall: float = 1.0

    # Action: normalized [surge, yaw-rate] in [-1, 1], scaled below.
    action_scale: tuple[float, float] = (1.0, 0.5)
    surge_min: float = -0.3  # fraction of action_scale[0] allowed when reversing

    # Constant-velocity KF.
    kf_q: float = 0.5
    kf_init_cov: float = 50.0

    # Uniform ocean current magnitude range (m/s), per episode.
    current_range: tuple[float, float] = (0.0, 0.2)

    dynamics: DynamicsCfg = field(default_factory=DynamicsCfg)
    target: TargetCfg = field(default_factory=TargetCfg)
    sensor: SensorCfg = field(default_factory=SensorCfg)
    obstacles: ObstacleCfg = field(default_factory=ObstacleCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)

    def to_dict(self) -> dict:
        return asdict(self)
