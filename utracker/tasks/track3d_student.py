"""Student environment: the Track3D task with the real vehicle's sensors rendered, for teacher-student distillation.

Sensors (both on the front of the BlueROV2 skid, as on the lab vehicle):
  - Oculus M750d imaging sonar in its 750 kHz mode: 130 deg x 20 deg, range set to 6 m (pool tracking at a 1.5-2 m
    stand-off; the wide fan keeps the target and the obstacles around it in view, the 20 deg vertical beam matches the
    track zone's +-10 deg; at 10 m the target filled only the first ~20 of 128 range rows). 512 beams on the device;
    rendered with 256 beams and 4 cm range bins (OceanSim physical model, utracker.sim.sonar) and fed to the student as
    a 128 x 128 polar image. The sonar camera requests
    simple_shading_constant_diffuse instead of rgb: its render product runs in RTX Minimal mode, which leaves the
    sonar inputs pixel-identical and saves ~4 GB at 512 envs (measured: 21.9 -> 17.5 GB with a 128 x 96 camera).
  - ZED2 left camera behind a flat port: 110 deg in air -> ~94 deg horizontal in water (2 atan(tan 55 / 1.333)), 16:9,
    fed as 128 x 72 RGB after the underwater image formation of the episode's water (utracker.sim.uw_camera).
  Mount poses are estimates from a photo of the vehicle (sonar centred low at the front, ZED2 low on the starboard side
  of it); replace them with measured values when available.
Per-episode randomization: sonar gain / noise floor / gamma, camera exposure / white balance / sensor noise; motion
blur from the yaw rate. Timing (utracker.sim.sensor_timing): each input stream (sonar, camera, DVL, IMU + depth) has
its own update rate, latency and dropped updates, drawn per episode.

Observation groups: "policy" (the teacher's 74-d observation, sensor-aligned rays), "critic" (privileged), and for the
student "sonar" (E, 1, 128, 128), "rgb" (E, 3, 72, 128) as uint8, "proprio" (E, 14) = DVL velocity (3) + altitude,
gyro (3), roll / pitch, depth, last action (4), and "aux" (E, 22) supervision targets = true target offset (3, /5 m),
geometrically visible to sonar / camera (field of view, range, line of sight, water visibility; no random misses), and
the 17 sensor-aligned distance rays.
"""

from __future__ import annotations

import math

import gymnasium as gym
import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import convert_camera_frame_orientation_convention, quat_from_euler_xyz
from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

from ..sim import rov
from ..sim.assets import vehicle_box
from ..sim.sensor_timing import SensorStream
from ..sim.sonar import ImagingSonar, SonarCfg
from ..sim.uw_camera import sample_extras, uw_render, water_from_types
from .track3d import WATER_NAMES, Track3DEnv, Track3DEnvCfg


@configclass
class StudentSensorsCfg:
    # Oculus M750d, 750 kHz mode
    sonar_hfov: float = 130.0
    sonar_vfov: float = 20.0
    sonar_range: tuple = (0.2, 6.0)  # range setting: the target sits at 1.5-2 m; 6 m covers obstacle avoidance
    sonar_range_res: float = 0.04
    sonar_beams: int = 256
    sonar_render_width: int = 256
    sonar_out: tuple = (128, 128)  # (range bins, beams) given to the student: 4.5 cm x ~1 deg
    sonar_pos: tuple = (0.25, 0.03, -0.12)  # body frame (x fwd, y left, z up) [m], low and centred at the front
    # image-formation model the sonar frames are rendered with (model-swap experiments: students of one teacher under
    # different sonar models): "physical" = the calibrated chain (default), "oceansim" = OceanSim's model (per-row
    # normalization, its two noise terms; the per-episode gain / noise / gamma draws do not apply), "geom" = the physical
    # model without its stochastic parts (ImagingSonar noise=False: no speckle, reverberation or receiver noise; beam
    # and pulse response, TVG and display stay), the "geometry only" model of the fidelity comparison, "physrn" = the
    # calibrated chain with OceanSim's row normalization of the echo power (SonarCfg.row_norm = 0.5), all else equal
    sonar_image_model: str = "physical"
    sonar_rpy: tuple = (0.0, 0.0, 0.0)  # [deg]; level: a same-depth target 2 m ahead sits ~+4 deg in the 20 deg beam
    sonar_gain_db: tuple = (10.0, 18.0)  # per episode (UATD fit: 14 dB)
    sonar_noise_db: tuple = (-62.0, -52.0)  # (UATD fit: -56 dB); wider ranges let the noise floor bury the echoes
    # grey speckle floor and boresight streak of real Oculus images, fitted to RGBS50's pool sequences with
    # sim_eval/sonar_realism_check.py (real: background median 17/255, speckle contrast 0.29, streak ratio 1.8, flat
    # in range; sim at gamma 0.55 / volume -35 dB / streak 2.0 matches), randomized around the fit
    sonar_gamma: tuple = (0.45, 0.9)
    sonar_volume_db: tuple = (-37.0, -28.0)
    sonar_streak: tuple = (0.5, 3.0)
    # sim-to-real artifacts (utracker.sim.sonar S2R_KEYS; off unless sonar_s2r), per episode: echo strength of the
    # target (aspect, material: its 1.8 label is a guess) and of the scene vs their labels, per-frame target
    # scintillation, beam / pulse of the device mode and platform motion, surface / bottom multipath, near-field TVG
    # shortfall and ring-down, interference rings, multi-look speckle (RGBS50 frames: echoes well below saturation,
    # finer speckle than single-look; sim_eval/sonar_s2r_calib.py)
    sonar_s2r: bool = False
    s2r_target_db: tuple = (-12.0, 0.0)
    s2r_scene_db: tuple = (-10.0, 0.0)
    s2r_scint_db: float = 2.0  # std per frame
    s2r_beam_width: tuple = (0.8, 1.8)  # deg (device: 1)
    s2r_sidelobe_db: tuple = (-32.0, -20.0)
    s2r_pulse_res: tuple = (0.03, 0.08)  # m
    s2r_looks: tuple = (0.5, 4.49)  # rounded: 1-4
    s2r_multipath_p: float = 0.5  # episodes with a multipath ghost, off the surface or the bottom (half each)
    s2r_multipath_db: tuple = (-12.0, -3.0)
    s2r_near_r0: tuple = (0.0, 0.6)  # m
    s2r_ringdown_db: tuple = (-50.0, -25.0)
    s2r_ringdown_range: tuple = (0.1, 0.4)  # m
    s2r_ring_p: tuple = (0.0, 0.3)
    s2r_ring_db: tuple = (3.0, 15.0)
    # camera: video compression of the tether link (JPEG quality per episode), port / focus blur, tone curve
    cam_s2r: bool = False
    s2r_jpeg_q: tuple = (40, 95)
    s2r_blur_px: tuple = (0.0, 1.2)  # Gaussian sigma at 128 px width
    s2r_cam_gamma: tuple = (0.8, 1.25)
    # ZED2 left camera behind a flat port
    cam_hfov: float = 94.0
    cam_w: int = 128
    cam_h: int = 72
    cam_pos: tuple = (0.24, -0.06, -0.11)  # left lens of a ZED2 mounted low on the starboard side
    cam_rpy: tuple = (0.0, 0.0, 0.0)
    cam_exposure_gain: tuple = (0.7, 1.3)
    cam_wb: float = 0.1  # +- per channel
    cam_shot_noise: tuple = (0.0005, 0.003)  # variance per unit intensity
    cam_read_noise: tuple = (0.002, 0.01)  # std
    cam_exposure_s: tuple = (0.005, 0.02)  # for motion blur from the yaw rate
    # RTX anti-aliasing for both cameras (None: the renderer default)
    rtx_aa: str | None = None  # "Off" | "FXAA" | "DLSS" | "TAA" | "DLAA"
    # token grids of the student's attention fusion (stride-8 features): the "attn_target" group marks the target's
    # footprint on them, delivered with the frames' timing (supervision / evaluation of where the attention looks)
    attn_tokens_sonar: tuple = (16, 16)  # (range rows near -> far, beams right -> left)
    attn_tokens_cam: tuple = (9, 16)
    # sensor-configuration randomisation (position-encoding experiments): per episode the student's images are a window
    # of the rendered ones, resampled to the full size: a camera with a narrower / shifted field of view (zoom = kept
    # fraction of width and height) and a sonar on a shorter range setting with a narrower / shifted sector. The window
    # (camera x0 x1 y0 y1; sonar rows r0 r1, near -> far, and columns c0 c1; fractions of the rendered image) is the
    # obs group "sensor_geom"; the target-token and scene labels and the visibility flags follow it. geom_shift: part of
    # the free margin the window centre may move over. geom_fixed: one window for every env (evaluation at a configuration)
    geom_rand: bool = False
    geom_cam_zoom: tuple = (0.75, 1.0)
    geom_sonar_rmax: tuple = (3.5, 6.0)  # [m]
    geom_sonar_hfov: tuple = (90.0, 130.0)  # [deg]
    geom_shift: float = 0.5
    geom_fixed: tuple | None = None
    # mount-pose randomisation (extrinsics): per episode the mount pose of each sensor is drawn around its nominal one,
    # independently for the sonar and the camera: position +- mount_pos_jitter [m] per body axis, roll / pitch / yaw
    # +- mount_rpy_jitter [deg]. The rendered images and the target-token labels follow the drawn pose (the camera prims
    # are moved); the policy and the coordinate tags are not told, as with an unknown mounting / calibration error. The
    # synthetic detectors and visibility flags keep the nominal geometry. 0: off (and no random numbers are drawn).
    mount_pos_jitter: float = 0.0
    mount_rpy_jitter: float = 0.0
    rtx_dlss_mode: int | None = None  # 0 performance, 1 balanced, 2 quality, 3 auto
    # timing, per episode and stream (utracker.sim.sensor_timing): update rate [Hz] (below the 10 Hz policy rate the
    # same sample repeats), latency in policy steps ~ U{lo..hi} as in the SRU task, dropped updates
    sonar_rate: tuple | None = (6.0, 15.0)  # M750d ping rate at the 6 m range, through the driver
    cam_rate: tuple | None = (10.0, 15.0)  # ZED2 at 15 fps
    dvl_rate: tuple | None = (4.0, 15.0)  # A50 velocity / altitude
    sonar_delay: tuple = (0, 2)  # 0-0.2 s
    cam_delay: tuple = (0, 2)
    dvl_delay: tuple = (0, 1)
    imu_delay: tuple = (0, 1)  # gyro, attitude, depth
    frame_drop_p: float = 0.02


def student_detectors(cfg: Track3DEnvCfg, s: StudentSensorsCfg | None = None):
    """The teacher's synthetic detectors with the student sensors' fields of view and the sonar range setting."""
    s = s or StudentSensorsCfg()
    cfg.detector.sonar_range = (0.3, s.sonar_range[1])
    cfg.detector.sonar_hfov, cfg.detector.sonar_vfov = s.sonar_hfov, s.sonar_vfov
    cfg.detector.cam_hfov = s.cam_hfov
    cfg.detector.cam_vfov = math.degrees(2 * math.atan(math.tan(math.radians(s.cam_hfov) / 2) * s.cam_h / s.cam_w))


def legacy_timing(s: StudentSensorsCfg):
    """The timing of the runs before the per-stream model: 0-1 step image latency, 2 % repeated frames."""
    s.sonar_rate = s.cam_rate = s.dvl_rate = None
    s.sonar_delay = s.cam_delay = (0, 1)
    s.dvl_delay = s.imu_delay = (0, 0)


@configclass
class Track3DStudentEnvCfg(Track3DEnvCfg):
    sensors: StudentSensorsCfg = StudentSensorsCfg()
    collision_only_scenes: bool = False  # the sensors need the visual scenes
    tracker_visible: bool = False  # only the target's mesh is rendered (videos turn the tracker back on)
    actor_ray_fov: float | None = 65.0  # the teacher's (v7) sensor-aligned rays
    student_obs: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 512
        student_detectors(self, self.sensors)


def _quat(rpy_deg):
    q = quat_from_euler_xyz(*(torch.tensor([math.radians(v)]) for v in rpy_deg))[0]
    return tuple(float(v) for v in q)


class Track3DStudentEnv(Track3DEnv):
    cfg: Track3DStudentEnvCfg

    def _add_sensors(self, cfg: Track3DStudentEnvCfg):
        s = cfg.sensors
        self.target_box = vehicle_box(cfg.target_usd or cfg.vehicle_usd)  # (x, y, z) envelope [m]: target-token boxes
        assert s.sonar_image_model in ("physical", "oceansim", "geom", "physrn"), s.sonar_image_model
        self.sonar_cfg = SonarCfg(model="oceansim" if s.sonar_image_model == "oceansim" else "physical",
                                  row_norm=0.5 if s.sonar_image_model == "physrn" else 0.0,
                                  hfov=s.sonar_hfov, vfov=s.sonar_vfov, range_min=s.sonar_range[0], range_max=s.sonar_range[1],
                                  range_res=s.sonar_range_res, num_beams=s.sonar_beams, render_width=s.sonar_render_width)
        rtx = IsaacRtxRendererGlobalSettingsCfg(ambient_light_intensity=0.0, antialiasing_mode=s.rtx_aa,
                                                dlss_mode=s.rtx_dlss_mode)  # one settings object for both cameras
        self._rtx_settings = rtx
        sc = self.sonar_cfg
        # update_latest_camera_pose: the sonar model rotates the pixel rays into the world frame with the sensor's
        # orientation to get the incidence angle on the (world-frame) normals; without it Isaac Lab keeps the spawn
        # pose in data.quat_w_world and every surface's brightness was computed for a sonar facing world +x
        cfg.scene.sonar = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Tracker/Sonar", update_period=0, update_latest_camera_pose=True,
            offset=CameraCfg.OffsetCfg(pos=s.sonar_pos, rot=_quat(s.sonar_rpy), convention="world"),
            data_types=["distance_to_camera", "normals", "semantic_segmentation", "simple_shading_constant_diffuse"],
            width=sc.render_width, height=sc.render_height,
            spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=sc.camera_aperture()[1],
                                             clipping_range=(sc.range_min, sc.range_max)),
            renderer_cfg=IsaacRtxRendererCfg(colorize_semantic_segmentation=False, global_settings=rtx))
        cfg.scene.cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Tracker/Cam", update_period=0, update_latest_camera_pose=True,
            offset=CameraCfg.OffsetCfg(pos=s.cam_pos, rot=_quat(s.cam_rpy), convention="world"),
            data_types=["rgb", "distance_to_camera"], width=s.cam_w, height=s.cam_h,
            spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=2 * 10.0 * math.tan(math.radians(s.cam_hfov / 2)),
                                             clipping_range=(0.05, 60.0)),
            renderer_cfg=IsaacRtxRendererCfg(global_settings=rtx))

    # ------------------------------------------------------------------------------------------------ setup
    def _init_buffers(self):
        super()._init_buffers()
        E, dev, s = self.num_envs, self.device, self.cfg.sensors
        self.sonar_model = ImagingSonar(self.sonar_cfg, dev)
        self._refl_ids = {}  # semantic id -> reflectivity, grown as ids appear (the info only lists ids in view)
        self._tgt_ids = set()  # semantic ids of the target vehicle (class "target_rov")
        self._refl_keys = torch.zeros(1, dtype=torch.int64, device=dev)
        self._refl_vals = torch.ones(1, device=dev)
        self._tgt_vals = torch.zeros(1, dtype=torch.bool, device=dev)
        z = lambda *sh: torch.zeros(*sh, device=dev)  # noqa: E731
        self.s_gain, self.s_noise, self.s_gamma, self.s_vol, self.s_streak = z(E), z(E), z(E), z(E), z(E)
        from ..sim.sonar import S2R_KEYS

        self.s_art = {k: z(E) for k in S2R_KEYS + ("target_db", "scene_db", "ghost_src", "ghost_on")} if s.sonar_s2r else None
        self.c_art = {"jpeg_q": z(E), "blur": z(E), "gamma": torch.ones(E, device=dev)} if s.cam_s2r else None
        self.c_gain, self.c_wb, self.c_shot, self.c_read, self.c_exp = z(E), torch.ones(E, 3, device=dev), z(E), z(E), z(E)
        self.water = torch.zeros(E, 3, 3, device=dev)
        self.extras_cam = {"snow_density": z(E), "snow_gain": z(E), "vignette": z(E)}
        self._geom = s.geom_rand or s.geom_fixed is not None
        self.g_win = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], device=dev).repeat(E, 1)
        self._mount = s.mount_pos_jitter > 0 or s.mount_rpy_jitter > 0
        self.m_dpos = {k: z(E, 3) for k in ("sonar", "cam")}  # this episode's mount offsets [m], body frame
        self.m_drpy = {k: z(E, 3) for k in ("sonar", "cam")}  # [deg]
        self._mount_dirty = torch.zeros(E, dtype=torch.bool, device=dev)  # drawn but not yet written to the prims
        # the student's sensor pipeline runs once per render (its decision steps when control is faster, see
        # _get_observations); latencies are given in such 0.1 s steps
        dt_s = max(self.step_dt, self.cfg.sim.dt * self.cfg.sim.render_interval)
        st = lambda shape, dtype, rate, delay, drop=0.0, extra=None: SensorStream(E, shape, dtype, dev, dt_s, rate, delay, drop,  # noqa: E731
                                                                                 self.gen, extra)
        self._frame = None  # last synthesized images
        self._student_cache = None
        self._stale = torch.ones(E, dtype=torch.bool, device=dev)  # reset since the last render: blank frames
        ns, nc = s.attn_tokens_sonar[0] * s.attn_tokens_sonar[1], s.attn_tokens_cam[0] * s.attn_tokens_cam[1]
        self.streams = {  # the image streams carry the target's token footprint along (same holds / drops / latency)
            "sonar": st((1, *s.sonar_out), torch.uint8, s.sonar_rate, s.sonar_delay, s.frame_drop_p, ((2 * ns,), torch.float32)),
            "rgb": st((3, s.cam_h, s.cam_w), torch.uint8, s.cam_rate, s.cam_delay, s.frame_drop_p, ((2 * nc,), torch.float32)),
            "dvl": st((4,), torch.float32, s.dvl_rate, s.dvl_delay),  # proprio[0:4]: velocity, altitude
            "imu": st((6,), torch.float32, None, s.imu_delay),  # proprio[4:10]: gyro, roll / pitch, depth
        }
        self._sample_sensor_params(torch.arange(E, device=dev))

    def _sample_sensor_params(self, ids):
        s, n = self.cfg.sensors, len(ids)
        u = lambda lo, hi, *sh: lo + (hi - lo) * torch.rand(n, *sh, device=self.device, generator=self.gen)  # noqa: E731
        self.s_gain[ids], self.s_noise[ids], self.s_gamma[ids] = u(*s.sonar_gain_db), u(*s.sonar_noise_db), u(*s.sonar_gamma)
        self.s_vol[ids], self.s_streak[ids] = u(*s.sonar_volume_db), u(*s.sonar_streak)
        if self.s_art is not None:  # drawn only when on: the nominal env's random stream stays as before
            a = self.s_art
            for k, rng in (("target_db", s.s2r_target_db), ("scene_db", s.s2r_scene_db), ("beam_width", s.s2r_beam_width),
                           ("sidelobe_db", s.s2r_sidelobe_db), ("pulse_res", s.s2r_pulse_res), ("ghost_db", s.s2r_multipath_db),
                           ("near_r0", s.s2r_near_r0), ("ringdown_db", s.s2r_ringdown_db),
                           ("ringdown_range", s.s2r_ringdown_range), ("ring_p", s.s2r_ring_p), ("ring_db", s.s2r_ring_db),
                           ("looks", s.s2r_looks)):
                a[k][ids] = u(*rng)
            a["ghost_on"][ids] = (u(0.0, 1.0) < s.s2r_multipath_p).float()
            a["ghost_src"][ids] = (u(0.0, 1.0) < 0.5).float()  # 1: water surface, 0: bottom
        if self.c_art is not None:
            self.c_art["jpeg_q"][ids] = u(*s.s2r_jpeg_q)
            self.c_art["blur"][ids] = u(*s.s2r_blur_px)
            self.c_art["gamma"][ids] = u(*s.s2r_cam_gamma)
        self.c_gain[ids] = u(*s.cam_exposure_gain)
        self.c_wb[ids] = u(1 - s.cam_wb, 1 + s.cam_wb, 3)
        self.c_shot[ids], self.c_read[ids], self.c_exp[ids] = u(*s.cam_shot_noise), u(*s.cam_read_noise), u(*s.cam_exposure_s)
        for stream in self.streams.values():
            stream.reset(ids)
        types = [WATER_NAMES[i] for i in self.water_type[ids].tolist()]
        self.water[ids] = water_from_types(types, self.device, self.gen, clarity_values=self.clarity[ids])
        ex = sample_extras(n, self.device, self.gen)
        for k, v in ex.items():
            self.extras_cam[k][ids] = v
        if s.geom_fixed is not None:
            self.g_win[ids] = torch.tensor(s.geom_fixed, dtype=torch.float32, device=self.device)
        elif s.geom_rand:  # drawn last: the other draws keep their random stream
            off = lambda free: free / 2 + (u(0.0, 1.0) - 0.5) * free * s.geom_shift  # noqa: E731 (window start)
            zc = u(*s.geom_cam_zoom)
            x0, y0 = off(1 - zc), off(1 - zc)
            r1 = (u(*s.geom_sonar_rmax) - s.sonar_range[0]) / (s.sonar_range[1] - s.sonar_range[0])
            wc = u(*s.geom_sonar_hfov) / s.sonar_hfov
            c0 = off(1 - wc)
            self.g_win[ids] = torch.stack([x0, x0 + zc, y0, y0 + zc, torch.zeros_like(r1), r1, c0, c0 + wc], -1)
        if self._mount:  # drawn after everything else: the other draws keep their random stream
            for k in ("sonar", "cam"):
                self.m_dpos[k][ids] = u(-s.mount_pos_jitter, s.mount_pos_jitter, 3)
                self.m_drpy[k][ids] = u(-s.mount_rpy_jitter, s.mount_rpy_jitter, 3)
            self._mount_dirty[ids] = True
            self._apply_mounts()

    def _apply_mounts(self):
        """Write the drawn mount poses of the envs marked dirty to the local poses of the sonar and camera prims (children
        of the vehicle body). Does nothing before the sensors exist; _render_sensors calls it again."""
        ids = self._mount_dirty.nonzero()[:, 0]
        if not len(ids) or any(getattr(self.scene[k], "_view", None) is None for k in ("sonar", "cam")):
            return
        import warp as wp

        s = self.cfg.sensors
        for k, pos0, rpy0 in (("sonar", s.sonar_pos, s.sonar_rpy), ("cam", s.cam_pos, s.cam_rpy)):
            cam = self.scene[k]
            pos = (torch.tensor(pos0, device=self.device) + self.m_dpos[k][ids]).float().contiguous()
            rpy = torch.deg2rad(torch.tensor(rpy0, device=self.device) + self.m_drpy[k][ids])
            q = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])  # sensor frame: x forward, z up
            q = convert_camera_frame_orientation_convention(q, origin="world", target="opengl").float().contiguous()
            with cam._view.xform_local_space_writer() as writer:
                writer.set_poses(wp.from_torch(pos, dtype=wp.vec3f), wp.from_torch(q, dtype=wp.vec4f), cam._resolve_env_ids_wp(ids))
        self._mount_dirty[ids] = False

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device).long()
        if len(env_ids) and hasattr(self, "s_gain"):
            self._sample_sensor_params(env_ids)  # after the base reset drew this episode's water type and clarity
        if len(env_ids) and hasattr(self, "_stale"):
            self._stale[env_ids] = True

    # ------------------------------------------------------------------------------------------------ sensors
    def _reflectivity(self, seg: torch.Tensor) -> torch.Tensor:
        info = self.scene["sonar"].data.info["semantic_segmentation"]
        new = False
        for k, labels in (info or {}).get("idToLabels", {}).items():
            k = k.strip()
            if k.startswith("("):  # "(r, g, b, a)": the segmentation values are these bytes packed into an int32
                r, g, b, a = (int(x) for x in k.strip("()").split(","))
                code = r | (g << 8) | (b << 16) | (a << 24)
                code = code - (1 << 32) if code >= (1 << 31) else code
            else:
                code = int(k)
            if code not in self._refl_ids:
                self._refl_ids[code] = float(labels["reflectivity"]) if isinstance(labels, dict) and "reflectivity" in labels else 1.0
                if isinstance(labels, dict) and "target_rov" in str(labels.get("class", "")):
                    self._tgt_ids.add(code)
                new = True
        if new:
            keys = sorted(self._refl_ids)
            self._refl_keys = torch.tensor(keys, dtype=torch.int64, device=self.device)
            self._refl_vals = torch.tensor([self._refl_ids[k] for k in keys], device=self.device)
            self._tgt_vals = torch.tensor([k in self._tgt_ids for k in keys], dtype=torch.bool, device=self.device)
        seg = seg.long()
        idx = torch.searchsorted(self._refl_keys, seg).clamp(max=len(self._refl_keys) - 1)
        hit = self._refl_keys[idx] == seg
        self._last_tgt_px = hit & self._tgt_vals[idx]  # target pixels of this render
        return torch.where(hit, self._refl_vals[idx], torch.ones_like(seg, dtype=torch.float32))

    def _sonar_art(self, refl):
        """Sim-to-real sonar artifacts of this render: echo strengths scale ``refl``; the multipath plane distance comes
        from the vehicle's depth below the surface or its height above the bottom (sonar 0.12 m below the body origin)."""
        s, a, E = self.cfg.sensors, self.s_art, self.num_envs
        n = torch.randn(E, device=self.device, generator=self.gen)
        tgt = 10 ** ((a["target_db"] + s.s2r_scint_db * n) / 10)
        refl = refl * torch.where(self._last_tgt_px, tgt[:, None, None], 10 ** (a["scene_db"] / 10)[:, None, None])
        pt, _, _, _ = self._local()
        p = pt[:, :3] - self.origins  # env frame, as the scene bounds and the distance field
        up = self.scene_hi[:, 2] - (p[:, 2] + s.sonar_pos[2])
        down = self.field.rays(p, torch.eye(3, device=self.device).expand(E, 3, 3),
                               torch.tensor([[0.0, 0.0, -1.0]], device=self.device), max_range=20.0, iters=32)[:, 0] + s.sonar_pos[2]
        h = torch.where(a["ghost_src"] > 0.5, up, down)
        art = {k: a[k] for k in ("beam_width", "sidelobe_db", "pulse_res", "ghost_db", "near_r0", "ringdown_db",
                                  "ringdown_range", "ring_p", "ring_db", "looks")}
        art["ghost_h"] = torch.where(a["ghost_on"] > 0.5, h.clamp_min(0.05), torch.zeros_like(h))
        return refl, art

    def _camera_art(self, x):
        """Camera sim-to-real (before the sensor noise): focus / port blur, per env Gaussian (E, 3, H, W) in [0, 1]."""
        sig = self.c_art["blur"]
        E, C, H, W = x.shape
        half = max(1, int(math.ceil(3 * float(sig.max()))))
        t = torch.arange(-half, half + 1, device=self.device, dtype=torch.float32)[None]
        g = torch.exp(-0.5 * (t / sig[:, None].clamp_min(1e-3)) ** 2)
        g = (g / g.sum(-1, keepdim=True)).repeat_interleave(C, 0)  # (E * C, K)
        y = x.reshape(1, E * C, H, W)
        y = F.conv2d(F.pad(y, (half, half, 0, 0), mode="replicate"), g[:, None, None, :], groups=E * C)
        y = F.conv2d(F.pad(y, (0, 0, half, half), mode="replicate"), g[:, None, :, None], groups=E * C)
        return y.reshape(E, C, H, W)

    def _camera_codec(self, img):
        """Tone curve and JPEG compression of the video link: (E, 3, H, W) uint8 -> uint8 (qualities in 5 bins)."""
        from torchvision.io import decode_jpeg, encode_jpeg

        x = (img.float() / 255.0) ** self.c_art["gamma"][:, None, None, None]
        img = (x * 255).round().to(torch.uint8)
        out = img.clone()
        qb = (self.c_art["jpeg_q"] / 15).round() * 15
        for q in qb.unique().tolist():
            ids = (qb == q).nonzero()[:, 0]
            enc = encode_jpeg([img[i] for i in ids.tolist()], quality=int(max(1, min(100, q))))
            dec = decode_jpeg([e.cpu() for e in enc], device=self.device)
            out[ids] = torch.stack(dec)
        return out

    @staticmethod
    def _win_resample(x: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
        """(E, C, H, W) images -> the window win (E, 4) = x0 x1 y0 y1 (fractions; x along the columns, y along the rows)
        of each, resampled bilinearly to (H, W); uint8 in, uint8 out."""
        cx, cy = win[:, 0] + win[:, 1] - 1, win[:, 2] + win[:, 3] - 1
        sx, sy = win[:, 1] - win[:, 0], win[:, 3] - win[:, 2]
        zero = torch.zeros_like(cx)
        theta = torch.stack([torch.stack([sx, zero, cx], -1), torch.stack([zero, sy, cy], -1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        y = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        return y.round().clamp(0, 255).to(torch.uint8) if x.dtype == torch.uint8 else y

    def _render_sensors(self):
        s = self.cfg.sensors
        if self._mount and self._mount_dirty.any():
            self._apply_mounts()  # drawn before the sensors existed: in place from the next render on
        T = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
        so = {k: T(v) for k, v in self.scene["sonar"].data.output.items()}
        refl = self._reflectivity(so["semantic_segmentation"][..., 0])
        art = None
        if self.s_art is not None:
            refl, art = self._sonar_art(refl)
        img = self.sonar_model(so["distance_to_camera"], so["normals"], refl, T(self.scene["sonar"].data.quat_w_world),
                               generator=self.gen, noise=s.sonar_image_model != "geom", gain_db=self.s_gain,
                               noise_db=self.s_noise, gamma=self.s_gamma, volume_db=self.s_vol, streak=self.s_streak, art=art)
        sonar = F.adaptive_avg_pool2d(img[:, None], s.sonar_out)
        co = {k: T(v) for k, v in self.scene["cam"].data.output.items()}
        self._perc = self._perception_labels(so["distance_to_camera"], co["distance_to_camera"])
        rgb = uw_render(co["rgb"][..., :3], co["distance_to_camera"], self.water, self.extras_cam, self.gen)
        x = rgb.permute(0, 3, 1, 2).float() / 255.0
        x = x * (self.c_gain[:, None] * self.c_wb)[..., None, None]
        if self.c_art is not None:
            x = self._camera_art(x)
        # motion blur along the image rows from the yaw rate over the exposure
        _, vt, _, _ = self._local()
        wz = vt[:, 5]
        f_px = (s.cam_w / 2) / math.tan(math.radians(s.cam_hfov / 2))
        shift = (wz.abs() * self.c_exp * f_px).clamp(max=6.0)
        n_sub = 4
        acc = torch.zeros_like(x)
        for k in range(n_sub):
            sk = (shift * (k / (n_sub - 1) - 0.5)).round().long()  # per env shift [px]
            idx = (torch.arange(s.cam_w, device=self.device)[None] - sk[:, None]).clamp(0, s.cam_w - 1)
            acc += torch.gather(x, 3, idx[:, None, None, :].expand_as(x))
        x = acc / n_sub
        sd = (self.c_shot[:, None, None, None] * x.clamp_min(0) + self.c_read[:, None, None, None] ** 2).sqrt()
        x = (x + sd * torch.randn(x.shape, device=self.device, generator=self.gen)).clamp(0, 1)
        # uint8 halves the rollout storage of the images
        x = (x * 255).round().to(torch.uint8)
        if self.c_art is not None:
            x = self._camera_codec(x)
        return (sonar * 255).round().to(torch.uint8), x

    def _perception_labels(self, sonar_dist, cam_dist):
        """Per-token scene labels of this render (perception pretraining / analysis), occlusion-aware because they come
        from the rendered ranges: sonar (E, sonar tokens) = some first-hit surface inside the token's range x bearing
        cell within the vertical beam (>= 2 render pixels); camera (E, camera tokens) = fraction of the token's pixels
        closer than 2.5 m (what an avoidance needs to see)."""
        s, sm = self.cfg.sensors, self.sonar_model
        Hs, Ws = s.attn_tokens_sonar
        d = sonar_dist[..., 0]
        ok = torch.isfinite(d) & (d > 0) & (sm.beam[None] >= 0) & (sm.elev.abs()[None] <= math.radians(s.sonar_vfov / 2))
        ri = ((d - s.sonar_range[0]) / (s.sonar_range[1] - s.sonar_range[0]) * Hs).floor().long()
        bj = (sm.beam.clamp_min(0).long() * Ws // sm.na)[None].expand_as(ri)
        ok &= (ri >= 0) & (ri < Hs)
        flat = torch.where(ok, ri * Ws + bj, torch.zeros_like(ri)).reshape(d.shape[0], -1)
        cnt = torch.zeros(d.shape[0], Hs * Ws, device=d.device).scatter_add_(1, flat, ok.reshape(d.shape[0], -1).float())
        Hc, Wc = s.attn_tokens_cam
        near = (torch.nan_to_num(cam_dist[..., 0], posinf=1e3) < 2.5).float()[:, None]
        near = F.adaptive_avg_pool2d(near, (Hc, Wc))[:, 0].reshape(d.shape[0], -1)
        return (cnt >= 2).float(), near

    def _target_token_masks(self):
        """The target's footprint on the attention token grids: (E, sonar tokens), (E, camera tokens) in {0, 1}. The
        target box's corners and centre go into each sensor's frame (x forward, y left, z up); sonar: range rows x
        bearing columns (right -> left, like the polar image); camera: pinhole projection. Zero where the target is not
        geometrically visible to that sensor (field of view, range, line of sight, water visibility)."""
        s = self.cfg.sensors
        T = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
        _, _, pg, _ = self._local()
        hx, hy, hz = (v / 2 for v in self.target_box)
        corners = torch.tensor([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] + [[0.0, 0.0, 0.0]],
                               device=self.device)
        cw = pg[:, None, :3] + torch.einsum("eij,kj->eki", rov.quat_to_rot(pg[:, 3:7]), corners)

        def sensor_frame(name):
            d = self.scene[name].data
            R = rov.quat_to_rot(T(d.quat_w_world))
            return torch.einsum("eji,ekj->eki", R, cw - T(d.pos_w)[:, None])

        def raster(i, j, H, W, ok):
            rows = torch.arange(H, device=self.device)[None, :, None]
            cols = torch.arange(W, device=self.device)[None, None, :]
            big = torch.tensor(1e6, device=self.device)
            i0, i1 = torch.where(ok, i, big).amin(1).floor(), torch.where(ok, i, -big).amax(1).floor()
            j0, j1 = torch.where(ok, j, big).amin(1).floor(), torch.where(ok, j, -big).amax(1).floor()
            m = (rows >= i0[:, None, None]) & (rows <= i1[:, None, None]) & (cols >= j0[:, None, None]) & (cols <= j1[:, None, None])
            return m.reshape(m.shape[0], -1).float()

        Hs, Ws = s.attn_tokens_sonar
        ps = sensor_frame("sonar")
        r = ps.norm(dim=-1)
        brg = torch.atan2(ps[..., 1], ps[..., 0])
        hf = math.radians(s.sonar_hfov)
        i = ((r - s.sonar_range[0]) / (s.sonar_range[1] - s.sonar_range[0]) * Hs).clamp(0, Hs - 1e-3)
        j = ((brg + hf / 2) / hf * Ws).clamp(0, Ws - 1e-3)
        ms = raster(i, j, Hs, Ws, torch.ones_like(r, dtype=torch.bool)) * self.vis_sonar.float()[:, None]
        if self._mount:  # the visibility flags use the nominal mount: zero the label when the drawn mount turns the sensor
            el = torch.atan2(ps[..., 2], ps[..., :2].norm(dim=-1))  # away from the target (no corner inside its frustum)
            in_s = (r >= s.sonar_range[0]) & (r <= s.sonar_range[1]) & (brg.abs() <= hf / 2) & (el.abs() <= math.radians(s.sonar_vfov) / 2)
            ms = ms * in_s.any(1).float()[:, None]
        Hc, Wc = s.attn_tokens_cam
        pc = sensor_frame("cam")
        front = pc[..., 0] > 0.05
        f = (s.cam_w / 2) / math.tan(math.radians(s.cam_hfov) / 2)
        x = pc[..., 0].clamp_min(0.05)
        u = s.cam_w / 2 - f * pc[..., 1] / x
        v = s.cam_h / 2 - f * pc[..., 2] / x
        jc = (u / s.cam_w * Wc).clamp(0, Wc - 1e-3)
        ic = (v / s.cam_h * Hc).clamp(0, Hc - 1e-3)
        mc = raster(ic, jc, Hc, Wc, front) * (self.vis_cam & front.any(1)).float()[:, None]
        if self._mount:
            in_c = front & (u >= 0) & (u <= s.cam_w) & (v >= 0) & (v <= s.cam_h)
            mc = mc * in_c.any(1).float()[:, None]
        return ms, mc

    # ------------------------------------------------------------------------------------------------ observations
    def _get_observations(self):
        out = super()._get_observations()  # policy, critic, proprio, aux, oracle (student_obs)
        # Control faster than the 0.1 s render period (decimation < render_interval; e.g. a 50 Hz teacher with an
        # action-chunk student deciding every 0.1 s): the teacher's groups come every control step, the student's
        # (images, sensor streams, its supervision targets) only on the render steps, which are its decision steps
        # (flow.ChunkExecEnv: chunk_exec x decimation = render_interval); in between the last ones are repeated.
        sub = self.cfg.decimation < self.cfg.sim.render_interval
        rendered = self._frame is None or not sub or (self._sim_step_counter % self.cfg.sim.render_interval) < self.cfg.decimation
        if sub and not rendered and self._student_cache is not None:
            out.update(self._student_cache)
            return out
        self._frame = (*self._render_sensors(), self._perc)
        stale = self._stale.clone()
        self._stale[:] = False
        sonar, rgb = self._frame[0], self._frame[1]
        # the frame rendered before a reset shows the previous episode: blank it (and its visibility labels)
        fresh = ((self.episode_length_buf == 0) | (stale if sub else False))[:, None, None, None]
        sonar, rgb = torch.where(fresh, torch.zeros_like(sonar), sonar), torch.where(fresh, torch.zeros_like(rgb), rgb)
        aux = out["aux"].clone()
        aux[:, 3:5] = torch.where(fresh[:, :, 0, 0], torch.zeros_like(aux[:, 3:5]), aux[:, 3:5])
        # what the student receives: each stream at its own rate, latency and drops (a reset refills the latency
        # history with the blank first frame)
        ms, mc = self._target_token_masks()
        ms, mc = torch.where(fresh[:, :, 0, 0], torch.zeros_like(ms), ms), torch.where(fresh[:, :, 0, 0], torch.zeros_like(mc), mc)
        occ, near = self._perc
        occ, near = torch.where(fresh[:, :, 0, 0], torch.zeros_like(occ), occ), torch.where(fresh[:, :, 0, 0], torch.zeros_like(near), near)
        if self._geom:  # the episode's sensor configuration: windows of both images, labels moved the same way
            sg = self.cfg.sensors
            wc, ws = self.g_win[:, :4], self.g_win[:, [6, 7, 4, 5]]  # camera; sonar (columns = x, rows = y)
            sonar, rgb = self._win_resample(sonar, ws), self._win_resample(rgb, wc)
            (Hs, Ws), (Hc, Wc) = sg.attn_tokens_sonar, sg.attn_tokens_cam
            tok = lambda m, H, W, w: self._win_resample(m.reshape(-1, 1, H, W).float(), w).flatten(1)  # noqa: E731
            ms, occ = (tok(ms, Hs, Ws, ws) > 0.5).float(), (tok(occ, Hs, Ws, ws) > 0.5).float()
            mc, near = (tok(mc, Hc, Wc, wc) > 0.5).float(), tok(near, Hc, Wc, wc)
            aux[:, 3], aux[:, 4] = aux[:, 3] * (ms.sum(-1) > 0), aux[:, 4] * (mc.sum(-1) > 0)
            out["sensor_geom"] = self.g_win.clone()
        sonar, xs = self.streams["sonar"](sonar, torch.cat([ms, occ], -1))
        rgb, xc = self.streams["rgb"](rgb, torch.cat([mc, near], -1))
        ms, occ = xs.split(xs.shape[-1] // 2, -1)
        mc, near = xc.split(xc.shape[-1] // 2, -1)
        p = out["proprio"]
        proprio = torch.cat([self.streams["dvl"](p[:, :4]), self.streams["imu"](p[:, 4:10]), p[:, 10:]], -1)
        out.update({"sonar": sonar, "rgb": rgb, "aux": aux, "proprio": proprio, "attn_target": torch.cat([ms, mc], -1),
                    "perc_labels": torch.cat([occ, near], -1)})
        if sub:
            self._student_cache = {k: v for k, v in out.items() if k not in ("policy", "critic")}
        return out


gym.register(id="UTracker-Track3D-Student-v0", entry_point=f"{__name__}:Track3DStudentEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:Track3DStudentEnvCfg"})
