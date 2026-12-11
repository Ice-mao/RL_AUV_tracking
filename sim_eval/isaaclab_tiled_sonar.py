"""E3: OceanSim imaging sonar ported onto Isaac Lab 3.0 cameras (all environments rendered in one tiled RTX pass).

The rendering inputs are the same RTX-rendered per-pixel quantities OceanSim uses (range, surface normal,
semantic reflectivity); the intensity / binning / normalization / noise equations are a line-by-line batched
port of OceanSim's Warp kernels (isaacsim/oceansim/utils/ImagingSonar_kernels.py, ImagingSonarSensor.make_sonar_data).
The camera geometry reproduces ImagingSonarSensor exactly, including its square-pixel pinhole setup.

Modes:
  validate  25 envs, one per (range, bearing) pose of the OceanSim E1 sweep, same scene and sonar mount.
            Saves maps in OceanSim's (range_bins, azimuth_bins, 3) = (x, y, intensity) format and compares
            them with the E1 maps (noise disabled on both sides).
  scale     N envs with moving targets; measures env-frames/s and GPU memory for each N.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["validate", "scale"])
parser.add_argument("--out", required=True)
parser.add_argument("--reference", default=None, help="E1 OceanSim output dir, for validate mode")
parser.add_argument("--num_envs", type=int, nargs="+", default=[1, 4, 16, 64, 128, 256])
parser.add_argument("--hori_res", type=int, default=1000)
parser.add_argument("--range_res", type=float, default=0.02)
parser.add_argument("--angular_res", type=float, default=0.5)
parser.add_argument("--min_range", type=float, default=0.2)
parser.add_argument("--max_range", type=float, default=6.0)
parser.add_argument("--hfov", type=float, default=130.0)
parser.add_argument("--vfov", type=float, default=20.0)
parser.add_argument("--tilt_deg", type=float, default=15.0)
parser.add_argument("--target_refl", type=float, default=1.5)
parser.add_argument("--env_spacing", type=float, default=40.0)
parser.add_argument("--timing_steps", type=int, default=50)
parser.add_argument("--noise", action="store_true")
parser.add_argument("--vehicle_usd", default=None, help="BlueROV USD (default: OceanSim BROV_low.usd, 1.29 M triangles)")
parser.add_argument("--pose_backend", choices=["physx", "usd"], default="physx",
                    help="move vehicles as kinematic PhysX bodies (GPU tensor API) or by writing USD xforms (FrameView)")
parser.add_argument("--static_target", action="store_true", help="never move the target (profiling)")
parser.add_argument("--drop", default="", help="comma list of scene assets to leave out (profiling): mhl,mhl_lights,rock,target")
parser.add_argument("--fast_rtx", action="store_true", help="geometry-only RTX settings for sonar-only runs")
parser.add_argument("--static_tracker", action="store_true", help="only move the target (profiling)")
parser.add_argument("--no_pose_update", dest="pose_update", action="store_false", help="camera pose read once at init (profiling)")
parser.add_argument("--no_instanceable", dest="instanceable", action="store_false", help="copy meshes per env instead of USD instancing")
parser.add_argument("--camera_w", type=int, default=0, help="also render a batched OceanSim underwater RGB camera (0 = off)")
parser.add_argument("--camera_h", type=int, default=0)
parser.add_argument("--dome_light", type=float, default=0.0, help="add a global dome light of this intensity (debug)")
parser.add_argument("--model", choices=["oceansim", "physical"], default="oceansim",
                    help="scale mode, image formation: the batched OceanSim port or utracker.sim.sonar's physical model (fused Warp kernel + noise model, calibrated nominal parameters)")
parser.add_argument("--target_xyz", type=float, nargs=3, default=[1.0, 0.0, -0.8], help="target position in the env frame (its initial pose; kept with --static_target)")
parser.add_argument("--tracker_xyz", type=float, nargs=3, default=[-2.0, 0.0, -0.8], help="tracker position in the env frame (default: the OceanSim probe's)")
parser.add_argument("--dump", default=None, help="scale mode: save env 0's render buffers and its image under both models (npz)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from isaaclab_physx.renderers import IsaacRtxRendererCfg  # noqa: E402
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from pxr import Sdf  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim.views import FrameView  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz  # noqa: E402

from utracker import paths  # noqa: E402

ASSETS = paths.sim("OceanSim_assets")
VEHICLE_USD = args.vehicle_usd or f"{ASSETS}/Bluerov/BROV_low.usd"
TRACKER_XYZ = tuple(args.tracker_xyz)  # default: same as the OceanSim probe
SONAR_POS = (0.3, 0.0, 0.3)
SWEEP = [(r, b) for r in [1.0, 2.0, 3.0, 4.0, 5.0] for b in [-45.0, -20.0, 0.0, 20.0, 45.0]]


def euler_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    q = quat_from_euler_xyz(*(torch.tensor([math.radians(a)]) for a in (roll_deg, pitch_deg, yaw_deg)))[0]
    return tuple(float(v) for v in q)


def sonar_camera_geometry() -> tuple[int, int, float, float]:
    """ImagingSonarSensor: resolution (hori_res, hori_res / (hfov / vfov)), square pixels, aperture from hfov."""
    width = args.hori_res
    height = int(args.hori_res / (args.hfov / args.vfov))
    focal = 18.147560119628906  # Isaac Sim camera default; cancels out, only the aperture/focal ratio matters
    h_aperture = 2 * focal * math.tan(math.radians(args.hfov) / 2)
    return width, height, focal, h_aperture


def spawn_usd_instanceable(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Isaac Lab's USD spawner, then mark each spawned root instanceable so clones share one mesh prototype
    (otherwise every env holds its own copy of the 46 MB tank and 108 MB rock scans)."""
    from isaaclab.sim.spawners.from_files import from_files as _ff

    prim = _ff.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    if args.instanceable:
        for p in sim_utils.find_matching_prims(prim_path):
            p.SetInstanceable(True)
    return prim


def _make_kinematic(prims) -> None:
    from pxr import PhysxSchema, UsdPhysics

    for p in prims:
        UsdPhysics.RigidBodyAPI.Apply(p)
        p.CreateAttribute("physics:kinematicEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        UsdPhysics.MassAPI.Apply(p).CreateMassAttr(13.5)
        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)


def spawn_vehicle(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """BlueROV spawned as a kinematic rigid body so poses go through PhysX tensors (fast) instead of USD xforms."""
    from isaaclab.sim.spawners.from_files import from_files as _ff

    prim = _ff.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    _make_kinematic(sim_utils.find_matching_prims(prim_path))
    return prim


def spawn_vehicle_instanceable(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = spawn_usd_instanceable(prim_path, cfg, translation, orientation, **kwargs)
    _make_kinematic(sim_utils.find_matching_prims(prim_path))
    return prim


VehicleCfg = RigidObjectCfg if args.pose_backend == "physx" else AssetBaseCfg



def _mhl_lights_usd() -> str:
    """sim_eval/assets/mhl_lights.usda with its OceanSim asset placeholder resolved, written to a temporary directory."""
    import tempfile

    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "mhl_lights.usda")).read()
    out = os.path.join(tempfile.mkdtemp(prefix="utd_mhl_"), "mhl_lights.usda")
    with open(out, "w") as f:
        f.write(src.replace("{OCEANSIM_ASSETS}", ASSETS))
    return out


MHL_LIGHTS_USD = _mhl_lights_usd()


@configclass
class SonarSceneCfg(InteractiveSceneCfg):
    mhl = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/MHL",
        spawn=sim_utils.UsdFileCfg(func=spawn_usd_instanceable, usd_path=f"{ASSETS}/collected_MHL/mhl_scaled.usd", semantic_tags=[("reflectivity", "1.0")]),
    )
    # The tank's lights, spawned separately because RTX ignores lights inside instanced prototypes.
    mhl_lights = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/MHLLights",
        spawn=sim_utils.UsdFileCfg(usd_path=MHL_LIGHTS_USD),
    )
    rock = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Rock",
        spawn=sim_utils.UsdFileCfg(func=spawn_usd_instanceable, usd_path=f"{ASSETS}/collected_rock/rock.usd", semantic_tags=[("reflectivity", "2.0")]),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.0, 0.1, -1.5), rot=euler_quat(0, 0, 90)),
    )
    tracker = VehicleCfg(
        prim_path="{ENV_REGEX_NS}/Tracker",
        # Not instanced: the sensors are authored as children of the tracker, and USD ignores new children under
        # an instanceable prim. (Training should mount sensors on a separate rig prim and instance this too.)
        spawn=sim_utils.UsdFileCfg(func=spawn_vehicle if args.pose_backend == "physx" else "isaaclab.sim.spawners.from_files.from_files:spawn_from_usd",
                                   usd_path=VEHICLE_USD),
        init_state=VehicleCfg.InitialStateCfg(pos=TRACKER_XYZ),
    )
    target = VehicleCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.UsdFileCfg(func=spawn_vehicle_instanceable if args.pose_backend == "physx" else spawn_usd_instanceable,
                                   usd_path=VEHICLE_USD, semantic_tags=[("reflectivity", str(args.target_refl))]),
        init_state=VehicleCfg.InitialStateCfg(pos=tuple(args.target_xyz)),
    )
    sonar: CameraCfg = None  # filled in build_scene
    uwcam: CameraCfg | None = None


class BatchedOceanSimSonar:
    """Batched port of OceanSim ImagingSonarSensor.make_sonar_data (binning='sum', normalizing='range')."""

    def __init__(self, width: int, height: int, device, attenuation=0.1, gau_noise=0.2, ray_noise=0.05,
                 central_peak=2.0, central_std=0.001, offset=0.0, gain=1.0):
        self.device = device
        self.attenuation, self.gau_noise, self.ray_noise = attenuation, gau_noise, ray_noise
        self.central_peak, self.central_std, self.offset, self.gain = central_peak, central_std, offset, gain
        fx = (width / 2) / math.tan(math.radians(args.hfov) / 2)
        u = torch.arange(width, device=device) + 0.5 - width / 2
        v = torch.arange(height, device=device) + 0.5 - height / 2
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        # Isaac Lab "world" camera convention: x forward, y left, z up (pixel u -> right = -y, v -> down = -z).
        d = torch.stack([torch.ones_like(uu), -uu / fx, -vv / fx], -1)
        self.dirs = d / torch.linalg.norm(d, dim=-1, keepdim=True)  # (H, W, 3)
        r = np.arange(args.min_range, args.max_range, args.range_res)
        azi = np.arange(np.deg2rad(90 - args.hfov / 2), np.deg2rad(90 + args.hfov / 2), np.deg2rad(args.angular_res))
        rr, aa = np.meshgrid(r, azi, indexing="ij")
        self.r = torch.tensor(rr, dtype=torch.float32, device=device)
        self.azi = torch.tensor(aa, dtype=torch.float32, device=device)
        self.nr, self.na = self.r.shape
        self.min_azi = float(np.deg2rad(90 - args.hfov / 2))
        self.ang_res = float(np.deg2rad(args.angular_res))

    def __call__(self, dist, normals, seg, refl_lut, quat_w_world, noise: bool):
        E = dist.shape[0]
        dist = dist[..., 0]
        valid = torch.isfinite(dist) & (dist > 0)
        dist = torch.where(valid, dist, torch.zeros_like(dist))
        dirs_w = quat_apply(quat_w_world[:, None, None, :], self.dirs[None])  # quaternions are (x, y, z, w) in Isaac Lab 3
        cos_theta = -(dirs_w * normals[..., :3]).sum(-1)
        refl = refl_lut(seg[..., 0])
        intensity = refl * cos_theta * torch.exp(-self.attenuation * dist)
        # OceanSim local frame: (right, forward, up); azimuth = atan2(forward, right), 90 deg = boresight.
        right, forward = -self.dirs[..., 1] * dist, self.dirs[..., 0] * dist
        azi = torch.atan2(forward, right)
        ri = torch.floor((dist - args.min_range) / args.range_res).long()
        ai = torch.floor((azi - self.min_azi) / self.ang_res).long()
        keep = valid & (ri >= 0) & (ri < self.nr) & (ai >= 0) & (ai < self.na)
        flat = torch.where(keep, ri * self.na + ai, torch.zeros_like(ri)).view(E, -1)
        bin_sum = torch.zeros(E, self.nr * self.na, device=self.device)
        bin_sum.scatter_add_(1, flat, torch.where(keep, intensity, torch.zeros_like(intensity)).view(E, -1))
        bin_sum = bin_sum.view(E, self.nr, self.na)
        row_max = bin_sum.amax(-1, keepdim=True)  # atomic_max starts from 0, so rows with only negatives keep 0
        row_max = row_max.clamp_min(0.0)
        out = torch.where(row_max != 0, bin_sum / torch.where(row_max != 0, row_max, torch.ones_like(row_max)), bin_sum)
        if noise:
            gau = self.gau_noise * torch.randn_like(out)
            n1, n2 = torch.randn_like(out), torch.randn_like(out)
            rayleigh = self.ray_noise * torch.sqrt(n1 * n1 + n2 * n2)
            ray = (self.r / args.max_range) ** 2 * (1 + self.central_peak * torch.exp(-((self.azi - math.pi / 2) ** 2) / self.central_std)) * rayleigh
        else:
            gau, ray = torch.zeros_like(out), torch.zeros_like(out)
        out = out * (0.5 + gau) + ray
        out = ((out + self.offset) * self.gain).clamp(0.0, 1.0)
        return out  # (E, range_bins, azimuth_bins)

    def as_oceansim_map(self, img: torch.Tensor) -> np.ndarray:
        return torch.stack([self.r * torch.cos(self.azi), self.r * torch.sin(self.azi), img], -1).cpu().numpy()


class ReflectivityLookup:
    """Per-pixel reflectivity from the semantic-segmentation output, with OceanSim's rule (default 1.0, overridden
    by a 'reflectivity' label). Handles raw-id output and colorized output (RGBA packed into int32), whose
    idToLabels keys are id strings or "(r, g, b, a)" tuples respectively."""

    def __init__(self, info: dict, device):
        keys, vals = [], []
        for k, labels in info.get("idToLabels", {}).items():
            refl = float(labels["reflectivity"]) if isinstance(labels, dict) and "reflectivity" in labels else 1.0
            k = k.strip()
            if k.startswith("("):
                r, g, b, a = (int(x) for x in k.strip("()").split(","))
                code = r | (g << 8) | (b << 16) | (a << 24)
                code = code - (1 << 32) if code >= (1 << 31) else code  # as int32
            else:
                code = int(k)
            keys.append(code)
            vals.append(refl)
        order = sorted(range(len(keys)), key=lambda i: keys[i])
        self.keys = torch.tensor([keys[i] for i in order], dtype=torch.int64, device=device)
        self.vals = torch.tensor([vals[i] for i in order], dtype=torch.float32, device=device)

    def __call__(self, seg: torch.Tensor) -> torch.Tensor:
        seg = seg.long()
        idx = torch.searchsorted(self.keys, seg).clamp(max=len(self.keys) - 1)
        hit = self.keys[idx] == seg
        return torch.where(hit, self.vals[idx], torch.ones_like(seg, dtype=torch.float32))


UW_BACKSCATTER_VALUE = (0.0, 0.31, 0.24)  # UW_Camera default UW_param[0:3]
UW_BACKSCATTER_COEFF = (0.05, 0.05, 0.2)  # UW_param[3:6]
UW_ATTEN_COEFF = (0.05, 0.05, 0.05)  # UW_param[6:9]


def uw_render(rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Batched OceanSim UW_render: J = I * exp(-d * atten) + B_inf * 255 * (1 - exp(-d * backscatter_coeff))."""
    dev = rgb.device
    d = torch.nan_to_num(depth, posinf=1e3)  # (E, H, W, 1); background -> fully veiled
    atten = torch.tensor(UW_ATTEN_COEFF, device=dev)
    back = torch.tensor(UW_BACKSCATTER_COEFF, device=dev)
    binf = torch.tensor(UW_BACKSCATTER_VALUE, device=dev) * 255.0
    out = rgb[..., :3].float() * torch.exp(-d * atten) + binf * (1 - torch.exp(-d * back))
    return out.clamp(0, 255).to(torch.uint8)


def render_camera(scene) -> torch.Tensor:
    cam = scene["uwcam"]
    if os.environ.get("SONAR_DEBUG"):
        for k, v in cam.data.output.items():
            t = v.torch
            print(f"[debug cam] {k} {t.dtype} {tuple(t.shape)} min={t.float().min().item():.3f} max={t.float().max().item():.3f} "
                  f"mean={t.float().mean().item():.3f}", flush=True)
    return uw_render(cam.data.output["rgb"].torch, cam.data.output["distance_to_camera"].torch)


# Process-global RTX settings, shared by every camera (Isaac Lab requires them to match). Isaac Lab's rendering
# app sets ambient light 1.0, whereas OceanSim (plain SimulationApp) renders with 0.0.
RTX_GLOBAL = IsaacRtxRendererGlobalSettingsCfg(ambient_light_intensity=0.0)
if args.fast_rtx:
    # Sonar needs only geometry AOVs (distance, normals, semantics): switch from real-time path tracing to
    # RaytracedLighting and turn off every lighting/denoising effect. (Not for the RGB camera, which needs light.)
    RTX_GLOBAL = IsaacRtxRendererGlobalSettingsCfg(
        ambient_light_intensity=0.0, enable_translucency=False, enable_reflections=False,
        enable_global_illumination=False, antialiasing_mode="Off", enable_dlssg=False, enable_dl_denoiser=False,
        enable_direct_lighting=False, enable_shadows=False, enable_ambient_occlusion=False, samples_per_pixel=1,
        max_bounces=1, carb_settings={"/rtx/rendermode": "RaytracedLighting"},
    )


def build_scene(num_envs: int):
    width, height, focal, h_aperture = sonar_camera_geometry()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device="cuda:0"))
    cfg = SonarSceneCfg(num_envs=num_envs, env_spacing=args.env_spacing, replicate_physics=True)
    for name in filter(None, args.drop.split(",")):
        setattr(cfg, name, None)
    cfg.sonar = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Tracker/sonar",
        offset=CameraCfg.OffsetCfg(pos=SONAR_POS, rot=euler_quat(0, args.tilt_deg, 0), convention="world"),
        # Isaac Lab 3.0 / Isaac Sim 6.2: if any camera in the scene omits "rgb", every camera's rgb comes back black,
        # so the sonar camera also requests rgb whenever the underwater camera is on.
        data_types=["distance_to_camera", "normals", "semantic_segmentation"] + (["rgb"] if args.camera_w > 0 else []),
        update_latest_camera_pose=args.pose_update,
        # Isaac Lab 3: segmentation options live on the renderer cfg; raw ids are needed for the reflectivity lookup.
        renderer_cfg=IsaacRtxRendererCfg(colorize_semantic_segmentation=False, global_settings=RTX_GLOBAL),
        width=width,
        height=height,
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=h_aperture,
                                         clipping_range=(args.min_range, args.max_range)),
    )
    if args.camera_w > 0:
        # OceanSim sensor example: UW_Camera at (0.3, 0, 0.1) on the robot, focal 2.1 (x10 -> 21 mm), default aperture.
        cfg.uwcam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Tracker/uw_camera",
            offset=CameraCfg.OffsetCfg(pos=(0.3, 0.0, 0.1), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
            data_types=["rgb", "distance_to_camera"],
            update_latest_camera_pose=True,
            width=args.camera_w,
            height=args.camera_h,
            spawn=sim_utils.PinholeCameraCfg(focal_length=21.0, horizontal_aperture=20.955, clipping_range=(0.1, 100.0)),
            # Isaac Lab's rendering app sets ambient light 1.0; OceanSim (plain SimulationApp) renders with 0.0.
            renderer_cfg=IsaacRtxRendererCfg(global_settings=RTX_GLOBAL),
        )
    if args.dome_light > 0:
        sim_utils.DomeLightCfg(intensity=args.dome_light).func("/World/DomeLight", sim_utils.DomeLightCfg(intensity=args.dome_light))
    scene = InteractiveScene(cfg)
    sim.reset()
    if args.pose_backend == "physx":
        target_view = None if "target" in args.drop.split(",") else scene["target"]
        tracker_view = scene["tracker"]
    else:
        target_view = None if "target" in args.drop.split(",") else FrameView("/World/envs/env_.*/Target", device=sim.device)
        tracker_view = FrameView("/World/envs/env_.*/Tracker", device=sim.device)
    return sim, scene, target_view, tracker_view, (width, height)


def place(scene, view, local_pos: torch.Tensor, yaw_deg: torch.Tensor):
    pos = local_pos + scene.env_origins
    zero = torch.zeros_like(yaw_deg)
    quat = quat_from_euler_xyz(zero, zero, torch.deg2rad(yaw_deg))
    if hasattr(view, "write_root_pose_to_sim_index"):  # kinematic RigidObject: batched PhysX tensor write, quat (x, y, z, w)
        view.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], -1).contiguous())
    else:  # FrameView: USD xform writes
        view.set_world_poses(positions=wp.from_torch(pos.contiguous()), orientations=wp.from_torch(quat.contiguous()))


def render(sim, scene, sonar_model, refl_cache, noise: bool):
    sim.step(render=True)
    scene.update(sim.get_physics_dt())
    cam = scene["sonar"]
    out = {k: v.torch for k, v in cam.data.output.items()}
    info = cam.data.info["semantic_segmentation"] or {}
    key = json.dumps(info.get("idToLabels", {}), sort_keys=True)
    if key not in refl_cache:
        if os.environ.get("SONAR_DEBUG"):
            seg = out["semantic_segmentation"]
            print("[debug] info keys:", list(info.keys()), "| info:", json.dumps(info, default=str)[:1500], flush=True)
            print("[debug] seg", seg.dtype, tuple(seg.shape), torch.unique(seg)[:20].tolist(), flush=True)
        refl_cache[key] = ReflectivityLookup(info, out["distance_to_camera"].device)
    return sonar_model(out["distance_to_camera"], out["normals"], out["semantic_segmentation"], refl_cache[key],
                       cam.data.quat_w_world.torch, noise)


def gpu_mem_mib() -> str:
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip()


def validate():
    os.makedirs(args.out, exist_ok=True)
    n = len(SWEEP)
    sim, scene, target_view, tracker_view, (w, h) = build_scene(n)
    dev = scene.env_origins.device
    sonar_model = BatchedOceanSimSonar(w, h, dev)
    tracker = torch.tensor(TRACKER_XYZ, device=dev).repeat(n, 1)
    tgt = torch.tensor([[TRACKER_XYZ[0] + r * math.cos(math.radians(b)), TRACKER_XYZ[1] + r * math.sin(math.radians(b)), TRACKER_XYZ[2]]
                        for r, b in SWEEP], device=dev)
    refl_cache: dict = {}
    for _ in range(30):  # warm up annotators
        place(scene, tracker_view, tracker, torch.zeros(n, device=dev))
        place(scene, target_view, tgt, torch.full((n,), 90.0, device=dev))
        imgs = render(sim, scene, sonar_model, refl_cache, args.noise)
    meta = {"args": vars(args), "frames": [], "comparison": []}
    if args.camera_w > 0:
        from PIL import Image

        cams = render_camera(scene).cpu().numpy()
        os.makedirs(os.path.join(args.out, "camera"), exist_ok=True)
        for i, (r, b_) in enumerate(SWEEP):
            if b_ == 0.0 and r in (2.0, 3.0, 5.0):
                Image.fromarray(cams[i]).save(os.path.join(args.out, "camera", f"uw_r{r:.0f}.png"))
    for i, (r, b) in enumerate(SWEEP):
        name = f"r{r:.0f}_b{b:+.0f}"
        sm = sonar_model.as_oceansim_map(imgs[i])
        np.save(os.path.join(args.out, f"{name}.npy"), sm)
        meta["frames"].append({"name": name, "range": r, "bearing": b, "max_intensity": float(sm[..., 2].max())})
        if args.reference:
            ref = np.load(os.path.join(args.reference, f"{name}.npy"))[..., 2]
            ours = sm[..., 2]
            corr = float(np.corrcoef(ref.ravel(), ours.ravel())[0, 1]) if ref.std() > 0 and ours.std() > 0 else float("nan")
            peak_ref = np.unravel_index(ref.argmax(), ref.shape)
            peak_ours = np.unravel_index(ours.argmax(), ours.shape)
            meta["comparison"].append({
                "name": name, "pearson": corr, "mean_abs_diff": float(np.abs(ref - ours).mean()),
                "peak_ref_bin": [int(v) for v in peak_ref], "peak_ours_bin": [int(v) for v in peak_ours],
            })
    if meta["comparison"]:
        c = meta["comparison"]
        meta["comparison_summary"] = {
            "pearson_mean": float(np.nanmean([x["pearson"] for x in c])),
            "pearson_min": float(np.nanmin([x["pearson"] for x in c])),
            "mean_abs_diff_mean": float(np.mean([x["mean_abs_diff"] for x in c])),
        }
        print("[compare]", json.dumps(meta["comparison_summary"]))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def scale():
    """One process per N (Isaac stages are not rebuilt in-process); appends a line to scale.jsonl."""
    os.makedirs(args.out, exist_ok=True)
    n = args.num_envs[0]
    t_build = time.perf_counter()
    sim, scene, target_view, tracker_view, (w, h) = build_scene(n)
    build_s = time.perf_counter() - t_build
    dev = scene.env_origins.device
    sonar_model = BatchedOceanSimSonar(w, h, dev)
    phys = None
    if args.model == "physical" or args.dump:
        from utracker.sim.sonar import ImagingSonar, SonarCfg

        # calibrated nominal parameters (centre of the training ranges in track3d_student.SensorCfg)
        phys = ImagingSonar(SonarCfg(model="physical", range_min=args.min_range, range_max=args.max_range, range_res=args.range_res,
                                     hfov=args.hfov, vfov=args.vfov, num_beams=int(round(args.hfov / args.angular_res)), render_width=w,
                                     gain_db=14.0, noise_db=-56.0, gamma=0.7, volume_db=-32.5, streak_gain=1.75), dev, w, h)
    tracker = torch.tensor(TRACKER_XYZ, device=dev).repeat(n, 1)
    refl_cache: dict = {}
    g = torch.Generator(device=dev).manual_seed(0)

    phases = {"pose_write": 0.0, "sim_step_render": 0.0, "scene_update": 0.0, "fetch": 0.0, "sonar_model": 0.0}

    def lap(key, t0):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        phases[key] += t1 - t0
        return t1

    def step():
        t = time.perf_counter()
        rr = 1.5 + 3.0 * torch.rand(n, device=dev, generator=g)
        bb = torch.deg2rad(-45 + 90 * torch.rand(n, device=dev, generator=g))
        tgt = tracker + torch.stack([rr * torch.cos(bb), rr * torch.sin(bb), torch.zeros_like(rr)], -1)
        if not args.static_tracker:
            place(scene, tracker_view, tracker, torch.zeros(n, device=dev))
        if target_view is not None and not args.static_target:
            place(scene, target_view, tgt, 360 * torch.rand(n, device=dev, generator=g))
        t = lap("pose_write", t)
        sim.step(render=True)
        t = lap("sim_step_render", t)
        scene.update(sim.get_physics_dt())
        t = lap("scene_update", t)
        cam = scene["sonar"]
        out = {k: v.torch for k, v in cam.data.output.items()}
        info = cam.data.info["semantic_segmentation"] or {}
        key = json.dumps(info.get("idToLabels", {}), sort_keys=True)
        if key not in refl_cache:
            refl_cache[key] = ReflectivityLookup(info, out["distance_to_camera"].device)
        t = lap("fetch", t)
        if args.model == "physical":
            img = phys(out["distance_to_camera"], out["normals"], refl_cache[key](out["semantic_segmentation"][..., 0]),
                       cam.data.quat_w_world.torch, generator=g)
        else:
            img = sonar_model(out["distance_to_camera"], out["normals"], out["semantic_segmentation"], refl_cache[key],
                              cam.data.quat_w_world.torch, True)
        if args.camera_w > 0:
            render_camera(scene)
        lap("sonar_model", t)
        step.last = (out, refl_cache[key], cam.data.quat_w_world.torch)
        return img

    for _ in range(20):
        step()
    for k in phases:
        phases[k] = 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.timing_steps):
        img = step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / args.timing_steps
    res = {"num_envs": n, "hori_res": args.hori_res, "camera": [args.camera_w, args.camera_h], "build_s": build_s,
           "instanceable": args.instanceable, "static_tracker": args.static_tracker, "pose_update": args.pose_update,
           "fast_rtx": args.fast_rtx, "drop": args.drop, "static_target": args.static_target, "pose_backend": args.pose_backend,
           "vehicle_usd": os.path.basename(VEHICLE_USD),
           "phase_s_per_step": {k: v / args.timing_steps for k, v in phases.items()}, "sec_per_step": dt, "env_frames_per_s": n / dt,
           "gpu_mem_used_mib": gpu_mem_mib(), "render_res": [w, h], "sonar_bins": list(img.shape[1:]), "model": args.model,
           "timing_steps": args.timing_steps}
    print("[scale]", json.dumps(res), flush=True)
    if args.model == "oceansim":
        np.save(os.path.join(args.out, f"sample_N{n}_res{args.hori_res}.npy"), sonar_model.as_oceansim_map(img[0]))
    if args.dump:  # env 0: the render buffers and its image under both models (same buffers, same pose)
        out, lut, q = step.last
        o1 = {k: v[:1] for k, v in out.items()}
        refl = lut(o1["semantic_segmentation"][..., 0])
        np.savez_compressed(args.dump, dist=o1["distance_to_camera"][0, ..., 0].cpu().numpy(), normals=o1["normals"][0, ..., :3].cpu().numpy(),
                            refl=refl[0].cpu().numpy(), quat=q[0].cpu().numpy(),
                            img_oceansim=sonar_model(o1["distance_to_camera"], o1["normals"], o1["semantic_segmentation"], lut, q[:1], True)[0].cpu().numpy(),
                            img_oceansim_clean=sonar_model(o1["distance_to_camera"], o1["normals"], o1["semantic_segmentation"], lut, q[:1], False)[0].cpu().numpy(),
                            img_physical=phys(o1["distance_to_camera"], o1["normals"], refl, q[:1], generator=g)[0].cpu().numpy(),
                            img_physical_geom=phys(o1["distance_to_camera"], o1["normals"], refl, q[:1], generator=g, noise=False)[0].cpu().numpy())
        print("[dump]", args.dump, flush=True)
    with open(os.path.join(args.out, "scale.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")


if args.mode == "validate":
    validate()
else:
    scale()
app.close()
