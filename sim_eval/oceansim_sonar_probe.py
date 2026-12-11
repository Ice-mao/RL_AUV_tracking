"""OceanSim imaging-sonar probe (headless), using the unmodified OceanSim ImagingSonarSensor.

E1 (default): a tracker BlueROV with a forward-looking sonar and a target BlueROV in the MHL tank scene.
The target is swept over ranges and bearings; every sonar frame (polar intensity map) is saved together
with timing, so we can see what the target, rock and tank look like in OceanSim's sonar.

E2 (--num_sonars N): N tracker copies, each with its own sonar render product, to measure how
OceanSim's native one-render-product-per-sensor design scales on one GPU.

Run with the Isaac Sim 6.2 env:  python sim_eval/oceansim_sonar_probe.py --out $UTD_DATA_ROOT/sim_eval/e1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the repository (utracker.paths)
from utracker import paths  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--assets", default=paths.sim("OceanSim_assets"), help="OceanSim asset root")
parser.add_argument("--num_sonars", type=int, default=1)
parser.add_argument("--hori_res", type=int, default=1000, help="render width of the sonar camera (OceanSim example: 4000)")
parser.add_argument("--range_res", type=float, default=0.02)
parser.add_argument("--angular_res", type=float, default=0.5)
parser.add_argument("--max_range", type=float, default=6.0)
parser.add_argument("--tilt_deg", type=float, default=15.0, help="sonar pitch down from horizontal")
parser.add_argument("--target_refl", type=float, default=1.5)
parser.add_argument("--noise", action="store_true", help="keep OceanSim's default speckle/Rayleigh noise")
parser.add_argument("--timing_frames", type=int, default=60)
parser.add_argument("--inspect_only", action="store_true", help="print scene bounds and prim tree, then exit")
parser.add_argument("--gpu", type=int, default=0, help="render/physics GPU (do not use CUDA_VISIBLE_DEVICES with Isaac Sim)")
parser.add_argument("--camera", action="store_true", help="also save OceanSim UW_Camera frames at r=2,3,5 m, bearing 0")
parser.add_argument("--vehicle_usd", default=None, help="vehicle USD of the trackers and the target (default: OceanSim BROV_low.usd)")
parser.add_argument("--min_range", type=float, default=0.2)
parser.add_argument("--tracker_xyz", type=float, nargs=3, default=[-2.0, 0.0, -0.8])
parser.add_argument("--target_xyz", type=float, nargs=3, default=None,
                    help="static rig protocol (OceanSim Table II): target fixed here, no pose sweep; saves one frame (frame.npy)")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False})

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # vendored OceanSim sensors (see oceansim_vendor/)

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import warp as wp  # noqa: E402

wp.set_device(f"cuda:{args.gpu}")  # OceanSim allocates its sonar buffers on the preferred Warp device
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleXFormPrim  # noqa: E402
from isaacsim.core.utils.prims import get_prim_at_path  # noqa: E402
from isaacsim.core.utils.rotations import euler_angles_to_quat  # noqa: E402
try:  # Isaac Sim <= 5.x: Semantics API
    from isaacsim.core.utils.semantics import add_update_semantics as _add_update_semantics  # noqa: E402

    def set_reflectivity(prim, value: str) -> None:
        _add_update_semantics(prim=prim, type_label="reflectivity", semantic_label=value)

except ImportError:  # Isaac Sim 6.x: UsdSemantics Labels API
    from isaacsim.core.utils.semantics import add_labels  # noqa: E402

    def set_reflectivity(prim, value: str) -> None:
        add_labels(prim, labels=[value], instance_name="reflectivity")

from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from oceansim_vendor.ImagingSonarSensor import ImagingSonarSensor  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

os.makedirs(args.out, exist_ok=True)
assets = args.assets
world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)

add_reference_to_stage(usd_path=assets + "/collected_MHL/mhl_scaled.usd", prim_path="/World/mhl")
set_reflectivity(get_prim_at_path("/World/mhl/Mesh/mesh"), "1.0")
add_reference_to_stage(usd_path=assets + "/collected_rock/rock.usd", prim_path="/World/rock")
set_reflectivity(get_prim_at_path("/World/rock/Mesh/mesh"), "2.0")
SingleXFormPrim("/World/rock", translation=np.array([1.0, 0.1, -1.5]),
                orientation=euler_angles_to_quat(np.array([0.0, 0.0, 90.0]), degrees=True))

VEHICLE_USD = args.vehicle_usd or assets + "/Bluerov/BROV_low.usd"
add_reference_to_stage(usd_path=VEHICLE_USD, prim_path="/World/target")
set_reflectivity(get_prim_at_path("/World/target"), str(args.target_refl))
target = SingleXFormPrim("/World/target")

stage = omni.usd.get_context().get_stage()
if args.inspect_only:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for path in ["/World/mhl", "/World/rock", "/World/target"]:
        r = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        print(f"[bounds] {path}: min={tuple(round(v, 3) for v in r.GetMin())} max={tuple(round(v, 3) for v in r.GetMax())}")
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/target")):
        print("[target prim]", prim.GetPath(), prim.GetTypeName())
    app.close()
    raise SystemExit

trackers, sonars = [], []
for i in range(args.num_sonars):
    path = f"/World/tracker_{i}"
    add_reference_to_stage(usd_path=VEHICLE_USD, prim_path=path)
    trackers.append(SingleXFormPrim(path, translation=np.array(args.tracker_xyz) + np.array([0.0, 0.6 * i, 0.0])))
    sonars.append(
        ImagingSonarSensor(
            prim_path=path + "/sonar",
            name=f"sonar_{i}",
            translation=np.array([0.3, 0.0, 0.3]),
            orientation=euler_angles_to_quat(np.array([0.0, args.tilt_deg, 0.0]), degrees=True),
            min_range=args.min_range,
            max_range=args.max_range,
            range_res=args.range_res,
            angular_res=args.angular_res,
            hori_res=args.hori_res,
        )
    )

cam = None
if args.camera:
    from oceansim_vendor.UW_Camera import UW_Camera

    # Same mount and lens as the OceanSim sensor example.
    cam = UW_Camera(prim_path="/World/tracker_0/UW_camera", resolution=[960, 540], translation=np.array([0.3, 0.0, 0.1]))
    cam.set_focal_length(0.1 * 21)
    cam.set_clipping_range(0.1, 100)

world.reset()
for s in sonars:
    s.sonar_initialize(viewport=False, include_unlabelled=True)
if cam is not None:
    cam.initialize(viewport=False, writing_dir=os.path.join(args.out, "camera"))

noise_kw = {} if args.noise else {"gau_noise_param": 0.0, "ray_noise_param": 0.0}


phase = {"sim_step_render": 0.0, "sonar_model": 0.0}


def tick():
    t0 = time.perf_counter()
    world.step(render=True)
    wp.synchronize()
    t1 = time.perf_counter()
    for s in sonars:
        s.make_sonar_data(**noise_kw)
    wp.synchronize()
    phase["sim_step_render"] += t1 - t0
    phase["sonar_model"] += time.perf_counter() - t1


if args.target_xyz is not None:
    target.set_world_pose(position=np.array(args.target_xyz))


for _ in range(30):  # annotators need a few frames before they return data
    tick()

s0 = sonars[0]
f, ha, va = s0.get_focal_length(), s0.get_horizontal_aperture(), s0.get_vertical_aperture()
meta = {
    "args": vars(args),
    "frames": [],
    "camera": {
        "focal_length": f,
        "horizontal_aperture": ha,
        "vertical_aperture": va,
        "resolution": list(s0.get_resolution()),
        "effective_hfov_deg": float(np.rad2deg(2 * np.arctan(ha / (2 * f)))),
        "effective_vfov_deg": float(np.rad2deg(2 * np.arctan(va / (2 * f)))),
        "polar_bins": list(s0.r.shape),
    },
}
print("[camera]", json.dumps(meta["camera"]))
if args.target_xyz is not None:
    np.save(os.path.join(args.out, "frame.npy"), sonars[0].sonar_map.numpy())
elif args.num_sonars == 1:
    tracker_xyz = np.array([-2.0, 0.0, -0.8])
    for rng in [1.0, 2.0, 3.0, 4.0, 5.0]:
        for bearing in [-45.0, -20.0, 0.0, 20.0, 45.0]:
            b = np.deg2rad(bearing)
            pos = tracker_xyz + np.array([rng * np.cos(b), rng * np.sin(b), 0.0])
            target.set_world_pose(position=pos, orientation=euler_angles_to_quat(np.array([0.0, 0.0, 90.0]), degrees=True))
            for _ in range(3):
                tick()
            sm = sonars[0].sonar_map.numpy()  # (range_bins, azimuth_bins, 3): x, y, intensity
            name = f"r{rng:.0f}_b{bearing:+.0f}"
            np.save(os.path.join(args.out, f"{name}.npy"), sm)
            meta["frames"].append({"name": name, "range": rng, "bearing": bearing, "max_intensity": float(sm[..., 2].max())})
            if cam is not None and bearing == 0.0 and rng in (2.0, 3.0, 5.0):
                cam.render()  # writes camera/UW_image_<k>.png, k = 0, 1, 2 for r = 2, 3, 5
                meta.setdefault("camera_frames", []).append({"range": rng, "file": f"camera/UW_image_{len(meta.get('camera_frames', []))}.png"})

import subprocess  # noqa: E402

wp.synchronize()
phase = {k: 0.0 for k in phase}
t0 = time.perf_counter()
for _ in range(args.timing_frames):
    tick()
wp.synchronize()
dt = (time.perf_counter() - t0) / args.timing_frames
gpu = str(args.gpu)
mem_mib = subprocess.run(
    ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    capture_output=True, text=True,
).stdout.strip()
meta["timing"] = {
    "sec_per_frame": dt,
    "frames_per_sec": 1.0 / dt,
    "sonar_frames_per_sec": args.num_sonars / dt,
    "gpu_mem_used_mib": mem_mib,
    "phase_s_per_frame": {k: v / args.timing_frames for k, v in phase.items()},
    "timing_frames": args.timing_frames,
    "vehicle_usd": os.path.basename(VEHICLE_USD),
}
print("[timing]", json.dumps(meta["timing"]))
with open(os.path.join(args.out, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
app.close()
