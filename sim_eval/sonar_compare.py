"""Side-by-side sonar realism check: one RTX render per env (procedural seabed scene + target BlueROV ahead), turned
into images by both sonar models (OceanSim port vs physical FLS model). Saves fan plots and the raw polar images."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

from utracker import paths

parser = argparse.ArgumentParser()
parser.add_argument("--scenes", nargs="+", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--altitude", type=float, default=2.0, help="sonar height above the seabed at the env origin")
parser.add_argument("--tilt", type=float, default=20.0)
parser.add_argument("--target_range", type=float, default=4.0)
parser.add_argument("--range_max", type=float, default=10.0)
parser.add_argument("--vehicle_usd", default=paths.sim("assets_light", "BROV_light_20k.usda"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_physx.renderers import IsaacRtxRendererCfg  # noqa: E402
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg  # noqa: E402

from utracker.sim.sonar import ImagingSonar, ReflectivityLookup, SonarCfg  # noqa: E402

CFG = SonarCfg(range_max=args.range_max)


def quat(roll, pitch, yaw):
    q = quat_from_euler_xyz(*(torch.tensor([math.radians(v)]) for v in (roll, pitch, yaw)))[0]
    return tuple(float(v) for v in q)


def seabed_z(scene_path: str, x: float, y: float) -> float:
    from utracker.sim.scenes import load_height, sample_height

    h, size = load_height(scene_path)
    return sample_height(h, size, x, y)


@configclass
class CompareCfg(InteractiveSceneCfg):
    scene = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene", spawn=sim_utils.MultiUsdFileCfg(usd_path=args.scenes, random_choice=False))
    sonar = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Sonar",
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, args.altitude), rot=quat(0, args.tilt, 0), convention="world"),
        data_types=["distance_to_camera", "normals", "semantic_segmentation"],
        width=CFG.render_width, height=CFG.render_height,
        spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=2 * 10.0 * math.tan(math.radians(CFG.hfov) / 2),
                                         clipping_range=(CFG.range_min, CFG.range_max)),
        renderer_cfg=IsaacRtxRendererCfg(colorize_semantic_segmentation=False,
                                         global_settings=IsaacRtxRendererGlobalSettingsCfg(ambient_light_intensity=0.0)),
    )


sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device=args.device))
cfg = CompareCfg(num_envs=len(args.scenes), env_spacing=80.0)
scene = InteractiveScene(cfg)
# target BlueROV resting just above the seabed, straight ahead of the sonar, in every env
stage = sim_utils.get_current_stage()
from pxr import Gf, UsdGeom, UsdSemantics, Vt  # noqa: E402

for i, path in enumerate(args.scenes):
    z = seabed_z(path, args.target_range, 0.0)
    prim = stage.DefinePrim(f"/World/envs/env_{i}/Target")
    prim.GetReferences().AddReference(args.vehicle_usd)
    xf = UsdGeom.Xformable(prim)
    xf.AddTranslateOp().Set(Gf.Vec3d(args.target_range, 0.0, z + 0.15))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(0, 0, 70))
    UsdSemantics.LabelsAPI.Apply(prim, "reflectivity").CreateLabelsAttr(Vt.TokenArray(["1.80"]))
sim.reset()
for _ in range(10):
    sim.step(render=True)
    scene.update(sim.get_physics_dt())
cam = scene["sonar"]
out = {k: v.torch for k, v in cam.data.output.items()}
refl = ReflectivityLookup(cam.data.info["semantic_segmentation"] or {}, out["distance_to_camera"].device)(out["semantic_segmentation"][..., 0])
q = cam.data.quat_w_world.torch
g = torch.Generator(device=out["distance_to_camera"].device).manual_seed(0)
res = {}
for model in ("oceansim", "physical"):
    c = SonarCfg(range_max=args.range_max, model=model, num_beams=260 if model == "oceansim" else 256,
                 range_res=0.02 if model == "oceansim" else 0.03)
    s = ImagingSonar(c, out["distance_to_camera"].device, CFG.render_width, CFG.render_height)
    res[model] = (s(out["distance_to_camera"], out["normals"], refl, q, generator=g).cpu().numpy(),
                  [t.cpu().numpy() for t in s.fan_coords()])
os.makedirs(args.out, exist_ok=True)
np.savez_compressed(os.path.join(args.out, "aovs.npz"), dist=out["distance_to_camera"].cpu().numpy(),
                    normals=out["normals"].cpu().numpy(), refl=refl.cpu().numpy(), quat=q.cpu().numpy(),
                    width=CFG.render_width, height=CFG.render_height)
np.savez_compressed(os.path.join(args.out, "sonar_compare.npz"),
                    **{f"{m}_img": res[m][0] for m in res}, **{f"{m}_x": res[m][1][0] for m in res}, **{f"{m}_y": res[m][1][1] for m in res},
                    scenes=np.array(args.scenes))
print("saved", args.out, {m: res[m][0].shape for m in res})
app.close()
