"""Simulated vs real sonar images, by the same statistics. Renders the student sonar (full-resolution polar image of the
sonar model -> cartesian fan 912 x 503, the size of the RGBS50 Oculus frames) in pool scenes with the target in
front, and compares background statistics with RGBS50's pool sequences (sim_eval/real_sonar_stats.py numbers, or
--real_dir to recompute): fan background median / p90 (pixels below the frame's 98th percentile), speckle contrast
(std / mean in 9 x 9 windows), boresight streak (centre columns / neighbours), and the median by range. Writes a
sheet of sim and real fans side by side. Run with --enable_cameras.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--kinds", nargs="*", default=["pool"])
parser.add_argument("--gain_db", type=float, default=14.0)
parser.add_argument("--gamma", type=float, default=0.7)
parser.add_argument("--noise_db", type=float, default=-56.0)
parser.add_argument("--volume_db", nargs="*", default=[None], help="one or more values (None: off); a sheet each")
parser.add_argument("--streak", type=float, default=0.0)
parser.add_argument("--model", default=None)
parser.add_argument("--real_dir", default=None, help="RGBS50 root: also tile real frames into the sheet")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from utracker.sim.sonar import fan_image  # noqa: E402
from utracker.tasks.track3d import rov_yaw  # noqa: E402
from utracker.tasks.track3d_student import Track3DStudentEnv, Track3DStudentEnvCfg  # noqa: E402

POSES = [(2.0, 0, 0.0, 90), (3.0, 20, 0.1, 0), (2.5, -25, -0.1, 45), (1.8, 10, 0.0, 180), (4.0, -10, 0.2, 90), (2.2, 35, 0.0, 30)]
H_FAN, HALF = 503, 65.0


def fan_stats(imgs: np.ndarray, apex=(455.5, 502.0), R=500.0) -> dict:
    """The statistics of sim_eval/real_sonar_stats.py on (N, 503, 912) uint8 fans."""
    yy, xx = np.mgrid[:imgs.shape[1], :imgs.shape[2]]
    rr = np.hypot(xx - apex[0], yy - apex[1]) / R
    ang = np.degrees(np.arctan2(xx - apex[0], apex[1] - yy))
    fan = (np.abs(ang) < HALF - 2) & (rr > 0.08) & (rr < 0.97)
    st = {"median": [], "p90": [], "contrast": [], "streak": []}
    prof = []
    cx = int(round(apex[0]))
    rows = (rr[:, cx] > 0.15) & (rr[:, cx] < 0.95)
    for im in imgs.astype(np.float32):
        bg = fan & (im < np.percentile(im[fan], 98))
        b = im[bg]
        st["median"].append(np.median(b))
        st["p90"].append(np.percentile(b, 90))
        w = sliding_window_view(np.where(bg, im, np.nan), (9, 9))[::9, ::9]
        with np.errstate(all="ignore"):
            m, sd = np.nanmean(w, (-1, -2)), np.nanstd(w, (-1, -2))
        ok = (m > 2) & np.isfinite(sd)
        st["contrast"].append(float(np.median(sd[ok] / m[ok])) if ok.any() else float("nan"))
        c = im[rows, cx - 1: cx + 2].mean()
        side = np.concatenate([im[rows, cx - 40: cx - 10], im[rows, cx + 10: cx + 40]], 1).mean()
        st["streak"].append(float(c / max(side, 1e-3)))
        prof.append([float(np.median(im[bg & (rr >= a) & (rr < a + 0.089)])) for a in np.arange(0.08, 0.97, 0.089)])
    out = {k: round(float(np.nanmedian(v)), 3) for k, v in st.items()}
    out["range_profile"] = np.median(np.array(prof), 0).round(1).tolist()
    return out


def place_target(env):
    E = env.num_envs
    pt, _, _, _ = env._local()
    yaw = rov_yaw(pt[:, 3:7])
    p = torch.tensor([POSES[i % len(POSES)] for i in range(E)], device=env.device, dtype=torch.float32)
    a = yaw + torch.deg2rad(p[:, 1])
    pos = pt[:, :3] + torch.stack([p[:, 0] * torch.cos(a), p[:, 0] * torch.sin(a), p[:, 2]], -1)
    ty = yaw + torch.deg2rad(p[:, 3])
    quat = torch.stack([torch.zeros_like(ty), torch.zeros_like(ty), torch.sin(ty / 2), torch.cos(ty / 2)], -1)
    ids = torch.arange(E, device=env.device)
    env.target.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], -1), env_ids=ids)
    env.target.write_root_velocity_to_sim_index(root_velocity=torch.zeros(E, 6, device=env.device), env_ids=ids)


def main():
    cfg = Track3DStudentEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.scene_kinds = tuple(args.kinds)
    cfg.curriculum.fixed_level = 2
    env = Track3DStudentEnv(cfg)
    if args.model:
        env.sonar_cfg.model = args.model
    env.reset()
    E, dev = env.num_envs, env.device
    for _ in range(3):
        place_target(env)
        env.step(torch.zeros(E, 4, device=dev))
    T = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
    son = env.scene["sonar"]
    so = {k: T(v) for k, v in son.data.output.items()}
    refl = env._reflectivity(so["semantic_segmentation"][..., 0])
    full = lambda v: torch.full((E,), float(v), device=dev)  # noqa: E731
    for vol in args.volume_db:
        vol = None if vol in (None, "None") else float(vol)
        img = env.sonar_model(so["distance_to_camera"], so["normals"], refl, T(son.data.quat_w_world), generator=env.gen,
                              gain_db=full(args.gain_db), noise_db=full(args.noise_db), gamma=full(args.gamma),
                              volume_db=full(vol) if vol is not None else None, streak=full(args.streak))
        fans = (fan_image(img, env.sonar_cfg, H_FAN).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        stats = fan_stats(fans)
        tag = f"{env.sonar_cfg.model} gain {args.gain_db} gamma {args.gamma} noise {args.noise_db} vol {vol} streak {args.streak}"
        print("[realism] sim", tag, json.dumps(stats), flush=True)
        sheet(fans, tag, args.out.replace(".jpg", f"_vol{vol}.jpg"))
    env.close()


def sheet(fans, tag, out):
    tiles = [(Image.fromarray(f), f"sim {i}") for i, f in enumerate(fans[:4])]
    if args.real_dir:
        for s, i in [("uuv1", 300), ("uuv5", 400), ("uuv9", 200), ("uuv12", 600)]:
            f = glob.glob(f"{args.real_dir}/{s}/sonar/img/{i}.jpg")[0]
            tiles.append((Image.open(f).convert("L").resize((912, 503)), f"RGBS50 {s} #{i}"))
    w, h = 912 // 2, 503 // 2
    canvas = Image.new("RGB", (4 * w, (len(tiles) + 3) // 4 * (h + 14) + 14), "white")
    ImageDraw.Draw(canvas).text((4, 1), tag, fill="black")
    for k, (t, name) in enumerate(tiles):
        x, y = (k % 4) * w, 14 + (k // 4) * (h + 14)
        canvas.paste(t.convert("RGB").resize((w, h), Image.BILINEAR), (x, y + 14))
        ImageDraw.Draw(canvas).text((x + 4, y + 1), name, fill="black")
    canvas.save(out, quality=90)


main()
app.close()
