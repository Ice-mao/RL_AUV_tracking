"""Collect a perception dataset in the student env for pretraining the student's attention fusion: the frames the
student receives (sonar polar image, camera image, with the sensor timing) and their simulator labels, which follow the
same timing: the target's token footprint ("attn_target"), per-token scene labels ("perc_labels": sonar first-hit
occupancy, camera near-field fraction), the target offset / visibility / rays ("aux"), the target's relative velocity,
own velocity + current, and proprio.

Driving: a teacher JIT plus Gaussian action noise and random-action bursts (states off the teacher's path: target off
centre, lost, close to obstacles), in the obstacle clutter env, a block of steps per curriculum level. Every
``--every``-th step of every env is stored, in shards of numpy arrays (images uint8, labels float16), with the env's
scene index for scene-held-out validation.

    python scripts/collect_perception.py --teacher $UTD_DATA_ROOT/teachers/v9_900.pt --out $UTD_DATA_ROOT/perception/c1
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", required=True)
parser.add_argument("--teacher_obs", default="map", choices=["v7", "v8", "map"], help="teacher observation: 74 / 87 / 380")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4])
parser.add_argument("--steps_per_level", type=int, default=300)
parser.add_argument("--every", type=int, default=2)
parser.add_argument("--noise", type=float, default=0.25)
parser.add_argument("--burst_p", type=float, default=0.01, help="per step: start a 1-3 s random-action burst")
parser.add_argument("--shard_steps", type=int, default=50, help="stored steps per shard")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
parser.add_argument("--target_usd", default=None, help="visual of the tracked vehicle (default: the BlueROV2)")
parser.add_argument("--geom_rand", action="store_true", help="per-episode sensor configuration: the student's images are "
                    "windows of the rendered ones (narrower / shifted camera, shorter-range / narrower sonar)")
parser.add_argument("--mount_jitter", type=float, nargs=2, default=None, metavar=("POS_M", "RPY_DEG"),
                    help="per-episode mount pose of each sensor, drawn independently for the sonar and the camera: position +- POS_M "
                    "per axis and roll / pitch / yaw +- RPY_DEG around the nominal mount (extrinsics randomisation)")
parser.add_argument("--geom_fixed", type=float, nargs=8, default=None,
                    help="one sensor configuration for every env (8 window fractions, as eval_student.py): test sets")
parser.add_argument("--sonar_model", default=None, choices=["physical", "oceansim", "geom", "physrn"],
                    help="sonar image-formation model of the env (default: physical, the calibrated chain)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
args.kit_args = (getattr(args, "kit_args", "") or "") + " --/crashreporter/url="  # crash dumps stay local (no upload)
app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utracker.distill.student_cfg import build_cfgs  # noqa: E402
from utracker.tasks.track3d_student import Track3DStudentEnv  # noqa: E402

KEYS = {"sonar": np.uint8, "rgb": np.uint8, "attn_target": np.uint8, "perc_labels": np.float16, "aux": np.float16,
        "aux_vel": np.float16, "aux_self": np.float16, "proprio": np.float16}


def main():
    opts = {"privileged_teacher": args.teacher_obs in ("v8", "map"), "teacher_map": args.teacher_obs == "map",
            "sensor_timing": True, "clutter": True, "target_weave": True, "target_usd": args.target_usd,
            "sonar_model": args.sonar_model, "geom_rand": args.geom_rand, "geom_fixed": args.geom_fixed,
            "mount_jitter": args.mount_jitter}
    kind, cfg, _ = build_cfgs(opts)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.curriculum.fixed_level = args.levels[0]
    cfg.episode_length_s = 150.0
    env = Track3DStudentEnv(cfg)
    jit = torch.jit.load(args.teacher, map_location=env.device)
    jit.eval()
    os.makedirs(args.out, exist_ok=True)
    E, dev = env.num_envs, env.device
    g = torch.Generator(device=dev).manual_seed(args.seed + 1)
    burst_left = torch.zeros(E, device=dev)
    burst_a = torch.zeros(E, 4, device=dev)
    if args.geom_rand or args.geom_fixed:
        KEYS["sensor_geom"] = np.float32
    buf = {k: [] for k in list(KEYS) + ["scene", "level", "kind", "water", "env"]}
    shard, saved = 0, 0

    def flush():
        nonlocal shard, buf
        if not buf["sonar"]:
            return
        arrs = {k: np.concatenate(v) for k, v in buf.items()}
        np.savez(os.path.join(args.out, f"shard_{shard:03d}.npz"), **arrs)
        print(f"[collect] shard {shard}: {len(arrs['sonar'])} frames", flush=True)
        shard += 1
        buf = {k: [] for k in buf}

    for lv in args.levels:
        env.cfg.curriculum.fixed_level = lv
        obs, _ = env.reset()
        for t in range(args.steps_per_level):
            with torch.inference_mode():
                a = jit({"policy": obs["policy"]})
            a = a + args.noise * torch.randn(a.shape, device=dev, generator=g)
            start = (burst_left <= 0) & (torch.rand(E, device=dev, generator=g) < args.burst_p)
            burst_left = torch.where(start, 1.0 + 2.0 * torch.rand(E, device=dev, generator=g), burst_left - env.step_dt)
            burst_a = torch.where(start[:, None], 2 * torch.rand(E, 4, device=dev, generator=g) - 1, burst_a)
            a = torch.where((burst_left > 0)[:, None], burst_a, a).clamp(-1, 1)
            obs, *_ = env.step(a)
            if t % args.every:
                continue
            for k, dt in KEYS.items():
                x = obs[k]
                if k == "perc_labels":
                    x = x.float()
                buf[k].append(x.cpu().numpy().astype(dt))
            buf["scene"].append(env.scene_idx.cpu().numpy().astype(np.int16))
            buf["level"].append(np.full(E, lv, np.int8))
            buf["kind"].append(env.env_kind.cpu().numpy().astype(np.int8))
            buf["water"].append(env.water_type.cpu().numpy().astype(np.int8))
            buf["env"].append(np.arange(E, dtype=np.int16))
            saved += 1
            if saved % args.shard_steps == 0:
                flush()
    flush()
    json.dump({"teacher": args.teacher, "levels": args.levels, "steps_per_level": args.steps_per_level, "every": args.every,
               "noise": args.noise, "burst_p": args.burst_p, "num_envs": E, "shards": shard,
               "attn_tokens_sonar": list(cfg.sensors.attn_tokens_sonar), "attn_tokens_cam": list(cfg.sensors.attn_tokens_cam),
               "sonar_hfov": cfg.sensors.sonar_hfov, "sonar_range": list(cfg.sensors.sonar_range), "cam_hfov": cfg.sensors.cam_hfov},
              open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print(f"[collect] done: {saved * E} frames in {shard} shards -> {args.out}", flush=True)
    env.close()


main()
app.close()
