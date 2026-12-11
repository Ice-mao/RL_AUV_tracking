"""Dump the sonar's render buffers (range, normals, reflectivity, target pixels, orientation, distances to the surface and
the bottom) from the student env, for offline studies of the image formation (sim_eval/sonar_s2r_calib.py): every model
variant is then rendered from the same geometry. The target is placed at random around the tracker (1-4.5 m, +-55 deg,
+-0.3 m, any heading). Also saves the env's own student frames (sonar 128 x 128, camera 128 x 72) with the sim-to-real
artifacts on (--s2r), a smoke test of that path. Run with --enable_cameras.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--rounds", type=int, default=10)
parser.add_argument("--kinds", nargs="*", default=["pool"])
parser.add_argument("--level", type=int, default=2)
parser.add_argument("--s2r", action="store_true", help="sonar and camera sim-to-real artifacts on in the env's frames")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True, help="output .pt")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import math  # noqa: E402

import torch  # noqa: E402

from utracker.tasks.track3d import rov_yaw  # noqa: E402
from utracker.tasks.track3d_student import Track3DStudentEnv, Track3DStudentEnvCfg  # noqa: E402


def place_target(env, gen):
    E, dev = env.num_envs, env.device
    pt, _, _, _ = env._local()
    yaw = rov_yaw(pt[:, 3:7])
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(E, device=dev, generator=gen)  # noqa: E731
    rng, brg, dz, hdg = u(1.0, 4.5), torch.deg2rad(u(-55, 55)), u(-0.3, 0.3), u(-math.pi, math.pi)
    a = yaw + brg
    pos = pt[:, :3] + torch.stack([rng * torch.cos(a), rng * torch.sin(a), dz], -1)
    quat = torch.stack([torch.zeros_like(hdg), torch.zeros_like(hdg), torch.sin(hdg / 2), torch.cos(hdg / 2)], -1)
    ids = torch.arange(E, device=dev)
    env.target.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], -1), env_ids=ids)
    env.target.write_root_velocity_to_sim_index(root_velocity=torch.zeros(E, 6, device=dev), env_ids=ids)


def main():
    cfg = Track3DStudentEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.scene_kinds = tuple(args.kinds)
    cfg.curriculum.fixed_level = args.level
    cfg.seed = args.seed
    cfg.sensors.sonar_s2r = cfg.sensors.cam_s2r = args.s2r
    env = Track3DStudentEnv(cfg)
    E, dev = env.num_envs, env.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    T = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
    keep = {k: [] for k in ("dist", "normals", "refl", "tgt", "quat", "up", "down", "kind", "sonar", "rgb")}
    for rd in range(args.rounds):
        env.reset()
        for _ in range(3):
            place_target(env, gen)
            obs, *_ = env.step(torch.zeros(E, env.cfg.action_space if isinstance(env.cfg.action_space, int) else 4, device=dev))
        son = env.scene["sonar"]
        so = {k: T(v) for k, v in son.data.output.items()}
        refl = env._reflectivity(so["semantic_segmentation"][..., 0])
        pt, _, _, _ = env._local()
        p = pt[:, :3] - env.origins
        zs = cfg.sensors.sonar_pos[2]
        up = env.scene_hi[:, 2] - (p[:, 2] + zs)
        down = env.field.rays(p, torch.eye(3, device=dev).expand(E, 3, 3), torch.tensor([[0.0, 0.0, -1.0]], device=dev),
                              max_range=20.0, iters=32)[:, 0] + zs
        sonar, rgb = env._frame[0], env._frame[1]
        keep["dist"].append(so["distance_to_camera"][..., 0].half().cpu())
        keep["normals"].append(so["normals"][..., :3].half().cpu())
        keep["refl"].append(refl.half().cpu())
        keep["tgt"].append(env._last_tgt_px.cpu())
        keep["quat"].append(T(son.data.quat_w_world).cpu())
        keep["up"].append(up.cpu())
        keep["down"].append(down.cpu())
        keep["kind"].append(env.scene_idx.cpu() if hasattr(env, "scene_idx") else torch.zeros(E))
        keep["sonar"].append(sonar.cpu())
        keep["rgb"].append(rgb.cpu())
        print(f"[dump] round {rd}: target pixels in {int((env._last_tgt_px.flatten(1).any(1)).sum())}/{E} envs, "
              f"tgt ids {sorted(env._tgt_ids)}, up {up.mean():.2f} down {down.mean():.2f}", flush=True)
    out = {k: torch.cat(v) for k, v in keep.items()}
    out["kinds"] = list(args.kinds)
    torch.save(out, args.out)
    print(f"[dump] {out['dist'].shape[0]} frames -> {args.out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
