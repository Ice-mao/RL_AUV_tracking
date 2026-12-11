"""Evaluate a tracking policy (an rsl_rl checkpoint, or the scripted pursuit baseline) on the 3D env: per scene kind,
detection rates, distance to the target, belief error, collision / lost rates and mean episode return."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="rsl_rl model_*.pt; omit for the pursuit baseline")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--steps", type=int, default=900)
parser.add_argument("--plant", default="fossen")
parser.add_argument("--out", default=None, help="write the metrics as JSON here")
parser.add_argument("--hard", action="store_true", help="faster target (0.3-0.7 m/s), escape manoeuvres, burst dropouts")
parser.add_argument("--level", type=int, default=None, help="evaluate at one curriculum level (0-4)")
parser.add_argument("--ray_fov", type=float, default=None,
                    help="blind the policy's distance rays outside +-ray_fov deg of the heading (they read max range), "
                         "keeping up/down: what a front sonar + DVL altitude could provide")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import json  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

from utracker.sim import rov  # noqa: E402
from utracker.tasks.track3d import Track3DEnv, Track3DEnvCfg  # noqa: E402


def pursuit(env):
    pt, _, _, _ = env._local()
    p = pt[:, :3] - env.origins
    R = rov.quat_to_rot(pt[:, 3:7])
    rel = (R.transpose(1, 2) @ (env.ekf.x[:, :3] - p)[..., None])[..., 0]
    d = torch.linalg.norm(rel[:, :2], dim=-1)
    b = torch.atan2(rel[:, 1], rel[:, 0])
    vx = (0.8 * (d - 1.75)) * torch.cos(b).clamp_min(0)
    front = env.ray_feat[:, env.cfg.ray_az: env.cfg.ray_az + 2].amin(-1) * env.cfg.ray_range
    vx = torch.where(front < 1.0, torch.minimum(vx, torch.zeros_like(vx)), vx)
    return (torch.stack([vx, 0.5 * rel[:, 1] * (d < 3).float(), 0.8 * rel[:, 2], 1.5 * b], -1) / env.action_scale).clamp(-1, 1)


def main():
    cfg = Track3DEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.vehicle.plant = args.plant
    cfg.curriculum.fixed_level = args.level if args.level is not None else 0
    if args.hard:
        cfg.pilot.vx_max = (0.3, 0.7)
        cfg.pilot.weights = (0.06, 0.32, 0.12, 0.08, 0.10, 0.12, 0.10, 0.10)
        cfg.detector.dropout_p = 0.02
    env = Track3DEnv(cfg)
    if args.ray_fov is not None:
        import math

        d = env.rays
        az = torch.atan2(d[:, 1], d[:, 0]).abs()
        blind = (az > math.radians(args.ray_fov)) & (d[:, 2].abs() < 0.99)
        rays_fn = env.field.rays

        def masked(*a, **k):
            r = rays_fn(*a, **k)
            return torch.where(blind[None], torch.full_like(r, env.cfg.ray_range), r)

        env.field.rays = masked
        print(f"[eval] rays blinded outside +-{args.ray_fov} deg: {int(blind.sum())}/{len(blind)}", flush=True)
    policy = None
    if args.checkpoint:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
        from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version

        from utracker.tasks.agents import Track3DTeacherPPOCfg

        agent = handle_deprecated_rsl_rl_cfg(Track3DTeacherPPOCfg(), check_rsl_rl_version())
        agent.device = args.device
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = create_rsl_rl_runner(wrapped, agent, log_dir=None)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=env.device)
    obs, _ = env.reset()
    import json as _j

    uniq = sorted({p[: -len("_col.usda")] + ".usda" if p.endswith("_col.usda") else p for p in env._scene_paths})
    kind_of_scene = [(_j.load(open(os.path.splitext(p)[0] + ".json")).get("kind", "seabed")) for p in uniq]
    env_kind = [kind_of_scene[i] for i in env.scene_idx.tolist()]
    names = sorted(set(env_kind))
    kmask = {k: torch.tensor([e == k for e in env_kind], device=env.device) for k in names}
    acc = {k: {"sonar": 0.0, "cam": 0.0, "zone": 0.0, "dist": 0.0, "bel_err": 0.0, "steps": 0, "collisions": 0, "lost": 0, "ends": 0} for k in names}
    ret = torch.zeros(env.num_envs, device=env.device)
    returns = {k: [] for k in names}
    for t in range(args.steps):
        with torch.inference_mode():
            a = policy(obs) if policy is not None else pursuit(env)
        obs, r, term, trunc, _ = env.step(a)
        ret += r
        pt, _, pg, _ = env._local()
        dist = torch.linalg.norm(pg[:, :3] - pt[:, :3], dim=-1)
        be = torch.linalg.norm(env.ekf.x[:, :3] - (pg[:, :3] - env.origins), dim=-1)
        done = term | trunc
        for k, m in kmask.items():
            a_ = acc[k]
            a_["sonar"] += float(env.seen_sonar[m].float().sum())
            a_["cam"] += float(env.seen_cam[m].float().sum())
            a_["zone"] += float(env.in_zone[m].float().sum())
            a_["dist"] += float(dist[m].sum())
            a_["bel_err"] += float(be[m].clamp(max=20).sum())
            a_["steps"] += int(m.sum())
            a_["collisions"] += int((env.term_collided & m).sum())
            a_["lost"] += int((env.term_lost & m).sum())
            a_["ends"] += int((done & m).sum())
            returns[k] += ret[done & m].tolist()
        ret = torch.where(done, torch.zeros_like(ret), ret)
    res = {}
    for k, a_ in acc.items():
        s = max(a_["steps"], 1)
        hours = s * env.step_dt / 3600
        res[k] = {"in_zone": a_["zone"] / s, "sonar_seen": a_["sonar"] / s, "camera_seen": a_["cam"] / s, "mean_dist_m": a_["dist"] / s,
                  "belief_err_m": a_["bel_err"] / s, "collisions_per_h": a_["collisions"] / hours, "lost_per_h": a_["lost"] / hours,
                  "episodes": a_["ends"], "mean_return": (sum(returns[k]) / len(returns[k])) if returns[k] else None}
    tag = (os.path.basename(args.checkpoint) if args.checkpoint else "pursuit") + f"@L{cfg.curriculum.fixed_level}" \
        + (f"_fov{args.ray_fov:g}" if args.ray_fov is not None else "")
    print("[eval]", tag, json.dumps(res, indent=1), flush=True)
    if args.out:
        json.dump({"policy": tag, "metrics": res}, open(args.out, "w"), indent=1)


main()
app.close()
