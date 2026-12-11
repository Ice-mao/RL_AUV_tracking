"""Train the 3D tracking teacher with rsl_rl PPO on the Isaac Lab env (utracker.tasks.track3d).

    python scripts/train_track3d_teacher.py --device cuda:0 --num_envs 4096 --max_iterations 3000 \
        --log_root $UTD_DATA_ROOT/runs/track3d
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

from utracker import paths

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--log_root", default=paths.data("runs", "track3d"))
parser.add_argument("--run_name", default="")
parser.add_argument("--plant", default="fossen")
parser.add_argument("--kinds", nargs="+", default=None)
parser.add_argument("--max_scenes", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", default=None, help="checkpoint .pt to resume from")
parser.add_argument("--logger", default="wandb", choices=["wandb", "tensorboard"])
parser.add_argument("--wandb_project", default="utracker-teacher")
parser.add_argument("--dist", default="gaussian", choices=["gaussian", "beta"], help="actor output distribution")
parser.add_argument("--actor_ray_fov", type=float, default=None, help="actor sees rays only within +-deg (sensor-aligned)")
parser.add_argument("--obstacles", type=int, default=1, help="per-episode random obstacles")
parser.add_argument("--meshes", type=int, default=1, help="include the mesh obstacles")
parser.add_argument("--privileged_actor", action="store_true", help="teacher v8: privileged target/current obs (+13)")
parser.add_argument("--privileged_map", action="store_true",
                    help="teacher v9: all-around rays + local distance-field grid on the actor (+293)")
parser.add_argument("--target_weave", action="store_true", help="target pilot WEAVE manoeuvre (flies close around obstacles)")
parser.add_argument("--clutter", action="store_true", help="obstacle clutter around the start, home-biased target GOTO")
parser.add_argument("--kicks", action="store_true", help="random disturbance kicks by level")
parser.add_argument("--episode_s", type=float, default=None, help="episode length [s] (default 90)")
parser.add_argument("--entropy_coef", type=float, default=None)
parser.add_argument("--resume_weights_only", action="store_true", help="--resume loads actor/critic only (new optimizer, iteration 0)")
parser.add_argument("--student_detectors", action="store_true",
                    help="synthetic detectors with the student sensors' parameters (M750d 6 m range, ZED2 94 deg FOV)")
parser.add_argument("--gamma", type=float, default=None)
parser.add_argument("--map_seen_only", action="store_true",
                    help="teacher v11: the actor's obstacle map holds only the obstacles the student's sensors have seen so far")
parser.add_argument("--forward_only", action="store_true",
                    help="teacher v11: actions [vx, vz, wz] (no strafing, slow reverse only); a 4-action --resume is cut down")
parser.add_argument("--reverse_max", type=float, default=None, help="forward_only: fastest reverse [m/s] (default 0.1)")
parser.add_argument("--target_avoids_tracker", action="store_true", help="the target's safety reflex keeps clear of the tracker too")
parser.add_argument("--decimation", type=int, default=None, help="physics ticks per policy step (default 10 = 10 Hz; 2 = 50 Hz)")
parser.add_argument("--detect_hz", type=float, default=None, help="synthetic detector rate [Hz] (default: every policy step)")
parser.add_argument("--action_lpf_hz", type=float, default=None, help="first-order low-pass of the executed command [Hz]")
parser.add_argument("--lam", type=float, default=None, help="GAE lambda")
parser.add_argument("--steps_per_env", type=int, default=None, help="rollout length per env and iteration")
parser.add_argument("--caps_temporal", type=float, default=0.0, help="CAPS: weight of ||mu(o_t) - mu(o_t+1)|| (utracker.distill.caps)")
parser.add_argument("--caps_spatial", type=float, default=0.0, help="CAPS: weight of ||mu(o) - mu(o + eps)||")
parser.add_argument("--caps_sigma", type=float, default=0.05, help="CAPS: std of eps in the normalized observation space")
parser.add_argument("--caps_highpass", type=float, default=0.0, help="weight of ||mu(o_t) - its (2k+1)-step centred moving "
                    "average|| (frequency-selective CAPS variant)")
parser.add_argument("--caps_window", type=int, default=5, help="k of --caps_highpass")
parser.add_argument("--lr", type=float, default=None, help="initial step size (adaptive schedule)")
parser.add_argument("--start_level", type=int, default=None, help="curriculum level of every env at the start (fine-tuning "
                    "a trained teacher: 4; default 0)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import os  # noqa: E402
from datetime import datetime  # noqa: E402

import math  # noqa: E402

import torch  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version  # noqa: E402

from utracker.tasks.agents import Track3DTeacherPPOCfg  # noqa: E402
from utracker.tasks.track3d import Track3DEnv, Track3DEnvCfg, obs_dims  # noqa: E402


def _actions_cut(path, actor_sd, log_dir):
    """A [vx, vy, vz, wz] checkpoint -> one for a [vx, vz, wz] actor: the vy rows of the output layer / std dropped.
    -> (path to load, whether anything was cut); a checkpoint that already has 3 actions is returned as it is."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    cut = False
    for k, v in sd.items():
        if k in actor_sd and v.dim() >= 1 and v.shape[0] == 4 and actor_sd[k].shape[0] == 3:
            sd[k] = v[[0, 2, 3]]
            cut = True
            print(f"[train] {k}: 4 -> 3 actions", flush=True)
    if not cut:
        return path, False
    out = os.path.join(log_dir, "init_forward_actions.pt")
    torch.save(ck, out)
    return out, True


def main():
    env_cfg = Track3DEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.seed = args.seed
    env_cfg.vehicle.plant = args.plant
    if args.kinds:
        env_cfg.scene_kinds = tuple(args.kinds)
    env_cfg.max_scenes_per_kind = args.max_scenes
    env_cfg.actor_ray_fov = args.actor_ray_fov
    env_cfg.obstacles.enabled = bool(args.obstacles)
    env_cfg.obstacles.meshes = bool(args.meshes)
    env_cfg.privileged_actor = args.privileged_actor
    env_cfg.privileged_map = args.privileged_map
    env_cfg.kicks = args.kicks
    env_cfg.target_weave = args.target_weave
    env_cfg.clutter = args.clutter
    env_cfg.map_seen_only = args.map_seen_only
    env_cfg.action_mode = "forward" if args.forward_only else "holonomic"
    if args.reverse_max is not None:
        env_cfg.reverse_max = args.reverse_max
    env_cfg.pilot.avoid_chaser = args.target_avoids_tracker
    if args.episode_s:
        env_cfg.episode_length_s = args.episode_s
    if args.start_level is not None:
        env_cfg.curriculum.start_level = args.start_level
    if args.student_detectors:
        from utracker.tasks.track3d_student import student_detectors

        student_detectors(env_cfg)
    if args.decimation:
        env_cfg.decimation = args.decimation
        env_cfg.sim.render_interval = args.decimation
    if args.detect_hz:
        env_cfg.detect_hz = args.detect_hz
    if args.action_lpf_hz:
        env_cfg.action_lpf_hz = args.action_lpf_hz
    env_cfg.observation_space, env_cfg.state_space = obs_dims(env_cfg)  # __post_init__ ran without the options
    agent_cfg = Track3DTeacherPPOCfg()
    agent_cfg.device = args.device
    agent_cfg.seed = args.seed
    if args.max_iterations:
        agent_cfg.max_iterations = args.max_iterations
    agent_cfg.logger = args.logger
    if args.gamma is not None:
        agent_cfg.algorithm.gamma = args.gamma
    if args.entropy_coef is not None:
        agent_cfg.algorithm.entropy_coef = args.entropy_coef
    if args.lam is not None:
        agent_cfg.algorithm.lam = args.lam
    if args.steps_per_env:
        agent_cfg.num_steps_per_env = args.steps_per_env
    if args.dist == "beta":
        from utracker.tasks.agents import BetaDistributionCfg

        agent_cfg.actor.distribution_cfg = BetaDistributionCfg()
    if args.caps_temporal > 0 or args.caps_spatial > 0 or args.caps_highpass > 0:
        from utracker.tasks.agents import RslRlCapsPpoAlgorithmCfg

        caps = RslRlCapsPpoAlgorithmCfg()
        for k in agent_cfg.algorithm.__dataclass_fields__:
            if k != "class_name":
                setattr(caps, k, getattr(agent_cfg.algorithm, k))
        caps.caps_temporal, caps.caps_spatial, caps.caps_sigma = args.caps_temporal, args.caps_spatial, args.caps_sigma
        caps.caps_highpass, caps.caps_window = args.caps_highpass, args.caps_window
        agent_cfg.algorithm = caps
    if args.lr is not None:
        agent_cfg.algorithm.learning_rate = args.lr
    agent_cfg.wandb_project = args.wandb_project  # needs WANDB_API_KEY in the environment
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    log_dir = os.path.join(args.log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.run_name}" if args.run_name else ""))
    os.makedirs(log_dir, exist_ok=True)
    raw_env = Track3DEnv(env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    runner = create_rsl_rl_runner(env, agent_cfg, log_dir=log_dir)
    if args.resume:
        path, cut = _actions_cut(args.resume, runner.alg.actor.state_dict(), log_dir) if args.forward_only else (args.resume, False)
        if args.resume_weights_only or cut:  # (a 4-action checkpoint cut down has no matching optimizer state)
            runner.load(path, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
        else:
            runner.load(path)
    # per-scene difficulty table next to the checkpoints
    import json

    from utracker.tasks.track3d import base_path

    uniq = sorted({base_path(p) for p in raw_env._scene_paths})
    counts = torch.bincount(raw_env.scene_idx, minlength=len(uniq)).tolist()
    table = [{"scene": os.path.basename(p), "envs": c, "clutter": round(float(cl), 3), "score": round(float(sc), 3), "tier": int(t)}
             for p, c, cl, sc, t in zip(uniq, counts, raw_env.scene_clutter, raw_env.scene_score, raw_env.scene_tier)]
    json.dump(table, open(os.path.join(log_dir, "scenes.json"), "w"), indent=1)  # tier metrics are logged as scalars
    print(f"[train] logging to {log_dir}", flush=True)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)


main()
app.close()
