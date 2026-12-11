"""Stage B: distill the track3d teacher into the sonar + camera student with online DAgger (utracker.distill.GuidedPPO,
the user's ExpertGuidance guide) in the rendered student env (UTracker-Track3D-Student-v0).

    python scripts/train_student.py --device cuda:0 --num_envs 512 --teacher $UTD_DATA_ROOT/teachers/v7_1500.pt
Runs with cameras enabled. Without internet: use --logger wandb with WANDB_MODE=offline and sync later.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

from isaaclab.app import AppLauncher

from utracker import paths

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--save_interval", type=int, default=None, help="iterations between checkpoints (default: the runner config's 50)")
parser.add_argument("--teacher", default=None, help="teacher JIT (scripts/export_teacher.py)")
parser.add_argument("--modalities", default="sonar,rgb", help="student image inputs: sonar,rgb | sonar | rgb")
parser.add_argument("--blend_warmup", type=int, default=None, help="iterations driven by the teacher")
parser.add_argument("--blend_decay", type=int, default=None, help="iterations of linear hand-over")
parser.add_argument("--num_steps_per_env", type=int, default=None)
parser.add_argument("--mini_batches", type=int, default=None)
parser.add_argument("--learning_epochs", type=int, default=None)
parser.add_argument("--level", type=int, default=None, help="fixed curriculum level (default: adaptive curriculum)")
parser.add_argument("--max_scenes", type=int, default=None)
parser.add_argument("--log_root", default=paths.data("runs", "student"))
parser.add_argument("--run_name", default="")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", default=None)
parser.add_argument("--logger", default="wandb", choices=["wandb", "tensorboard"])
parser.add_argument("--wandb_project", default="utracker-student")
parser.add_argument("--learner_device", default=None, help="train the student on another GPU than the renderer (e.g. cuda:1)")
parser.add_argument("--oracle", action="store_true",
                    help="V3 check: perfect perception (target offset when visible + front rays) + proprio, GRU, no rendering")
parser.add_argument("--aux_vel", action="store_true", help="also supervise the target's relative velocity (motion model)")
parser.add_argument("--aux_self", action="store_true", help="also decode own true velocity + current (state estimation)")
parser.add_argument("--flow_samples", type=int, default=1, help="chunk students: (noise, flow time) draws per state in the flow-matching loss")
parser.add_argument("--tau_stratified", action="store_true", help="chunk students: stratified flow times over the mini-batch")
parser.add_argument("--lr_warmup", type=int, default=0, help="linear step-size warm-up over this many iterations (all groups)")
parser.add_argument("--save_init", action="store_true", help="write model_init.pt (the weights before any update) and exit")
parser.add_argument("--aux_belief", action="store_true", help="also decode the teacher's filter state of the target (belief "
                    "distillation: position, velocity, uncertainty, seen flags, time since seen) from the memory")
parser.add_argument("--aux_map", action="store_true",
                    help="also decode the teacher's all-round obstacle map (rays + SDF grid, needs --teacher_map) from the memory")
parser.add_argument("--rnn", default=None, choices=["gru", "lstm"])
parser.add_argument("--rnn_hidden", type=int, default=None)
parser.add_argument("--init_std", type=float, default=None, help="student action std (frozen in pure distillation)")
parser.add_argument("--modality_dropout", type=float, default=None)
parser.add_argument("--no_last_action", action="store_true", help="no previous action in proprio")
parser.add_argument("--executed_last_action", action="store_true",
                    help="ablation: proprio carries the executed (teacher-blended) previous action instead of the student's own")
parser.add_argument("--privileged_teacher", action="store_true", help="the env emits the 87-d privileged teacher obs (v8)")
parser.add_argument("--teacher_map", action="store_true", help="... plus the teacher's obstacle map (v9, +293)")
parser.add_argument("--sensor_timing", type=int, default=1,
                    help="1: per-stream sensor rates / latency / drops (utracker.sim.sensor_timing); 0: the earlier timing")
parser.add_argument("--lr", type=float, default=None)
parser.add_argument("--train_subset", type=float, default=1.0,
                    help="diagnostic: each update uses this share of the envs' rollouts (with --num_envs larger by 1/share)")
parser.add_argument("--subset_top", type=float, default=1.0,
                    help="share of that subset taken by the largest student-teacher command gap; the rest is random")
parser.add_argument("--lr_final", type=float, default=None,
                    help="cosine-anneal the step size over this run down to this value (every optimizer group keeps its "
                         "ratio, e.g. the slower perception); a resumed run starts from its checkpoint's step sizes")
parser.add_argument("--fusion", default=None, choices=["gate", "attn", "pool"], help="image fusion: gated globals | token cross-attention | gated token means (ablation)")
parser.add_argument("--attn_weight", type=float, default=None, help="attn fusion: weight of the target-query supervision")
parser.add_argument("--freeze_trunk", action="store_true",
                    help="attn fusion: keep the pretrained ResNet / CNN trunks fixed (the token projection, attention, memory and heads train)")
parser.add_argument("--tok_weight", type=float, default=None, help="attn fusion: weight of the sim token supervision (as the pretraining)")
parser.add_argument("--attn_encoder", default=None, choices=["small", "resnet18"])
parser.add_argument("--real_rgbs50", default=None, help="real-data co-training: convert_rgbs50.py output dir")
parser.add_argument("--real_uatd", default=None, help="real-data co-training: convert_uatd.py output dir")
parser.add_argument("--real_weight", type=float, default=None, help="weight of the real-data perception losses")
parser.add_argument("--real_batch", type=int, default=None, help="real frames per modality and mini-batch (64; halve it with twice the mini-batches)")
parser.add_argument("--sensor_outage", type=float, default=0.0, help="probability that an episode runs with one sensor out "
                    "(half sonar, half camera): the student drives without it and the teacher's detector loses it too")
parser.add_argument("--belief_input", action="store_true", help="diagnostic upper bound for a target memory: the teacher's "
                    "EKF belief of the target (first 14 dims of its observation) is also an input of the student; with "
                    "--map_input both")
parser.add_argument("--map_input", action="store_true", help="diagnostic upper bound for a spatial memory: the teacher's "
                    "seen-only map (the aux_map target) is also an input of the student (needs --aux_map)")
parser.add_argument("--resume_partial", action="store_true", help="with --resume: load the weights non-strictly (parameters the "
                    "checkpoint lacks keep their initialisation) and start a fresh optimizer")
parser.add_argument("--init_perception", default=None, help="attn fusion: pretrained AttentionFusion weights (scripts/pretrain_perception.py)")
parser.add_argument("--perception_lr_scale", type=float, default=0.1,
                    help="with --init_perception: learning rate of the pretrained perception relative to the rest")
parser.add_argument("--clutter", action="store_true", help="obstacle clutter env (teacher v10)")
parser.add_argument("--geom_rand", action="store_true", help="per-episode sensor configuration: the student's images are "
                    "windows of the rendered ones (narrower / shifted camera, shorter-range / narrower sonar)")
parser.add_argument("--mount_jitter", type=float, nargs=2, default=None, metavar=("POS_M", "RPY_DEG"),
                    help="per-episode mount pose of each sensor, drawn independently for the sonar and the camera: position +- POS_M "
                    "per axis and roll / pitch / yaw +- RPY_DEG around the nominal mount (extrinsics randomisation)")
parser.add_argument("--sonar_model", default=None, choices=["physical", "oceansim", "geom", "physrn"],
                    help="sonar image-formation model of the env (default: physical, the calibrated chain)")
parser.add_argument("--target_usd", default=None, help="visual of the tracked vehicle (default: the BlueROV2)")
parser.add_argument("--scene_dir", default=None, help="scene set (default: track3d.SCENE_DIR)")
parser.add_argument("--target_weave", action="store_true")
parser.add_argument("--map_seen_only", action="store_true", help="teacher v11: the teacher's map holds the seen obstacles only")
parser.add_argument("--forward_only", action="store_true", help="teacher v11: actions [vx, vz, wz] (no strafing, slow reverse)")
parser.add_argument("--teacher_select", type=int, nargs="+", default=None,
                    help="columns of the teacher's action that the student has (holonomic teacher, --forward_only student: 0 2 3)")
parser.add_argument("--target_avoids_tracker", action="store_true", help="the target's safety reflex keeps clear of the tracker")
parser.add_argument("--kicks", action="store_true", help="disturbance kicks by level (as the v8+ teachers were trained)")
parser.add_argument("--amp", action="store_true", help="bf16 autocast in the updates (halves the activation memory)")
parser.add_argument("--rl_finetune", action="store_true",
                    help="stage S2: PPO on the task reward + a decaying imitation term (no action blending); use with --resume")
parser.add_argument("--guidance_schedule", default="exp_decay_0995", help="utracker.distill.schedules function (S2)")
parser.add_argument("--episode_s", type=float, default=None)
parser.add_argument("--clarity", type=float, nargs=2, default=None,
                    help="robustness: per-episode water clarity range (attenuation factor, higher is murkier) [0.35 1.0]")
parser.add_argument("--current_open", type=float, nargs=2, default=None,
                    help="robustness: open-water mean current range [m/s] [0 0.5]")
parser.add_argument("--sonar_s2r", action="store_true",
                    help="robustness: sim-to-real sonar artifacts (echo strengths, beam / pulse, multipath, TVG, interference)")
parser.add_argument("--cam_s2r", action="store_true", help="robustness: camera blur, tone curve and video-link JPEG")
parser.add_argument("--s2r_target_db", type=float, nargs=2, default=None,
                    help="with --sonar_s2r: target echo strength range [dB] [StudentSensorsCfg.s2r_target_db]")
parser.add_argument("--s2r_scene_db", type=float, nargs=2, default=None,
                    help="with --sonar_s2r: scene echo strength range [dB] [StudentSensorsCfg.s2r_scene_db]")
parser.add_argument("--aux_weight", type=float, default=None)
parser.add_argument("--state_student", action="store_true",
                    help="V1 check: a GRU student on the teacher's own observation in the teacher env (no rendering)")
parser.add_argument("--chunk_horizon", type=int, default=None, help="action-chunk student: commands per chunk (control steps)")
parser.add_argument("--chunk_exec", type=int, default=1, help="action-chunk student: control steps executed per decision")
parser.add_argument("--flow_steps", type=int, default=None, help="action-chunk student: Euler steps of the flow (4) / DDIM steps (20)")
parser.add_argument("--chunk_head", default="flow", choices=["flow", "diffusion"],
                    help="action-chunk student: flow matching, or chapter 3's DDIM diffusion head (100 training steps)")
parser.add_argument("--chunk_step_decay", type=float, default=None,
                    help="action-chunk student: loss weights exp(-k / this) over the chunk's steps k (default uniform)")
parser.add_argument("--decimation", type=int, default=None, help="control rate 100 / decimation Hz (2 = 50 Hz; teacher at that rate)")
parser.add_argument("--detect_hz", type=float, default=None, help="synthetic detector rate [Hz] (a 50 Hz teacher: 10)")
parser.add_argument("--action_lpf_hz", type=float, default=None,
                    help="first-order low-pass of the executed command [Hz], as the teacher was trained with")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = not (args.state_student or args.oracle)
if args.learner_device:  # keep RTX on the env GPU only
    args.kit_args = (getattr(args, "kit_args", "") or "") + " --/renderer/multiGpu/enabled=false"
args.kit_args = (getattr(args, "kit_args", "") or "") + " --/crashreporter/url="  # crash dumps stay local (no upload)
app = AppLauncher(args).app

import torch  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version  # noqa: E402

from utracker.tasks.track3d import Track3DEnv, Track3DEnvCfg  # noqa: E402
from utracker.tasks.track3d_student import Track3DStudentEnv, Track3DStudentEnvCfg  # noqa: E402


def main():
    import json

    from utracker.distill.student_cfg import build_cfgs

    kind, env_cfg, agent = build_cfgs(vars(args))
    # multi-GPU (scripts/launch_student_ddp.sh): one process per rank, each sees its own (render, learner) GPU pair
    # through CUDA_VISIBLE_DEVICES; rsl_rl averages the gradients over the ranks (NCCL) and logs on rank 0
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device
    env_cfg.seed = args.seed + 1000 * rank
    env_cfg.max_scenes_per_kind = args.max_scenes
    if args.level is not None:
        env_cfg.curriculum.fixed_level = args.level
    if args.sensor_outage > 0:
        env_cfg.sensor_outage_p = args.sensor_outage
    # training distribution only: evaluations rebuild the nominal env (stress tests set these per scenario)
    if args.clarity:
        env_cfg.clarity = tuple(args.clarity)
    if args.current_open:
        env_cfg.current_open = tuple(args.current_open)
    if args.sonar_s2r:
        env_cfg.sensors.sonar_s2r = True
        if args.s2r_target_db:
            env_cfg.sensors.s2r_target_db = tuple(args.s2r_target_db)
        if args.s2r_scene_db:
            env_cfg.sensors.s2r_scene_db = tuple(args.s2r_scene_db)
    if args.cam_s2r:
        env_cfg.sensors.cam_s2r = True
    agent.device = args.learner_device or args.device
    if args.amp:
        agent.algorithm.use_mixed_precision = True
    if args.rl_finetune:  # the student drives; the reward takes over from the imitation term
        agent.algorithm.pure_distillation = False
        agent.algorithm.entropy_coef = 0.001
        agent.algorithm.learning_rate = args.lr or 1.0e-4
        eg = agent.algorithm.expert_guidance_cfg
        eg.action_blend_warmup_iters, eg.action_blend_decay_iters = None, 0
        eg.weight_decay_func = f"utracker.distill.schedules:{args.guidance_schedule}"
        if args.guidance_schedule == "zero":  # end-to-end RL baseline: no imitation term from the first update on
            eg.guidance_weight = 0.0
    agent.seed = args.seed + 1000 * rank
    if args.max_iterations:
        agent.max_iterations = args.max_iterations
    if args.save_interval:
        agent.save_interval = args.save_interval
    agent.logger = args.logger
    agent.wandb_project = args.wandb_project
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    stamp = os.getenv("UTRACKER_RUN_STAMP") or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # shared by all ranks
    log_dir = os.path.join(args.log_root, stamp + (f"_{args.run_name}" if args.run_name else "") + (f"_rank{rank}" if rank else ""))
    os.makedirs(log_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(log_dir, "student_args.json"), "w"), indent=1)  # eval rebuilds the same net
    raw = Track3DEnv(env_cfg) if kind == "teacher" else Track3DStudentEnv(env_cfg)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    if args.chunk_horizon:  # decisions every chunk_exec control steps, the teacher queried at every control step
        from utracker.distill.flow import ChunkExecEnv

        env = ChunkExecEnv(env, args.chunk_horizon, args.chunk_exec, raw.cfg.action_space if raw.cfg.action_mode != "forward" else 3)
        env.own_actions = not args.executed_last_action
    runner = create_rsl_rl_runner(env, agent, log_dir=log_dir)
    if args.chunk_horizon:
        env.guidance = runner.alg.guidance
        print(f"[student] action chunks: horizon {args.chunk_horizon}, {args.chunk_exec} executed per decision, control "
              f"{1 / raw.step_dt:.0f} Hz, decisions {1 / (raw.step_dt * args.chunk_exec):.1f} Hz", flush=True)
    if raw.cfg.action_lpf_hz > 0:
        print(f"[student] executed command low-passed at {raw.cfg.action_lpf_hz} Hz", flush=True)
    actor = runner.alg.actor
    ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    tok_pretrained = False
    if args.init_perception and ck is None:  # pretrained perception (token encoders, position encodings, queries, attention)
        sd = torch.load(args.init_perception, map_location=agent.device, weights_only=False)["fuse"]
        missing, unexpected = actor.fuse.load_state_dict(sd, strict=False)
        print(f"[student] perception from {args.init_perception}: missing {missing}, unexpected {unexpected}", flush=True)
        heads = torch.load(args.init_perception, map_location=agent.device, weights_only=False).get("heads", {})
        tok = heads.get("tok")
        if tok is not None and tok["1.weight"].shape == actor.tok_head[1].weight.shape:
            actor.tok_head.load_state_dict(tok)
            tok_pretrained = True
            print("[student] token head from the pretraining", flush=True)
    if args.freeze_trunk and getattr(actor, "fuse", None) is not None:
        for enc in (actor.fuse.enc_s, actor.fuse.enc_c):
            if enc is not None:
                for q in enc.net[:-1].parameters():  # all but the 1x1 projection to the token width
                    q.requires_grad_(False)
        print(f"[student] frozen trunks: {sum(q.numel() for q in actor.parameters() if not q.requires_grad)} parameters", flush=True)
    # a smaller step for the (pre)trained perception: the policy head's gradients must not wash it out. Regrouped before
    # a resume so that the checkpoint's optimizer state (saved with the same groups) loads into it
    two_groups = ck is not None and len(ck["optimizer_state_dict"]["param_groups"]) == 2
    if getattr(actor, "fuse", None) is not None and args.perception_lr_scale != 1.0 and (
            args.init_perception or args.rl_finetune or two_groups):
        opt = runner.alg.optimizer
        # (a token head pretrained with the encoders goes with them: at full lr it drifts and its real-sonar false alarms
        # climb; a resumed run keeps the grouping it was saved with, see two_groups)
        slow = list(actor.fuse.parameters()) + (list(actor.tok_head.parameters()) if tok_pretrained or ck is not None else [])
        fuse = {id(p) for p in slow}
        groups = []
        for g in opt.param_groups:
            for sel, scale in ((False, 1.0), (True, args.perception_lr_scale)):
                ps = [p for p in g["params"] if (id(p) in fuse) == sel]
                if ps:
                    groups.append({**{k: v for k, v in g.items() if k != "params"}, "params": ps, "lr": g["lr"] * scale})
        runner.alg.optimizer = type(opt)(groups)
    if getattr(runner.alg, "chunk", None) is not None:
        runner.alg.chunk.n_samples, runner.alg.chunk.tau_stratified = args.flow_samples, args.tau_stratified

    def enable_map_input():
        o0 = env.get_observations()
        spec = ([("aux_map", None)] if args.map_input else []) + ([("policy", 14)] if args.belief_input else [])
        ps = runner.alg.actor.enable_map_input(sum(n or o0[g].shape[-1] for g, n in spec), spec=spec)
        runner.alg.optimizer.add_param_group({"params": ps, "lr": max(g["lr"] for g in runner.alg.optimizer.param_groups)})
        print(f"[student] teacher-memory input {spec}: {ps[0].shape[1]} values are an input of the student", flush=True)

    ck_has_map = ck is not None and any("enc_m" in k for v in ck.values() if isinstance(v, dict) for k in v)
    if (args.map_input or args.belief_input) and (ck is None or ck_has_map):
        enable_map_input()
    if args.resume:  # (the perception of a resumed run is its own, not --init_perception's)
        if args.rl_finetune:  # S2 from the distilled student: weights only (the imitation schedule restarts at 1)
            runner.load(args.resume, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False,
                                               "expert_guidance": False}, map_location=agent.device)
        else:
            if args.resume_partial:  # a checkpoint without some of this network's parameters (e.g. UTD_FUSION mixing
                # blocks, which start as the identity): weights loaded non-strictly, a fresh optimizer, the iteration and the
                # imitation schedule kept
                have = set(ck["actor_state_dict"])
                new = [k for k in runner.alg._raw_actor.state_dict() if k not in have]
                print(f"[student] partial resume: {len(new)} actor tensors not in the checkpoint (kept at init), e.g. {new[:3]}; "
                      "optimizer state not loaded", flush=True)
                runner.load(args.resume, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True},
                            strict=False, map_location=agent.device)
            else:
                runner.load(args.resume, map_location=agent.device)
            # the difficulty curriculum is per-env state of the task, not part of the runner's checkpoint: without the
            # levels saved next to it (level_<iteration>.pt, see save_with_levels) the run climbs again from level 0
            lv_path = os.path.join(os.path.dirname(args.resume), f"level_{runner.current_learning_iteration}.pt")
            if raw.cfg.curriculum.fixed_level is None and os.path.exists(lv_path):
                lv = torch.load(lv_path, map_location="cpu")["level"]
                # (sampled, the ranks of a multi-GPU run share rank 0's file; each env takes its level's scene at its next reset)
                raw.level[:] = lv[torch.randint(len(lv), (raw.num_envs,))].to(raw.level.device)
                print(f"[student] curriculum levels from {lv_path}: mean {raw.level.float().mean().item():.2f}", flush=True)
            elif raw.cfg.curriculum.fixed_level is None:
                print(f"[student] WARNING: no {lv_path}; the curriculum restarts at level {raw.cfg.curriculum.start_level}, "
                      "so this run is not comparable with an uninterrupted one", flush=True)
        print(f"[student] resumed {args.resume} at iteration {runner.current_learning_iteration}", flush=True)
        if (args.map_input or args.belief_input) and not ck_has_map:
            enable_map_input()
    if args.train_subset < 1.0:
        runner.alg.train_subset, runner.alg.subset_top = args.train_subset, args.subset_top
        print(f"[student] each update trains on {args.train_subset:.2f} of the envs ({args.subset_top:.2f} of them by the "
              "largest command gap)", flush=True)
    if args.lr_final is not None:  # one update per iteration: set the step sizes before each
        import math

        alg, opt = runner.alg, runner.alg.optimizer
        base = [g["lr"] for g in opt.param_groups]
        f, n, update, k = args.lr_final / max(base), max(agent.max_iterations - 1, 1), alg.update, [0]

        def annealed_update(*a, **kw):
            s = f + (1 - f) * 0.5 * (1 + math.cos(math.pi * min(k[0] / n, 1.0)))
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * s
            alg.learning_rate = max(base) * s  # (logged as Loss/learning_rate)
            k[0] += 1
            return update(*a, **kw)

        alg.update = annealed_update
        print(f"[student] step size {max(base):.1e} -> {args.lr_final:.1e} (cosine over {agent.max_iterations} iterations)", flush=True)
    if args.lr_warmup > 0:
        alg_w, opt_w = runner.alg, runner.alg.optimizer
        base_w, update_w, k_w = [g["lr"] for g in opt_w.param_groups], runner.alg.update, [0]

        def warm_update(*a, **kw):
            s_ = min(1.0, (k_w[0] + 1) / args.lr_warmup)
            for g, b in zip(opt_w.param_groups, base_w):
                g["lr"] = b * s_
            k_w[0] += 1
            return update_w(*a, **kw)

        alg_w.update = warm_update
        print(f"[student] step-size warm-up over {args.lr_warmup} iterations", flush=True)
    # the student's proprio carries its own previous action, not the executed (teacher-blended) one
    if not args.executed_last_action and not args.chunk_horizon:
        runner.alg.own_action_sink = raw.set_own_actions
    eg = agent.algorithm.expert_guidance_cfg
    n_actor = sum(p.numel() for p in runner.alg.actor.parameters())
    print(f"[student] logging to {log_dir} | teacher {eg.expert_policy_paths} | actor groups {agent.obs_groups['actor']} "
          f"| actor params {n_actor}", flush=True)
    save = runner.save

    def save_with_levels(path, *a, **kw):  # model_<iteration>.pt + level_<iteration>.pt (read back by --resume)
        save(path, *a, **kw)
        torch.save({"level": raw.level.cpu()}, os.path.join(os.path.dirname(path), "level_" + os.path.basename(path).split("_")[-1]))

    runner.save = save_with_levels
    if args.save_init:
        runner.save(os.path.join(log_dir, "model_init.pt"))
        print(f"[student] wrote {log_dir}/model_init.pt", flush=True)
        return
    runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)

main()
app.close()
