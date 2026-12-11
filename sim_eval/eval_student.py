"""Evaluate a policy in the rendered student env at one curriculum level, per scene kind: the teacher JIT (on the
"policy" group; V0 of the student plan: executing the teacher in the student env must reproduce its own results) or a
student checkpoint (runner model_*.pt, recurrent: hidden state reset at episode ends).

    python sim_eval/eval_student.py --teacher_jit $UTD_DATA_ROOT/teachers/v7_1300.pt --level 2
    python sim_eval/eval_student.py --checkpoint $UTD_DATA_ROOT/runs/student/.../model_1000.pt --level 2
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--teacher_jit", default=None)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--modalities", default="sonar,rgb")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=900)
parser.add_argument("--level", type=int, default=2)
parser.add_argument("--out", default=None)
parser.add_argument("--state_student", action="store_true", help="teacher env without rendering (V1 checks)")
parser.add_argument("--oracle", action="store_true", help="V3: oracle + proprio student, no rendering")
parser.add_argument("--privileged_teacher", action="store_true", help="the env emits the 87-d v8 teacher obs")
parser.add_argument("--teacher_map", action="store_true", help="... plus the v9 obstacle map (+293)")
parser.add_argument("--student_detectors", action="store_true", help="teacher env: detectors with the student sensors' parameters")
parser.add_argument("--sensor_timing", type=int, default=None, help="override the checkpoint's sensor timing (0 / 1)")
parser.add_argument("--episode_s", type=float, default=None, help="episode length (long-horizon tests)")
parser.add_argument("--kicks", action="store_true", help="disturbance kicks by level")
parser.add_argument("--target_weave", action="store_true")
parser.add_argument("--clutter", action="store_true")
parser.add_argument("--map_seen_only", action="store_true", help="teacher v11 (teacher JIT runs; checkpoints read student_args.json)")
parser.add_argument("--forward_only", action="store_true")
parser.add_argument("--target_avoids_tracker", action="store_true")
parser.add_argument("--target_usd", default=None, help="visual of the tracked vehicle (default: as in training)")
parser.add_argument("--geom_fixed", type=float, nargs=8, default=None, help="one sensor configuration for every env: camera "
                    "window x0 x1 y0 y1, sonar rows r0 r1 and columns c0 c1 (fractions of the rendered images)")
parser.add_argument("--geom_tags", type=float, nargs=8, default=None, help="intervention: the configuration TOLD to the student "
                    "(its sensor_geom input, from which the tags are computed), while the images are rendered at --geom_fixed")
parser.add_argument("--mount_jitter", type=float, nargs=2, default=None, metavar=("POS_M", "RPY_DEG"),
                    help="override the checkpoint's setting (0 0: off): per-episode mount pose of each sensor, drawn independently for the sonar and the camera: position +- POS_M "
                    "per axis and roll / pitch / yaw +- RPY_DEG around the nominal mount (extrinsics randomisation)")
parser.add_argument("--geom_rand", type=int, default=None, help="override the checkpoint's sensor-configuration randomisation (0 / 1)")
parser.add_argument("--sonar_model", default=None, choices=["physical", "oceansim", "geom", "physrn"],
                    help="sonar image-formation model of the evaluation env (default: as in training)")
parser.add_argument("--drop_modality", default=None, choices=["sonar", "rgb"], help="student: that sensor is out for the whole run")
parser.add_argument("--teacher_dim", type=int, default=None, help="teacher JIT: first n dims of the policy obs (a v10b teacher in a --teacher_map env)")
parser.add_argument("--seed", type=int, default=1234, help="starts, obstacle layouts and target paths")
parser.add_argument("--stress", default=None, help="comma-separated stress scenarios (utracker/stress.py SCENARIOS)")
parser.add_argument("--exec_offset", type=int, default=0, help="action-chunk students: execute the chunk from this index on "
                    "instead of its first command (latency compensation: a command issued now takes effect about this many "
                    "control steps later; clipped to the horizon)")
parser.add_argument("--exec_steps", type=int, default=None, help="action-chunk students: control steps executed per decision "
                    "(default: as trained)")
parser.add_argument("--decimation", type=int, default=None, help="physics ticks per policy step (teacher JITs trained at 50 Hz: 2)")
parser.add_argument("--detect_hz", type=float, default=None, help="synthetic detector rate [Hz] (50 Hz teachers: 10)")
parser.add_argument("--action_lpf_hz", type=float, default=None, help="the env's low-pass of the executed command [Hz] "
                    "(teachers trained with it)")
parser.add_argument("--action_hold", type=int, default=1, help="decision-rate test: query the policy every N steps and hold "
                    "its action in between (for memoryless teacher JITs; a recurrent student would skip observations)")
parser.add_argument("--dump", type=int, default=0, help="save the first N envs' per-control-step policy commands (normalized), "
                    "vehicle velocity (world linear, yaw rate), episode ends and, for chunk students, each decision's chunk "
                    "to <out>.dump.pt (smoothness analysis)")
parser.add_argument("--ensemble_decay", type=float, default=None, help="chunk students: temporal ensembling (ACT) - each "
                    "control step executes the weighted mean of every stored chunk covering it, weight exp(-m * age in "
                    "decisions) (0: uniform, > 0: favour the newest); chunks from before an episode reset are dropped")
parser.add_argument("--inpaint", type=float, default=None, help="chunk students: prefix inpainting (as real-time chunking) - "
                    "during the flow integration the part of the new chunk that overlaps the previous chunk's unexecuted "
                    "commands is pulled toward them, weight decaying linearly from this value at the first step to 0")
parser.add_argument("--teacher_ref", default=None, help="teacher JIT run alongside the student on the states it visits "
                    "(open-loop accuracy): error of the executed command and, for chunk students, of chunk step k against "
                    "the teacher's command k steps after the decision (envs not reset since)")
parser.add_argument("--cmd_ema", type=float, default=None, help="baseline for the chunk smoothing: first-order low-pass of "
                    "the executed command, a <- alpha * a_prev + (1 - alpha) * a, restarted at episode ends (the student's "
                    "last-action input then sees the filtered command, as with --ensemble_decay)")
parser.add_argument("--baseline", default=None, help="scripted reference controller on the teacher's sensor-aligned "
                    "observation: follow | follow_apf | mppi [:key=value,...] (sim_eval/baselines.py); env options from --env_args")
parser.add_argument("--scene_dir", default=None, help="scene set (default: track3d.SCENE_DIR, also for runs trained on another set)")
parser.add_argument("--env_args", default=None, help="student_args.json whose env options a --baseline / --teacher_jit run "
                    "uses (as a checkpoint's)")
parser.add_argument("--cmd_gain", default=None, help="diagnostic: multiply the policy's command by these gains (one value, or "
                    "one per command dimension, comma-separated) and clip to [-1, 1] - tests whether the student's commands "
                    "are attenuated copies of the teacher's")
parser.add_argument("--oracle_n", type=int, default=0, help="diagnostic with --teacher_ref (chunk students): sample this many "
                    "chunks from the flow head at every step (noise start instead of zeros) and compare their first command "
                    "with the teacher's - the executed command stays the deterministic one")
parser.add_argument("--x0_mode", default="zero", choices=["zero", "fresh", "hold"], help="chunk students: start of the flow at "
                    "deployment - zeros (the deployed setting), fresh noise at every decision, or noise held per environment")
parser.add_argument("--x0_hold_s", type=float, default=0.0, help="--x0_mode hold: redraw the held noise every this many seconds (0: never)")
parser.add_argument("--x0_gain", type=float, default=1.0, help="--x0_mode fresh / hold: scale of the start noise")
parser.add_argument("--map_probe", action="store_true", help="aux_map students: error of the map decoded from the memory, "
                    "split into entries inside and outside the sensors' current view (how well the student remembers)")
parser.add_argument("--teacher_priv", default="true", choices=["true", "hidden", "all"], help="diagnostic (teacher runs, v8+ "
                    "privileged actor): the teacher's true target state (offset, relative velocity, relative heading) is "
                    "replaced by what its own filter holds (belief offset, belief velocity minus own DVL velocity, heading "
                    "along the belief velocity) while neither sensor sees the target (hidden) or always (all)")
parser.add_argument("--pos_probe", action="store_true", help="students: error of the target position decoded from the memory "
                    "(the aux head), by which sensor sees the target: metres per body axis and elevation in degrees")
parser.add_argument("--sonar_el_blind", action="store_true", help="diagnostic (teacher runs): a detection by the sonar alone "
                    "has no elevation (beam centre, uniform spread), as the sonar image")
parser.add_argument("--det_off", default=None, choices=["sonar", "rgb"], help="diagnostic (teacher runs): the synthetic detector "
                    "of that sensor is off for the whole run")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = not (args.state_student or args.oracle)
args.kit_args = (getattr(args, "kit_args", "") or "") + " --/crashreporter/url="  # crash dumps stay local (no upload)
app = AppLauncher(args).app

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

from utracker.sim import rov  # noqa: E402
from utracker.stress import apply_cfg as apply_stress_cfg, apply_env as apply_stress_env, parse as parse_stress  # noqa: E402
from utracker.tasks.track3d import Track3DEnv, Track3DEnvCfg, base_path  # noqa: E402
from utracker.tasks.track3d_student import Track3DStudentEnv, Track3DStudentEnvCfg  # noqa: E402


def main():
    from utracker.distill.student_cfg import build_cfgs

    opts = {"modalities": args.modalities, "state_student": args.state_student, "oracle": args.oracle,
            "privileged_teacher": args.privileged_teacher, "teacher_map": args.teacher_map, "sensor_timing": True,
            "student_detectors": args.student_detectors, "map_seen_only": args.map_seen_only, "forward_only": args.forward_only,
            "target_avoids_tracker": args.target_avoids_tracker}
    if args.checkpoint or args.env_args:  # rebuild the trained network and env options from the run's student_args.json
        saved = args.env_args or os.path.join(os.path.dirname(args.checkpoint), "student_args.json")
        if os.path.exists(saved):
            opts.update({"sensor_timing": False, **json.load(open(saved))})  # runs from before the option: earlier timing
    if args.sensor_timing is not None:
        opts["sensor_timing"] = bool(args.sensor_timing)
    opts["scene_dir"] = args.scene_dir  # the standard scene set unless asked (a run trained on another set is still tested on it)
    if args.target_usd:  # another tracked vehicle than the run was trained with
        opts["target_usd"] = args.target_usd
    if args.sonar_model:  # another sonar image-formation model than the run was trained with
        opts["sonar_model"] = args.sonar_model
    if args.geom_rand is not None:
        opts["geom_rand"] = bool(args.geom_rand)
    if args.geom_fixed:
        opts["geom_fixed"] = args.geom_fixed
    if args.mount_jitter is not None:
        opts["mount_jitter"] = args.mount_jitter if max(args.mount_jitter) > 0 else None
    kind, cfg, agent = build_cfgs(opts)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.curriculum.fixed_level = args.level
    if args.episode_s:
        cfg.episode_length_s = args.episode_s
    if args.decimation:  # policy rate 100 / decimation Hz; images still rendered every 0.1 s
        cfg.decimation = args.decimation
        cfg.sim.render_interval = max(10, args.decimation)
    if args.detect_hz:
        cfg.detect_hz = args.detect_hz
    if args.action_lpf_hz:
        cfg.action_lpf_hz = args.action_lpf_hz
    if args.kicks:
        cfg.kicks = True
    if args.target_weave:  # otherwise as the checkpoint's training (student_args.json)
        cfg.target_weave = True
    if args.clutter:
        cfg.clutter = True
    if args.sonar_el_blind:
        cfg.detector.sonar_el_blind = True
    if args.det_off:
        setattr(cfg.detector, "sonar_off" if args.det_off == "sonar" else "cam_off", True)
    stress = parse_stress(args.stress)
    apply_stress_cfg(cfg, stress)
    env = Track3DStudentEnv(cfg) if kind == "student" else Track3DEnv(cfg)
    apply_stress_env(env, stress)  # per-level tables: before the first reset draws from them
    if stress:
        s_ = getattr(cfg, "sensors", None)
        print(f"[stress] {stress}: latency_ticks {cfg.vehicle.latency_ticks} thrust_gain {cfg.vehicle.thrust_gain} "
              f"tether {cfg.vehicle.tether_force} clarity {cfg.clarity} kicks {cfg.kick_levels[-1] if cfg.kicks else None} "
              f"current {env.current_range[0].tolist()} x {env.lv_current.tolist()} target vx L4 {env.lv_vx[-1].tolist()} "
              f"episode {cfg.episode_length_s} s"
              + (f" sonar noise {s_.sonar_noise_db} rpy {s_.sonar_rpy} delay {s_.sonar_delay} rate {s_.sonar_rate} dvl {s_.dvl_rate}"
                 if s_ is not None else ""), flush=True)
    reset_hidden = None
    chunk_h = opts.get("chunk_horizon") if args.checkpoint else None
    chunk_r = (args.exec_steps or opts.get("chunk_exec") or 1) if chunk_h else 1
    if chunk_h:
        print(f"[eval_student] action chunks: horizon {chunk_h}, {chunk_r} control steps per decision, control {1 / env.step_dt:.0f} Hz", flush=True)
    if args.teacher_jit:
        jit = torch.jit.load(args.teacher_jit, map_location=env.device)
        jit.eval()
        n = args.teacher_dim
        def _align(x):  # layout: 0:3 belief offset / 5, 4:7 belief velocity, 14:17 own velocity, 74:77 true offset / 5,
            if args.teacher_priv == "true":  # 77:80 true relative velocity, 80:82 sin / cos relative heading, 85:87 visibility
                return x
            x = x.clone()
            m = torch.ones(x.shape[0], dtype=torch.bool, device=x.device) if args.teacher_priv == "all" else (x[:, 85:87].amax(-1) < 0.5)
            bv = x[:, 4:7]
            hd = torch.atan2(bv[:, 1], bv[:, 0])
            moving = bv[:, :2].norm(dim=-1) > 0.05
            x[:, 74:77] = torch.where(m[:, None], x[:, 0:3], x[:, 74:77])
            x[:, 77:80] = torch.where(m[:, None], bv - x[:, 14:17], x[:, 77:80])
            x[:, 80] = torch.where(m & moving, torch.sin(hd), x[:, 80])
            x[:, 81] = torch.where(m & moving, torch.cos(hd), x[:, 81])
            return x

        policy = lambda o: jit({"policy": _align(o["policy"])[:, :n] if n else _align(o["policy"])})  # noqa: E731
        tag = os.path.basename(args.teacher_jit)
    elif args.baseline:
        import sys

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from baselines import make_baseline

        policy = make_baseline(args.baseline, env)
        reset_hidden = policy.reset
        tag = f"baseline_{args.baseline}"
    else:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
        from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version

        agent.device = args.device
        agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
        vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        if chunk_h:  # (the actor's output is the chunk)
            from utracker.distill.flow import ChunkExecEnv

            vec = ChunkExecEnv(vec, chunk_h, chunk_r, env.cfg.action_space)
        runner = create_rsl_rl_runner(vec, agent, log_dir=None)
        # checkpoints trained with --learner_device hold tensors on that device: map them to this one first
        import tempfile

        sd = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            torch.save(sd, tmp.name)
        if any("enc_m" in k_ for v_ in sd.values() if isinstance(v_, dict) for k_ in v_ if isinstance(k_, str)):  # (--map_input students)
            n_in = next(v_[k_].shape[1] for v_ in sd.values() if isinstance(v_, dict) for k_ in v_ if isinstance(k_, str) and k_.endswith("enc_m.0.weight"))
            n_map = vec.get_observations()["aux_map"].shape[-1] if "aux_map" in vec.get_observations().keys() else -1
            spec = {n_map: [("aux_map", None)], 14: [("policy", 14)], n_map + 14: [("aux_map", None), ("policy", 14)]}[n_in]
            runner.alg.actor.enable_map_input(n_in, spec=spec)
            print(f"[eval_student] teacher-memory input {spec}", flush=True)
        runner.load(tmp.name, load_cfg={"actor": True, "critic": True})  # weights only (the optimizer has the perception lr group)
        os.remove(tmp.name)
        actor = runner.alg.actor
        actor.eval()
        actor.eval_drop = args.drop_modality
        policy = (lambda o: actor(o).view(env.num_envs, chunk_h, -1)) if chunk_h else (lambda o: actor(o))  # noqa: E731
        reset_hidden = actor.reset
        if chunk_h and args.x0_mode != "zero":  # diagnostic: sampled instead of zero-start commands
            _d0, _x0 = actor.distribution, {"buf": None, "k": 0}
            _hold_n = max(1, round(args.x0_hold_s / env.step_dt)) if args.x0_hold_s > 0 else 0

            def _det(mlp_output, _d=_d0):
                _d._c = mlp_output
                if _x0["buf"] is None or args.x0_mode == "fresh" or (_hold_n and _x0["k"] % _hold_n == 0):
                    _x0["buf"] = torch.randn(*mlp_output.shape[:-1], _d.output_dim, device=mlp_output.device,
                                             dtype=mlp_output.dtype) * _d.noise_scale * args.x0_gain
                _x0["k"] += 1
                _d._mean = _d.generate(mlp_output, _x0["buf"])
                return _d._mean
            _d0.deterministic_output = _det
            print(f"[eval_student] flow start: {args.x0_mode}, hold {args.x0_hold_s} s, gain {args.x0_gain}", flush=True)
        pp = None
        if args.pos_probe and getattr(actor, "aux_head", None) is not None:
            # rows: both see, sonar only, camera only, neither; columns: n, |ex|, |ey|, |ez| [m], |elevation error| [deg],
            # |true elevation| [deg] (the error of answering "at the beam centre"), sum of true el * predicted el, true el^2
            pp = torch.zeros(4, 8, device=env.device)
            _pol_pp = policy

            def policy(o, _p=_pol_pp):  # noqa: F811
                out_ = _p(o)
                pr, tg = actor._aux_pred, actor._aux_target
                if pr is not None:
                    pr, tg = pr.float(), tg.float()
                    vs_, vc_ = tg[:, 3] > 0.5, tg[:, 4] > 0.5
                    cls = torch.where(vs_ & vc_, 0, torch.where(vs_, 1, torch.where(vc_, 2, 3)))
                    e_ = (pr[:, :3] - tg[:, :3]).abs() * 5.0
                    el_ = lambda v: torch.rad2deg(torch.atan2(v[:, 2], v[:, :2].norm(dim=-1).clamp_min(1e-3)))  # noqa: E731
                    ep_, et_ = el_(pr[:, :3]), el_(tg[:, :3])
                    row = torch.cat([torch.ones_like(e_[:, :1]), e_, (ep_ - et_).abs()[:, None], et_.abs()[:, None], (ep_ * et_)[:, None], et_.pow(2)[:, None]], -1)
                    pp.index_add_(0, cls, row)
                return out_
        if args.map_probe:  # the seen-only map decoded from the LSTM state vs the teacher's
            _az = torch.arange(16) * 22.5
            _az = torch.where(_az > 180, _az - 360, _az).abs()
            _rv = torch.cat([(_az <= 47), (_az <= 65), (_az <= 47), torch.zeros(2, dtype=torch.bool)])
            _g = (torch.arange(9) - 4) * 0.4
            _X, _Y, _Z = (v.reshape(-1) for v in torch.meshgrid(_g, _g, torch.tensor([-0.4, 0.0, 0.4]), indexing="ij"))
            _gv = (_X > 0) & (torch.atan2(_Y, _X).abs().rad2deg() <= 65) & (torch.atan2(_Z, torch.hypot(_X, _Y)).abs().rad2deg() <= 31)
            mp_view = torch.cat([_rv, _gv]).to(env.device)
            mp = {k: 0.0 for k in ("in_l1", "in_far", "in_n", "out_l1", "out_far", "out_n", "in_fa", "in_fa_n", "out_fa", "out_fa_n")}
            _pol0 = policy

            def policy(o, _p=_pol0):  # noqa: F811
                out_ = _p(o)
                pr_tg = actor._extra.get("aux_map")
                if pr_tg is not None:
                    pr, tg = pr_tg[0].float(), pr_tg[1].float()
                    near_ = tg < 0.999  # an obstacle inside the entry's range
                    for nm_, vm in (("in", mp_view), ("out", ~mp_view)):
                        m_ = near_ & vm[None]
                        mp[nm_ + "_l1"] += ((pr - tg).abs() * m_).sum().item()
                        mp[nm_ + "_far"] += ((1.0 - tg) * m_).sum().item()  # the error of always answering "nothing there"
                        mp[nm_ + "_n"] += m_.sum().item()
                        f_ = ~near_ & vm[None]
                        mp[nm_ + "_fa"] += ((pr - tg).abs() * f_).sum().item()
                        mp[nm_ + "_fa_n"] += f_.sum().item()
                return out_
        if chunk_h and args.inpaint is not None and chunk_h > chunk_r:
            dist, ov = actor.distribution, chunk_h - chunk_r
            n_ov = ov * dist.action_dim
            w_ov = torch.linspace(args.inpaint, 0.0, ov + 1, device=env.device)[:ov].repeat_interleave(dist.action_dim)
            inp = {"prefix": None, "alive": None}  # the previous chunk's unexecuted commands, envs not reset since

            def _generate(c, x0, _d=dist):
                x, K = x0, _d.flow_steps
                pre = inp["prefix"]
                w = None if pre is None else w_ov[None] * inp["alive"].to(x.dtype)[:, None]
                for k in range(K):
                    tau = torch.full(x.shape[:-1], k / K, device=x.device, dtype=x.dtype)
                    x = x + _d.velocity(x, tau, c) / K
                    if w is not None:
                        tn = (k + 1) / K
                        tgt = tn * pre + (1 - tn) * x0[..., :n_ov]
                        x = torch.cat([(1 - w) * x[..., :n_ov] + w * tgt, x[..., n_ov:]], -1)
                return x.clamp(-_d.clip, _d.clip)

            dist.generate = _generate
        tag = os.path.basename(args.checkpoint)
    ref, ref_hist, ref_se = None, [], None  # (ref_se ...: per chunk step: squared error sum per channel, count; teacher moments)
    if args.teacher_ref:
        ref = torch.jit.load(args.teacher_ref, map_location=env.device).eval()
        if getattr(ref, "is_recurrent", False):
            ly, _, hd = ref.hidden_state.shape
            ref.hidden_state = torch.zeros(ly, env.num_envs, hd, device=env.device)
            if hasattr(ref, "cell_state"):
                ref.cell_state = torch.zeros(ly, env.num_envs, hd, device=env.device)
    env.gen.manual_seed(args.seed)
    obs, _ = env.reset()
    tag_win = torch.tensor(args.geom_tags, dtype=torch.float32, device=env.device).repeat(env.num_envs, 1) if args.geom_tags else None
    if tag_win is not None:
        assert "sensor_geom" in obs.keys(), "--geom_tags needs a student with a configuration input (geom_rand / --geom_fixed)"
        obs["sensor_geom"] = tag_win
    import json as _j

    uniq = sorted({base_path(p) for p in env._scene_paths})
    kinds = [_j.load(open(os.path.splitext(p)[0] + ".json")).get("kind", "scene") for p in uniq]
    env_kind = [kinds[i] for i in env.scene_idx.tolist()]
    names = sorted(set(env_kind))
    km = {k: torch.tensor([e == k for e in env_kind], device=env.device) for k in names}
    acc = {k: {"zone": 0.0, "steps": 0, "coll": 0, "coll_obs": 0, "coll_tgt": 0, "coll_rev": 0, "rev": 0, "lost": 0, "ends": 0,
               "near_obs": 0, "direct_block": 0,
               "pe_vis": 0.0, "n_vis": 0, "pe_hid": 0.0, "n_hid": 0} for k in names}
    ids = torch.arange(env.num_envs, device=env.device)
    prev_obs_closer = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    prev_tgt_close = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)  # contact with the target vehicle
    # obstacle collisions by where the obstacle was (body frame, the step before): 8 bearing sectors from the front
    # counter-clockwise (front, front-left, left, ... front-right), and inside the sonar / camera field of view or not
    prev_az = prev_el = torch.zeros(env.num_envs, device=env.device)
    s_cfg = getattr(cfg, "sensors", None)
    son_h, son_v = (s_cfg.sonar_hfov / 2, s_cfg.sonar_vfov / 2) if s_cfg is not None else (65.0, 10.0)
    cam_h = s_cfg.cam_hfov / 2 if s_cfg is not None else 47.0
    cam_v = math.degrees(math.atan(math.tan(math.radians(cam_h)) * 72 / 128))
    coll_sec = torch.zeros(8, device=env.device)
    coll_fov = torch.zeros(3, device=env.device)  # in sonar FOV, in camera FOV, in either
    coll_el = torch.zeros(3, device=env.device)  # obstacle above (> 30 deg), level, below (< -30 deg)
    eye = torch.cat([torch.eye(3, device=env.device), -torch.eye(3, device=env.device)]) * 0.05
    actor_ref = locals().get("actor")
    share, n_share = torch.zeros(2, device=env.device), 0  # sonar / camera share of the fusion (attention mass or gates)
    # lost episodes by when they end (episode time) and whether the target was ever in the zone (acquisition failures)
    ep_t = torch.zeros(env.num_envs, device=env.device)
    ever_in = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    lost_t, lost_never = [], 0
    # which zone limit the target is past (too close, too far, azimuth, elevation; several can hold): over the steps it is
    # out of the zone, and at the lost terminations (the step's own state, before the reset)
    zc = env.cfg.zone
    out_ax, out_n, lost_ax = torch.zeros(4, device=env.device), 0, torch.zeros(4, device=env.device)
    # where the policy holds the target: signed body-frame bearing over the in-zone steps (count, sum, sum of squares), and
    # the side of the losses past the azimuth limit (a policy that centres the target in the image holds it at the sensors'
    # pointing, one that follows the teacher holds it dead ahead)
    az_acc, lost_side = torch.zeros(3, device=env.device), torch.zeros(2, device=env.device)
    # was the target in the camera's view while it left the zone? Per env, over the current out-of-zone streak: steps, steps
    # with the target visible to the camera / to the sonar (geometric visibility, read before the step: the state the
    # policy acted on); collected at the lost terminations, separately for those that end past the elevation limit
    streak = torch.zeros(env.num_envs, 3, device=env.device)
    lost_vis, vis_steps = [], torch.zeros(4, device=env.device)  # steps: both see, sonar only, camera only, neither
    a_held = None
    n_steps = args.steps * max(1, round(0.1 / env.step_dt))  # --steps counts 0.1 s steps at any control rate
    # smoothness: total variation of the tracker's body velocity commands per second (independent of the control rate: a
    # zero-order hold only moves at decisions), and the RMS linear / yaw acceleration of the vehicle over 0.1 s intervals
    k10 = max(1, round(0.1 / env.step_dt))
    cmd_prev, prev_done = None, torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    cmd_tv, cmd_n = torch.zeros(4, device=env.device), 0
    v10, clean = None, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    acc_sq, acc_n = torch.zeros(2, device=env.device), 0
    nd = min(args.dump, env.num_envs)
    inp_ref = locals().get("inp")
    ens = [] if (chunk_h and args.ensemble_decay is not None) else None  # stored chunks, newest first: (chunk, alive mask)
    dmp = {"a": [], "v": [], "done": [], "chunk": [], "chunk_t": []} if nd else None
    a_ema, ema_fresh = None, torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    orc = None  # (--oracle_n)
    # replica of the env's command low-pass (the env clears its own state at a reset, inside step)
    a_lpf = torch.zeros(env.num_envs, 4, device=env.device) if cfg.action_lpf_hz > 0 else None
    k_lpf = math.exp(-2.0 * math.pi * cfg.action_lpf_hz * env.step_dt)
    for t in range(n_steps):
        step_i = t  # (t is reused below)
        with torch.inference_mode():
            if chunk_h:  # a decision every chunk_r control steps; its chunk's commands in between
                if t % chunk_r == 0:
                    if inp_ref is not None and a_held is not None:
                        inp_ref["prefix"] = a_held[:, chunk_r:].reshape(env.num_envs, -1)
                    a_held = policy(obs)
                    if inp_ref is not None:
                        inp_ref["alive"] = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
                    if dmp is not None:
                        dmp["chunk"].append(a_held[:nd].float().cpu().clone())
                        dmp["chunk_t"].append(t)
                    if ens is not None:
                        ens.insert(0, [a_held, torch.ones(env.num_envs, dtype=torch.bool, device=env.device)])
                        del ens[-(-chunk_h // chunk_r):]  # only ceil(H / R) chunks can cover a step
                if ens is None:
                    a = a_held[:, min(t % chunk_r + args.exec_offset, chunk_h - 1)]
                else:  # chunk of age q covers this step at index k + q R
                    k, num, den = t % chunk_r, 0.0, 0.0
                    for q, (c_, m_) in enumerate(ens):
                        i = k + q * chunk_r
                        if i >= chunk_h:
                            break
                        w = math.exp(-args.ensemble_decay * q) * m_.float()[:, None]
                        num, den = num + w * c_[:, i], den + w
                    # an episode that ended mid-decision has no alive chunk until the next decision: the newest one's
                    # command (as without ensembling)
                    a = torch.where(den > 0, num / den.clamp_min(1e-9), ens[0][0][:, k])
            else:
                a = policy(obs) if a_held is None or t % args.action_hold == 0 else a_held
                a_held = a
            # perception diagnostics of a student with an aux head: target-position error when visible / hidden
            pe = vis = None
            if actor_ref is not None and getattr(actor_ref, "last_gate", None) is not None:
                gsh = actor_ref.last_gate.float()
                share += (gsh / gsh.sum(-1, keepdim=True).clamp_min(1e-6)).sum(0)
                n_share += gsh.shape[0]
            if actor_ref is not None and getattr(actor_ref, "_aux_pred", None) is not None and "aux" in obs:
                t = obs["aux"].float()
                pe = (actor_ref._aux_pred[:, :3] - t[:, :3]).norm(dim=-1) * 5.0
                vis = t[:, 3:5].amax(-1) > 0.5
        if args.cmd_ema is not None:
            if a_ema is not None:
                a = torch.where(ema_fresh[:, None], a, args.cmd_ema * a_ema + (1 - args.cmd_ema) * a)
            a_ema = a
        if args.cmd_gain is not None:
            g_ = torch.tensor([float(v) for v in args.cmd_gain.split(",")], device=a.device, dtype=a.dtype)
            a = (a * (g_ if g_.numel() == 1 else g_[:a.shape[-1]])).clamp(-1, 1)
        if ref is not None:
            with torch.inference_mode():
                ta = ref({k: obs[k] for k in ref.actor_obs_keys}).clamp(-1, 1)  # (the teachers' label clip)
                if ref_se is None:
                    h_ = chunk_h or 1
                    ref_se, ref_n = torch.zeros(h_, ta.shape[-1], device=env.device), torch.zeros(h_, device=env.device)
                    ref_sum, ref_sq, ref_exec = (torch.zeros(ta.shape[-1], device=env.device) for _ in range(3))
                if not chunk_h or step_i % chunk_r == 0:
                    ref_hist.insert(0, [step_i, a_held if chunk_h else a[:, None],
                                        torch.ones(env.num_envs, dtype=torch.bool, device=env.device)])
                ref_hist = [h for h in ref_hist if step_i - h[0] < h[1].shape[1]]  # chunks still covering this step, newest first
                for t0, c_, m_ in ref_hist:
                    e_ = (c_[:, step_i - t0].clamp(-1, 1) - ta).pow(2) * m_.float()[:, None]
                    ref_se[step_i - t0] += e_.sum(0)
                    ref_n[step_i - t0] += m_.float().sum()
                ref_exec += (a.clamp(-1, 1) - ta).pow(2).sum(0)
                if args.oracle_n > 0 and chunk_h:
                    fd = actor.distribution
                    c_ = fd._c.reshape(env.num_envs, -1)
                    x0_ = torch.randn(args.oracle_n, env.num_envs, fd.output_dim, device=c_.device, dtype=c_.dtype) * fd.noise_scale
                    smp = fd.generate(c_[None].expand(args.oracle_n, -1, -1), x0_)[..., :ta.shape[-1]].float().clamp(-1, 1)  # (N, E, A)
                    e_s = (smp - ta[None]).pow(2).sum(-1)  # (N, E)
                    e_d = (a.clamp(-1, 1) - ta).pow(2).sum(-1)
                    sd_ = smp.std(0).pow(2).sum(-1)  # dispersion of the samples
                    if orc is None:
                        orc = {k: 0.0 for k in ("det", "one", "min", "mean_of", "disp", "n", "sat_t", "sat_det", "sat_best", "best_sat_err", "det_sat_err", "n_sat")}
                        orc["pairs"] = []
                    best = smp[e_s.argmin(0), torch.arange(env.num_envs, device=smp.device)]
                    sat = (ta.abs() > 0.95).any(-1)
                    orc["det"] += e_d.sum().item(); orc["one"] += e_s[0].sum().item(); orc["min"] += e_s.min(0).values.sum().item()
                    orc["mean_of"] += (smp.mean(0) - ta).pow(2).sum(-1).sum().item(); orc["disp"] += sd_.sum().item(); orc["n"] += env.num_envs
                    orc["sat_t"] += sat.sum().item(); orc["sat_det"] += (a.abs() > 0.95).any(-1).sum().item()
                    orc["sat_best"] += (best.abs() > 0.95).any(-1).sum().item()
                    orc["best_sat_err"] += e_s.min(0).values[sat].sum().item(); orc["det_sat_err"] += e_d[sat].sum().item(); orc["n_sat"] += sat.sum().item()
                    if step_i % 10 == 0:
                        orc["pairs"].append(torch.stack([sd_, e_d], -1).cpu())
                ref_sum += ta.sum(0)
                ref_sq += ta.pow(2).sum(0)
        rev = a[:, 0] < -1e-3  # backing up (the policy's own vx, before the env's reverse limit)
        if a_lpf is not None:
            a4 = env._forward_cmd(a) if cfg.action_mode == "forward" else a
            a_lpf = k_lpf * a_lpf + (1.0 - k_lpf) * a4.clamp(-1, 1)
        vs_, vc_, out_ = env.vis_sonar.clone(), env.vis_cam.clone(), ~env.in_zone
        streak = torch.where(out_[:, None], streak + torch.stack([torch.ones_like(vs_), vc_, vs_], -1).float(), torch.zeros_like(streak))
        vis_steps += torch.stack([(vs_ & vc_).sum(), (vs_ & ~vc_).sum(), (~vs_ & vc_).sum(), (~vs_ & ~vc_).sum()]).float()
        obs, r, term, trunc, _ = env.step(a.clamp(-1, 1))
        if tag_win is not None:
            obs["sensor_geom"] = tag_win
        done = term | trunc
        ema_fresh = done
        # obstacle vs scene collisions (whichever surface was closer the step before) and obstacle exposure, as the probe
        pt_, vt_, pg_, _ = env._local()
        p_tr, p_tg = pt_[:, :3] - env.origins, pg_[:, :3] - env.origins
        d_scene = env.field.esdf.query(p_tr[:, None], env.field.scene_idx)[:, 0]
        d_obs = env.field.obstacle_sdf(p_tr[:, None], ids)[:, 0]
        dvec = p_tg - p_tr
        L = dvec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        s0 = (0.45 / L).clamp(max=0.5)
        seg_t = torch.linspace(0, 1, 12, device=env.device)[None, :, None]
        seg = p_tr[:, None] + dvec[:, None] * (s0[:, None] + (1 - 2 * s0)[:, None] * seg_t)
        d_seg = env.field.obstacle_sdf(seg, ids).amin(-1)
        live = ~done
        cmd = env.cmd[:env.num_envs]  # this step's commands (zeroed for the envs just reset)
        if cmd_prev is not None:
            ok = ~done & ~prev_done
            cmd_tv += (cmd - cmd_prev).abs()[ok].sum(0)
            cmd_n += int(ok.sum())
        cmd_prev, prev_done = cmd.clone(), done
        clean &= ~done
        if ens is not None:
            for e_ in ens:
                e_[1] = e_[1] & ~done
        if inp_ref is not None and inp_ref["alive"] is not None:
            inp_ref["alive"] = inp_ref["alive"] & ~done
        if ref is not None:
            for h in ref_hist:
                h[2] = h[2] & ~done
            if getattr(ref, "is_recurrent", False):
                with torch.inference_mode():
                    ref.hidden_state[:, done] = 0.0
                    if hasattr(ref, "cell_state"):
                        ref.cell_state[:, done] = 0.0
        if (step_i + 1) % k10 == 0:
            v = vt_[:, [0, 1, 2, 5]].clone()  # world linear velocity, yaw rate (after the step; a reset env's new state)
            if v10 is not None and clean.any():
                dv = (v[clean] - v10[clean]) / (k10 * env.step_dt)
                acc_sq += torch.stack([dv[:, :3].pow(2).sum(), dv[:, 3].pow(2).sum()])
                acc_n += int(clean.sum())
            v10, clean = v, torch.ones_like(clean)
        if dmp is not None:
            # the command the inner loop got: with the env's low-pass, its output (forward mode: [vx, vz, wz])
            a_x = a_lpf[:, [0, 2, 3]] if a_lpf is not None else a
            dmp["a"].append(a_x[:nd].clamp(-1, 1).float().cpu().clone())
            dmp["v"].append(vt_[:nd][:, [0, 1, 2, 5]].float().cpu().clone())
            dmp["done"].append(done[:nd].cpu().clone())
        if a_lpf is not None:
            a_lpf = torch.where(done[:, None], torch.zeros_like(a_lpf), a_lpf)
        hit_obs = env.term_collided & prev_obs_closer & ~prev_tgt_close
        if hit_obs.any():
            sec = (((prev_az[hit_obs] + 22.5) % 360) // 45).long()
            coll_sec += torch.bincount(sec, minlength=8).float()
            in_s = (prev_az[hit_obs].abs() < son_h) & (prev_el[hit_obs].abs() < son_v)
            in_c = (prev_az[hit_obs].abs() < cam_h) & (prev_el[hit_obs].abs() < cam_v)
            coll_fov += torch.stack([in_s.sum(), in_c.sum(), (in_s | in_c).sum()]).float()
            el = prev_el[hit_obs]
            coll_el += torch.stack([(el > 30).sum(), (el.abs() <= 30).sum(), (el < -30).sum()]).float()
        dd = env.field.obstacle_sdf(p_tr[:, None] + eye[None], ids)  # SDF gradient -> direction of the nearest obstacle
        to_obs = (rov.quat_to_rot(pt_[:, 3:7]).transpose(1, 2) @ (dd[:, 3:] - dd[:, :3])[..., None])[..., 0]
        prev_az = torch.rad2deg(torch.atan2(to_obs[:, 1], to_obs[:, 0]))
        prev_el = torch.rad2deg(torch.atan2(to_obs[:, 2], to_obs[:, :2].norm(dim=-1)))
        rel = env._p[3]  # body frame target position, computed in this step's _get_dones (before the reset)
        dz = rel.norm(dim=-1).clamp_min(1e-3)
        past = torch.stack([dz < zc.range[0], dz > zc.range[1], torch.atan2(rel[:, 1].abs(), rel[:, 0]) > math.radians(zc.az_half),
                            torch.asin((rel[:, 2].abs() / dz).clamp(max=1)) > math.radians(zc.el_half)], -1)
        out_ax += past.sum(0).float()
        out_n += int(past.any(-1).sum())
        az_s = torch.rad2deg(torch.atan2(rel[:, 1], rel[:, 0]))[env.in_zone]  # signed bearing of the target (left positive)
        az_acc += torch.stack([az_s.new_tensor(float(az_s.numel())), az_s.sum(), az_s.pow(2).sum()])
        ep_t += env.step_dt
        if env.term_lost.any():
            lost_t.append(ep_t[env.term_lost])
            lost_never += int((env.term_lost & ~ever_in).sum())
            lost_ax += past[env.term_lost].sum(0).float()
            m_az = env.term_lost & past[:, 2]  # lost past the azimuth limit: to the left / to the right
            lost_side += torch.stack([(m_az & (rel[:, 1] > 0)).sum(), (m_az & (rel[:, 1] <= 0)).sum()]).float()
            lost_vis.append(torch.cat([streak[env.term_lost], past[env.term_lost][:, 3:4].float()], -1))
        ever_in = (ever_in | env.in_zone) & ~done
        ep_t[done] = 0.0
        streak[done] = 0.0
        if reset_hidden is not None:
            with torch.inference_mode():  # the hidden state was created under inference mode
                reset_hidden(done)
        for k, m in km.items():
            acc[k]["zone"] += float(env.in_zone[m].float().sum())
            acc[k]["steps"] += int(m.sum())
            acc[k]["coll"] += int((env.term_collided & m).sum())
            acc[k]["coll_obs"] += int((env.term_collided & m & prev_obs_closer & ~prev_tgt_close).sum())
            acc[k]["coll_tgt"] += int((env.term_collided & m & prev_tgt_close).sum())
            acc[k]["coll_rev"] += int((env.term_collided & m & rev).sum())
            acc[k]["rev"] += int((rev & m).sum())
            acc[k]["near_obs"] += int(((d_obs < 1.0) & m & live).sum())
            acc[k]["direct_block"] += int(((d_seg < 0.35) & m & live).sum())
            acc[k]["lost"] += int((env.term_lost & m).sum())
            acc[k]["ends"] += int((done & m).sum())
            if pe is not None:
                acc[k]["pe_vis"] += float(pe[m & vis].sum())
                acc[k]["n_vis"] += int((m & vis).sum())
                acc[k]["pe_hid"] += float(pe[m & ~vis].sum())
                acc[k]["n_hid"] += int((m & ~vis).sum())
        prev_obs_closer = d_obs < d_scene
        prev_tgt_close = dvec.norm(dim=-1) < 1.0
    res = {}
    for k, a in acc.items():
        h = max(a["steps"], 1) * env.step_dt / 3600
        n = max(a["steps"], 1)
        res[k] = {"in_zone": a["zone"] / n, "collisions_per_h": a["coll"] / h, "lost_per_h": a["lost"] / h,
                  "coll_obstacle_per_h": a["coll_obs"] / h, "coll_scene_per_h": (a["coll"] - a["coll_obs"] - a["coll_tgt"]) / h,
                  "coll_target_per_h": a["coll_tgt"] / h, "coll_while_reversing_per_h": a["coll_rev"] / h, "reversing_frac": a["rev"] / n,
                  "near_obstacle_frac": a["near_obs"] / n, "direct_line_blocked_frac": a["direct_block"] / n, "episodes": a["ends"]}
        if a["n_vis"] + a["n_hid"] > 0:
            res[k].update({"aux_pos_err_visible_m": a["pe_vis"] / max(a["n_vis"], 1),
                           "aux_pos_err_hidden_m": a["pe_hid"] / max(a["n_hid"], 1),
                           "hidden_frac": a["n_hid"] / max(a["n_vis"] + a["n_hid"], 1)})
    tot = {key: sum(res[k][key] for k in res) / len(res) for key in ("in_zone", "collisions_per_h", "lost_per_h",
                                                              "coll_obstacle_per_h", "coll_scene_per_h", "coll_target_per_h",
                                                              "coll_while_reversing_per_h", "reversing_frac", "near_obstacle_frac")}
    n_c = max(float(coll_sec.sum()), 1.0)
    brk = {"obstacle_collisions": int(coll_sec.sum()),
           "sectors_front_ccw": [round(float(x) / n_c, 3) for x in coll_sec],
           "in_sonar_fov": round(float(coll_fov[0]) / n_c, 3), "in_camera_fov": round(float(coll_fov[1]) / n_c, 3),
           "in_any_fov": round(float(coll_fov[2]) / n_c, 3),
           "elevation_above_level_below": [round(float(x) / n_c, 3) for x in coll_el]}
    if n_share:
        tot["modality_share_sonar"] = float(share[0]) / n_share
    lt = torch.cat(lost_t) if lost_t else torch.zeros(0, device=env.device)
    n_l = max(len(lt), 1)
    lost_brk = {"lost": len(lt), "end_s_0_10": round(float((lt < 10).sum()) / n_l, 3),
                "end_s_10_30": round(float(((lt >= 10) & (lt < 30)).sum()) / n_l, 3), "end_s_30_up": round(float((lt >= 30).sum()) / n_l, 3),
                "never_in_zone": round(lost_never / n_l, 3),
                "at_end_past_near_far_az_el": [round(float(x) / n_l, 3) for x in lost_ax],
                "out_of_zone_steps_past_near_far_az_el": [round(float(x) / max(out_n, 1), 3) for x in out_ax]}
    az_m = float(az_acc[1] / az_acc[0].clamp_min(1))
    lost_brk["target_bearing_in_zone_deg_mean_sd"] = [round(az_m, 2), round(math.sqrt(max(float(az_acc[2] / az_acc[0].clamp_min(1)) - az_m ** 2, 0.0)), 2)]
    lost_brk["lost_past_az_left_right"] = [int(x) for x in lost_side]
    lv = torch.cat(lost_vis) if lost_vis else torch.zeros(0, 4, device=env.device)
    for name, m in (("all", torch.ones(len(lv), dtype=torch.bool, device=lv.device)), ("past_el", lv[:, 3] > 0.5), ("not_past_el", lv[:, 3] < 0.5)):
        fc, fs = lv[m, 1] / lv[m, 0].clamp_min(1), lv[m, 2] / lv[m, 0].clamp_min(1)  # per lost episode: share of its last out-of-zone streak
        lost_brk[f"cam_view_{name}"] = {"n": int(m.sum()), "mean_share_cam_sees": round(float(fc.mean()) if m.any() else 0.0, 3),
                                        "cam_sees_under_20pct": round(float((fc < 0.2).float().mean()) if m.any() else 0.0, 3),
                                        "cam_sees_over_80pct": round(float((fc > 0.8).float().mean()) if m.any() else 0.0, 3),
                                        "mean_share_sonar_sees": round(float(fs.mean()) if m.any() else 0.0, 3)}
    lost_brk["steps_both_sonar_only_cam_only_neither"] = [round(float(x / vis_steps.sum().clamp_min(1)), 4) for x in vis_steps]
    print("[eval_student]", tag, f"L{args.level}", json.dumps({"mean_over_kinds": tot, "per_kind": res, "obstacle_collision_breakdown": brk,
                                                              "lost_breakdown": lost_brk}), flush=True)
    smooth = {"cmd_tv_per_s_vx_vy_vz_wz": [float(x) / max(cmd_n * env.step_dt, 1e-9) for x in cmd_tv],
              "lin_acc_rms_mps2": math.sqrt(float(acc_sq[0]) / max(acc_n, 1)), "yaw_acc_rms_radps2": math.sqrt(float(acc_sq[1]) / max(acc_n, 1)),
              "control_hz": 1 / env.step_dt}
    print("[eval_student] smoothness", json.dumps(smooth), flush=True)
    pos_probe = None
    if locals().get("pp") is not None:
        pos_probe = {}
        for i_, k_ in enumerate(("both_see", "sonar_only", "camera_only", "neither")):
            n_ = max(float(pp[i_, 0]), 1.0)
            pos_probe[k_] = {"share": round(float(pp[i_, 0] / pp[:, 0].sum().clamp_min(1)), 4), "abs_err_xyz_m": [round(float(x) / n_, 3) for x in pp[i_, 1:4]],
                             "abs_el_err_deg": round(float(pp[i_, 4]) / n_, 2), "abs_el_true_deg": round(float(pp[i_, 5]) / n_, 2),
                             "el_gain": round(float(pp[i_, 6] / pp[i_, 7].clamp_min(1e-6)), 3)}
        print("[eval_student] pos_probe", json.dumps(pos_probe), flush=True)
    map_probe = None
    if args.map_probe and args.checkpoint and mp["in_n"] > 0:
        map_probe = {k: {"l1_where_obstacle": mp[k + "_l1"] / max(mp[k + "_n"], 1), "l1_of_answering_far": mp[k + "_far"] / max(mp[k + "_n"], 1),
                         "l1_where_free": mp[k + "_fa"] / max(mp[k + "_fa_n"], 1), "share_of_entries_with_obstacle": mp[k + "_n"] / max(mp[k + "_n"] + mp[k + "_fa_n"], 1)}
                     for k in ("in", "out")}
        print("[eval_student] map_probe (in / out of the sensors' view)", json.dumps(map_probe), flush=True)
    acc_ref = None
    if ref_se is not None:  # RMSE per channel; NMSE = total squared error / total teacher variance over the channels
        n_all = n_steps * env.num_envs
        var = ref_sq / n_all - (ref_sum / n_all).pow(2)
        mse_k = ref_se / ref_n.clamp_min(1)[:, None]
        acc_ref = {"teacher": os.path.basename(args.teacher_ref), "teacher_std": var.sqrt().tolist(),
                   "exec_rmse": (ref_exec / n_all).sqrt().tolist(), "exec_nmse": float((ref_exec / n_all).sum() / var.sum()),
                   "chunk_rmse_by_step": mse_k.mean(-1).sqrt().tolist(), "chunk_nmse_by_step": (mse_k.sum(-1) / var.sum()).tolist(),
                   "chunk_samples_by_step": ref_n.tolist()}
        print("[eval_student] teacher_ref", json.dumps(acc_ref), flush=True)
        if orc is not None:
            v_, n_ = float(var.sum()), max(orc["n"], 1)
            pr = torch.cat(orc["pairs"])
            rk = lambda x: x.argsort().argsort().float()  # noqa: E731
            acc_ref["oracle"] = {
                "n_samples": args.oracle_n, "nmse_deterministic": orc["det"] / n_ / v_, "nmse_one_sample": orc["one"] / n_ / v_,
                "nmse_best_of_n": orc["min"] / n_ / v_, "nmse_mean_of_n": orc["mean_of"] / n_ / v_, "dispersion": orc["disp"] / n_ / v_,
                "spearman_dispersion_vs_error": float(torch.corrcoef(torch.stack([rk(pr[:, 0]), rk(pr[:, 1])]))[0, 1]),
                "share_saturated": {"teacher": orc["sat_t"] / n_, "deterministic": orc["sat_det"] / n_, "best_of_n": orc["sat_best"] / n_},
                "teacher_saturated_states": {"nmse_deterministic": orc["det_sat_err"] / max(orc["n_sat"], 1) / v_,
                                             "nmse_best_of_n": orc["best_sat_err"] / max(orc["n_sat"], 1) / v_}}
            print("[eval_student] oracle", json.dumps(acc_ref["oracle"]), flush=True)
    if dmp is not None and args.out:
        torch.save({"a": torch.stack(dmp["a"]), "v": torch.stack(dmp["v"]), "done": torch.stack(dmp["done"]),
                    "chunk": torch.stack(dmp["chunk"]) if dmp["chunk"] else None, "chunk_t": dmp["chunk_t"],
                    "dt": env.step_dt, "exec_steps": chunk_r if chunk_h else 1, "action_scale": env.cfg.action_scale},
                   args.out + ".dump.pt")
    if args.out:
        json.dump({"policy": tag, "level": args.level, "seed": args.seed, "pe_mode": os.environ.get("UTD_PE_MODE", "geo"),
                   "geom_fixed": getattr(args, "geom_fixed", None), "geom_tags": args.geom_tags, "mount_jitter": opts.get("mount_jitter"), "stress": stress, "drop_modality": args.drop_modality, "map_probe": map_probe, "pos_probe": pos_probe,
                   "mean_over_kinds": tot, "per_kind": res, "obstacle_collision_breakdown": brk, "lost_breakdown": lost_brk,
                   "smoothness": smooth, **({"teacher_ref": acc_ref} if acc_ref is not None else {})},
                  open(args.out, "w"), indent=1)


main()
app.close()
