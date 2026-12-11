"""One place that turns the student-training options into the env config and the rsl_rl runner config, used by
scripts/train_student.py and sim_eval/eval_student.py (which reads the options back from the student_args.json saved
next to the checkpoints, so that evaluation rebuilds exactly the trained network)."""

from __future__ import annotations

STUDENT_DEFAULTS = dict(
    modalities="sonar,rgb", teacher=None, blend_warmup=None, blend_decay=None, num_steps_per_env=None, mini_batches=None,
    learning_epochs=None,
    aux_vel=False, aux_self=False, aux_map=False, aux_belief=False, aux_weight=None, rnn=None, rnn_hidden=None, init_std=None, modality_dropout=None,
    no_last_action=False, privileged_teacher=False, teacher_map=False, lr=None, state_student=False, oracle=False,
    fusion=None, attn_weight=None, init_perception=None, attn_encoder=None, tok_weight=None,
    real_rgbs50=None, real_uatd=None, real_weight=None, real_batch=None,
    clutter=False, target_weave=False, map_seen_only=False, forward_only=False, target_avoids_tracker=False, teacher_select=None,  # the obstacle clutter env (teacher v10)
    kicks=False, episode_s=None,  # disturbance kicks and episode length of the teacher's training (v8+: kicks, 150 s)
    student_detectors=False,  # teacher-env variants: the detectors with the student sensors' parameters (teacher v8+)
    sensor_timing=False,  # False: the timing of the runs before it (0-1 step image latency, 2 % repeated frames)
    # action-chunk students (utracker.distill.flow): flow-matching head over chunk_horizon control-step commands, the
    # first chunk_exec of them executed per decision; control at 100 / decimation Hz (teacher at the same rate),
    # synthetic detectors (the teacher's observations) at detect_hz
    chunk_horizon=None, chunk_exec=None, flow_steps=None, decimation=None, detect_hz=None,
    chunk_head="flow",  # "diffusion": chapter 3's DDIM head on the same backbone (flow_steps = its inference steps, 20)
    chunk_step_decay=None,  # chunk loss weights exp(-k / chunk_step_decay) over the steps k (None: uniform)
    action_lpf_hz=None,  # first-order low-pass of the executed command in the env (the filter-in-the-loop teachers)
    target_usd=None,  # visual of the tracked vehicle (None: the BlueROV2)
    scene_dir=None,  # scene set of the env (None: track3d.SCENE_DIR)
    sonar_model=None,  # sonar image-formation model of the env: physical (default) | oceansim | geom | physrn
    geom_rand=False,  # per-episode sensor configuration (windows of both images; StudentSensorsCfg.geom_rand)
    geom_fixed=None,  # evaluation: one window for every env (8 fractions)
    mount_jitter=None,  # (position [m], roll / pitch / yaw [deg]): per-episode mount pose of each sensor (StudentSensorsCfg.mount_*)
)


def build_cfgs(opts: dict):
    """-> (env kind: "student" | "teacher", env cfg, Track3DStudentDAggerCfg) for the given options."""
    from utracker.tasks.agents import Track3DStudentDAggerCfg
    from utracker.tasks.track3d import Track3DEnvCfg
    from utracker.tasks.track3d_student import Track3DStudentEnvCfg, legacy_timing, student_detectors

    o = {**STUDENT_DEFAULTS, **{k: v for k, v in opts.items() if k in STUDENT_DEFAULTS}}
    teacher_obs = dict(privileged_actor=o["privileged_teacher"], privileged_map=o["teacher_map"])
    if o["oracle"]:
        kind, env_cfg = "teacher", Track3DEnvCfg(actor_ray_fov=65.0, student_obs=True, **teacher_obs)
    elif o["state_student"]:
        kind, env_cfg = "teacher", Track3DEnvCfg(actor_ray_fov=65.0, **teacher_obs)
    else:
        kind, env_cfg = "student", Track3DStudentEnvCfg(student_last_action=not o["no_last_action"], **teacher_obs)
        if not o["sensor_timing"]:
            legacy_timing(env_cfg.sensors)
    if kind == "teacher" and o["student_detectors"]:
        student_detectors(env_cfg)
    env_cfg.clutter, env_cfg.target_weave = bool(o["clutter"]), bool(o["target_weave"])
    if o["target_usd"]:
        env_cfg.target_usd = o["target_usd"]
    if o["scene_dir"]:
        env_cfg.scene_dir = o["scene_dir"]
    if o["sonar_model"] and kind == "student":
        env_cfg.sensors.sonar_image_model = o["sonar_model"]
    if kind == "student":
        env_cfg.sensors.geom_rand = bool(o["geom_rand"])
        env_cfg.sensors.geom_fixed = tuple(o["geom_fixed"]) if o["geom_fixed"] else None
        if o["mount_jitter"]:
            env_cfg.sensors.mount_pos_jitter, env_cfg.sensors.mount_rpy_jitter = float(o["mount_jitter"][0]), float(o["mount_jitter"][1])
    env_cfg.kicks = bool(o["kicks"])
    env_cfg.map_seen_only = bool(o["map_seen_only"])  # teacher v11 (seen-only map, [vx >= 0, vz, wz] actions)
    env_cfg.action_mode = "forward" if o["forward_only"] else "holonomic"
    env_cfg.pilot.avoid_chaser = bool(o["target_avoids_tracker"])
    if o["episode_s"]:
        env_cfg.episode_length_s = float(o["episode_s"])
    if o["decimation"]:  # control rate 100 / decimation Hz; images still rendered every 0.1 s
        env_cfg.decimation = int(o["decimation"])
        env_cfg.sim.render_interval = max(10, env_cfg.decimation)
    if o["detect_hz"]:
        env_cfg.detect_hz = float(o["detect_hz"])
    if o["action_lpf_hz"]:  # labels stay the teacher's raw commands; teacher and student both drive through the filter
        env_cfg.action_lpf_hz = float(o["action_lpf_hz"])
    agent = Track3DStudentDAggerCfg()
    if o["chunk_horizon"] and o["chunk_head"] == "diffusion":
        from utracker.tasks.agents import DiffusionChunkDistributionCfg

        agent.actor.distribution_cfg = DiffusionChunkDistributionCfg(infer_steps=int(o["flow_steps"] or 20))
    elif o["chunk_horizon"]:
        from utracker.tasks.agents import FlowChunkDistributionCfg

        agent.actor.distribution_cfg = FlowChunkDistributionCfg(flow_steps=int(o["flow_steps"] or 4))
    if o["chunk_horizon"] and o["chunk_step_decay"]:
        agent.actor.distribution_cfg.step_decay = float(o["chunk_step_decay"])
    mods = [m for m in o["modalities"].split(",") if m]
    agent.obs_groups = {"actor": mods + ["proprio"], "critic": ["critic"]}
    if o["state_student"]:
        agent.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        agent.actor.sonar_group = agent.actor.rgb_group = agent.actor.aux_group = None
        agent.actor.proprio_dim = 128
    if o["oracle"]:
        agent.obs_groups = {"actor": ["oracle", "proprio"], "critic": ["critic"]}
        agent.actor.sonar_group = agent.actor.rgb_group = None
        agent.actor.proprio_dim = 128
    if o["num_steps_per_env"]:
        agent.num_steps_per_env = o["num_steps_per_env"]
    if o["mini_batches"]:
        agent.algorithm.num_mini_batches = o["mini_batches"]
    if o["learning_epochs"]:
        agent.algorithm.num_learning_epochs = o["learning_epochs"]
    extra = (["aux_vel"] if o["aux_vel"] else []) + (["aux_self"] if o["aux_self"] else []) + (["aux_map"] if o["aux_map"] else []) + (["aux_belief"] if o["aux_belief"] else [])
    if extra:
        agent.actor.aux_extra_groups = extra
    if o["aux_weight"] is not None:
        agent.actor.aux_weight = o["aux_weight"]
    if o["rnn"]:
        agent.actor.rnn_type = o["rnn"]
    if o["rnn_hidden"]:
        agent.actor.rnn_hidden_dim = o["rnn_hidden"]
    if o["init_std"] is not None and not o["chunk_horizon"]:  # (a flow head explores through its noise)
        agent.actor.distribution_cfg.init_std = o["init_std"]
    if o["modality_dropout"] is not None:
        agent.actor.modality_dropout = o["modality_dropout"]
    if o["lr"] is not None:
        agent.algorithm.learning_rate = o["lr"]
    if o["fusion"]:
        agent.actor.fusion = o["fusion"]
    if o["attn_weight"] is not None:
        agent.actor.attn_weight = o["attn_weight"]
    if o["tok_weight"]:
        agent.actor.tok_weight = o["tok_weight"]
    if o["attn_encoder"]:
        agent.actor.attn_encoder = o["attn_encoder"]
    if o["real_weight"]:
        agent.actor.real_weight = o["real_weight"]
        if o["real_batch"]:
            agent.actor.real_batch = o["real_batch"]
        agent.actor.real_rgbs50, agent.actor.real_uatd = o["real_rgbs50"], o["real_uatd"]
    if kind == "student":
        s = env_cfg.sensors
        agent.actor.sonar_hfov, agent.actor.sonar_range, agent.actor.cam_hfov = s.sonar_hfov, tuple(s.sonar_range), s.cam_hfov
    eg = agent.algorithm.expert_guidance_cfg
    if o["teacher"]:
        eg.expert_policy_paths = [o["teacher"]]
    if o.get("teacher_select"):  # the teacher has more action columns than the student (holonomic teacher, forward-only student)
        eg.expert_action_select = [int(i) for i in o["teacher_select"]]
    if o["blend_warmup"] is not None:
        eg.action_blend_warmup_iters = o["blend_warmup"]
    if o["blend_decay"] is not None:
        eg.action_blend_decay_iters = o["blend_decay"]
    return kind, env_cfg, agent
