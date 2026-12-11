"""Record tracking videos of a teacher (JIT) or a student (rsl_rl checkpoint) in the rendered student env: one frame
sequence per env (JPEG; encode with ffmpeg), each frame
  chase camera behind the tracker (episode water) | top-down map around the tracker
  student camera (as the network sees it)        | student sonar fan (as the network sees it)
with the time, range, zone, detections and actions overlaid; collisions, losses and resets are marked. The map shows
the obstacle field sliced at the tracker's depth, both trails, the sonar (130 deg, 6 m) and camera (94 deg) fields of
view and the 1.5-2 m stand-off ring. Run with --enable_cameras.

    python sim_eval/record_video.py --teacher_jit v8_300.pt --privileged_teacher --out_dir $UTD_DATA_ROOT/videos/v8
    python sim_eval/record_video.py --checkpoint .../model_1499.pt --out_dir $UTD_DATA_ROOT/videos/fused_v1
    python sim_eval/record_video.py --checkpoint ... --panels 5 --chase_res 1280 720 --no_frames --out_dir ...  # figures
Action-chunk students: with --fpv_res W H, every --plan_every steps, the planned trajectories (the executed chunk and
--plan_samples chunks generated from noise, integrated kinematically from the tracker's pose) are saved with the clean
first-person (the student camera's pose), near (just behind the vehicle) and chase views, and drawn into them by
sim_eval/plan_overlay.py: env*/plan/{raw_<view>_<t>.jpg, raw_<t>.npz, <view>_<t>.jpg}.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--teacher_jit", default=None)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--privileged_teacher", action="store_true")
parser.add_argument("--teacher_map", action="store_true")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--level", type=int, default=3)
parser.add_argument("--kinds", nargs="*", default=None, help="scene kinds (default: all)")
parser.add_argument("--scene_dir", default=None, help="scene set (default: track3d.SCENE_DIR)")
parser.add_argument("--kicks", action="store_true")
parser.add_argument("--target_weave", action="store_true")
parser.add_argument("--clutter", action="store_true")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--map_seen_only", action="store_true", help="teacher v11 JIT runs (checkpoints read student_args.json)")
parser.add_argument("--forward_only", action="store_true")
parser.add_argument("--target_avoids_tracker", action="store_true")
parser.add_argument("--out_dir", required=True)
parser.add_argument("--target_usd", default=None, help="visual of the tracked vehicle (default: as in training / the BlueROV2)")
parser.add_argument("--panels", type=int, default=0, help="every N steps also save the raw panels (chase, camera, sonar fan, "
                    "with and without attention) to env*/panels/, and log.npz with the world-frame states and obstacle map")
parser.add_argument("--chase_res", type=int, nargs=2, default=(640, 360), help="chase camera width height")
parser.add_argument("--no_frames", action="store_true", help="skip the composite frames (with --panels)")
parser.add_argument("--fpv_res", type=int, nargs=2, default=None, help="action-chunk students: first-person camera (width "
                    "height) with the planned trajectories drawn in")
parser.add_argument("--plan_samples", type=int, default=8, help="chunks generated from noise drawn beside the executed one")
parser.add_argument("--plan_every", type=int, default=1, help="save the plan views every N steps")
parser.add_argument("--plan_views", nargs="*", default=["fpv", "near", "chase"], choices=["fpv", "near", "chase", "hero"],
                    help="views rendered and saved with the plans (fewer views: faster)")
parser.add_argument("--hero_cam", type=float, nargs=7, default=(-1.5, -1.7, 0.9, 0.0, 17.0, 38.0, 62.0),
                    help="plan view 'hero': body-frame position x y z, rpy [deg], hfov [deg] (a side view of both vehicles); "
                    "also saved without the water model (raw_heroclean_<t>.jpg)")
parser.add_argument("--no_plan_overlay", action="store_true", help="save only the clean plan views and the npz (draw offline)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_physx.renderers import IsaacRtxRendererCfg  # noqa: E402

import plan_overlay  # noqa: E402  (sim_eval/, the script's directory)
from utracker.sim import rov  # noqa: E402
from utracker.sim.sonar import fan_image  # noqa: E402
from utracker.sim.uw_camera import uw_render  # noqa: E402
from utracker.tasks.track3d import KINDS, WATER_NAMES, rov_yaw  # noqa: E402
from utracker.tasks.track3d_student import Track3DStudentEnv, _quat  # noqa: E402

CW, CH = args.chase_res  # chase camera
CHASE_CAM = ((-1.7, 0.0, 0.7), (0.0, 16.0, 0.0), 90.0)  # body-frame position, rpy [deg], hfov [deg]
NEAR_CAM = ((-0.8, 0.0, 0.35), (0.0, 14.0, 0.0), 100.0)
HERO_CAM = (tuple(args.hero_cam[:3]), tuple(args.hero_cam[3:6]), args.hero_cam[6])
MAP, MAP_M = 360, 10.0  # map size [px] and span [m]


class VideoEnv(Track3DStudentEnv):
    def _add_sensors(self, cfg):
        super()._add_sensors(cfg)
        cfg.scene.chase = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Tracker/Chase", update_period=0, update_latest_camera_pose=True,
            offset=CameraCfg.OffsetCfg(pos=CHASE_CAM[0], rot=_quat(CHASE_CAM[1]), convention="world"),
            data_types=["rgb", "distance_to_camera"], width=CW, height=CH,
            spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=2 * 10.0 * math.tan(math.radians(CHASE_CAM[2] / 2)),
                                             clipping_range=(0.05, 60.0)),
            renderer_cfg=IsaacRtxRendererCfg(global_settings=self._rtx_settings))
        if args.fpv_res and "fpv" in args.plan_views:  # the student camera's pose and field of view, rendered large
            s = cfg.sensors
            cfg.scene.fpv = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Tracker/Fpv", update_period=0, update_latest_camera_pose=True,
                offset=CameraCfg.OffsetCfg(pos=s.cam_pos, rot=_quat(s.cam_rpy), convention="world"),
                data_types=["rgb", "distance_to_camera"], width=args.fpv_res[0], height=args.fpv_res[1],
                spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=2 * 10.0 * math.tan(math.radians(s.cam_hfov / 2)),
                                                 clipping_range=(0.05, 60.0)),
                renderer_cfg=IsaacRtxRendererCfg(global_settings=self._rtx_settings))
        if args.fpv_res and "near" in args.plan_views:
            near = NEAR_CAM  # just behind and above the vehicle: the near part of the plan in view
            cfg.scene.near = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Tracker/Near", update_period=0, update_latest_camera_pose=True,
                offset=CameraCfg.OffsetCfg(pos=near[0], rot=_quat(near[1]), convention="world"),
                data_types=["rgb", "distance_to_camera"], width=args.fpv_res[0], height=args.fpv_res[1],
                spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=2 * 10.0 * math.tan(math.radians(near[2] / 2)),
                                                 clipping_range=(0.05, 60.0)),
                renderer_cfg=IsaacRtxRendererCfg(global_settings=self._rtx_settings))


        if args.fpv_res and "hero" in args.plan_views:
            cfg.scene.hero = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Tracker/Hero", update_period=0, update_latest_camera_pose=True,
                offset=CameraCfg.OffsetCfg(pos=HERO_CAM[0], rot=_quat(HERO_CAM[1]), convention="world"),
                data_types=["rgb", "distance_to_camera"], width=args.fpv_res[0], height=args.fpv_res[1],
                spawn=sim_utils.PinholeCameraCfg(focal_length=10.0, horizontal_aperture=2 * 10.0 * math.tan(math.radians(HERO_CAM[2] / 2)),
                                                 clipping_range=(0.05, 60.0)),
                renderer_cfg=IsaacRtxRendererCfg(global_settings=self._rtx_settings))


def build():
    from utracker.distill.student_cfg import build_cfgs

    opts = {"privileged_teacher": args.privileged_teacher, "teacher_map": args.teacher_map, "sensor_timing": True,
            "map_seen_only": args.map_seen_only, "forward_only": args.forward_only, "target_avoids_tracker": args.target_avoids_tracker}
    if args.checkpoint:
        saved = os.path.join(os.path.dirname(args.checkpoint), "student_args.json")
        if os.path.exists(saved):
            opts.update({"sensor_timing": False, **json.load(open(saved))})
        opts["state_student"] = opts["oracle"] = False
    if args.target_usd:
        opts["target_usd"] = args.target_usd
    kind, cfg, agent = build_cfgs(opts)
    assert kind == "student"
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.curriculum.fixed_level = args.level
    cfg.tracker_visible = True
    cfg.episode_length_s = max(cfg.episode_length_s, args.steps * cfg.sim.dt * cfg.decimation + 10)
    if args.kinds:
        cfg.scene_kinds = tuple(args.kinds)
    if args.scene_dir:
        cfg.scene_dir = args.scene_dir
    if args.kicks:
        cfg.kicks = True
    if args.target_weave:  # otherwise as the checkpoint's training
        cfg.target_weave = True
    if args.clutter:
        cfg.clutter = True
    if os.environ.get("UTD_REC_MESH_ONLY"):  # figures: per-episode obstacles drawn from the mesh models only
        from utracker.sim.obstacles import SHAPES
        cfg.obstacles.weights = tuple((k, tuple(0.0 if i < len(SHAPES) else v for i, v in enumerate(w))) for k, w in cfg.obstacles.weights)
    env = VideoEnv(cfg)
    if args.teacher_jit:
        jit = torch.jit.load(args.teacher_jit, map_location=env.device)
        jit.eval()
        return env, (lambda o: jit({"policy": o["policy"]})), None, os.path.basename(args.teacher_jit)
    import tempfile

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version

    agent.device = args.device
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    vec = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    if opts.get("chunk_horizon"):  # (the actor's output is the chunk; the env is stepped directly, one command per step)
        from utracker.distill.flow import ChunkExecEnv

        vec = ChunkExecEnv(vec, opts["chunk_horizon"], 1, env.cfg.action_space if env.cfg.action_mode != "forward" else 3)
    runner = create_rsl_rl_runner(vec, agent, log_dir=None)
    sd = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        torch.save(sd, tmp.name)
    runner.load(tmp.name, load_cfg={"actor": True, "critic": True})  # weights only (the optimizer has the perception lr group)
    os.remove(tmp.name)
    actor = runner.alg.actor
    actor.eval()
    name = os.path.basename(os.path.dirname(args.checkpoint)).split("_", 2)[-1] + "/" + os.path.basename(args.checkpoint)
    build.actor = actor  # for the attention overlays
    from utracker.distill.flow import FlowChunkDistribution

    dist = actor.distribution
    if isinstance(dist, FlowChunkDistribution):  # action-chunk student: execute the first command of each plan
        def plan_policy(o):
            ch = actor(o).view(env.num_envs, dist.horizon, -1)  # deterministic (from zero noise); sets the context
            smp = [dist.sample().view(env.num_envs, dist.horizon, -1) for _ in range(args.plan_samples)]
            build.plan = (ch, torch.stack(smp, 1) if smp else None)
            return ch[:, 0]
        return env, plan_policy, actor.reset, name
    return env, (lambda o: actor(o)), actor.reset, name


def plan_points(env, chunk, pt):
    """chunk (E, ..., H, A) normalized commands -> world points (E, ..., H + 1, 3) and headings (E, ..., H + 1): the
    commands integrated from the tracker's position and heading at the control period (yaw rate at the step's midpoint;
    level flight, the inner loop's lag ignored: the trajectory the plan asks for)."""
    E, H, A = chunk.shape[0], chunk.shape[-2], chunk.shape[-1]
    lead = chunk.shape[1:-2]
    a = chunk.reshape(-1, A)
    if env.cfg.action_mode == "forward":
        a = env._forward_cmd(a)
    v = (a.clamp(-1, 1) * env.action_scale).view(E, *lead, H, 4)
    exp = (E,) + (1,) * len(lead)
    p = pt[:, :3].view(*exp, 3).expand(E, *lead, 3)
    psi = rov_yaw(pt[:, 3:7]).view(exp).expand(E, *lead)
    pts, yaws, dt = [p], [psi], env.step_dt
    for k in range(H):
        vx, vy, vz, wz = v[..., k, :].unbind(-1)
        m = psi + 0.5 * wz * dt
        p = p + torch.stack([vx * torch.cos(m) - vy * torch.sin(m), vx * torch.sin(m) + vy * torch.cos(m), vz], -1) * dt
        psi = psi + wz * dt
        pts.append(p)
        yaws.append(psi)
    return torch.stack(pts, -2), torch.stack(yaws, -1)


def save_plans(env, t, gen, obs):
    """The current plan (computed from this step's observation, before it is executed): the clean first-person, near
    and chase views (env*/plan/raw_<view>_<t>.jpg, --plan_views), the world-frame plans (env*/plan/raw_<t>.npz) and the
    views with the plans drawn in (env*/plan/<view>_<t>.jpg, sim_eval/plan_overlay.py). The npz also holds what the
    network saw at this step and where it attended: the sonar fan (360 px high) and camera input (raw_sonar_<t>.png,
    raw_cam_<t>.png), the target / context queries' attention on both (normalized as in attention_maps) with the
    queries' sonar shares, and the sonar geometry (to project the plan into range-bearing)."""
    ch, smp = build.plan
    pt, _, pg, _ = env._local()
    s = env.cfg.sensors
    T = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
    cams = {"fpv": (s.cam_pos, s.cam_rpy, s.cam_hfov), "chase": CHASE_CAM, "near": NEAR_CAM, "hero": HERO_CAM}
    cams = {k: v for k, v in cams.items() if k in args.plan_views}
    sc = env.sonar_cfg
    fan = (fan_image(obs["sonar"][:, 0].float() / 255.0, sc, 360).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
    rgb = obs["rgb"].permute(0, 2, 3, 1).cpu().numpy()
    attn = attention_maps(env, 360)
    sonar_json = json.dumps({"pos": list(s.sonar_pos), "rpy": list(s.sonar_rpy), "hfov": sc.hfov, "vfov": s.sonar_vfov,
                             "range": [sc.range_min, sc.range_max], "fan_height": 360})
    for i in range(env.num_envs):
        Image.fromarray(fan[i]).save(os.path.join(args.out_dir, f"env{i}", "plan", f"raw_sonar_{t:05d}.png"))
        Image.fromarray(rgb[i]).save(os.path.join(args.out_dir, f"env{i}", "plan", f"raw_cam_{t:05d}.png"))
    for name in cams:
        d = {k: T(v) for k, v in env.scene[name].data.output.items()}
        img = uw_render(d["rgb"][..., :3], d["distance_to_camera"], env.water, None, gen).cpu().numpy()
        for i in range(env.num_envs):
            Image.fromarray(img[i]).save(os.path.join(args.out_dir, f"env{i}", "plan", f"raw_{name}_{t:05d}.jpg"), quality=95)
        if name == "hero":  # the same view without the water model
            clean = d["rgb"][..., :3]
            clean = (clean if clean.dtype == torch.uint8 else (clean.float().clamp(0, 1) * 255).to(torch.uint8)).cpu().numpy()
            for i in range(env.num_envs):
                Image.fromarray(clean[i]).save(os.path.join(args.out_dir, f"env{i}", "plan", f"raw_heroclean_{t:05d}.jpg"), quality=95)
    pts, psi = plan_points(env, ch, pt)
    sp = plan_points(env, smp, pt) if smp is not None else None
    cams_json = json.dumps({k: [list(v[0]), list(v[1]), v[2]] for k, v in cams.items()})
    fuse = getattr(build.actor, "fuse", None)
    raw_attn = fuse.last_attn.float().cpu().numpy().astype(np.float16) if fuse is not None and fuse.last_attn is not None else None
    sonar_polar = obs["sonar"][:, 0].cpu().numpy()  # (E, range bins near -> far, beams right -> left), the network's input
    for i in range(env.num_envs):
        extra = {}
        if raw_attn is not None:  # (queries, sonar tokens + camera tokens): re-render the attention at any resolution
            extra.update(attn_raw=raw_attn[i], attn_n_s=fuse.n_s, attn_grid_s=np.array(fuse.grid_s), attn_grid_c=np.array(fuse.grid_c))
        if attn is not None:
            extra.update(attn_t_sonar=attn["target"][0][i].astype(np.float16), attn_t_cam=attn["target"][1][i].astype(np.float16),
                         attn_c_sonar=attn["context"][0][i].astype(np.float16), attn_c_cam=attn["context"][1][i].astype(np.float16),
                         share_t=float(attn["sonar_share"][0][i]), share_c=float(attn["sonar_share"][1][i]))
        np.savez(os.path.join(args.out_dir, f"env{i}", "plan", f"raw_{t:05d}.npz"), pts=pts[i].cpu().numpy(),
                 psi=psi[i].cpu().numpy(), smp=sp[0][i].cpu().numpy() if sp else None, smp_psi=sp[1][i].cpu().numpy() if sp else None,
                 chunk=ch[i].float().cpu().numpy(), pt=pt[i].cpu().numpy(), pg=pg[i].cpu().numpy(), step_dt=env.step_dt, cams=cams_json,
                 sonar=sonar_json, sonar_polar=sonar_polar[i], origin=env.origins[i].cpu().numpy(), seen_sonar=float(env.seen_sonar[i]),
                 vis_sonar=float(env.vis_sonar[i]), vis_cam=float(env.vis_cam[i]), clear=float(env.min_clear[i]),
                 seen_cam=float(env.seen_cam[i]), **extra)
        for name in cams if not args.no_plan_overlay else ():
            plan_overlay.overlay(args.out_dir, f"env{i}", t, name).save(
                os.path.join(args.out_dir, f"env{i}", "plan", f"{name}_{t:05d}.jpg"), quality=92)


def attention_maps(env, height=180):
    """Attention-fusion students: (sonar fan heat (E, h, w), camera heat (E, 180, 320)) for the target query and the
    mean of the context queries, each normalized to its max; None for other students."""
    actor = getattr(build, "actor", None)
    fuse = getattr(actor, "fuse", None) if actor is not None else None
    if fuse is None or fuse.last_attn is None or not fuse.n_s or not fuse.n_c:
        return None
    att = fuse.last_attn.float()  # (E, Q, tokens)
    out = {}
    for name, a in (("target", att[:, 0]), ("context", att[:, 1:].mean(1))):
        s_ = a[:, :fuse.n_s].reshape(-1, 1, *fuse.grid_s)
        c_ = a[:, fuse.n_s:].reshape(-1, 1, *fuse.grid_c)
        s_ = torch.nn.functional.interpolate(s_, size=env.cfg.sensors.sonar_out, mode="bilinear", align_corners=False)[:, 0]
        fan = fan_image(s_, env.sonar_cfg, height)
        cam = torch.nn.functional.interpolate(c_, size=(180, 320), mode="bilinear", align_corners=False)[:, 0]
        norm = torch.maximum(fan.flatten(1).amax(1), cam.flatten(1).amax(1)).clamp_min(1e-9)[:, None, None]
        out[name] = ((fan / norm).cpu().numpy(), (cam / norm).cpu().numpy())
    share = att[:, :, :fuse.n_s].sum(-1)  # (E, Q) sonar share of each query
    out["sonar_share"] = (share[:, 0].cpu().numpy(), share[:, 1:].mean(1).cpu().numpy())
    return out


def overlay(img: Image.Image, heat: np.ndarray, contour: np.ndarray | None = None) -> Image.Image:
    """Warm heat map (target query) blended where it is strong, cool outline of the context queries."""
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    h = np.clip(heat, 0, 1)[..., None]
    warm = np.concatenate([np.ones_like(h), np.clip(2 * h - 0.5, 0, 1), np.zeros_like(h)], -1) * 255
    a = 0.65 * np.clip((h - 0.15) / 0.6, 0, 1)
    out = base * (1 - a) + warm * a
    if contour is not None:
        c = np.clip(contour, 0, 1)
        edge = (c > 0.5) & ~(np.roll(c > 0.5, 1, 0) & np.roll(c > 0.5, -1, 0) & np.roll(c > 0.5, 1, 1) & np.roll(c > 0.5, -1, 1))
        out[edge] = (80, 200, 255)
    return Image.fromarray(out.astype(np.uint8))


def map_layer(env, p_tr, yaw):
    """(E, MAP, MAP) bool: obstacle field within 0.1 m at the tracker's depth, heading-up around the tracker."""
    E, dev = env.num_envs, env.device
    g = torch.linspace(MAP_M / 2, -MAP_M / 2, MAP // 3, device=dev)  # rows: ahead (top) -> behind; cols: left -> right
    fy, fx = torch.meshgrid(g, g, indexing="ij")  # fy = forward, fx = left
    c, s = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
    wx = p_tr[:, 0, None, None] + c * fy - s * fx
    wy = p_tr[:, 1, None, None] + s * fy + c * fx
    wz = p_tr[:, 2, None, None].expand_as(wx)
    d = env.field.query(torch.stack([wx, wy, wz], -1).reshape(E, -1, 3)).reshape(E, MAP // 3, MAP // 3)
    occ = (d < 0.1).float()[:, None]
    return torch.nn.functional.interpolate(occ, size=(MAP, MAP), mode="nearest")[:, 0] > 0.5


def to_map(xy_rel_heading):
    """heading frame (forward, left) [m] -> map pixel (x, y)."""
    f, lft = xy_rel_heading
    return (MAP / 2 - lft / MAP_M * MAP, MAP / 2 - f / MAP_M * MAP)


def world_map(env, p_tr, half=20.0, res=0.1, dz=(-0.6, -0.3, 0.0, 0.3, 0.6)):
    """(E, n, n) uint8: number of depth slices around the tracker's depth with an obstacle or scene surface within 0.1 m,
    on a world-aligned (env-local) grid centred on the tracker; rows +y (top) -> -y, cols -x -> +x."""
    E, dev = env.num_envs, env.device
    n = int(2 * half / res)
    g = torch.linspace(-half, half, n, device=dev)
    gy, gx = torch.meshgrid(g.flip(0), g, indexing="ij")
    cnt = torch.zeros(E, n, n, device=dev)
    for z in dz:
        pts = torch.stack([p_tr[:, 0, None, None] + gx, p_tr[:, 1, None, None] + gy,
                           (p_tr[:, 2] + z)[:, None, None].expand(E, n, n)], -1).reshape(E, -1, 3)
        cnt += (env.field.query(pts).reshape(E, n, n) < 0.1).float()
    return cnt.to(torch.uint8).cpu().numpy(), p_tr[:, :2].cpu().numpy().copy()


def main():
    env, policy, reset_hidden, tag = build()
    obs, _ = env.reset()
    E, dev = env.num_envs, env.device
    plans = bool(args.fpv_res) and hasattr(build, "actor") and policy.__name__ == "plan_policy"
    if plans:
        plan_gen = torch.Generator(device=dev)
        plan_gen.manual_seed(args.seed)
        for i in range(E):
            os.makedirs(os.path.join(args.out_dir, f"env{i}", "plan"), exist_ok=True)
    sc = env.sonar_cfg
    for i in range(E):
        os.makedirs(os.path.join(args.out_dir, f"env{i}"), exist_ok=True)
    kinds = [KINDS[int(k)] if int(k) < len(KINDS) else "?" for k in env.env_kind.tolist()]
    trails = [[] for _ in range(E)]
    events = [[] for _ in range(E)]  # (step, text)
    T = lambda x: x.torch if hasattr(x, "torch") else x  # noqa: E731
    ep = [0] * E
    logs = [[] for _ in range(E)]  # per step: t, episode, tracker xyz yaw, target xyz, in zone, seen sonar/cam, action, clearance, sonar share
    maps = [{} for _ in range(E)]  # episode -> (map, centre xy)
    if args.panels:
        for i in range(E):
            os.makedirs(os.path.join(args.out_dir, f"env{i}", "panels"), exist_ok=True)
    for t in range(args.steps):
        with torch.inference_mode():
            a = policy(obs).clamp(-1, 1)
            if plans and t > 0 and t % args.plan_every == 0:  # (the views rendered by the last step: this observation's)
                save_plans(env, t, plan_gen, obs)
        obs, _, term, trunc, _ = env.step(a)
        done = term | trunc
        if reset_hidden is not None:
            with torch.inference_mode():
                reset_hidden(done)
        pt, _, pg, _ = env._local()
        p_tr, p_tg = pt[:, :3] - env.origins, pg[:, :3] - env.origins
        yaw = rov_yaw(pt[:, 3:7])
        R = rov.quat_to_rot(pt[:, 3:7])
        rel = (R.transpose(1, 2) @ (p_tg - p_tr)[..., None])[..., 0]
        occ = map_layer(env, p_tr, yaw).cpu().numpy()
        ch = {k: T(v) for k, v in env.scene["chase"].data.output.items()}
        chase = uw_render(ch["rgb"][..., :3], ch["distance_to_camera"], env.water, None, env.gen).cpu().numpy()
        rgb = obs["rgb"].permute(0, 2, 3, 1).cpu().numpy()
        fans = (fan_image(obs["sonar"][:, 0].float() / 255.0, sc, 180).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        aa = env.actions.cpu().numpy()  # executed command [vx, vy, vz, wz] (forward mode: vy = 0)
        attn = attention_maps(env)
        if args.panels:
            need = [i for i in range(E) if bool(done[i]) or (ep[i] not in maps[i])]
            if need:
                wm, ctr = world_map(env, p_tr)
            fans_hi = (fan_image(obs["sonar"][:, 0].float() / 255.0, sc, 360).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
            attn_hi = attention_maps(env, 360) if attn is not None else None
        for i in range(E):
            if bool(done[i]):
                why = "COLLISION" if bool(env.term_collided[i]) else "LOST" if bool(env.term_lost[i]) else "time-out"
                events[i].append((t, why))
                trails[i] = []
                ep[i] += 1
            if args.panels:
                if ep[i] not in maps[i]:
                    maps[i][ep[i]] = (wm[i], ctr[i])
                share = attn["sonar_share"][0][i] if attn is not None else np.nan
                logs[i].append([t, ep[i], *p_tr[i].tolist(), float(yaw[i]), *p_tg[i].tolist(), float(env.in_zone[i]),
                                float(env.seen_sonar[i]), float(env.seen_cam[i]), *aa[i].tolist(), float(env.min_clear[i]), share])
                if t % args.panels == 0:
                    pd = os.path.join(args.out_dir, f"env{i}", "panels")
                    Image.fromarray(chase[i]).save(os.path.join(pd, f"chase_{t:05d}.jpg"), quality=93)
                    cam_raw = Image.fromarray(rgb[i])
                    cam_raw.save(os.path.join(pd, f"cam_{t:05d}.png"))
                    Image.fromarray(fans_hi[i]).save(os.path.join(pd, f"sonar_{t:05d}.png"))
                    if attn_hi is not None:
                        big = cam_raw.resize((640, 360), Image.BILINEAR)
                        hc = torch.nn.functional.interpolate(torch.from_numpy(attn_hi["target"][1][i])[None, None], size=(360, 640),
                                                             mode="bilinear", align_corners=False)[0, 0].numpy()
                        cc = torch.nn.functional.interpolate(torch.from_numpy(attn_hi["context"][1][i])[None, None], size=(360, 640),
                                                             mode="bilinear", align_corners=False)[0, 0].numpy()
                        overlay(big, hc, cc).save(os.path.join(pd, f"cam_attn_{t:05d}.png"))
                        overlay(Image.fromarray(fans_hi[i]).convert("RGB"), attn_hi["target"][0][i],
                                attn_hi["context"][0][i]).save(os.path.join(pd, f"sonar_attn_{t:05d}.png"))
            if args.no_frames:
                continue
            c, s = math.cos(float(yaw[i])), math.sin(float(yaw[i]))
            trails[i].append((p_tr[i, :2].cpu().numpy().copy(), p_tg[i, :2].cpu().numpy().copy()))
            trails[i] = trails[i][-200:]
            frame = Image.new("RGB", (CW + MAP, CH + 200), (16, 16, 20))
            frame.paste(Image.fromarray(chase[i]), (0, 0))
            # map: heading up, tracker at the centre
            m = np.zeros((MAP, MAP, 3), np.uint8)
            m[:] = (24, 30, 40)
            m[occ[i]] = (150, 70, 60)
            mi = Image.fromarray(m)
            dr = ImageDraw.Draw(mi)
            cx = cy = MAP / 2
            ppm = MAP / MAP_M
            for rr_, col in ((1.5, (60, 120, 60)), (2.0, (60, 120, 60)), (6.0, (60, 60, 110))):
                dr.ellipse([cx - rr_ * ppm, cy - rr_ * ppm, cx + rr_ * ppm, cy + rr_ * ppm], outline=col)
            for half, rng, col in ((65, 6.0, (90, 90, 200)), (47, 4.0, (200, 200, 90))):  # sonar, camera wedges
                for sgn in (-1, 1):
                    ang = math.radians(sgn * half)
                    dr.line([cx, cy, cx - math.sin(ang) * rng * ppm, cy - math.cos(ang) * rng * ppm], fill=col)
            to_h = lambda w: (c * (w[0] - float(p_tr[i, 0])) + s * (w[1] - float(p_tr[i, 1])),  # noqa: E731
                              -s * (w[0] - float(p_tr[i, 0])) + c * (w[1] - float(p_tr[i, 1])))
            for k, col in ((0, (80, 160, 255)), (1, (255, 150, 40))):
                pts = [to_map(to_h(tr[k])) for tr in trails[i]]
                if len(pts) > 1:
                    dr.line(pts, fill=col, width=2)
            dr.polygon([(cx, cy - 9), (cx - 6, cy + 6), (cx + 6, cy + 6)], fill=(80, 160, 255))
            gx, gy = to_map(to_h(p_tg[i, :2].cpu().numpy()))
            dr.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], fill=(255, 150, 40))
            frame.paste(mi, (CW, 0))
            cam_img = Image.fromarray(rgb[i]).resize((320, 180), Image.BILINEAR)
            f = Image.fromarray(fans[i]).convert("RGB")
            if attn is not None:
                cam_img = overlay(cam_img, attn["target"][1][i], attn["context"][1][i])
                f = overlay(f, attn["target"][0][i], attn["context"][0][i])
            frame.paste(cam_img, (0, CH + 10))
            frame.paste(f, (330, CH + 10))
            d = float(rel[i].norm())
            seen = f"sonar {'Y' if bool(env.seen_sonar[i]) else '-'} cam {'Y' if bool(env.seen_cam[i]) else '-'}"
            brg = math.degrees(math.atan2(float(rel[i, 1]), float(rel[i, 0])))
            txt = [f"{tag}", f"{kinds[i]} / {WATER_NAMES[int(env.water_type[i])]}  L{args.level}  episode {ep[i]}",
                   f"t {t * env.step_dt:5.1f} s   zone {'IN' if bool(env.in_zone[i]) else 'OUT'}",
                   f"range {d:4.2f} m  bearing {brg:+4.0f} deg  dz {float(rel[i, 2]):+4.2f} m",
                   f"detect {seen}", f"clearance {float(env.min_clear[i]):4.2f} m",
                   f"action vx {aa[i, 0]:+.2f} vy {aa[i, 1]:+.2f}", f"       vz {aa[i, 2]:+.2f} wz {aa[i, 3]:+.2f}"]
            if attn is not None:
                txt.append(f"attention on sonar: target q {attn['sonar_share'][0][i]:.2f}, context {attn['sonar_share'][1][i]:.2f}")
            dr2 = ImageDraw.Draw(frame)
            for k, line in enumerate(txt):
                dr2.text((330 + f.width + 10, CH + 12 + 15 * k), line, fill=(230, 230, 230))
            dr2.text((4, CH + 192 - 12), "student camera", fill=(200, 200, 200))
            dr2.text((334, CH + 192 - 12), "student sonar", fill=(200, 200, 200))
            dr2.text((CW + 4, 4), "map (heading up): blue tracker, orange target, red obstacles at this depth", fill=(220, 220, 220))
            recent = [e for e in events[i] if t - e[0] < 20]
            for k, (te, why) in enumerate(recent[-2:]):
                dr2.text((10, 10 + 18 * k), f"RESET: {why}", fill=(255, 80, 80) if why != "time-out" else (255, 220, 80))
            frame.save(os.path.join(args.out_dir, f"env{i}", f"f{t:05d}.jpg"), quality=88)
    if args.panels:
        for i in range(E):
            np.savez_compressed(os.path.join(args.out_dir, f"env{i}", "log.npz"), log=np.asarray(logs[i], np.float32),
                                cols=np.array("t ep x y z yaw gx gy gz in_zone seen_sonar seen_cam vx vy vz wz clear sonar_share".split()),
                                map_eps=np.array(sorted(maps[i])), maps=np.stack([maps[i][k][0] for k in sorted(maps[i])]),
                                map_ctr=np.stack([maps[i][k][1] for k in sorted(maps[i])]), map_res=0.1, map_half=20.0,
                                kind=kinds[i], water=WATER_NAMES[int(env.water_type[i])], step_dt=env.step_dt)
    summary = {f"env{i}": {"kind": kinds[i], "water": WATER_NAMES[int(env.water_type[i])], "events": events[i]} for i in range(E)}
    json.dump({"policy": tag, "level": args.level, "steps": args.steps, "envs": summary}, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)
    print("[video]", tag, json.dumps(summary), flush=True)
    env.close()


main()
app.close()
