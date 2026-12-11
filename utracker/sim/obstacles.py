"""Per-episode random obstacles, as in RL_AUV_tracking / MATO but on the Isaac backend.

Every env carries one kinematic body per slot: the primitives of ``SHAPES`` (blocks, crates, beams, pipes, barrels,
buoys, columns, poles) and the mesh models of ``mesh_obstacles.MESHES`` (rocks, a concrete barrier, a tyre, a crate, a
log, a steel frame, a pipe assembly), each with a PhysX collider (the vehicles' contact sensors see them), a visual
material and a sonar ``reflectivity`` semantic label (the imaging sonar's reflectivity lookup reads it like any scene
object). At every reset a random subset is drawn with scene-kind weights and placed by scene-kind rules (primitives on
the floor, suspended in mid-water or upright like a pile; meshes on the floor), the rest are parked far below the
scene. The count grows with the curriculum level.

The scene ESDFs are precomputed per scene, so the obstacles' signed distances (analytic for primitives, a local grid
for meshes) are combined with them (``ObstacleField``): the teacher's rays, line of sight, spawn sampling, target pilot
and safety shaping all see them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .mesh_obstacles import MESH_DIR, MESHES

BOX, CYLINDER, SPHERE, MESH = 1, 2, 3, 4

# name, type, half extents [m] (cylinder: radius = hx, axis = local z, half length = hz; sphere: radius = hx),
# sonar reflectivity, colour
SHAPES = (
    ("block", BOX, (0.30, 0.30, 0.30), 1.00, (0.55, 0.55, 0.52)),  # concrete mooring block
    ("crate", BOX, (0.60, 0.40, 0.25), 0.60, (0.20, 0.35, 0.65)),  # plastic crate / test platform
    ("beam", BOX, (1.00, 0.12, 0.12), 1.30, (0.70, 0.70, 0.72)),  # aluminium / steel profile
    ("pipe", CYLINDER, (0.15, 0.15, 1.25), 1.10, (0.85, 0.85, 0.80)),  # PVC / steel pipe
    ("barrel", CYLINDER, (0.30, 0.30, 0.45), 1.20, (0.15, 0.30, 0.70)),  # drum
    ("buoy", SPHERE, (0.35, 0.35, 0.35), 0.50, (0.95, 0.45, 0.10)),  # mooring buoy
    ("column", BOX, (0.20, 0.20, 0.90), 1.00, (0.60, 0.58, 0.55)),  # post / pillar
    ("pole", CYLINDER, (0.08, 0.08, 1.00), 1.10, (0.90, 0.80, 0.15)),  # marker pole
)
SLOTS = tuple(s[0] for s in SHAPES) + tuple(m[0] for m in MESHES)
K = len(SLOTS)  # with the mesh obstacles (ObstacleField.K is the number actually in use)
FLOOR, SUSPENDED, UPRIGHT = 0, 1, 2
KINDS = ("pool", "scene", "harbor", "dam", "wreck")
# relative chance of each slot being drawn, by scene kind:
#   primitives  block crate beam pipe barrel buoy column pole | meshes  boulder rock barrier tyre wood_crate log frame pipes
WEIGHTS = (
    ("pool", (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 1.0, 0.7, 1.0, 0.3, 1.2, 1.0)),
    ("scene", (0.6, 0.4, 0.6, 0.8, 0.6, 0.6, 0.4, 0.6, 1.5, 1.5, 0.3, 0.5, 0.3, 1.0, 0.1, 0.5)),
    ("harbor", (0.8, 0.8, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 0.4, 1.0, 1.5, 1.0, 1.0, 0.3, 0.5)),
    ("dam", (1.0, 0.5, 0.8, 1.0, 0.6, 0.4, 1.0, 0.6, 0.8, 0.8, 1.2, 0.6, 0.4, 0.8, 0.3, 1.2)),
    ("wreck", (0.6, 0.6, 0.8, 0.6, 1.0, 0.6, 0.4, 0.6, 1.2, 1.2, 0.3, 0.6, 1.0, 0.8, 0.3, 0.6)),
)


@dataclass
class ObstacleCfg:
    enabled: bool = True
    meshes: bool = True  # also the mesh models (built by utracker.sim.mesh_obstacles into mesh_dir)
    mesh_dir: str = MESH_DIR
    # active obstacles per episode, uniform in [lo, hi], by curriculum level
    count: tuple = ((0, 2), (1, 4), (2, 6), (3, 8), (5, 10))
    weights: tuple = WEIGHTS
    # placement-mode probabilities (floor, suspended, upright) by scene kind
    modes: tuple = (("pool", (0.45, 0.35, 0.20)), ("scene", (0.70, 0.15, 0.15)), ("harbor", (0.30, 0.15, 0.55)),
                    ("dam", (0.60, 0.20, 0.20)), ("wreck", (0.70, 0.15, 0.15)))
    wall_margin: float = 0.6  # [m] keep obstacle centres this far inside the water box
    tries: int = 8
    park_depth: float = 40.0  # [m] below the water box for inactive obstacles


def num_slots(cfg: ObstacleCfg) -> int:
    return K if cfg.meshes else len(SHAPES)


def spawn_cfgs(cfg: ObstacleCfg):
    """Isaac Lab spawner configs, one per slot: kinematic rigid body + collider + visual + sonar label."""
    import isaaclab.sim as sim_utils

    out = []
    for name, typ, h, refl, rgb in SHAPES:
        common = dict(
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.02, rest_offset=0.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, roughness=0.7),
            semantic_tags=[("reflectivity", f"{refl:.2f}"), ("class", name)],
        )
        if typ == BOX:
            out.append(sim_utils.CuboidCfg(size=tuple(2 * x for x in h), **common))
        elif typ == CYLINDER:
            out.append(sim_utils.CylinderCfg(radius=h[0], height=2 * h[2], axis="Z", **common))
        else:
            out.append(sim_utils.SphereCfg(radius=h[0], **common))
    if cfg.meshes:  # the obstacle USDs already carry the kinematic body, convex-decomposition colliders and the label
        for name, _, _, refl, _ in MESHES:
            out.append(sim_utils.UsdFileCfg(
                usd_path=f"{cfg.mesh_dir}/{name}.usda",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.02, rest_offset=0.0),
                semantic_tags=[("reflectivity", f"{refl:.2f}"), ("class", name)]))
    return out


def _quat_from_rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (torch.cos(roll / 2), torch.sin(roll / 2), torch.cos(pitch / 2), torch.sin(pitch / 2),
                              torch.cos(yaw / 2), torch.sin(yaw / 2))
    return torch.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                        cr * cp * cy + sr * sp * sy], -1)  # xyzw


def _rot_from_quat(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def primitive_sdf(p: torch.Tensor, typ: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Signed distance of points p (..., 3) in each primitive's own frame; typ (...,), half (..., 3)."""
    q = p.abs() - half
    box = torch.linalg.norm(q.clamp_min(0), dim=-1) + q.amax(-1).clamp_max(0)
    d = torch.stack([torch.linalg.norm(p[..., :2], dim=-1) - half[..., 0], p[..., 2].abs() - half[..., 2]], -1)
    cyl = torch.linalg.norm(d.clamp_min(0), dim=-1) + d.amax(-1).clamp_max(0)
    sph = torch.linalg.norm(p, dim=-1) - half[..., 0]
    return torch.where(typ == BOX, box, torch.where(typ == CYLINDER, cyl, sph))


class ObstacleField:
    """Scene ESDF + the active obstacles of every env. Positions are env-local (same frame as the ESDF queries)."""

    def __init__(self, esdf, scene_idx: torch.Tensor, device, cfg: ObstacleCfg | None = None, far: float = 1e3):
        self.esdf, self.scene_idx, self.device = esdf, scene_idx, device
        self.cfg = cfg = cfg or ObstacleCfg()
        E = len(scene_idx)
        self.K = K = num_slots(cfg)
        typ = [s[1] for s in SHAPES]
        half = [list(s[2]) for s in SHAPES]
        mesh_id = [-1] * len(SHAPES)
        # mesh grids, padded into one (M, Z, Y, X) tensor (padding is never sampled: per-mesh dims bound the lookup)
        from .esdf_torch import seal_enclosed

        self.mres = 0.05
        grids, origins, dims = [torch.full((2, 2, 2), 2.0)], [[0.0, 0.0, 0.0]], [[2, 2, 2]]
        if cfg.meshes:
            from .mesh_obstacles import load

            names, halves, _, g, o, self.mres = load(cfg.mesh_dir)
            grids = [seal_enclosed(torch.from_numpy(x), self.mres) for x in g]
            origins, dims = [list(x) for x in o], [list(x.shape[::-1]) for x in g]
            typ += [MESH] * len(names)
            half += halves
            mesh_id += list(range(len(names)))
        shp = [max(x.shape[i] for x in grids) for i in range(3)]
        self.mgrid = torch.full((len(grids), *shp), 2.0, device=device)
        for i, x in enumerate(grids):
            self.mgrid[i, : x.shape[0], : x.shape[1], : x.shape[2]] = x.to(device)
        self.morigin = torch.tensor(origins, dtype=torch.float32, device=device)
        self.mdims = torch.tensor(dims, dtype=torch.int32, device=device)  # (x, y, z) voxels per mesh
        self.typ = torch.tensor(typ, dtype=torch.int32, device=device)
        self.half = torch.tensor(half, dtype=torch.float32, device=device)
        self.mesh_id = torch.tensor(mesh_id, dtype=torch.int32, device=device)
        self.pos = torch.zeros(E, K, 3, device=device)
        self.quat = torch.zeros(E, K, 4, device=device)
        self.quat[..., 3] = 1
        self.rot = torch.eye(3, device=device).repeat(E, K, 1, 1)
        self.active = torch.zeros(E, K, dtype=torch.bool, device=device)
        self.active_i = torch.zeros(E, K, dtype=torch.int32, device=device)  # for the Warp kernels
        self.scene_idx_i = scene_idx.int().contiguous()
        self.far = far

    def set(self, env_ids, pos, quat, active):
        self.pos[env_ids], self.quat[env_ids], self.active[env_ids] = pos, quat, active
        self.rot[env_ids] = _rot_from_quat(quat)
        self.active_i[env_ids] = active.int()

    def obstacle_sdf(self, pts: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        """pts (n, M, 3) local -> (n, M) distance to the nearest active obstacle of each env (torch reference)."""
        c, R, a = self.pos[env_ids], self.rot[env_ids], self.active[env_ids]  # (n, K, 3), (n, K, 3, 3), (n, K)
        rel = pts[:, :, None] - c[:, None]  # (n, M, K, 3)
        p_obj = torch.einsum("nkji,nmkj->nmki", R, rel)  # R^T rel
        d = primitive_sdf(p_obj, self.typ.expand(*p_obj.shape[:-1]), self.half.expand(*p_obj.shape))
        for k in (self.typ == MESH).nonzero()[:, 0].tolist():
            d[..., k] = self._mesh_sdf(p_obj[..., k, :], int(self.mesh_id[k]), self.half[k])
        d = torch.where(a[:, None], d, torch.full_like(d, self.far))
        return d.amin(-1)

    def _mesh_sdf(self, p: torch.Tensor, m: int, half: torch.Tensor) -> torch.Tensor:
        """Trilinear lookup in mesh m's grid; outside the grid the distance to its bounding box (a lower bound)."""
        dims = self.mdims[m].float()
        v = (p - self.morigin[m]) / self.mres
        inside = ((v >= 0) & (v <= dims - 1)).all(-1)
        v = torch.minimum(v.clamp_min(0), dims - 1.001)
        i0 = v.floor().long()
        f = v - i0
        g = self.mgrid[m]
        out = torch.zeros(p.shape[:-1], device=p.device)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                    out += w * g[i0[..., 2] + dz, i0[..., 1] + dy, i0[..., 0] + dx]
        box = torch.linalg.norm((p.abs() - half).clamp_min(0), dim=-1)
        return torch.where(inside, out, box)

    def query(self, pts: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        env_ids = torch.arange(len(self.scene_idx), device=self.device) if env_ids is None else env_ids
        if self.esdf.use_warp and pts.is_cuda:
            from .esdf_warp import query_obstacles

            return query_obstacles(self.esdf, self, pts, env_ids)
        return torch.minimum(self.esdf.query_torch(pts, self.scene_idx[env_ids]), self.obstacle_sdf(pts, env_ids))

    def rays(self, origin, R, dirs_body, max_range=5.0, iters=10, eps=0.05, env_ids=None):
        env_ids = torch.arange(len(self.scene_idx), device=self.device) if env_ids is None else env_ids
        if self.esdf.use_warp and origin.is_cuda:
            from .esdf_warp import rays_obstacles

            return rays_obstacles(self.esdf, self, env_ids, origin, R, dirs_body, max_range, iters, eps)
        from .perception import esdf_rays

        return esdf_rays(lambda p: self.query(p, env_ids), origin, R, dirs_body, max_range, iters, eps)


def place(field: ObstacleField, cfg: ObstacleCfg, env_ids, kind_idx, level, lo, hi, gen, center=None, local_frac=None,
          local_radius=(1.2, 6.0), local_gap=0.9, local_dz=0.7):
    """Sample this episode's obstacles for ``env_ids``: kind_idx (n,) index into KINDS, level (n,), water box lo/hi
    (n, 3) local. Returns (pos (n, K, 3), quat (n, K, 4)) with inactive ones parked; also updates ``field``.

    Clutter: with ``center`` (n, 3) and ``local_frac`` (n,), that fraction of the drawn obstacles goes into an annulus
    ``local_radius`` around the centre (where the episode starts), the primitives suspended at the centre's depth
    +-``local_dz`` (the swimming layer) and at least ``local_gap`` apart (room for a vehicle to pass between)."""
    dev = field.device
    n, K = len(env_ids), field.K
    u = lambda *s: torch.rand(*s, device=dev, generator=gen)  # noqa: E731
    cnt_lo = torch.tensor([c[0] for c in cfg.count], device=dev)[level]
    cnt_hi = torch.tensor([c[1] for c in cfg.count], device=dev)[level]
    count = (cnt_lo + (u(n) * (cnt_hi - cnt_lo + 1)).floor().long()).clamp(max=K)
    # draw `count` slots without replacement, weighted by scene kind (Gumbel top-k)
    w = torch.tensor([dict(cfg.weights)[k][:K] for k in KINDS], device=dev)[kind_idx]  # (n, K)
    score = w.clamp_min(1e-9).log() - (-u(n, K).clamp_min(1e-9).log()).log()
    rank = score.argsort(-1, descending=True).argsort(-1)
    want = (rank < count[:, None]) & (w > 0)
    probs = torch.tensor([dict(cfg.modes)[k] for k in KINDS], device=dev)[kind_idx]  # (n, 3)
    typ, half = field.typ, field.half
    mesh = (typ == MESH)[None].expand(n, K)
    mode = torch.where(mesh, FLOOR, torch.multinomial(probs, K, replacement=True, generator=gen))  # meshes rest on the floor
    local = torch.zeros(n, K, dtype=torch.bool, device=dev)
    if center is not None and local_frac is not None:
        local = want & (u(n, K) < local_frac[:, None])
        mode = torch.where(local & ~mesh, torch.full_like(mode, SUSPENDED), mode)
    # orientation: yaw random; cylinders / columns / poles lie down on the floor unless upright; suspended: any tilt;
    # mesh models keep their natural up axis
    yaw = u(n, K) * 2 * math.pi
    lie = (mode == FLOOR) & ~mesh & ((typ == CYLINDER) | (half[:, 2] > 1.5 * half[:, 0]))[None] & (u(n, K) < 0.7)
    tilt = (mode == SUSPENDED).float() * (u(n, K) - 0.5) * 0.6
    roll = torch.where(lie, torch.full_like(yaw, math.pi / 2), tilt)
    quat = _quat_from_rpy(roll, torch.zeros_like(yaw), yaw)
    R = _rot_from_quat(quat)
    v_half = (R.abs() @ half[None, :, :, None].expand(n, K, 3, 1))[..., 0][..., 2]  # vertical half extent (n, K)
    m = cfg.wall_margin
    lo_m, hi_m = lo + m, hi - m
    pos = torch.zeros(n, K, 3, device=dev)
    ok = torch.zeros(n, K, dtype=torch.bool, device=dev)
    sidx = field.scene_idx[env_ids]
    down = torch.tensor([[0.0, 0.0, -1.0]], device=dev)
    eye = torch.eye(3, device=dev).expand(n * K, 3, 3)
    cands, valids = [], []
    for _ in range(cfg.tries):  # candidate positions for every slot (scene checks only)
        xy = lo_m[:, None, :2] + (hi_m - lo_m)[:, None, :2] * u(n, K, 2)
        if center is not None:
            rr = local_radius[0] + (local_radius[1] - local_radius[0]) * u(n, K).sqrt()
            th = u(n, K) * 2 * math.pi
            xy_loc = center[:, None, :2] + torch.stack([rr * torch.cos(th), rr * torch.sin(th)], -1)
            xy = torch.where(local[..., None], torch.minimum(torch.maximum(xy_loc, lo_m[:, None, :2]), hi_m[:, None, :2]), xy)
        top = hi_m[:, None, 2:3].expand(n, K, 1) - 0.3
        start = torch.cat([xy, top], -1)
        # floor height below each candidate: sphere-trace the scene ESDF straight down. The ESDF is unsigned and
        # trilinear, so its minimum at a surface stays ~res/2 above zero: stop early (eps) and add the remaining
        # distance; never below the water box (a ray that slipped through the floor)
        hit = field.esdf.rays(sidx.repeat_interleave(K), start.reshape(-1, 3), eye, down, max_range=40.0, iters=48, eps=0.12)
        stop = start.reshape(-1, 3) - down * hit
        rest = field.esdf.query(stop.reshape(n, K, 3), sidx)
        floor = torch.maximum(top[..., 0] - hit.reshape(n, K) - rest, lo[:, None, 2])
        z_floor = floor + v_half
        z_susp = floor + 1.0 + v_half + (hi_m[:, None, 2] - 0.6 - v_half - floor - 1.0).clamp_min(0) * u(n, K)
        if center is not None:  # clutter: suspended in the swimming layer around the start
            z_loc = center[:, None, 2] + (2 * u(n, K) - 1) * local_dz
            z_loc = torch.minimum(torch.maximum(z_loc, floor + v_half + 0.3), hi_m[:, None, 2] - v_half)
            z_susp = torch.where(local, z_loc, z_susp)
        z = torch.where(mode == SUSPENDED, z_susp, z_floor)
        cand = torch.cat([xy, z[..., None]], -1)
        # not buried in walls / structures: scene clearance at the centre of at least the horizontal half size
        d = field.esdf.query(cand.reshape(n, K, 3), sidx)
        h_half = torch.minimum(half[None, :, 0].expand(n, K), half[None, :, 1].expand(n, K))
        cands.append(cand)
        valids.append(want & (d > 0.5 * h_half) & (z < hi_m[:, None, 2] + 0.3))
    cand, valid = torch.stack(cands), torch.stack(valids)  # (T, n, K, 3), (T, n, K)
    # accept slots one at a time in draw order, each at its first candidate clear of the obstacles already placed
    # (bounding spheres: obstacles do not interpenetrate)
    radius = half.norm(dim=-1) * 0.85  # (K,)
    order = rank.argsort(-1)
    ar = torch.arange(n, device=dev)
    for r in range(K):
        k = order[:, r]
        c = cand[:, ar, k]  # (T, n, 3)
        gap = (c[:, :, None] - pos[None]).norm(dim=-1) - radius[k][None, :, None] - radius[None, None]  # (T, n, K)
        min_gap = torch.where(local[ar, k], local_gap, 0.1)[None, :, None]
        good = valid[:, ar, k] & ~((gap < min_gap) & ok[None]).any(-1)
        t = good.float().argmax(0)
        hit = good.any(0)
        pos[ar, k] = torch.where(hit[:, None], c[t, ar], pos[ar, k])
        ok[ar, k] |= hit
    park = torch.stack([torch.zeros(n, K), torch.zeros(n, K), torch.zeros(n, K)], -1).to(dev)
    park[..., 2] = lo[:, None, 2] - cfg.park_depth
    park[..., 0] = torch.arange(K, device=dev)[None].float() * 4.0  # spread out (no overlapping parked bodies)
    pos = torch.where(ok[..., None], pos, park)
    field.set(env_ids, pos, quat, ok)
    return pos, quat
