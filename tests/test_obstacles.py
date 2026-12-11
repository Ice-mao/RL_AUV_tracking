import glob
import math

import torch

from utracker import paths
from utracker.sim.obstacles import BOX, CYLINDER, K, SHAPES, SLOTS, SPHERE, ObstacleCfg, ObstacleField, place, primitive_sdf

POOLS = sorted(glob.glob(paths.sim("scenes_v3", "pool_000[0-3].usda")))


def test_primitive_sdf_values():
    p = torch.tensor([[2.0, 0, 0], [0, 0, 0], [0, 0, 2.0], [1.0, 0, 0]])
    box = primitive_sdf(p, torch.full((4,), BOX), torch.tensor([1.0, 0.5, 0.25]).expand(4, 3))
    assert torch.allclose(box, torch.tensor([1.0, -0.25, 1.75, 0.0]))
    cyl = primitive_sdf(p, torch.full((4,), CYLINDER), torch.tensor([0.5, 0.5, 1.0]).expand(4, 3))
    assert torch.allclose(cyl, torch.tensor([1.5, -0.5, 1.0, 0.5]))
    sph = primitive_sdf(p, torch.full((4,), SPHERE), torch.tensor([0.5, 0.5, 0.5]).expand(4, 3))
    assert torch.allclose(sph, torch.tensor([1.5, -0.5, 1.5, 0.5]))


def _field(n_env=64):
    from utracker.sim.esdf_torch import SceneESDF

    s = SceneESDF(POOLS, "cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    idx = torch.randint(0, len(POOLS), (n_env,), device="cuda", generator=g)
    return s, ObstacleField(s, idx, "cuda"), g


def test_warp_obstacle_field_matches_torch():
    if not torch.cuda.is_available() or not POOLS:
        return
    s, f, g = _field()
    E = len(f.scene_idx)
    pos = torch.randn(E, K, 3, device="cuda", generator=g) * 2 + torch.tensor([0.0, 0.0, 1.5], device="cuda")
    q = torch.randn(E, K, 4, device="cuda", generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    active = torch.rand(E, K, device="cuda", generator=g) < 0.6
    f.set(torch.arange(E, device="cuda"), pos, q, active)
    ids = torch.arange(E, device="cuda")
    p = torch.randn(E, 30, 3, device="cuda", generator=g) * 3 + torch.tensor([0.0, 0.0, 1.5], device="cuda")
    ref = torch.minimum(s.query_torch(p, f.scene_idx), f.obstacle_sdf(p, ids))
    assert torch.allclose(f.query(p), ref, atol=1e-4), (f.query(p) - ref).abs().max()
    sub = ids[::3]  # a subset of envs, as in resets
    assert torch.allclose(f.query(p[::3], sub), ref[::3], atol=1e-4)
    from utracker.sim.perception import esdf_rays, ray_directions

    dirs = ray_directions(8, (-30.0, 0.0, 30.0), True, "cuda")
    R = torch.eye(3, device="cuda").expand(E, 3, 3).contiguous()
    a = f.rays(p[:, 0], R, dirs, 5.0, 10, 0.05)
    b = esdf_rays(lambda x: torch.minimum(s.query_torch(x, f.scene_idx), f.obstacle_sdf(x, ids)), p[:, 0], R, dirs, 5.0, 10, 0.05)
    assert torch.allclose(a, b, atol=1e-3), (a - b).abs().max()


def test_ray_hits_a_box_in_front():
    if not torch.cuda.is_available() or not POOLS:
        return
    s, f, g = _field(1)
    origin = torch.tensor([[0.0, 0.0, 1.5]], device="cuda")
    pos = torch.zeros(1, K, 3, device="cuda")
    pos[0, :, 2] = -50
    pos[0, 0] = torch.tensor([2.0, 0.0, 1.5])  # block, half size 0.3: front face at x = 1.7
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device="cuda").expand(1, K, 4).clone()
    active = torch.zeros(1, K, dtype=torch.bool, device="cuda")
    active[0, 0] = True
    f.set(torch.tensor([0], device="cuda"), pos, quat, active)
    d = f.rays(origin, torch.eye(3, device="cuda")[None], torch.tensor([[1.0, 0, 0]], device="cuda"), 5.0, 20, 0.01)
    assert abs(float(d[0, 0]) - 1.7) < 0.03, d


def test_place_respects_counts_and_water():
    if not torch.cuda.is_available() or not POOLS:
        return
    import json
    import os

    s, f, g = _field(256)
    E = len(f.scene_idx)
    lo, hi = [], []
    for p in POOLS:
        w = json.load(open(os.path.splitext(p)[0] + ".json"))["water"]
        lo.append([w["x"][0], w["y"][0], w["z"][0]])
        hi.append([w["x"][1], w["y"][1], w["z"][1]])
    lo = torch.tensor(lo, device="cuda")[f.scene_idx]
    hi = torch.tensor(hi, device="cuda")[f.scene_idx]
    cfg = ObstacleCfg()
    level = torch.full((E,), 4, device="cuda")
    pos, quat = place(f, cfg, torch.arange(E, device="cuda"), torch.zeros(E, dtype=torch.long, device="cuda"), level, lo, hi, g)
    n = f.active.sum(-1)
    assert int(n.max()) <= cfg.count[4][1] and float(n.float().mean()) > 3.0, n.float().mean()
    a = f.active
    inside = ((pos >= lo[:, None] - 0.01) & (pos <= hi[:, None] + 0.01)).all(-1)
    assert bool(inside[a].all()), pos[a & ~inside][:5]
    assert bool((pos[~a][:, 2] < lo[:, None, 2].expand(E, K)[~a] - 10).all())  # parked below
    # floor obstacles rest on the floor: the scene distance under them is about their vertical half size
    names = [sh[0] for sh in SHAPES]
    b = names.index("block")
    on = a[:, b] & (pos[:, b, 2] < lo[:, 2] + 1.0)
    if on.any():
        assert float((pos[on, b, 2] - lo[on, 2]).min()) > 0.1
    # random yaw: not all identical
    yaw = torch.atan2(2 * (quat[..., 3] * quat[..., 2]), 1 - 2 * quat[..., 2] ** 2)
    assert float(yaw[a].std()) > 0.5 * math.pi / math.sqrt(3) * 0.5


def test_mesh_obstacle_ray_and_surface():
    if not torch.cuda.is_available() or not POOLS:
        return
    s, f, g = _field(1)
    b = SLOTS.index("barrier")
    pos = torch.zeros(1, K, 3, device="cuda")
    pos[0, :, 2] = -50
    pos[0, b] = torch.tensor([3.0, 0.0, 1.5])
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device="cuda").expand(1, K, 4).clone()
    active = torch.zeros(1, K, dtype=torch.bool, device="cuda")
    active[0, b] = True
    f.set(torch.tensor([0], device="cuda"), pos, quat, active)
    hx = float(f.half[b, 0])
    d = f.rays(torch.tensor([[0.0, 0.0, 1.5]], device="cuda"), torch.eye(3, device="cuda")[None],
               torch.tensor([[1.0, 0, 0]], device="cuda"), 6.0, 40, 0.02)
    assert 3.0 - hx - 0.08 < float(d[0, 0]) < 3.0, (float(d[0, 0]), 3.0 - hx)
    # the hit point is on the barrier: its own distance there ~0 (grid resolution 5 cm)
    hit = torch.tensor([[[float(d[0, 0]), 0.0, 1.5]]], device="cuda")
    assert float(f.obstacle_sdf(hit, torch.tensor([0], device="cuda"))) < 0.06
    # far from it: about the distance to its bounding box
    far = torch.tensor([[[3.0, 4.0, 1.5]]], device="cuda")
    assert abs(float(f.obstacle_sdf(far, torch.tensor([0], device="cuda"))) - (4.0 - float(f.half[b, 1]))) < 0.15


def test_placed_obstacles_do_not_overlap():
    if not torch.cuda.is_available() or not POOLS:
        return
    import json
    import os

    s, f, g = _field(256)
    E = len(f.scene_idx)
    lo, hi = [], []
    for p in POOLS:
        w = json.load(open(os.path.splitext(p)[0] + ".json"))["water"]
        lo.append([w["x"][0], w["y"][0], w["z"][0]])
        hi.append([w["x"][1], w["y"][1], w["z"][1]])
    lo = torch.tensor(lo, device="cuda")[f.scene_idx]
    hi = torch.tensor(hi, device="cuda")[f.scene_idx]
    pos, _ = place(f, ObstacleCfg(), torch.arange(E, device="cuda"), torch.zeros(E, dtype=torch.long, device="cuda"),
                   torch.full((E,), 4, device="cuda"), lo, hi, g)
    r = f.half.norm(dim=-1) * 0.85
    d = (pos[:, :, None] - pos[:, None]).norm(dim=-1) - r[None, :, None] - r[None, None]
    both = f.active[:, :, None] & f.active[:, None] & ~torch.eye(f.K, dtype=torch.bool, device="cuda")[None]
    assert bool((d[both] > 0.09).all()), float(d[both].min())
    assert float(f.active.sum(-1).float().mean()) > 3.0
