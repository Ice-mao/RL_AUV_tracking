"""Distance-field checks on generated scenes (needs pxr + scipy; skipped otherwise)."""

import os

import numpy as np
import pytest
import torch

pytest.importorskip("pxr")
pytest.importorskip("scipy")


def test_pool_esdf_and_torch_query(tmp_path=None):
    import tempfile

    from utracker.sim.esdf import load_esdf, query, save_esdf
    from utracker.sim.esdf_torch import SceneESDF
    from utracker.sim.scene_pool import generate_pool

    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), "pool_t.usda")
    m = generate_pool(3, path)
    save_esdf(path, z_top=m["size"][2])
    e = load_esdf(path)
    L, W, D = m["size"]
    # distance to the +x wall from a point 1 m inside it (no obstacle can be closer than the wall in x, but one could
    # be nearer in another direction -> check an upper bound and that the wall itself is zero)
    p = np.array([[L / 2 - 1.0, 0.0, D / 2], [L / 2, 0.0, D / 2]])
    q = query(e, p)
    assert q[0] <= 1.0 + 1.5 * e["res"] and q[1] <= 1.0 * e["res"] + 1e-3
    s = SceneESDF([path], "cpu", res=float(e["res"]))
    t = s.query(torch.tensor(p, dtype=torch.float32)[None], torch.zeros(1, dtype=torch.long))[0].numpy()
    assert np.allclose(t, q, atol=1.2 * float(e["res"]))


def test_warp_esdf_matches_torch():
    if not torch.cuda.is_available():
        return
    import glob

    from utracker.paths import sim as sim_path
    from utracker.sim.esdf_torch import SceneESDF
    from utracker.sim.perception import esdf_rays, ray_directions

    paths = sorted(glob.glob(sim_path("scenes_v3", "pool_000[0-3].usda")))
    if not paths:
        return
    s = SceneESDF(paths, "cuda")
    assert s.use_warp
    g = torch.Generator(device="cuda").manual_seed(0)
    E = 64
    idx = torch.randint(0, len(paths), (E,), device="cuda", generator=g)
    p = torch.randn(E, 20, 3, device="cuda", generator=g) * 3 + torch.tensor([0.0, 0.0, 1.5], device="cuda")
    assert torch.allclose(s.query(p, idx), s.query_torch(p, idx), atol=1e-4)
    dirs = ray_directions(8, (-30.0, 0.0, 30.0), True, "cuda")
    R = torch.eye(3, device="cuda").expand(E, 3, 3).contiguous()
    o = p[:, 0]
    a = s.rays(idx, o, R, dirs, 5.0, 10, 0.05)
    b = esdf_rays(lambda q: s.query_torch(q, idx), o, R, dirs, 5.0, 10, 0.05)
    assert torch.allclose(a, b, atol=1e-3), (a - b).abs().max()
