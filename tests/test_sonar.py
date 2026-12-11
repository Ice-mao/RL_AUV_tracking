import math

import pytest
import torch

from utracker.sim.sonar import ImagingSonar, SonarCfg, quat_apply_xyzw, quat_to_matrix_xyzw


def _scene(E=3, cfg=SonarCfg(), seed=0):
    """A tilted flat seabed seen by a downward-pitched sonar, plus a box target: analytic ranges and normals."""
    g = torch.Generator().manual_seed(seed)
    s = ImagingSonar(cfg, "cpu")
    pitch = torch.tensor([0.25, 0.35, 0.45])[:E]
    q = torch.stack([torch.zeros(E), torch.sin(pitch / 2), torch.zeros(E), torch.cos(pitch / 2)], -1)
    dirs = quat_apply_xyzw(q[:, None, None], s.dirs[None])
    alt = 2.0
    t = alt / (-dirs[..., 2]).clamp_min(1e-6)
    dist = torch.where(dirs[..., 2] < -1e-3, t, torch.full_like(t, float("inf")))
    dist = torch.where(dist > cfg.range_max, torch.full_like(dist, float("inf")), dist)
    normals = torch.zeros(*dist.shape, 4)
    normals[..., 2] = 1
    normals[..., :3] += 0.05 * torch.randn(*dist.shape, 3, generator=g)
    normals[..., :3] = torch.nn.functional.normalize(normals[..., :3], dim=-1)
    refl = 0.5 + 0.5 * torch.rand(dist.shape, generator=g)
    return s, dist[..., None], normals, refl, q


def test_quat_matrix_matches_apply():
    q = torch.nn.functional.normalize(torch.randn(16, 4), dim=-1)
    v = torch.randn(16, 3)
    assert torch.allclose(quat_to_matrix_xyzw(q) @ v[..., None], quat_apply_xyzw(q, v)[..., None], atol=1e-5)


def test_render_height_covers_edges():
    cfg = SonarCfg()
    s = ImagingSonar(cfg, "cpu")
    edge = s.elev[:, 0].abs().max()
    assert edge >= math.radians(cfg.elev_max) - 1e-3


def test_physical_shapes_and_no_banding():
    cfg = SonarCfg(range_res=0.03)
    s, dist, normals, refl, q = _scene(cfg=cfg)
    img = s(dist, normals, refl, q, noise=False)
    assert img.shape == (3, cfg.num_bins, cfg.num_beams)
    assert 0 <= img.min() and img.max() <= 1
    # seabed region: every range bin in the central beams beyond the seabed onset must receive energy
    P = s.last_power[:, :, cfg.num_beams // 2 - 5: cfg.num_beams // 2 + 5].mean(-1)
    for e in range(3):
        on = (P[e] > 0).nonzero()
        first = int(on[0])
        assert (P[e, first: first + 100] > 0).all(), "empty range bins inside the seabed return"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the Warp path")
def test_warp_matches_torch():
    pytest.importorskip("warp")
    cfg = SonarCfg(range_res=0.03)
    s_cpu, dist, normals, refl, q = _scene(cfg=cfg)
    ref = s_cpu(dist, normals, refl, q, noise=False)
    P_ref = s_cpu.last_power
    s = ImagingSonar(cfg, "cuda")
    assert s.use_warp
    out = s(dist.cuda(), normals.cuda(), refl.cuda(), q.cuda(), noise=False)
    assert torch.allclose(s.last_power.cpu(), P_ref, rtol=1e-3, atol=1e-6 * float(P_ref.max()))
    assert (out.cpu() - ref).abs().max() <= 1 / 255 + 1e-6
