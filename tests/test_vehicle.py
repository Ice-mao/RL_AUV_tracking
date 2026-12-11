import math

import torch

from utracker.sim import rov
from utracker.sim.vehicle import VehicleCfg, VehicleControl


def _sim(cfg, cmds, seconds=6.0, n=32, seed=0, dt=0.01):
    """Rigid body integrated like PhysX (semi-implicit Euler, world frame, mass/inertia of the spawned body; damping
    only for the holoocean plant)."""
    g = torch.Generator().manual_seed(seed)
    vc = VehicleControl(n, "cpu", cfg, g)
    m, I = rov.MASS, torch.tensor(rov.INERTIA)
    p = torch.zeros(n, 3)
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
    v, w = torch.zeros(n, 3), torch.zeros(n, 3)
    hist = []
    for k in range(int(seconds / dt)):
        cmd = cmds.expand(n, 4) if k % 10 == 0 else None  # 10 Hz policy
        F, T = vc.tick(torch.cat([p, q], -1), torch.cat([v, w], -1), cmd, dt)
        R = rov.quat_to_rot(q)
        v = v + (R @ F[..., None])[..., 0] / m * dt
        w_b = (R.transpose(1, 2) @ w[..., None])[..., 0] + T / I * dt
        w = (R @ w_b[..., None])[..., 0]
        if cfg.plant == "holoocean":
            v, w = v * (1 - rov.LINEAR_DAMPING * dt), w * (1 - rov.ANGULAR_DAMPING * dt)
        p = p + v * dt
        # quaternion update with world angular velocity
        wq = torch.cat([w, torch.zeros(n, 1)], -1)
        x1, y1, z1, w1 = wq.unbind(-1)
        x2, y2, z2, w2 = q.unbind(-1)
        dq = torch.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                          w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)
        q = torch.nn.functional.normalize(q + 0.5 * dt * dq, dim=-1)
        R = rov.quat_to_rot(q)
        hist.append(torch.cat([(R.transpose(1, 2) @ v[..., None])[..., 0], (R.transpose(1, 2) @ w[..., None])[..., 0][:, 2:3],
                               torch.stack([torch.atan2(R[:, 2, 1], R[:, 2, 2]), torch.asin((-R[:, 2, 0]).clamp(-1, 1))], -1)], -1))
    return torch.stack(hist, 1)  # (n, T, 6): v_b, wz, roll, pitch


def test_velocity_tracking_fossen():
    cfg = VehicleCfg(plant="fossen", current_speed=(0.0, 0.0), current_vz=0.0)
    # single-axis steps: every randomized vehicle reaches the command (speeds within the vB22 limits)
    for cmd in ([0.5, 0.0, 0.0, 0.0], [0.0, 0.35, 0.0, 0.0], [0.0, 0.0, 0.3, 0.0], [0.0, 0.0, -0.3, 0.0], [0.0, 0.0, 0.0, 0.6]):
        h = _sim(cfg, torch.tensor([cmd]), seconds=8.0)
        ss = h[:, -100:, :4].mean(1)  # last second
        target = torch.tensor(cmd)
        err = (ss - target).abs()
        assert bool((err < 0.04 + 0.1 * target.abs()).all()), (cmd, ss.mean(0), err.max(0).values)
        assert float(h[:, :, 4:].abs().max()) < math.radians(12), (cmd, float(h[:, :, 4:].abs().max()))
    # combined motion while turning: GUIDED holds the NE velocity between 10 Hz commands, so the body-frame velocity
    # lags the turn; check the speed and the yaw rate
    h = _sim(cfg, torch.tensor([[0.4, 0.0, 0.1, 0.3]]), seconds=8.0)
    ss = h[:, -100:, :4].mean(1)
    assert bool(((torch.linalg.norm(ss[:, :2], dim=-1) - 0.4).abs() < 0.08).all()), ss.mean(0)
    assert bool(((ss[:, 3] - 0.3).abs() < 0.05).all()) and bool(((ss[:, 2] - 0.1).abs() < 0.05).all()), ss.mean(0)


def test_holoocean_plant_tracks_too():
    h = _sim(VehicleCfg(plant="holoocean", current_speed=(0.0, 0.0), current_vz=0.0), torch.tensor([[0.5, 0.0, 0.0, 0.0]]))
    ss = h[:, -100:, :4].mean(1)
    assert bool(((ss - torch.tensor([0.5, 0, 0, 0])).abs() < 0.06).all()), ss.mean(0)


def test_fused_warp_matches_torch():
    if not torch.cuda.is_available():
        return
    from utracker.sim.vehicle import VehicleControl

    for plant in ("fossen", "holoocean"):
        cfg = VehicleCfg(plant=plant)
        n = 64
        a = VehicleControl(n, "cuda", cfg, torch.Generator(device="cuda").manual_seed(3))
        b = VehicleControl(n, "cuda", cfg, torch.Generator(device="cuda").manual_seed(3))
        g = torch.Generator(device="cuda").manual_seed(1)
        for k in range(30):
            q = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda", generator=g) * torch.tensor([0.1, 0.1, 1, 1], device="cuda"), dim=-1)
            pose = torch.cat([torch.randn(n, 3, device="cuda", generator=g), q], -1)
            vel = 0.3 * torch.randn(n, 6, device="cuda", generator=g)
            cmd = (torch.rand(n, 4, device="cuda", generator=g) * 2 - 1) * 0.5 if k % 10 == 0 else None
            Fa, Ta = a.tick(pose, vel, cmd, 0.01, fused=False)
            Fb, Tb = b.tick(pose, vel, cmd, 0.01, fused=True)
            assert torch.allclose(Fa, Fb, atol=2e-3, rtol=1e-3), (plant, k, (Fa - Fb).abs().max())
            assert torch.allclose(Ta, Tb, atol=2e-3, rtol=1e-3), (plant, k, (Ta - Tb).abs().max())
            assert torch.allclose(a.thrust, b.thrust, atol=2e-3, rtol=1e-3)
