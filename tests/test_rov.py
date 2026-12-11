"""The batched controllers must reproduce RL_AUV_tracking/auv_control exactly. The reference code is the utracker branch
of this repository: set RL_AUV_TRACKING to a checkout of it (skipped otherwise)."""

import os
import types

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from utracker.sim import rov

AUV_ROOT = os.environ.get("RL_AUV_TRACKING", "")


def _orig():
    if not AUV_ROOT or not os.path.isdir(os.path.join(AUV_ROOT, "auv_control")):
        pytest.skip("reference controllers not available: set RL_AUV_TRACKING to a checkout of the utracker branch of this "
                    "repository (RL_AUV_tracking/auv_control)")
    import importlib.util

    def load(name):  # the module files only; the auv_control package __init__ pulls heavy deps
        spec = importlib.util.spec_from_file_location(f"orig_{name}", os.path.join(AUV_ROOT, "auv_control", "control", f"{name}.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    LQR = load("lqr").LQR
    pid = load("pid")
    PID, CmdVel = pid.PID, pid.CmdVel
    return LQR, PID, CmdVel


def _random_states(E, seed=0):
    g = np.random.default_rng(seed)
    pos = g.normal(size=(E, 3))
    rot = Rotation.from_euler("xyz", g.uniform([-0.4, -0.4, -np.pi], [0.4, 0.4, np.pi], size=(E, 3)))
    v = g.normal(scale=0.3, size=(E, 3))
    w_world = g.normal(scale=0.3, size=(E, 3))
    q = rot.as_quat()  # xyzw
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    x = rov.HoloState(t(pos), t(q), t(v), t(w_world), imu_offset=None)
    olds = []
    for i in range(E):
        R = rot[i].as_matrix()
        s = types.SimpleNamespace()
        s.vec = np.concatenate([pos[i], v[i], rot[i].as_euler("xyz", degrees=True), R.T @ w_world[i]])
        s.mat = np.eye(5)
        s.mat[:3, :3] = R @ np.diag([1, -1, -1])
        s.T_ned_to_nwu = np.diag([1, -1, -1])
        s.body_velocity = s.mat[:3, :3].T @ s.vec[3:6]
        s.body_angular_velocity = s.mat[:3, :3].T @ s.vec[9:12]
        olds.append(s)
    return x, olds


def test_state_matches():
    x, olds = _random_states(8)
    for i, s in enumerate(olds):
        assert np.allclose(x.vec[i].numpy(), s.vec, atol=1e-3)
        assert np.allclose(x.mat[i].numpy(), s.mat[:3, :3], atol=1e-5)


def test_lqr_matches_original():
    LQR, _, _ = _orig()
    gains = rov.LQR_TEACHER_0831
    old = LQR(**{k: list(v) if isinstance(v, tuple) else v for k, v in gains.items()}, robo_type="BlueROV2")
    new = rov.BatchedLQR("cpu", **gains)
    assert np.allclose(new.K.numpy(), old.K, rtol=1e-4, atol=1e-4)
    assert abs(new.K[0, 0].item() - 100.0) < 1e-2
    x, olds = _random_states(16, seed=1)
    g = np.random.default_rng(2)
    xd = np.zeros((16, 12))
    xd[:, :3] = g.normal(size=(16, 3))
    xd[:, 8] = g.uniform(-180, 180, size=16)
    f_new = new(x, torch.tensor(xd, dtype=torch.float32)).numpy()
    for i, s in enumerate(olds):
        f_old = old.u(s, types.SimpleNamespace(vec=xd[i].copy()))
        assert np.allclose(f_new[i], f_old, rtol=1e-3, atol=1e-3), (i, f_new[i], f_old)


def test_pid_matches_original():
    _, PID, CmdVel = _orig()
    E = 6
    new = rov.BatchedCmdVelPID(E, "cpu")
    olds_pid = [PID(robo_type="BlueROV2") for _ in range(E)]
    g = np.random.default_rng(3)
    for step in range(5):
        x, olds = _random_states(E, seed=10 + step)
        cmd = np.stack([g.uniform(-1, 1, E), np.where(np.arange(E) % 2, 0.0, g.uniform(-0.3, 0.3, E)),
                        g.uniform(-0.5, 0.5, E)], -1)
        cmd[0, 2] = olds[0].body_angular_velocity[2] + 0.001  # inside the yaw dead-band
        f_new = new(x, torch.tensor(cmd, dtype=torch.float32)).numpy()
        for i in range(E):
            c = CmdVel()
            c.linear.x, c.linear.z, c.angular.z = cmd[i]
            f_old = olds_pid[i].u(olds[i], c)
            assert np.allclose(f_new[i], f_old, rtol=1e-3, atol=2e-2), (step, i, f_new[i], f_old)


def test_realized_wrench_factors():
    """Commanded wrench -> controller allocation -> true BlueROV2 geometry = diag(0.5, 0.5, 1, 0.985, 0.484, 0.395)."""
    plant = rov.ThrusterPlant("cpu")
    Minv = torch.tensor(rov.controller_allocation(), dtype=torch.float32)
    W = torch.eye(6)
    f = W @ Minv.T
    F = f @ plant.D
    T = f @ plant.PxD
    real = torch.cat([F, T], -1)
    assert torch.allclose(real, torch.diag(torch.tensor([0.5, 0.5, 1.0, 0.985, 0.484, 0.395])), atol=6e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the Warp path")
def test_fused_warp_matches_torch():
    pytest.importorskip("warp")
    from utracker.sim.rov_warp import FusedLQRPlant

    E = 64
    g = torch.Generator().manual_seed(5)
    q = torch.nn.functional.normalize(torch.randn(E, 4, generator=g) * torch.tensor([0.2, 0.2, 1.0, 1.0]), dim=-1)
    pos = torch.randn(E, 3, generator=g) * 3
    origins = torch.randn(E, 3, generator=g) * 50
    vel = torch.randn(E, 6, generator=g) * 0.3
    target = torch.cat([pos + torch.randn(E, 3, generator=g), torch.rand(E, 1, generator=g) * 6 - 3], -1)
    x = rov.HoloState(pos, q, vel[:, :3], vel[:, 3:])
    u = rov.BatchedLQR("cpu", **rov.LQR_TEACHER_0831)(x, rov.desired_from_waypoint(target))
    F_ref, T_ref = rov.ThrusterPlant("cpu")(u, q)
    fused = FusedLQRPlant(E, "cuda", **rov.LQR_TEACHER_0831)
    F, T, thr = (t.cpu() for t in fused(torch.cat([pos + origins, q], -1).cuda(), vel.cuda(), origins.cuda(), target.cuda()))
    assert torch.allclose(thr, u, atol=2e-3, rtol=1e-3), (thr - u).abs().max()
    assert torch.allclose(F, F_ref, atol=2e-3, rtol=1e-3) and torch.allclose(T, T_ref, atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for the Warp path")
def test_fused_waypoints_match_torch():
    pytest.importorskip("warp")
    from utracker.sim.rov_warp import FusedLQRPlant

    E, K = 32, 5
    g = torch.Generator().manual_seed(7)
    q = torch.nn.functional.normalize(torch.randn(E, 4, generator=g) * torch.tensor([0.1, 0.1, 1.0, 1.0]), dim=-1)
    origins = torch.zeros(E, 3)
    wps = torch.cumsum(torch.randn(E, K, 3, generator=g), 1)
    start = torch.zeros(E, 3)
    fused = FusedLQRPlant(E, "cuda", **rov.LQR_TARGET_3D)
    fused.set_waypoints(wps.cuda(), start.cuda(), 0.5)
    ref = rov.BatchedWaypoints(wps.clone(), start.clone(), 0.5)
    lqr, plant = rov.BatchedLQR("cpu", **rov.LQR_TARGET_3D), rov.ThrusterPlant("cpu")
    for it in range(4):  # positions near successive waypoints so that some envs advance
        pos = wps[:, min(it, K - 1)] + 0.3 * torch.randn(E, 3, generator=g)
        vel = 0.2 * torch.randn(E, 6, generator=g)
        # feed the COM pose such that the IMUSocket lands on `pos`
        com = pos - (rov.quat_to_rot(q) @ torch.tensor(rov.IMU_OFFSET))
        x = rov.HoloState(com, q, vel[:, :3], vel[:, 3:])
        F_ref, T_ref = plant(lqr(x, rov.desired_from_waypoint(ref.next(x.vec[:, :3]))), q)
        F, T, _ = (t.cpu() for t in fused(torch.cat([com, q], -1).cuda(), vel.cuda(), origins.cuda()))
        assert torch.equal(fused.wp_idx.cpu().long(), ref.idx), it
        assert torch.allclose(F, F_ref, atol=3e-3, rtol=1e-3) and torch.allclose(T, T_ref, atol=3e-3, rtol=1e-3), it
