import math

import torch

from utracker.belief3d import BatchedEKF3D
from utracker.sim.perception import esdf_rays, line_of_sight, ray_directions


def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_measurement_jacobian_matches_finite_difference():
    ekf = BatchedEKF3D(1, 0.1, 0.1, "cpu")
    ekf.x[0, :3] = torch.tensor([3.0, 1.0, -0.5])
    R = _rot_z(0.4)[None]
    agent = torch.tensor([[0.5, -0.2, 0.3]])
    # finite-difference Jacobian of measure(R^T (p - agent)) w.r.t. p
    f = lambda p: BatchedEKF3D.measure((R.transpose(1, 2) @ (p - agent)[..., None])[..., 0])  # noqa: E731
    p0 = ekf.x[:, :3].clone()
    J_fd = torch.stack([(f(p0 + h) - f(p0 - h))[0] / 2e-3 for h in torch.eye(3)[:, None] * 1e-3], 1)
    # analytic H read through one update: small prior P = eps I and R = I give K ~ eps H^T, so dx / eps ~ H^T innov
    eps = 1e-4
    z0 = f(p0)
    ekf.P[:] = torch.eye(6) * eps
    x_before = ekf.x.clone()
    ekf.update(z0 + torch.tensor([[1.0, 0.0, 0.0]]), torch.eye(3)[None], agent, R, torch.tensor([True]))
    dx = (ekf.x - x_before)[0, :3] / eps  # = H^T [1, 0, 0] = d range / d position
    assert torch.allclose(dx, J_fd[0], atol=1e-2)


def test_ekf_converges_on_moving_target():
    E, dt = 8, 0.1
    ekf = BatchedEKF3D(E, dt, 0.05, "cpu")
    g = torch.Generator().manual_seed(0)
    p = torch.randn(E, 3, generator=g) * 2 + torch.tensor([4.0, 0, 0])
    v = torch.randn(E, 3, generator=g) * 0.2
    ekf.reset(torch.arange(E), p + torch.randn(E, 3, generator=g), 2.0)
    agent = torch.zeros(E, 3)
    R = torch.eye(3).repeat(E, 1, 1)
    Rm = torch.diag(torch.tensor([0.05, 0.02, 0.05]) ** 2).repeat(E, 1, 1)
    ld0 = ekf.logdet_pos().clone()
    for _ in range(100):
        p = p + v * dt
        ekf.predict()
        z = BatchedEKF3D.measure(p - agent) + torch.randn(E, 3, generator=g) * torch.tensor([0.05, 0.02, 0.05])
        ekf.update(z, Rm, agent, R, torch.ones(E, dtype=torch.bool))
    err = torch.linalg.norm(ekf.x[:, :3] - p, dim=-1)
    assert float(err.max()) < 0.5 and bool((ekf.logdet_pos() < ld0 - 3).all())


def test_rays_and_line_of_sight_in_a_box():
    lo, hi = torch.tensor([-5.0, -3.0, 0.0]), torch.tensor([5.0, 3.0, 4.0])

    def dist(p):
        return torch.minimum(p - lo, hi - p).amin(-1).clamp_min(0)

    origin = torch.tensor([[1.0, 0.0, 2.0]])
    dirs = ray_directions(8, (0.0,), up_down=True)
    t = esdf_rays(dist, origin, torch.eye(3)[None], dirs, max_range=10.0, iters=30)[0]
    expect = torch.tensor([4.0, 3 * math.sqrt(2), 3.0, 3 * math.sqrt(2), 6.0, 3 * math.sqrt(2), 3.0, 3 * math.sqrt(2), 2.0, 2.0])
    assert torch.allclose(t, expect, atol=0.06), t
    a, b = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]), torch.tensor([[3.0, 0.0, 2.0], [0.0, 2.95, 2.0]])
    los = line_of_sight(dist, a, b, 16, 0.15)
    assert los.tolist() == [True, True]
