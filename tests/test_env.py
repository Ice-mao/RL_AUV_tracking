import math

import torch

from utracker.belief import BatchedEKF
from utracker.cfg import DynamicsCfg, TrackingEnvCfg
from utracker.dynamics import PlanarFossen
from utracker.env import TrackingEnv
from utracker.geometry import ray_box, ray_circles

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_ray_circles_hits_front_surface():
    origin = torch.zeros(1, 2)
    dirs = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    circles = torch.tensor([[[5.0, 0.0, 1.0], [0.0, 0.0, 0.0]]])  # second slot inactive
    dist, idx = ray_circles(origin, dirs, circles)
    assert torch.allclose(dist[0, 0], torch.tensor(4.0))
    assert dist[0, 1] > 1e5
    assert idx[0, 0] == 0


def test_ray_box_from_center():
    d = ray_box(torch.zeros(1, 2), torch.tensor([[[1.0, 0.0], [-0.6, 0.8]]]), 10.0)
    assert torch.allclose(d, torch.tensor([[10.0, 12.5]]))


def test_fossen_reaches_steady_surge_speed():
    dyn = PlanarFossen(DynamicsCfg(), "cpu")
    eta, nu = torch.zeros(1, 3), torch.zeros(1, 3)
    des = torch.tensor([[0.5, 0.0, 0.0]])
    cur = torch.zeros(1, 2)
    for _ in range(400):
        tau = dyn.velocity_control(nu, des, torch.zeros(1, 3))
        eta, nu = dyn.step(eta, nu, tau, cur, 0.05)
    assert abs(nu[0, 0].item() - 0.5) < 0.02
    assert eta[0, 0].item() > 5.0


def test_ekf_converges_with_measurements():
    ekf = BatchedEKF(1, 0.1, 0.5, 0.2, 0.01, "cpu")
    ekf.reset(torch.tensor([0]), torch.tensor([[4.0, 1.0]]), 50.0)
    target = torch.tensor([3.0, 0.0])
    agent, yaw = torch.zeros(1, 2), torch.zeros(1)
    start = ekf.logdet_pos().item()
    for _ in range(30):
        z = torch.tensor([[target.norm().item(), math.atan2(0.0, 3.0)]])
        ekf.update(z, agent, yaw, torch.tensor([True]))
        ekf.predict()
    assert ekf.logdet_pos().item() < start - 5
    assert torch.linalg.norm(ekf.x[0, :2] - target) < 0.3


def test_env_step_shapes_and_resets():
    cfg = TrackingEnvCfg(num_envs=64, device=DEV, max_episode_steps=20)
    env = TrackingEnv(cfg)
    obs = env.get_observations()
    assert obs["policy"].shape == (64, 28)
    assert obs["privileged"].shape == (64, 6)
    assert obs["proprio"].shape == (64, 5)
    total_dones = 0
    for _ in range(25):
        obs, rew, dones, extras = env.step(torch.rand(64, 2, device=DEV) * 2 - 1)
        assert torch.isfinite(rew).all()
        assert torch.isfinite(obs["policy"]).all()
        total_dones += int(dones.sum())
    assert total_dones >= 64  # every env times out at least once
    assert (env.episode_length_buf < 20).all()

