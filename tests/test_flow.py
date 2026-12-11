import torch

from utracker.distill.flow import FlowChunkDistribution, build_chunk_labels


def test_chunk_labels_follow_the_trajectory_and_stop_at_episode_ends():
    T, B, R, A, H = 6, 2, 2, 1, 5
    # teacher command at decision t, executed step k: 10 t + k (env 0); env 1 the negatives
    ex = torch.tensor([[[10 * t + k] for k in range(R)] for t in range(T)], dtype=torch.float32)  # (T, R, A)
    ex = torch.stack([ex, -ex], 1)  # (T, B, R, A)
    valid = torch.ones(T, B, R, dtype=torch.bool)
    valid[3, 1, 1] = False  # env 1: its episode ended inside decision 3 (the second step belongs to the next one)
    dones = torch.zeros(T, B)
    dones[3, 1] = 1
    lab, msk = build_chunk_labels(ex, valid, dones, H)
    assert lab.shape == (T, B, H * A) and msk.shape == (T, B, H)
    assert lab[0, 0].tolist() == [0, 1, 10, 11, 20]
    assert msk[0, 0].all()
    assert msk[4, 0].tolist() == [True, True, True, True, False]  # rollout end (T = 6 decisions)
    # env 1: from decision 2 the chunk runs into the episode end during decision 3
    assert msk[2, 1].tolist() == [True, True, True, False, False]
    assert msk[4, 1].all() or msk[4, 1].tolist() == [True, True, True, True, False]  # the next episode is a fresh start


def test_flow_head_fits_a_conditional_chunk():
    torch.manual_seed(0)
    d = FlowChunkDistribution(8 * 3, action_dim=3, context_dim=16, hidden_dim=128, flow_steps=4)
    proj = torch.nn.Linear(4, 16)
    opt = torch.optim.Adam(list(d.parameters()) + list(proj.parameters()), lr=3e-3)
    for _ in range(600):
        x = torch.randn(256, 4)
        target = torch.tanh(x[:, :3]).repeat(1, 8)  # the chunk repeats a context-dependent command
        d.update(proj(x))
        loss, _ = d.flow_loss(target, torch.ones(256, 8, dtype=torch.bool))
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = torch.randn(512, 4)
    with torch.no_grad():
        out = d.deterministic_output(proj(x))
        d.update(proj(x))
        s = d.sample()
    target = torch.tanh(x[:, :3]).repeat(1, 8)
    assert out.shape == (512, 24) and s.shape == (512, 24)
    assert (out - target).abs().mean() < 0.1, (out - target).abs().mean()
    assert (s - target).abs().mean() < 0.2


def test_diffusion_head_fits_a_conditional_chunk():
    from utracker.distill.flow import DiffusionChunkDistribution, ddim_timesteps

    assert ddim_timesteps(100, 20) == list(range(95, -1, -5))
    torch.manual_seed(0)
    d = DiffusionChunkDistribution(8 * 3, action_dim=3, context_dim=16, hidden_dim=128, infer_steps=20, train_steps=100)
    proj = torch.nn.Linear(4, 16)
    opt = torch.optim.Adam(list(d.parameters()) + list(proj.parameters()), lr=3e-3)
    for _ in range(1500):
        x = torch.randn(256, 4)
        target = torch.tanh(x[:, :3]).repeat(1, 8)
        d.update(proj(x))
        loss, _ = d.flow_loss(target, torch.ones(256, 8, dtype=torch.bool))
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = torch.randn(512, 4)
    with torch.no_grad():
        out = d.deterministic_output(proj(x))
        d.update(proj(x))
        s = d.sample()
        exp = d.as_deterministic_output_module()(proj(x))
    target = torch.tanh(x[:, :3]).repeat(1, 8)
    assert out.shape == (512, 24) and s.shape == (512, 24)
    assert (out - target).abs().mean() < 0.1, (out - target).abs().mean()
    assert (s - target).abs().mean() < 0.2, (s - target).abs().mean()
    assert torch.allclose(exp, out, atol=1e-5)


def test_step_decay_weights_the_executed_steps():
    d = FlowChunkDistribution(20 * 3, action_dim=3, context_dim=16, step_decay=8.0)
    w = d.loss_weights(torch.ones(2, 20))
    assert w.shape == (2, 60) and torch.allclose(w[:, :3], torch.ones(2, 3))
    share = w[0, ::3] / w[0, ::3].sum()
    assert abs(share[0].item() - 1 / 8) < 0.01  # the executed step's share of an H = 8 head with uniform weights
    m = torch.ones(1, 20)
    m[0, 10:] = 0
    assert (d.loss_weights(m)[0, 30:] == 0).all()
    assert torch.equal(FlowChunkDistribution(60, action_dim=3, context_dim=16).loss_weights(m), m.repeat_interleave(3, -1))
