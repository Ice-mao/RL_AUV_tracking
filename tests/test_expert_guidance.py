"""ExpertGuidance unit tests (the guide's five, with tempfile instead of pytest's tmp_path) and GuidedPPO on a toy
vectorized env: pure distillation drives the student's action mean to a constant teacher for a feedforward MLP
student, a GRU student (with a uint8 image group in the observations, padded by the recurrent generator) and a CNN
student on image observations; the stock OnPolicyRunner selects GuidedPPO by class name and checkpoints keep the
schedule. CPU only, no simulator."""

import os
import tempfile

import torch
import torch.nn as nn
from tensordict import TensorDict

from utracker.distill.config import ExpertGuidanceCfg
from utracker.distill.expert_guidance import ExpertGuidance
from utracker.distill.export import TeacherGRU, export_teacher

TMP = tempfile.mkdtemp(prefix="eg_test_")


class ConstTeacher(nn.Module):
    """Teacher whose output is always ``value``; input key ``obs_key``."""

    actor_obs_keys: list[str]
    is_recurrent: bool

    def __init__(self, obs_key: str, action_dim: int, value: float):
        super().__init__()
        self.actor_obs_keys = [obs_key]
        self.is_recurrent = False
        self.action_dim = action_dim
        self.value = value

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = obs[self.actor_obs_keys[0]]
        return torch.full((x.shape[0], self.action_dim), self.value)


class FakePolicy:
    def get_actions_log_prob(self, actions):
        return -actions.pow(2).sum(-1)


class FakeTransition:
    def __init__(self, n, a):
        self.actions = torch.zeros(n, a)
        self.action_mean = torch.zeros(n, a)
        self.actions_log_prob = torch.zeros(n)


def _save(module, name):
    path = os.path.join(TMP, name)
    export_teacher(module, path)
    return path


def test_routing_by_group():
    p0 = _save(ConstTeacher("a", 2, 1.0), "t0.pt")
    p1 = _save(ConstTeacher("b", 2, 2.0), "t1.pt")
    eg = ExpertGuidance(ExpertGuidanceCfg(expert_policy_paths=[p0, p1]), num_envs=4, device="cpu")
    obs = {"a": torch.zeros(4, 3), "b": torch.zeros(4, 3), "env_group": torch.tensor([[0.], [1.], [0.], [1.]])}
    tr = FakeTransition(4, 2)
    eg.after_act(FakePolicy(), obs, tr)
    assert torch.equal(tr.expert_actions[:, 0], torch.tensor([1., 2., 1., 2.]))
    assert tr.has_expert_mask.all()


def test_none_group_and_override():
    p0 = _save(ConstTeacher("privileged", 2, 1.0), "t0o.pt")
    cfg = ExpertGuidanceCfg(expert_policy_paths=[p0, None], obs_key_overrides=[{"privileged": "teacher_obs"}, None])
    eg = ExpertGuidance(cfg, num_envs=2, device="cpu")
    obs = {"teacher_obs": torch.zeros(2, 3), "env_group": torch.tensor([[0.], [1.]])}  # no "privileged"
    tr = FakeTransition(2, 2)
    eg.after_act(FakePolicy(), obs, tr)
    assert tr.has_expert_mask.tolist() == [True, False]


def test_blend_schedule_and_teacher_free():
    p0 = _save(ConstTeacher("a", 3, 1.0), "t0b.pt")
    cfg = ExpertGuidanceCfg(expert_policy_paths=[p0], action_blend_warmup_iters=2,
                            action_blend_decay_iters=4, teacher_free_action_indices=[2])
    eg = ExpertGuidance(cfg, num_envs=1, device="cpu")
    assert [eg.blend_weight(i) for i in range(7)] == [1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0]
    tr = FakeTransition(1, 3)
    eg.after_act(FakePolicy(), {"a": torch.zeros(1, 1)}, tr)  # it = 0 -> w = 1
    assert tr.actions.tolist() == [[1.0, 1.0, 0.0]]  # column 2 stays the student's
    assert tr.actions_log_prob.item() == -2.0  # recomputed from the blended action


def test_loss_masks_and_free_columns():
    p0 = _save(ConstTeacher("a", 2, 0.0), "t0l.pt")
    eg = ExpertGuidance(ExpertGuidanceCfg(expert_policy_paths=[p0], loss_fn="mse",
                                          teacher_free_action_indices=[1]), num_envs=2, device="cpu")
    mean = torch.tensor([[1.0, 100.0], [3.0, 100.0]], requires_grad=True)
    loss, _ = eg.loss(mean, torch.zeros(2, 2), torch.tensor([[True], [False]]))
    assert loss.item() == 1.0  # row 0, column 0 only
    loss.backward()
    assert mean.grad[1].abs().sum() == 0 and mean.grad[0, 1] == 0


def test_recurrent_reset():
    teacher = TeacherGRU(nn.GRU(3, 4), nn.Linear(4, 2), None, ["a"])
    p0 = _save(teacher, "gru.pt")
    eg = ExpertGuidance(ExpertGuidanceCfg(expert_policy_paths=[p0]), num_envs=3, device="cpu")
    eg.after_act(FakePolicy(), {"a": torch.ones(3, 3)}, FakeTransition(3, 2))
    h = eg.experts[0].hidden_state
    assert h.shape == (1, 3, 4) and h.abs().sum() > 0
    eg.reset(torch.tensor([0, 1, 0]))
    assert h[:, 1].abs().sum() == 0 and h[:, 0].abs().sum() > 0


def test_decay_func_string_and_state_roundtrip():
    p0 = _save(ConstTeacher("a", 2, 0.0), "t0d.pt")
    cfg = ExpertGuidanceCfg(expert_policy_paths=[p0], weight_decay_func="tests.test_expert_guidance:halve")
    eg = ExpertGuidance(cfg, num_envs=1, device="cpu")
    for _ in range(3):
        eg.on_update_end()
    assert eg.guidance_weight == 0.125
    eg2 = ExpertGuidance(cfg, num_envs=1, device="cpu")
    eg2.load_state_dict(eg.state_dict())
    assert eg2.iteration_count == 3 and eg2.guidance_weight == 0.125


def halve(w: float, it: int) -> float:
    return w * 0.5


# ---------------------------------------------------------------------------------------------- GuidedPPO, toy env
TARGET = (0.5, -0.3)


class ToyEnv:
    """rsl_rl VecEnv with a teacher group, a student vector group, image groups (uint8 sonar, float rgb) and random
    episode ends."""

    def __init__(self, num_envs=64, seed=0):
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, 2, 40
        self.device, self.cfg = "cpu", {}
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.g = torch.Generator().manual_seed(seed)

    def get_observations(self):
        n, g = self.num_envs, self.g
        return TensorDict({
            "policy": torch.randn(n, 3, generator=g), "student": torch.randn(n, 4, generator=g),
            "critic": torch.randn(n, 3, generator=g),
            "sonar": torch.randint(0, 255, (n, 1, 8, 8), dtype=torch.uint8, generator=g),
            "rgb": torch.rand(n, 3, 8, 8, generator=g)}, batch_size=[n])

    def step(self, actions):
        self.episode_length_buf += 1
        dones = (torch.rand(self.num_envs, generator=self.g) < 0.05) | (self.episode_length_buf >= self.max_episode_length)
        self.episode_length_buf[dones] = 0
        return self.get_observations(), torch.zeros(self.num_envs), dones.long(), {"time_outs": torch.zeros(self.num_envs)}


def _train_cfg(actor: dict, obs_actor: list[str], **guide):
    eg = dict(expert_policy_paths=[_save(_TargetTeacher(), "target.pt")], loss_fn="mse", **guide)
    return {
        "num_steps_per_env": 16, "save_interval": 1000, "multi_gpu": None, "logger": "tensorboard",
        "obs_groups": {"actor": obs_actor, "critic": ["critic"]},
        "algorithm": {"class_name": "utracker.distill.ppo:GuidedPPO", "num_learning_epochs": 4, "num_mini_batches": 2,
                      "learning_rate": 3e-3, "schedule": "fixed", "entropy_coef": 0.0, "pure_distillation": True,
                      "expert_guidance_cfg": eg},
        "actor": actor,
        "critic": {"class_name": "MLPModel", "hidden_dims": [32, 32], "activation": "elu"},
    }


class _TargetTeacher(nn.Module):
    actor_obs_keys: list[str]
    is_recurrent: bool

    def __init__(self):
        super().__init__()
        self.actor_obs_keys = ["policy"]
        self.is_recurrent = False
        self.register_buffer("target", torch.tensor(TARGET))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.target.expand(obs["policy"].shape[0], 2)


def _run(cfg, iters):
    from rsl_rl.utils import resolve_callable

    env = ToyEnv()
    obs = env.get_observations()
    alg = resolve_callable(cfg["algorithm"]["class_name"]).construct_algorithm(obs, env, cfg, "cpu")
    alg.train_mode()
    stats = []
    for _ in range(iters):
        with torch.inference_mode():
            for _ in range(cfg["num_steps_per_env"]):
                a = alg.act(obs)
                obs, r, d, extras = env.step(a)
                alg.process_env_step(obs, r, d, extras)
            alg.compute_returns(obs)
        stats.append(alg.update())
    alg.eval_mode()
    alg.actor.reset()
    with torch.no_grad():
        mean = alg.actor(env.get_observations())
    return alg, stats, mean


def _dist(std=0.2):
    return {"class_name": "GaussianDistribution", "init_std": std}


def test_guided_ppo_pure_distillation_mlp():
    cfg = _train_cfg({"class_name": "MLPModel", "hidden_dims": [32, 32], "activation": "elu", "distribution_cfg": _dist()},
                     ["student"], action_blend_warmup_iters=2, action_blend_decay_iters=4)
    alg, stats, mean = _run(cfg, 60)
    err = (mean - torch.tensor(TARGET)).abs().max().item()
    assert err < 0.05, err
    assert stats[-1]["imitation"] < 0.1 * stats[0]["imitation"], (stats[0]["imitation"], stats[-1]["imitation"])
    assert stats[0]["expert_guidance/blend_weight"] == 1.0 and stats[-1]["expert_guidance/blend_weight"] == 0.0
    assert "expert_guidance/action_mse_group_0" in stats[-1]
    # pure distillation: the std gets no gradient
    assert torch.allclose(alg.actor.distribution.std_param, torch.full((2,), 0.2))


def test_guided_ppo_recurrent_student_with_image_obs():
    cfg = _train_cfg({"class_name": "RNNModel", "hidden_dims": [32], "activation": "elu", "rnn_type": "gru",
                      "rnn_hidden_dim": 16, "distribution_cfg": _dist()}, ["student"])
    alg, stats, mean = _run(cfg, 80)
    assert alg.storage.observations["sonar"].dtype == torch.uint8
    err = (mean - torch.tensor(TARGET)).abs().max().item()
    assert err < 0.05, err


def test_guided_ppo_cnn_student():
    cnn = {"output_channels": [8, 8], "kernel_size": 3, "stride": 2, "global_pool": "avg", "flatten": True}
    cfg = _train_cfg({"class_name": "CNNModel", "hidden_dims": [32], "activation": "elu", "cnn_cfg": cnn,
                      "distribution_cfg": _dist()}, ["student", "rgb"])
    _, _, mean = _run(cfg, 80)
    err = (mean - torch.tensor(TARGET)).abs().max().item()
    assert err < 0.05, err


def test_runner_selects_guided_ppo_and_checkpoints_schedule():
    from rsl_rl.runners import OnPolicyRunner

    from utracker.distill.ppo import GuidedPPO

    cfg = _train_cfg({"class_name": "MLPModel", "hidden_dims": [32], "activation": "elu", "distribution_cfg": _dist()},
                     ["student"], action_blend_warmup_iters=1, action_blend_decay_iters=10)
    runner = OnPolicyRunner(ToyEnv(), cfg, log_dir=None, device="cpu")
    assert isinstance(runner.alg, GuidedPPO)
    runner.learn(4)
    assert runner.alg.guidance.iteration_count == 4
    path = os.path.join(TMP, "ckpt.pt")
    runner.save(path)
    cfg2 = _train_cfg({"class_name": "MLPModel", "hidden_dims": [32], "activation": "elu", "distribution_cfg": _dist()},
                      ["student"], action_blend_warmup_iters=1, action_blend_decay_iters=10)
    runner2 = OnPolicyRunner(ToyEnv(), cfg2, log_dir=None, device="cpu")
    runner2.load(path)
    assert runner2.alg.guidance.iteration_count == 4
    assert runner2.alg.guidance.blend_weight(runner2.alg.guidance.iteration_count) == 0.7
