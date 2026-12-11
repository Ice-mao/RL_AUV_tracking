"""Teacher export as a self-describing TorchScript module (the guide's step 1): the observation keys the actor reads
(in concatenation order), the observation normalizer folded in, ``is_recurrent`` and the RNN hidden-state buffer.
``forward(dict[str, Tensor])`` returns the deterministic action (the distribution mean).

``teacher_from_model`` builds the wrapper from an rsl_rl 5.5 MLPModel / RNNModel actor (normalizer = its
``obs_normalizer``, actor = its MLP followed by the distribution's deterministic-output module).

No ``from __future__ import annotations`` here: TorchScript cannot resolve the postponed class annotations."""

import copy
import os

import torch
import torch.nn as nn


class TeacherMLP(nn.Module):
    """Feedforward teacher: concat(obs[k] for k in keys) -> normalizer -> actor."""

    actor_obs_keys: list[str]
    is_recurrent: bool

    def __init__(self, actor: nn.Module, normalizer: nn.Module | None, obs_keys: list[str]):
        super().__init__()
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer is not None else nn.Identity()
        self.actor_obs_keys = list(obs_keys)
        self.is_recurrent = False

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.cat([obs[k] for k in self.actor_obs_keys], dim=-1)
        return self.actor(self.normalizer(x))


class TeacherGRU(nn.Module):
    """Recurrent teacher: normalizer -> GRU -> actor. The distiller rebuilds hidden_state's batch dim to num_envs."""

    actor_obs_keys: list[str]
    is_recurrent: bool

    def __init__(self, rnn: nn.GRU, actor: nn.Module, normalizer: nn.Module | None, obs_keys: list[str]):
        super().__init__()
        self.rnn = copy.deepcopy(rnn)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer is not None else nn.Identity()
        self.actor_obs_keys = list(obs_keys)
        self.is_recurrent = True
        self.register_buffer("hidden_state", torch.zeros(rnn.num_layers, 1, rnn.hidden_size))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.cat([obs[k] for k in self.actor_obs_keys], dim=-1)
        x = self.normalizer(x)
        out, h = self.rnn(x.unsqueeze(0), self.hidden_state)
        self.hidden_state[:] = h  # in place: the buffer keeps its identity
        return self.actor(out.squeeze(0))


def export_teacher(module: nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    module = module.to("cpu").eval()
    torch.jit.script(module).save(path)


def teacher_from_model(model: nn.Module) -> nn.Module:
    """Wrap an rsl_rl 5.5 MLPModel or GRU RNNModel actor (rsl_rl's own JIT path takes a pre-concatenated tensor and
    no keys, hence this wrapper)."""
    head = nn.Sequential(copy.deepcopy(model.mlp), model.distribution.as_deterministic_output_module()) \
        if model.distribution is not None else copy.deepcopy(model.mlp)
    normalizer = model.obs_normalizer if getattr(model, "obs_normalization", False) else None
    keys = list(model.obs_groups)
    if getattr(model, "is_recurrent", False):
        if not isinstance(model.rnn.rnn, nn.GRU):
            raise NotImplementedError("only GRU recurrent teachers are exported")
        return TeacherGRU(model.rnn.rnn, head, normalizer, keys)
    return TeacherMLP(head, normalizer, keys)

