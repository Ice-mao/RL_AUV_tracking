"""ExpertGuidance: frozen teachers routed by env group, DAgger action blending and the imitation loss. No trainable
parameters. Four entry points: after_act (every rollout step), reset (after env.step), loss (every mini-batch),
on_update_end (every iteration). Same semantics as the guide's step 2.

Deviations from the guide (forced by rsl_rl 5.5, see ppo.py):
- ``policy`` in after_act only needs ``get_actions_log_prob(actions)``; rsl_rl 5.5 models call it
  ``get_output_log_prob``, so GuidedPPO passes a thin adapter.
- ``transition.action_mean`` does not exist on rsl_rl 5.5 transitions; GuidedPPO sets it (the actor's
  ``output_mean`` after the stochastic forward) before calling after_act.
- ``weight_decay_func`` may also be a "module:function" string (Isaac Lab's to_dict turns callables into strings).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .config import ExpertGuidanceCfg


def _resolve_func(f):
    if isinstance(f, str):
        from rsl_rl.utils import resolve_callable

        return resolve_callable(f)
    return f


class ExpertGuidance:
    """Per-group frozen teachers + DAgger action blending + imitation loss."""

    def __init__(self, cfg: ExpertGuidanceCfg, num_envs: int, device: str | torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.iteration_count = 0
        self.guidance_weight = cfg.guidance_weight
        self.weight_decay_func = _resolve_func(cfg.weight_decay_func)

        n = len(cfg.expert_policy_paths)
        overrides = cfg.obs_key_overrides or [None] * n
        if len(overrides) != n:
            raise ValueError("obs_key_overrides must have the same length as expert_policy_paths")

        self.experts: list[torch.jit.ScriptModule | None] = []
        # per teacher: [(key inside the teacher, key in the env), ...]
        self.expert_key_pairs: list[list[tuple[str, str]]] = []
        for path, key_map in zip(cfg.expert_policy_paths, overrides):
            if path is None:
                self.experts.append(None)
                self.expert_key_pairs.append([])
                continue
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            m = torch.jit.load(path, map_location=self.device).eval()
            key_map = key_map or {}
            self.expert_key_pairs.append([(k, key_map.get(k, k)) for k in m.actor_obs_keys])
            if getattr(m, "is_recurrent", False):
                layers, _, hidden = m.hidden_state.shape
                m.hidden_state = torch.zeros(layers, num_envs, hidden, device=self.device)
                if hasattr(m, "cell_state"):
                    m.cell_state = torch.zeros(layers, num_envs, hidden, device=self.device)
            self.experts.append(m)
        if all(e is None for e in self.experts):
            raise ValueError("at least one teacher is required; do not enable ExpertGuidance without distillation")
        self.num_experts = n

        if cfg.expert_action_indices is not None:
            if len(cfg.expert_action_indices) != n:
                raise ValueError("expert_action_indices must have the same length as expert_policy_paths")
            self.index_maps = [
                torch.tensor(m, dtype=torch.long, device=self.device) if m is not None else None
                for m in cfg.expert_action_indices
            ]
        else:
            self.index_maps = None
        self._free_mask: torch.Tensor | None = None

        self._err_sum = torch.zeros(n, device=self.device)
        self._err_cnt = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------ schedule
    def blend_weight(self, it: int) -> float:
        warmup = self.cfg.action_blend_warmup_iters
        if warmup is None:
            return 0.0
        decay = self.cfg.action_blend_decay_iters
        if it < warmup:
            return 1.0
        if decay > 0 and it < warmup + decay:
            return 1.0 - (it - warmup) / decay
        return 0.0

    def free_mask(self, action_dim: int) -> torch.Tensor:
        """(action_dim,) bool, True = the column is not supervised by any teacher."""
        if self._free_mask is None or self._free_mask.numel() != action_dim:
            mask = torch.zeros(action_dim, dtype=torch.bool, device=self.device)
            if self.cfg.teacher_free_action_indices:
                mask[torch.tensor(self.cfg.teacher_free_action_indices, device=self.device)] = True
            if self.index_maps is not None:
                covered = torch.zeros(action_dim, dtype=torch.bool, device=self.device)
                for m in self.index_maps:
                    if m is not None:
                        covered[m] = True
                mask |= ~covered
            self._free_mask = mask
        return self._free_mask

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def after_act(self, policy, obs, transition) -> None:
        """Call after policy.act() and before env.step(). Rewrites transition.actions."""
        num_envs, action_dim = transition.actions.shape
        if self.num_experts == 1:
            group = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        else:
            group = obs[self.cfg.env_group_obs_name].reshape(-1).long()

        expert_actions = torch.zeros(num_envs, action_dim, device=self.device)
        has_expert = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        keep = ~self.free_mask(action_dim)

        for g, expert in enumerate(self.experts):
            if expert is None:
                continue
            mask = group == g
            if not mask.any():
                continue
            # forward over all envs: a recurrent teacher keeps its hidden state by env index, slicing would misalign it
            a = expert({inner: obs[outer] for inner, outer in self.expert_key_pairs[g]})
            if self.cfg.expert_action_clip is not None:
                c = self.cfg.expert_action_clip
                a = a.clamp(-c, c)
            if self.cfg.expert_action_select is not None:
                a = a[:, self.cfg.expert_action_select]
            if self.index_maps is not None and self.index_maps[g] is not None:
                full = torch.zeros(num_envs, action_dim, device=self.device, dtype=a.dtype)
                full[:, self.index_maps[g]] = a
                a = full
            expert_actions[mask] = a[mask]
            has_expert |= mask

            diff = (transition.action_mean[mask] - a[mask])[:, keep]
            self._err_sum[g] += diff.pow(2).sum()
            self._err_cnt[g] += diff.numel()

        transition.expert_actions = expert_actions
        transition.has_expert_mask = has_expert

        w = self.blend_weight(self.iteration_count)
        if w > 0.0 and has_expert.any():
            student = transition.actions
            blended = w * expert_actions + (1.0 - w) * student
            blended = torch.where(self.free_mask(action_dim), student, blended)  # unsupervised columns stay student
            transition.actions = torch.where(has_expert.unsqueeze(-1), blended, student)
            # the executed action changed: recompute log_prob from it, otherwise the PPO ratio is wrong
            transition.actions_log_prob = policy.get_actions_log_prob(transition.actions).detach()

    @torch.no_grad()
    def teacher_actions(self, obs) -> torch.Tensor:
        """The (single) teacher's commands for all envs at this control step (action-chunk students: queried by the
        chunk executor at every control step, flow.ChunkExecEnv)."""
        g = 0  # (render / learner GPU pairs: the env's observations come from the env device)
        a = self.experts[g]({inner: obs[outer].to(self.device) for inner, outer in self.expert_key_pairs[g]})
        if self.cfg.expert_action_clip is not None:
            a = a.clamp(-self.cfg.expert_action_clip, self.cfg.expert_action_clip)
        if self.cfg.expert_action_select is not None:
            a = a[:, self.cfg.expert_action_select]
        if self.index_maps is not None and self.index_maps[g] is not None:
            raise NotImplementedError("action-chunk students: teacher index maps")
        return a

    def reset(self, dones: torch.Tensor) -> None:
        """Call after the env step: zero the recurrent teachers' hidden state of finished envs."""
        done = dones.reshape(-1).bool()
        for expert in self.experts:
            if expert is None or not getattr(expert, "is_recurrent", False):
                continue
            expert.hidden_state[:, done] = 0.0
            if hasattr(expert, "cell_state"):
                expert.cell_state[:, done] = 0.0

    # ------------------------------------------------------------------ update
    def loss(
        self,
        action_mean: torch.Tensor,
        expert_actions: torch.Tensor,
        has_expert_mask: torch.Tensor,
        action_std: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Weighted imitation loss (add it to the total loss) and stats. Recurrent (T, B, A) inputs are flattened."""
        action_dim = action_mean.shape[-1]
        action_mean = action_mean.reshape(-1, action_dim)
        expert_actions = expert_actions.reshape(-1, action_dim).detach()
        m = has_expert_mask.reshape(-1).bool()
        if not m.any():
            return action_mean.sum() * 0.0, {"loss": 0.0}

        pred, target = action_mean[m], expert_actions[m]
        if self.cfg.loss_fn == "huber":
            per = F.huber_loss(pred, target, reduction="none")
        else:
            per = F.mse_loss(pred, target, reduction="none")
        if self.cfg.error_type == "std_weighted":
            std = action_std.reshape(-1, action_dim)[m].detach()
            per = per / (std.pow(2) + 1e-8)
        per = per[:, ~self.free_mask(action_dim)]
        raw = per.mean()
        return self.guidance_weight * raw, {"loss": raw.item()}

    def on_update_end(self) -> dict[str, float]:
        stats = {
            "guidance_weight": self.guidance_weight,
            "blend_weight": self.blend_weight(self.iteration_count),
        }
        for g in range(self.num_experts):
            if self._err_cnt[g] > 0:
                stats[f"action_mse_group_{g}"] = (self._err_sum[g] / self._err_cnt[g]).item()
        self._err_sum.zero_()
        self._err_cnt.zero_()
        if self.weight_decay_func is not None:
            self.guidance_weight = float(self.weight_decay_func(self.guidance_weight, self.iteration_count))
        self.iteration_count += 1
        return stats

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {"iteration_count": self.iteration_count}

    def load_state_dict(self, state: dict) -> None:
        """Only the iteration count is stored; guidance_weight is replayed through the decay function and the blend
        weight follows from the formula."""
        self.iteration_count = int(state.get("iteration_count", 0))
        w = self.cfg.guidance_weight
        if self.weight_decay_func is not None:
            for i in range(self.iteration_count):
                w = float(self.weight_decay_func(w, i))
        self.guidance_weight = w
