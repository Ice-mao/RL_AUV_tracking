"""rsl_rl 5.5 PPO with the guide's ExpertGuidance hooks (step 3): rollout storage with expert-action buffers, the four
call sites (after act, after the env step, every mini-batch, end of the update), pure distillation (imitation + value
loss, std frozen) or residual RL (PPO + a decaying imitation loss), and the schedule state in checkpoints.

Select it from a runner cfg like any rsl_rl algorithm: ``algorithm.class_name = "utracker.distill.ppo:GuidedPPO"`` with
the extra kwargs ``pure_distillation`` and ``expert_guidance_cfg`` (an ExpertGuidanceCfg or its dict); the stock
OnPolicyRunner then works unchanged (save / load go through GuidedPPO.save / load).

Deviations from the guide (rsl_rl 5.5 API):
- rsl_rl 5.5 PPO has ``actor`` / ``critic`` models and builds its storage in ``construct_algorithm``; GuidedPPO
  overrides it to build GuidedRolloutStorage and to pass ``num_envs``.
- transitions have no ``action_mean``; act() stores the actor's ``output_mean`` (and ``output_std``) on the transition
  before calling after_act, and passes an adapter exposing ``get_actions_log_prob`` (rsl_rl: ``get_output_log_prob``).
- mini-batches are ``RolloutStorage.Batch`` objects; the generators add ``expert_actions`` / ``has_expert_mask`` to
  them, flat (N, A) for feedforward and env-aligned (T, B, A) like ``actions`` for recurrent policies.
- the recurrent generator pads trajectories keeping each observation's dtype, so uint8 image groups work (rsl_rl's
  ``split_and_pad_trajectories`` pads with float zeros).
- the guidance state is saved by the algorithm (``saved["expert_guidance"]``) rather than by the runner, so the stock
  OnPolicyRunner needs no subclass.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_class, resolve_obs_groups

from .config import ExpertGuidanceCfg
from .expert_guidance import ExpertGuidance


class GuidedTransition(RolloutStorage.Transition):
    def __init__(self) -> None:
        super().__init__()
        self.action_mean: torch.Tensor | None = None
        self.action_sigma: torch.Tensor | None = None
        self.expert_actions: torch.Tensor | None = None
        self.has_expert_mask: torch.Tensor | None = None
        self.teacher_exec: torch.Tensor | None = None  # action-chunk students: the teacher's commands at the executed steps
        self.teacher_valid: torch.Tensor | None = None


def split_and_pad_trajectories(tensor: TensorDict, dones: torch.Tensor) -> tuple[TensorDict, torch.Tensor]:
    """rsl_rl's split_and_pad_trajectories for a TensorDict, padding with zeros of each entry's own dtype."""
    dones = dones.clone()
    dones[-1] = 1
    flat_dones = dones.transpose(1, 0).reshape(-1, 1)
    done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero()[:, 0]))
    lengths = done_indices[1:] - done_indices[:-1]
    lengths_list = lengths.tolist()
    padded = {}
    for k, v in tensor.items():
        trajectories = torch.split(v.transpose(1, 0).flatten(0, 1), lengths_list)
        trajectories = (*trajectories, torch.zeros(v.shape[0], *v.shape[2:], dtype=v.dtype, device=v.device))
        padded[k] = torch.nn.utils.rnn.pad_sequence(trajectories)[:, :-1]
    padded = TensorDict(padded, batch_size=[tensor.batch_size[0], len(lengths_list)], device=tensor.device)
    masks = lengths > torch.arange(0, tensor.shape[0], device=tensor.device).unsqueeze(1)
    return padded, masks


class GuidedRolloutStorage(RolloutStorage):
    """RolloutStorage plus the teacher actions and the has-teacher mask of every transition."""

    def __init__(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape, device="cpu") -> None:
        super().__init__(training_type, num_envs, num_transitions_per_env, obs, actions_shape, device)
        if training_type == "rl":
            self.expert_actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=device)
            self.has_expert_mask = torch.zeros(num_transitions_per_env, num_envs, 1, dtype=torch.bool, device=device)

    def add_transition(self, transition) -> None:
        if self.training_type == "rl" and self.step < self.num_transitions_per_env and getattr(transition, "teacher_exec", None) is not None:
            if not hasattr(self, "teacher_exec"):
                T, B = self.num_transitions_per_env, self.num_envs
                self.teacher_exec = torch.zeros(T, B, transition.teacher_exec.shape[-1], device=self.device)
                self.teacher_valid = torch.zeros(T, B, transition.teacher_valid.shape[-1], dtype=torch.bool, device=self.device)
            self.teacher_exec[self.step].copy_(transition.teacher_exec)
            self.teacher_valid[self.step].copy_(transition.teacher_valid)
        if self.training_type == "rl" and self.step < self.num_transitions_per_env:
            if getattr(transition, "expert_actions", None) is not None:
                self.expert_actions[self.step].copy_(transition.expert_actions)
                self.has_expert_mask[self.step].copy_(transition.has_expert_mask.view(-1, 1))
            else:
                self.has_expert_mask[self.step].zero_()
        super().add_transition(transition)

    def build_chunk_labels(self, horizon: int, action_dim: int) -> None:
        """Action-chunk students: the H-step label chunks (and masks) from the teacher's executed-step commands."""
        from .flow import build_chunk_labels

        T, B = self.num_transitions_per_env, self.num_envs
        R = self.teacher_valid.shape[-1]
        self.expert_chunk, self.chunk_mask = build_chunk_labels(self.teacher_exec.view(T, B, R, action_dim), self.teacher_valid,
                                                                self.dones.view(T, B), horizon)

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
        """rsl_rl's flat generator, also yielding the expert actions and mask of each sample."""
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)
        observations = self.observations.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_distribution_params = tuple(p.flatten(0, 1) for p in self.distribution_params)
        expert_actions = self.expert_actions.flatten(0, 1)
        has_expert_mask = self.has_expert_mask.flatten(0, 1)
        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                batch_idx = indices[i * mini_batch_size:(i + 1) * mini_batch_size]
                batch = RolloutStorage.Batch(
                    observations=observations[batch_idx], actions=actions[batch_idx], values=values[batch_idx],
                    advantages=advantages[batch_idx], returns=returns[batch_idx],
                    old_actions_log_prob=old_actions_log_prob[batch_idx],
                    old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params))
                batch.expert_actions = expert_actions[batch_idx]
                batch.has_expert_mask = has_expert_mask[batch_idx]
                yield batch

    def recurrent_mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
        """rsl_rl's trajectory generator (dtype-preserving padding), also yielding the expert actions and mask
        env-aligned like ``actions`` (T, B, ...)."""
        keep = getattr(self, "env_subset", None)  # (GuidedPPO.train_subset: the envs whose rollouts are trained on)
        sel = (lambda x: x) if keep is None else (lambda x: x[:, keep])
        all_dones = sel(self.dones)
        padded_obs, traj_masks = split_and_pad_trajectories(sel(self.observations), all_dones)
        mini_batch_size = all_dones.shape[1] // num_mini_batches
        fields = {k: sel(getattr(self, k)) for k in ("actions", "values", "advantages", "returns", "actions_log_prob",
                                                     "expert_actions", "has_expert_mask")}
        dist_params = tuple(sel(p) for p in self.distribution_params)
        extra = {k: sel(getattr(self, k)) for k in ("expert_chunk", "chunk_mask") if getattr(self, k, None) is not None}
        saved_a, saved_c = (None if sv is None else [s_ if keep is None else s_[:, :, keep] for s_ in sv]
                            for sv in (self.saved_hidden_state_a, self.saved_hidden_state_c))
        for _ in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start, stop = i * mini_batch_size, (i + 1) * mini_batch_size
                dones = all_dones.squeeze(-1)
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True
                last_traj = first_traj + torch.sum(last_was_done[:, start:stop])
                last_was_done = last_was_done.permute(1, 0)
                hidden = []
                for saved in (saved_a, saved_c):
                    if saved is None:
                        hidden.append(None)
                        continue
                    h = [s.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj].transpose(1, 0).contiguous() for s in saved]
                    hidden.append(h[0] if len(h) == 1 else tuple(h))
                f = {k: v[:, start:stop] for k, v in fields.items()}
                batch = RolloutStorage.Batch(
                    observations=padded_obs[:, first_traj:last_traj], actions=f["actions"],
                    values=f["values"], advantages=f["advantages"],
                    returns=f["returns"], old_actions_log_prob=f["actions_log_prob"],
                    old_distribution_params=tuple(p[:, start:stop] for p in dist_params),
                    hidden_states=(hidden[0], hidden[1]), masks=traj_masks[:, first_traj:last_traj])
                batch.expert_actions = f["expert_actions"]
                batch.has_expert_mask = f["has_expert_mask"]
                for k, v in extra.items():
                    setattr(batch, k, v[:, start:stop])
                yield batch
                first_traj = last_traj


class _LogProb:
    """The guide's policy.get_actions_log_prob on an rsl_rl 5.5 model."""

    def __init__(self, actor: nn.Module) -> None:
        self.actor = actor

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.actor.get_output_log_prob(actions)


def _as_cfg(cfg) -> ExpertGuidanceCfg | None:
    if cfg is None or isinstance(cfg, ExpertGuidanceCfg):
        return cfg
    return ExpertGuidanceCfg(**dict(cfg))


class GuidedPPO(PPO):
    """PPO + ExpertGuidance (the guide's step 3)."""

    def __init__(self, actor, critic, storage, expert_guidance_cfg=None, pure_distillation: bool = False,
                 num_envs: int | None = None, **kwargs) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.transition = GuidedTransition()
        cfg = _as_cfg(expert_guidance_cfg)
        self.pure_distillation = pure_distillation
        self.guidance = ExpertGuidance(cfg, num_envs or storage.num_envs, self.device) if cfg is not None else None
        from .flow import FlowChunkDistribution

        dist = getattr(actor, "distribution", None)
        self.chunk = dist if isinstance(dist, FlowChunkDistribution) else None  # action-chunk student (flow matching)
        if pure_distillation and self.guidance is None:
            raise ValueError("pure_distillation needs an expert_guidance_cfg")

    # (1) rollout: after act, before the action goes to the env
    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        if self.chunk is not None:  # the chunk executor (flow.ChunkExecEnv) blends and queries the teacher per control step
            return actions
        sink = getattr(self, "own_action_sink", None)  # the env's set_own_actions: the student sees its own last action
        if sink is not None:
            sink(actions.detach())
        if self.guidance is None:
            return actions
        self.transition.action_mean = self.actor.output_mean.detach()
        self.transition.action_sigma = self.actor.output_std.detach()
        self.guidance.after_act(_LogProb(self.actor), obs, self.transition)
        return self.transition.actions  # the blended actions

    # (2) rollout: after the env step
    def process_env_step(self, obs, rewards, dones, extras) -> None:
        if self.chunk is not None and "teacher_exec" in extras:
            self.transition.teacher_exec = extras["teacher_exec"]
            self.transition.teacher_valid = extras["teacher_valid"]
        super().process_env_step(obs, rewards, dones, extras)
        if self.guidance is not None:
            self.guidance.reset(dones)

    def reduce_parameters(self) -> None:
        # rsl_rl packs only the gradients that exist; a parameter left out of one rank's graph (e.g. the encoder of a
        # modality masked for that rank's whole mini-batch) would misalign the buckets across ranks -> zero it in.
        for p in list(self.actor.parameters()) + list(self.critic.parameters()):
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        super().reduce_parameters()

    # (3) every mini-batch, (4) end of the update
    def update(self) -> dict[str, float]:
        mean_value_loss = mean_surrogate_loss = mean_entropy = mean_imitation = 0.0
        aux_sums: dict[str, float] = {}
        mean_rnd_loss = 0 if self.rnd else None
        mean_symmetry_loss = 0 if self.symmetry else None
        if self.chunk is not None:
            self.storage.build_chunk_labels(self.chunk.horizon, self.chunk.action_dim)
        frac = getattr(self, "train_subset", 1.0)
        if frac < 1.0 and hasattr(self.storage, "teacher_exec"):
            # diagnostic: train on a share of the envs' rollouts - the ones with the largest student-teacher command
            # gap (share subset_top of the subset) plus random ones
            st = self.storage
            gap = (st.actions[..., :st.teacher_exec.shape[-1]] - st.teacher_exec).pow(2).sum(-1).mean(0)
            k = max(int(st.num_envs * frac) // self.num_mini_batches, 1) * self.num_mini_batches
            order, n_top = gap.argsort(descending=True), int(k * getattr(self, "subset_top", 1.0))
            rest = order[n_top:]
            keep = torch.cat([order[:n_top], rest[torch.randperm(len(rest), device=rest.device)[:k - n_top]]])
            st.env_subset = keep[torch.randperm(k, device=keep.device)]
            aux_sums["subset_gap_ratio"] = (gap[keep].mean() / gap.mean().clamp_min(1e-9)).item() * self.num_learning_epochs * self.num_mini_batches
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            with torch.amp.autocast(device_type=torch.device(self.device).type, enabled=self.use_mixed_precision,
                                    dtype=torch.bfloat16):
                self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
                actions_log_prob = self.actor.get_output_log_prob(batch.actions)
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:original_batch_size]
                action_mean = self.actor.output_mean[:original_batch_size]
                action_std = self.actor.output_std[:original_batch_size]

                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl_mean = torch.mean(self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params))
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                            kl_mean /= self.gpu_world_size
                        if self.gpu_global_rank == 0:
                            if kl_mean > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
                surrogate = -torch.squeeze(batch.advantages) * ratio
                surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_loss = torch.max((values - batch.returns).pow(2), (value_clipped - batch.returns).pow(2)).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                if self.pure_distillation:
                    loss = self.value_loss_coef * value_loss
                else:
                    loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
                if self.chunk is not None:  # flow matching on the teacher's chunk along the executed trajectory
                    f_loss, f_stats = self.chunk.flow_loss(batch.expert_chunk, batch.chunk_mask)
                    loss = loss + self.guidance.guidance_weight * f_loss
                    mean_imitation += f_stats["flow_loss"]
                    for k, v_ in f_stats.items():  # label_valid_frac
                        if k != "flow_loss":
                            aux_sums[k] = aux_sums.get(k, 0.0) + v_
                elif self.guidance is not None:
                    g_loss, g_stats = self.guidance.loss(action_mean, batch.expert_actions, batch.has_expert_mask, action_std)
                    loss = loss + g_loss
                    mean_imitation += g_stats["loss"]
                # auxiliary supervision provided by the actor itself (e.g. the student's perception heads)
                if hasattr(self.actor, "aux_loss"):
                    a_loss, a_stats = self.actor.aux_loss()
                    loss = loss + a_loss
                    for k, v in a_stats.items():
                        aux_sums[k] = aux_sums.get(k, 0.0) + v

                rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None
                if self.symmetry:
                    symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                    if self.symmetry.use_mirror_loss:
                        loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        n = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {"value": mean_value_loss / n, "surrogate": mean_surrogate_loss / n, "entropy": mean_entropy / n}
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss / n
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss / n
        for k, v in aux_sums.items():
            loss_dict[k] = v / n
        if self.guidance is not None:
            loss_dict["imitation"] = mean_imitation / n
            for k, v in self.guidance.on_update_end().items():
                loss_dict[f"expert_guidance/{k}"] = v
        self.storage.clear()
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["expert_guidance"] = self.guidance.state_dict() if self.guidance is not None else None
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """A checkpoint without the field (e.g. a fresh student) starts the schedule at 0."""
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if self.guidance is not None and loaded_dict.get("expert_guidance") and (load_cfg is None or load_cfg.get("expert_guidance", True)):
            self.guidance.load_state_dict(loaded_dict["expert_guidance"])
        return load_iteration

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> GuidedPPO:
        """PPO.construct_algorithm with GuidedRolloutStorage and num_envs passed to the algorithm."""
        alg_class, alg_cfg = resolve_class(cfg["algorithm"])
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])
        default_sets = ["actor", "critic"]
        if "rnd_cfg" in alg_cfg and alg_cfg["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], default_sets)
        alg_cfg = resolve_rnd_config(alg_cfg, obs, cfg["obs_groups"], env)
        alg_cfg = resolve_symmetry_config(alg_cfg, env)
        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg).to(device)
        print(f"Actor Model: {actor}")
        if alg_cfg.pop("share_cnn_encoders", None):
            critic_cfg["cnns"] = actor.cnns
        critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_cfg).to(device)
        print(f"Critic Model: {critic}")
        storage = GuidedRolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)
        alg = alg_class(actor, critic, storage, device=device, num_envs=env.num_envs, **alg_cfg,
                        multi_gpu_cfg=cfg.get("multi_gpu"))
        alg.compile(cfg.get("torch_compile_mode"))
        return alg
