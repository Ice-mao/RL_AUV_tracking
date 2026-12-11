"""Flow-matching action-chunk head as an rsl_rl Distribution, and the chunk executor for DAgger.

The student's MLP head maps the LSTM latent to a context c; FlowChunkDistribution holds a velocity network
v(x, tau, c) over a chunk of H future commands (H x action_dim, normalized [-1, 1] actions) and generates the chunk by
K Euler steps from Gaussian noise (rollouts: exploration) or from zero (deterministic: evaluation / deployment).
Training (rectified flow / conditional flow matching): x_tau = (1 - tau) x0 + tau x1 with x1 the teacher's chunk,
x0 ~ N(0, I); the network regresses x1 - x0, masked where the label chunk is not valid (episode end, rollout end).

ChunkExecEnv wraps the rsl_rl VecEnv: the student decides every `exec_steps` env (control) steps and outputs a chunk of
`horizon` control-step commands; the wrapper executes the first `exec_steps` of them, querying the frozen teacher at
every control step (DAgger labels, and the action blend while it is on). The teacher's executed-step actions of
consecutive decisions are concatenated into the H-step label chunks at update time (GuidedRolloutStorage).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules.distribution import Distribution


def time_embedding(tau: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(torch.arange(half, device=tau.device, dtype=tau.dtype) * (-math.log(1000.0) / max(half - 1, 1)))
    a = tau[..., None] * 1000.0 * f
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class FlowChunkDistribution(Distribution):
    """rsl_rl Distribution whose "MLP output" is the context of a flow-matching velocity network over an action chunk.

    output_dim = horizon * action_dim (the chunk, flattened time-major)."""

    def __init__(self, output_dim: int, action_dim: int = 3, context_dim: int = 128, hidden_dim: int = 256,
                 flow_steps: int = 4, noise_scale: float = 1.0, clip: float = 1.5, step_decay: float = 0.0) -> None:
        super().__init__(output_dim)
        assert output_dim % action_dim == 0, (output_dim, action_dim)
        self.action_dim, self.horizon = action_dim, output_dim // action_dim
        self.context_dim, self.flow_steps, self.noise_scale, self.clip = context_dim, flow_steps, noise_scale, clip
        self.step_decay = step_decay
        self.net = nn.Sequential(nn.Linear(output_dim + 32 + context_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, output_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._c: torch.Tensor | None = None
        self._mean: torch.Tensor | None = None
        self._last: torch.Tensor | None = None

    # -- the flow
    def velocity(self, x: torch.Tensor, tau: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, time_embedding(tau), c], -1))

    def loss_weights(self, m: torch.Tensor) -> torch.Tensor:
        """Per-coordinate loss weights from the mask (N, H): uniform, or exp(-k / step_decay) over the chunk's steps k
        (more of the loss on the executed first steps; per-coordinate weights leave the regression's minimizer as is)."""
        if self.step_decay > 0:
            m = m * torch.exp(-torch.arange(self.horizon, device=m.device, dtype=m.dtype) / self.step_decay)
        return m.repeat_interleave(self.action_dim, -1)

    def generate(self, c: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        x, K = x0, self.flow_steps
        for k in range(K):
            tau = torch.full(x.shape[:-1], k / K, device=x.device, dtype=x.dtype)
            x = x + self.velocity(x, tau, c) / K
        return x.clamp(-self.clip, self.clip)

    def flow_loss(self, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """target (..., H * A) teacher chunks, mask (..., H) valid steps; uses the context of the last update()."""
        c = self._c.reshape(-1, self.context_dim)  # recurrent updates: (T, B, C)
        x1 = target.reshape(-1, self.output_dim).to(c.dtype)
        m = mask.reshape(-1, self.horizon).to(c.dtype)
        rows = m[:, 0] > 0  # a label for at least the first (executed) step
        if not rows.any():
            return c.sum() * 0.0, {"flow_loss": 0.0}
        c, x1, m = c[rows], x1[rows], m[rows]
        k = int(getattr(self, "n_samples", 1))
        if k > 1:  # several (noise, flow time) draws per state: the head is cheap next to the encoders, the loss less noisy
            c, x1, m = c.repeat_interleave(k, 0), x1.repeat_interleave(k, 0), m.repeat_interleave(k, 0)
        x1 = x1 * m.repeat_interleave(self.action_dim, -1)  # invalid steps: zeros (masked out of the loss)
        x0 = torch.randn_like(x1) * self.noise_scale
        tau = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        if getattr(self, "tau_stratified", False):  # one draw per equal slice of [0, 1), shuffled over the rows
            n_ = x1.shape[0]
            tau = ((torch.randperm(n_, device=x1.device).to(x1.dtype) + tau) / n_)
        xt = (1 - tau[:, None]) * x0 + tau[:, None] * x1
        v = self.velocity(xt, tau, c)
        w = self.loss_weights(m)
        stats = {"label_valid_frac": m.mean().item()}
        loss = ((v - (x1 - x0)).pow(2) * w).sum() / w.sum().clamp_min(1.0)
        stats["flow_loss"] = loss.item()
        return loss, stats

    # -- rsl_rl Distribution interface (pure distillation: log-probs / entropy / KL are unused placeholders)
    @property
    def input_dim(self) -> int:
        return self.context_dim

    def update(self, mlp_output: torch.Tensor) -> None:
        self._c, self._mean = mlp_output, None

    def sample(self) -> torch.Tensor:
        x0 = torch.randn(*self._c.shape[:-1], self.output_dim, device=self._c.device, dtype=self._c.dtype) * self.noise_scale
        self._last = self.generate(self._c, x0)
        return self._last

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        self._c = mlp_output
        x0 = torch.zeros(*mlp_output.shape[:-1], self.output_dim, device=mlp_output.device, dtype=mlp_output.dtype)
        self._mean = self.generate(mlp_output, x0)
        return self._mean

    @property
    def mean(self) -> torch.Tensor:
        if self._mean is None:
            with torch.no_grad():
                self.deterministic_output(self._c)
        return self._mean

    @property
    def std(self) -> torch.Tensor:
        return torch.full_like(self.mean, self.noise_scale)

    @property
    def entropy(self) -> torch.Tensor:
        return torch.zeros(self._c.shape[:-1], device=self._c.device)

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        return (self.mean, self.std)

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(outputs.shape[:-1], device=outputs.device)

    def kl_divergence(self, old_params, new_params) -> torch.Tensor:
        return torch.zeros(old_params[0].shape[:-1], device=old_params[0].device)

    def as_deterministic_output_module(self) -> nn.Module:
        return _FlowDeterministic(self)


class _FlowDeterministic(nn.Module):
    """Export: context -> chunk from zero noise."""

    def __init__(self, d: FlowChunkDistribution) -> None:
        super().__init__()
        self.net, self.K, self.out, self.clip = d.net, d.flow_steps, d.output_dim, d.clip

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        x = torch.zeros(c.shape[0], self.out, device=c.device, dtype=c.dtype)
        for k in range(self.K):
            tau = torch.full((c.shape[0],), k / self.K, device=c.device, dtype=c.dtype)
            x = x + self.net(torch.cat([x, time_embedding(tau), c], -1)) / self.K
        return x.clamp(-self.clip, self.clip)


def cosine_alpha_bar(train_steps: int) -> torch.Tensor:
    """Cumulative signal fractions of the squared-cosine schedule (diffusion policy's squaredcos_cap_v2), (T,)."""
    f = lambda t: math.cos((t / train_steps + 0.008) / 1.008 * math.pi / 2) ** 2  # noqa: E731
    betas = torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(train_steps)], dtype=torch.float64)
    return torch.cumprod(1 - betas, 0).float()


def ddim_timesteps(train_steps: int, infer_steps: int) -> list[int]:
    """The DDIM schedule as diffusers spaces it ("leading"): [T - T/S, ..., T/S, 0]."""
    r = train_steps // infer_steps
    return [k * r for k in reversed(range(infer_steps))]


class DiffusionChunkDistribution(FlowChunkDistribution):
    """The same head as a denoising diffusion model (chapter 3's diffusion policy): the network predicts the noise of
    x_k = sqrt(abar_k) x0 + sqrt(1 - abar_k) eps over train_steps steps; generation runs infer_steps deterministic DDIM
    updates, clipping the predicted clean chunk to [-clip, clip] (the labels are the teacher's clipped commands)."""

    def __init__(self, output_dim: int, action_dim: int = 3, context_dim: int = 128, hidden_dim: int = 256,
                 infer_steps: int = 20, train_steps: int = 100, noise_scale: float = 1.0, clip: float = 1.0,
                 step_decay: float = 0.0) -> None:
        super().__init__(output_dim, action_dim, context_dim, hidden_dim, infer_steps, noise_scale, clip, step_decay)
        self.train_steps = train_steps
        self.register_buffer("alpha_bar", cosine_alpha_bar(train_steps), persistent=False)
        self.timesteps = ddim_timesteps(train_steps, infer_steps)

    def eps(self, x: torch.Tensor, k: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, time_embedding(k.to(x.dtype) / self.train_steps), c], -1))

    def generate(self, c: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        return ddim_generate(self.net, self.alpha_bar.to(c.device), self.timesteps, self.train_steps, self.clip, c, x0)

    def flow_loss(self, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """The noise-prediction loss under the flow head's name and masking (see FlowChunkDistribution.flow_loss)."""
        c = self._c.reshape(-1, self.context_dim)
        x1 = target.reshape(-1, self.output_dim).to(c.dtype)
        m = mask.reshape(-1, self.horizon).to(c.dtype)
        rows = m[:, 0] > 0
        if not rows.any():
            return c.sum() * 0.0, {"flow_loss": 0.0}
        c, x1, m = c[rows], x1[rows], m[rows]
        x1 = x1 * m.repeat_interleave(self.action_dim, -1)
        eps = torch.randn_like(x1) * self.noise_scale
        k = torch.randint(0, self.train_steps, (x1.shape[0],), device=x1.device)
        ab = self.alpha_bar.to(x1.device)[k][:, None].to(x1.dtype)
        xk = ab.sqrt() * x1 + (1 - ab).sqrt() * eps
        w = self.loss_weights(m)
        loss = ((self.eps(xk, k, c) - eps).pow(2) * w).sum() / w.sum().clamp_min(1.0)
        return loss, {"flow_loss": loss.item(), "label_valid_frac": m.mean().item()}

    def as_deterministic_output_module(self) -> nn.Module:
        return _DiffusionDeterministic(self)


def ddim_generate(net: nn.Module, alpha_bar: torch.Tensor, timesteps: list[int], train_steps: int, clip: float,
                  c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # (the updates in float32: the first ones divide by sqrt(abar) ~ 0.02, which would amplify bf16 rounding)
    dt, x, c = x.dtype, x.float(), c.float()
    for i, k in enumerate(timesteps):
        kk = torch.full(x.shape[:-1], k, device=x.device, dtype=x.dtype)
        e = net(torch.cat([x, time_embedding(kk / train_steps), c], -1)).float()
        ab = alpha_bar[k].float()
        ab_prev = alpha_bar[timesteps[i + 1]].float() if i + 1 < len(timesteps) else torch.ones((), device=x.device)
        x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-clip, clip)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e
    return x.clamp(-clip, clip).to(dt)


class _DiffusionDeterministic(nn.Module):
    """Export: context -> chunk by DDIM from zero noise."""

    def __init__(self, d: DiffusionChunkDistribution) -> None:
        super().__init__()
        self.net, self.out, self.clip, self.train_steps, self.timesteps = d.net, d.output_dim, d.clip, d.train_steps, d.timesteps
        self.register_buffer("alpha_bar", d.alpha_bar.clone())

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        x = torch.zeros(c.shape[0], self.out, device=c.device, dtype=c.dtype)
        return ddim_generate(self.net, self.alpha_bar, self.timesteps, self.train_steps, self.clip, c, x)


def build_chunk_labels(teacher_exec: torch.Tensor, valid: torch.Tensor, dones: torch.Tensor, horizon: int):
    """teacher_exec (T, B, R, A) the teacher's commands at the executed control steps of each decision, valid (T, B, R),
    dones (T, B) episode ended during decision t. Returns labels (T, B, H * A) and mask (T, B, H): the teacher's
    commands along the executed trajectory from decision t on, cut at the episode end and the rollout end."""
    T, B, R, A = teacher_exec.shape
    n = -(-horizon // R)
    lab = torch.zeros(T, B, n * R, A, device=teacher_exec.device, dtype=teacher_exec.dtype)
    msk = torch.zeros(T, B, n * R, dtype=torch.bool, device=teacher_exec.device)
    alive = torch.ones(T, B, dtype=torch.bool, device=teacher_exec.device)  # still the episode of decision t
    d = dones.reshape(T, B).bool()
    for j in range(n):
        src = torch.arange(T, device=teacher_exec.device) + j
        ok = src < T
        s = src.clamp(max=T - 1)
        lab[:, :, j * R:(j + 1) * R] = teacher_exec[s]
        msk[:, :, j * R:(j + 1) * R] = valid[s].bool() & (alive & ok[:, None])[..., None]
        alive = alive & ok[:, None] & ~d[s]  # an episode end during decision t + j cuts the later decisions
    return lab[:, :, :horizon].reshape(T, B, horizon * A), msk[:, :, :horizon]


class ChunkExecEnv:
    """rsl_rl VecEnv wrapper: one step = `exec_steps` control steps of the wrapped env, driven by the first commands
    of the student's chunk, blended with the teacher's command of each control step while the DAgger blend is on.
    extras["teacher_exec"] (E, R * A) / ["teacher_valid"] (E, R) carry the teacher's commands for the labels."""

    def __init__(self, env, horizon: int, exec_steps: int, action_dim: int) -> None:
        self.env, self.H, self.R, self.A = env, horizon, exec_steps, action_dim
        self.guidance = None  # set by the training script (ExpertGuidance: teacher + blend schedule)
        self.num_envs, self.device = env.num_envs, env.device
        self.num_actions = horizon * action_dim
        self._obs = None
        self.label_mse = 0.0
        self.own_actions = True  # the student's proprio carries its own command (False: the executed, blended one)

    def __getattr__(self, name):
        return getattr(self.env, name)

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):  # (the runner's init_at_random_ep_len)
        self.env.episode_length_buf = value

    def get_observations(self) -> TensorDict:
        self._obs = self.env.get_observations()
        return self._obs

    def reset(self):
        out = self.env.reset()
        self._obs = out[0] if isinstance(out, tuple) else out
        return out

    @torch.no_grad()
    def step(self, chunk: torch.Tensor):
        E, R, A = self.num_envs, self.R, self.A
        chunk = chunk.reshape(E, self.H, A)
        obs = self._obs if self._obs is not None else self.env.get_observations()
        g = self.guidance
        w = g.blend_weight(g.iteration_count) if g is not None else 0.0
        own_sink = getattr(self.env.unwrapped, "set_own_actions", None) if self.own_actions else None
        rew = torch.zeros(E, device=self.device)
        done = torch.zeros(E, dtype=torch.bool, device=self.device)
        t_out = torch.zeros(E, dtype=torch.bool, device=self.device)
        t_exec = torch.zeros(E, R, A, device=self.device)
        t_valid = torch.zeros(E, R, dtype=torch.bool, device=self.device)
        extras, logs = {}, {}
        se = 0.0
        for k in range(R):
            a_s = chunk[:, k]
            a_t = g.teacher_actions(obs).to(self.device) if g is not None else a_s
            t_exec[:, k], t_valid[:, k] = a_t, ~done
            se += (a_s - a_t).pow(2)[~done].sum().item() if (~done).any() else 0.0
            a = w * a_t + (1.0 - w) * a_s
            a = torch.where(done[:, None], a_t, a)  # this decision's episode already ended: the stale chunk is not used
            if own_sink is not None:
                own_sink(a_s)
            obs, r, d, ex = self.env.step(a)
            rew += r.reshape(-1)
            d = d.reshape(-1).bool()
            if "time_outs" in ex:
                t_out |= ex["time_outs"].reshape(-1).bool() & ~done
            done |= d
            for key in ("log", "episode"):
                if key in ex and ex[key]:
                    logs.setdefault(key, {}).update(ex[key])
            extras = ex
        self.label_mse = se / max(1, E * R * A)
        self._obs = obs
        extras = dict(extras)
        extras.update(logs)
        extras["time_outs"] = t_out
        extras["teacher_exec"] = t_exec.reshape(E, R * A)
        extras["teacher_valid"] = t_valid
        return obs, rew, done.float(), extras
