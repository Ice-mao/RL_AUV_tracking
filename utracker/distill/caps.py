"""PPO with CAPS smoothness regularization of the actor's mean action (Mysore et al., "Regularizing Action Policies for
Smooth Control with Reinforcement Learning", ICRA 2021).

The env's action-rate reward acts on the sampled actions, i.e. mostly on the exploration noise, and reaches the jitter of
the deterministic mean (what a student is distilled from) only through credit assignment. CAPS adds two terms to every
PPO mini-batch loss, on the mean directly:

    temporal  lambda_T * E || mu(o_t) - mu(o_{t+1}) ||      (consecutive steps of the same episode, from the rollout)
    spatial   lambda_S * E || mu(o) - mu(o + eps) ||       (eps ~ N(0, sigma^2) in the normalized observation space)

and, optionally, a frequency-selective variant that leaves the slow manoeuvring alone:

    high-pass lambda_H * E || mu(o_t) - mean_{|j| <= k} mu(o_{t+j}) ||  (windows inside one episode)

(the residual from a centred (2k + 1)-step moving average: k = 5 at 50 Hz is ~2 Hz at -3 dB; the first-difference term
weighs a band by f^2 and so also damps the 0.1-1 Hz manoeuvring the task needs), with mu clipped to the env's [-1, 1]
action range. The terms ride rsl_rl's symmetry-loss hook (a mirror loss added to
each mini-batch's loss), so the PPO update itself is unchanged; the logged loss is renamed "caps".
"""

from __future__ import annotations

import torch

from rsl_rl.algorithms import PPO


class _CapsLoss:
    """Stands in for rsl_rl's Symmetry: no augmentation, compute_loss = the CAPS terms."""

    use_data_augmentation = False
    use_mirror_loss = True
    mirror_loss_coeff = 1.0

    def __init__(self, alg: "CapsPPO", temporal: float, spatial: float, sigma: float, pairs: int, highpass: float = 0.0,
                 window: int = 5) -> None:
        self.alg, self.temporal, self.spatial, self.sigma, self.pairs = alg, temporal, spatial, sigma, pairs
        self.highpass, self.window = highpass, window

    def augment_batch(self, batch, original_batch_size: int) -> None:
        pass

    def _mean(self, actor, latent: torch.Tensor) -> torch.Tensor:
        return actor.distribution.deterministic_output(actor.mlp(latent)).clamp(-1.0, 1.0)

    def compute_loss(self, actor, batch, original_batch_size: int) -> torch.Tensor:
        st = self.alg.storage
        T, B = st.dones.shape[:2]
        dev = st.dones.device
        t = torch.randint(0, T - 1, (self.pairs,), device=dev)
        b = torch.randint(0, B, (self.pairs,), device=dev)
        same = (st.dones[t, b, 0] == 0).float()  # o_{t+1} is still the episode of o_t
        z0 = actor.get_latent(st.observations[t, b])
        mu0 = self._mean(actor, z0)
        loss = mu0.sum() * 0.0
        if self.temporal > 0:
            mu1 = self._mean(actor, actor.get_latent(st.observations[t + 1, b]))
            d = (mu0 - mu1).norm(dim=-1)
            loss = loss + self.temporal * (d * same).sum() / same.sum().clamp_min(1.0)
        if self.spatial > 0:
            mu_n = self._mean(actor, z0 + self.sigma * torch.randn_like(z0))
            loss = loss + self.spatial * (mu0 - mu_n).norm(dim=-1).mean()
        if self.highpass > 0:
            k, n = self.window, max(self.pairs // 4, 256)
            tc = torch.randint(k, T - k, (n,), device=dev)
            bc = torch.randint(0, B, (n,), device=dev)
            tt = tc[None] + torch.arange(-k, k + 1, device=dev)[:, None]  # (2k + 1, n)
            ok = (st.dones[tt[:-1], bc[None], 0] == 0).all(0).float()  # no episode end inside the window
            mu = self._mean(actor, actor.get_latent(st.observations[tt.reshape(-1), bc.repeat(2 * k + 1)]))
            mu = mu.view(2 * k + 1, n, -1)
            res = (mu[k] - mu.mean(0)).norm(dim=-1)
            loss = loss + self.highpass * (res * ok).sum() / ok.sum().clamp_min(1.0)
        return loss


class CapsPPO(PPO):
    def __init__(self, *args, caps_temporal: float = 0.0, caps_spatial: float = 0.0, caps_sigma: float = 0.05,
                 caps_pairs: int = 8192, caps_highpass: float = 0.0, caps_window: int = 5, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if caps_temporal > 0 or caps_spatial > 0 or caps_highpass > 0:
            assert self.symmetry is None, "CAPS uses the symmetry-loss hook"
            assert not self.actor.is_recurrent, "CAPS pairs consecutive steps of a feed-forward actor"
            self.symmetry = _CapsLoss(self, caps_temporal, caps_spatial, caps_sigma, caps_pairs, caps_highpass, caps_window)

    def update(self) -> dict[str, float]:
        out = super().update()
        if isinstance(self.symmetry, _CapsLoss) and "symmetry" in out:
            out["caps"] = out.pop("symmetry")
        return out
