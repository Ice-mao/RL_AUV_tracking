"""Sensor timing for the student's inputs: update rate, latency and dropped frames, per environment and episode.

A stream holds its last sample between sensor updates (rate below the 10 Hz policy rate: the same frame twice), drops
an update now and then, and delivers what it holds ``lag`` policy steps late. The latency follows the SRU navigation
task (isaaclab.utils.DelayBuffer used per observation term): an integer lag ~ U{lo..hi} drawn per episode, and the
history refilled with the first sample after a reset, so a new episode never shows the previous one's data.
"""

from __future__ import annotations

import torch


class SensorStream:
    def __init__(self, num_envs: int, shape: tuple, dtype: torch.dtype, device, dt: float, rate: tuple | None = None,
                 delay: tuple = (0, 0), drop_p: float = 0.0, generator: torch.Generator | None = None,
                 extra: tuple | None = None):
        """``extra`` = (shape, dtype) of a companion tensor that follows the same timing (e.g. labels of the frame)."""
        self.E, self.dt, self.rate_range, self.delay, self.drop_p, self.gen = num_envs, dt, rate, delay, drop_p, generator
        self.device = device
        self.ring = torch.zeros(delay[1] + 1, num_envs, *shape, dtype=dtype, device=device)
        self.hold = torch.zeros(num_envs, *shape, dtype=dtype, device=device)
        self.ring_x = self.hold_x = None
        if extra is not None:
            self.ring_x = torch.zeros(delay[1] + 1, num_envs, *extra[0], dtype=extra[1], device=device)
            self.hold_x = torch.zeros(num_envs, *extra[0], dtype=extra[1], device=device)
        self.head = 0
        self.lag = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.rate = torch.zeros(num_envs, device=device)  # [Hz]
        self.phase = torch.zeros(num_envs, device=device)
        self.fill = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._ar = torch.arange(num_envs, device=device)
        self.reset(self._ar)

    def reset(self, ids: torch.Tensor):
        n = len(ids)
        if n == 0:
            return
        u = lambda: torch.rand(n, device=self.device, generator=self.gen)  # noqa: E731
        self.lag[ids] = torch.randint(self.delay[0], self.delay[1] + 1, (n,), device=self.device, generator=self.gen)
        if self.rate_range is not None:
            self.rate[ids] = self.rate_range[0] + (self.rate_range[1] - self.rate_range[0]) * u()
            self.phase[ids] = u()
        self.fill[ids] = True

    def __call__(self, x: torch.Tensor, x_extra: torch.Tensor | None = None):
        """Push this step's sample (E, *shape) and return what the policy receives; call once per policy step. With a
        companion tensor, returns (sample, companion) delivered with the same holds / drops / latency."""
        fresh = torch.ones(self.E, dtype=torch.bool, device=self.device)
        if self.rate_range is not None:
            self.phase = self.phase + self.rate * self.dt
            fresh = self.phase >= 1.0
            self.phase = torch.where(fresh, self.phase.frac(), self.phase)
        if self.drop_p > 0:
            fresh = fresh & (torch.rand(self.E, device=self.device, generator=self.gen) >= self.drop_p)
        fresh = fresh | self.fill
        self.hold = torch.where(fresh.view(-1, *[1] * (x.dim() - 1)), x, self.hold)
        self.head = (self.head + 1) % self.ring.shape[0]
        self.ring[self.head] = self.hold
        if x_extra is not None:
            self.hold_x = torch.where(fresh.view(-1, *[1] * (x_extra.dim() - 1)), x_extra, self.hold_x)
            self.ring_x[self.head] = self.hold_x
        if self.fill.any():
            self.ring[:, self.fill] = self.hold[self.fill]
            if x_extra is not None:
                self.ring_x[:, self.fill] = self.hold_x[self.fill]
            self.fill[:] = False
        idx = (self.head - self.lag) % self.ring.shape[0]
        out = self.ring[idx, self._ar]
        return out if x_extra is None else (out, self.ring_x[idx, self._ar])
