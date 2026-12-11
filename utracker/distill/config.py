from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal


@dataclass
class ExpertGuidanceCfg:
    # the g-th path supervises the envs with env_group == g; None = that group has no teacher (plain RL)
    expert_policy_paths: list[str | None] = field(default_factory=list)
    # per-teacher observation remapping: {key the teacher was trained with: key in the current env}
    obs_key_overrides: list[dict[str, str] | None] | None = None
    # observation group holding the group id; not read with a single teacher
    env_group_obs_name: str = "env_group"

    guidance_weight: float = 1.0
    loss_fn: Literal["mse", "huber"] = "huber"
    error_type: Literal["normal", "std_weighted"] = "normal"
    # (weight, iteration) -> new weight, called once per iteration; None = constant. A "module:function" string is
    # accepted too (Isaac Lab's to_dict turns callables into such strings)
    weight_decay_func: Callable[[float, int], float] | str | None = None

    # DAgger: execute the teacher's actions for the first warmup iterations, then hand over to the student linearly
    # over decay iterations; None = no blending
    action_blend_warmup_iters: int | None = None
    action_blend_decay_iters: int = 0

    expert_action_clip: float | None = None  # element-wise clip of the teacher's output
    # columns of the teacher's output that the student's action space has, in the student's order (a holonomic teacher
    # [vx, vy, vz, wz] labelling a forward-only student [vx, vz, wz]: [0, 2, 3]); None = same action space
    expert_action_select: list[int] | None = None
    teacher_free_action_indices: list[int] | None = None  # columns that are neither imitated nor blended
    expert_action_indices: list[list[int] | None] | None = None  # teacher output columns -> student action columns
