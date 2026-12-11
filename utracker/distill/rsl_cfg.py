"""Isaac Lab runner config for GuidedPPO: an RslRlPpoAlgorithmCfg whose class_name points at GuidedPPO, plus the
guidance fields. The stock OnPolicyRunner (agent_cfg.class_name = "OnPolicyRunner") resolves and constructs it."""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from .config import ExpertGuidanceCfg


@configclass
class RslRlGuidedPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "utracker.distill.ppo:GuidedPPO"
    pure_distillation: bool = False
    """Imitation + value loss only (the guide's stage B); False = residual RL (PPO + imitation, stage C)."""
    expert_guidance_cfg: ExpertGuidanceCfg | None = None
