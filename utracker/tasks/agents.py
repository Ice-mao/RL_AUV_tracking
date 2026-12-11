"""rsl_rl runner configs for the 3D tracking teacher (asymmetric actor-critic: the critic also sees privileged state).

Gaussian actor, actions clipped to [-1, 1] inside the env only: the runner passes the raw samples (clip_actions=None) so
that the env's action regularization (action_rate, action_mag) acts on them. formal_v3 clipped in the wrapper and
regularized the clipped actions: the mean of saturated channels drifted far outside the bounds (vy |mu| ~ 9) at no cost
and the entropy bonus grew their std without limit (vy 0.56 -> 3.9). BetaDistributionCfg is kept for comparison.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from utracker import paths


@configclass
class BetaDistributionCfg(RslRlMLPModelCfg.DistributionCfg):
    class_name: str = "BetaDistribution"
    action_range: tuple = (-1.0, 1.0)


@configclass
class FlowChunkDistributionCfg(RslRlMLPModelCfg.DistributionCfg):
    """Flow-matching action-chunk head (utracker.distill.flow); the actor's output_dim = horizon x action_dim."""
    class_name: str = "utracker.distill.flow:FlowChunkDistribution"
    action_dim: int = 3
    context_dim: int = 128
    hidden_dim: int = 256
    flow_steps: int = 4
    noise_scale: float = 1.0
    clip: float = 1.5
    step_decay: float = 0.0  # > 0: loss weights exp(-k / step_decay) over the chunk's steps k


@configclass
class DiffusionChunkDistributionCfg(RslRlMLPModelCfg.DistributionCfg):
    """The same chunk head as a DDIM diffusion model (chapter 3's diffusion policy: 100 training / 20 inference steps)."""
    class_name: str = "utracker.distill.flow:DiffusionChunkDistribution"
    action_dim: int = 3
    context_dim: int = 128
    hidden_dim: int = 256
    infer_steps: int = 20
    train_steps: int = 100
    noise_scale: float = 1.0
    step_decay: float = 0.0
    clip: float = 1.0


@configclass
class RslRlCapsPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO + CAPS smoothness regularization of the actor mean (utracker.distill.caps)."""
    class_name: str = "utracker.distill.caps:CapsPPO"
    caps_temporal: float = 0.0
    caps_spatial: float = 0.0
    caps_sigma: float = 0.05
    caps_pairs: int = 8192
    caps_highpass: float = 0.0
    caps_window: int = 5


@configclass
class Track3DTeacherPPOCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32  # 3.2 s of 10 Hz control per rollout
    max_iterations = 3000
    save_interval = 100
    experiment_name = "track3d_teacher"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    clip_actions = None  # the env clips; it must see the raw actions to regularize them
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.004,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


# ---------------------------------------------------------------------------------------------- student (stage B)
from utracker.distill.config import ExpertGuidanceCfg  # noqa: E402
from utracker.distill.rsl_cfg import RslRlGuidedPpoAlgorithmCfg  # noqa: E402


@configclass
class StudentModelCfg(RslRlMLPModelCfg):
    """utracker.distill.student_model.StudentModel: sonar / RGB encoders, gated fusion, GRU, aux head."""

    class_name: str = "utracker.distill.student_model:StudentModel"
    hidden_dims: list = [256, 128]
    activation: str = "elu"
    obs_normalization: bool = True
    distribution_cfg: RslRlMLPModelCfg.DistributionCfg = RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3)
    sonar_group: str | None = "sonar"
    rgb_group: str | None = "rgb"
    aux_group: str | None = "aux"
    enc_dim: int = 256
    proprio_dim: int = 64
    rnn_hidden_dim: int = 256
    modality_dropout: float = 0.05
    aux_weight: float = 0.2
    aux_vel_group: str | None = None  # "aux_vel": also predict the target's relative velocity
    aux_extra_groups: list | None = None  # e.g. ["aux_vel", "aux_self"]
    rnn_type: str = "gru"
    rnn_num_layers: int = 1
    # "gate": global features + scalar gate; "attn": token cross-attention with geometric position encodings
    fusion: str = "gate"
    attn_dim: int = 128
    attn_queries: int = 8
    attn_layers: int = 2
    attn_heads: int = 4
    attn_target_group: str | None = "attn_target"
    attn_weight: float = 0.0  # > 0: query 0's attention is pulled onto the target's tokens while it is visible
    tok_weight: float = 0.0  # > 0: sim token supervision (target footprint, scene labels) of the attention fusion
    sonar_hfov: float = 130.0  # sensor geometry for the position encodings (set from the env's sensors)
    sonar_range: tuple = (0.2, 6.0)
    cam_hfov: float = 94.0
    attn_encoder: str = "small"  # "small" | "resnet18" (token encoders of the attention fusion)
    # real-data co-training during distillation (attention fusion): convert_rgbs50.py / convert_uatd.py output dirs
    real_rgbs50: str | None = None
    real_uatd: str | None = None
    real_weight: float = 0.0
    real_batch: int = 64


@configclass
class Track3DStudentDAggerCfg(RslRlOnPolicyRunnerCfg):
    """Pure distillation with DAgger blending (the user's guide, stage B): the teacher JIT drives during the warmup,
    then control hands over to the student linearly; imitation (Huber on the action mean) + value + aux losses."""

    num_steps_per_env = 32
    max_iterations = 1500
    save_interval = 50
    experiment_name = "track3d_student"
    obs_groups = {"actor": ["sonar", "rgb", "proprio"], "critic": ["critic"]}
    clip_actions = None
    actor = StudentModelCfg()
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlGuidedPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=None,
        max_grad_norm=1.0,
        pure_distillation=True,
        expert_guidance_cfg=ExpertGuidanceCfg(
            expert_policy_paths=[paths.data("teachers", "v7_1300.pt")],
            loss_fn="huber",
            action_blend_warmup_iters=200,  # ~3.3M env-steps with 512 envs x 32 steps per iteration
            action_blend_decay_iters=800,
            expert_action_clip=1.0,  # the env executes clipped actions
        ),
    )
