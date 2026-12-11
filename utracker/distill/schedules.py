"""Imitation-weight schedules for GuidedPPO's RL fine-tuning (ExpertGuidanceCfg.weight_decay_func, called once per
iteration with the current weight): the student first keeps imitating the teacher, then the task reward takes over,
closing the imitation gap the teacher's privileged inputs leave (cf. ADVISOR, Distillation-PPO)."""


def exp_decay_0995(w: float, it: int) -> float:
    """x0.995 per iteration down to 0.05 (1 -> 0.05 in ~600 iterations)."""
    return max(w * 0.995, 0.05)


def exp_decay_0998(w: float, it: int) -> float:
    """x0.998 per iteration down to 0.05 (1 -> 0.05 in ~1500 iterations)."""
    return max(w * 0.998, 0.05)


def zero(w: float, it: int) -> float:
    """No imitation at all: pure PPO on the task reward from the student's own observations (the end-to-end RL baseline;
    train_student.py also starts the weight at 0)."""
    return 0.0
