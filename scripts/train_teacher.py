"""Stage I: train the privileged-state teacher with PPO (rsl_rl) on the GPU-batched tracking env."""

from __future__ import annotations

import argparse
import os
import time

import torch
from rsl_rl.runners import OnPolicyRunner

from utracker.cfg import TrackingEnvCfg
from utracker.env import TrackingEnv


def train_cfg(args) -> dict:
    return {
        "num_steps_per_env": 32,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
        "algorithm": {
            "class_name": "PPO",
            "learning_rate": 3e-4,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "entropy_coef": 0.005,
            "schedule": "adaptive",
            "desired_kl": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "max_grad_norm": 1.0,
            "value_loss_coef": 1.0,
            "clip_param": 0.2,
            "use_clipped_value_loss": True,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.6},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "logger": "tensorboard",
        "run_name": args.run_name,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_name", default="teacher")
    p.add_argument("--log_root", default="logs/teacher")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    env = TrackingEnv(TrackingEnvCfg(num_envs=args.num_envs, device=args.device, seed=args.seed))
    log_dir = os.path.join(args.log_root, time.strftime("%Y%m%d_%H%M%S") + f"_{args.run_name}")
    runner = OnPolicyRunner(env, train_cfg(args), log_dir=log_dir, device=args.device)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
