"""Export a track3d teacher checkpoint (rsl_rl model_*.pt) as a self-describing TorchScript policy for ExpertGuidance
(utracker.distill.export) and run the guide's consistency check: on observations drawn around the normalizer's
statistics, the JIT output must equal the rsl_rl actor's deterministic output. No simulator needed.

    python scripts/export_teacher.py --checkpoint model_1500.pt --out $UTD_DATA_ROOT/teachers/v7_1500.pt
"""

from __future__ import annotations

import argparse

import torch
from tensordict import TensorDict

from isaaclab.utils import to_dict
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version
from rsl_rl.utils import resolve_class

from utracker.distill.export import export_teacher, teacher_from_model
from utracker.tasks.agents import Track3DTeacherPPOCfg

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--obs_dim", type=int, default=None, help="actor observation group 'policy' (default: from the checkpoint)")
parser.add_argument("--critic_dim", type=int, default=None)
parser.add_argument("--num_actions", type=int, default=None, help="default: from the checkpoint (4, or 3 for --forward_only)")
parser.add_argument("--samples", type=int, default=4096)
args = parser.parse_args()


def main():
    agent = handle_deprecated_rsl_rl_cfg(Track3DTeacherPPOCfg(), check_rsl_rl_version())
    cfg = to_dict(agent)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    args.obs_dim = args.obs_dim or ckpt["actor_state_dict"]["mlp.0.weight"].shape[1]  # 74 (v7), 87 (v8), 380 (v9)
    args.critic_dim = args.critic_dim or ckpt["critic_state_dict"]["mlp.0.weight"].shape[1]
    if args.num_actions is None:  # the output layer: the highest-numbered mlp layer
        last = max(int(k.split(".")[1]) for k in ckpt["actor_state_dict"] if k.startswith("mlp.") and k.endswith(".weight"))
        args.num_actions = ckpt["actor_state_dict"][f"mlp.{last}.weight"].shape[0]
    obs = TensorDict({"policy": torch.zeros(1, args.obs_dim), "critic": torch.zeros(1, args.critic_dim)}, batch_size=[1])
    actor_cls, actor_kw = resolve_class(cfg["actor"])
    actor = actor_cls(obs, cfg["obs_groups"], "actor", args.num_actions, **actor_kw)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    actor.eval()
    export_teacher(teacher_from_model(actor), args.out)

    jit = torch.jit.load(args.out, map_location="cpu")
    g = torch.Generator().manual_seed(0)
    norm = actor.obs_normalizer
    x = norm._mean + norm._std * torch.randn(args.samples, args.obs_dim, generator=g)  # normalized ~ N(0, 1)
    with torch.no_grad():
        ref = actor(TensorDict({"policy": x}, batch_size=[args.samples]))
        out = jit({k: x for k in jit.actor_obs_keys})
    err = float((ref - out).abs().max())
    print(f"[export] {args.checkpoint} (iter {ckpt.get('iter')}) -> {args.out}: keys {list(jit.actor_obs_keys)}, "
          f"recurrent {jit.is_recurrent}, max |jit - actor| = {err:.2e} over {args.samples} samples, "
          f"action range [{float(ref.min()):.2f}, {float(ref.max()):.2f}]", flush=True)
    assert torch.allclose(ref, out, atol=1e-5), err


main()
