"""Warm-start a teacher with extra actor inputs from an older checkpoint: the new observation dims are appended to the
actor observation (and so sit right after it in the critic's), so the old weights keep their meaning and the new input
columns start at zero. The normalizers get mean 0 / var 1 for the new dims and a reduced sample count so that they
adapt quickly; the optimizer state is dropped (load with --resume_weights_only).

    python scripts/expand_teacher_ckpt.py --src model_2200.pt --dst v8_init.pt --old_actor 74 --extra 13
"""

from __future__ import annotations

import argparse

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--old_actor", type=int, default=74)
ap.add_argument("--extra", type=int, default=13)
ap.add_argument("--count", type=float, default=1e6, help="normalizer sample count after the expansion")
args = ap.parse_args()

sd = torch.load(args.src, map_location="cpu", weights_only=False)
A, X = args.old_actor, args.extra


def expand(model_sd: dict, at: int) -> dict:
    """Insert X zero input columns at index ``at`` of the first layer and the normalizer."""
    out = dict(model_sd)
    w = model_sd["mlp.0.weight"]
    out["mlp.0.weight"] = torch.cat([w[:, :at], torch.zeros(w.shape[0], X), w[:, at:]], 1)
    for k, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
        if k in model_sd:
            v = model_sd[k]
            out[k] = torch.cat([v[:, :at], torch.full((v.shape[0], X), fill), v[:, at:]], 1)
    if "obs_normalizer.count" in model_sd:
        out["obs_normalizer.count"] = torch.minimum(model_sd["obs_normalizer.count"], torch.tensor(args.count, dtype=model_sd["obs_normalizer.count"].dtype))
    return out


sd["actor_state_dict"] = expand(sd["actor_state_dict"], A)  # appended after the old actor obs
sd["critic_state_dict"] = expand(sd["critic_state_dict"], A)  # critic = [actor obs (+X), extras]
sd.pop("optimizer_state_dict", None)
sd["iter"] = 0
torch.save(sd, args.dst)
print("[expand]", args.src, "->", args.dst, "actor in", sd["actor_state_dict"]["mlp.0.weight"].shape,
      "critic in", sd["critic_state_dict"]["mlp.0.weight"].shape)
