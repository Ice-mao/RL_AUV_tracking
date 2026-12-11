"""Average the actor weights of several student checkpoints of one training trajectory (stochastic weight averaging /
a model soup along the run): the closed-loop behaviour of single checkpoints swings from one save to the next (the
sonar-only case most), an average sits in the middle of the basin they share.

    python scripts/average_checkpoints.py --out .../s1swa_v11a/model_1399.pt a/model_1100.pt b/model_1300.pt ...

Floating tensors are averaged; integer buffers (the normaliser's count) and everything outside the actor (critic,
optimizer, guidance state) come from the last checkpoint. The student_args.json next to the last checkpoint is copied
next to the output, so the evaluation and export scripts rebuild the same network.
"""

from __future__ import annotations

import argparse
import os
import shutil

import torch

parser = argparse.ArgumentParser()
parser.add_argument("checkpoints", nargs="+")
parser.add_argument("--out", required=True)
args = parser.parse_args()

cks = [torch.load(p, map_location="cpu", weights_only=False) for p in args.checkpoints]
sds = [ck["actor_state_dict"] for ck in cks]
assert all(sd.keys() == sds[0].keys() for sd in sds), "checkpoints of different networks"
avg = {}
for k, v in sds[-1].items():
    avg[k] = torch.stack([sd[k].float() for sd in sds]).mean(0).to(v.dtype) if v.is_floating_point() else v.clone()
out = dict(cks[-1])
out["actor_state_dict"] = avg
out["infos"] = {**(cks[-1].get("infos") or {}), "averaged_from": [os.path.abspath(p) for p in args.checkpoints]}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save(out, args.out)
src = os.path.join(os.path.dirname(args.checkpoints[-1]), "student_args.json")
dst = os.path.join(os.path.dirname(os.path.abspath(args.out)), "student_args.json")
if os.path.abspath(src) != os.path.abspath(dst):
    shutil.copy(src, dst)
print(f"[average] {len(sds)} checkpoints -> {args.out}", flush=True)
