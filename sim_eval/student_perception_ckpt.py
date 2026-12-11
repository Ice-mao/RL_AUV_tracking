"""Turn a student checkpoint (rsl_rl model_*.pt of an attention-fusion student) into the perception-pretraining
checkpoint format, so that scripts/pretrain_perception.py --eval_only scores the student's perception on real data
(RGBS50 test, UATD val) exactly like the pretraining runs. The frame head is not part of the student: it is taken
from the pretraining checkpoint the student started from (--frame_from; it only feeds the visibility loss, not the
reported token / attention metrics).

    python sim_eval/student_perception_ckpt.py --student .../model_1499.pt --frame_from pretrained_p4a.pt --out s.pt
"""

import argparse

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--student", required=True)
ap.add_argument("--frame_from", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

sd = torch.load(args.student, map_location="cpu", weights_only=False)["actor_state_dict"]
ref = torch.load(args.frame_from, map_location="cpu", weights_only=False)
fuse = {k[len("fuse."):]: v for k, v in sd.items() if k.startswith("fuse.")}
tok = {k[len("tok_head."):]: v for k, v in sd.items() if k.startswith("tok_head.")}
torch.save({"fuse": fuse, "heads": {"tok": tok, "frame": ref["heads"]["frame"]}, "meta": ref["meta"],
            "args": {"from_student": args.student}}, args.out)
print(f"[student-perception] {args.student}: {len(fuse)} fuse tensors, token head {list(tok)} -> {args.out}")
