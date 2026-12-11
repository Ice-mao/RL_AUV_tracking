"""Pretrain the student's perception (utracker.distill.student_model.AttentionFusion: token encoders, geometric
position encodings, target / context queries) on a dataset from scripts/collect_perception.py, before DAgger.

Supervision, all from the simulator and timed with the frames:
  - per token (heads on the token features): is it the target (sonar and camera footprints), scene label (sonar:
    first-hit surface in the cell; camera: near-field fraction < 2.5 m);
  - per frame (head on the fused feature): target offset (L1 while visible), sonar / camera visibility, the 17
    sensor-aligned rays;
  - the target query's attention mass on the target's tokens (while visible).
One modality is dropped for 15 % of the samples (key mask), as in the student. The proprio conditioning (FiLM) gets
zeros here; it starts as the identity in the student, so the pretrained weights load as they are.
Validation: scenes held out by index (scene % 8 == 0). The images live on the GPU as uint8.

    python scripts/pretrain_perception.py --data $UTD_DATA_ROOT/perception/c1 $UTD_DATA_ROOT/perception/c2 --out p1.pt
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utracker.distill.perception_aug import aug_rgb, aug_sonar
from utracker.distill.student_model import AttentionFusion

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--attn_weight", type=float, default=0.5)
ap.add_argument("--drop", type=float, default=0.15)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--max_frames", type=int, default=0)
ap.add_argument("--seed", type=int, default=0, help="initialisation and batch order")
ap.add_argument("--read_weight", type=float, default=2.0, help="geosub: weight of the read-out supervision")
ap.add_argument("--real", default=None, help="real single-modality data (scripts/convert_rgbs50.py output dir)")
ap.add_argument("--real_batch", type=int, default=128, help="real sonar frames and real rgb frames per step (each)")
ap.add_argument("--real_weight", type=float, default=1.0)
ap.add_argument("--real_objects", default=None, help="UATD-style sonar object masks (scripts/convert_uatd.py output dir)")
ap.add_argument("--objects_batch", type=int, default=128)
ap.add_argument("--encoder", default="small", choices=["small", "resnet18"], help="token encoders (resnet18: ImageNet init)")
ap.add_argument("--augment", type=int, default=0, help="1: sonar range zoom / gain / gamma / speckle / blur, rgb colour / noise / blur")
ap.add_argument("--eval_only", default=None, help="checkpoint: only evaluate (sim held-out scenes + real val / test)")
ap.add_argument("--diag_thresholds", type=float, nargs="*", default=None,
                help="eval_only: real metrics also at these token-logit thresholds and on the train split (calibration check)")
args = ap.parse_args()
dev = torch.device(args.device)
torch.manual_seed(args.seed)
np.random.seed(args.seed)


def load():
    parts = {}
    for d in args.data:
        npy = os.path.join(d, "npy")
        if os.path.isdir(npy):  # one .npy per field (scripts/shards_to_npy.py): memory-mapped, no zip parsing
            for f in sorted(glob.glob(os.path.join(npy, "*.npy"))):
                parts.setdefault(os.path.basename(f)[:-4], []).append(np.load(f, mmap_mode="r"))
            continue
        for f in sorted(glob.glob(os.path.join(d, "shard_*.npz"))):
            z = np.load(f)
            for k in z.files:
                parts.setdefault(k, []).append(z[k])
    data = {k: np.concatenate(v) for k, v in parts.items()}
    if args.max_frames:
        data = {k: v[: args.max_frames] for k, v in data.items()}
    meta = json.load(open(os.path.join(args.data[0], "meta.json")))
    return data, meta


class Pretrainer(nn.Module):
    def __init__(self, meta, d=128, out_dim=256, cond_dim=64):
        super().__init__()
        self.fuse = AttentionFusion((1, 128, 128), (3, 72, 128), cond_dim, out_dim, d, 8, 2, 4, meta["sonar_hfov"],
                                    tuple(meta["sonar_range"]), meta["cam_hfov"], encoder=args.encoder,
                                    pretrained=args.encoder == "resnet18")
        self.cond_dim = cond_dim
        self.tok_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))  # target, scene label, real object (UATD)
        self.frame_head = nn.Sequential(nn.Linear(out_dim, 128), nn.ELU(), nn.Linear(128, 3 + 2 + 17))

    def forward(self, sonar, rgb, keep_s, keep_c, geom=None):
        z = self.fuse(sonar, rgb, torch.zeros(sonar.shape[0], self.cond_dim, device=sonar.device), keep_s, keep_c, geom)
        return self.tok_head(self.fuse.last_kv), self.frame_head(z), self.fuse.last_attn


def losses(model, b, train=True):
    B = b["sonar"].shape[0]
    ns = model.fuse.n_s
    keep_s = keep_c = torch.ones(B, dtype=torch.bool, device=dev)
    if train and args.drop > 0:
        drop = torch.rand(B, device=dev) < args.drop
        which = torch.rand(B, device=dev) < 0.5
        keep_s, keep_c = ~(drop & which), ~(drop & ~which)
    sonar, rgb, tgt, lab = b["sonar"], b["rgb"], b["attn_target"].float(), b["perc_labels"].float()  # (B, ns + nc) each
    zm = torch.zeros(B, dtype=torch.bool, device=dev)
    geom = b.get("sensor_geom")  # datasets collected with --geom_rand: the window each frame shows
    if train and args.augment:  # range zoom on a third of the sim frames (their metric frame labels are skipped)
        ns_ = model.fuse.n_s
        zm = torch.rand(B, device=dev) < (0.0 if geom is not None else 0.33)  # (windowed data carry their own range settings)
        zs, zt = aug_sonar(sonar, torch.cat([tgt[:, :ns_], lab[:, :ns_]], 1), zoom=(0.4, 1.0))
        sonar = torch.where(zm[:, None, None, None], zs, aug_sonar(sonar)[0])
        tgt = torch.cat([torch.where(zm[:, None], zt[:, :ns_], tgt[:, :ns_]), tgt[:, ns_:]], 1)
        lab = torch.cat([torch.where(zm[:, None], zt[:, ns_:], lab[:, :ns_]), lab[:, ns_:]], 1)
        rgb = aug_rgb(rgb)
    tok, frame, att = model(sonar, rgb, keep_s, keep_c, geom)
    avail = torch.cat([keep_s[:, None].expand(B, ns), keep_c[:, None].expand(B, tgt.shape[1] - ns)], 1).float()
    l_tok_t = (F.binary_cross_entropy_with_logits(tok[..., 0], tgt, pos_weight=torch.tensor(8.0, device=dev), reduction="none") * avail).sum() / avail.sum()
    l_tok_s = (F.binary_cross_entropy_with_logits(tok[..., 1], lab, reduction="none") * avail).sum() / avail.sum()
    aux = b["aux"].float()
    vis = torch.stack([tgt[:, :ns].amax(1), tgt[:, ns:].amax(1)], 1)  # visibility of the delivered frames
    seen = (vis.amax(1) > 0.5) & ~zm
    l_pos = ((frame[:, :3] - aux[:, :3]).abs().sum(1) * seen).sum() / seen.sum().clamp_min(1)
    l_vis = F.binary_cross_entropy_with_logits(frame[:, 3:5], vis)
    l_rays = ((frame[:, 5:] - aux[:, 5:]).abs().mean(1) * (~zm)).sum() / (~zm).sum().clamp_min(1)
    m = tgt * avail
    vis_m = m.sum(1) > 0
    hit = (att[:, 0] * m).sum(1)
    l_att = -(hit[vis_m] + 1e-6).log().mean() if vis_m.any() else torch.zeros((), device=dev)
    total = l_tok_t + l_tok_s + l_pos + 0.5 * l_vis + l_rays + args.attn_weight * l_att
    l_read = None
    fz = model.fuse
    if fz.pe_mode == "geosub" and fz.last_read is not None:
        # read-out supervision: what each sensor measures of the true target position (while that sensor shows it)
        from utracker.distill.student_model import sensor_coords
        gt = sensor_coords(aux[:, :3] * 5.0, fz._sonar_range, *fz.mounts)
        rd = fz.last_read.float()
        ms = ((vis[:, 0] > 0.5) & keep_s & ~zm).float()
        mc = ((vis[:, 1] > 0.5) & keep_c & ~zm).float()
        l_read = (((rd[:, 0:2] - gt[:, 0:2]).abs().sum(1) * ms).sum() + ((rd[:, 3:5] - gt[:, 2:4]).abs().sum(1) * mc).sum()) \
            / (ms.sum() + mc.sum()).clamp_min(1)
        total = total + args.read_weight * l_read
    st = {"tok_target": l_tok_t.item(), "tok_scene": l_tok_s.item(), "pos_m": (l_pos / 3 * 5).item(), "vis": l_vis.item(),
          "rays": l_rays.item(), "attn": l_att.item(), "hit_q0": hit[vis_m].mean().item() if vis_m.any() else float("nan")}
    if l_read is not None:
        st["read"] = l_read.item()
    return total, st, (tok, frame, att, tgt, lab, vis, seen)


@torch.no_grad()
def evaluate(model, data, idx):
    model.eval()
    agg, n = {}, 0
    tp = fp = fn = 0.0
    tps = fps = fns = 0.0
    cls, cnt = {}, {}
    for i in range(0, len(idx), 1024):
        b = batch(data, idx[i:i + 1024])
        _, st, (tok, frame, att, tgt, lab, vis, seen) = losses(model, b, train=False)
        k = len(b["sonar"])
        for key, v in st.items():
            if not math.isnan(v):
                agg[key] = agg.get(key, 0.0) + v * k
        n += k
        pred = tok[..., 0] > 0
        tp += (pred & (tgt > 0.5)).sum().item()
        fp += (pred & (tgt < 0.5)).sum().item()
        fn += (~pred & (tgt > 0.5)).sum().item()
        ns = model.fuse.n_s
        ps, ls = tok[:, :ns, 1] > 0, lab[:, :ns] > 0.5
        tps += (ps & ls).sum().item()
        fps += (ps & ~ls).sum().item()
        fns += (~ps & ls).sum().item()
        # position error [m] per body axis (x forward, y left, z up) by which sensors see the target in this frame
        err = (frame[:, :3] - b["aux"].float()[:, :3]).abs() * 5.0
        vs, vc = vis[:, 0] > 0.5, vis[:, 1] > 0.5
        for name, sel in (("both", vs & vc), ("sonar", vs & ~vc), ("cam", ~vs & vc)):
            sel = sel & seen
            cls[name] = cls.get(name, 0.0) + err[sel].sum(0).cpu().numpy()
            cnt[name] = cnt.get(name, 0) + int(sel.sum())
    model.train()
    out = {k: v / n for k, v in agg.items()}
    for name in cls:
        out["pos_cm_" + name] = [round(float(v) / max(cnt[name], 1) * 100, 2) for v in cls[name]]
        out["frames_" + name] = cnt[name]
    out["target_token_iou"] = tp / max(tp + fp + fn, 1)
    out["sonar_scene_iou"] = tps / max(tps + fps + fns, 1)
    return out


def load_real():
    """{(modality, split): (images uint8 on the GPU, token masks float)} from convert_rgbs50.py."""
    out = {}
    for m in ("sonar", "rgb"):
        for sp in ("train", "val", "test"):
            f = os.path.join(args.real, f"{m}_{sp}.npz")
            if os.path.exists(f):
                z = np.load(f)
                out[(m, sp)] = (torch.from_numpy(z["img"]).to(dev), torch.from_numpy(z["mask"]).float().to(dev))
    return out


def real_losses(model, img, mask, modality, train=False):
    """One modality of real frames, the other masked out: target tokens, the target query's attention, visibility."""
    B, ns = img.shape[0], model.fuse.n_s
    if train and args.augment:  # real sonar: unknown range setting -> zoom both ways; bearing mirror
        img, mask = aug_sonar(img, mask, zoom=(0.6, 1.6), mirror=True) if modality == "sonar" else (aug_rgb(img), mask)
    on = torch.ones(B, dtype=torch.bool, device=dev)
    if modality == "sonar":
        sonar, rgb, ks, kc, sl, vi = img, torch.zeros(B, 3, 72, 128, dtype=torch.uint8, device=dev), on, ~on, slice(0, ns), 3
    else:
        sonar, rgb, ks, kc, sl, vi = torch.zeros(B, 1, 128, 128, dtype=torch.uint8, device=dev), img, ~on, on, slice(ns, None), 4
    tok, frame, att = model(sonar, rgb, ks, kc)
    l_tok = F.binary_cross_entropy_with_logits(tok[:, sl, 0], mask, pos_weight=torch.tensor(8.0, device=dev))
    present = mask.sum(1) > 0
    hit = (att[:, 0, sl] * mask).sum(1)
    l_att = -(hit[present] + 1e-6).log().mean() if present.any() else torch.zeros((), device=dev)
    l_vis = F.binary_cross_entropy_with_logits(frame[:, vi], present.float())
    return l_tok + args.attn_weight * l_att + 0.5 * l_vis, (tok[:, sl, 0], hit, present)


@torch.no_grad()
def evaluate_real(model, real, thr=0.0, splits=("val", "test"), tag=""):
    model.eval()
    res = {}
    for (m, sp), (img, mask) in real.items():
        if sp not in splits:
            continue
        tp = fp = fn = 0.0
        hits, fa, n_abs = [], 0.0, 0
        for i in range(0, len(img), 512):
            _, (logit, hit, present) = real_losses(model, img[i:i + 512], mask[i:i + 512], m)
            pred, t = logit > thr, mask[i:i + 512] > 0.5
            tp += (pred & t).sum().item()
            fp += (pred & ~t).sum().item()
            fn += (~pred & t).sum().item()
            hits.append(hit[present])
            fa += (pred.any(1) & ~present).sum().item()
            n_abs += (~present).sum().item()
        h = torch.cat(hits)
        res[f"real_{m}_{sp}{tag}"] = {"token_iou": round(tp / max(tp + fp + fn, 1), 4), "hit_q0": round(h.mean().item(), 4) if len(h) else None,
                                 "absent_false_alarm": round(fa / max(n_abs, 1), 4), "frames": len(img)}
    model.train()
    return res


def object_losses(model, img, mask, augment=True):
    """Real sonar object tokens (UATD; any class): the object channel of the token head, camera masked. The beam
    direction of UATD columns is undocumented: mirror at random (image columns and mask columns together)."""
    B, ns = img.shape[0], model.fuse.n_s
    if augment:
        flip = torch.rand(B, device=dev) < 0.5
        img = torch.where(flip[:, None, None, None], img.flip(-1), img)
        m2 = mask.view(B, 16, 16)
        mask = torch.where(flip[:, None, None], m2.flip(-1), m2).reshape(B, -1)
    on = torch.ones(B, dtype=torch.bool, device=dev)
    tok, _, _ = model(img, torch.zeros(B, 3, 72, 128, dtype=torch.uint8, device=dev), on, ~on)
    logit = tok[:, :ns, 2]
    return F.binary_cross_entropy_with_logits(logit, mask, pos_weight=torch.tensor(8.0, device=dev)), logit, mask


@torch.no_grad()
def evaluate_objects(model, objs):
    model.eval()
    img, mask = objs["val"]
    tp = fp = fn = 0.0
    for i in range(0, len(img), 512):
        _, logit, m = object_losses(model, img[i:i + 512], mask[i:i + 512], augment=False)
        p, t = logit > 0, m > 0.5
        tp, fp, fn = tp + (p & t).sum().item(), fp + (p & ~t).sum().item(), fn + (~p & t).sum().item()
    model.train()
    return {"real_objects_val": {"token_iou": round(tp / max(tp + fp + fn, 1), 4), "frames": len(img)}}


def batch(data, ix):
    ix_t = torch.as_tensor(ix, device=dev)
    return {k: v[ix_t] for k, v in data.items()}


def main():
    t0 = time.time()
    raw, meta = load()
    scene = raw["scene"].astype(np.int64)
    val = np.nonzero(scene % 8 == 0)[0]
    tr = np.nonzero(scene % 8 != 0)[0]
    keys = ["sonar", "rgb", "attn_target", "perc_labels", "aux"] + (["sensor_geom"] if "sensor_geom" in raw else [])
    data = {k: torch.from_numpy(raw[k]).to(dev) for k in keys}
    print(f"[pretrain] {len(scene)} frames ({len(tr)} train / {len(val)} held-out scenes), load {time.time() - t0:.0f} s, "
          f"GPU {torch.cuda.memory_allocated(dev) / 2**30:.1f} GB", flush=True)
    model = Pretrainer(meta).to(dev)
    real = load_real() if args.real else {}
    objs = {}
    if args.real_objects:
        for sp in ("train", "val"):
            z = np.load(os.path.join(args.real_objects, f"sonar_{sp}.npz"))
            objs[sp] = (torch.from_numpy(z["img"]).to(dev), torch.from_numpy(z["mask"]).float().to(dev))
    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=dev, weights_only=False)
        missing, unexpected = model.fuse.load_state_dict(ck["fuse"], strict=False)  # students: frozen BN (no counters)
        missing = [k for k in missing if not k.endswith("num_batches_tracked")]
        assert not missing and not unexpected, (missing, unexpected)
        n_tok = ck["heads"]["tok"]["1.weight"].shape[0]  # earlier checkpoints: 2 token channels (no object channel)
        if n_tok != model.tok_head[1].out_features:
            model.tok_head[1] = nn.Linear(model.tok_head[1].in_features, n_tok).to(dev)
        model.tok_head.load_state_dict(ck["heads"]["tok"])
        model.frame_head.load_state_dict(ck["heads"]["frame"])
        res = {"sim_heldout": evaluate(model, data, val), **(evaluate_real(model, real) if real else {}),
               **(evaluate_objects(model, objs) if objs and n_tok >= 3 else {})}
        for thr in args.diag_thresholds or []:
            res.update(evaluate_real(model, real, thr, ("train", "val", "test"), f"@{thr:g}") if real else {})
        print("[pretrain] eval " + json.dumps(res), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(args.seed)
    step = 0
    hist = []
    for ep in range(args.epochs):
        perm = rng.permutation(tr)
        run = {}
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, st, _ = losses(model, batch(data, perm[i:i + args.batch]))
                for m in ("sonar", "rgb"):
                    if (m, "train") in real and args.real_batch > 0:  # real_batch 0: real data for evaluation only
                        img, mask = real[(m, "train")]
                        j = torch.randint(0, len(img), (args.real_batch,), device=dev)
                        l_r, _ = real_losses(model, img[j], mask[j], m, train=True)
                        loss = loss + args.real_weight * l_r
                        st[f"real_{m}"] = l_r.item()
                if objs:
                    img, mask = objs["train"]
                    j = torch.randint(0, len(img), (args.objects_batch,), device=dev)
                    l_o, _, _ = object_losses(model, img[j], mask[j])
                    loss = loss + args.real_weight * l_o
                    st["real_objects"] = l_o.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for k, v in st.items():
                if not math.isnan(v):
                    run[k] = 0.98 * run.get(k, v) + 0.02 * v
            if step % 200 == 0:
                print(f"[pretrain] ep {ep} step {step}/{steps} " + " ".join(f"{k} {v:.3f}" for k, v in run.items()), flush=True)
        ev = evaluate(model, data, val)
        if real:
            ev.update(evaluate_real(model, real))
        if objs:
            ev.update(evaluate_objects(model, objs))
        hist.append({"epoch": ep, **ev})
        print(f"[pretrain] epoch {ep} held-out: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()}), flush=True)
        torch.save({"fuse": model.fuse.state_dict(), "heads": {"tok": model.tok_head.state_dict(), "frame": model.frame_head.state_dict()},
                    "meta": meta, "args": vars(args), "history": hist}, args.out)
    print(f"[pretrain] done in {(time.time() - t0) / 60:.1f} min -> {args.out}", flush=True)


main()
