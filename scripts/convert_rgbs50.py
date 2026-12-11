"""RGBS50 (real paired RGB / sonar tracking, lab tank) -> the student's input formats and token labels, for perception
pretraining and sim-to-real evaluation (scripts/pretrain_perception.py --real).

Each modality on its own (the RGB and sonar frames are not paired by the student; the fusion is not trained on real
pairs):
  - sonar: the ViewPoint fan images (130 deg; two display sizes, ~910 x 502 and ~682 x 376) resampled to the student's
    polar layout, 128 range rows (near -> far, apex -> fan edge) x 128 beams (right -> left); the fan's apex and radius
    are measured per image size from the mean image. Boxes (x, y, w, h in the fan image) -> the 16 x 16 token grid by
    sampling each box in polar coordinates.
  - rgb: 1920 x 1080 -> 128 x 72; boxes -> the 9 x 16 token grid.
Frames with an all-zero box are "target absent" (empty mask). The fan's metric range is unknown (the student's polar
image spans 0.2-6 m; this one spans the whole fan), so the range position encoding does not match for real sonar.
Sequence-disjoint split (one sequence of every category in val and in test):

    python scripts/convert_rgbs50.py --out $UTD_DATA_ROOT/perception/real_rgbs50
"""

from __future__ import annotations

import argparse
import collections
import glob
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the repository (utracker.paths)
from utracker import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=paths.data("AO-UTracker", "dataset", "RGBS50", "extracted", "RGBS50"))
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=1, help="keep every n-th frame")
args = ap.parse_args()

TEST = ["ball_and_polyhedron3", "connected_polyhedron9", "fake_person7", "frustum8", "iron_ball3", "octahedron8", "uuv11", "uuv12"]
VAL = ["ball_and_polyhedron2", "connected_polyhedron8", "fake_person6", "frustum7", "iron_ball2", "octahedron7", "uuv10"]
HALF = math.radians(65.0)
NR = NB = 128
TS, TC = (16, 16), (9, 16)


def split_of(seq):
    return "test" if seq in TEST else "val" if seq in VAL else "train"


def read_gt(path):
    return [[float(v) for v in line.split(",")] for line in open(path).read().split()]


def fan_geometry(paths):
    """(apex_x, apex_y, radius) of the fan from the mean of up to 40 frames of one display size."""
    m = np.mean([np.asarray(Image.open(p).convert("L"), dtype=np.float32) for p in paths[:40]], 0)
    H, W = m.shape
    cx = (W - 1) / 2
    col = m[:, int(round(cx)) - 2: int(round(cx)) + 3].mean(1)
    top = int(np.argmax(col > 4.0))
    return cx, H - 1.0, (H - 1.0) - top


def polar_grid(W, H, geo):
    """grid_sample coordinates (1, NR, NB, 2) of the polar bins in a W x H fan image."""
    ax, ay, R = geo
    r = (torch.arange(NR) + 0.5) / NR * R
    th = -HALF + (torch.arange(NB) + 0.5) / NB * 2 * HALF  # right (-) -> left (+)
    rr, tt = torch.meshgrid(r, th, indexing="ij")
    x = ax - rr * torch.sin(tt)
    y = ay - rr * torch.cos(tt)
    return torch.stack([x / (W - 1) * 2 - 1, y / (H - 1) * 2 - 1], -1)[None]


def sonar_box_mask(box, geo):
    x, y, w, h = box
    m = np.zeros(TS, np.uint8)
    if w <= 0 or h <= 0:
        return m
    ax, ay, R = geo
    xs, ys = np.meshgrid(np.linspace(x, x + w, 9), np.linspace(y, y + h, 9))
    dx, dy = ax - xs, ay - ys
    r = np.hypot(dx, dy) / R
    th = np.arctan2(dx, dy)  # left (+)
    ok = (r < 1) & (np.abs(th) < HALF)
    i = np.clip((r[ok] * TS[0]).astype(int), 0, TS[0] - 1)
    j = np.clip(((th[ok] + HALF) / (2 * HALF) * TS[1]).astype(int), 0, TS[1] - 1)
    m[i, j] = 1
    if m.any():  # fill the polar bounding box of the samples (a box spans a contiguous range x bearing cell block)
        ii, jj = np.nonzero(m)
        m[ii.min(): ii.max() + 1, jj.min(): jj.max() + 1] = 1
    return m


def rgb_box_mask(box, W=1920, H=1080):
    x, y, w, h = box
    m = np.zeros(TC, np.uint8)
    if w <= 0 or h <= 0:
        return m
    c0, c1 = int(np.clip(x / W * TC[1], 0, TC[1] - 1)), int(np.clip((x + w) / W * TC[1], 0, TC[1] - 1))
    r0, r1 = int(np.clip(y / H * TC[0], 0, TC[0] - 1)), int(np.clip((y + h) / H * TC[0], 0, TC[0] - 1))
    m[r0: r1 + 1, c0: c1 + 1] = 1
    return m


def convert_sequence(job):
    """One sequence, both modalities -> ({(modality, split): {img, mask, seq}}), skipping unreadable frames."""
    i, s, geo = job
    torch.set_num_threads(1)
    sp = split_of(s)
    res = {}
    skipped = []
    for m in ("sonar", "light"):
        gt = read_gt(f"{args.root}/{s}/{m}/groundtruth.txt")
        n = min(len(gt), len(glob.glob(f"{args.root}/{s}/{m}/img/*.jpg")))
        key = ("sonar" if m == "sonar" else "rgb", sp)
        d = res.setdefault(key, collections.defaultdict(list))
        grid = None
        for k in range(0, n, args.every):
            try:
                im = Image.open(f"{args.root}/{s}/{m}/img/{k + 1}.jpg")
                im.load()
            except OSError:
                skipped.append(f"{m}/{k + 1}")
                continue
            if m == "sonar":
                g = geo.get(im.size)
                if g is None:
                    ref = min(geo, key=lambda q: abs(q[1] - im.size[1]))
                    g = ((im.size[0] - 1) / 2, im.size[1] - 1.0, geo[ref][2] * im.size[1] / ref[1])
                if grid is None or grid[0] != im.size:
                    grid = (im.size, polar_grid(im.size[0], im.size[1], g))
                x = torch.from_numpy(np.asarray(im.convert("L"), dtype=np.float32))[None, None]
                pol = F.grid_sample(x, grid[1], mode="bilinear", align_corners=True, padding_mode="zeros")[0]
                d["img"].append(pol.round().clamp(0, 255).to(torch.uint8).numpy())
                d["mask"].append(sonar_box_mask(gt[k], g).reshape(-1))
            else:
                x = np.asarray(im.convert("RGB").resize((128, 72), Image.BILINEAR), dtype=np.uint8).transpose(2, 0, 1)
                d["img"].append(x)
                d["mask"].append(rgb_box_mask(gt[k]).reshape(-1))
            d["seq"].append(i)
    return i, s, res, skipped


def main():
    os.makedirs(args.out, exist_ok=True)
    seqs = sorted(s for s in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, s)))
    # fan geometry per display size
    by_size = collections.defaultdict(list)  # the display size can change within a sequence: group frames by their own size
    for s in seqs:
        fs = sorted(glob.glob(f"{args.root}/{s}/sonar/img/*.jpg"), key=lambda p: int(os.path.basename(p)[:-4]))
        for p in fs[:: max(1, len(fs) // 20)]:
            by_size[Image.open(p).size].append(p)
    geo = {sz: fan_geometry(ps) for sz, ps in by_size.items()}

    def geo_of(size):  # sizes not sampled: the nearest measured size, scaled
        if size not in geo:
            ref = min(geo, key=lambda k: abs(k[1] - size[1]))
            sc = size[1] / ref[1]
            geo[size] = ((size[0] - 1) / 2, size[1] - 1.0, geo[ref][2] * sc)
        return geo[size]
    print("[rgbs50] fan geometry (apex x, apex y, radius) by size:", {k: tuple(round(v, 1) for v in g) for k, g in geo.items()}, flush=True)
    from multiprocessing import Pool

    out = {(m, sp): collections.defaultdict(list) for m in ("sonar", "rgb") for sp in ("train", "val", "test")}
    jobs = [(i, s, {sz: geo_of(sz) for sz in list(geo)}) for i, s in enumerate(seqs)]
    with Pool(min(24, len(jobs))) as pool:
        for i, s, res, skipped in pool.imap_unordered(convert_sequence, jobs):
            for key, d in res.items():
                for k, v in d.items():
                    out[key][k] += v
            print(f"[rgbs50] {s} ({split_of(s)}) done" + (f", skipped unreadable frames {skipped}" if skipped else ""), flush=True)
    for (m, sp), d in out.items():
        arrs = {k: np.stack(v) for k, v in d.items()}
        np.savez(os.path.join(args.out, f"{m}_{sp}.npz"), **arrs, seqs=np.array(seqs))
        present = (arrs["mask"].sum(1) > 0).mean()
        print(f"[rgbs50] {m} {sp}: {len(arrs['img'])} frames, target present {present:.2f}, "
              f"mean target tokens {arrs['mask'].sum(1)[arrs['mask'].sum(1) > 0].mean():.1f}", flush=True)


main()
