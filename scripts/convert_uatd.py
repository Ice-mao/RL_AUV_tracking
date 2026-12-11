"""UATD (real Tritech Gemini 1200ik sonar, 10 object classes, raw polar images) -> the student's sonar layout and
object token masks, for perception pretraining (scripts/pretrain_perception.py --real_objects).

UATD images are already polar: columns = beams across the annotated azimuth (120 deg), rows = range bins with the
sonar at the bottom (row H-1 = 0 m, row 0 = the annotated range; the dark water column sits at the bottom and the
seabed starts higher up). Each frame carries its range, so the student's metric window (0.2-6 m, +-65 deg, 128 x 128,
rows near -> far, columns right -> left) is cut out exactly; beyond +-60 deg the window is empty. The bearing direction
of the columns is not documented, so pretraining mirrors these frames at random. Boxes (any class) -> the 16 x 16
token grid. Official Training archive only, split by a hash of the file id (90 / 10).

    python scripts/convert_uatd.py --out $UTD_DATA_ROOT/perception/real_uatd
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the repository (utracker.paths)
from utracker import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=paths.data("AO-UTracker", "dataset", "UATD", "v3_training", "UATD_Training"))
ap.add_argument("--out", required=True)
ap.add_argument("--rmin", type=float, default=0.2)
ap.add_argument("--rmax", type=float, default=6.0)
ap.add_argument("--hfov", type=float, default=130.0)
args = ap.parse_args()
NR = NB = 128
TS = (16, 16)


def convert(name):
    torch.set_num_threads(1)
    try:
        r = ET.parse(f"{args.root}/annotations/{name}.xml").getroot()
        im = Image.open(f"{args.root}/images/{name}.bmp").convert("L")
    except (OSError, ET.ParseError):
        return None
    son = r.find("sonar")
    R, az = float(son.find("range").text), math.radians(float(son.find("azimuth").text))
    W, H = im.size
    # the student's bins in metres / radians -> UATD pixel coordinates
    rr = args.rmin + (torch.arange(NR) + 0.5) / NR * (args.rmax - args.rmin)
    hf = math.radians(args.hfov) / 2
    th = -hf + (torch.arange(NB) + 0.5) / NB * 2 * hf  # right (-) -> left (+)
    R_, T_ = torch.meshgrid(rr, th, indexing="ij")
    y = (1 - R_ / R) * (H - 1)
    x = (T_ / az + 0.5) * (W - 1)
    grid = torch.stack([x / (W - 1) * 2 - 1, y / (H - 1) * 2 - 1], -1)[None]
    src = torch.from_numpy(np.asarray(im, dtype=np.float32))[None, None]
    pol = F.grid_sample(src, grid, mode="bilinear", align_corners=True, padding_mode="zeros")[0]
    mask = np.zeros(TS, np.uint8)
    n_obj = n_in = 0
    for o in r.iter("object"):
        b = o.find("bndbox")
        x0, y0, x1, y1 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        n_obj += 1
        xs, ys = np.meshgrid(np.linspace(x0, x1, 7), np.linspace(y0, y1, 7))
        rng = (1 - ys / (H - 1)) * R
        brg = (xs / (W - 1) - 0.5) * az
        ok = (rng >= args.rmin) & (rng < args.rmax) & (np.abs(brg) < hf)
        if ok.any():
            n_in += 1
            i = ((rng[ok] - args.rmin) / (args.rmax - args.rmin) * TS[0]).astype(int).clip(0, TS[0] - 1)
            j = ((brg[ok] + hf) / (2 * hf) * TS[1]).astype(int).clip(0, TS[1] - 1)
            mask[i.min(): i.max() + 1, j.min(): j.max() + 1] = 1
    split = "val" if int(name) % 10 == 0 else "train"
    return name, split, pol.round().clamp(0, 255).to(torch.uint8).numpy(), mask.reshape(-1), n_obj, n_in


def main():
    os.makedirs(args.out, exist_ok=True)
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{args.root}/annotations/*.xml"))
    out = {"train": {"img": [], "mask": []}, "val": {"img": [], "mask": []}}
    tot = n_obj = n_in = bad = 0
    with Pool(32) as pool:
        for res in pool.imap_unordered(convert, names, chunksize=16):
            if res is None:
                bad += 1
                continue
            _, sp, img, mask, a, b = res
            out[sp]["img"].append(img)
            out[sp]["mask"].append(mask)
            tot, n_obj, n_in = tot + 1, n_obj + a, n_in + b
    for sp, d in out.items():
        img, mask = np.stack(d["img"]), np.stack(d["mask"])
        np.savez(os.path.join(args.out, f"sonar_{sp}.npz"), img=img, mask=mask)
        print(f"[uatd] {sp}: {len(img)} frames, with an object inside {args.rmin}-{args.rmax} m: {(mask.sum(1) > 0).mean():.2f}", flush=True)
    print(f"[uatd] {tot} frames ({bad} unreadable), objects {n_obj}, inside the window {n_in}", flush=True)


main()
