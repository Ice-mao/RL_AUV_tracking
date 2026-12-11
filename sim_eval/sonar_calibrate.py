"""Calibrate the physical sonar's display gain and noise floor against real polar sonar images (UATD, Gemini
1200ik exports), offline from saved RTX AOVs (sonar_compare.py's aovs.npz), and draw a sim-vs-real fan comparison.

The match is on the polar-image intensity distribution (median, p90, p99, fraction of near-black pixels): the
statistics an image encoder is most sensitive to. Real frames span a wide gain range, so the fit gives the centre
of the per-env randomization range rather than a single "true" setting.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from utracker.sim.sonar import ImagingSonar, SonarCfg, fan_image

QS = (50, 90, 99)


def stats(img: np.ndarray) -> np.ndarray:
    return np.array([*np.percentile(img, QS), (img < 0.02).mean()])


def real_stats(paths):
    imgs = [np.asarray(Image.open(p).convert("L")).astype(np.float32) / 255 for p in paths]
    return imgs, np.mean([stats(i) for i in imgs], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aovs", required=True)
    ap.add_argument("--real", nargs="+", required=True, help="polar real sonar images (rows = range)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--range_res", type=float, default=0.03)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    a = np.load(args.aovs)
    dev = args.device
    dist, normals = torch.from_numpy(a["dist"]).to(dev), torch.from_numpy(a["normals"]).to(dev).float()
    refl, quat = torch.from_numpy(a["refl"]).to(dev), torch.from_numpy(a["quat"]).to(dev)
    W, H = int(a["width"]), int(a["height"])
    real_imgs, target = real_stats(args.real)
    print("real stats (p50 p90 p99 frac<0.02):", np.round(target, 3))

    best = None
    for gain_db, noise_db, gamma in itertools.product(range(0, 41, 2), range(-80, -39, 4), (0.5, 0.7, 1.0)):
        cfg = SonarCfg(range_res=args.range_res, gain_db=gain_db, noise_db=noise_db, gamma=gamma)
        s = ImagingSonar(cfg, dev, W, H)
        g = torch.Generator(device=dev).manual_seed(0)
        img = s(dist, normals, refl, quat, generator=g).cpu().numpy()
        st = stats(img)
        # log-ratio error on the quantiles (scale-free), absolute on the dark fraction
        err = np.abs(np.log((st[:3] + 1e-3) / (target[:3] + 1e-3))).sum() + 2 * abs(st[3] - target[3])
        if best is None or err < best[0]:
            best = (err, dict(gain_db=gain_db, noise_db=noise_db, gamma=gamma), st, img)
    err, params, st, img = best
    print("best", params, "sim stats", np.round(st, 3), "err %.3f" % err)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "calibration.json"), "w") as f:
        json.dump({"params": params, "sim_stats": st.tolist(), "real_stats": target.tolist(),
                   "stat_names": ["p50", "p90", "p99", "frac<0.02"], "real": args.real}, f, indent=1)

    # figure: oceansim port | physical (calibrated) per scene, then the real frames
    cfg_p = SonarCfg(range_res=args.range_res, **params)
    cfg_o = SonarCfg(model="oceansim", range_res=0.02, num_beams=260)
    rows = []
    for cfg in (cfg_o, cfg_p):
        s = ImagingSonar(cfg, dev, W, H)
        g = torch.Generator(device=dev).manual_seed(1)
        rows.append((cfg.model, fan_image(s(dist, normals, refl, quat, generator=g), cfg, 300).cpu().numpy()))
    tile_h, tile_w = rows[0][1].shape[1:]
    E = rows[0][1].shape[0]
    sheet = Image.new("L", (E * tile_w, 2 * (tile_h + 16) + tile_h + 16), 255)
    d = ImageDraw.Draw(sheet)
    for r, (name, fans) in enumerate(rows):
        for e in range(E):
            sheet.paste(Image.fromarray((fans[e] * 255).astype(np.uint8)), (e * tile_w, r * (tile_h + 16) + 16))
        d.text((4, r * (tile_h + 16) + 2), name, fill=0)
    y0 = 2 * (tile_h + 16)
    d.text((4, y0 + 2), "real (UATD Gemini 1200ik polar frames, same fan projection)", fill=0)
    for k, im in enumerate(real_imgs):
        # UATD polar frames: row 0 = far range
        pol = torch.from_numpy(np.ascontiguousarray(im[::-1]))[None, None].to(dev)
        pol = torch.nn.functional.interpolate(pol, size=(cfg_p.num_bins, cfg_p.num_beams), mode="area")[:, 0]
        fan = fan_image(pol, cfg_p, 300)[0].cpu().numpy()
        sheet.paste(Image.fromarray((fan * 255).astype(np.uint8)), (k * tile_w, y0 + 16))
    sheet.save(os.path.join(args.out, "calibrated_fans.png"))
    # polar side-by-side (same layout as the real frames)
    pol = [Image.fromarray((img[e][::-1] * 255).astype(np.uint8)).resize((tile_w, tile_h)) for e in range(E)]
    strip = Image.new("L", ((E + len(real_imgs)) * tile_w, tile_h), 255)
    for k, p in enumerate(pol + [Image.fromarray((i * 255).astype(np.uint8)).resize((tile_w, tile_h)) for i in real_imgs]):
        strip.paste(p, (k * tile_w, 0))
    strip.save(os.path.join(args.out, "polar_sim_vs_real.png"))
    print("saved", args.out)


if __name__ == "__main__":
    main()
