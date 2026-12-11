"""Sim vs real sonar images from the same rendered geometry (sim_eval/sonar_dump.py): every image-formation variant is
rendered from the dumped buffers and compared with RGBS50 (real Oculus frames in a tank) by
  - background statistics on 912 x 503 fans (as sim_eval/real_sonar_stats.py): median, p90, speckle contrast, boresight
    streak, median by range; plus the saturated fraction and the bright-echo level (p99.5);
  - on the student's 128 x 128 polar input (RGBS50 through scripts/convert_rgbs50.py): pixel-value Wasserstein distance,
    speckle correlation lengths (autocorrelation width along beams / range);
  - Frechet and kernel distances (FID / KID) of ImageNet ResNet-18 features of the fans.
Variants: OceanSim's model (per-row normalization), the physical model without volume reverberation, the physical model
with the training randomization, and the same plus the sim-to-real artifacts (Track3DStudentEnv sonar_s2r ranges).
No Isaac needed: python sim_eval/sonar_s2r_calib.py --dump pool.pt --out calib.json [--sheet sheet.jpg]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utracker import paths
from utracker.sim.sonar import ImagingSonar, SonarCfg, fan_image


def _sensor_defaults():
    """StudentSensorsCfg's literal defaults, read from the source (importing the env needs Isaac)."""
    import ast
    import os
    from types import SimpleNamespace

    src = open(os.path.join(os.path.dirname(__file__), "..", "utracker", "tasks", "track3d_student.py")).read()
    cls = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "StudentSensorsCfg")
    vals = {}
    for st in cls.body:
        if isinstance(st, ast.AnnAssign) and st.value is not None:
            try:
                vals[st.target.id] = ast.literal_eval(st.value)
            except ValueError:
                pass
    return SimpleNamespace(**vals)


StudentSensorsCfg = _sensor_defaults

ap = argparse.ArgumentParser()
ap.add_argument("--dump", nargs="+", required=True)
ap.add_argument("--rgbs50", default=paths.data("AO-UTracker", "dataset", "RGBS50", "extracted", "RGBS50"))
ap.add_argument("--real_polar", default=paths.data("perception", "real_rgbs50", "sonar_test.npz"))
ap.add_argument("--n_real", type=int, default=768)
ap.add_argument("--variants", nargs="*", default=["oceansim", "noreverb", "ours_fit", "ours", "ours_s2r"])
ap.add_argument("--set", nargs="*", default=[], help="override s2r ranges, e.g. s2r_target_db=-10,2")
ap.add_argument("--out", required=True)
ap.add_argument("--sheet", default=None)
ap.add_argument("--fig_frames", default=None, help="comma-separated dump indices: also save their fans per variant")
ap.add_argument("--contrast", action="store_true", help="also the target / background contrast: RGBS50 ground-truth boxes vs "
                "the sim target's footprint (the fan minus the same render without the target)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
dev = "cuda"
H_FAN, HALF = 503, 65.0
S = StudentSensorsCfg()
for kv in args.set:
    k, v = kv.split("=")
    setattr(S, k, tuple(float(x) for x in v.split(",")) if "," in v else float(v))
BASE = dict(range_min=S.sonar_range[0], range_max=S.sonar_range[1], range_res=S.sonar_range_res, hfov=S.sonar_hfov,
            vfov=S.sonar_vfov, num_beams=S.sonar_beams, render_width=S.sonar_render_width)


# ------------------------------------------------------------------------------------------------ statistics
def fan_geometry():
    apex, R = (455.5, 502.0), 500.0
    yy, xx = np.mgrid[:H_FAN, :912]
    rr = np.hypot(xx - apex[0], yy - apex[1]) / R
    ang = np.degrees(np.arctan2(xx - apex[0], apex[1] - yy))
    fan = (np.abs(ang) < HALF - 2) & (rr > 0.08) & (rr < 0.97)
    return apex, rr, fan


APEX, RR, FAN = fan_geometry()


def fan_stats(imgs: np.ndarray) -> dict:
    st = {k: [] for k in ("median", "p90", "contrast", "streak", "sat", "p995", "p9999", "f100")}
    prof = []
    cx = int(round(APEX[0]))
    rows = (RR[:, cx] > 0.15) & (RR[:, cx] < 0.95)
    from numpy.lib.stride_tricks import sliding_window_view
    for im in imgs.astype(np.float32):
        v = im[FAN]
        bg = FAN & (im < np.percentile(v, 98))
        b = im[bg]
        st["median"].append(np.median(b))
        st["p90"].append(np.percentile(b, 90))
        st["sat"].append(float((v >= 250).mean()))
        st["p995"].append(np.percentile(v, 99.5))
        st["p9999"].append(np.percentile(v, 99.99))
        st["f100"].append(float((v >= 100).mean()))
        w = sliding_window_view(np.where(bg, im, np.nan), (9, 9))[::9, ::9]
        with np.errstate(all="ignore"):
            m, sd = np.nanmean(w, (-1, -2)), np.nanstd(w, (-1, -2))
        ok = (m > 2) & np.isfinite(sd)
        st["contrast"].append(float(np.median(sd[ok] / m[ok])) if ok.any() else np.nan)
        c = im[rows, cx - 1: cx + 2].mean()
        side = np.concatenate([im[rows, cx - 40: cx - 10], im[rows, cx + 10: cx + 40]], 1).mean()
        st["streak"].append(float(c / max(side, 1e-3)))
        prof.append([float(np.median(im[bg & (RR >= a) & (RR < a + 0.089)])) for a in np.arange(0.08, 0.97, 0.089)])
    out = {k: round(float(np.nanmedian(v)), 4) for k, v in st.items()}
    out["range_profile"] = np.median(np.array(prof), 0).round(1).tolist()
    return out


def read_gt(path):
    return [[float(v) for v in line.split(",")] for line in open(path).read().split()]


def box_contrast(im: np.ndarray, box) -> tuple[float, float] | None:
    """(p95 inside the box, median of the fan pixels in the ring around it: the box grown by its own size) of a fan."""
    x, y, w, h = box
    x0, y0, x1, y1 = int(x), int(y), int(math.ceil(x + w)), int(math.ceil(y + h))
    X0, Y0, X1, Y1 = max(0, int(x - w)), max(0, int(y - h)), min(im.shape[1], int(x + 2 * w) + 1), min(im.shape[0], int(y + 2 * h) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    ring = FAN[Y0:Y1, X0:X1].copy()
    ring[y0 - Y0: y1 - Y0, x0 - X0: x1 - X0] = False
    if ring.sum() < 20:
        return None
    return float(np.percentile(im[y0:y1, x0:x1], 95)), float(np.median(im[Y0:Y1, X0:X1][ring]))


def contrast_stats(pairs: list) -> dict:
    """Target echo level (box p95) and its ratio to the surrounding background over frames."""
    t = np.array([p[0] for p in pairs])
    r = t / np.maximum([p[1] for p in pairs], 1.0)
    q = lambda v: [round(float(np.percentile(v, k)), 2) for k in (25, 50, 75)]  # noqa: E731
    return {"n": len(pairs), "tgt_p95": q(t), "ratio": q(r)}


def polar_stats(x: torch.Tensor) -> dict:
    """x (N, 128, 128) uint8 polar (rows range, cols beams)."""
    x = x.float().to(dev)
    xc = x - F.avg_pool2d(x[:, None], 9, 1, 4, count_include_pad=False)[:, 0]  # speckle grain, not the layout
    f = torch.fft.rfft2(xc, s=(256, 256))
    ac = torch.fft.irfft2(f.abs() ** 2, s=(256, 256))
    ac = ac / ac[:, :1, :1].clamp_min(1e-6)
    az = (ac[:, 0, :64] >= 0.5).float().sum(1) * 2 - 1  # width at half height, lags both ways
    rg = (ac[:, :64, 0] >= 0.5).float().sum(1) * 2 - 1
    return {"corr_az": round(float(az.median()), 2), "corr_range": round(float(rg.median()), 2),
            "mean": round(float(x.mean()), 2), "p995": round(float(torch.quantile(x[:64].flatten(), 0.995)), 1)}


def hist(x: torch.Tensor) -> np.ndarray:
    h = torch.bincount(x.flatten().long().cpu(), minlength=256).double()
    return (h / h.sum()).numpy()


def w1(p, q):
    return float(np.abs(np.cumsum(p) - np.cumsum(q)).sum())


class Feat:
    def __init__(self):
        import torchvision
        m = torchvision.models.resnet18()
        m.load_state_dict(torch.load(glob.glob(os.path.join(torch.hub.get_dir(), "checkpoints", "resnet18-*.pth"))[0]))
        m.fc = torch.nn.Identity()
        self.m = m.eval().to(dev)
        self.mu = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        self.sd = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    @torch.no_grad()
    def __call__(self, fans: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(fans), 64):
            x = torch.from_numpy(fans[i:i + 64]).to(dev).float()[:, None] / 255
            x = F.interpolate(x, size=(224, 400), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
            out.append(self.m((x - self.mu) / self.sd).double().cpu())
        return torch.cat(out).numpy()


def fid(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


def prec_recall(sim, real, k=3):
    """Improved precision (sim frames inside the real manifold) and recall (real frames inside the sim manifold)."""
    a, b = torch.from_numpy(sim).float().to(dev), torch.from_numpy(real).float().to(dev)
    ra = torch.cdist(a, a).kthvalue(k + 1, 1).values
    rb = torch.cdist(b, b).kthvalue(k + 1, 1).values
    dab = torch.cdist(a, b)
    prec = (dab <= rb[None]).any(1).float().mean()
    rec = (dab.T <= ra[None]).any(1).float().mean()
    return round(float(prec), 3), round(float(rec), 3)


def kid(a, b, n=200, reps=50, rng=np.random.default_rng(0)):
    d = a.shape[1]
    k = lambda x, y: (x @ y.T / d + 1) ** 3  # noqa: E731
    vals = []
    for _ in range(reps):
        x, y = a[rng.choice(len(a), n, False)], b[rng.choice(len(b), n, False)]
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        vals.append((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


# ------------------------------------------------------------------------------------------------ rendering
def render(var: str, d: dict, idx: torch.Tensor, gen: torch.Generator, fixed: bool = False) -> torch.Tensor:
    """(n, nr, na) image in [0, 1] of the dump frames idx under a variant; ``fixed`` uses the randomization centres.
    "fit:k=v,..." is a fixed calibration candidate: gain, noise, gamma, vol, streak as in ours_fit, echo / tgt [dB] on the
    scene's / the target's reflectivity (tgt defaults to echo), tvg (TVG exponent)."""
    fit = dict(gain=14.0, noise=-56.0, gamma=0.55, vol=-35.0, streak=2.0, echo=0.0, tvg=2.0)
    abl: set = set()  # "fit:...,abl=speckle+beam": stages of the image formation left out (component study)
    if var.startswith("fit:"):
        kv = dict(x.split("=") for x in var[4:].split(",") if x)
        abl = set(filter(None, kv.pop("abl", "").split("+")))
        fit.update({k: float(v) for k, v in kv.items()})
    fit.setdefault("tgt", fit["echo"])
    base = dict(BASE)
    if "elev" in abl:  # no elevation beam pattern: every ray within the rendered elevation weighs the same
        base["vfov"] = 1.0e4
    if "footprint" in abl:  # every ray binned at its centre range only
        base.update(footprint_samples=1, footprint_max=0.0)
    if "sidelobe" in abl:  # azimuth response: the main lobe only
        base["sidelobe_db"] = -200.0
    cfg = SonarCfg(**base, model="oceansim" if var == "oceansim" else "physical", tvg_exp=fit["tvg"])
    if var not in SONARS:
        SONARS[var] = ImagingSonar(cfg, dev)
        SONARS[var].ablate = abl
    son = SONARS[var]
    n = len(idx)
    dist = d["dist"][idx].to(dev).float()[..., None]
    normals = d["normals"][idx].to(dev).float()
    refl = d["refl"][idx].to(dev).float()
    quat = d["quat"][idx].to(dev).float()
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev, generator=gen) if not fixed else torch.full((n,), (lo + hi) / 2, device=dev)  # noqa: E731
    if var == "oceansim":
        return son(dist, normals, refl, quat, generator=gen)
    full = lambda v: torch.full((n,), float(v), device=dev)  # noqa: E731
    if var == "noreverb":
        return son(dist, normals, refl, quat, generator=gen, gain_db=full(14), noise_db=full(-56), gamma=full(0.7))
    if var == "ours_fit":  # the RGBS50 fit (gamma 0.55, volume -35 dB, streak 2.0) on the UATD gain / noise
        return son(dist, normals, refl, quat, generator=gen, gain_db=full(14), noise_db=full(-56), gamma=full(0.55),
                   volume_db=full(-35), streak=full(2.0))
    if var.startswith("fit:"):
        g = torch.where(d["tgt"][idx].to(dev), 10 ** (fit["tgt"] / 10), 10 ** (fit["echo"] / 10))
        return son(dist, normals, refl * g, quat, generator=gen, gain_db=full(fit["gain"]),
                   noise_db=full(fit["noise"]), gamma=full(fit["gamma"]),
                   volume_db=None if "reverb" in abl else full(fit["vol"]), streak=full(0.0 if "streak" in abl else fit["streak"]))
    kw = dict(gain_db=u(*S.sonar_gain_db), noise_db=u(*S.sonar_noise_db), gamma=u(*S.sonar_gamma), volume_db=u(*S.sonar_volume_db),
              streak=u(*S.sonar_streak))
    if var == "ours":
        return son(dist, normals, refl, quat, generator=gen, **kw)
    tgt = d["tgt"][idx].to(dev)
    scint = 0.0 if fixed else S.s2r_scint_db * torch.randn(n, device=dev, generator=gen)
    t_db, s_db = u(*S.s2r_target_db) + scint, u(*S.s2r_scene_db)
    refl = refl * torch.where(tgt, (10 ** (t_db / 10))[:, None, None], (10 ** (s_db / 10))[:, None, None])
    on = (torch.rand(n, device=dev, generator=gen) < S.s2r_multipath_p) if not fixed else torch.ones(n, dtype=torch.bool, device=dev)
    src = torch.rand(n, device=dev, generator=gen) < 0.5
    h = torch.where(src, d["up"][idx].to(dev), d["down"][idx].to(dev)).clamp_min(0.05)
    art = {"beam_width": u(*S.s2r_beam_width), "sidelobe_db": u(*S.s2r_sidelobe_db), "pulse_res": u(*S.s2r_pulse_res),
           "ghost_h": torch.where(on, h, torch.zeros_like(h)), "ghost_db": u(*S.s2r_multipath_db), "near_r0": u(*S.s2r_near_r0),
           "ringdown_db": u(*S.s2r_ringdown_db), "ringdown_range": u(*S.s2r_ringdown_range), "ring_p": u(*S.s2r_ring_p),
           "ring_db": u(*S.s2r_ring_db), "looks": u(*S.s2r_looks)}
    return son(dist, normals, refl, quat, generator=gen, art=art, **kw)


SONARS: dict = {}


def main():
    torch.manual_seed(args.seed)
    d = {}
    for p in args.dump:
        x = torch.load(p, weights_only=False)
        for k, v in x.items():
            if torch.is_tensor(v):
                d.setdefault(k, []).append(v)
    d = {k: torch.cat(v) for k, v in d.items()}
    N = d["dist"].shape[0]
    print(f"[calib] {N} sim frames", flush=True)
    # real
    random.seed(args.seed)
    seqs = sorted(s for s in glob.glob(args.rgbs50 + "/*") if not s.endswith(".xls"))
    files = []
    for s in seqs:
        fs = sorted(glob.glob(s + "/sonar/img/*.jpg"))
        files += random.sample(fs, min(len(fs), max(1, args.n_real // len(seqs) + 1)))
    files = random.sample(files, min(args.n_real, len(files)))
    real_fan = np.stack([np.asarray(Image.open(f).convert("L").resize((912, H_FAN)), dtype=np.uint8) for f in files])
    rp = np.load(args.real_polar)["img"][:, 0]
    real_pol = torch.from_numpy(rp[np.random.default_rng(args.seed).choice(len(rp), min(len(rp), args.n_real), False)])
    feat = Feat()
    f_real = feat(real_fan)
    res = {"real": {"fan": fan_stats(real_fan), "polar": polar_stats(real_pol)}}
    if args.contrast:
        pairs, by_cat, gts = [], {}, {}
        for f, im in zip(files, real_fan):
            seq = f.split("/sonar/img/")[0]
            gt = gts.setdefault(seq, read_gt(seq + "/sonar/groundtruth.txt"))
            k = int(f.rsplit("/", 1)[1][:-4]) - 1
            if k >= len(gt) or gt[k][2] <= 0 or gt[k][3] <= 0:
                continue
            W, H = Image.open(f).size
            x, y, w, h = gt[k]
            c = box_contrast(im, (x * 912 / W, y * H_FAN / H, w * 912 / W, h * H_FAN / H))
            if c is not None:
                pairs.append(c)
                by_cat.setdefault(seq.rsplit("/", 1)[1].rstrip("0123456789"), []).append(c)
        res["real"]["contrast"] = contrast_stats(pairs)
        res["real"]["contrast_by_category"] = {k: contrast_stats(v) for k, v in sorted(by_cat.items())}
        print(f"[calib] real contrast: {json.dumps(res['real']['contrast'])}", flush=True)
    h_real = hist(real_pol)
    cfg = SonarCfg(**BASE)
    sheets = {"real": real_fan[:6]}
    figs = {}
    for var in args.variants:
        gen = torch.Generator(device=dev)
        gen.manual_seed(args.seed)
        fans, pols = [], []
        for i in range(0, N, 64):
            idx = torch.arange(i, min(N, i + 64))
            img = render(var, d, idx, gen)
            fans.append((fan_image(img, cfg, H_FAN).clamp(0, 1) * 255).round().byte().cpu())
            pols.append((F.adaptive_avg_pool2d(img[:, None], S.sonar_out)[:, 0].clamp(0, 1) * 255).round().byte().cpu())
        fans, pols = torch.cat(fans).numpy(), torch.cat(pols)
        if args.contrast:  # the same render without the target (same random draws): its footprint = where it adds echo
            d_nt = dict(d, refl=d["refl"] * (~d["tgt"].bool()).to(d["refl"].dtype))
            gen.manual_seed(args.seed)
            pairs = []
            for i in range(0, N, 64):
                idx = torch.arange(i, min(N, i + 64))
                nt = (fan_image(render(var, d_nt, idx, gen), cfg, H_FAN).clamp(0, 1) * 255).round().byte().cpu().numpy()
                for j, k in enumerate(idx.tolist()):
                    ys, xs = np.nonzero((fans[k].astype(np.int16) - nt[j]) > 10)
                    if len(ys) >= 10:
                        c = box_contrast(fans[k], (xs.min(), ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()))
                        if c is not None:
                            pairs.append(c)
        f_sim = feat(fans)
        r = {"fan": fan_stats(fans), "polar": polar_stats(pols), "w1_polar": round(w1(hist(pols), h_real), 3),
             "fid": round(fid(f_sim, f_real), 2)}
        r["kid"] = [round(v * 1e3, 3) for v in kid(f_sim, f_real)]  # x 1e-3
        r["prec_recall"] = prec_recall(f_sim, f_real)
        if args.contrast:
            r["contrast"] = contrast_stats(pairs)
        res[var] = r
        sheets[var] = fans[:6]
        print(f"[calib] {var}: {json.dumps(r)}", flush=True)
        if args.fig_frames:
            idx = torch.tensor([int(v) for v in args.fig_frames.split(",")])
            g2 = torch.Generator(device=dev)
            g2.manual_seed(args.seed + 1)
            figs[var] = (fan_image(render(var, d, idx, g2, fixed=True), cfg, H_FAN).clamp(0, 1) * 255).round().byte().cpu().numpy()
    print(f"[calib] real: {json.dumps(res['real'])}", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    if args.sheet:
        rows = [np.concatenate(list(v), 1) for v in sheets.values()]
        Image.fromarray(np.concatenate(rows, 0)).resize((6 * 456, len(rows) * 252)).save(args.sheet)
    if figs:
        np.savez_compressed(args.out.replace(".json", "_figs.npz"), real=real_fan[:12], **figs)


if __name__ == "__main__":
    main()
