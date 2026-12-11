"""Background statistics of real Oculus-style fan images (RGBS50 sonar/img): fan mask from the mean image, then per
frame: background = fan pixels below the 98th percentile; median / p90 / mean, speckle contrast (std/mean in 9x9
windows), median by range (10 bands), central-streak ratio (mean of the 3 centre columns / mean of columns 10-40 px
away, same rows)."""
import glob, json, sys
import numpy as np
from PIL import Image
D = sys.argv[1]
seqs = sorted(d for d in glob.glob(D + "/*") if not d.endswith(".xls"))
frames = []
for s in seqs:
    fs = sorted(glob.glob(s + "/sonar/img/*.jpg"), key=lambda f: int(f.split("/")[-1][:-4]))
    frames += fs[:: max(1, len(fs) // 6)][:6]
imgs = np.stack([np.asarray(Image.open(f).convert("L").resize((912, 503)), dtype=np.float32) for f in frames])
mean = imgs.mean(0)
apex, R, HALF = (455.5, 502.0), 500.0, 65.0  # fan geometry read off the mean image (130 deg fan)
yy, xx = np.mgrid[:503, :912]
rr = np.hypot(xx - apex[0], yy - apex[1]) / R
ang = np.degrees(np.arctan2(xx - apex[0], apex[1] - yy))
fan = (np.abs(ang) < HALF - 2) & (rr > 0.08) & (rr < 0.97)
out = {"frames": len(frames), "outside_fan_median": float(np.median(imgs[:, (rr > 1.05)]))}
st = {"median": [], "p90": [], "mean": [], "contrast": [], "streak": [], "zero_frac": []}
prof = []
from numpy.lib.stride_tricks import sliding_window_view
for im in imgs:
    v = im[fan]
    thr = np.percentile(v, 98)
    bg = fan & (im < thr)
    b = im[bg]
    st["median"].append(np.median(b)); st["p90"].append(np.percentile(b, 90)); st["mean"].append(b.mean())
    st["zero_frac"].append(float((b < 1).mean()))
    w = sliding_window_view(np.where(bg, im, np.nan), (9, 9))[::9, ::9]
    m, sd = np.nanmean(w, (-1, -2)), np.nanstd(w, (-1, -2))
    ok = (m > 2) & np.isfinite(sd)
    st["contrast"].append(float(np.median(sd[ok] / m[ok])) if ok.any() else np.nan)
    cx = int(round(apex[0]))
    rows = (rr[:, cx] > 0.15) & (rr[:, cx] < 0.95)
    c = im[rows, cx - 1: cx + 2].mean()
    side = np.concatenate([im[rows, cx - 40: cx - 10], im[rows, cx + 10: cx + 40]], 1).mean()
    st["streak"].append(float(c / max(side, 1e-3)))
    prof.append([float(np.median(im[bg & (rr >= a) & (rr < a + 0.09)])) for a in np.arange(0.08, 0.97, 0.089)])
out.update({k: [float(np.nanmedian(v)), float(np.nanpercentile(v, 10)), float(np.nanpercentile(v, 90))] for k, v in st.items()})
out["range_profile_median"] = np.median(np.array(prof), 0).round(1).tolist()
print(json.dumps(out, indent=1))
Image.fromarray(np.clip(mean * 3, 0, 255).astype(np.uint8)).save("/tmp/rgbs50_sonar_mean.png")
