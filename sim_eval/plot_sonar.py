"""Render saved sonar frames as a contact sheet of fan images.

Accepts OceanSim maps (range_bins, azimuth_bins, 3) = (x, y, intensity) and HoloOcean ImagingSonar frames
(range_bins, azimuth_bins) of intensity, whose geometry comes from --range_min/--range_max/--fov.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--out", default=None)
    p.add_argument("--title", default=None)
    p.add_argument("--range_min", type=float, default=1.0)
    p.add_argument("--range_max", type=float, default=10.0)
    p.add_argument("--fov", type=float, default=120.0)
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.dir, "meta.json")))
    frames = meta["frames"] or [{"name": os.path.basename(f)[:-4]} for f in sorted(glob.glob(os.path.join(args.dir, "*.npy")))]
    ranges = sorted({f["range"] for f in frames})
    bearings = sorted({f["bearing"] for f in frames})
    fig, axes = plt.subplots(len(ranges), len(bearings), figsize=(3 * len(bearings), 2.6 * len(ranges)), squeeze=False)
    for f in frames:
        sm = np.load(os.path.join(args.dir, f["name"] + ".npy"))
        ax = axes[ranges.index(f["range"])][bearings.index(f["bearing"])]
        if sm.ndim == 3:
            # OceanSim: x = right of the sonar, y = forward (azimuth measured from the right-hand side).
            x, y, val = sm[..., 0], sm[..., 1], sm[..., 2]
        else:
            # HoloOcean: rows = range bins (near to far), columns = azimuth bins (left to right, +az = left).
            r = np.linspace(args.range_min, args.range_max, sm.shape[0])
            az = np.deg2rad(np.linspace(args.fov / 2, -args.fov / 2, sm.shape[1]))
            R, A = np.meshgrid(r, az, indexing="ij")
            x, y, val = R * np.sin(A), R * np.cos(A), sm / max(float(sm.max()), 1e-6)  # x = right of the sonar
        ax.scatter(x.ravel(), y.ravel(), c=val.ravel(), s=0.3, cmap="gray", vmin=0, vmax=1)
        ax.set_aspect("equal")
        ax.set_facecolor("black")
        ax.set_title(f"target r={f['range']:.0f}m b={f['bearing']:+.0f}°", fontsize=8)
        ax.tick_params(labelsize=6)
    a = meta["args"]
    default_title = (
        f"OceanSim imaging sonar (MHL tank) tilt={a['tilt_deg']}° hori_res={a['hori_res']} noise={a['noise']}"
        if "tilt_deg" in a else "HoloOcean 2.0 ImagingSonar (SimpleUnderwater)"
    )
    fig.suptitle(args.title or default_title)
    fig.tight_layout()
    out = args.out or os.path.join(args.dir, "contact_sheet.png")
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
