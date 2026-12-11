"""Plot one episode from record_video.py --panels output."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="envN/log.npz")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.record, allow_pickle=False) as data:
        cols = data["cols"].tolist()
        log = data["log"]
        rows = log[log[:, cols.index("ep")] == args.episode]
        if not len(rows):
            parser.error(f"episode {args.episode} is absent from {args.record}")
        time = (rows[:, cols.index("t")] - rows[0, cols.index("t")]) * float(data["step_dt"])

    fig, (plan, profile) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for label, axes, color, style in [
        ("Tracker", ("x", "y", "z"), "#146a84", "-"),
        ("Target", ("gx", "gy", "gz"), "#ae531d", "--"),
    ]:
        x, y, z = rows[:, [cols.index(c) for c in axes]].T
        plan.plot(x, y, style, color=color, lw=1.8, label=label)
        plan.scatter(x[0], y[0], s=36, color=color, zorder=4)
        profile.plot(time, z, style, color=color, lw=1.8)
    plan.set(xlabel="World x (m)", ylabel="World y (m)", title="Overhead path")
    plan.set_aspect("equal", adjustable="datalim")
    plan.legend(frameon=False)
    profile.set(xlabel="Elapsed time (s)", ylabel="World z (m)", title="Vertical motion")
    for ax in (plan, profile):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
