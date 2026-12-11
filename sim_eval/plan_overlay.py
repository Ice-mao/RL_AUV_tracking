"""Planned-trajectory overlays for action-chunk students (numpy / PIL only, no simulator).

record_video.py --fpv_res W H dumps, every --plan_every steps, the clean views env*/plan/raw_{fpv,near,chase}_<t>.jpg
and the world-frame plans env*/plan/raw_<t>.npz (the executed chunk integrated into points and headings, the chunks
generated from noise, the tracker and target poses, the cameras). This module draws them:

* first person (fpv): frames of the vehicle's cross-section at the future camera poses every 0.5 s, corners joined
  (a "tunnel in the sky"): the plan's turns and climbs as the corridor's bend;
* third person (near, chase): the executed plan as a perspective-correct tube with a dot every 0.5 s and the sampled
  plans as thin lines, lifted above the hull (the plan is often shorter than the vehicle).

    python sim_eval/plan_overlay.py <record_video out_dir> [--frames env1:120 ...] [--out <dir>] [--video]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw

GREEN = (27, 200, 140)
SAMPLE = (255, 214, 102)
BODY = np.array([0.24, 0.30, 0.14])  # half extents of the vehicle [m]


def quat_to_rot(q):
    """xyzw -> body-to-world."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_rpy(rpy_deg):
    r, p, y = (math.radians(v) for v in rpy_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def to_cam(p, pt, cam):
    """World points (..., 3) -> the frame of a camera fixed to the tracker (cam = (body position, rpy [deg], hfov);
    Isaac's world convention: x along the optical axis, y left, z up)."""
    b = (p - pt[:3]) @ quat_to_rot(pt[3:7])
    return (b - np.array(cam[0])) @ rot_rpy(cam[1])


def clip_seg(a, b, near):
    """The part of segment a-b in front of the plane x = near (None if none)."""
    ia, ib = a[0] >= near, b[0] >= near
    if ia and ib:
        return a, b
    if not ia and not ib:
        return None
    c = a + (b - a) * (near - a[0]) / (b[0] - a[0])
    return (c, b) if ib else (a, c)


class Layer:
    """A supersampled RGBA overlay with the camera's pinhole projection."""

    def __init__(self, img, hfov, ss=3):
        self.img, self.ss = img, ss
        self.W, self.H = img.size
        self.f = (self.W / 2) / math.tan(math.radians(hfov) / 2)
        self.im = Image.new("RGBA", (self.W * ss, self.H * ss), (0, 0, 0, 0))
        self.dr = ImageDraw.Draw(self.im)

    def px(self, c):
        return (self.ss * (self.W / 2 - self.f * c[1] / c[0]), self.ss * (self.H / 2 - self.f * c[2] / c[0]))

    def width(self, size, depth, near):
        """Pixels (supersampled) spanned by `size` metres at `depth`."""
        return self.f * size / max(depth, near) * self.ss

    def compose(self):
        lay = self.im.resize((self.W, self.H), Image.LANCZOS)
        return Image.alpha_composite(self.img.convert("RGBA"), lay).convert("RGB")


def future_cams(d, cam):
    """World positions and camera-to-world rotations of the camera at the plan's future poses (today's roll and pitch,
    the plan's heading)."""
    R = quat_to_rot(d["pt"][3:7])
    yaw0 = math.atan2(R[1, 0], R[0, 0])
    Rc = rot_rpy(cam[1])
    out = []
    for p, psi in zip(d["pts"], d["psi"]):
        dz = psi - yaw0
        Rk = np.array([[math.cos(dz), -math.sin(dz), 0], [math.sin(dz), math.cos(dz), 0], [0, 0, 1]]) @ R
        out.append((p + Rk @ np.array(cam[0]), Rk @ Rc))
    return out


def draw_tunnel(img, cam, d, size=(0.5, 0.3), every=5, near=0.15, min_depth=0.35):
    """First person: the vehicle's cross-section (size, width x height [m]) at the future camera poses every `every`
    steps, corners joined; frames nearer than min_depth (the plan is then still inside the vehicle) are left out."""
    L = Layer(img, cam[2])
    hw, hh = size[0] / 2, size[1] / 2
    corners = np.array([[0, hw, hh], [0, -hw, hh], [0, -hw, -hh], [0, hw, -hh]])
    frames = []
    for pos, Rw in future_cams(d, cam)[every::every]:
        c = to_cam(pos + corners @ Rw.T, d["pt"], cam)
        if c[:, 0].mean() >= min_depth:
            frames.append(c)
    n = len(frames)
    for j in range(1, n):
        for q in range(4):
            seg = clip_seg(frames[j - 1][q], frames[j][q], near)
            if seg is not None:
                L.dr.line([L.px(seg[0]), L.px(seg[1])], fill=(*GREEN, 140), width=2 * L.ss)
    for j, c in enumerate(frames):
        u = j / max(n - 1, 1)
        al = int(250 - 120 * u)
        for q in range(4):
            seg = clip_seg(c[q], c[(q + 1) % 4], near)
            if seg is not None:
                xy = [L.px(seg[0]), L.px(seg[1])]
                L.dr.line(xy, fill=(255, 255, 255, al), width=int((5 - 2 * u) * L.ss) + L.ss)
                L.dr.line(xy, fill=(*GREEN, al), width=int((3 - 1.5 * u) * L.ss) + L.ss)
    return L.compose()


def _densify(path, n=8):
    a, b = path[:-1], path[1:]
    s = np.linspace(0, 1, n, endpoint=False)[None, :, None]
    return np.concatenate([(a[:, None] + (b - a)[:, None] * s).reshape(-1, 3), path[-1:]], 0)


def draw_tube(img, cam, d, lift=0.17, radius=0.03, every=5, n_smp=8, near=0.1):
    """Third person: the executed plan as a tube fading with time, a dot every `every` steps, the sampled plans as thin
    lines; all `lift` metres above the path."""
    L = Layer(img, cam[2])
    pt, up = d["pt"], np.array([0.0, 0.0, lift])
    smp = d.get("smp")
    if smp is not None and n_smp:
        for s in smp[:n_smp]:
            c = to_cam(_densify(s + up), pt, cam)
            for a, b in zip(c[:-1], c[1:]):
                seg = clip_seg(a, b, near)
                if seg is not None:
                    w = max(L.width(0.7 * radius, 0.5 * (seg[0][0] + seg[1][0]), near), 1.5 * L.ss)
                    L.dr.line([L.px(seg[0]), L.px(seg[1])], fill=(*SAMPLE, 150), width=int(w))
    c = to_cam(_densify(d["pts"] + up), pt, cam)
    segs = [(k, s) for k in range(len(c) - 1) if (s := clip_seg(c[k], c[k + 1], near)) is not None]
    n = len(c)
    for k, (a, b) in segs:  # white outline
        L.dr.line([L.px(a), L.px(b)], fill=(255, 255, 255, 200), width=int(L.width(2 * radius, 0.5 * (a[0] + b[0]), near) + 3 * L.ss))
    for k, (a, b) in segs:
        w = L.width(2 * radius, 0.5 * (a[0] + b[0]), near)
        al = int(235 - 145 * k / max(n - 2, 1))
        L.dr.line([L.px(a), L.px(b)], fill=(*GREEN, al), width=max(int(w), 1))
        x, y = L.px(b)
        L.dr.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=(*GREEN, al))
    for p in (d["pts"] + up)[every::every]:
        q = to_cam(p, pt, cam)
        if q[0] >= near:
            r = L.ss * max(4.0, min(14.0, L.f * radius * 1.4 / q[0]))
            x, y = L.px(q)
            L.dr.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255), outline=(*GREEN, 255), width=2 * L.ss)
    return L.compose()


def load(root, env, t):
    d = dict(np.load(os.path.join(root, env, "plan", f"raw_{t:05d}.npz"), allow_pickle=True))
    d["smp"] = None if d["smp"].shape == () else d["smp"]
    d["cams"] = json.loads(str(d["cams"]))
    return d


def overlay(root, env, t, name, **kw):
    d = load(root, env, t)
    img = Image.open(os.path.join(root, env, "plan", f"raw_{name}_{t:05d}.jpg"))
    return draw_tunnel(img, d["cams"][name], d, **kw) if name == "fpv" else draw_tube(img, d["cams"][name], d, **kw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="record_video.py --out_dir")
    ap.add_argument("--out", default=None, help="default: <root>/overlay")
    ap.add_argument("--frames", nargs="*", default=None, help="envK:t ... (default: all dumped)")
    ap.add_argument("--views", nargs="*", default=["fpv", "near", "chase"])
    ap.add_argument("--video", action="store_true", help="also an mp4 per env and view (ffmpeg; plan_every 1 dumps)")
    ap.add_argument("--fps", type=int, default=10)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "overlay")
    if a.frames:
        jobs = [(s.split(":")[0], int(s.split(":")[1])) for s in a.frames]
    else:
        jobs = [(f.split(os.sep)[-3], int(f[-9:-4])) for f in sorted(glob.glob(os.path.join(a.root, "env*", "plan", "raw_*.npz")))]
    for env, t in jobs:
        os.makedirs(os.path.join(out, env), exist_ok=True)
        for name in a.views:
            overlay(a.root, env, t, name).save(os.path.join(out, env, f"{name}_{t:05d}.jpg"), quality=92)
    if a.video:
        for env in sorted({e for e, _ in jobs}):
            for name in a.views:
                files = sorted(glob.glob(os.path.join(out, env, f"{name}_*.jpg")))
                lst = os.path.join(out, env, f"{name}.txt")
                with open(lst, "w") as fh:
                    fh.writelines(f"file '{os.path.abspath(f)}'\nduration {1 / a.fps}\n" for f in files)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", "-r", str(a.fps), os.path.join(out, f"{env}_{name}.mp4")], check=True)
    print(f"[overlay] {len(jobs)} plan steps -> {out}")
