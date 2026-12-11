"""Distance fields of scene colliders, for spawn checks, the target planner, privileged observations and cheap
collision queries.

``build_esdf`` opens a generated scene USD, collects the world-space surface of every prim with a CollisionAPI
(meshes, and implicit spheres / cubes / cylinders), samples it densely, marks surface voxels and runs a Euclidean
distance transform. The result is an unsigned distance to the nearest collider surface (inside thick walls is not
negative; vehicles never get there because the colliders stop them), clipped at ``clip`` metres and stored as float16
next to the scene: ``<scene>_esdf.npz`` with ``dist (Z, Y, X)``, ``origin`` (x, y, z of voxel [0, 0, 0] centre), ``res``.
"""

from __future__ import annotations

import math
import os

import numpy as np


def _world_triangles(usd_path: str) -> np.ndarray:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    cache = UsdGeom.XformCache()
    tris = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)  # row-vector convention: p' = p @ M
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=np.int64)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int64)
            if len(pts) == 0 or len(counts) == 0:
                continue
            faces, k = [], 0
            for c in counts:  # fan triangulation
                f = idx[k:k + c]
                faces += [[f[0], f[j], f[j + 1]] for j in range(1, c - 1)]
                k += c
            if not faces:
                continue
            local = pts[np.asarray(faces, dtype=np.int64)]
        elif prim.IsA(UsdGeom.Sphere):
            r = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
            local = _sphere_tris(r)
        elif prim.IsA(UsdGeom.Cube):
            s = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            local = _box_tris(s, s, s)
        elif prim.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(prim)
            local = _cyl_tris(c.GetRadiusAttr().Get(), c.GetHeightAttr().Get(), c.GetAxisAttr().Get())
        else:
            continue
        hom = np.concatenate([local, np.ones(local.shape[:2] + (1,))], -1)
        tris.append((hom @ M)[..., :3])
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def _sphere_tris(r, n=12):
    th, ph = np.linspace(0, math.pi, n), np.linspace(0, 2 * math.pi, 2 * n)
    P = np.stack(np.meshgrid(th, ph, indexing="ij"), -1)
    V = r * np.stack([np.sin(P[..., 0]) * np.cos(P[..., 1]), np.sin(P[..., 0]) * np.sin(P[..., 1]), np.cos(P[..., 0])], -1)
    a, b, c, d = V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], -2).reshape(-1, 3, 3), np.stack([a, c, d], -2).reshape(-1, 3, 3)])


def _box_tris(hx, hy, hz):
    c = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    q = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return np.array([[c[a], c[b], c[d]] for a, b, cc, d in q] + [[c[b], c[cc], c[d]] for a, b, cc, d in q])


def _cyl_tris(r, h, axis, n=16):
    th = np.linspace(0, 2 * math.pi, n + 1)
    ring = np.stack([r * np.cos(th), r * np.sin(th)], -1)
    lo, hi = np.c_[ring, np.full(n + 1, -h / 2)], np.c_[ring, np.full(n + 1, h / 2)]
    t = [[lo[i], lo[i + 1], hi[i + 1]] for i in range(n)] + [[lo[i], hi[i + 1], hi[i]] for i in range(n)]
    t += [[np.array([0, 0, -h / 2]), lo[i], lo[i + 1]] for i in range(n)] + [[np.array([0, 0, h / 2]), hi[i], hi[i + 1]] for i in range(n)]
    t = np.asarray(t)
    perm = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[axis]
    return t[..., perm]


def _sample_surface(tris: np.ndarray, step: float) -> np.ndarray:
    """Points on every triangle with spacing <= step (barycentric lattice, grouped by lattice size)."""
    e = np.linalg.norm(tris[:, [1, 2, 0]] - tris, axis=-1).max(1)
    n = np.maximum(1, np.ceil(e / step)).astype(int)
    out = []
    for k in np.unique(n):
        sel = tris[n == k]
        ij = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)], dtype=np.float64) / k
        w = np.c_[1 - ij.sum(1), ij]  # (P, 3) barycentric
        out.append(np.einsum("pk,tkd->tpd", w, sel).reshape(-1, 3))
    return np.concatenate(out) if out else np.zeros((0, 3))


def build_esdf(usd_path: str, res: float | None = None, pad: float = 1.0, z_top: float | None = None,
               clip: float = 4.0, max_voxels: float = 8e6, tris: np.ndarray | None = None) -> dict:
    """``tris`` (T, 3, 3) overrides the colliders read from the USD (e.g. the convex hull PhysX will use)."""
    from scipy.ndimage import distance_transform_edt

    tris = _world_triangles(usd_path) if tris is None else tris
    lo, hi = tris.reshape(-1, 3).min(0) - pad, tris.reshape(-1, 3).max(0) + pad
    if z_top is not None:
        hi[2] = max(hi[2], z_top)
    if res is None:  # finest of 0.1 / 0.2 / 0.4 m that fits the voxel budget
        vol = float(np.prod(hi - lo))
        res = next((r for r in (0.1, 0.2, 0.4) if vol / r**3 <= max_voxels), 0.4)
    shape = np.ceil((hi - lo) / res).astype(int) + 1
    pts = _sample_surface(tris, 0.5 * res)
    ijk = np.clip(np.round((pts - lo) / res).astype(int), 0, shape - 1)
    occ = np.zeros(shape[::-1], dtype=bool)  # (Z, Y, X)
    occ[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = True
    dist = np.minimum(distance_transform_edt(~occ) * res, clip).astype(np.float16)
    return {"dist": dist, "origin": lo.astype(np.float32), "res": np.float32(res), "num_triangles": len(tris)}


def save_esdf(usd_path: str, **kw) -> str:
    e = build_esdf(usd_path, **kw)
    out = os.path.splitext(usd_path)[0] + "_esdf.npz"
    np.savez_compressed(out, **e)
    return out


def load_esdf(scene_path: str) -> dict:
    d = np.load(os.path.splitext(scene_path)[0] + "_esdf.npz")
    return {k: d[k] for k in d.files}


def query(esdf: dict, p: np.ndarray) -> np.ndarray:
    """Nearest-voxel distance at world points (N, 3) (outside the grid: clip value)."""
    ijk = np.round((p - esdf["origin"]) / esdf["res"]).astype(int)
    shp = np.array(esdf["dist"].shape[::-1])
    inside = np.all((ijk >= 0) & (ijk < shp), axis=1)
    out = np.full(len(p), float(esdf["dist"].max()), dtype=np.float32)
    ii = ijk[inside]
    out[inside] = esdf["dist"][ii[:, 2], ii[:, 1], ii[:, 0]]
    return out
