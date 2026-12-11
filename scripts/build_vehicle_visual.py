"""BlueROV2 Heavy visual for the student env's cameras: the bluerov2_gz Heavy mesh (clydemcqueen/bluerov2_gz,
bluerov2_heavy.dae: 168k triangles in 44 pieces with the Blue Robotics CAD colours; dark-grey frame, light-blue
buoyancy foam, white dome, black thrusters, as on the lab vehicle) converted to USD in metres (the DAE is in inches:
scale 0.0254; the SDF's 0.025 is 1.6 % small). Faces are grouped by colour into one mesh + UsdPreviewSurface each,
optionally decimated per group (--tris; 0 keeps the full mesh). The T200 propellers can be baked in at the thruster
poses of the gz model (--props).

    python scripts/build_vehicle_visual.py --src .../bluerov2_heavy.dae --out $UTD_SIM_ROOT/assets_light/BROV_gz_heavy.usda

Replaces the earlier light visual (BROV_light_20k.usda: the OceanSim CAD decimated into one grey material).
"""

from __future__ import annotations

import argparse
import collections
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the repository (utracker.paths)
from utracker import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=paths.sim("assets_light", "bluerov2_heavy.dae"))
ap.add_argument("--out", required=True)
ap.add_argument("--scale", type=float, default=0.0254)
ap.add_argument("--tris", type=int, default=0, help="total triangle budget (0: no decimation)")
ap.add_argument("--min_tris", type=int, default=60, help="per colour group when decimating")
ap.add_argument("--props", action="store_true", help="bake the 8 T200 propellers in (t200_cw/ccw_prop.dae next to --src)")
ap.add_argument("--crease_deg", type=float, default=35.0)
args = ap.parse_args()

import trimesh  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt  # noqa: E402

# bluerov2_gz models/bluerov2_heavy/model.sdf: per thruster the link pose and the prop visual pose (x y z roll pitch
# yaw) and the propeller handedness
THRUSTERS = [((0.14, -0.092, 0.0, -1.571, 1.571, -0.785), (-1.571, 0, 0), "ccw"),
             ((0.14, 0.092, 0.0, -1.571, 1.571, -2.356), (-1.571, 0, 0), "ccw"),
             ((-0.14, -0.092, 0.0, -1.571, 1.571, 0.785), (1.571, 0, 0), "cw"),
             ((-0.14, 0.092, 0.0, -1.571, 1.571, 2.356), (1.571, 0, 0), "cw"),
             ((0.118, -0.215, 0.064, 0, 0, 0), (-1.571, 0, 1.571), "ccw"),
             ((0.118, 0.215, 0.064, 0, 0, 0), (1.571, 0, 1.571), "cw"),
             ((-0.118, -0.215, 0.064, 0, 0, 0), (1.571, 0, 1.571), "cw"),
             ((-0.118, 0.215, 0.064, 0, 0, 0), (-1.571, 0, 1.571), "ccw")]


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def pieces(path, scale, T=np.eye(4)):
    """(vertices (n, 3) in metres, faces, rgb) per mesh piece of a DAE, with its scene transform."""
    sc = trimesh.load(path, force="scene")
    for g in sc.dump(concatenate=False):
        m = getattr(g.visual, "material", None)
        rgb = tuple(np.round(np.array(m.main_color[:3]) / 255.0, 3)) if m is not None else (0.5, 0.5, 0.5)
        v = np.asarray(g.vertices) * scale
        v = v @ T[:3, :3].T + T[:3, 3]
        yield v, np.asarray(g.faces), rgb


def main():
    groups = collections.defaultdict(list)
    for v, f, rgb in pieces(args.src, args.scale):
        groups[rgb].append((v, f))
    if args.props:
        d = os.path.dirname(args.src)
        for (x, y, z, r, p, yw), vis_rpy, kind in THRUSTERS:
            T = np.eye(4)
            T[:3, :3] = rpy_matrix(r, p, yw) @ rpy_matrix(*vis_rpy)
            T[:3, 3] = (x, y, z)
            for v, f, rgb in pieces(os.path.join(d, f"t200_{kind}_prop.dae"), 1.0, T):
                groups[(0.06, 0.06, 0.06)].append((v, f))  # black propellers
    merged = {}
    for rgb, parts in groups.items():
        off, V, Fs = 0, [], []
        for v, f in parts:
            V.append(v)
            Fs.append(f + off)
            off += len(v)
        merged[rgb] = (np.concatenate(V), np.concatenate(Fs))
    N = sum(len(f) for _, f in merged.values())
    stage = Usd.Stage.CreateNew(args.out) if not os.path.exists(args.out) else Usd.Stage.Open(args.out)
    stage.GetRootLayer().Clear()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/BlueROV")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/BlueROV/Looks")
    total = 0
    for gi, (rgb, (V, Fc)) in enumerate(sorted(merged.items(), key=lambda kv: -len(kv[1][1]))):
        if args.tris and len(Fc) > args.min_tris:
            import fast_simplification

            target = max(args.min_tris, round(args.tris * len(Fc) / N))
            if target < len(Fc):
                V, Fc = fast_simplification.simplify(V.astype(np.float32), Fc.astype(np.int64), 1.0 - target / len(Fc))
        tm = trimesh.Trimesh(V, Fc, process=True)
        tm = trimesh.graph.smooth_shade(tm, angle=np.radians(args.crease_deg))
        total += len(tm.faces)
        name = f"g{gi:02d}"
        m = UsdGeom.Mesh.Define(stage, f"/BlueROV/{name}")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(tm.vertices, dtype=np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tm.faces), 3, dtype=np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(tm.faces, dtype=np.int32).reshape(-1)))
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(tm.vertex_normals, dtype=np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.CreateDoubleSidedAttr(True)
        mat = UsdShade.Material.Define(stage, f"/BlueROV/Looks/{name}")
        sh = UsdShade.Shader.Define(stage, f"/BlueROV/Looks/{name}/PreviewSurface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
        # HDPE frame, foam, plastic: dielectric; the light greys (aluminium end caps, fasteners): metal
        grey = max(rgb) - min(rgb) < 0.03 and 0.55 < rgb[0] < 0.9
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35 if grey else 0.6)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.7 if grey else 0.0)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
        print(f"{name} colour {rgb} faces {len(Fc)} -> {len(tm.faces)}", flush=True)
    stage.GetRootLayer().Save()
    lo, hi = np.min([v.min(0) for v, _ in merged.values()], 0), np.max([v.max(0) for v, _ in merged.values()], 0)
    print(f"[visual] {args.src}: {N} -> {total} triangles in {len(merged)} colour meshes, extent {np.round(hi - lo, 3)} m -> {args.out}")


main()
