"""Make a lightweight BlueROV USD for parallel RL: OceanSim's BROV_low.usd has 1.29 M triangles, 2251 materials and
9008 prims, which dominates scene build time and per-step scene sync when hundreds of envs each hold two vehicles.

Bakes the mesh transform, decimates with quadric error metrics (open3d), and writes one Mesh + one PreviewSurface
material under a default prim /BlueROV with the same frame as the original (meters, Z-up).

Usage: python make_light_brov.py <BROV_low.usd> <out.usda> [--faces 20000]
"""

from __future__ import annotations

import argparse

import numpy as np
import open3d as o3d
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


def load_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim()
    root_inv = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    verts, tris = [], []
    offset = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * root_inv
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        m = np.asarray(xf, dtype=np.float64)  # row-vector convention: p' = p @ M
        pts = np.c_[pts, np.ones(len(pts))] @ m
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        start = 0
        for c in counts:  # fan-triangulate polygons
            face = idx[start : start + c]
            for k in range(1, c - 1):
                tris.append((face[0] + offset, face[k] + offset, face[k + 1] + offset))
            start += c
        verts.append(pts[:, :3])
        offset += len(pts)
    return np.concatenate(verts), np.asarray(tris, dtype=np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--faces", type=int, default=20000)
    args = p.parse_args()

    v, f = load_mesh(args.src)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    mesh = mesh.remove_duplicated_vertices().remove_degenerate_triangles()
    light = mesh.simplify_quadric_decimation(target_number_of_triangles=args.faces)
    light.compute_vertex_normals()
    lv, lf = np.asarray(light.vertices), np.asarray(light.triangles)
    print(f"triangles {len(f)} -> {len(lf)}, vertices {len(v)} -> {len(lv)}; "
          f"extent src {v.min(0).round(3)}..{v.max(0).round(3)} dst {lv.min(0).round(3)}..{lv.max(0).round(3)}")

    stage = Usd.Stage.CreateNew(args.out)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/BlueROV")
    stage.SetDefaultPrim(root.GetPrim())
    um = UsdGeom.Mesh.Define(stage, "/BlueROV/Mesh")
    um.CreatePointsAttr([Gf.Vec3f(*x) for x in lv])
    um.CreateFaceVertexCountsAttr([3] * len(lf))
    um.CreateFaceVertexIndicesAttr(lf.reshape(-1).tolist())
    um.CreateNormalsAttr([Gf.Vec3f(*n) for n in np.asarray(light.vertex_normals)])
    um.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    um.CreateExtentAttr([Gf.Vec3f(*lv.min(0)), Gf.Vec3f(*lv.max(0))])
    um.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mat = UsdShade.Material.Define(stage, "/BlueROV/Looks/Body")
    sh = UsdShade.Shader.Define(stage, "/BlueROV/Looks/Body/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.38, 0.42))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(um.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
