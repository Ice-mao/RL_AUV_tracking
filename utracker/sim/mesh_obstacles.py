"""Mesh obstacles (Poly Haven CC0 models) for the per-episode obstacle set: rocks, a concrete barrier, a tyre, a crate,
a log, a steel frame, an industrial pipe assembly.

``build`` turns each model into a self-contained obstacle USD next to a local distance field:
  <out>/<name>.usda       /Obstacle (defaultPrim): kinematic rigid body + mass, sonar 'reflectivity' label;
                          /Obstacle/Model references the cleaned model, scaled and re-centred on its bounding-box centre;
                          every mesh is a convex-decomposition collider
  <out>/<name>_esdf.npz   unsigned distance (Z, Y, X) to the colliders in the obstacle frame (utracker.sim.esdf)
  <out>/<name>.json       half extents of the bounding box, reflectivity
The env's ObstacleField samples these grids (trilinear inside, distance to the bounding box outside: a lower bound, safe
for sphere tracing). Run with the Isaac Sim python (pxr):  python -m utracker.sim.mesh_obstacles --out DIR
"""

from __future__ import annotations

import argparse
import json
import os

from utracker import paths

ASSET_ROOT = paths.sim("assets_scene", "polyhaven")
MESH_DIR = paths.sim("mesh_obstacles")
SDF_RES = 0.05

# name, theme/asset id, scale, sonar reflectivity, collider: "hull" = one convex hull per mesh part (compact shapes,
# pipe segments; the distance grid is built from those hulls so that it matches the colliders), "decomp" = convex
# decomposition limited to MAX_HULLS pieces (open structures; distance grid from the mesh). Collision shapes per env
# drive the PhysX cost at 16k envs: decomposing every part (~88 shapes/env) made the physics step 1.9x slower.
MESHES = (
    ("boulder", "wreck/boulder_01", 1.0, 1.00, "hull"),
    ("rock", "wreck/rock_07", 5.0, 1.00, "hull"),
    ("barrier", "harbor/concrete_road_barrier", 1.0, 1.00, "hull"),
    ("tyre", "harbor/old_tyre", 1.3, 0.40, "hull"),
    ("wood_crate", "harbor/wooden_crate_01", 1.5, 0.40, "hull"),
    ("log", "harbor/dead_tree_trunk", 1.0, 0.40, "hull"),
    ("frame", "lab/steel_frame_shelves_01", 1.0, 1.30, "decomp"),
    ("pipes", "dam/modular_industrial_pipes_01", 1.0, 1.20, "hull"),
)
MAX_HULLS = 6


def model_path(aid: str) -> str:
    return f"{ASSET_ROOT}/{aid}/{os.path.basename(aid)}_1k_clean.usdc"


def build_one(out_dir: str, name: str, aid: str, scale: float, refl: float, collider: str = "hull") -> dict:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    from .esdf import build_esdf
    from .scenes import set_reflectivity

    src = model_path(aid)
    m = Usd.Stage.Open(src)
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(m.GetPseudoRoot()).ComputeAlignedRange()
    centre, size = (bb.GetMin() + bb.GetMax()) / 2, bb.GetMax() - bb.GetMin()
    path = os.path.join(out_dir, f"{name}.usda")
    if os.path.exists(path):
        os.remove(path)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Obstacle").GetPrim()
    stage.SetDefaultPrim(root)
    model = UsdGeom.Xform.Define(stage, "/Obstacle/Model")
    model.GetPrim().GetReferences().AddReference(src)
    model.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    model.AddTranslateOp().Set(Gf.Vec3d(*(-centre)))  # applied first: centre the model, then scale about the origin
    for p in Usd.PrimRange(model.GetPrim()):
        if p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p)
            if collider == "hull":
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
                p.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                p.CreateAttribute("physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(64)
            else:
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexDecomposition")
                p.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
                p.CreateAttribute("physxConvexDecompositionCollision:maxConvexHulls", Sdf.ValueTypeNames.Int).Set(MAX_HULLS)
                p.CreateAttribute("physxConvexDecompositionCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(32)
    rb = UsdPhysics.RigidBodyAPI.Apply(root)
    rb.CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(20.0)
    set_reflectivity(root, refl)
    stage.GetRootLayer().Save()
    half = [float(s) * scale / 2 for s in size]
    import numpy as np

    tris = None
    if collider == "hull":  # one hull per mesh prim (PhysX hulls each collision mesh separately)
        from scipy.spatial import ConvexHull

        parts = []
        for v in _per_prim_points(path):
            h = ConvexHull(v)
            parts.append(v[h.simplices])
        tris = np.concatenate(parts)
    e = build_esdf(path, res=SDF_RES, pad=0.3, clip=2.0, tris=tris)

    np.savez_compressed(os.path.join(out_dir, f"{name}_esdf.npz"), **e)
    meta = {"name": name, "asset": aid, "scale": scale, "reflectivity": refl, "half": half, "collider": collider,
            "grid_shape": list(e["dist"].shape), "triangles": int(e["num_triangles"])}
    json.dump(meta, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1)
    return meta


def _per_prim_points(usd_path: str):
    """World-space vertices of each collision mesh prim separately (PhysX hulls each prim)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    import numpy as np

    stage = Usd.Stage.Open(usd_path)
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], dtype=np.float64)
        if len(pts) < 4:
            continue
        M = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        yield (np.c_[pts, np.ones(len(pts))] @ M)[:, :3]


def build(out_dir: str = MESH_DIR):
    os.makedirs(out_dir, exist_ok=True)
    for name, aid, scale, refl, collider in MESHES:
        meta = build_one(out_dir, name, aid, scale, refl, collider)
        print("[mesh]", json.dumps(meta), flush=True)


def load(out_dir: str = MESH_DIR):
    """(names, half extents (M, 3), reflectivity (M,), grids [(Z, Y, X) float32], origins [(3,)], res)."""
    import numpy as np

    names, halves, refl, grids, origins = [], [], [], [], []
    for name, _, _, r, _ in MESHES:
        meta = json.load(open(os.path.join(out_dir, f"{name}.json")))
        e = np.load(os.path.join(out_dir, f"{name}_esdf.npz"))
        names.append(name)
        halves.append(meta["half"])
        refl.append(r)
        grids.append(e["dist"].astype(np.float32))
        origins.append(e["origin"].astype(np.float32))
    return names, halves, refl, grids, origins, SDF_RES


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=MESH_DIR)
    build(ap.parse_args().out)
