"""Procedural underwater scenes (USD) for parallel tracking envs.

Each scene is a .usda plus a baked albedo: a 60 x 60 m seabed heightfield whose colour map is baked per scene (two
rotated/offset copies of a CC0 ambientCG texture blended by noise, patches of a second bottom type, low-frequency
brightness variation; no visible tiling) with the tiled normal/roughness maps for close-range detail; scattered
obstacles (noise-displaced boulders and pebbles, pipes, pier pillars, wreck crates) as UV-mapped meshes with concrete /
rusted-metal / fouled materials; and water-surface lighting. Every prim that
can return sonar energy carries a ``reflectivity`` semantic label (UsdSemantics.LabelsAPI), the property the
OceanSim-style sonar model reads. A sidecar JSON lists the obstacles (centre, footprint radius, height) for the task's
privileged collision checks / ESDF.

Run inside an environment that has OpenUSD (e.g. the isaac62 env):
    python -m utracker.sim.scenes --out_dir $UTD_SIM_ROOT/scenes --num 32 --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdSemantics, UsdShade, Vt

from utracker import paths

TEXTURE_ROOT = paths.sim("assets_scene", "textures", "ambientcg")
# ambientCG CC0 sets grouped by seabed type, with the sonar reflectivity range assumed for that bottom type.
SEABEDS = {
    "sand": (["Ground054", "Ground080", "Ground093C", "Ground079S"], (0.4, 0.7)),
    "mud": (["Ground109", "Ground087"], (0.2, 0.45)),
    "gravel": (["Gravel043", "Gravel023", "Ground111"], (0.6, 0.9)),
    "rock": (["Rock061", "Rock064", "Rock058", "Rocks022"], (0.9, 1.3)),
}
ROCK_TEXTURES = SEABEDS["rock"][0]
CONCRETE_TEXTURES = ["Concrete034", "Concrete022", "Concrete044B"]
METAL_TEXTURES = ["Rust004", "Metal049A", "CorrugatedSteel005"]
FOULING_TEXTURE = "Moss002"
TERRAINS = {  # terrain kind -> seabed types it is dressed with
    "flat": ["sand", "mud"],
    "ripples": ["sand"],
    "slope": ["gravel", "rock"],
    "channel": ["mud", "sand"],
    "mounds": ["gravel", "rock", "sand"],
}


def fbm(rng: np.random.Generator, n: int, octaves: int = 5, base: int = 4) -> np.ndarray:
    """Fractal value noise on an n x n grid, roughly in [-1, 1]."""
    out = np.zeros((n, n))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = base * 2**o
        lattice = rng.uniform(-1, 1, (cells + 1, cells + 1))
        t = np.linspace(0, cells, n, endpoint=True)
        i0 = np.clip(np.floor(t).astype(int), 0, cells - 1)
        f = t - i0
        f = f * f * (3 - 2 * f)  # smoothstep
        a = lattice[i0][:, i0] * (1 - f)[None, :] + lattice[i0][:, i0 + 1] * f[None, :]
        b = lattice[i0 + 1][:, i0] * (1 - f)[None, :] + lattice[i0 + 1][:, i0 + 1] * f[None, :]
        out += amp * (a * (1 - f)[:, None] + b * f[:, None])
        total += amp
        amp *= 0.5
    return out / total


def heightfield(rng: np.random.Generator, kind: str, n: int, size: float) -> np.ndarray:
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    h = 0.3 * fbm(rng, n)
    if kind == "ripples":
        th = rng.uniform(0, math.pi)
        lam = rng.uniform(0.6, 1.6)
        h += rng.uniform(0.04, 0.12) * np.sin(2 * math.pi * (X * math.cos(th) + Y * math.sin(th)) / lam)
    elif kind == "slope":
        th = rng.uniform(0, 2 * math.pi)
        grade = math.tan(math.radians(rng.uniform(5, 15)))
        h += grade * (X * math.cos(th) + Y * math.sin(th)) + 1.0 * fbm(rng, n, base=3)
    elif kind == "channel":
        th = rng.uniform(0, math.pi)
        d = -X * math.sin(th) + Y * math.cos(th) - rng.uniform(-10, 10)
        h -= rng.uniform(1.5, 4.0) * np.exp(-((d / rng.uniform(3, 8)) ** 2))
    elif kind == "mounds":
        for _ in range(rng.integers(4, 10)):
            cx, cy = rng.uniform(-size / 2, size / 2, 2)
            h += rng.uniform(0.8, 3.0) * np.exp(-(((X - cx) ** 2 + (Y - cy) ** 2) / rng.uniform(4, 25) ** 2) * 4)
        h += 0.4 * fbm(rng, n, base=6)
    return h


def sample_height(h: np.ndarray, size: float, x: float, y: float) -> float:
    n = h.shape[0]
    u = np.clip((x + size / 2) / size * (n - 1), 0, n - 1.001)
    v = np.clip((y + size / 2) / size * (n - 1), 0, n - 1.001)
    i, j = int(v), int(u)
    fu, fv = u - j, v - i
    return float(h[i, j] * (1 - fu) * (1 - fv) + h[i, j + 1] * fu * (1 - fv) + h[i + 1, j] * (1 - fu) * fv + h[i + 1, j + 1] * fu * fv)


def set_reflectivity(prim: Usd.Prim, value: float) -> None:
    UsdSemantics.LabelsAPI.Apply(prim, "reflectivity").CreateLabelsAttr(Vt.TokenArray([f"{value:.2f}"]))


def add_collider(prim: Usd.Prim, approximation: str = "convexHull") -> None:
    """Static collider (no rigid body): triangle mesh ("none") for terrain / concave shells, convex hull otherwise."""
    UsdPhysics.CollisionAPI.Apply(prim)
    if prim.IsA(UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)


def solid(prim: Usd.Prim, material: UsdShade.Material, reflectivity: float, approximation: str = "convexHull") -> Usd.Prim:
    """Bind a material, label sonar reflectivity and make it a static collider: every scene object goes through here."""
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    set_reflectivity(prim, reflectivity)
    add_collider(prim, approximation)
    return prim


def emissive_material(stage: Usd.Stage, path: str, color, strength: float) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(c * strength for c in color)))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def tex_file(tex_id: str, kind: str) -> str:
    return f"{TEXTURE_ROOT}/{tex_id}/{tex_id}_1K-JPG_{kind}.jpg"


def textured_material(stage: Usd.Stage, path: str, tex_id: str, tint=(1.0, 1.0, 1.0), uv_scale: float = 1.0,
                      color_file: str | None = None, color_uv: str = "st", detail_uv: str = "st",
                      metallic: float = 0.0) -> UsdShade.Material:
    """UsdPreviewSurface with colour, GL normal and roughness maps from an ambientCG 1K set. ``color_file`` replaces
    the colour map (e.g. a baked albedo read through its own primvar ``color_uv``)."""
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)

    def uv(name: str, scale: float):
        reader = UsdShade.Shader.Define(stage, f"{path}/{name}")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(name)
        xform = UsdShade.Shader.Define(stage, f"{path}/{name}Xform")
        xform.CreateIdAttr("UsdTransform2d")
        xform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        xform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(scale, scale))
        return xform

    detail = uv(detail_uv, uv_scale)
    col_uv = detail if color_file is None or color_uv == detail_uv else uv(color_uv, 1.0)

    def tex(name: str, file: str, st, out_type, raw: bool):
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        if raw:
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        return t, t.CreateOutput("rgb" if out_type == "rgb" else "r", Sdf.ValueTypeNames.Float3 if out_type == "rgb" else Sdf.ValueTypeNames.Float)

    color, color_out = tex("Color", color_file or tex_file(tex_id, "Color"), col_uv, "rgb", False)
    color.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    normal, normal_out = tex("Normal", tex_file(tex_id, "NormalGL"), detail, "rgb", True)
    normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
    normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal_out)
    _, rough_out = tex("Roughness", tex_file(tex_id, "Roughness"), detail, "r", True)
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rough_out)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def bake_albedo(rng: np.random.Generator, base_tex: str, patch_tex: str | None, size: float, uv_per_m: float, tint,
                out_file: str, res: int = 4096) -> None:
    """Per-scene seabed colour map over the whole size x size m (UV (0,0) = (-size/2, -size/2)): two copies of the base
    texture at different rotation/offset/scale blended by noise (breaks the tiling), optional noise-shaped patches of
    a second bottom type, low-frequency brightness variation and a colour tint."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    px_per_m = res / size

    def tiled(tex_id: str, uvpm: float):
        tile_px = max(16, int(round(px_per_m / uvpm)))  # prefilter to the output texel size (no minification aliasing)
        img = Image.open(tex_file(tex_id, "Color")).convert("RGB").resize((tile_px, tile_px), Image.LANCZOS)
        t = torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None]
        th, ou, ov = rng.uniform(0, 2 * math.pi), rng.uniform(0, 1), rng.uniform(0, 1)
        c = (torch.arange(res, dtype=torch.float32) + 0.5) / px_per_m - size / 2
        Y, X = torch.meshgrid(-c, c, indexing="ij")  # image row 0 = v = 1 = +y
        u = (X * math.cos(th) + Y * math.sin(th)) * uvpm + ou
        v = (-X * math.sin(th) + Y * math.cos(th)) * uvpm + ov
        grid = torch.stack([torch.remainder(u, 1) * 2 - 1, (1 - torch.remainder(v, 1)) * 2 - 1], -1)[None]
        return F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).numpy()

    a = tiled(base_tex, uv_per_m)
    b = tiled(base_tex, uv_per_m * rng.uniform(1.25, 1.6))
    m = smoothstep(0.3, 0.7, 0.5 + 0.5 * fbm(rng, res, octaves=4, base=3))[..., None]
    col = a * m + b * (1 - m)
    del a, b
    if patch_tex is not None:
        p = tiled(patch_tex, uv_per_m * rng.uniform(0.8, 1.2))
        thr = rng.uniform(0.55, 0.72)
        pm = smoothstep(thr, thr + 0.12, 0.5 + 0.5 * fbm(rng, res, octaves=5, base=4))[..., None]
        col = col * (1 - pm) + p * pm
    col *= (1 + rng.uniform(0.1, 0.25) * fbm(rng, res, octaves=4, base=2))[..., None] * np.asarray(tint)
    Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).save(out_file, quality=90)


def _mesh(stage: Usd.Stage, path: str, pts, counts, idx, st, normals=None, st_interp=UsdGeom.Tokens.vertex) -> UsdGeom.Mesh:
    pts = np.asarray(pts, np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(list(counts)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(idx, np.int32).reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, st_interp).Set(
        Vt.Vec2fArray.FromNumpy(np.asarray(st, np.float32)))
    if normals is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, np.float32)))
        mesh.SetNormalsInterpolation(st_interp)
    return mesh


def cylinder_mesh(stage: Usd.Stage, path: str, r: float, h: float, axis: str = "Z", seg: int = 24) -> UsdGeom.Mesh:
    """Capped cylinder centred at the origin with UVs in metres (u around, v along the axis)."""
    th = np.linspace(0, 2 * math.pi, seg + 1)
    ring = np.stack([r * np.cos(th), r * np.sin(th)], -1)
    side = [np.c_[ring, np.full(seg + 1, z)] for z in (-h / 2, h / 2)]
    pts = np.concatenate(side)
    nrm = np.concatenate([np.c_[np.cos(th), np.sin(th), np.zeros(seg + 1)]] * 2)
    st = np.concatenate([np.c_[th * r, np.full(seg + 1, z)] for z in (0.0, h)])
    faces = [[k, k + 1, seg + 2 + k, seg + 1 + k] for k in range(seg)]
    counts = [4] * seg
    for z, sgn in ((-h / 2, -1), (h / 2, 1)):  # caps (own vertices for flat normals)
        base = len(pts)
        cap = np.c_[ring[:-1], np.full(seg, z)]
        pts = np.concatenate([pts, cap])
        nrm = np.concatenate([nrm, np.tile([0, 0, sgn], (seg, 1))])
        st = np.concatenate([st, ring[:-1]])
        faces.append(list(range(base, base + seg))[::sgn])
        counts.append(seg)
    if axis == "X":
        rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)  # z -> x
        pts, nrm = pts @ rot.T, nrm @ rot.T
    idx = np.concatenate([np.asarray(f) for f in faces])
    return _mesh(stage, path, pts, counts, idx, st, nrm)


def box_mesh(stage: Usd.Stage, path: str, size) -> UsdGeom.Mesh:
    """Axis-aligned box centred at the origin, 4 vertices per face, UVs in metres."""
    s = np.asarray(size, float) / 2
    pts, nrm, st = [], [], []
    for ax in range(3):
        for sgn in (-1, 1):
            u, v = [a for a in range(3) if a != ax]
            for cu, cv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[ax], p[u], p[v] = sgn * s[ax], cu * s[u], cv * s[v] * sgn
                pts.append(p)
                n = np.zeros(3)
                n[ax] = sgn
                nrm.append(n)
                st.append((p[u] + s[u], p[v] + s[v]))
    pts, nrm = np.asarray(pts), np.asarray(nrm)
    idx = np.arange(24).reshape(6, 4)
    for f in range(6):  # counter-clockwise seen from outside (USD rightHanded orientation)
        q = pts[idx[f]]
        if np.cross(q[1] - q[0], q[2] - q[0]) @ nrm[idx[f, 0]] < 0:
            idx[f] = idx[f, ::-1]
    return _mesh(stage, path, pts, [4] * 6, idx, st, nrm)


def plain_material(stage: Usd.Stage, path: str, color, roughness: float, metallic: float) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def grid_mesh(stage: Usd.Stage, path: str, h: np.ndarray, size: float, uv_per_m: float) -> UsdGeom.Mesh:
    n = h.shape[0]
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    pts = np.stack([X.ravel(), Y.ravel(), h.ravel()], -1)
    idx = np.arange(n * n).reshape(n, n)
    quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(quads)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy((pts[:, :2] * uv_per_m).astype(np.float32)))
    return mesh


def boulder_mesh(stage: Usd.Stage, path: str, rng: np.random.Generator, radius: float, subdiv: int = 3) -> UsdGeom.Mesh:
    """Icosphere displaced by smooth noise and flattened: an irregular rock."""
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdiv):
        cache, nf = {}, []
        for a, b, c in f:
            def mid(i, j):
                key = (min(i, j), max(i, j))
                if key not in cache:
                    m = verts[i] + verts[j]
                    verts.append(m / np.linalg.norm(m))
                    cache[key] = len(verts) - 1
                return cache[key]
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    P = np.array(verts)
    k = rng.normal(size=(6, 3))
    disp = sum(rng.uniform(0.05, 0.15) * np.sin(P @ k[i] * rng.uniform(1, 3) + rng.uniform(0, 6)) for i in range(6))
    P = P * (1 + disp)[:, None] * radius * np.array([1, rng.uniform(0.7, 1.2), rng.uniform(0.45, 0.8)])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(f)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(f, np.int32).reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*P.min(0)), Gf.Vec3f(*P.max(0))])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy((P[:, :2] * 0.7).astype(np.float32)))
    return mesh


def place(prim: Usd.Prim, pos, yaw_deg: float = 0.0, tilt=(0.0, 0.0)) -> None:
    x = UsdGeom.Xformable(prim)
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    x.AddRotateXYZOp().Set(Gf.Vec3f(tilt[0], tilt[1], yaw_deg))


def new_stage(out_path: str) -> Usd.Stage:
    if os.path.exists(out_path):
        os.remove(out_path)
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Scene")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/Scene/Looks")
    return stage


def seabed_layer(stage, rng, out_path, h, size, kind, bed, bed_tex, bed_refl, albedo_res=4096):
    """Seabed mesh with a baked per-scene albedo over the whole patch + tiled normal/roughness detail; static collider.
    Returns the patch texture used (or None)."""
    n = h.shape[0]
    tint = tuple(float(c) for c in rng.uniform(0.88, 1.05, 3))
    uv_per_m = float(rng.uniform(0.25, 0.5))
    others = [t for b, (texs, _) in SEABEDS.items() if b != bed and b in TERRAINS.get(kind, []) + ["gravel", "mud"] for t in texs]
    patch_tex = str(rng.choice(others)) if others and rng.uniform() < 0.7 else None
    albedo = os.path.splitext(out_path)[0] + "_albedo.jpg"
    bake_albedo(rng, bed_tex, patch_tex, size, uv_per_m, tint, albedo, albedo_res)
    bed_mat = textured_material(stage, "/Scene/Looks/Seabed", bed_tex, uv_scale=uv_per_m,
                                color_file="./" + os.path.basename(albedo), color_uv="st", detail_uv="st_detail")
    seabed = grid_mesh(stage, "/Scene/Seabed", h, size, uv_per_m=1.0 / size)
    xy = np.stack(np.meshgrid(np.linspace(-size / 2, size / 2, n), np.linspace(-size / 2, size / 2, n), indexing="xy"), -1).reshape(-1, 2)
    UsdGeom.PrimvarsAPI(seabed).GetPrimvar("st").Set(Vt.Vec2fArray.FromNumpy(((xy + size / 2) / size).astype(np.float32)))
    UsdGeom.PrimvarsAPI(seabed).CreatePrimvar("st_detail", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray.FromNumpy(xy.astype(np.float32)))
    solid(seabed.GetPrim(), bed_mat, bed_refl, "none")
    return patch_tex


def generate(seed: int, out_path: str, size: float = 60.0, res: float = 0.5, clear_radius: float = 5.0,
             albedo_res: int = 4096) -> dict:
    rng = np.random.default_rng(seed)
    kind = list(TERRAINS)[seed % len(TERRAINS)]
    bed = str(rng.choice(TERRAINS[kind]))
    bed_tex = str(rng.choice(SEABEDS[bed][0]))
    bed_refl = float(rng.uniform(*SEABEDS[bed][1]))
    n = int(size / res) + 1
    h = heightfield(rng, kind, n, size)
    h -= h[n // 2, n // 2]  # seabed passes through z = 0 at the scene centre (the env origin)

    stage = new_stage(out_path)
    patch_tex = seabed_layer(stage, rng, out_path, h, size, kind, bed, bed_tex, bed_refl, albedo_res)

    def pick_mat(name, texs, tint_lo, tint_hi, uv, metallic=0.0):
        t = str(rng.choice(texs))
        return textured_material(stage, f"/Scene/Looks/{name}", t, tuple(float(c) for c in rng.uniform(tint_lo, tint_hi, 3)),
                                 uv, metallic=metallic)

    rock_mats = [pick_mat(f"Rock{i}", ROCK_TEXTURES, 0.6, 1.0, 0.7) for i in range(2)]
    concrete = pick_mat("Concrete", CONCRETE_TEXTURES, 0.6, 0.9, 0.5)
    fouled = textured_material(stage, "/Scene/Looks/Fouled", FOULING_TEXTURE,
                               tuple(float(c) for c in rng.uniform([0.35, 0.4, 0.3], [0.6, 0.65, 0.45])), 0.6)
    metal = pick_mat("Metal", METAL_TEXTURES, 0.55, 0.9, 0.5, metallic=float(rng.uniform(0.2, 0.6)))

    obstacles = []
    UsdGeom.Xform.Define(stage, "/Scene/Obstacles")
    density = {"flat": (6, 12), "ripples": (4, 10), "slope": (10, 18), "channel": (6, 14), "mounds": (10, 20)}[kind]

    def free_xy(margin=3.0):
        for _ in range(50):  # keep the spawn area at the centre clear
            x, y = rng.uniform(-size / 2 + margin, size / 2 - margin, 2)
            if math.hypot(x, y) > clear_radius:
                return float(x), float(y)
        return float(x), float(y)

    for i in range(int(rng.integers(*density))):
        x, y = free_xy()
        z = sample_height(h, size, x, y)
        typ = str(rng.choice(["boulder", "boulder", "boulder", "pipe", "pillars", "crate"]))
        path = f"/Scene/Obstacles/{typ}_{i}"
        if typ == "boulder":
            r = float(rng.uniform(0.4, 1.8))
            m = boulder_mesh(stage, path, rng, r)
            place(m.GetPrim(), (x, y, z + 0.25 * r), rng.uniform(0, 360))
            solid(m.GetPrim(), rock_mats[i % 2], rng.uniform(1.0, 1.5))
            obstacles.append({"type": typ, "center": [x, y, z], "radius": r * 1.2, "height": 1.6 * r})
        elif typ == "pipe":
            r, L, yaw = float(rng.uniform(0.15, 0.5)), float(rng.uniform(4, 14)), float(rng.uniform(0, 180))
            c = cylinder_mesh(stage, path, r, L, axis="X")
            place(c.GetPrim(), (x, y, z + r * 0.8), yaw)
            solid(c.GetPrim(), metal if rng.uniform() < 0.6 else concrete, rng.uniform(1.5, 2.0))
            # footprint as a chain of circles along the pipe
            for s in np.linspace(-L / 2, L / 2, max(2, int(L / (2 * max(r, 0.3))) + 1)):
                obstacles.append({"type": typ, "center": [x + s * math.cos(math.radians(yaw)), y + s * math.sin(math.radians(yaw)), z],
                                  "radius": max(r, 0.3), "height": 2 * r})
        elif typ == "pillars":
            grp = UsdGeom.Xform.Define(stage, path)
            yaw_deg = float(rng.uniform(0, 180))
            place(grp.GetPrim(), (x, y, z), yaw_deg)
            cnt, gap, r = int(rng.integers(2, 6)), float(rng.uniform(2, 4)), float(rng.uniform(0.2, 0.5))
            hgt = float(rng.uniform(4, 10))
            mat = fouled if rng.uniform() < 0.4 else concrete
            for k in range(cnt):
                c = cylinder_mesh(stage, f"{path}/p{k}", r, hgt, axis="Z")
                UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(k * gap - (cnt - 1) * gap / 2, 0, hgt / 2 - 0.3))
                solid(c.GetPrim(), mat, rng.uniform(1.2, 1.7))
            yaw = math.radians(yaw_deg)
            for k in range(cnt):
                off = k * gap - (cnt - 1) * gap / 2
                obstacles.append({"type": typ, "center": [x + off * math.cos(yaw), y + off * math.sin(yaw), z], "radius": r, "height": hgt})
        else:
            sz = rng.uniform(0.8, 3.0, 3)
            c = box_mesh(stage, path, sz)
            place(c.GetPrim(), (x, y, z + 0.4 * sz[2]), rng.uniform(0, 360), tuple(rng.uniform(-12, 12, 2)))
            solid(c.GetPrim(), metal, rng.uniform(1.3, 1.9))
            obstacles.append({"type": typ, "center": [x, y, z], "radius": float(np.hypot(sz[0], sz[1]) / 2), "height": float(sz[2])})

    # small debris: pebbles / cobbles (visual + sonar clutter, too small to be obstacles for the task)
    UsdGeom.Xform.Define(stage, "/Scene/Debris")
    for i in range(int(rng.integers(20, 70))):
        x, y = free_xy(1.0)
        r = float(rng.uniform(0.06, 0.3))
        m = boulder_mesh(stage, f"/Scene/Debris/pebble_{i}", rng, r, subdiv=2)
        place(m.GetPrim(), (x, y, sample_height(h, size, x, y) + 0.15 * r), rng.uniform(0, 360))
        solid(m.GetPrim(), rock_mats[i % 2], rng.uniform(0.9, 1.4))

    # Water-surface sunlight plus a weak, blue ambient fill.
    sun = UsdLux.DistantLight.Define(stage, "/Scene/Sun")
    sun.CreateIntensityAttr(float(rng.uniform(150, 600)))
    sun.CreateAngleAttr(2.0)
    sun.CreateColorAttr(Gf.Vec3f(0.85, 0.95, 1.0))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(float(rng.uniform(-25, 25)), float(rng.uniform(-25, 25)), 0))
    dome = UsdLux.DomeLight.Define(stage, "/Scene/Ambient")
    dome.CreateIntensityAttr(float(rng.uniform(10, 40)))
    dome.CreateColorAttr(Gf.Vec3f(0.35, 0.6, 0.85))
    stage.GetRootLayer().Save()

    meta = {"seed": seed, "terrain": kind, "seabed": bed, "texture": bed_tex, "patch_texture": patch_tex,
            "seabed_reflectivity": bed_refl, "size": size, "obstacles": obstacles,
            "height_range": [float(h.min()), float(h.max())]}
    with open(os.path.splitext(out_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    np.save(os.path.splitext(out_path)[0] + "_height.npy", h.astype(np.float32))  # seabed z on the grid, for the task
    return meta


def write_collision_variant(usd_path: str) -> str:
    """``<scene>_col.usda``: the same scene with only collider geometry (no materials, textures, lights or visual-only
    meshes), for state-only (teacher) training where nothing is rendered but contacts still matter."""
    out = os.path.splitext(usd_path)[0] + "_col.usda"
    layer = Sdf.Layer.FindOrOpen(usd_path)
    col = Sdf.Layer.CreateAnonymous()
    col.TransferContent(layer)
    stage = Usd.Stage.Open(col)
    drop = []
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Material) or prim.GetTypeName().endswith("Light") or prim.GetPath().name == "Looks":
            drop.append(prim.GetPath())
        elif prim.IsA(UsdGeom.Gprim) and not prim.HasAPI(UsdPhysics.CollisionAPI):
            drop.append(prim.GetPath())
        else:
            prim.RemoveAPI(UsdShade.MaterialBindingAPI)
            rel = prim.GetRelationship("material:binding")
            if rel:
                prim.RemoveProperty("material:binding")
    for path in sorted(drop, key=lambda p: -len(str(p))):
        stage.RemovePrim(path)
    col.Export(out)
    return out


def load_height(scene_path: str):
    """(heightfield, size) saved next to a generated scene; use with ``sample_height``."""
    meta = json.load(open(os.path.splitext(scene_path)[0] + ".json"))
    return np.load(os.path.splitext(scene_path)[0] + "_height.npy"), meta["size"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--kind", choices=["seabed", "pool", "poolhall", "harbor", "dam", "wreck"], default="seabed")
    p.add_argument("--num", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_esdf", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    from .esdf import save_esdf

    for i in range(args.num):
        sid = args.seed + i
        if args.kind in ("pool", "poolhall"):  # poolhall: scene_pool's hall variant, saved as a pool
            from .scene_pool import generate_pool

            path = os.path.join(args.out_dir, f"pool_{sid:04d}.usda")
            m = generate_pool(sid, path, hall=args.kind == "poolhall")
            info = f"{m['size'][0]:.1f}x{m['size'][1]:.1f}x{m['size'][2]:.1f} m sloped={m['sloped']} wall={m['wall_texture']} " \
                   f"fixtures={len(m['obstacles'])}"
            z_top = m["size"][2]
        elif args.kind in ("harbor", "dam", "wreck"):
            from .scene_themes import generate_theme

            path = os.path.join(args.out_dir, f"{args.kind}_{sid:04d}.usda")
            m = generate_theme(args.kind, sid, path)
            info = f"depth={m['depth']:.1f} {m['terrain']:8s} {m['seabed']:6s} water={m['water_type']} objects={len(m['obstacles'])}"
            z_top = m["depth"]
        else:
            path = os.path.join(args.out_dir, f"scene_{sid:04d}.usda")
            m = generate(sid, path)
            info = f"{m['terrain']:8s} {m['seabed']:6s} {m['texture']:10s} patch={m['patch_texture']} obstacles={len(m['obstacles'])}"
            z_top = m["height_range"][1] + 8.0
        if not args.no_esdf:
            save_esdf(path, z_top=z_top)
        write_collision_variant(path)
        print(os.path.basename(path), info, flush=True)


if __name__ == "__main__":
    main()
