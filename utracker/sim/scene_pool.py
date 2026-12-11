"""Parametric indoor lab pools / test tanks (USD) for parallel tracking envs.

A pool is a rectangular basin (length 8-30 m, width 4-15 m, water depth 2-6 m, optional sloped floor) with tiled,
painted or concrete walls and floor, optional lane lines, stainless ladders, floor drains, underwater wall lights,
ceiling lights above the water, a water surface that mirrors the tank from below, and the fixtures typical of a
robotics test tank: PVC pipe frames, moored buoys, weights, plastic crates, submerged platforms, steel cages, pipes.

Every object is a static collider and carries a sonar ``reflectivity`` label (scenes.solid). Frame: pool centre on
the floor at the origin, z up; the water surface is at z = depth. The sidecar JSON records the water volume and an
axis-aligned box per obstacle part; scenes.save_esdf turns the collider geometry into a distance field.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

from .scenes import (_mesh, box_mesh, cylinder_mesh, emissive_material, new_stage, place, plain_material,
                     set_reflectivity, solid, textured_material)

WALL_FINISHES = {  # texture id -> (kind, sonar reflectivity range)
    "Tiles132A": ("tile", (1.4, 1.9)), "Tiles135A": ("tile", (1.4, 1.9)), "Tiles020": ("tile", (1.4, 1.9)),
    "Tiles035": ("tile", (1.4, 1.9)), "Tiles107": ("tile", (1.4, 1.9)), "Tiles133A": ("tile", (1.4, 1.9)),
    "Tiles133D": ("tile", (1.3, 1.8)), "Tiles036": ("tile", (1.4, 1.9)), "Concrete031": ("concrete", (1.2, 1.7)),
    "Concrete033": ("concrete", (1.2, 1.7)), "PaintedPlaster017": ("painted", (1.2, 1.6)),
    "PaintedPlaster010": ("painted", (1.2, 1.6)), "Concrete034": ("concrete", (1.2, 1.7)),
}
PLASTICS = ["Plastic013A", "Plastic016A", "Plastic007", "Plastic018B"]
STEELS = ["Metal009", "Metal011"]
WALL_T = 0.3  # wall / floor slab thickness [m]


def _box(stage, path, center, size, mat, refl, yaw=0.0, tilt=(0.0, 0.0)):
    m = box_mesh(stage, path, size)
    place(m.GetPrim(), center, yaw, tilt)
    return solid(m.GetPrim(), mat, refl)


def _cyl(stage, path, center, r, h, axis, mat, refl, yaw=0.0, tilt=(0.0, 0.0), seg=16):
    m = cylinder_mesh(stage, path, r, h, axis=axis, seg=seg)
    place(m.GetPrim(), center, yaw, tilt)
    # PhysX cannot cook a GPU convex hull for oblong shapes (ropes, rails): use their bounding box instead
    return solid(m.GetPrim(), mat, refl, "boundingCube" if h > 12 * r else "convexHull")


def _aabb_box(center, size, yaw_deg=0.0):
    """World AABB of a yawed box (for the obstacle list)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    hx = abs(c) * size[0] / 2 + abs(s) * size[1] / 2
    hy = abs(s) * size[0] / 2 + abs(c) * size[1] / 2
    return [center[0] - hx, center[1] - hy, center[2] - size[2] / 2, center[0] + hx, center[1] + hy, center[2] + size[2] / 2]


def generate_pool(seed: int, out_path: str, hall: bool = False) -> dict:
    """hall: a small indoor test tank in a bright hall, as in the real pool recordings (2025-09 bags): glass or open
    walls through which the hall's windows, railings and lamps show as large bright patches at camera height, and
    ceiling lamps that show through the water surface as saturated blobs near the top of the image (the plain pools have
    a mirror-like surface from below, so their ceiling lights never appear in the camera). Shallower and smaller."""
    rng = np.random.default_rng(seed)
    L = float(rng.uniform(6, 16) if hall else rng.uniform(8, 30))
    W = float(min(rng.uniform(3.5, 10) if hall else rng.uniform(4, 15), 0.8 * L))
    D = float(rng.uniform(1.4, 2.5) if hall else rng.uniform(2, 6))
    rim = float(rng.uniform(0.3, 1.0))  # wall top above the water
    slope = rng.uniform() < 0.3
    deep_drop = float(rng.uniform(0.3, 0.45 * D)) if slope else 0.0  # floor drops this much from -x to +x

    stage = new_stage(out_path)
    UsdGeom.Xform.Define(stage, "/Scene/Basin")
    UsdGeom.Xform.Define(stage, "/Scene/Fixtures")

    def finish(name, choices, tint_lo=0.8, tint_hi=1.05):
        t = str(rng.choice(choices))
        mat = textured_material(stage, f"/Scene/Looks/{name}", t, tuple(float(c) for c in rng.uniform(tint_lo, tint_hi, 3)),
                                float(rng.uniform(0.35, 0.8)))
        return mat, float(rng.uniform(*WALL_FINISHES[t][1])), t

    wall_mat, wall_refl, wall_tex = finish("Wall", list(WALL_FINISHES))
    floor_mat, floor_refl, floor_tex = (wall_mat, wall_refl, wall_tex) if rng.uniform() < 0.6 else finish("Floor", list(WALL_FINISHES))
    plastic = [textured_material(stage, f"/Scene/Looks/Plastic{i}", t, (1.0, 1.0, 1.0), 1.0) for i, t in enumerate(PLASTICS)]
    steel = textured_material(stage, "/Scene/Looks/Steel", str(rng.choice(STEELS)), (0.9, 0.9, 0.92), 1.0, metallic=0.8)
    concrete = textured_material(stage, "/Scene/Looks/Weight", "Concrete034", tuple(float(c) for c in rng.uniform(0.6, 0.9, 3)), 0.8)
    line_mat = plain_material(stage, "/Scene/Looks/LaneLine", tuple(float(c) for c in rng.choice(
        [[0.05, 0.08, 0.2], [0.05, 0.05, 0.05], [0.4, 0.05, 0.05]])), 0.5, 0.0)

    # --- basin: floor (flat slab or sloped heightfield) + 4 walls --------------------------------------------------
    zf = lambda x: -deep_drop * (x + L / 2) / L  # noqa: E731  floor height along the pool (0 at the shallow end)
    if slope:  # ramp along x, as a 2 x nx grid (texture coordinates in metres like the boxes)
        xs = np.linspace(-L / 2 - WALL_T, L / 2 + WALL_T, 41)
        pts = np.array([[x, y, zf(np.clip(x, -L / 2, L / 2))] for y in (-W / 2 - WALL_T, W / 2 + WALL_T) for x in xs])
        nx = len(xs)
        quads = [[i, i + 1, nx + i + 1, nx + i] for i in range(nx - 1)]
        floor = _mesh(stage, "/Scene/Basin/Floor", pts, [4] * len(quads), quads, pts[:, :2])
        solid(floor.GetPrim(), floor_mat, floor_refl, "none")
        z_bottom = -deep_drop
    else:
        _box(stage, "/Scene/Basin/Floor", (0, 0, -WALL_T / 2), (L + 2 * WALL_T, W + 2 * WALL_T, WALL_T), floor_mat, floor_refl)
        z_bottom = 0.0
    wall_h = D + rim - z_bottom + WALL_T
    zc = (D + rim + z_bottom - WALL_T) / 2
    for name, c, sz in (("WallXn", (-L / 2 - WALL_T / 2, 0, zc), (WALL_T, W + 2 * WALL_T, wall_h)),
                        ("WallXp", (L / 2 + WALL_T / 2, 0, zc), (WALL_T, W + 2 * WALL_T, wall_h)),
                        ("WallYn", (0, -W / 2 - WALL_T / 2, zc), (L, WALL_T, wall_h)),
                        ("WallYp", (0, W / 2 + WALL_T / 2, zc), (L, WALL_T, wall_h))):
        _box(stage, f"/Scene/Basin/{name}", c, sz, wall_mat, wall_refl)

    # --- water surface: mirror-like from below (total internal reflection outside Snell's window), no shadows ---------
    surf = box_mesh(stage, "/Scene/WaterSurface", (L, W, 0.01))
    place(surf.GetPrim(), (0, 0, D + 0.005))
    wmat = UsdShade.Material.Define(stage, "/Scene/Looks/WaterSurface")
    ws = UsdShade.Shader.Define(stage, "/Scene/Looks/WaterSurface/Surface")
    ws.CreateIdAttr("UsdPreviewSurface")
    ws.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.02, 0.05, 0.06))
    ws.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rng.uniform(0.02, 0.12)))
    ws.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    ws.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rng.uniform(0.55, 0.8)))
    ws.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
    wmat.CreateSurfaceOutput().ConnectToSource(ws.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(surf.GetPrim()).Bind(wmat)
    UsdGeom.PrimvarsAPI(surf).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    set_reflectivity(surf.GetPrim(), float(rng.uniform(0.6, 1.0)))  # air-water interface: strong but no collider

    obstacles = []
    # --- lane lines on the floor ---------------------------------------------------------------------------------------
    if rng.uniform() < 0.6:
        n_lanes = int(max(2, round(W / rng.uniform(2.0, 2.6))))
        for k in range(1, n_lanes):
            y = -W / 2 + k * W / n_lanes
            ln = box_mesh(stage, f"/Scene/Basin/Lane{k}", (L - 3.0, 0.25, 0.01))
            place(ln.GetPrim(), (0, y, zf(0) + 0.006), 0.0, (0.0, math.degrees(math.atan2(deep_drop, L))))
            UsdShade.MaterialBindingAPI.Apply(ln.GetPrim()).Bind(line_mat)
            set_reflectivity(ln.GetPrim(), floor_refl)

    # --- ladders: two rails from the deck into the water with rungs ----------------------------------------------------
    for k in range(int(rng.integers(1, 5))):
        side = rng.choice([-1, 1])
        along = float(rng.uniform(-L / 2 + 1.0, L / 2 - 1.0))
        base = f"/Scene/Fixtures/Ladder{k}"
        UsdGeom.Xform.Define(stage, base)
        y_wall = side * (W / 2 - 0.15)
        z_lo, z_hi = D - float(rng.uniform(1.2, 2.0)), D + rim + 0.8
        for j, dx in enumerate((-0.25, 0.25)):
            _cyl(stage, f"{base}/Rail{j}", (along + dx, y_wall, (z_lo + z_hi) / 2), 0.022, z_hi - z_lo, "Z", steel, 2.0)
        for j, z in enumerate(np.arange(z_lo + 0.15, D, 0.3)):
            _cyl(stage, f"{base}/Rung{j}", (along, y_wall, float(z)), 0.018, 0.5, "X", steel, 2.0)
        obstacles.append({"type": "ladder", "aabb": [along - 0.3, y_wall - 0.05, z_lo, along + 0.3, y_wall + 0.05, D]})

    # --- floor drains ---------------------------------------------------------------------------------------------------
    for k in range(int(rng.integers(0, 3))):
        x, y = float(rng.uniform(-L / 3, L / 3)), float(rng.uniform(-W / 3, W / 3))
        _box(stage, f"/Scene/Fixtures/Drain{k}", (x, y, zf(x) + 0.015), (0.6, 0.6, 0.03), steel, 1.8)

    # --- underwater wall lights (emissive lens + sphere light in the water) --------------------------------------------
    lamp_on = rng.uniform() < 0.7
    lamp_int = float(rng.uniform(1e5, 5e5))
    for k in range(int(rng.integers(0, 9))):
        side = int(rng.choice([-1, 1]))
        x, z = float(rng.uniform(-L / 2 + 1, L / 2 - 1)), float(rng.uniform(0.4, 0.75) * D)
        y = side * (W / 2 - 0.03)
        lens = cylinder_mesh(stage, f"/Scene/Fixtures/Lamp{k}", 0.15, 0.06, axis="Z")
        place(lens.GetPrim(), (x, y, z), 0.0, (90.0, 0.0))
        solid(lens.GetPrim(), emissive_material(stage, f"/Scene/Looks/Lamp{k}", (1.0, 0.95, 0.85), 8.0 if lamp_on else 0.0), 1.6)
        if lamp_on:
            light = UsdLux.SphereLight.Define(stage, f"/Scene/Fixtures/LampLight{k}")
            light.CreateRadiusAttr(0.1)
            light.CreateIntensityAttr(lamp_int)
            light.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.85))
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y - side * 0.2, z))

    # --- test-tank fixtures (obstacles) -----------------------------------------------------------------------------------
    def free_xy(margin, clear=2.5):
        for _ in range(60):
            x, y = rng.uniform(-L / 2 + margin, L / 2 - margin), rng.uniform(-W / 2 + margin, W / 2 - margin)
            if math.hypot(x, y) > clear:  # keep the spawn area at the centre clear
                return float(x), float(y)
        return float(x), float(y)

    n_fix = int(rng.integers(0, 4 + int(L * W / 40)))
    for k in range(n_fix):
        typ = str(rng.choice(["pvc_frame", "buoy", "weight", "crate", "platform", "cage", "pipe"]))
        x, y = free_xy(1.0)
        zb = zf(x)
        yaw = float(rng.uniform(0, 180))
        base = f"/Scene/Fixtures/{typ}_{k}"
        UsdGeom.Xform.Define(stage, base)
        pm = plastic[int(rng.integers(len(plastic)))]
        if typ == "pvc_frame":  # rectangular gate of PVC pipe standing on two feet
            w, hgt, r = float(rng.uniform(1.0, 3.0)), float(min(rng.uniform(1.0, 2.5), D - 0.3)), float(rng.uniform(0.025, 0.05))
            grp = UsdGeom.Xform.Define(stage, f"{base}/G")
            place(grp.GetPrim(), (x, y, zb), yaw)
            for j, dy in enumerate((-w / 2, w / 2)):
                _cyl(stage, f"{base}/G/Post{j}", (0, dy, hgt / 2), r, hgt, "Z", pm, 1.4)
                _cyl(stage, f"{base}/G/Foot{j}", (0, dy, r), r, 0.8, "X", pm, 1.4)
            _cyl(stage, f"{base}/G/Top", (0, 0, hgt), r, w, "X", pm, 1.4, yaw=90.0)
            obstacles.append({"type": typ, "aabb": _aabb_box((x, y, zb + hgt / 2), (0.8, w + 2 * r, hgt), yaw)})
        elif typ == "buoy":  # weight on the floor, rope, float
            hb = float(rng.uniform(0.8, D - 0.5))
            rb = float(rng.uniform(0.12, 0.3))
            _box(stage, f"{base}/Anchor", (x, y, zb + 0.1), (0.3, 0.3, 0.2), concrete, 1.5)
            _cyl(stage, f"{base}/Rope", (x, y, zb + hb / 2), 0.008, hb, "Z", plain_material(
                stage, f"/Scene/Looks/Rope{k}", tuple(float(c) for c in rng.uniform(0.5, 0.95, 3)), 0.9, 0.0), 0.6)
            sph = UsdGeom.Sphere.Define(stage, f"{base}/Float")
            sph.CreateRadiusAttr(rb)
            sph.CreateExtentAttr([Gf.Vec3f(-rb, -rb, -rb), Gf.Vec3f(rb, rb, rb)])
            place(sph.GetPrim(), (x, y, zb + hb + rb))
            solid(sph.GetPrim(), plain_material(stage, f"/Scene/Looks/Float{k}", tuple(float(c) for c in rng.choice(
                [[0.9, 0.35, 0.05], [0.9, 0.85, 0.1], [0.85, 0.1, 0.1], [0.95, 0.95, 0.95]])), 0.4, 0.0), 1.6)
            obstacles.append({"type": typ, "aabb": [x - rb, y - rb, zb, x + rb, y + rb, zb + hb + 2 * rb]})
        elif typ in ("weight", "crate"):
            sz = rng.uniform(0.3, 0.8, 3) if typ == "weight" else rng.uniform(0.4, 0.9, 3) * np.array([1, 0.8, 0.7])
            _box(stage, f"{base}/Box", (x, y, zb + sz[2] / 2), tuple(sz), concrete if typ == "weight" else pm,
                 1.6 if typ == "weight" else 1.3, yaw)
            obstacles.append({"type": typ, "aabb": _aabb_box((x, y, zb + sz[2] / 2), sz, yaw)})
        elif typ == "platform":  # submerged table / stand
            top = rng.uniform([1.0, 0.8], [2.5, 2.0])
            hgt = float(min(rng.uniform(0.6, 1.8), D - 0.4))
            grp = UsdGeom.Xform.Define(stage, f"{base}/G")
            place(grp.GetPrim(), (x, y, zb), yaw)
            _box(stage, f"{base}/G/Top", (0, 0, hgt), (top[0], top[1], 0.05), steel if rng.uniform() < 0.5 else pm, 1.8)
            for j, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
                _cyl(stage, f"{base}/G/Leg{j}", (sx * (top[0] / 2 - 0.05), sy * (top[1] / 2 - 0.05), hgt / 2), 0.025, hgt, "Z", steel, 1.8)
            obstacles.append({"type": typ, "aabb": _aabb_box((x, y, zb + hgt / 2), (top[0], top[1], hgt + 0.05), yaw)})
        elif typ == "cage":  # steel frame cube
            a = float(min(rng.uniform(0.8, 2.0), D - 0.4))
            grp = UsdGeom.Xform.Define(stage, f"{base}/G")
            place(grp.GetPrim(), (x, y, zb), yaw)
            edges = [((u, v, a / 2), "Z", 0.0) for u in (-a / 2, a / 2) for v in (-a / 2, a / 2)]
            for zz in (0.02, a):
                edges += [((0, v, zz), "X", 0.0) for v in (-a / 2, a / 2)]  # along x
                edges += [((u, 0, zz), "X", 90.0) for u in (-a / 2, a / 2)]  # along y
            for j, (c, ax, yw) in enumerate(edges):
                _cyl(stage, f"{base}/G/E{j}", c, 0.02, a, ax, steel, 1.8, yaw=yw)
            obstacles.append({"type": typ, "aabb": _aabb_box((x, y, zb + a / 2), (a, a, a), yaw)})
        else:  # pipe lying on the floor
            r, ln = float(rng.uniform(0.05, 0.2)), float(rng.uniform(1.5, min(6.0, L / 2)))
            _cyl(stage, f"{base}/Pipe", (x, y, zb + r), r, ln, "X", pm if rng.uniform() < 0.6 else steel, 1.6, yaw=yaw)
            obstacles.append({"type": typ, "aabb": _aabb_box((x, y, zb + r), (ln, 2 * r, 2 * r), yaw)})

    # --- lighting above the water: ceiling panels or skylight ------------------------------------------------------------
    n_lx = int(max(1, round(L / rng.uniform(4, 7))))
    n_ly = int(max(1, round(W / rng.uniform(4, 7))))
    ceil_z = D + rim + float(rng.uniform(3, 8))
    ceil_int = float(rng.uniform(5e4, 2e5))
    for i in range(n_lx):
        for j in range(n_ly):
            rl = UsdLux.RectLight.Define(stage, f"/Scene/Ceiling/Panel_{i}_{j}")
            rl.CreateWidthAttr(1.2)
            rl.CreateHeightAttr(0.6)
            rl.CreateIntensityAttr(ceil_int)
            rl.CreateColorAttr(Gf.Vec3f(*(float(c) for c in rng.uniform([0.9, 0.9, 0.85], [1.0, 1.0, 1.0]))))
            UsdGeom.Xformable(rl).AddTranslateOp().Set(Gf.Vec3d(-L / 2 + (i + 0.5) * L / n_lx, -W / 2 + (j + 0.5) * W / n_ly, ceil_z))
    # the hall's overall light (many fixtures / skylights): a soft, nearly vertical distant light plus ambient fill
    hall = UsdLux.DistantLight.Define(stage, "/Scene/HallLight")
    hall.CreateIntensityAttr(float(rng.uniform(120, 500)))
    hall.CreateAngleAttr(float(rng.uniform(10, 40)))
    hall.CreateColorAttr(Gf.Vec3f(*(float(c) for c in rng.uniform([0.9, 0.9, 0.85], [1.0, 1.0, 1.0]))))
    UsdGeom.Xformable(hall).AddRotateXYZOp().Set(Gf.Vec3f(float(rng.uniform(-15, 15)), float(rng.uniform(-15, 15)), 0))
    dome = UsdLux.DomeLight.Define(stage, "/Scene/Ambient")
    dome.CreateIntensityAttr(float(rng.uniform(20, 60)))
    dome.CreateColorAttr(Gf.Vec3f(0.75, 0.85, 0.95))
    stage.GetRootLayer().Save()

    # --- hall variant: bright patches seen through glass walls, lamps seen through the surface ---------------------------
    hall_info = None
    if hall:
        hrng = np.random.default_rng(seed + 7919)
        n_w = 0
        walls = [("Xn", -1), ("Xp", -1), ("Yn", -1), ("Yp", -1)]
        for wi in hrng.choice(4, size=int(hrng.integers(1, 4)), replace=False):
            name, _ = walls[int(wi)]
            along = W if name[0] == "X" else L
            x = -along / 2 + float(hrng.uniform(0.1, 0.8))
            while x < along / 2 - 0.4:
                wdt = float(hrng.uniform(0.5, 2.2)); hgt = float(hrng.uniform(0.3, max(0.35, 0.9 * (D - z_bottom))))
                zc_ = float(hrng.uniform(z_bottom + hgt / 2 + 0.05, D - hgt / 2 + 0.05)) if D - z_bottom > hgt else D / 2
                col = tuple(float(c) for c in hrng.uniform([0.55, 0.8, 0.85], [1.0, 1.0, 1.0]))
                mat = emissive_material(stage, f"/Scene/Looks/HallWin{n_w}", col, float(hrng.uniform(2.0, 30.0)))
                u = min(x + wdt / 2, along / 2 - 0.05)
                if name[0] == "X":
                    cx_ = (-L / 2 + 0.015) if name == "Xn" else (L / 2 - 0.015)
                    _box(stage, f"/Scene/Hall/Win{n_w}", (cx_, u - wdt / 2, zc_), (0.01, wdt, hgt), mat, wall_refl)
                else:
                    cy_ = (-W / 2 + 0.015) if name == "Yn" else (W / 2 - 0.015)
                    _box(stage, f"/Scene/Hall/Win{n_w}", (u - wdt / 2, cy_, zc_), (wdt, 0.01, hgt), mat, wall_refl)
                n_w += 1
                x += wdt + float(hrng.uniform(0.05, 1.2))
        n_l = int(hrng.integers(4, 17))
        lamp_col = tuple(float(c) for c in hrng.uniform([0.7, 0.85, 0.9], [1.0, 1.0, 1.0]))
        for k in range(n_l):
            r_ = float(hrng.uniform(0.12, 0.6))
            lamp = cylinder_mesh(stage, f"/Scene/Hall/Lamp{k}", r_, 0.01, axis="Z")
            place(lamp.GetPrim(), (float(hrng.uniform(-L / 2 + 0.5, L / 2 - 0.5)), float(hrng.uniform(-W / 2 + 0.5, W / 2 - 0.5)), D - 0.03), 0.0)
            solid(lamp.GetPrim(), emissive_material(stage, f"/Scene/Looks/HallLamp{k}", lamp_col, float(hrng.uniform(10.0, 60.0))), 0.1)
        hall_info = {"windows": n_w, "lamps": n_l}

    meta = {"seed": seed, "kind": "pool", "size": [L, W, D], "rim": rim, "sloped": bool(slope), "deep_drop": deep_drop,
            "water": {"x": [-L / 2, L / 2], "y": [-W / 2, W / 2], "z": [z_bottom, D]},
            "floor": {"type": "ramp_x", "z_shallow": 0.0, "drop": deep_drop},
            "wall_texture": wall_tex, "floor_texture": floor_tex,
            "lamps_on": bool(lamp_on), "hall": hall_info, "obstacles": obstacles}
    with open(os.path.splitext(out_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta
