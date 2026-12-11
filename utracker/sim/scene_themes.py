"""HoloOcean-style themed scenes built from CC0 Poly Haven models on a procedural seabed: harbor (PierHarbor), dam
(Dam), shipwreck in open water (OpenWater). Every placed model is a static triangle-mesh collider with a sonar
reflectivity label; the water surface is a mirror-like sheet (no collider, labelled for the sonar); sunlight dims with
depth. The sidecar JSON records the water volume, the theme's water type (for the camera model) and the current
range; scenes.save_esdf / write_collision_variant work on these scenes as on the others.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from utracker import paths

from .scenes import (SEABEDS, add_collider, box_mesh, cylinder_mesh, heightfield, new_stage, place, sample_height,
                     seabed_layer, set_reflectivity, solid, textured_material)

ASSET_ROOT = paths.sim("assets_scene", "polyhaven")
# water type per theme (uw_camera presets) and mean current range [m/s]
THEMES = {
    "harbor": dict(depth=(5.0, 12.0), beds=["mud", "sand"], terrains=["flat", "channel"], water=["coastal_3c", "coastal_5c", "coastal_7c"], current=(0.0, 0.3)),
    "dam": dict(depth=(8.0, 20.0), beds=["mud", "gravel"], terrains=["flat", "slope"], water=["coastal_5c", "coastal_7c", "coastal_9c"], current=(0.0, 0.2)),
    "wreck": dict(depth=(12.0, 30.0), beds=["sand", "gravel", "rock"], terrains=["flat", "mounds", "ripples"], water=["oceanic_ib", "oceanic_ii", "oceanic_iii", "coastal_1c"], current=(0.0, 0.5)),
}


def asset(theme: str, aid: str) -> str:
    return f"{ASSET_ROOT}/{theme}/{aid}/{aid}_1k_clean.usdc"  # sim_eval/clean_polyhaven.py


def place_asset(stage: Usd.Stage, path: str, usd: str, pos, yaw=0.0, tilt=(0.0, 0.0), scale=1.0, refl=1.0,
                approx="none") -> Usd.Prim:
    """Reference a model, place it, make every mesh inside a static collider and label it for the sonar."""
    x = UsdGeom.Xform.Define(stage, path)
    x.GetPrim().GetReferences().AddReference(usd)
    place(x.GetPrim(), pos, yaw, tilt)
    if scale != 1.0:
        x.AddScaleOp().Set(Gf.Vec3f(*(scale if isinstance(scale, (tuple, list)) else (scale,) * 3)))
    for p in Usd.PrimRange(x.GetPrim()):
        if p.IsA(UsdGeom.Mesh):
            add_collider(p, approx)
    set_reflectivity(x.GetPrim(), refl)
    return x.GetPrim()


def strip_rigging(stage: Usd.Stage, root: Usd.Prim, deck: float = 3.5, max_h: float = 11.0) -> int:
    """Make a sailing-ship model a wreck: deactivate sails, rigging and masts (meshes starting above the deck, taller
    than ``max_h`` or named sail / rigging), measured in the model's own frame."""
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    drop = []
    for p in Usd.PrimRange(root):  # decide first, deactivate after (deactivation expires child prims)
        if not p.IsA(UsdGeom.Mesh):
            continue
        r = bc.ComputeRelativeBound(p, root).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        name = p.GetName().lower()
        if r.GetMin()[2] > deck or (r.GetMax()[2] - r.GetMin()[2]) > max_h or "sail" in name or "rigging" in name:
            drop.append(p.GetPath())
    for path in drop:
        stage.GetPrimAtPath(path).SetActive(False)
    return len(drop)


def water_surface(stage, size, z, rng):
    surf = box_mesh(stage, "/Scene/WaterSurface", (size, size, 0.01))
    place(surf.GetPrim(), (0, 0, z + 0.005))
    m = UsdShade.Material.Define(stage, "/Scene/Looks/WaterSurface")
    sh = UsdShade.Shader.Define(stage, "/Scene/Looks/WaterSurface/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.02, 0.05, 0.06))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rng.uniform(0.05, 0.25)))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rng.uniform(0.55, 0.8)))
    sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(surf.GetPrim()).Bind(m)
    UsdGeom.PrimvarsAPI(surf).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    set_reflectivity(surf.GetPrim(), float(rng.uniform(0.6, 1.0)))


def lights(stage, rng, depth):
    k = float(rng.uniform(0.05, 0.2))  # downwelling attenuation [1/m]
    sun = UsdLux.DistantLight.Define(stage, "/Scene/Sun")
    sun.CreateIntensityAttr(float(rng.uniform(250, 700)) * math.exp(-k * depth))
    sun.CreateAngleAttr(float(rng.uniform(2, 15)))
    sun.CreateColorAttr(Gf.Vec3f(0.8, 0.93, 1.0))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(float(rng.uniform(-25, 25)), float(rng.uniform(-25, 25)), 0))
    dome = UsdLux.DomeLight.Define(stage, "/Scene/Ambient")
    dome.CreateIntensityAttr(float(rng.uniform(15, 50)) * math.exp(-0.5 * k * depth))
    dome.CreateColorAttr(Gf.Vec3f(0.35, 0.6, 0.85))


def generate_theme(theme: str, seed: int, out_path: str, size: float = 60.0, res: float = 0.5, clear_radius: float = 6.0,
                   albedo_res: int = 4096) -> dict:
    T = THEMES[theme]
    rng = np.random.default_rng(seed)
    kind = str(rng.choice(T["terrains"]))
    bed = str(rng.choice(T["beds"]))
    bed_tex = str(rng.choice(SEABEDS[bed][0]))
    bed_refl = float(rng.uniform(*SEABEDS[bed][1]))
    n = int(size / res) + 1
    h = heightfield(rng, kind, n, size) * (0.5 if theme != "wreck" else 1.0)
    h -= h[n // 2, n // 2]
    D = float(rng.uniform(*T["depth"]))  # water surface height above the seabed at the centre
    stage = new_stage(out_path)
    seabed_layer(stage, rng, out_path, h, size, kind, bed, bed_tex, bed_refl, albedo_res)
    for g in ("Structures", "Objects", "Debris"):
        UsdGeom.Xform.Define(stage, f"/Scene/{g}")
    zs = lambda x, y: sample_height(h, size, x, y)  # noqa: E731
    obstacles = []
    half = size / 2

    def free_xy(margin=4.0, clear=clear_radius, avoid_y=None):
        for _ in range(80):
            x, y = rng.uniform(-half + margin, half - margin, 2)
            if math.hypot(x, y) > clear and (avoid_y is None or y < avoid_y):
                return float(x), float(y)
        return float(x), float(y)

    def debris(ids, count, theme_dir, scale=(0.8, 1.3), refl=(1.2, 1.8), avoid_y=None):
        for i in range(count):
            aid = str(rng.choice(ids))
            x, y = free_xy(2.0, 2.5, avoid_y)
            lying = rng.uniform() < 0.5
            place_asset(stage, f"/Scene/Debris/{aid}_{i}", asset(theme_dir, aid), (x, y, zs(x, y) - 0.05), float(rng.uniform(0, 360)),
                        (float(rng.choice([0.0, 90.0])) if lying else float(rng.uniform(-10, 10)), float(rng.uniform(-10, 10))),
                        float(rng.uniform(*scale)), float(rng.uniform(*refl)))
            obstacles.append({"type": aid, "center": [x, y, zs(x, y)]})

    concrete = textured_material(stage, "/Scene/Looks/Concrete", str(rng.choice(["Concrete034", "Concrete031", "Concrete033"])),
                                 tuple(float(c) for c in rng.uniform(0.55, 0.9, 3)), float(rng.uniform(0.2, 0.4)))
    steel = textured_material(stage, "/Scene/Looks/Steel", str(rng.choice(["Rust004", "Metal049A", "CorrugatedSteel005"])),
                              tuple(float(c) for c in rng.uniform(0.6, 0.9, 3)), 0.5, metallic=0.4)
    wall_y = None
    if theme == "harbor":
        # quay wall along +y, piers sticking out of it, fenders, moored buoys, a channel marker, debris
        wall_y = half - 8.0
        wall = box_mesh(stage, "/Scene/Structures/Quay", (size, 2.0, D + 4.0))
        place(wall.GetPrim(), (0, wall_y + 1.0, (D + 4.0) / 2 - 2.5))
        solid(wall.GetPrim(), concrete, float(rng.uniform(1.4, 1.9)))
        obstacles.append({"type": "quay", "aabb": [-half, wall_y, -3, half, wall_y + 2, D + 1.5]})
        for i in range(int(rng.integers(4, 12))):  # fender tyres on the wall face
            x = float(rng.uniform(-half + 3, half - 3))
            place_asset(stage, f"/Scene/Objects/fender_{i}", asset("harbor", "old_tyre"), (x, wall_y - 0.1, D - float(rng.uniform(0.2, 1.5))),
                        0.0, (0.0, 0.0), float(rng.uniform(1.0, 1.6)), 1.4)
        for i in range(int(rng.integers(1, 4))):  # piers: modular_wooden_pier (19 m long along its y), scaled to depth
            x = float(rng.uniform(-half + 6, half - 6))
            s = (D + 2.5) / 7.52
            yaw = 0.0
            place_asset(stage, f"/Scene/Structures/pier_{i}", asset("harbor", "modular_wooden_pier"),
                        (x, wall_y - 19.0 * s / 2, zs(x, wall_y - 10) - 1.0 + 0.99 * s), yaw, (0.0, 0.0), s, float(rng.uniform(1.0, 1.5)))
            obstacles.append({"type": "pier", "aabb": [x - 1.6 * s, wall_y - 19.0 * s, -3, x + 1.6 * s, wall_y, D + 2]})
        for i in range(int(rng.integers(1, 4))):  # moored buoys: float at the surface, chain to a concrete clump
            x, y = free_xy(5.0, 5.0, wall_y - 3)
            zb = zs(x, y)
            place_asset(stage, f"/Scene/Objects/buoy_{i}", asset("harbor", "ocean_buoy"), (x, y, D - 0.4), float(rng.uniform(0, 360)), (0, 0), 1.0, 1.5)
            place_asset(stage, f"/Scene/Objects/clump_{i}", asset("harbor", "concrete_road_barrier"), (x, y, zb - 0.1), float(rng.uniform(0, 360)), (0, 0), 1.0, 1.6)
            ch = cylinder_mesh(stage, f"/Scene/Objects/chain_{i}", 0.02, D - zb - 1.0, axis="Z")
            place(ch.GetPrim(), (x, y, (D - 1.0 + zb + 0.8) / 2))
            solid(ch.GetPrim(), steel, 1.8, "boundingCube")
            obstacles.append({"type": "mooring", "center": [x, y, zb]})
        if rng.uniform() < 0.6:
            x, y = free_xy(6.0, 8.0, wall_y - 5)
            place_asset(stage, "/Scene/Objects/marker", asset("harbor", "lateral_sea_marker"), (x, y, D - 1.0), float(rng.uniform(0, 360)), (0, 0), 1.0, 1.7)
        debris(["Barrel_01", "barrel_03", "wooden_crate_01", "plastic_crate_01", "old_tyre", "dead_tree_trunk", "concrete_road_barrier", "lifebuoy"],
               int(rng.integers(10, 30)), "harbor", avoid_y=wall_y - 1.5)
    elif theme == "dam":
        # sloped concrete dam face along +y with intake pipes and grates
        wall_y = half - 10.0
        thick = 6.0
        wall = box_mesh(stage, "/Scene/Structures/Dam", (size + 4, thick, D + 8.0))
        tilt = float(rng.uniform(5, 15))
        place(wall.GetPrim(), (0, wall_y + thick / 2, (D + 8.0) / 2 - 3.0), 0.0, (-tilt, 0.0))
        solid(wall.GetPrim(), concrete, float(rng.uniform(1.4, 1.9)))
        obstacles.append({"type": "dam", "aabb": [-half, wall_y - 1.5, -3, half, wall_y + thick, D + 5]})
        for i in range(int(rng.integers(2, 6))):  # intake pipes protruding from the face
            x = float(rng.uniform(-half + 5, half - 5))
            r = float(rng.uniform(0.4, 1.0))
            z = float(rng.uniform(1.0, max(1.5, D - 3)))
            ln = float(rng.uniform(3, 8))
            p = cylinder_mesh(stage, f"/Scene/Structures/intake_{i}", r, ln, axis="X", seg=24)
            place(p.GetPrim(), (x, wall_y - ln / 2 + 1.0, zs(x, wall_y - 2) + z), 90.0)
            solid(p.GetPrim(), steel, float(rng.uniform(1.6, 2.0)))
            obstacles.append({"type": "intake", "aabb": [x - r, wall_y - ln, zs(x, wall_y - 2) + z - r, x + r, wall_y + 1, zs(x, wall_y - 2) + z + r]})
            place_asset(stage, f"/Scene/Objects/grate_{i}", asset("dam", "water_manhole_cover"), (x, wall_y - ln + 1.0, zs(x, wall_y - 2) + z),
                        90.0, (90.0, 0.0), 2.6 * r, 1.8)
        for i in range(int(rng.integers(1, 4))):
            x = float(rng.uniform(-half + 5, half - 5))
            place_asset(stage, f"/Scene/Objects/pipes_{i}", asset("dam", str(rng.choice(["modular_pipes", "modular_industrial_pipes_01"]))),
                        (x, wall_y - 1.5, zs(x, wall_y - 2) + 1.0), 0.0, (0, 0), float(rng.uniform(1.0, 1.6)), 1.8)
        debris(["concrete_road_barrier_02", "metal_jerrycan", "propane_tank", "rusted_wheel_rim_01"], int(rng.integers(6, 16)), "dam", avoid_y=wall_y - 2)
        debris(["dead_tree_trunk", "Barrel_01", "old_tyre"], int(rng.integers(3, 10)), "harbor", avoid_y=wall_y - 2)
    else:  # wreck in open water
        ship = str(rng.choice(["dutch_ship_medium", "ship_pinnace"]))
        x, y = free_xy(12.0, 12.0)
        s = float(rng.uniform(0.7, 1.0)) if ship == "ship_pinnace" else float(rng.uniform(0.8, 1.1))
        bury = float(rng.uniform(1.0, 2.5))
        roll = float(rng.choice([-1, 1]) * rng.uniform(8, 35))
        wreck = place_asset(stage, "/Scene/Structures/wreck", asset("wreck", ship), (x, y, zs(x, y) - bury), float(rng.uniform(0, 360)),
                            (roll, float(rng.uniform(-5, 5))), s, float(rng.uniform(1.4, 2.0)))
        strip_rigging(stage, wreck)
        L = (42.0 if ship == "ship_pinnace" else 24.0) * s
        obstacles.append({"type": "wreck", "center": [x, y, zs(x, y)], "radius": L / 2})
        for i in range(int(rng.integers(1, 5))):
            cx, cy = x + float(rng.uniform(-L / 2, L / 2)), y + float(rng.uniform(-L / 2, L / 2))
            place_asset(stage, f"/Scene/Objects/cannon_{i}", asset("wreck", "cannon_01"), (cx, cy, zs(cx, cy) - 0.3), float(rng.uniform(0, 360)),
                        (float(rng.uniform(-20, 20)), 0.0), 1.0, 1.9)
        for i in range(int(rng.integers(1, 3))):
            rx, ry = free_xy(6.0, 8.0)
            place_asset(stage, f"/Scene/Objects/rocks_{i}", asset("wreck", "rock_moss_set_01"), (rx, ry, zs(rx, ry) - 0.3),
                        float(rng.uniform(0, 360)), (0, 0), float(rng.uniform(0.7, 1.4)), float(rng.uniform(1.1, 1.5)))
        for i in range(int(rng.integers(3, 9))):
            bx, by = free_xy(3.0, 4.0)
            place_asset(stage, f"/Scene/Objects/boulder_{i}", asset("wreck", "boulder_01"), (bx, by, zs(bx, by) - 0.2),
                        float(rng.uniform(0, 360)), (0, 0), float(rng.uniform(0.5, 1.6)), float(rng.uniform(1.0, 1.5)))
        debris(["root_cluster_01", "can_rusted", "rock_07", "rock_09", "stone_01"], int(rng.integers(6, 16)), "wreck", (0.8, 2.0), (0.9, 1.4))
        debris(["Barrel_01", "wooden_crate_01"], int(rng.integers(2, 6)), "harbor")
    water_surface(stage, size, D, rng)
    lights(stage, rng, D)
    stage.GetRootLayer().Save()
    m = 6.0
    y_hi = (wall_y - 2.0) if wall_y is not None else half - m
    meta = {"seed": seed, "kind": theme, "terrain": kind, "seabed": bed, "texture": bed_tex, "seabed_reflectivity": bed_refl,
            "size": size, "depth": D, "water_type": str(rng.choice(T["water"])), "current": list(T["current"]),
            "water": {"x": [-half + m, half - m], "y": [-half + m, y_hi], "z": [float(h.min()), D - 0.3]},
            "height_range": [float(h.min()), float(h.max())], "obstacles": obstacles}
    with open(os.path.splitext(out_path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    np.save(os.path.splitext(out_path)[0] + "_height.npy", h.astype(np.float32))
    return meta

