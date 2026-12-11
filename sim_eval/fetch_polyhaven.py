"""Download Poly Haven (CC0) models as USD + textures for the scene generators (run where there is internet, then
rsync the folder to the GPU servers). Records each asset's info (dimensions, polycount) in info.json."""

import argparse
import json
import os
import sys
import urllib.request as U

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the repository (utracker.paths)
from utracker import paths  # noqa: E402

UA = {"User-Agent": "AO-UTracker-scene-builder"}
ASSETS = {
    "harbor": ["modular_wooden_pier", "old_tyre", "ocean_buoy", "lateral_sea_marker", "lifebuoy", "Barrel_01", "barrel_03",
               "wooden_crate_01", "plastic_crate_01", "concrete_road_barrier", "dead_tree_trunk"],
    "dam": ["modular_pipes", "modular_industrial_pipes_01", "concrete_road_barrier_02", "water_manhole_cover",
            "rusted_wheel_rim_01", "metal_jerrycan", "propane_tank"],
    "wreck": ["dutch_ship_medium", "ship_pinnace", "cannon_01", "boulder_01", "rock_moss_set_01", "rock_07", "rock_09",
              "stone_01", "root_cluster_01", "can_rusted"],
    "lab": ["steel_frame_shelves_01", "portable_searchlight", "security_camera_01"],
}


def get(url):
    return U.urlopen(U.Request(url, headers=UA), timeout=120).read()


def fetch(asset_id, res, out):
    d = os.path.join(out, asset_id)
    files = json.loads(get(f"https://api.polyhaven.com/files/{asset_id}"))
    e = files["usd"][res]["usd"]
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, os.path.basename(e["url"]))
    if not os.path.exists(dst):
        open(dst, "wb").write(get(e["url"]))
    for rel, t in e.get("include", {}).items():
        p = os.path.join(d, rel)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(get(t["url"]))
    info = json.loads(get(f"https://api.polyhaven.com/info/{asset_id}"))
    json.dump({"id": asset_id, "usd": os.path.basename(dst), "dimensions_mm": info.get("dimensions"),
               "polycount": info.get("polycount"), "license": "CC0", "url": f"https://polyhaven.com/a/{asset_id}"},
              open(os.path.join(d, "info.json"), "w"), indent=1)
    return dst, info.get("polycount")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=paths.sim("assets_scene", "polyhaven"))
    ap.add_argument("--res", default="1k")
    args = ap.parse_args()
    for theme, ids in ASSETS.items():
        for a in ids:
            try:
                dst, pc = fetch(a, args.res, os.path.join(args.out, theme))
                print(f"ok   {theme:6s} {a:30s} tris={pc} {os.path.getsize(dst) // 1024} KB", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"FAIL {theme:6s} {a:30s} {ex}", flush=True)
