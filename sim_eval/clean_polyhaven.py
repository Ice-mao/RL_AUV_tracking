"""Make downloaded Poly Haven USDs render fast and portably in RTX: point texture files at the local ./textures/
folder (the exports carry absolute paths from Poly Haven's build machine), drop the MaterialX (open_pbr) surface
output and node graphs (RTX compiles those to MDL slowly), keep the UsdPreviewSurface network. Writes
<id>_1k_clean.usdc next to the original. Needs OpenUSD (run in the isaac env)."""

import argparse
import glob
import os
import sys

from pxr import Sdf, Usd, UsdShade

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # the repository (utracker.paths)
from utracker import paths  # noqa: E402


def clean(usdc: str) -> str:
    out = usdc.replace("_1k.usdc", "_1k_clean.usdc")
    stage = Usd.Stage.Open(usdc)
    tex_dir = os.path.join(os.path.dirname(usdc), "textures")
    drop = []
    for prim in stage.Traverse():
        if prim.GetTypeName() == "NodeGraph":
            drop.append(prim.GetPath())
            continue
        if prim.IsA(UsdShade.Shader):
            sid = prim.GetAttribute("info:id").Get() if prim.GetAttribute("info:id") else ""
            if sid and str(sid).startswith("ND_"):
                drop.append(prim.GetPath())
                continue
            for a in prim.GetAttributes():
                v = a.Get()
                if isinstance(v, Sdf.AssetPath) and v.path:
                    name = os.path.basename(v.path)
                    if os.path.exists(os.path.join(tex_dir, name)):
                        a.Set(Sdf.AssetPath("./textures/" + name))
        if prim.IsA(UsdShade.Material):
            for prop in list(prim.GetProperties()):
                if "mtlx" in prop.GetName():
                    prim.RemoveProperty(prop.GetName())
    for p in sorted(drop, key=lambda p: -len(str(p))):
        stage.RemovePrim(p)
    stage.GetRootLayer().Export(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=paths.sim("assets_scene", "polyhaven"))
    args = ap.parse_args()
    for f in sorted(glob.glob(os.path.join(args.root, "*", "*", "*_1k.usdc"))):
        o = clean(f)
        print("cleaned", os.path.relpath(o, args.root), os.path.getsize(o) // 1024, "KB", flush=True)
