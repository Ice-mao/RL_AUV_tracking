"""USD spawners for the simulated vehicles."""

from __future__ import annotations

import os

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils

from . import rov

# BlueROV2 Heavy envelope [m] and the visual mesh's geometric centre in its own frame (the OceanSim CAD mesh, and our
# decimated copy, has its origin at the bottom of the frame)
ROV_BOX = (0.457, 0.575, 0.254)


def vehicle_box(usd_path: str) -> tuple:
    """Envelope (x forward, y left, z up) [m] of a vehicle visual or of its wrapped asset: the default prim's customData
    "utracker:box" (rov_asset writes it), else the BlueROV2 Heavy's ROV_BOX."""
    stage = Usd.Stage.Open(usd_path)  # (held: a prim of a released stage is expired)
    b = stage.GetDefaultPrim().GetCustomDataByKey("utracker:box")
    return tuple(float(v) for v in b) if b is not None else ROV_BOX


def rov_asset(visual_usd: str, out_usd: str | None = None, instanceable: bool = True) -> str:
    """Wrap a vehicle visual mesh into a vehicle asset whose root frame is the centre of mass (at the mesh's bounding-
    box centre, the height of the horizontal thrusters as in HoloOcean) with an invisible box collider of the visual's
    envelope (vehicle_box: ROV_BOX for the BlueROV2 visuals, the CAD envelope for a target built from STEP). Written once
    next to the visual (``*_rov.usda``) and reused. The visual is instanceable: all envs share one copy of the mesh
    (the 198k-triangle Heavy visual would otherwise take ~10 GB of ray-tracing structures at 512 envs); the sonar
    reflectivity label sits on the vehicle root, outside the instance."""
    out_usd = out_usd or os.path.splitext(visual_usd)[0] + "_rov.usda"
    if os.path.exists(out_usd) and os.path.getmtime(out_usd) >= os.path.getmtime(visual_usd):
        return out_usd
    src = Usd.Stage.Open(visual_usd)
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        src.GetDefaultPrim()).ComputeAlignedRange()
    c = (rng.GetMin() + rng.GetMax()) / 2
    box = vehicle_box(visual_usd)
    stage = Usd.Stage.CreateNew(out_usd) if not os.path.exists(out_usd) else Usd.Stage.Open(out_usd)
    stage.GetRootLayer().Clear()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/ROV")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("utracker:box", Gf.Vec3d(*box))
    vis = UsdGeom.Xform.Define(stage, "/ROV/Visual")
    vis.GetPrim().GetReferences().AddReference(os.path.abspath(visual_usd))
    vis.AddTranslateOp().Set(Gf.Vec3d(-c[0], -c[1], -c[2]))
    vis.GetPrim().SetInstanceable(instanceable)
    col = UsdGeom.Cube.Define(stage, "/ROV/Collision")
    col.CreateSizeAttr(1.0)
    col.AddScaleOp().Set(Gf.Vec3f(*box))
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)  # not rendered (camera, sonar)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    stage.GetRootLayer().Save()
    return out_usd


def spawn_rov(prim_path, cfg, translation=None, orientation=None, inertia=rov.INERTIA, gyroscopic=False,
              contact_report=True, damping=True, **kwargs):
    """BlueROV2 as a dynamic rigid body matching HoloOcean 2.0: 11.5 kg, measured principal inertia about the root
    frame (= COM), engine damping (linear 1.0, angular 0.75), gravity off (buoyancy cancels it exactly; the
    restoring torque is applied with the thruster wrench in rov.ThrusterPlant), box collider, contact reporting.
    ``damping=False`` for the Fossen plant (utracker.sim.vehicle), which supplies its own hydrodynamic damping.
    ``cfg.usd_path`` may be the raw visual mesh; it is wrapped by ``rov_asset`` first."""
    from dataclasses import replace

    from isaaclab.sim.spawners.from_files import from_files as _ff

    if not cfg.usd_path.endswith("_rov.usda"):
        cfg = cfg.replace(usd_path=rov_asset(cfg.usd_path)) if hasattr(cfg, "replace") else replace(cfg, usd_path=rov_asset(cfg.usd_path))
    prim = _ff.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for p in sim_utils.find_matching_prims(prim_path):
        UsdPhysics.RigidBodyAPI.Apply(p)
        mass = UsdPhysics.MassAPI.Apply(p)
        mass.CreateMassAttr(rov.MASS)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        px = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
        px.CreateDisableGravityAttr(True)
        # HoloOcean plant: engine damping; Fossen plant (vehicle.py): hydrodynamic damping is in the wrench -> 0
        px.CreateLinearDampingAttr(rov.LINEAR_DAMPING if damping else 0.0)
        px.CreateAngularDampingAttr(rov.ANGULAR_DAMPING if damping else 0.0)
        px.CreateEnableGyroscopicForcesAttr(bool(gyroscopic))
        if contact_report:
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
    return prim


def spawn_rov_fossen(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """BlueROV2 for the Fossen plant (utracker.sim.vehicle): no PhysX damping, gyroscopic forces on."""
    return spawn_rov(prim_path, cfg, translation, orientation, damping=False, gyroscopic=True, **kwargs)


def hide_visual(prim_path):
    """Hide the vehicle's mesh (the sensors and the collider stay): the tracker never sees itself, so the student env
    renders only the target's mesh."""
    for p in sim_utils.find_matching_prims(prim_path):
        vis = p.GetChild("Visual")
        if vis:
            UsdGeom.Imageable(vis).MakeInvisible()


def spawn_rov_hidden(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = spawn_rov(prim_path, cfg, translation, orientation, **kwargs)
    hide_visual(prim_path)
    return prim


def spawn_rov_fossen_hidden(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = spawn_rov_fossen(prim_path, cfg, translation, orientation, **kwargs)
    hide_visual(prim_path)
    return prim


def spawn_target_rov(prim_path, cfg, translation=None, orientation=None, damping=True, **kwargs):
    """The tracked vehicle: the BlueROV2 plant and inertia (the pilot's commands go through the same velocity-tracking
    plant whatever the visual), labelled with its sonar reflectivity. ``cfg.usd_path``: the target's visual
    (Track3DEnvCfg.target_usd, else the tracker's)."""
    from .scenes import set_reflectivity

    from pxr import UsdSemantics, Vt

    prim = spawn_rov(prim_path, cfg, translation, orientation, damping=damping, gyroscopic=not damping, **kwargs)
    for p in sim_utils.find_matching_prims(prim_path):
        set_reflectivity(p, 1.8)
        # a class label as well: the sonar's sim-to-real echo strength tells the target's pixels from the scene's
        UsdSemantics.LabelsAPI.Apply(p, "class").CreateLabelsAttr(Vt.TokenArray(["target_rov"]))
    return prim


def spawn_target_rov_fossen(prim_path, cfg, translation=None, orientation=None, **kwargs):
    return spawn_target_rov(prim_path, cfg, translation, orientation, damping=False, **kwargs)
