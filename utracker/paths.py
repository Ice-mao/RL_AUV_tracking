"""Where the data, the simulation assets and the outputs live.

Two roots, set by environment variables:

    UTD_DATA_ROOT   teachers, training runs, perception data, real datasets, evaluation output
                    (default: <repository>/data)
    UTD_SIM_ROOT    scenes, vehicle visuals, textures and models of the scene generators, OceanSim assets
                    (default: $UTD_DATA_ROOT/sim)

Expected layout (only what a given script reads has to exist):

    $UTD_DATA_ROOT/
        teachers/                     exported teacher JITs (scripts/export_teacher.py), e.g. v11a_1500.pt
        runs/student/                 student runs (scripts/train_student.py --log_root)
        runs/track3d/                 teacher runs (scripts/train_track3d_teacher.py --log_root)
        perception/                   perception data: simulated shards (scripts/collect_perception.py), real_rgbs50/ and
                                      real_uatd/ (scripts/convert_rgbs50.py, scripts/convert_uatd.py)
        seval/                        evaluation output (sim_eval/run_stress.sh: seval/stress/)
        AO-UTracker/dataset/
            RGBS50/extracted/RGBS50/  RGBS50 (paired sonar / RGB sequences)
            UATD/v3_training/UATD_Training/
                                      UATD training split
    $UTD_SIM_ROOT/
        env.sh                        optional: sourced by the shell launchers (Isaac Sim / Vulkan environment)
        scenes_v3/                    scene set of the tracking env (utracker.sim.scenes, utracker.sim.scene_pool,
                                      utracker.sim.scene_themes; .usda + sidecar .json + distance fields)
        assets_light/                 vehicle visuals: BROV_gz_heavy.usda (scripts/build_vehicle_visual.py),
                                      BROV_light_20k.usda (sim_eval/make_light_brov.py)
        assets_scene/polyhaven/       Poly Haven CC0 models (sim_eval/fetch_polyhaven.py, sim_eval/clean_polyhaven.py)
        assets_scene/textures/ambientcg/
                                      ambientCG CC0 seabed textures
        mesh_obstacles/               mesh obstacles of the per-episode obstacle set (utracker.sim.mesh_obstacles)
        OceanSim_assets/              OceanSim's asset pack (MHL tank scene, BlueROV), for the OceanSim comparisons
"""

from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("UTD_DATA_ROOT", os.path.join(REPO_ROOT, "data"))
SIM_ROOT = os.environ.get("UTD_SIM_ROOT", os.path.join(DATA_ROOT, "sim"))


def data(*parts: str) -> str:
    """A path under UTD_DATA_ROOT."""
    return os.path.join(DATA_ROOT, *parts)


def sim(*parts: str) -> str:
    """A path under UTD_SIM_ROOT."""
    return os.path.join(SIM_ROOT, *parts)
