#!/bin/bash
# Offline install of Isaac Sim 6.2 (pip) + Isaac Lab 3.0 (release/3.0.0) into an existing python environment
# (ISAAC_ENV, default $UTD_DATA_ROOT/envs/isaac62).
# Wheels: ISAAC_WHEELS (default $UTD_DATA_ROOT/wheels/isaac62), every wheel of the pinned requirements ISAAC_REQS (default
# $UTD_DATA_ROOT/wheels/isaac62_reqs.txt, uv's resolved closure exported from Isaac Lab's uv.lock), downloaded beforehand
# from the URLs pinned in uv.lock. Isaac Lab sources: ISAACLAB_DIR (default $UTD_SIM_ROOT/IsaacLab-3.0).
set -e
: "${UTD_DATA_ROOT:?set UTD_DATA_ROOT}"
UTD_SIM_ROOT=${UTD_SIM_ROOT:-$UTD_DATA_ROOT/sim}
ENV=${ISAAC_ENV:-$UTD_DATA_ROOT/envs/isaac62}
PY=$ENV/bin/python
W=${ISAAC_WHEELS:-$UTD_DATA_ROOT/wheels/isaac62}
REQ=${ISAAC_REQS:-$UTD_DATA_ROOT/wheels/isaac62_reqs.txt}
LAB=${ISAACLAB_DIR:-$UTD_SIM_ROOT/IsaacLab-3.0}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$UTD_DATA_ROOT/.cache/pip}

$PY -m pip install --no-index --find-links $W "setuptools>=70,<82" wheel 2>/dev/null || true
# The export is uv's full resolved closure (with Isaac Lab's override-dependencies applied); pip cannot
# reproduce those overrides, so install the pinned set as-is.
$PY -m pip install --no-index --no-deps --find-links $W -r $REQ
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_experimental isaaclab_newton isaaclab_ov isaaclab_physx \
         isaaclab_ppisp isaaclab_rl isaaclab_tasks isaaclab_tasks_experimental isaaclab_visualizers; do
  $PY -m pip install --no-index --no-deps --no-build-isolation -e $LAB/source/$p
done
OMNI_KIT_ACCEPT_EULA=YES $PY -c "import isaacsim, isaaclab, rsl_rl, torch; print('ok torch', torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
echo SETUP62_DONE
