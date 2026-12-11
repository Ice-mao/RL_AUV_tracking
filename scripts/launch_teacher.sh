#!/bin/bash
# Launch teacher training on a server: bash scripts/launch_teacher.sh <gpu> <num_envs> <iters> <run_name> [extra args]
# Needs UTD_DATA_ROOT (data and outputs, see utracker/paths.py); optional: UTD_SIM_ROOT (default $UTD_DATA_ROOT/sim; its
# env.sh is sourced if present), ISAAC_PY (the Isaac Sim / Isaac Lab python, default "python").
: "${UTD_DATA_ROOT:?set UTD_DATA_ROOT}"
export UTD_DATA_ROOT UTD_SIM_ROOT=${UTD_SIM_ROOT:-$UTD_DATA_ROOT/sim}
GPU=$1; N=$2; IT=$3; NAME=$4; shift 4
cd "$(dirname "$0")/.." || exit 1
[ -f "$UTD_SIM_ROOT/env.sh" ] && source "$UTD_SIM_ROOT/env.sh"
PY=${ISAAC_PY:-python}
export PYTHONPATH=$PWD
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$UTD_DATA_ROOT/wandb"
mkdir -p "$UTD_DATA_ROOT/runs/track3d" "$WANDB_DIR"
CUDA_VISIBLE_DEVICES=$GPU nohup $PY scripts/train_track3d_teacher.py --device cuda:0 \
  --num_envs $N --max_iterations $IT --log_root $UTD_DATA_ROOT/runs/track3d --run_name $NAME "$@" \
  > $UTD_DATA_ROOT/runs/track3d_$NAME.log 2>&1 &
echo "launched $NAME on GPU $GPU (pid $!)"
