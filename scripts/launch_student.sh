#!/bin/bash
# launch_student.sh <visible gpus, e.g. "0,3"> <run_name> [train_student.py args...]
# Needs UTD_DATA_ROOT (data and outputs, see utracker/paths.py); optional: UTD_SIM_ROOT (default $UTD_DATA_ROOT/sim; its
# env.sh is sourced if present), ISAAC_PY (the Isaac Sim / Isaac Lab python, default "python").
: "${UTD_DATA_ROOT:?set UTD_DATA_ROOT}"
export UTD_DATA_ROOT UTD_SIM_ROOT=${UTD_SIM_ROOT:-$UTD_DATA_ROOT/sim}
GPUS=$1; NAME=$2; shift 2
cd "$(dirname "$0")/.." || exit 1
[ -f "$UTD_SIM_ROOT/env.sh" ] && source "$UTD_SIM_ROOT/env.sh"
PY=${ISAAC_PY:-python}
export PYTHONPATH=$PWD
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$UTD_DATA_ROOT/wandb"
mkdir -p "$WANDB_DIR" "$UTD_DATA_ROOT/runs/student"
CUDA_VISIBLE_DEVICES=$GPUS setsid nohup $PY scripts/train_student.py --device cuda:0 \
  --run_name $NAME "$@" > $UTD_DATA_ROOT/runs/student_$NAME.log 2>&1 < /dev/null &
echo "started $NAME on GPUs $GPUS (wandb $WANDB_MODE)"
