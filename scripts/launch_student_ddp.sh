#!/bin/bash
# Multi-GPU student training on one host: one process (rank) per GPU pair (render GPU, learner GPU) or per single GPU
# (render + learn on one 48 GB card: ~19 + ~24 GB at 512 envs).
#   launch_student_ddp.sh "<gpus0> <gpus1> ..." <run_name> [train_student.py args...]   e.g. "0,1 2,3" or "1 2"
# Each rank renders its own --num_envs envs; rsl_rl averages the gradients over the ranks (NCCL) and rank 0 logs
# and saves. Every process sees only its GPUs, so LOCAL_RANK=1 (pair) / 0 (single) makes rsl_rl's learner device
# ("cuda:LOCAL_RANK") the right one.
# W&B as in launch_student.sh.
# Needs UTD_DATA_ROOT (data and outputs, see utracker/paths.py); optional: UTD_SIM_ROOT (default $UTD_DATA_ROOT/sim; its
# env.sh is sourced if present), ISAAC_PY (the Isaac Sim / Isaac Lab python, default "python").
: "${UTD_DATA_ROOT:?set UTD_DATA_ROOT}"
export UTD_DATA_ROOT UTD_SIM_ROOT=${UTD_SIM_ROOT:-$UTD_DATA_ROOT/sim}
PAIRS=($1); NAME=$2; shift 2
cd "$(dirname "$0")/.." || exit 1
[ -f "$UTD_SIM_ROOT/env.sh" ] && source "$UTD_SIM_ROOT/env.sh"
PY=${ISAAC_PY:-python}
export PYTHONPATH=$PWD
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$UTD_DATA_ROOT/wandb"
mkdir -p "$WANDB_DIR" "$UTD_DATA_ROOT/runs/student"
export WORLD_SIZE=${#PAIRS[@]} MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29531}
export UTRACKER_RUN_STAMP=$(date +%Y-%m-%d_%H-%M-%S)
for R in "${!PAIRS[@]}"; do
  if [[ ${PAIRS[$R]} == *,* ]]; then LR=1; else LR=0; fi
  CUDA_VISIBLE_DEVICES=${PAIRS[$R]} RANK=$R LOCAL_RANK=$LR setsid nohup $PY scripts/train_student.py \
    --device cuda:0 --learner_device cuda:$LR --run_name $NAME "$@" > $UTD_DATA_ROOT/runs/student_${NAME}_rank$R.log 2>&1 < /dev/null &
done
echo "started $NAME on GPU pairs ${PAIRS[*]} (world $WORLD_SIZE, wandb $WANDB_MODE)"
