#!/bin/bash
# run_stress.sh <gpu> <checkpoint> <tag> [scenario ...]: the stress suite (utracker/stress.py SUITE after a "nominal" run,
# or the scenarios given) at level 4, seed 1234, 512 envs x 150 s (long300: 300 s), one closed-loop run per scenario ->
# $UTD_DATA_ROOT/seval/stress/<tag>__<scenario>.json. Each run takes the GPU's evaluation lock on its own, so other
# evaluations can slot in between; finished scenarios are skipped, so a rerun resumes the suite.
#   bash sim_eval/run_stress.sh 0 $UTD_DATA_ROOT/seval/ckpt/s1swa_v11a/model_1399.pt s1swa
# Needs UTD_DATA_ROOT (data and outputs, see utracker/paths.py); optional: UTD_SIM_ROOT (default $UTD_DATA_ROOT/sim; its
# env.sh is sourced if present), ISAAC_PY (the Isaac Sim / Isaac Lab python, default "python").
: "${UTD_DATA_ROOT:?set UTD_DATA_ROOT}"
export UTD_DATA_ROOT UTD_SIM_ROOT=${UTD_SIM_ROOT:-$UTD_DATA_ROOT/sim}
G=$1; CK=$2; TAG=$3; shift 3
cd "$(dirname "$0")/.." || exit 1
[ -f "$UTD_SIM_ROOT/env.sh" ] && source "$UTD_SIM_ROOT/env.sh"
PY=${ISAAC_PY:-python}
export PYTHONPATH=$PWD
O=$UTD_DATA_ROOT/seval/stress; mkdir -p $O
S=("$@")
[ ${#S[@]} -gt 0 ] || S=(nominal $($PY -c "from utracker.stress import SUITE; print(' '.join(SUITE))"))
for s in "${S[@]}"; do
  out=$O/${TAG}__$s.json
  [ -f $out ] && continue
  st=(); [ "$s" = nominal ] || st=(--stress "$s")
  steps=1500; [ "$s" = long300 ] && steps=3000
  (
    flock 9
    CUDA_VISIBLE_DEVICES=$G timeout 7200 $PY sim_eval/eval_student.py --device cuda:0 --checkpoint $CK --level 4 \
      --num_envs 512 --steps $steps "${st[@]}" --out $out > ${out%.json}.log 2>&1 < /dev/null
  ) 9>/tmp/utd_seval_gpu$G.lock
done
