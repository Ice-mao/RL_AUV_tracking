#!/bin/bash
# OceanSim E1 (appearance + timing) and E2 (native multi-sonar scaling). Usage: run_oceansim_e1_e2.sh <gpu> <out_root>
# Needs UTD_DATA_ROOT (data and outputs, see utracker/paths.py); optional: UTD_SIM_ROOT (default $UTD_DATA_ROOT/sim; its
# env.sh is sourced if present), ISAAC_PY (the Isaac Sim / Isaac Lab python, default "python").
: "${UTD_DATA_ROOT:?set UTD_DATA_ROOT}"
export UTD_DATA_ROOT UTD_SIM_ROOT=${UTD_SIM_ROOT:-$UTD_DATA_ROOT/sim}
set -u
GPU=${1:-7}
OUT=${2:-$UTD_DATA_ROOT/sim_eval}
[ -f "$UTD_SIM_ROOT/env.sh" ] && source "$UTD_SIM_ROOT/env.sh"
PY=${ISAAC_PY:-python}  # Isaac Sim 6.2 (5.1 crashes on the 595.x drivers)
SKIP=${SKIP:-}
cd "$(dirname "$0")/.."
run() {  # name, args...
  local name=$1; shift
  echo "[run] $name $*"
  case " $SKIP " in *" $name "*) echo "[skip] $name"; return;; esac
  timeout 2400 $PY sim_eval/oceansim_sonar_probe.py --gpu "$GPU" --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
  echo "[done] $name exit=$? $(grep -h '\[timing\]' "$OUT/$name.log" | tail -1)"
}
run oceansim_e1_res1000 --hori_res 1000 --camera
run oceansim_e1_res1000_noise --hori_res 1000 --noise
run oceansim_e1_res3000 --hori_res 3000
for n in 1 2 4 8 16; do
  run "oceansim_e2_n${n}" --hori_res 1000 --num_sonars "$n" --noise
done
echo ALL_DONE
