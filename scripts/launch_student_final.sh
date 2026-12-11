#!/bin/bash
# The final student configuration (stage S1: DAgger pure distillation), in one place:
#   launch_student_final.sh "<gpus0> <gpus1> ..." <run_name> <teacher> <init_perception> [overrides...]
#     teacher: a name in $UTD_DATA_ROOT/teachers (v10a_2000, ...) or a path; its observation flags follow the name
#              (v11: privileged obs + seen-only obstacle map, [vx, vz, wz] actions with slow reverse; v11a: + a target
#              that keeps clear of the tracker; v9 / v10a: privileged obs +
#              obstacle map; v8 / v10b: privileged obs only)
#     init_perception: scripts/pretrain_perception.py checkpoint, or "none" (ImageNet-initialised encoders)
#     overrides: any train_student.py flags; given last, they win (e.g. --real_weight 0 --max_iterations 600)
# Env as the v10 teachers were trained (clutter + weave + kicks, 150 s); attention fusion with ResNet-18 token encoders,
# sim token supervision, real-data co-training (RGBS50 + UATD), bf16 updates, 48 steps x 16 mini-batches x 4 epochs, teacher-driven for 200
# iterations then a 500-iteration hand-over, 1000 iterations. GPU groups: see launch_student_ddp.sh.
# Needs UTD_DATA_ROOT (see launch_student_ddp.sh); the real-data co-training sets are read from $UTD_DATA_ROOT/perception.
: "${UTD_DATA_ROOT:?set UTD_DATA_ROOT}"
GPUS=$1; NAME=$2; T=$3; P=$4; shift 4
R=$UTD_DATA_ROOT/perception
[[ $T == */* ]] && TP=$T || TP=$UTD_DATA_ROOT/teachers/$T.pt
case $(basename $TP) in
  v11a*) TF="--privileged_teacher --teacher_map --map_seen_only --forward_only --target_avoids_tracker" ;;
  v11b*) TF="--privileged_teacher --teacher_map --forward_only --target_avoids_tracker" ;;  # all-round map (ablation)
  v11*) TF="--privileged_teacher --teacher_map --map_seen_only --forward_only" ;;
  v9*|v10a*) TF="--privileged_teacher --teacher_map" ;;
  v8*|v10b*) TF="--privileged_teacher" ;;
  *) echo "unknown teacher observation for $TP"; exit 1 ;;
esac
[ -f $TP ] || { echo "no teacher $TP"; exit 1; }
if [ "$P" = none ]; then PI=(); else [ -f $P ] || { echo "no $P"; exit 1; }; PI=(--init_perception $P); fi
cd "$(dirname "$0")" && exec bash launch_student_ddp.sh "$GPUS" $NAME --teacher $TP $TF "${PI[@]}" \
  --num_envs 512 --max_iterations 1000 --num_steps_per_env 48 --mini_batches 16 --learning_epochs 4 --amp \
  --blend_warmup 200 --blend_decay 500 --clutter --target_weave --kicks --episode_s 150 \
  --rnn lstm --aux_vel --aux_self --aux_weight 0.5 --init_std 0.15 --modality_dropout 0.05 \
  --fusion attn --attn_weight 0.05 --attn_encoder resnet18 --tok_weight 0.2 \
  --real_rgbs50 $R/real_rgbs50 --real_uatd $R/real_uatd --real_weight 0.2 "$@"
