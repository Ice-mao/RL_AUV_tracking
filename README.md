# AO-UTracker

AO-UTracker learns to follow a moving underwater vehicle using a forward-looking imaging sonar, an RGB camera and proprioception. A geometry-aware encoder aligns camera and sonar features by azimuth. A recurrent student learns from a PPO teacher on its own rollouts, then predicts short sequences of velocity commands with flow matching.

## A closed-loop trajectory

![Overhead paths and world-frame heights of the tracker and target in a turbid simulated pool](docs/figures/pool-tracking.png)

One student rollout in Isaac Sim, in a turbid pool at difficulty level 4. Circles mark the two starting positions. The left panel shows horizontal motion at equal scale. The right panel shows how the tracker follows the target through changes in height. Both panels use the same 900 consecutive samples at 10 Hz (environment 0, episode 0, checkpoint iteration 1299). This is a qualitative example from a single simulation.

## Environment setup

Use a Linux x86-64 workstation with an RTX GPU and a CUDA 13-compatible NVIDIA driver. The rendering stack uses Python 3.12, Isaac Sim 6.2.0.0 and Isaac Lab 3.0. Isaac Sim wheels require glibc 2.35 or newer. Install Git and `uv` before starting. [NVIDIA installation guide](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)

From a directory where the two checkouts can live side by side:

```bash
git clone --single-branch --branch ao-utracker https://github.com/Ice-mao/RL_AUV_tracking.git AO-UTracker
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
uv sync --python 3.12 --extra isaacsim --extra rsl-rl
source .venv/bin/activate
cd ../AO-UTracker
uv pip install -e . pytest matplotlib scipy pillow trimesh pycollada
export ISAAC_PY="$(command -v python)"
export UTD_DATA_ROOT="$PWD/data"
export UTD_SIM_ROOT="$UTD_DATA_ROOT/sim"
export WANDB_MODE=offline
mkdir -p "$UTD_SIM_ROOT/assets_light" "$UTD_DATA_ROOT/teachers"
```

Verify the interpreter, GPU visibility and unit tests. The package installs as `ao-utracker` and uses the Python namespace `utracker`. Isaac Sim prompts for its license on first use.

```bash
python -c 'import sys, torch, utracker; from importlib.metadata import version; print(sys.executable, version("isaacsim"), version("rsl-rl-lib"), torch.cuda.is_available())'
python -m pytest -q tests
```

## From scene to policy

1. **Build a pool and vehicle visual.** The scene generator writes the USD, collision variant and distance field. Supply the BlueROV2 Heavy mesh from [bluerov2_gz](https://github.com/clydemcqueen/bluerov2_gz) and set `VEHICLE_DAE` to its local `bluerov2_heavy.dae` path. Additional scene families, optional real perception datasets and the expected directories are described in [the asset layout](utracker/paths.py).

   ```bash
   python -m utracker.sim.scenes --kind pool --num 1 --seed 0 --out_dir "$UTD_SIM_ROOT/scenes_v3"
   python scripts/build_vehicle_visual.py --src "${VEHICLE_DAE:?set the mesh path}" --out "$UTD_SIM_ROOT/assets_light/BROV_gz_heavy.usda"
   ```

2. **Train and export a teacher.** This example uses privileged state and a map of obstacles seen by the sensors. Set `TEACHER_CKPT` to a saved `model_*.pt` from the resulting run in `$UTD_DATA_ROOT/runs/track3d`. The student launcher uses the `v11a` filename prefix to select the matching observation and action settings.

   ```bash
   python scripts/train_track3d_teacher.py --headless --device cuda:0 --kinds pool --num_envs 64 --run_name pool_teacher \
     --privileged_actor --privileged_map --map_seen_only --forward_only --target_avoids_tracker --logger tensorboard
   python scripts/export_teacher.py --checkpoint "${TEACHER_CKPT:?set the teacher checkpoint}" --out "$UTD_DATA_ROOT/teachers/v11a_pool.pt"
   ```

3. **Distill a student.** This single-GPU example uses simulated observations, a 20-step flow head and TensorBoard. The launcher writes its background process log to `$UTD_DATA_ROOT/runs/student_pool_student_rank0.log`. Adjust the environment count to fit the GPU. For optional real-data supervision, see the RGBS50 and UATD converters and perception pretraining in [scripts](scripts/).

   ```bash
   bash scripts/launch_student_final.sh "0" pool_student v11a_pool none \
     --num_envs 32 --real_weight 0 --chunk_horizon 20 --chunk_head flow --logger tensorboard
   ```

4. **Evaluate and plot a rollout.** Set `STUDENT_CKPT` to a student checkpoint and keep its run configuration beside it. Recording with `--panels` writes the time series used by the plotting script. Selecting an episode keeps the paths from crossing an environment reset.

   ```bash
   python sim_eval/eval_student.py --checkpoint "${STUDENT_CKPT:?set the student checkpoint}" --level 4 --num_envs 4 --steps 900 --seed 7
   python sim_eval/record_video.py --checkpoint "$STUDENT_CKPT" --level 4 --kinds pool --num_envs 1 \
     --steps 900 --seed 7 --panels 10 --no_frames --out_dir "$UTD_DATA_ROOT/recording"
   python sim_eval/plot_trajectory.py "$UTD_DATA_ROOT/recording/env0/log.npz" \
     --episode 0 --out "$UTD_DATA_ROOT/recording/trajectory.png"
   ```

## Code guide

| Component | Entry point |
| --- | --- |
| Batched imaging sonar, camera and vehicle dynamics | [utracker/sim](utracker/sim/) |
| State-based teacher and rendered student tasks | [utracker/tasks](utracker/tasks/) |
| Acoustic–optical encoder and recurrent student | [student_model.py](utracker/distill/student_model.py) |
| Flow matching and action-chunk execution | [flow.py](utracker/distill/flow.py) |
| Evaluation, sensor ablations and recording | [sim_eval](sim_eval/) |

## Citation

```bibtex
@misc{meng2026aoutracker,
  author = {Meng, Ao and Hu, Zhangrui and Feng, Yunxuan and Hu, Liang},
  title  = {{AO-UTracker}: Learning Acoustic--Optical Policies for Underwater Active Target Tracking via On-Policy Distillation and Flow Matching},
  note   = {Under review},
  year   = {2026}
}
```

## License

AO-UTracker uses the [MIT license](LICENSE). The vendored OceanSim sensor code retains its [BSD-3-Clause license](sim_eval/oceansim_vendor/LICENSE).
