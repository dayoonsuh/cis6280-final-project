#!/bin/bash
# Official benchmark: 300 val scenes x sample seeds 0,2,3, GoalPlanningAgent noise_scale=0.8.
# One evaluate.py call per seed; a seed whose report already exists is skipped (rerun this script to resume).
set -o pipefail
cd /home/ext_suh7_engineering_upenn_edu/cis6280-final-project
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl
OUT=/home/ext_suh7_engineering_upenn_edu/eval-runs/noise08-val300
CFG='{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.8}'
echo "start $(date) commit $(git rev-parse --short HEAD) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
git diff --stat
for S in 0 2 3; do
  if [ "$S" = 0 ]; then pat="*n300-h1795.json"; else pat="*n300-h1795.sample$S.json"; fi
  if ls $OUT/$pat >/dev/null 2>&1; then echo "seed $S done, skipping"; continue; fi
  echo "seed $S start $(date)"
  .venv/bin/python -m assignment.training.planning.evaluate /opt/stack-assets/stack-baseline/df-smwm-c1-sigma04.pt \
    --world-model /opt/stack-assets/stack-baseline/smwm-c3.pt --kind goal \
    --goals /home/ext_suh7_engineering_upenn_edu/stack-assets-diane/goals-val300-every80/goals.npz \
    --scenes 300 --target-count 4 --horizon 1795 --sample-seeds $S --workers 2 --out-dir $OUT \
    --configs "$CFG" || { echo "seed $S FAILED $(date)"; exit 1; }
  echo "seed $S end $(date)"
done
echo "all done $(date)"
