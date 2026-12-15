#!/bin/bash
# Experiment B: 100 val scenes, seed 0, same env/workers as the official noise-0.8 run (T4).
# Runs from Diane's repo folder (read-only for this account); outputs go to this account's home.
# One evaluate.py call per config; a config whose done-marker exists is skipped (rerun to resume).
set -o pipefail
D=/home/ext_suh7_engineering_upenn_edu
PY=$D/cis6280-final-project/.venv/bin/python
cd $D/cis6280-final-project
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
OUT=$HOME/eval-runs/expb
mkdir -p $OUT
echo "start $(date) commit $(git rev-parse --short HEAD) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
git diff --stat
run() {   # $1 = name, $2 = config json
  if [ -f "$OUT/done.$1" ]; then echo "$1 done, skipping"; return 0; fi
  echo "$1 start $(date)"
  $PY -m assignment.training.planning.evaluate \
    /opt/stack-assets/stack-baseline/df-smwm-c1-sigma04.pt \
    --world-model /opt/stack-assets/stack-baseline/smwm-c3.pt --kind goal \
    --goals $D/stack-assets-diane/goals-val300-every80/goals.npz \
    --scenes 100 --target-count 4 --horizon 1795 --sample-seeds 0 --workers 2 \
    --out-dir $OUT/$1 --configs "$2" || { echo "$1 FAILED $(date)"; exit 1; }
  touch "$OUT/done.$1"; echo "$1 end $(date)"
}
B='"generate":16,"execute":1,"tau":0.25'
run n08_c16  "{\"candidates\":16,$B,\"noise_scale\":0.8}"
run base_c16 "{\"candidates\":16,$B}"
run n08_c8   "{\"candidates\":8,$B,\"noise_scale\":0.8}"
run n08_c32  "{\"candidates\":32,$B,\"noise_scale\":0.8}"
run n08_c4   "{\"candidates\":4,$B,\"noise_scale\":0.8}"
echo "all done $(date)"
