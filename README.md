# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## My Result (Planning Track)

Scaling the policy's starting noise by **0.8** when the planner samples candidates raises the mean number of stacked boxes from **1.41 to 2.03** on the full benchmark. The world model, the policy, the subgoals and the compute budget are the same as the course baseline.

Full benchmark: 300 validation scenes × policy seeds 0, 2, 3 (900 episodes), run with the unmodified [`evaluate.py`](assignment/training/planning/evaluate.py).

| Planner | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes |
|---|---|---|---|---|---|---|
| one sample, no goal (`LatentPolicyAgent`, course) | 81.4% | 35.7% | 8.6% | 1.1% | 99.4% | 1.27 |
| `GoalPlanningAgent`, 16 candidates (course baseline) | 85.2% | 41.4% | 11.8% | 2.4% | 99.1% | 1.41 |
| **`GoalPlanningAgent`, 16 candidates, noise scale 0.8 (ours)** | **89.2%** | **68.2%** | **34.9%** | **11.1%** | **100.0%** | **2.03** |

The two baseline rows come from the [planning track README](assignment/planning/README.md). The columns mean the same thing there. Our 95% confidence interval for mean boxes is 1.96–2.11 (bootstrap over scenes). By seed, mean boxes are 2.03 (seed 0), 2.08 (seed 2) and 1.99 (seed 3). Runs used a Tesla T4 with 2 workers and took about 4 hours per seed.

Config: `candidates=16, generate=16, execute=1, tau=0.25, noise_scale=0.8`. Compute ratio vs the baseline: **1.0×** (same number of candidates, world-model rollouts and denoising steps).

### Method

The course `GoalPlanningAgent` samples 16 candidate action chunks from the Diffusion Forcing policy, imagines each one with the world model, and executes the candidate whose predicted final latent is closest to the active subgoal (details in the [planning track README](assignment/planning/README.md#how-the-baseline-planner-works)).

The policy generates each chunk by integrating from Gaussian noise $x_1 \sim \mathcal{N}(0, I)$ at $t=1$ to an action chunk at $t=0$. We change only the starting point:

$$x_1 = s \cdot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I), \qquad s = 0.8.$$

Starting closer to zero noise pulls the samples toward the policy's most likely actions. Our hypothesis is that this removes many low-probability, erratic candidates, so the world model chooses among better options. Keeping $s$ just below 1 still leaves enough spread between the 16 candidates for the subgoal scoring to matter.

**How $s$ was chosen.** We tuned on a development set (the first 40 scenes of `scripted-val100-every80`) and only then ran the 300-scene benchmark once.

| Dev set (40 scenes) | seed 0 | seeds 0, 2, 3 |
|---|---|---|
| baseline ($s = 1.0$) | 1.43 | 1.42 |
| $s = 0.9$ | 1.83 | – |
| $s = 0.8$ | 1.93 | 2.04 |
| $s = 0.7$ | 1.90 | – |
| $s = 0.8$, 32 candidates (1.57× compute) | 2.23 | 2.03 |

Doubling the candidates did not help on average, so the final planner keeps the baseline's 16.

### Code changes

- [`assignment/training/training/policy.py`](assignment/training/training/policy.py): `DFPolicy.sample(..., noise_scale=1.0)` multiplies the starting noise by `noise_scale`. The default of 1.0 reproduces the course policy exactly.
- [`assignment/training/planning/agent.py`](assignment/training/planning/agent.py): `GoalPlanningAgent(..., noise_scale=1.0)` passes it to the policy when sampling candidates.

### Reproducing

After `bash scripts/setup.sh` and downloading the pretrained policy, world model and 300-scene subgoals (see the [training track](assignment/training/README.md), Stage 5), run once per seed:

```bash
export MUJOCO_GL=egl
for S in 0 2 3; do
  .venv/bin/python -m assignment.training.planning.evaluate <policy.pt> \
    --world-model <world_model.pt> --kind goal --goals <goals-val300-every80/goals.npz> \
    --scenes 300 --target-count 4 --horizon 1795 --sample-seeds $S --workers 2 --out-dir <out> \
    --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25,"noise_scale":0.8}'
done
```

The same scene and seed can give a different result from run to run (GPU rendering and floating-point nondeterminism), so compare the 900-episode mean rather than single episodes.

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.

## Submission notes (frozen code)

**Base and patch.** This repository is the course repo at commit
`9540172640099ac764e3eeca52d09265dbb018fb` plus an 11-line patch to
`assignment/training/planning/agent.py` and `assignment/training/training/policy.py`
(the `noise_scale` argument, see "Code changes"). The patch is also in `patch/noise.patch`.
`assignment/planning/colab.ipynb` was re-run and differs only in stored cell outputs.
The official runs were made with the patch uncommitted, so the `code` field in their JSON
files reads `9540172...-dirty`.

**Where the numbers come from.**
- `results/noise08-val300/`: the three official `evaluate.py` reports (300 scenes, seeds 0, 2, 3), with `run.sh` and `run.log`.
- `results/expb/`: score vs compute (baseline and N = 4, 8, 16, 32; 100 scenes, seed 0), with `run.sh` and `run.log`. The N = 16, c = 0.8 run is `expb/n08_c16`.
- `results/expa/`: noise-scale sweep (c = 0.7 and 0.9; 100 scenes, seed 0, N = 16), with `run.sh` and `run.log`. The c = 0.8 run and the baseline are the `n08_c16` and `base_c16` folders in `results/expb/`.
- `scripts/failure.py`: failure statistics, run on `results/noise08-val300/*.json`.
- `scripts/bootstrap_summary.py`: paired bootstrap intervals for Experiments A and B. Its paths are those of our VM (`~/eval-runs/expa`, `~/eval-runs/expb`); its printed output is `results/bootstrap_summary_output.txt`.
