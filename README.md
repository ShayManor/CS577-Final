# NUANCE

## Setup

`setup.sh` uses [uv](https://docs.astral.sh/uv/) to build three environments in the repo root (tested in the `nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04` container):

| Env | Python | Runs |
|---|---|---|
| `.venv` | 3.12 | reward model, policy training (SFT, DPO, GRPO), scoring, analysis, rater server |
| `.venv-hab` | 3.9 | habitat-sim 0.3.3 (built from source): clip rendering and GRPO rollouts |
| `.venv-loco` | 3.11 | MuJoCo Playground Spot walking controller |

```bash
bash setup.sh                  # about 1 h, most of it the habitat-sim build
SKIP_HABITAT=1 bash setup.sh   # skip habitat-sim: everything except clip rendering and GRPO
source .venv/bin/activate
```

The code finds `.venv-hab` and `.venv-loco` on its own; set `NUANCE_HAB_PYTHON` or `NUANCE_LOCO_PYTHON` to use other interpreters. Habitat renders on the GPU when the container exposes NVIDIA's EGL (`docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all`) and on the CPU with Mesa otherwise; `NUANCE_GPU_DEVICE` overrides the choice.

Accept the HSSD license on Hugging Face, log in (`huggingface-cli login`), then fetch the assets:

```bash
.venv-hab/bin/python scripts/fetch_hssd.py configs/pilot_scenes.txt   # training scenes
.venv-hab/bin/python scripts/fetch_hssd.py configs/test_scenes.txt    # held-out test scenes
.venv-hab/bin/python -m habitat_sim.utils.datasets_download --uids hab_spot_arm --data-path data/
.venv-hab/bin/python scripts/make_yellow_spot.py
.venv-loco/bin/python scripts/train_spot_policy.py --terrain rough --out data/policies/spot_rough
```

## Overview

NUANCE (Natural-language Understanding of Ambiguous Navigation Commands in Environments) learns what vague navigation instructions such as "go a little faster" or "give the chair more room" mean, from human ratings of a simulated Boston Dynamics Spot. A reward model predicts the human rating of a clip, and a Qwen3.5-4B policy is trained against it with SFT and then GRPO. CS577 final project, Purdue, by Shay Manor and Henry Cheung.

## Data and sources

- **Dataset (clips and ratings):** [huggingface.co/datasets/ShayManor/NUANCE](https://huggingface.co/datasets/ShayManor/NUANCE)
- **Scenes:** [HSSD](https://3dlg-hcvc.github.io/hssd/) (Habitat Synthetic Scenes Dataset), Habitat build at [huggingface.co/datasets/hssd/hssd-hab](https://huggingface.co/datasets/hssd/hssd-hab) (gated, CC BY-NC 4.0)
- **Simulator:** [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) 0.3.3
- **Robot model:** Habitat's `hab_spot_arm` asset, downloaded with `habitat_sim.utils.datasets_download`
- **Walking controller:** Spot joystick policy from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
- **Base models:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (policy), [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (reward model)

## Reproduce

To skip clip generation and rating, download the dataset above, render the policy's top-down maps (they need the HSSD scenes), and start at step 3:

```bash
hf download ShayManor/NUANCE --repo-type dataset --local-dir data/nuance
.venv-hab/bin/python scripts/render_policy_maps.py data/nuance/clips
```

Steps 3 and 4 use the dataset's clips and the ratings in `data/ratings/rater-db/ratings.db`; for your own batch, pass its directory and the rater server's database instead.

1. **Generate clips:**
   ```bash
   .venv-hab/bin/python -m nuance.generate_instructions run --scenes configs/pilot_scenes.txt \
       --per-instruction 1 --batch-id ctx-001 --out data/batches/ctx-001 --workers 4
   ```
2. **Rate clips.** `setup.sh` builds the frontend; serve a batch:
   ```bash
   python -m rater.server --batch data/batches/ctx-001 --db data/ratings/ratings.db --host 0.0.0.0
   ```
3. **Train the reward model:**
   ```bash
   python -m nuance.reward_model train --ratings data/ratings/rater-db/ratings.db \
       --batches data/nuance/clips --out data/runs/rm-001
   ```
4. **Train the policy:** SFT warm-up, then GRPO against the reward model, with DPO from the same SFT adapter as a baseline. GRPO walks and renders every sampled action, so it needs `.venv-hab` and `.venv-loco`.
   ```bash
   python -m nuance.train_policy sft --ratings data/ratings/rater-db/ratings.db \
       --batches data/nuance/clips --out data/runs/sft-001
   python -m nuance.train_policy grpo --sft data/runs/sft-001 --rm data/runs/rm-001/adapter \
       --batches data/nuance/clips --out data/runs/grpo-001
   python -m nuance.train_policy dpo --ratings data/ratings/rater-db/ratings.db \
       --batches data/nuance/clips --sft data/runs/sft-001 --out data/runs/dpo-001
   ```
5. **Evaluate** on the held-out scenes in `configs/test_scenes.txt`: score policy clips with `scripts/score_policy_clips.py`, collect human ratings with the rater server, and summarize them with `scripts/human_eval.py`.

## Tests

```bash
.venv-hab/bin/python -m pytest tests/generator
.venv/bin/python -m pytest tests/rater tests/train
.venv-loco/bin/python -m pytest tests/loco
```

`tests/generator/test_{generate,render,scenes_context}.py` need the HSSD scenes and `tests/loco` needs the walking policy from Setup.

## License

Code: CC0 1.0 (`LICENSE`). Rendered clips inherit HSSD's CC BY-NC 4.0 license.
