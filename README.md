# NUANCE

NUANCE (Natural-language Understanding of Ambiguous Navigation Commands in Environments) learns what vague navigation instructions such as "go a little faster" or "give the chair more room" mean, from human ratings of a simulated Boston Dynamics Spot. A reward model predicts the human rating of a clip, and a Qwen3.5-4B policy is trained against it with SFT and then GRPO. CS577 final project, Purdue, by Shay Manor and Henry Cheung.

## Data and sources

- **Dataset (clips and ratings):** [huggingface.co/datasets/ShayManor/NUANCE](https://huggingface.co/datasets/ShayManor/NUANCE)
- **Scenes:** [HSSD](https://3dlg-hcvc.github.io/hssd/) (Habitat Synthetic Scenes Dataset), Habitat build at [huggingface.co/datasets/hssd/hssd-hab](https://huggingface.co/datasets/hssd/hssd-hab) (gated, CC BY-NC 4.0)
- **Simulator:** [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) 0.3.3
- **Robot model:** Habitat's `hab_spot_arm` asset, downloaded with `habitat_sim.utils.datasets_download`
- **Walking controller:** Spot joystick policy from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
- **Base models:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (policy), [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (reward model)

## Setup

Three environments: `nuance` renders clips in Habitat (Python 3.9), `spot-loco` runs the MuJoCo walking controller (Python 3.11), and a training env holds the model code.

```bash
conda env create -f environment.yml          # nuance
conda env create -f environment-loco.yml     # spot-loco
conda create -n train python=3.11 && conda run -n train pip install torch transformers peft trl datasets scipy matplotlib imageio
```

Accept the HSSD license on Hugging Face, log in (`huggingface-cli login`), then fetch the assets:

```bash
conda activate nuance
python scripts/fetch_hssd.py configs/pilot_scenes.txt   # training scenes
python scripts/fetch_hssd.py configs/test_scenes.txt    # held-out test scenes
python -m habitat_sim.utils.datasets_download --uids hab_spot_arm --data-path data/
python scripts/make_yellow_spot.py
conda run -n spot-loco python scripts/train_spot_policy.py --terrain rough --out data/policies/spot_rough
```

Set `NUANCE_LOCO_PYTHON` if the `spot-loco` interpreter is not at `~/miniconda3/envs/spot-loco/bin/python`.

## Reproduce

To skip clip generation and rating, download the dataset above and start at step 3.

1. **Generate clips** (`nuance` env):
   ```bash
   python -m nuance.generate_instructions run --scenes configs/pilot_scenes.txt \
       --per-instruction 1 --batch-id ctx-001 --out data/batches/ctx-001 --workers 4
   ```
2. **Rate clips.** Build the frontend once, then serve a batch:
   ```bash
   (cd rater/web && npm install && npm run build)
   pip install -r requirements-rater.txt
   python -m rater.server --batch data/batches/ctx-001 --db data/ratings/ratings.db --host 0.0.0.0
   ```
3. **Train the reward model** (training env):
   ```bash
   python -m nuance.reward_model train --ratings data/ratings/ratings.db \
       --batches data/batches/ctx-001 --out data/runs/rm-001
   ```
4. **Train the policy:** SFT warm-up, then GRPO against the reward model. GRPO walks and renders every sampled action, so it needs the `nuance` and `spot-loco` envs on the same machine.
   ```bash
   python -m nuance.train_policy sft --ratings data/ratings/ratings.db \
       --batches data/batches/ctx-001 --out data/runs/sft-001
   python -m nuance.train_policy grpo --sft data/runs/sft-001 --rm data/runs/rm-001/adapter \
       --batches data/batches/ctx-001 --out data/runs/grpo-001
   ```
5. **Evaluate** on the held-out scenes in `configs/test_scenes.txt`: score policy clips with `scripts/score_policy_clips.py`, collect human ratings with the rater server, and summarize them with `scripts/human_eval.py`.

## Tests

```bash
pytest tests/generator tests/rater tests/train   # nuance env for generator, any env with flask for rater
pytest tests/loco                                # spot-loco env
```

## License

Code: CC0 1.0 (`LICENSE`). Rendered clips inherit HSSD's CC BY-NC 4.0 license.
