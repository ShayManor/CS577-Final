"""Reward-model input ablation (paper Figure 3) on Modal A100s: one container per arm, scripts/spark_rm.py under torchrun.

The volume mirrors Scholar's /scratch/scholar/manors/nuance (data/, runs/rm27-v2/adapter), so spark_rm.py runs unchanged.
    modal run scripts/modal_rmab.py::fetch_model
    modal run --detach scripts/modal_rmab.py::main
    modal volume get nuance-rmab runs/rmab-<arm>/history.json ...
"""
import modal

MODEL = "Qwen/Qwen3.8-27B"
N = "/scratch/scholar/manors/nuance"
app = modal.App("nuance-rmab")
vol = modal.Volume.from_name("nuance-rmab", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("ffmpeg")
         .pip_install("torch==2.14.1", "torchvision==0.29.1", "transformers==5.21.0", "peft==0.21.2", "accelerate==1.15.0",
                      "flash-linear-attention", "huggingface_hub", "imageio==2.38.1", "imageio-ffmpeg==0.8.0",
                      "pillow", "scipy", "numpy")
         .env({"HF_HOME": f"{N}/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false", "PYTHONFAULTHANDLER": "1", "NO_WATCHDOG": "1"})
         .add_local_python_source("nuance")
         .add_local_dir("scripts", "/root/scripts"))
C = (f"--batches {N}/data/ctx-rate-02 {N}/data/ctx-rate-05 --max-frames 32 --epochs 3 --lr 5e-5 --patience 10 "
     f"--grad-accum 1 --init-adapter {N}/runs/rm27-v2/adapter --resume --gpu-mem-gb 0").split()
ARMS = {"panel": ("full", []), "clip": ("full-clip", []), "ratio": ("full-ratio", []),
        "t75": ("full", ["--train-frac", "0.75"]), "t50": ("full", ["--train-frac", "0.5"])}


def link():  # the volume at Scholar's path, so spark_rm.py's hard-coded data dir resolves
    import os
    os.makedirs(os.path.dirname(N), exist_ok=True)
    if not os.path.exists(N):
        os.symlink("/vol", N)


@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600, cpu=8, memory=65536)
def fetch_model() -> None:
    link()
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL)
    vol.commit()


@app.function(gpu="A100-80GB:2", image=image, volumes={"/vol": vol}, timeout=12 * 3600, cpu=16, memory=196608)
def train(name: str) -> None:
    import subprocess, threading
    link()
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(300), True)], daemon=True).start()
    arm, extra = ARMS[name]
    try:
        subprocess.run(["torchrun", "--nproc_per_node=2", "--max-restarts=20", "/root/scripts/spark_rm.py", arm, f"{N}/runs/rmab-{name}", *C, *extra,
                        "--model", MODEL], check=True, cwd="/root", env={**__import__("os").environ, "HF_HUB_OFFLINE": "1"})
    finally:
        stop.set()
        vol.commit()


@app.function(gpu="A100-80GB", image=image, volumes={"/vol": vol}, timeout=6 * 3600, cpu=8, memory=98304)
def score(shard: str, root: str = "eval") -> None:  # reward-model scores of the test-set policy clips in /vol/<root> (score_policy_clips.py)
    import os, subprocess
    link()
    os.makedirs(f"{N}/eval-scores", exist_ok=True)  # outside eval/, whose *.jsonl are the arms
    try:
        subprocess.run(["python", "-u", "-m", "scripts.score_policy_clips", f"{N}/{root}", f"{N}/eval-scores/scores-{root}-{shard.replace('/', 'of')}.jsonl",
                        "--rm", f"{N}/runs/rm27-all/adapter", "--shard", shard], check=True, cwd="/root",
                       env={**__import__("os").environ, "HF_HUB_OFFLINE": "1", "PYTHONPATH": "/root"})
    finally:
        vol.commit()


@app.local_entrypoint()
def score_all(n: int = 4, root: str = "eval") -> None:
    for k in range(n):
        print(k, score.spawn(f"{k}/{n}", root).object_id)


@app.local_entrypoint()
def main(arms: str = ",".join(ARMS)) -> None:
    for a in arms.split(","):  # spawned calls outlive this client (run with --detach)
        print(a, train.spawn(a).object_id)
