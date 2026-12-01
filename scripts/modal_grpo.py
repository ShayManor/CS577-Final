"""Finish the Scholar GRPO runs on Modal: resume each from its checkpoint, data parallel over 8 GPUs (torchrun).

The volume mirrors Scholar's /scratch/scholar/manors/nuance (runs/, hf/); modal_pack/{envs,repo}.tar.zst hold Scholar's
x86 habitat envs and sim/repo-near with its data, unpacked to local disk in each container.
    modal run scripts/modal_grpo.py::merge_rm
    modal run --detach scripts/modal_grpo.py::main --runs grpo-sft,grpo-kl500
"""
import modal

N = "/scratch/scholar/manors/nuance"
app = modal.App("nuance-grpo")
vol = modal.Volume.from_name("nuance-rmab")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("ffmpeg", "zstd", "libegl1", "libgl1", "libegl-mesa0", "libgl1-mesa-dri", "libglvnd0", "libgomp1", "libopengl0", "libglx0", "libglx-mesa0")
         .pip_install("torch==2.14.1", "torchvision==0.29.1", "transformers==5.21.0", "peft==0.21.2", "accelerate==1.15.0",
                      "trl==1.17.1", "datasets==5.2.0", "bitsandbytes==0.50.2", "flash-linear-attention", "huggingface_hub",
                      "imageio==2.38.1", "imageio-ffmpeg==0.8.0", "pillow", "scipy", "numpy", "matplotlib")
         .env({"HF_HOME": f"{N}/hf", "HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONFAULTHANDLER": "1"})
         .add_local_python_source("nuance")
         .add_local_dir("scripts", "/root/scripts"))
ARGS = {"grpo-sft": [], "grpo-kl500": ["--beta", "0.04"]}  # Scholar's grpo_chain.sh / grpo_near_chain.sh tails
S = f"{N}/sim"


def setup() -> None:
    """N: runs/ and hf/ on the volume, sim/ (envs, repo-near and its data) unpacked locally; train_policy from this repo."""
    import os, shutil, subprocess
    os.makedirs(S, exist_ok=True)
    for d in ("runs", "hf"):
        if not os.path.exists(f"{N}/{d}"):
            os.symlink(f"/vol/{d}", f"{N}/{d}")
    for t in ("envs", "repo"):
        subprocess.run(f"zstd -dc /vol/modal_pack/{t}.tar.zst | tar -x -C {N}", shell=True, check=True)
    r = f"{S}/repo-near"
    shutil.rmtree(f"{r}/nuance")
    shutil.copytree("/root/nuance", f"{r}/nuance")  # this repo's nuance (adds data parallel to train_policy)
    shutil.rmtree(f"{r}/scripts", ignore_errors=True)
    shutil.copytree("/root/scripts", f"{r}/scripts")


@app.function(image=image, volumes={"/vol": vol}, timeout=3 * 3600, cpu=16, memory=200 * 1024)
def merge_rm() -> None:  # runs/rm27-all/merged as on Scholar: the adapter folded into its bf16 base
    import os
    os.makedirs(N.rsplit("/", 1)[0], exist_ok=True)
    os.path.exists(N) or os.symlink("/vol", N)
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import json, torch
    a = f"{N}/runs/rm27-all/adapter"
    base = json.load(open(f"{a}/rm_meta.json")).get("model", "Qwen/Qwen3.8-27B")
    m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu")
    m = PeftModel.from_pretrained(m, a).merge_and_unload()
    m.save_pretrained(f"{N}/runs/rm27-all/merged")
    AutoProcessor.from_pretrained(base).save_pretrained(f"{N}/runs/rm27-all/merged")
    vol.commit()


@app.function(gpu="H100:1", image=image, volumes={"/vol": vol}, timeout=1800, cpu=16, memory=64 * 1024)
def egl_test(egl: str = "nvidia", workers: int = 3) -> str:  # nuance.rollout smoke, rendering on the GPU or with Mesa
    import os, subprocess
    setup()
    env = {**os.environ, "PYTHONPATH": f"{S}/repo-near", "NUANCE_HAB_PYTHON": f"{S}/envs/nuance/bin/python",
           "NUANCE_LOCO_PYTHON": f"{S}/envs/spot-loco/bin/python", "NUANCE_GPU_DEVICE": "0"}
    if egl == "mesa":
        env.update({"NUANCE_GPU_DEVICE": "-1", "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
                    "LP_NUM_THREADS": "5"})
    p = subprocess.run(f"date +%s.%N; {S}/envs/nuance/bin/python -m nuance.rollout smoke --batch data/batches/ctx-rate-02 "
                       f"--workers {workers} --out /tmp/smoke; date +%s.%N; ls -la /tmp/smoke", shell=True,
                       cwd=f"{S}/repo-near", env=env, capture_output=True, text=True)
    return p.stdout[-3000:] + p.stderr[-4000:]


@app.function(gpu=["H100:8", "A100-80GB:8", "L40S:8"], image=image, volumes={"/vol": vol}, timeout=24 * 3600, cpu=64, memory=640 * 1024)
def train(run: str, workers: int = 4, egl: str = "nvidia") -> None:
    """runs/<run> resumed from its latest checkpoint, 8 processes with `workers` rollout workers each."""
    import os, subprocess, threading
    setup()
    stop = threading.Event()
    threading.Thread(target=lambda: [vol.commit() for _ in iter(lambda: stop.wait(300), True)], daemon=True).start()
    env = {**os.environ, "PYTHONPATH": f"{S}/repo-near", "NUANCE_HAB_PYTHON": f"{S}/envs/nuance/bin/python",
           "NUANCE_LOCO_PYTHON": f"{S}/envs/spot-loco/bin/python", "OMP_NUM_THREADS": "4"}
    if egl == "mesa":
        env.update({"NUANCE_GPU_DEVICE": "-1", "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
                    "LP_NUM_THREADS": str(64 // (8 * workers))})
    o = f"{N}/runs/{run}"
    import shutil, time, torch
    gpus = torch.cuda.device_count()  # 8, or 4 on a fallback node: the step still has 128 completions
    env["NUANCE_ROLLOUTS"] = "/root/rollouts"  # clips on local disk: writing and reading them back on the volume broke both runs
    def save_logs():  # each rank's rollouts.jsonl back to the volume
        for r in range(gpus):
            if os.path.exists(f"/root/rollouts/rank{r}/rollouts.jsonl"):
                shutil.copy(f"/root/rollouts/rank{r}/rollouts.jsonl", f"{o}/rollouts/rollouts-rank{r}-{os.environ.get('MODAL_TASK_ID', 'x')}.jsonl")
    threading.Thread(target=lambda: [save_logs() for _ in iter(lambda: stop.wait(240), True)], daemon=True).start()
    try:
      for attempt in range(30):  # a crash (a rollout worker dying) resumes from the latest checkpoint
        if os.path.exists(f"{o}/final"):
            break
        print(f"attempt {attempt}", flush=True)
        subprocess.run(["torchrun", f"--nproc_per_node={gpus}", "--no-python", "bash", "-c",  # each process renders on its own GPU
                        'NUANCE_GPU_DEVICE=${NUANCE_GPU_DEVICE:-$LOCAL_RANK} exec python -u -m nuance.train_policy "$@"', "_", "grpo",
                        "--rm", f"{N}/runs/rm27-all/adapter", "--rm-side", "--rm-4bit", "--rm-merged", f"{N}/runs/rm27-all/merged",
                        "--no-4bit", "--out", o, "--batches", *[f"data/batches/ctx-rate-0{k}" for k in range(1, 7)],
                        "--sft", f"{N}/runs/sft", "--workers", str(workers), "--micro-batch", "4", *ARGS[run], "--resume"],
                       cwd=f"{S}/repo-near", env=env)
        vol.commit()
    finally:
        save_logs()
        stop.set()
        vol.commit()


@app.function(gpu=["B200:4", "H100:4", "A100-80GB:4", "H200:4"], image=image, volumes={"/vol": vol}, timeout=24 * 3600, cpu=64, memory=640 * 1024)
def train4(run: str, workers: int = 6, egl: str = "nvidia") -> None:  # train on a 4-GPU node, when no 8-GPU node is free
    train.local(run, workers, egl)


@app.local_entrypoint()
def main(runs: str = "grpo-sft,grpo-kl500", workers: int = 4, egl: str = "nvidia", four: bool = False) -> None:
    for r in runs.split(","):  # spawned calls outlive this client (run with --detach)
        print(r, (train4 if four else train).spawn(r, workers, egl).object_id)


@app.local_entrypoint()
def smoke(egl: str = "nvidia", workers: int = 3) -> None:
    print(egl_test.remote(egl, workers))


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=6 * 3600, cpu=32, memory=128 * 1024)
def evaluate(arm: str, ckpt: str, root: str = "eval3", greedy_only: bool = False, pool: int = 10) -> None:
    """The test-set evaluation of ideas8's policy_test*.sh for runs/<ckpt>: test_sample.py replies, then greedy and sample
    rollouts (test_rollout.py, sample_rollout.py) rendered here, laid out as score_policy_clips.py reads /vol/<root>."""
    import os, shutil, subprocess
    setup()
    T, R, r = "/vol/ts5", f"/vol/{root}", f"{S}/repo-near"
    subprocess.run(f"zstd -dc /vol/modal_pack/hssd-extra.tar.zst | tar -x -C {r}/data/scene_datasets/hssd-hab", shell=True,
                   check=True)  # the test scenes' HSSD files, which Scholar's training copy lacks
    B = [f"data/batches/ctx-test-0{k}" for k in range(1, 5)]
    if not os.path.exists(f"{T}/out/{arm}.jsonl") or sum(1 for _ in open(f"{T}/out/{arm}.jsonl")) < 139:
        os.makedirs(f"{T}/ckpt/{arm}", exist_ok=True)  # replies already on the volume (ideas8's arms) need no adapter
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(f"{N}/runs/{ckpt}/{f}", f"{T}/ckpt/{arm}/{f}")
        subprocess.run(["python", "-u", "test_sample.py", arm, f"ckpt/{arm}", f"out/{arm}.jsonl", *B], check=True, cwd=T,
                       env={**os.environ, "PYTHONPATH": T})
        vol.commit()
    os.makedirs(R, exist_ok=True)
    shutil.copy(f"{T}/out/{arm}.jsonl", f"{R}/{arm}.jsonl")
    for b in B:  # the test batches beside the training ones, for the rollout workers
        os.path.exists(f"{r}/{b}") or os.symlink(f"{T}/{b}", f"{r}/{b}")
    env = {**os.environ, "PYTHONPATH": r, "NUANCE_HAB_PYTHON": f"{S}/envs/nuance/bin/python",
           "NUANCE_LOCO_PYTHON": f"{S}/envs/spot-loco/bin/python", "NUANCE_GPU_DEVICE": "0", "POOL": str(pool)}
    for f in ("test_rollout.py", "sample_rollout.py"):  # run from repo-near, whose nuance and data the workers use
        shutil.copy(f"{T}/{f}", f"{r}/{f}")
    g = f"data/policy-test-nothink/{arm}"  # the paths results.jsonl records, as on ideas8
    subprocess.run(["python", "-u", "test_rollout.py", f"{R}/{arm}.jsonl", g], check=True, cwd=r, env=env)
    shutil.copytree(f"{r}/{g}", f"{R}/{arm}", dirs_exist_ok=True)
    vol.commit()
    if not greedy_only:
        s = f"/mnt/data/nuance/policy-samples/{arm}"
        subprocess.run(["python", "-u", "sample_rollout.py", f"{R}/{arm}.jsonl", s], check=True, cwd=r, env=env)
        shutil.copytree(s, f"{R}/samples/{arm}", dirs_exist_ok=True)
        vol.commit()


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=6 * 3600, cpu=32, memory=128 * 1024)
def render(arms: str, out: str, root: str = "eval3", par: int = 8) -> None:
    """Full-size rating clips of the arms' greedy actions in /vol/<root> (ideas8's test_fullsize4.py, from /vol/ts5) into /vol/rate/<out>."""
    import os, shutil, subprocess
    setup()
    T, r = "/vol/ts5", f"{S}/repo-near"
    subprocess.run(f"zstd -dc /vol/modal_pack/hssd-extra.tar.zst | tar -x -C {r}/data/scene_datasets/hssd-hab", shell=True, check=True)
    os.makedirs(f"{r}/data/policy-test-nothink", exist_ok=True)
    for f in os.listdir(f"/vol/{root}"):  # replies and greedy results, as test_fullsize4.py reads them
        os.path.exists(f"{r}/data/policy-test-nothink/{f}") or os.symlink(f"/vol/{root}/{f}", f"{r}/data/policy-test-nothink/{f}")
    shutil.copy(f"{T}/test_fullsize4.py", f"{r}/test_fullsize4.py")
    shutil.copy(f"{T}/test_scenes.txt", f"{r}/test_scenes.txt")
    env = {**os.environ, "PYTHONPATH": r, "JAX_PLATFORMS": "cpu", "ARMS": arms, "NUANCE_LOCO_PYTHON": f"{S}/envs/spot-loco/bin/python",
           "NUANCE_GPU_DEVICE": "0", "HABITAT_EGL_DEVICE": "0"}
    o = f"/mnt/data/rate/{out}"
    os.makedirs(o, exist_ok=True)
    subprocess.run(f"xargs -P {par} -I{{}} sh -c '{S}/envs/nuance/bin/python test_fullsize4.py {{}} {o} > {o}-{{}}.log 2>&1 || echo failed {{}}' < test_scenes.txt",
                   shell=True, cwd=r, env=env, check=False)
    os.makedirs("/vol/rate", exist_ok=True)
    subprocess.run(f"cp {o}-*.log {o}/", shell=True)
    shutil.copytree(o, f"/vol/rate/{out}", dirs_exist_ok=True)
    vol.commit()


@app.local_entrypoint()
def render_main(arms: str, out: str, root: str = "eval3") -> None:
    print(out, render.spawn(arms, out, root).object_id)


@app.local_entrypoint()
def eval_main(arm: str, ckpt: str, root: str = "eval3", greedy_only: bool = False) -> None:
    print(arm, evaluate.spawn(arm, ckpt, root, greedy_only).object_id)
