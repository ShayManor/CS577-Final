#!/usr/bin/env bash
# Set up NUANCE's three uv environments in the repo root:
#   .venv       Python 3.12  reward model, policy training (SFT, DPO, GRPO), scoring, analysis, rater server
#   .venv-hab   Python 3.9   habitat-sim 0.3.3 (built from source, headless, with Bullet): clip rendering, GRPO rollouts
#   .venv-loco  Python 3.11  MuJoCo Playground Spot walking controller (jax)
# Usage: bash setup.sh            (SKIP_HABITAT=1 skips the habitat-sim build, which takes 30-60 min)
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${MAX_JOBS:-$(nproc)}

# System packages: git, a C++ toolchain and EGL/OpenGL headers for the habitat-sim build, Mesa for software EGL.
if command -v apt-get >/dev/null; then
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
  $SUDO apt-get update -qq
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends \
    git git-lfs build-essential ca-certificates curl libegl-dev libgl-dev libopengl-dev libglvnd-dev \
    libegl1 libegl-mesa0 libgl1-mesa-dri libjpeg-dev zlib1g-dev ffmpeg >/dev/null
  # glvnd's pointer to NVIDIA's EGL, which the CUDA images lack; habitat renders on the GPU when the driver's
  # libEGL_nvidia is mounted (docker --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all), else on the CPU with Mesa
  [ -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}' \
    | $SUDO tee /usr/share/glvnd/egl_vendor.d/10_nvidia.json >/dev/null
fi

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

# 1. Training env
uv venv -q --allow-existing -p 3.12 .venv
uv pip install -q -p .venv torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -q -p .venv transformers==5.21.0 peft==0.21.2 accelerate==1.15.0 trl==1.17.1 datasets==5.2.0 \
  bitsandbytes==0.50.2 flash-linear-attention==0.6.0 huggingface_hub numpy scipy matplotlib pillow imageio \
  imageio-ffmpeg flask pytest nodeenv

# Rater frontend: Node from nodeenv (inside .venv), then a production build into rater/web/dist.
[ -x .venv/bin/npm ] || .venv/bin/nodeenv -q -p --node=22.12.0
(cd rater/web && PATH="$PWD/../../.venv/bin:$PATH" npm ci --silent && PATH="$PWD/../../.venv/bin:$PATH" npm run build --silent)

# 2. Walking-controller env (jax and flax pinned: brax 0.14.2 breaks on newer jax)
uv venv -q --allow-existing -p 3.11 .venv-loco
uv pip install -q -p .venv-loco "jax[cuda12]==0.7.2" flax==0.11.2 brax==0.14.2 mujoco==3.16.0 mujoco-mjx==3.16.0 \
  playground==0.2.0 pillow pytest

# 3. Habitat env
uv venv -q --allow-existing -p 3.9 .venv-hab
uv pip install -q -p .venv-hab numpy==1.26.4 scipy==1.13.1 numba==0.60.0 numpy-quaternion==2023.0.4 attrs gitpython \
  tqdm pillow==10.4.0 imageio imageio-ffmpeg huggingface_hub pygltflib matplotlib pytest "setuptools<72" wheel pip cmake ninja
if [ -z "${SKIP_HABITAT:-}" ] && ! .venv-hab/bin/python -c "import habitat_sim" 2>/dev/null; then
  mkdir -p .cache
  [ -d .cache/habitat-sim ] || git clone -q --branch v0.3.3 --recursive --shallow-submodules --depth 1 \
    https://github.com/facebookresearch/habitat-sim.git .cache/habitat-sim
  (cd .cache/habitat-sim && PATH="$PWD/../../.venv-hab/bin:$PATH" MAX_JOBS=$JOBS CMAKE_BUILD_PARALLEL_LEVEL=$JOBS \
    ../../.venv-hab/bin/python setup.py install --headless --with-bullet \
    --cmake-args="-DCMAKE_POLICY_VERSION_MINIMUM=3.5" > ../habitat-sim-build.log 2>&1) \
    || { tail -50 .cache/habitat-sim-build.log; exit 1; }
fi

echo "NUANCE setup done: .venv, .venv-loco$([ -z "${SKIP_HABITAT:-}" ] && echo ', .venv-hab')"
