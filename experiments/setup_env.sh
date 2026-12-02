#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# AME_Locomotion environment setup
#
#   Isaac Sim 5.1.0  +  Isaac Lab 2.3.2  +  RSL-RL 3.0.1 (local, patched)  +  PyTorch 2.7.0 (cu126)
#
# Usage:
#   bash experiments/setup_env.sh [env_name]
#
# Notes / gotchas this script handles (all observed during reproduction):
#   * isaaclab 2.3.2 on PyPI ships the whole repo as ``site-packages/isaaclab``
#     but does NOT install the isaaclab_tasks / isaaclab_rl / isaaclab_assets
#     sub-packages.  We copy the bundled source tree to .deps/ and install the
#     sub-packages editable from there (that is also where ``apps/*.kit`` lives).
#   * tensordict must be pinned to 0.9.1 (installed with --no-deps): newer
#     releases pull torch >= 2.9 and break the Isaac Sim 5.1 torch 2.7 pin.
#   * Isaac Sim needs the EULA accepted non-interactively: OMNI_KIT_ACCEPT_EULA=YES.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_NAME=${1:-ame_locomotion}
cd "$REPO_DIR"

echo "==> [1/7] creating conda env '${ENV_NAME}' (python 3.11)"
conda create -y -n "${ENV_NAME}" python=3.11
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"

echo "==> [2/7] pinning build tooling"
# setuptools >= 81 removed pkg_resources, which the flatdict sdist (an isaaclab
# dependency) still imports at build time -> pin it.
pip install --upgrade pip
pip install "setuptools==80.10.2" wheel

echo "==> [3/7] installing torch 2.7.0 (cu126) pinned by Isaac Sim 5.1"
pip install --index-url https://download.pytorch.org/whl/cu126 \
    "torch==2.7.0" "torchvision==0.22.0" "torchaudio==2.7.0"

echo "==> [4/7] installing Isaac Sim 5.1.0 + Isaac Lab 2.3.2"
pip install "isaaclab[isaacsim]==2.3.2"

echo "==> [5/7] installing Isaac Lab sub-packages from the bundled source tree"
rm -rf .deps/IsaacLab-2.3.2
mkdir -p .deps
python - <<'PY'
import os, shutil, isaaclab

src = os.path.dirname(os.path.realpath(isaaclab.__file__))  # site-packages/isaaclab
dst = os.path.join(os.getcwd(), ".deps", "IsaacLab-2.3.2")
shutil.copytree(src, dst)
print(f"copied {src} -> {dst}")
PY
pip uninstall -y isaaclab
pip install --no-deps \
    -e .deps/IsaacLab-2.3.2/source/isaaclab \
    -e .deps/IsaacLab-2.3.2/source/isaaclab_assets \
    -e .deps/IsaacLab-2.3.2/source/isaaclab_rl \
    -e .deps/IsaacLab-2.3.2/source/isaaclab_tasks

echo "==> [6/7] installing tensordict (pinned, no deps) required by RSL-RL 3.x"
pip install --no-deps "tensordict==0.9.1"

echo "==> [7/7] installing this project (local RSL-RL + ame_locomotion extension)"
pip install -e rsl_rl
pip install -e source/ame_locomotion

export OMNI_KIT_ACCEPT_EULA=YES
echo "==> done.  Activate with:  conda activate ${ENV_NAME}"
echo "    sanity check:"
echo "      python experiments/check_checkpoints.py"
echo "      python experiments/validate_env.py --task AME-G1-29DOF-v0 --num_envs 8 --steps 10 --headless"
