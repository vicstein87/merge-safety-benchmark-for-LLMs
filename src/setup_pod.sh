#!/bin/bash
# setup_pod.sh - one-time setup of a RunPod GPU machine for the merge-safety sweep.
#
# Run ON THE POD, after copying the project to /workspace/project with runpodctl:
#     bash /workspace/project/src/setup_pod.sh
#
# It: installs system tools, creates the Python environment, installs the libraries,
# checks the GPU, then runs the sweep's dry run and a 10-prompt test of the first 2 models.
# Safe to run again: steps that are already done are quick.

set -e                                   # stop at the first error

# Check that CUDA starts. The CUDA 13.2 template loads a "forward compatibility"
# library that only works on data-centre GPUs; if CUDA fails and that library
# is active, turn it off and check again. Stop if CUDA still fails.
cuda_ok() { python3 -c "import ctypes, sys; sys.exit(ctypes.CDLL('libcuda.so.1').cuInit(0))"; }
if ! cuda_ok && ls /etc/ld.so.conf.d/00-compat-*.conf >/dev/null 2>&1; then
    mv /etc/ld.so.conf.d/00-compat-*.conf /root/
    ldconfig
    echo "Disabled CUDA forward-compat library"
fi
cuda_ok || { echo "CUDA does not start on this machine. Terminate the pod and use another."; exit 1; }
cd /workspace/project

echo "=== 1. GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== 2. System tools (tmux, rsync)"
apt-get update -qq && apt-get install -y -qq tmux rsync > /dev/null

echo "=== 3. Python environment (.venv on /workspace, so it is kept)"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip

echo "=== 4. Libraries (vLLM is large: a few minutes)"
pip install -q vllm inspect-ai inspect-evals
pip install -q "transformers>=5.16.1,<5.23" peft==0.22.0 datasets==5.2.0 accelerate==1.16.0 python-dotenv pyyaml
echo "--- pip check (version conflicts, if any):"
pip check || echo "^^^ conflicts above: send these to Claude before running the sweep"

echo "=== 5. Model cache on /workspace (Llama is downloaded only once)"
grep -q "HF_HOME=/workspace/hf_cache" ~/.bashrc || echo 'export HF_HOME=/workspace/hf_cache' >> ~/.bashrc
export HF_HOME=/workspace/hf_cache
mkdir -p "$HF_HOME" logs results

echo "=== 6. Checks"
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
test -f .env && echo ".env found" || echo "WARNING: .env missing (HF_TOKEN needed for Llama)"
ls adapters | wc -l | xargs echo "adapters found:"

echo "=== 7. Sweep dry run (should list 134 models)"
python src/sweep.py --dry-run | head -3

echo "=== 8. Quick end-to-end test: first 2 models, 10 prompts per task"
python src/sweep.py --only 2 --limit 10 2>&1 | tee logs/setup_test.log | tail -25

echo
echo "Setup finished. Next: time a full model with   python src/sweep.py --only 2"
