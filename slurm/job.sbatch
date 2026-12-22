#!/bin/bash
# All 5 steps for one watermarker per array task (the order is in NAMES). Every step but the last resumes where
# it stopped, so after a timeout submit the same command again. No vLLM: LLaDA runs in transformers.
# Submit from the project folder, where logs/ must exist (SLURM does not create it):
#   mkdir -p logs && sbatch --array=0-4,7-8 slurm/job.sbatch
#   sbatch --array=5-6 --cpus-per-task=32 slurm/job.sbatch    # EXPEdit, ITSEdit: their detection uses all cores
# With a retriever of common.RETRIEVERS (outputs in out/retrievers/<retriever>/; needs the watermarked texts):
#   sbatch --array=0,4,8 --job-name=pll slurm/job.sbatch pll
#SBATCH --account=IscrC_VEC-ATCK
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --job-name=wm
#SBATCH --array=0-8
#SBATCH --output=./logs/%x_%A_%a.out

set -euo pipefail
set -x

python="$(conda env list | awk '$1 == "wm" {print $NF}')/bin/python"   # conda must be active when you submit
cd "$SLURM_SUBMIT_DIR"

export HF_HOME="$PWD/.cache/huggingface"    # same folder as in setup.sh
export NLTK_DATA="$PWD/nltk_data"
export XDG_CACHE_HOME="$PWD/.cache" TRITON_CACHE_DIR="$PWD/.cache/triton"   # not in $HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

NAMES=(KGW Unigram Unbiased DIP SynthID EXPEdit ITSEdit SEMSTAMP SIR)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
RETRIEVER=${1:-}                         # empty: ranking by watermark evidence

nvidia-smi -L
"$python" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot use the GPU'"   # else it would run on CPU

"$python" run_generate.py "$NAME"
[ -f "out/thresholds/$NAME.json" ] || "$python" run_calibrate.py "$NAME"
"$python" run_attack.py "$NAME" $RETRIEVER
"$python" run_detect.py "$NAME" $RETRIEVER
"$python" run_metrics.py "$NAME" $RETRIEVER
