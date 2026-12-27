#!/bin/bash
# run_fluency.py (our attack + LLM rewrite) or run_paraphrase.py (prompted paraphrase), then the usual detection
# and metrics. The arguments after the script are the script's, without the watermarker (from the array index):
#   sbatch --array=0,4,8 --job-name=fluency slurm/fluency.sbatch run_fluency.py self-information llada 0.3 \
#          meta-llama/Llama-3.1-8B-Instruct
#   sbatch --array=0,4,8 --job-name=paraphrase slurm/fluency.sbatch run_paraphrase.py 0.3 \
#          meta-llama/Llama-3.1-8B-Instruct
# Resumes where it stopped: after a timeout, submit the same command again.
#SBATCH --account=IscrC_VEC-ATCK
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --job-name=fluency
#SBATCH --output=./logs/%x_%A_%a.out

set -euo pipefail
set -x

python="$(conda env list | awk '$1 == "wm" {print $NF}')/bin/python"   # conda must be active when you submit
cd "$SLURM_SUBMIT_DIR"

export HF_HOME="$PWD/.cache/huggingface"
export NLTK_DATA="$PWD/nltk_data"
export XDG_CACHE_HOME="$PWD/.cache" TRITON_CACHE_DIR="$PWD/.cache/triton"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

NAMES=(KGW Unigram Unbiased DIP SynthID EXPEdit ITSEdit SEMSTAMP SIR)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}

"$python" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot use the GPU'"
SCRIPT=$1; shift
ATTACK=$("$python" "$SCRIPT" "$NAME" "$@" | tail -1)     # its last line: the output folder
"$python" run_detect.py "$NAME" "$ATTACK"
"$python" run_metrics.py "$NAME" "$ATTACK"
