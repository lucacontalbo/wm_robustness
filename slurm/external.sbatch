#!/bin/bash
# One external attack (EXTERNAL.md) on one watermarker per array task (the order is in NAMES), then detection and
# metrics. Attack loops resume where they stopped: after a timeout, submit the same command again.
#   mkdir -p logs
#   sbatch --array=0-8 slurm/external.sbatch SIRA                      # attack + run_detect + run_metrics
#   sbatch --array=0,1 --gres=gpu:4 slurm/external.sbatch B4 train     # stages: see EXTERNAL.md
#   sbatch --array=0,1 slurm/external.sbatch train-texts 100000        # training texts (run_generate_train.py)
#   sbatch --array=0-8 slurm/external.sbatch base                      # watermarked texts + thresholds only
#   sbatch --array=0 slurm/external.sbatch WS-B0 base                  # WS (B0, D0): base responses; then WS-B0
#   sbatch --array=0 slurm/external.sbatch scores mip                  # an informed retriever's scores (informed/);
#                                                                      # then slurm/job.sbatch mip. ws: also conditional-frequency
# Usually all of this is submitted by slurm/submit_all.sh.
# GPUs per job (--gres=gpu:N): Adaptive data 2, all others 1.
#SBATCH --account=IscrC_VEC-ATCK
#SBATCH --partition=boost_usr_prod
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --job-name=ext
#SBATCH --output=./logs/%x_%A_%a.out

set -euo pipefail
set -x
cd "$SLURM_SUBMIT_DIR"
ATTACK=$1
STAGE=${2:-attack}

export HF_HOME="$PWD/.cache/huggingface" NLTK_DATA="$PWD/nltk_data"   # as in setup.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
# caches in the project folder, not in $HOME (vLLM, Triton, torch); conda must be active when you submit
envpython() { echo "$(conda env list | awk -v n="$1" '$1 == n {print $NF}')/bin/python"; }   # conda env by name
export XDG_CACHE_HOME="$PWD/.cache" TRITON_CACHE_DIR="$PWD/.cache/triton"

NAMES=(KGW Unigram Unbiased DIP SynthID EXPEdit ITSEdit SEMSTAMP SIR)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}

case $ATTACK in
    DIPPER-*)               ENV=wm;        CMD=(external/dipper.py "$NAME" "${ATTACK#DIPPER-}") ;;
    SCTS)                   ENV=wm;        CMD=(external/scts.py "$NAME") ;;
    De-mark)                ENV=wm;        CMD=(external/demark.py "$NAME") ;;
    Smoothing)              ENV=wm;        CMD=(external/smoothing.py "$NAME") ;;
    Pang)                   ENV=wm;        CMD=(external/pang.py "$NAME") ;;
    SIRA)                   ENV=sira;      CMD=(external/sira.py "$NAME") ;;
    BIRA)                   ENV=bira;      CMD=(external/bira.py "$NAME") ;;
    TSAPA)                  ENV=tsapa;     CMD=(external/tsapa.py "$NAME") ;;
    WS)                     ENV=ws;        CMD=(external/ws.py "$NAME") ;;
    WS-B0)  if [ "$STAGE" = base ]; then   # base responses by the attacker's model (wm env), then the attack
                            ENV=wm;        CMD=(external/ws_base.py "$NAME")
            else            ENV=ws;        CMD=(external/ws.py "$NAME" B0); fi ;;
    RLCracker)              ENV=rlcracker; CMD=(external/rlcracker.py "$STAGE" "$NAME") ;;
    Adaptive)               ENV=adaptive;  CMD=(external/adaptive.py "$STAGE" "$NAME") ;;
    B4)                     ENV=b4;        CMD=(external/b4.py "$STAGE" "$NAME") ;;
    train-texts)            ENV=wm;        CMD=(run_generate_train.py "$NAME" "$STAGE") ;;
    scores)  [ "$STAGE" = ws ] && ENV=ws || ENV=wm;   CMD=("informed/${STAGE}_retriever.py" "$NAME") ;;
    substitutes) [ "$STAGE" = ws ] && ENV=ws || ENV=wm;   CMD=("informed/${STAGE}_chooser.py" "$NAME") ;;
    base)                   ENV=wm;        CMD=(run_generate.py "$NAME") ;;   # + calibration, below
    *) echo "unknown attack $ATTACK"; exit 1 ;;
esac

nvidia-smi -L
"$(envpython $ENV)" -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot use the GPU'; \
    print('torch', torch.__version__, 'CUDA', torch.version.cuda)"     # else it would run on CPU, or crash later
export PATH="$(dirname "$(envpython $ENV)"):$PATH"     # the env's python, accelerate, torchrun, vllm
"$(envpython $ENV)" "${CMD[@]}"

if [ "$ATTACK" = base ]; then                             # watermarked texts and threshold, as in job.sbatch
    [ -f "out/thresholds/$NAME.json" ] || "$(envpython wm)" run_calibrate.py "$NAME"
elif [ "$STAGE" = attack ]; then                            # score the attacked texts with our detector and metrics
    python="$(envpython wm)"
    "$python" run_detect.py "$NAME" "$ATTACK"
    "$python" run_metrics.py "$NAME" "$ATTACK"
fi
