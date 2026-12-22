#!/bin/bash
# Setup of the external attacks (EXTERNAL.md). Run once on a login node, after ../setup.sh, from any folder.
# Needs: conda, internet, and a Hugging Face token with access to meta-llama/Llama-3.1-8B-Instruct and
# google/gemma-2-2b-it
# (`huggingface-cli login`). If it is interrupted, run it again: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export HF_HOME=$ROOT/.cache/huggingface          # same cache as ../setup.sh and the SLURM jobs
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}   # where `hf auth login` saves it
export NLTK_DATA=$ROOT/nltk_data
export PIP_NO_CACHE_DIR=1 XDG_CACHE_HOME=$ROOT/.cache   # no pip cache, other caches in the project: $HOME is small
export CONDA_PKGS_DIRS=$ROOT/.cache/conda_pkgs           # conda downloads too (default: ~/.conda/pkgs)
eval "$(conda shell.bash hook)"
conda activate wm                                # its python runs the helper steps below

# 1. The authors' repositories, at the commits the wrappers were written for
mkdir -p external/repos
clone() {   # clone <folder> <github owner/repo> <commit>
    [ -d "external/repos/$1" ] || git clone -q "https://github.com/$2" "external/repos/$1"
    git -C "external/repos/$1" checkout -q -f "$3"
}
clone ai-detection-paraphrases        martiansideofthemoon/ai-detection-paraphrases 95f3e2cb5e239929a1fc4bed26bf93f2c368da31
clone Self-information-Rewrite-Attack Allencheng97/Self-information-Rewrite-Attack eeae0b50bc64bed3e9730ef43d48da5a182983a0
clone Bias-Inversion-Rewriting-Attack ml-postech/Bias-Inversion-Rewriting-Attack   6f62ecce6f3410514fd43a40583a4059822af73a
clone TSAPA                           yushengzh/TSAPA                              f616940a1ecb831941742beacaf68fb51d37eef7
clone RLCracker                       OTTO-OTO/RLCracker                           bb78b6ced7d756a9ee36b4b2129e184fa0c9161d
clone Adaptive-MarkLLM                D-Diaa/MarkLLM                               7a34b5f853bb321250dc2880bd821bc5bc8d3db4
clone watermark-stealing              eth-sri/watermark-stealing                   b8d207deb2b4ba758638a41d3a77891993acd351
clone De-mark                         RayRuiboChen/De-mark                         fc5060f89e9c1116cca6f148b63783c2b6a962ad
clone watermark_smoothing             changhongyan123/watermark_smoothing          5acda5f1f27ddebe758d051537b0a59982f89b22
clone LLM-Watermark-Attacks           Qi-Pang/LLM-Watermark-Attacks                b89d8a97095cb5978518627bb565bec38d22f39f
clone B4-watermark-attack             skpig/B4-watermark-attack                    b720fffdcdaed625d943e82477d544e9544c38aa
clone watermark-learnability          chenchenygu/watermark-learnability           f84f70f9fc30eba5e39bf1889376d61de5f2ee59
clone mip_watermark_stealing          plll4zzx/mip_watermark_stealing              1f43c9f8496eebde20eef0e1c7c327aa04e81958   # informed/mip_retriever.py
[ -f external/repos/glove-twitter-25.gz ] || curl -fL -o external/repos/glove-twitter-25.gz \
    https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-twitter-25/glove-twitter-25.gz   # informed/mip_chooser.py

# 2. One conda environment per repository, with its own requirements. DIPPER, SCTS, De-mark, Smoothing and Pang
#    run in our `wm` environment. Versions are pinned where the repository leaves them open and newer releases
#    break its code.
CUDA_WHEELS=https://download.pytorch.org/whl/cu121   # CUDA 12.1 builds where torch is pinned to 2.5.1
make_env() {     # make_env <name> <python> <pip arguments...>
    local name=$1 python=$2; shift 2
    conda env list | grep -q "^$name " && return
    conda create -y -q -n "$name" "python=$python"
    conda run -n "$name" --no-capture-output pip install -q --no-cache-dir --extra-index-url "$CUDA_WHEELS" "$@" \
        || { conda env remove -y -q -n "$name"; exit 1; }     # so that a re-run tries again
}
REPOS=$ROOT/external/repos
make_env sira 3.9       -r "$REPOS/Self-information-Rewrite-Attack/requirements.txt" transformers==4.46.3 torch==2.5.1
make_env bira 3.10      -r "$REPOS/Bias-Inversion-Rewriting-Attack/requirements.txt"       # fully pinned by the authors
make_env tsapa 3.10     -r "$REPOS/TSAPA/requirements.txt" vllm==0.6.3.post1
# their requirements pin vllm 0.10.2, which needs transformers >= 4.55.2, and transformers 4.53.2: the smallest fix
mkdir -p "$ROOT/.cache"
grep -v "^transformers==" "$REPOS/RLCracker/requirements.txt" > "$ROOT/.cache/rlcracker_requirements.txt"
make_env rlcracker 3.11 -r "$ROOT/.cache/rlcracker_requirements.txt" transformers==4.55.2
conda run -n rlcracker pip install -q --no-cache-dir peft==0.16.0   # LoRA (EXTERNAL.md); also into an existing env
make_env adaptive 3.11  -r "$REPOS/Adaptive-MarkLLM/requirements.txt" torch==2.5.1 transformers==4.45.2 \
                   trl==0.11.4 peft==0.13.2 accelerate==1.1.1
make_env b4 3.11        torch==2.5.1 transformers==4.45.2 accelerate==1.0.1 datasets evaluate scikit-learn scipy \
                   jsonlines pandas sentencepiece protobuf
conda env list | grep -q "^ws " || {              # their env.yaml (torch 2.1, conda), transformers of its time
    CONDA_CHANNEL_PRIORITY=flexible conda env create -q -f "$REPOS/watermark-stealing/env.yaml"   # their file needs it
    conda run -n ws --no-capture-output pip install -q --no-cache-dir transformers==4.36.2
}
# Fixes found on the first runs (EXTERNAL.md, decisions 26-31); they also apply to environments that already exist
conda run -n bira pip install -q --no-cache-dir translate          # imported by their code, not in their requirements
conda run -n tsapa pip install -q --no-cache-dir transformers==4.46.3 sentence-transformers==3.3.1 datasets==3.1.0   # vllm 0.6.3's torch 2.4
CONDA_CHANNEL_PRIORITY=flexible conda install -y -q -n ws "mkl<2024.1"   # conda's torch 2.1 breaks with mkl 2024.1+
conda run -n rlcracker pip install -q --no-cache-dir deepspeed==0.17.5   # imported by their trainer, even without DeepSpeed
conda run -n b4 pip install -q --no-cache-dir datasets==2.21.0     # Gu's script passes use_auth_token (removed in 3.x)
conda run -n adaptive pip install -q --no-cache-dir rich               # imported by trl 0.11, not installed (EXTERNAL.md 39)
conda run -n adaptive pip install -q --no-cache-dir transformers==4.45.2   # trl 0.11 clashes with 4.46 (EXTERNAL.md 46)
# deepspeed runs `$CUDA_HOME/bin/nvcc -V` at import; the compute nodes have no nvcc. rlcracker.py sets CUDA_HOME to the env
conda list -n rlcracker | grep -q "^cuda-nvcc " || CONDA_CHANNEL_PRIORITY=flexible conda install -y -q -n rlcracker -c nvidia cuda-nvcc=12.8
conda run -n rlcracker nvcc -V > /dev/null
for env in adaptive bira; do TIKTOKEN_CACHE_DIR=$ROOT/.cache/tiktoken conda run -n $env python -c \
    "import tiktoken; tiktoken.get_encoding('cl100k_base')"; done   # their code loads it at import; nodes are offline

# 3. Compiled parts and data files the repositories expect
for method in exp_edit its_edit; do      # Adaptive's MarkLLM fork, as for our MarkLLM in ../setup.sh
    (cd "$REPOS/Adaptive-MarkLLM" && [ -n "$(ls watermark/$method/cython_files/levenshtein*.so 2>/dev/null)" ] || {
        rm -rf build
        conda run -n adaptive python watermark/$method/cython_files/setup.py build_ext --inplace --force
        mv levenshtein*.so watermark/$method/cython_files/; })
done
ADA=$REPOS/Adaptive-MarkLLM            # SEMSTAMP is not in Adaptive's fork: add our (patched) MarkLLM SemStamp
if [ ! -d MarkLLM/watermark/semstamp ]; then
    echo "MarkLLM/watermark/semstamp not found (run ../setup.sh first): Adaptive cannot run on SEMSTAMP"
elif ! grep -q "'SEMSTAMP'" "$ADA/watermark/auto_watermark.py"; then   # the checkout above undoes it on a re-run
    rm -rf "$ADA/watermark/semstamp"
    cp -r MarkLLM/watermark/semstamp "$ADA/watermark/"
    cp MarkLLM/config/SEMSTAMP.json "$ADA/config/"
    conda run -n adaptive --no-capture-output pip install -q --no-cache-dir nearpy   # SemStamp's LSH
    python - "$ADA" <<'EOF'
import re, sys
from pathlib import Path
ada, ours = Path(sys.argv[1]), Path("MarkLLM/watermark/base.py").read_text()
# their base.py has no BaseConfig (newer MarkLLM): put ours next to SemStamp
config = ours[ours.index("class BaseConfig"):ours.index("class BaseWatermark")]
(ada / "watermark/semstamp/base_config.py").write_text(
    "from utils.utils import load_config_file\nfrom utils.transformers_config import TransformersConfig\n\n\n" + config)
semstamp = ada / "watermark/semstamp/semstamp.py"
text = semstamp.read_text()
assert "from ..base import BaseWatermark, BaseConfig" in text
semstamp.write_text(text.replace("from ..base import BaseWatermark, BaseConfig",
                                 "from ..base import BaseWatermark\nfrom .base_config import BaseConfig"))
auto = ada / "watermark/auto_watermark.py"
text = auto.read_text()
auto.write_text(re.sub(r"(WATERMARK_MAPPING_NAMES\s*=\s*\{)", r"\1\n    'SEMSTAMP': 'watermark.semstamp.SemStamp',", text, count=1))
EOF
fi
PSP=$REPOS/RLCracker/metrics/p_sp_utils/psp      # RLCracker's semantic reward (P-SP)
if [ ! -f "$PSP/model.para.lc.100.pt" ]; then
    tmp=$(mktemp -d)
    wget -q -O "$tmp/psp.zip" http://www.cs.cmu.edu/~jwieting/paraphrase-at-scale-english.zip
    unzip -q -j "$tmp/psp.zip" "*model.para.lc.100.pt" -d "$PSP"
    rm -rf "$tmp"
fi
conda run -n b4 python -c "import evaluate; evaluate.load('accuracy')"   # Gu's script loads it when evaluating
(umask 077 && conda run -n wm python -m nltk.downloader -q -d "$NLTK_DATA" punkt punkt_tab stopwords brown)

# 4. Models, in the shared cache (the jobs run offline)
for model in meta-llama/Llama-3.1-8B-Instruct google/gemma-2-2b-it kalpeshk2011/dipper-paraphraser-xxl facebook/opt-125m \
             bert-base-uncased distilroberta-base sentence-transformers/all-MiniLM-L6-v2 \
             perceptiveshawty/compositional-bert-large-uncased; do
    huggingface-cli download "$model" --exclude "*.msgpack" "*.h5" "*.ot" "*.onnx" "original/*" > /dev/null
done
huggingface-cli download google/t5-v1_1-xxl --include "*.json" "*.model" > /dev/null   # DIPPER's tokenizer only

# 5. C4 prompts for the training texts (disjoint from the test prompts; 100,000 texts are needed by B4)
[ -f data/c4_train.jsonl ] || python prepare_c4_train.py 120000
echo "external setup done"
