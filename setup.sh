#!/bin/bash
# Run once on a login node, with the conda env active. If it is interrupted, run it again: downloads resume.
set -euo pipefail
cd "$(dirname "$0")"

# 1. MarkLLM at a pinned commit, plus our SemStamp fix and the compiled edit distances
[ -d MarkLLM ] || git clone https://github.com/THU-BPM/MarkLLM.git
cd MarkLLM
git checkout -q -f 8ba5d096474e075a4940462e6ff20dd6b21aa2e6
git apply ../semstamp.patch
for method in exp_edit its_edit; do   # both builds have the same file name, so build and move one at a time
    rm -rf build
    python watermark/$method/cython_files/setup.py build_ext --inplace --force
    mv levenshtein*.so watermark/$method/cython_files/
done
cd ..

# 2. Models (cached in the project folder, as in slurm/job.sbatch; jobs then run offline)
export HF_HOME=$PWD/.cache/huggingface
export NLTK_DATA=$PWD/nltk_data   # private folder: NLTK refuses group-writable ones
(umask 077 && python -m nltk.downloader -d "$NLTK_DATA" punkt_tab stopwords averaged_perceptron_tagger \
    averaged_perceptron_tagger_eng wordnet)   # retrievers.py (entropy, pos; older and newer names), choosers.py
huggingface-cli download Generative-Watermark-Toolkits/MarkLLM-sir --local-dir MarkLLM/watermark/sir/model
huggingface-cli download perceptiveshawty/compositional-bert-large-uncased \
    --local-dir MarkLLM/watermark/sir/model/compositional-bert-large-uncased
for model in facebook/opt-1.3b GSAI-ML/LLaDA-8B-Instruct AbeHou/SemStamp-c4-sbert \
             sentence-transformers/all-mpnet-base-v2 mistralai/Mistral-7B-v0.1 \
             meta-llama/Llama-3.1-8B-Instruct FacebookAI/roberta-large; do   # last 2: retrievers.py
    huggingface-cli download "$model" --exclude "*.msgpack" "*.h5" "*.ot" "*.onnx" "original/*"   # Llama: no duplicate weights
done
