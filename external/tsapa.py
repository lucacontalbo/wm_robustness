"""TSAPA (genetic-algorithm paraphrasing), with the authors' ga_brief_v2.py unchanged. Run with the `tsapa`
environment, on 1 GPU, through tsapa_locked.py (one vLLM call at a time, see there): with one GPU their script puts its BERT scorers next to vLLM, whose memory share is set to
0.8 (their VLLM_GPU_UTIL setting, default 0.95) to leave room for them.

python external/tsapa.py KGW      -> out/external/TSAPA/attacked/KGW.jsonl

Their defaults: task article_continuation, w1=w2=w3=2.0, seed 2025, population 40, 5 generations. The
generator is vLLM with ATTACKER (their default is an API model), tensor parallel 1. All our texts, given to their
script in chunks of 50 (EXTERNAL.md 42), saved one by one, since their script cannot resume. Each run
reseeds with their 2025, so the random stream differs from one 500-text run; the algorithm and settings do not.
"""
import json
import os
import random
import sys
from pathlib import Path

from ext import ATTACKER, REPOS, model_path, run, save, todo, work_dir

name = sys.argv[1]
repo = REPOS / "TSAPA"
work = work_dir("TSAPA", name)
CHUNK = 50                     # texts per run of their script (all attacked at once, tsapa_locked.py TEXTS)

# their script reads models from MODEL_ROOT/<name>
models = work_dir("TSAPA") / "models"
models.mkdir(exist_ok=True)
for model in [ATTACKER, "bert-base-uncased"]:
    link = models / model.split("/")[-1]
    try:
        os.symlink(model_path(model), link)
    except FileExistsError:                 # made earlier, or by another TSAPA job running at the same time
        pass

in_dir = work / "in" / "article_continuation"
in_dir.mkdir(parents=True, exist_ok=True)
out_dir = work / "out"
while rows_todo := todo("TSAPA", name)[:CHUNK]:     # one run of their script per chunk, saved before the next
    with open(in_dir / f"watermarked_{name}_opt-1.3b.json", "w") as f:
        for row in rows_todo:
            f.write(json.dumps({"text": row["watermarked"]}) + "\n")
    for old in (out_dir / "article_continuation").glob("*.jsonl"):   # their script appends: start clean
        old.unlink()
    run([sys.executable, Path(__file__).parent / "tsapa_locked.py", "ga_brief_v2.py", "--algorithm_name", name,
         "--watermark_model", "opt-1.3b", "--attack_model", ATTACKER.split("/")[-1], "--generator_type", "vllm",
         "--k", len(rows_todo), "--in_dir", f"{work}/in/", "--out_dir", f"{out_dir}/"],
        cwd=repo, MODEL_ROOT=f"{models}/", VLLM_TP="1", VLLM_GPU_UTIL="0.8",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")   # with the scoring lock (EXTERNAL.md 51)

    # their script shuffles the texts with random.sample after seeding with 2025: same order here
    random.seed(2025)
    order = random.sample(range(len(rows_todo)), len(rows_todo))
    [out_file] = (out_dir / "article_continuation").glob("*.jsonl")
    with open(out_file) as f:
        outputs = [json.loads(line)["reparaphrase_text"] for line in f]
    assert len(outputs) == len(rows_todo), "ga_brief_v2.py did not finish"
    for i, text in zip(order, outputs):
        save("TSAPA", name, rows_todo[i], text)
