"""Step 5. Similarity, perplexity and summary of one watermarker.

python run_metrics.py KGW           our attack
python run_metrics.py KGW SIRA      an external attack (folder out/external/SIRA)
python run_metrics.py KGW pll       a retriever (folder out/retrievers/pll)

Writes results/<name>.jsonl (one record per text) and summary/<name>.csv (one row per condition).
"""
import csv
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import PERPLEXITY_MODEL, RETRIEVERS, SIMILARITY_MODEL, append_jsonl, attack_dir, read_jsonl

name = sys.argv[1]
attack = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "ours" else None
ppl_model_name = sys.argv[3] if len(sys.argv) > 3 else PERPLEXITY_MODEL   # only for smoke tests
base = attack_dir(attack)
external = attack is not None and attack not in RETRIEVERS and "+" not in attack   # no per-condition budgets
device = "cuda" if torch.cuda.is_available() else "cpu"
records = read_jsonl(base / "detected" / f"{name}.jsonl")

# --- semantic similarity (cosine, the embeddings are normalized) ---
encoder = SentenceTransformer(SIMILARITY_MODEL, device=device)
embed = lambda texts: encoder.encode(texts, batch_size=64, normalize_embeddings=True)
originals = sorted({r["watermarked"] for r in records})
original_embedding = dict(zip(originals, embed(originals)))
for record, e in zip(records, embed([r["attacked"] for r in records])):
    record["similarity"] = float(e @ original_embedding[record["watermarked"]])

# --- perplexity ---
ppl_tokenizer = AutoTokenizer.from_pretrained(ppl_model_name)
ppl_model = AutoModelForCausalLM.from_pretrained(
    ppl_model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()


@torch.no_grad()
def perplexity(text):
    ids = ppl_tokenizer(text, return_tensors="pt")["input_ids"].to(device)
    if ids.shape[1] < 2:
        return None
    return float(torch.exp(ppl_model(ids, labels=ids).loss))


ppl_before = {text: perplexity(text) for text in tqdm(originals)}
path = base / "results" / f"{name}.jsonl"
path.unlink(missing_ok=True)
for record in tqdm(records):
    record["perplexity_before"] = ppl_before[record["watermarked"]]
    record["perplexity_after"] = perplexity(record["attacked"])
    append_jsonl(path, record)

# --- summary, one row per condition ---
def mean(values, f=np.mean):
    values = [v for v in values if v is not None]
    return float(f(values)) if values else None


rows = []
# our attack and the retrievers: one row per (setting, budget); an external attack: one row, whose budget (computed
# per text from the edit distance in run_detect.py) is the mean over the texts
key = (lambda r: (r["setting"], None)) if external else (lambda r: (r["setting"], r["budget"]))
for setting, budget in dict.fromkeys(map(key, records)):
    group = [r for r in records if key(r) == (setting, budget)]
    hit = [r for r in group if r["detected_before"]]
    rows.append({
        "watermarker": name, "setting": setting,
        "budget": mean([r["budget"] for r in group]) if external else budget, "n": len(group),
        "detected_before": mean([r["detected_before"] for r in group]),
        "asr": mean([not r["detected_after"] for r in hit]),
        "asr_scored_only": mean([not r["detected_after"] for r in hit if not r["unscored_after"]]),
        "n_unscored_after": sum(r["unscored_after"] for r in group),
        "score_change": mean([r["score_after"] - r["score_before"] for r in group
                              if r["score_after"] is not None and r["score_before"] is not None]),
        "similarity": mean([r["similarity"] for r in group]),
        "perplexity_before": mean([r["perplexity_before"] for r in group]),
        "perplexity_after": mean([r["perplexity_after"] for r in group]),
        "perplexity_before_median": mean([r["perplexity_before"] for r in group], np.median),
        "perplexity_after_median": mean([r["perplexity_after"] for r in group], np.median),
        "realized_budget": mean([r["edit_distance"] / r["n_tokens"] for r in group]),
        "share_edits_on_watermarked": mean([r.get("share_edits_on_watermarked") for r in group])})

summary = base / "summary" / f"{name}.csv"
summary.parent.mkdir(parents=True, exist_ok=True)
with open(summary, "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"wrote {path} and {summary}")
