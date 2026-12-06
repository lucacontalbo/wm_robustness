"""Step 2. Threshold at 1% false positives on human text.  python run_calibrate.py KGW"""
import json
import sys

import numpy as np
from tqdm import tqdm

from common import OUT, load_prompts
from watermarks import load_tokenizer, score_all

name = sys.argv[1]
humans = [row["human"] for row in load_prompts(load_tokenizer())]
scores = list(tqdm(score_all(name, humans), total=len(humans)))
values = np.array([-np.inf if s is None else s for s in scores])   # no score = never detected
threshold = float(np.percentile(values, 99, method="higher"))

path = OUT / "thresholds" / f"{name}.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({
    "threshold": threshold,                          # detected if score > threshold
    "fpr": float((values > threshold).mean()),       # below 1% if several texts tie at the threshold
    "n_human": len(scores), "n_unscored": scores.count(None), "scores": scores}))
print(f"{name}: threshold {threshold:.4f}, FPR {(values > threshold).mean():.4f}")
