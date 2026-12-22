"""Step 4. Detect the watermark before and after the attack.

python run_detect.py KGW            our attack:          out/attacked/KGW.jsonl
python run_detect.py KGW SIRA       an external attack:  out/external/SIRA/attacked/KGW.jsonl
python run_detect.py KGW pll        a retriever:         out/retrievers/pll/attacked/KGW.jsonl

External attacks write only the attacked text; the edit distance is computed here, in generator tokens
(Levenshtein: insertions, deletions and substitutions, as in our attack), and their budget from it, in reverse of our
attack (which makes round(budget * n_tokens) edits): budget = edit_distance / n_tokens. It can exceed 1.
"""
import json
import sys

from tqdm import tqdm

from attack import edit_distance
from common import OUT, append_jsonl, attack_dir, read_jsonl
from watermarks import load_tokenizer, score_all

name = sys.argv[1]
attack = sys.argv[2] if len(sys.argv) > 2 else None
base = attack_dir(attack)
path = base / "detected" / f"{name}.jsonl"
before_path = OUT / "detected" / f"{name}_before.json"
threshold = json.loads((OUT / "thresholds" / f"{name}.json").read_text())["threshold"]


def detected(score):
    return score is not None and score > threshold


originals = {r["prompt_id"]: r["watermarked"] for r in read_jsonl(OUT / "watermarked" / f"{name}.jsonl")}
if before_path.exists():
    before = {int(k): v for k, v in json.loads(before_path.read_text()).items()}
else:
    before = dict(zip(originals, score_all(name, list(originals.values()))))
    before_path.parent.mkdir(parents=True, exist_ok=True)
    before_path.write_text(json.dumps(before))

tokenizer = load_tokenizer()
ids = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
records = read_jsonl(base / "attacked" / f"{name}.jsonl")[len(read_jsonl(path)):]   # resume
scores = score_all(name, [r["attacked"] for r in records])
for record, after in tqdm(zip(records, scores), total=len(records)):
    if "edit_distance" not in record:                 # external attack
        old, new = ids(record["watermarked"]), ids(record["attacked"])
        record.update(n_tokens=len(old), n_tokens_attacked=len(new), edit_distance=edit_distance(old, new))
        record["budget"] = record["edit_distance"] / record["n_tokens"]
    score_before = before[record["prompt_id"]]
    append_jsonl(path, {**record, "threshold": threshold,
                        "score_before": score_before, "detected_before": detected(score_before),
                        "score_after": after, "detected_after": detected(after),
                        "unscored_after": after is None})
