"""Step 3. Attack every watermarked text in every condition.

python run_attack.py KGW            tokens ranked by watermark evidence    -> out/attacked/KGW.jsonl
python run_attack.py KGW pll        tokens ranked by a retriever           -> out/retrievers/pll/attacked/KGW.jsonl
                                    (an informed one, e.g. ws: its scores first, from informed/ws_retriever.py)
python run_attack.py KGW pll+typo   the same, with another token chooser   -> out/choosers/typo/pll/attacked/KGW.jsonl
                                    (substitution only; mip-*, scts, b4, ws: first informed/<chooser>_chooser.py)

Resumable: the conditions already in the output file are skipped, nothing is overwritten.
"""
import math
import sys

from tqdm import tqdm

from attack import TokenChooser, apply_edits, edit_distance, plan_edits
from choosers import Substitutes, substitute
from common import BUDGETS, INFORMED, OUT, SETTINGS, TOKEN_CHOOSER, append_jsonl, attack_dir, read_jsonl
from watermarks import CONTEXT, NEUTRAL, load_tokenizer

name = sys.argv[1]
attack = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "evidence" else None      # None: watermark evidence
retrieval, _, other_chooser = (attack or "").partition("+")                            # e.g. pll, pll+typo
retrieval = None if retrieval in ("", "evidence") else retrieval
chooser_name = other_chooser or (sys.argv[3] if len(sys.argv) > 3 else TOKEN_CHOOSER)  # argv[3]: only for smoke tests
settings = ["substitution"] if other_chooser else SETTINGS
path = attack_dir(attack) / "attacked" / f"{name}.jsonl"
tokenizer = load_tokenizer()
chooser = Substitutes(other_chooser, name, tokenizer) if other_chooser else TokenChooser(tokenizer, chooser_name)
if retrieval in INFORMED:      # one score per token, or None (edited last); only the texts scored so far are attacked
    scores = {r["prompt_id"]: [-math.inf if s is None else s for s in r["scores"]]
              for r in read_jsonl(attack_dir(retrieval) / "scores" / f"{name}.jsonl")}
elif retrieval:
    from retrievers import Retriever
    retriever = Retriever(retrieval, tokenizer)
done = {(r["prompt_id"], r["setting"], r["budget"]) for r in read_jsonl(path)}

for row in tqdm(read_jsonl(OUT / "watermarked" / f"{name}.jsonl")):
    conditions = [(s, b) for s in settings for b in BUDGETS
                  if not (s == "deletion" and b == 1)                   # nothing would be left
                  and (row["prompt_id"], s, b) not in done]
    if not conditions or (retrieval in INFORMED and row["prompt_id"] not in scores):
        continue
    ids = tokenizer(row["watermarked"], add_special_tokens=False)["input_ids"]
    if other_chooser:
        substitutes = chooser.get(row, ids)          # one per token, whatever the budget
        if substitutes is None:                      # not computed yet
            continue
    if retrieval in INFORMED:   # a retriever's ranking, without the watermark's context (one score per token of ids)
        ranking = (scores[row["prompt_id"]], 0, 0)
    elif retrieval:
        ranking = (retriever.scores(row["watermarked"], row["prompt"]), 0, 0)
    else:
        ranking = (row["evidence"], NEUTRAL[name], CONTEXT[name])
    plans = {}
    for setting, budget in conditions:
        if setting not in plans:
            plans[setting] = plan_edits(*ranking, setting, row["seed"])
        edits = plans[setting][:round(budget * len(ids))]
        if other_chooser:
            new_ids = substitute(ids, [p for p, _ in edits], substitutes)
        else:
            new_ids = chooser.fill(row["prompt"], apply_edits(ids, edits))
        attacked = tokenizer.decode(new_ids)
        new_ids = tokenizer(attacked, add_special_tokens=False)["input_ids"]   # re-tokenized
        hits = sum(row["evidence"][p] > NEUTRAL[name] for p, _ in edits)
        append_jsonl(path, {
            "watermarker": name, "prompt_id": row["prompt_id"], "seed": row["seed"],
            "setting": setting, "budget": budget, "retrieval": retrieval or "watermark evidence",
            "clustering": "none" if retrieval else "scattered", "token_chooser": chooser_name,
            "prompt": row["prompt"], "human": row["human"],
            "watermarked": row["watermarked"], "attacked": attacked,
            "n_tokens": len(ids), "k": len(edits), "n_tokens_attacked": len(new_ids),
            "edit_distance": edit_distance(ids, new_ids),
            "share_edits_on_watermarked": hits / len(edits)})
