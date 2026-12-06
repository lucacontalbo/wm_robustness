"""Step 3. Attack every watermarked text in every condition.  python run_attack.py KGW"""
import sys

from tqdm import tqdm

from attack import TokenChooser, apply_edits, edit_distance, plan_edits
from common import BUDGETS, OUT, SETTINGS, TOKEN_CHOOSER, append_jsonl, read_jsonl
from watermarks import CONTEXT, NEUTRAL, load_tokenizer

name = sys.argv[1]
chooser_name = sys.argv[2] if len(sys.argv) > 2 else TOKEN_CHOOSER
path = OUT / "attacked" / f"{name}.jsonl"
tokenizer = load_tokenizer()
chooser = TokenChooser(tokenizer, chooser_name)
done = {(r["prompt_id"], r["setting"], r["budget"]) for r in read_jsonl(path)}

for row in tqdm(read_jsonl(OUT / "watermarked" / f"{name}.jsonl")):
    ids = tokenizer(row["watermarked"], add_special_tokens=False)["input_ids"]
    for setting in SETTINGS:
        plan = plan_edits(row["evidence"], NEUTRAL[name], CONTEXT[name], setting, row["seed"])
        for budget in BUDGETS:
            if setting == "deletion" and budget == 1:          # nothing would be left
                continue
            if (row["prompt_id"], setting, budget) in done:
                continue
            edits = plan[:round(budget * len(ids))]
            new_ids = chooser.fill(row["prompt"], apply_edits(ids, edits))
            attacked = tokenizer.decode(new_ids)
            new_ids = tokenizer(attacked, add_special_tokens=False)["input_ids"]   # re-tokenized
            hits = sum(row["evidence"][p] > NEUTRAL[name] for p, _ in edits)
            append_jsonl(path, {
                "watermarker": name, "prompt_id": row["prompt_id"], "seed": row["seed"],
                "setting": setting, "budget": budget, "retrieval": "watermark evidence",
                "clustering": "scattered", "token_chooser": chooser_name,
                "prompt": row["prompt"], "human": row["human"],
                "watermarked": row["watermarked"], "attacked": attacked,
                "n_tokens": len(ids), "k": len(edits), "n_tokens_attacked": len(new_ids),
                "edit_distance": edit_distance(ids, new_ids),
                "share_edits_on_watermarked": hits / len(edits)})
