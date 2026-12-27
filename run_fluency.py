"""Our attack (substitution) at one budget, then an LLM rewrites each attacked text with the fewest further edits
that make it fluent, keeping the attack's new tokens. Detection and metrics are the usual run_detect.py and
run_metrics.py, on the folder printed at the end (out/external/fluency/<llm>/<retriever>_<chooser>/<budget>/, an
"external attack" for them, whose budget column is the requested one and realized_budget the one after the rewrite).

python run_fluency.py KGW self-information llada 0.3 meta-llama/Llama-3.1-8B-Instruct
    retriever: one of common.RETRIEVERS, or evidence (the upper bound); chooser: llada, or one of common.CHOOSERS;
    budget: any (e.g. an external attack's realized budget, to match its edits)

The attack is the one of run_attack.py (same plan, seed and chooser, so the same attacked text). The LLM sees the
original text, the attacked one with the new tokens (the chooser's) between [[ and ]], and the budget.
Per text: "attacked" is the rewritten text, "attacked_before_rewrite" the attacked one, "new_tokens" the number of
the chooser's tokens and "new_tokens_changed" how many of them the rewrite changed (alignment of the token lists).
Also writes rewrite_summary/<name>.csv: budgets before and after the rewrite, and the changed share of new tokens.
Resumable: the texts already in the output file are skipped, nothing is overwritten.
"""
import argparse
import csv
import math
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from tqdm import tqdm

from attack import TokenChooser, apply_edits, edit_distance, plan_edits
from choosers import Substitutes
from common import CHOOSERS, INFORMED, OUT, RETRIEVERS, append_jsonl, attack_dir, read_jsonl
from rewriter import Rewriter
from watermarks import CONTEXT, NEUTRAL, load_tokenizer

PROMPT = """Below is a text, and an edited version of it where some words were replaced. The edits may have made \
the text less fluent.

Original text:
{original}

Edited text (the words that were replaced are between [[ and ]]):
{marked}

The edited text differs from the original in about {percent}% of its tokens: this is the edit budget. Every change \
you make adds to it. Rewrite the edited text so that it reads fluently, making the SMALLEST possible number of \
changes, so that the total stays as close as possible to the edit budget. Rules:
- Change a word only if it is needed to make the text fluent and grammatical. Leave everything else as it is.
- Keep every word that is between [[ and ]] exactly as it is.
- Do not bring back the words of the original text that were replaced.
- [[ and ]] only mark the edited words: they are not part of the text, so do not write them.
- Answer with the rewritten text only, without any comment."""

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("retriever", choices=RETRIEVERS + ["evidence"])
parser.add_argument("chooser", choices=["llada"] + CHOOSERS)
parser.add_argument("budget")                    # as written here, also in the folder name
parser.add_argument("llm")                       # an instruction-tuned model: Hugging Face name or local path
args = parser.parse_args()
budget = float(args.budget)
attack = f"fluency/{Path(args.llm).name}/{args.retriever}_{args.chooser}/{args.budget}"
path = attack_dir(attack) / "attacked" / f"{args.name}.jsonl"

# --- the attack, as in run_attack.py ---
tokenizer = load_tokenizer()
chooser = TokenChooser(tokenizer) if args.chooser == "llada" else Substitutes(args.chooser, args.name, tokenizer)
if args.retriever in INFORMED:
    scores = {r["prompt_id"]: [-math.inf if s is None else s for s in r["scores"]]
              for r in read_jsonl(attack_dir(args.retriever) / "scores" / f"{args.name}.jsonl")}
elif args.retriever != "evidence":
    from retrievers import Retriever
    retriever = Retriever(args.retriever, tokenizer)


def ranking(row):
    if args.retriever == "evidence":
        return row["evidence"], NEUTRAL[args.name], CONTEXT[args.name]
    if args.retriever in INFORMED:
        return scores[row["prompt_id"]], 0, 0
    return retriever.scores(row["watermarked"], row["prompt"]), 0, 0


def attacked_tokens(row, ids, positions):
    """The attacked ids, and which of them are new (the chooser's)."""
    if args.chooser == "llada":
        layout = apply_edits(ids, [(p, "substitution") for p in positions])
        return chooser.fill(row["prompt"], layout), [not isinstance(t, int) for t in layout]
    substitutes = chooser.get(row, ids)
    out, new = list(ids), [False] * len(ids)
    spans = {(s, e, tuple(n)) for s, e, n in filter(None, (substitutes[p] for p in positions))}
    for start, end, tokens in sorted(spans, reverse=True):          # as choosers.substitute
        out[start:end], new[start:end] = tokens, [True] * len(tokens)
    return out, new


def marked_text(ids, new):
    """The text with each run of new tokens between [[ and ]] (a leading space stays outside)."""
    out, run = "", []
    for i, token in enumerate(ids + [None]):
        if run and (token is None or new[i] != new[i - 1]):
            text = tokenizer.decode(run)
            if new[i - 1]:
                body = text.lstrip()
                text = text[:len(text) - len(body)] + f"[[{body}]]"
            out, run = out + text, []
        run.append(token)
    return out


def changed(ids, new, rewritten_ids):
    """How many new tokens of ids are not in rewritten_ids, by aligning the two lists."""
    kept = set()
    for m in SequenceMatcher(None, ids, rewritten_ids, autojunk=False).get_matching_blocks():
        kept.update(range(m.a, m.a + m.size))
    return sum(is_new and i not in kept for i, is_new in enumerate(new))


rewrite = Rewriter(args.llm)
done = {r["prompt_id"] for r in read_jsonl(path)}
for row in tqdm(read_jsonl(OUT / "watermarked" / f"{args.name}.jsonl")):
    if row["prompt_id"] in done or (args.retriever in INFORMED and row["prompt_id"] not in scores):
        continue
    ids = tokenizer(row["watermarked"], add_special_tokens=False)["input_ids"]
    if args.chooser != "llada" and chooser.get(row, ids) is None:       # substitutes not computed yet
        continue
    positions = [p for p, _ in plan_edits(*ranking(row), "substitution", row["seed"])[:round(budget * len(ids))]]
    new_ids, new = attacked_tokens(row, ids, positions)
    attacked, marked = tokenizer.decode(new_ids), marked_text(new_ids, new)
    prompt = PROMPT.format(original=row["watermarked"], marked=marked, percent=round(100 * budget))
    rewritten = rewrite(prompt, marked).replace("[[", "").replace("]]", "")   # in case a marker is left
    attacked_ids = tokenizer(attacked, add_special_tokens=False)["input_ids"]
    rewritten_ids = tokenizer(rewritten, add_special_tokens=False)["input_ids"]
    append_jsonl(path, {
        "watermarker": args.name, "prompt_id": row["prompt_id"], "seed": row["seed"], "setting": "substitution",
        "budget": budget, "retrieval": args.retriever, "token_chooser": args.chooser, "rewriter": args.llm,
        "prompt": row["prompt"], "human": row["human"], "watermarked": row["watermarked"],
        "attacked_before_rewrite": attacked, "marked": marked, "attacked": rewritten,
        "n_tokens": len(ids), "k": len(positions), "n_tokens_attacked": len(rewritten_ids),
        "edit_distance_before_rewrite": edit_distance(ids, attacked_ids),
        "edit_distance": edit_distance(ids, rewritten_ids),
        "new_tokens": sum(new), "new_tokens_changed": changed(new_ids, new, rewritten_ids),
        "share_edits_on_watermarked": sum(row["evidence"][p] > NEUTRAL[args.name] for p in positions) / len(positions)})

# --- what the rewrite changed, over all the texts done ---
records = read_jsonl(path)
summary = attack_dir(attack) / "rewrite_summary" / f"{args.name}.csv"
summary.parent.mkdir(parents=True, exist_ok=True)
with open(summary, "w", newline="") as f:
    mean = lambda key: float(np.mean([r[key] for r in records]))
    row = {"watermarker": args.name, "budget": budget, "n": len(records),
           "realized_budget_before_rewrite": float(np.mean([r["edit_distance_before_rewrite"] / r["n_tokens"]
                                                            for r in records])),
           "realized_budget_after_rewrite": float(np.mean([r["edit_distance"] / r["n_tokens"] for r in records])),
           "new_tokens": mean("new_tokens"), "new_tokens_changed": mean("new_tokens_changed"),
           "share_new_tokens_changed": mean("new_tokens_changed") / max(mean("new_tokens"), 1e-9)}
    writer = csv.DictWriter(f, row.keys())
    writer.writeheader()
    writer.writerow(row)
print(attack)
