"""SCTS as a token chooser, k = 1 (by decision): distilroberta's first substitute, if the self color test finds the
original token green and the substitute red; else the token stays, as in their Algorithm 1. The tests are those of
the retriever (its scores: 1 = this result), so no new query is needed: run informed/scts_retriever.py first. Only
the texts it has scored are done; run again for the others.

python informed/scts_chooser.py KGW      -> out/choosers/scts/substitutes/KGW.jsonl
"""
import sys

import torch
from scores import save_substitutes, todo_substitutes
import scts                                     # external/scts.py, as in informed/scts_retriever.py
from common import attack_dir, read_jsonl

name = sys.argv[1]
scts.K = 1
scores = {r["prompt_id"]: r["scores"] for r in read_jsonl(attack_dir("scts") / "scores" / f"{name}.jsonl")}

with torch.no_grad():
    for row in [r for r in todo_substitutes("scts", name) if r["prompt_id"] in scores]:
        ids = scts.wm.ids(row["watermarked"])
        states = [{"row": row, "ids": ids, "i": i} for i in range(scts.H, len(ids))]
        new = [None] * scts.H
        for b in range(0, len(states), scts.BATCH):                 # same batches as the retriever
            chunk = states[b:b + scts.BATCH]
            new += [c[:1] if scores[row["prompt_id"]][s["i"]] == 1 else None
                    for s, c in zip(chunk, scts.candidates(chunk))]
        save_substitutes("scts", name, row, new)
