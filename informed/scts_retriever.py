"""SCTS (Wu & Chandrasekaran, 2024) as a retriever: its self color test (external/scts.py, unchanged) at every
position of the unedited text, with k = 1 substitute (the attack's 5, reduced for time, by decision).
Score 1 if the test finds the token green and its substitute red, else 0; the first h tokens have no phrase context
and no score. Resumable, text by text: the texts scored so far can be attacked at any time.

python informed/scts_retriever.py KGW      -> out/retrievers/scts/scores/KGW.jsonl
"""
import sys

import torch
from scores import save, todo
import scts                     # external/scts.py: OPT + our watermark, distilroberta, the test (reads sys.argv[1])

name = sys.argv[1]
scts.K = 1

with torch.no_grad():
    for row in todo("scts", name):
        ids = scts.wm.ids(row["watermarked"])
        states = [{"row": row, "ids": ids, "i": i} for i in range(scts.H, len(ids))]
        green = set()
        for b in range(0, len(states), scts.BATCH):
            chunk = states[b:b + scts.BATCH]
            jobs = [(s, c[0]) for s, c in zip(chunk, scts.candidates(chunk)) if c]
            outs = scts.query([scts.sct_prompt(s, c) for s, c in jobs]) if jobs else []
            green |= {s["i"] for (s, c), out in zip(jobs, outs) if scts.sct(s, c, out) == "GR"}
        save("scts", name, row, [None] * scts.H + [float(i in green) for i in range(scts.H, len(ids))])
        print(f"text {row['prompt_id']}: {len(green)} of {len(states)} tokens green", flush=True)
