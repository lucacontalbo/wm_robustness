"""Watermark Stealing (Jovanovic et al., 2024) and conditional frequency (Sadasivan et al., 2023) as retrievers, from
the same counts of their attacker (external/ws.py's learn(), their code): setting (B0, D0), the base responses of
WS-B0 (external/ws_base.py, Llama), its 30,000 watermarked training texts (SEMSTAMP: 10,000), and their main
scheme, selfhash (scrubbing config), with the watermarker's context h (common.CONTEXT, counted
here in their T5 tokens, as in the WS attack) instead of selfhash's 3.
Run with the `ws` environment, after `external/ws_base.py <NAME>`.

Each token of the text in their tokenizer (DIPPER's, T5), after its h previous ones (ctx), gets
  ws                    : their score s*(token, ctx) in [0, 1], computed by their SpoofedProcessor exactly as when
                          they scrub (the config's weighted mix of the full, partial and empty contexts), divided
                          back out of the logits it returns;
  conditional-frequency : count(ctx, token) / count(ctx) in the watermarked texts only (Sadasivan et al.'s green list
                          score; with WS's counts and context instead of their 181 words), 0 if ctx is unseen.
Scores go to the generator (OPT) tokens by character overlap (common.spread); the first h tokens have none.

python informed/ws_retriever.py KGW      -> out/retrievers/{ws,conditional-frequency}/scores/KGW.jsonl
"""
import sys

import torch
from transformers import AutoTokenizer

from scores import save, todo
from ext import test_rows
from common import GENERATOR, spread
from ws_counts import load

name = sys.argv[1]
METHODS = ["ws", "conditional-frequency"]
attacker, spoofer = load(name)
tok, opt, h = attacker.model.tokenizer, AutoTokenizer.from_pretrained(GENERATOR), attacker.prevctx_width
cfg = attacker.cfg.generation


def frequency(ctx, token):
    counts = attacker.counts_wm.get(tuple(sorted(ctx)), ordered=False)
    return counts.get(token, 0) / sum(counts.values()) if counts else 0.0


missing = {m: {r["prompt_id"] for r in todo(m, name)} for m in METHODS}
for row in [r for r in test_rows(name) if any(r["prompt_id"] in missing[m] for m in METHODS)]:
    enc = tok(row["watermarked"], return_offsets_mapping=True)        # as their learning tokenizes (with </s>)
    ids, spans = enc["input_ids"], enc["offset_mapping"][h:]
    contexts = torch.tensor([ids[i - h:i] for i in range(h, len(ids))]).view(len(spans), h)   # one row per token
    s_star = spoofer(contexts, torch.zeros(len(spans), len(attacker.vocab))) / cfg.spoofer_strength
    spoofer.boosts_cache.clear()                     # their per-context cache: 128 KB each, kept for one text only
    values = {"ws": [s_star[k, ids[i]].item() for k, i in enumerate(range(h, len(ids)))],
              "conditional-frequency": [frequency(ids[i - h:i], ids[i]) for i in range(h, len(ids))]}
    offsets = opt(row["watermarked"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for m in METHODS:
        if row["prompt_id"] in missing[m]:
            save(m, name, row, spread(spans, values[m], offsets))
