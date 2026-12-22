"""Watermark Stealing as a token chooser: the most red token by its counts alone, without a language model (by
decision). Same counts and h as the retriever (informed/ws_counts.py); run with the `ws` environment.

Their s* sets every ratio p_watermarked(token | ctx) / p_base(token | ctx) below 1 to 0, so it cannot rank red
tokens. Here the ratios stay as they are, in the same selfhash mix and weights (full context, its strongest single
token, no context), over the parts where the token has data: at least 2 occurrences in the base texts (their minimum,
which they apply to the watermarked ones). The token with the lowest mix replaces the original one; among ties (many
tokens never occur in the watermarked texts: ratio 0), a random one.

The context is the h T5 tokens before the generator token; positions with fewer keep their token.

python informed/ws_chooser.py KGW      -> out/choosers/ws/substitutes/KGW.jsonl
"""
import sys

import numpy as np
from torch.nn.functional import cosine_similarity
from transformers import AutoTokenizer

from scores import save_substitutes, todo_substitutes
from common import GENERATOR
from ws_counts import load

name = sys.argv[1]
attacker, spoofer = load(name)
tok, opt, h = attacker.model.tokenizer, AutoTokenizer.from_pretrained(GENERATOR), attacker.prevctx_width
cfg, V = attacker.cfg.generation, len(attacker.vocab)
strings = [t.replace("▁", " ") for t in tok.convert_ids_to_tokens(range(V))]
usable = np.array([bool(s.strip()) for s in strings])
usable[[i for i in tok.all_special_ids if i < V]] = False


def ratios(ctx):
    """The tokens with data after ctx (base count >= 2) and their p_watermarked / p_base."""
    base, wm = (c.get(tuple(sorted(ctx)), ordered=False) for c in (attacker.counts_base, attacker.counts_wm))
    tokens = [t for t, n in base.items() if n >= cfg.min_wm_count_nonempty]
    if not tokens or not wm:
        return np.empty(0, int), np.empty(0)
    counts = np.array([base[t] for t in tokens])
    p_wm = np.array([wm.get(t, 0) for t in tokens]) / sum(wm.values())
    return np.array(tokens), p_wm / (counts / sum(base.values()))


def strongest(ctx):
    """The single token of ctx that their SpoofedProcessor finds the strongest, or None (its rule, w_partials)."""
    def boosts(*tokens):
        return spoofer._get_boosts_with_cache(tuple(sorted(tokens)), V, False, "cpu")
    winners = [a for i, a in enumerate(ctx)
               if all(cosine_similarity(boosts(a, b), boosts(a), dim=0) > cosine_similarity(boosts(a, b), boosts(b), dim=0)
                      for j, b in enumerate(ctx) if j != i)]
    return winners[0] if len(winners) == 1 else None


no_context = ratios(())


def most_red(ctx, original, rng):
    single = strongest(ctx)
    parts = [(cfg.w_abcd, ratios(ctx) if ctx else no_context), (cfg.w_empty, no_context)]
    if single is not None:
        parts.append((cfg.w_partials, ratios((single,))))
    mix, weight = np.zeros(V), np.zeros(V)
    for w, (tokens, ratio) in parts:
        mix[tokens] += w * ratio
        weight[tokens] += w
    candidates = np.array([t for t in np.flatnonzero((weight > 0) & usable) if strings[t] != original])
    mix = mix[candidates] / weight[candidates]
    token = rng.choice(candidates[np.isclose(mix, mix.min())])
    return opt(strings[token], add_special_tokens=False)["input_ids"]


for row in todo_substitutes("ws", name):
    ids, new = opt(row["watermarked"], add_special_tokens=False)["input_ids"], []
    rng = np.random.default_rng(row["seed"])
    for p, token in enumerate(ids):
        left = tok(opt.decode(ids[:p]), add_special_tokens=False)["input_ids"]
        new.append(most_red(left[len(left) - h:], opt.decode([token]), rng) if len(left) >= h else None)
    spoofer.boosts_cache.clear()
    save_substitutes("ws", name, row, new)
