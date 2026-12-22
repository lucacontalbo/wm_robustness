"""MIP's two token choosers (wm_wiper.py), with the green list stolen by informed/mip_retriever.py (run it first).
The candidates of a token are its red neighbours: the 10 nearest words of glove-twitter-25 (their GensimModel), each
by its first generator token, not in the green list. Without candidates the token stays.

  mip-greedy : the nearest one (wm_wipe_greedy);
  mip-gumbel : the ones that together give the lowest loss of OPT-1.3B, found with Gumbel-softmax and their settings
               (wm_wipe_gumbel: 200 steps, learning rate 5, tau 1, the original tokens as labels). One choice per
               distinct token, optimized at its first occurrence and used at all of them, as theirs.

Changed: every token gets a substitute, not only the green ones (the retriever chooses the positions); it must differ
from the original. Stop words and words of 1-2 characters stay (their option token_len, by decision). The neighbours are computed here
from the same vectors (cosine, as gensim's most_similar), without installing gensim.

python informed/mip_chooser.py KGW      -> out/choosers/mip-{greedy,gumbel}/substitutes/KGW.jsonl
"""
import gzip
import json
import sys
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scores import save_substitutes, todo_substitutes
from ext import REPOS
from attack import DEVICE
from common import GENERATOR, attack_dir

name, NEIGHBOURS, STEPS, RATE = sys.argv[1], 10, 200, 5
STOP_WORDS = ["that", "the", "to", "of", "is", "are", "be", "on", "in", "it", "an", "and", "for"]      # theirs
green_path = attack_dir("mip") / "work" / name / "green.json"
if not green_path.exists():
    sys.exit(f"{green_path}: missing, run first informed/mip_retriever.py {name}")
green = {int(t) for t, s in json.loads(green_path.read_text()).items() if s > 1}     # 1 + 1 / (1 + w) if green
tok = AutoTokenizer.from_pretrained(GENERATOR)

with gzip.open(REPOS / "glove-twitter-25.gz", "rt", encoding="utf-8") as f:
    n, dim = map(int, f.readline().split())
    words, vectors = [], np.empty((n, dim), dtype=np.float32)
    for i, line in enumerate(f):
        word, *values = line.rstrip().rsplit(" ", dim)
        words.append(word)
        vectors[i] = values
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
index = {w: i for i, w in enumerate(words)}


@lru_cache(maxsize=None)
def candidates(token):
    string = tok.decode([token])
    word = string.replace(" ", "").lower()
    i = index.get(word)
    if i is None or len(word) <= 2 or word in STOP_WORDS:
        return []
    similarity = vectors @ vectors[i]
    similarity[i] = -np.inf
    nearest = np.argpartition(-similarity, NEIGHBOURS)[:NEIGHBOURS]
    space = " " if " " in string else ""
    first = [tok(space + words[j], add_special_tokens=False)["input_ids"][0]
             for j in nearest[np.argsort(-similarity[nearest])]]
    return [t for t in dict.fromkeys(first) if t not in green and t != token]


def gumbel(ids):
    """The substitute of each distinct token of ids that has candidates."""
    options = [candidates(t) for t in ids]
    where = [p for p, t in enumerate(ids) if options[p] and ids.index(t) == p]           # first occurrences
    if not where:
        return {}
    table = torch.zeros(len(where), NEIGHBOURS, dtype=torch.long, device=DEVICE)
    absent = torch.ones_like(table, dtype=torch.bool)
    for k, p in enumerate(where):
        table[k, :len(options[p])] = torch.tensor(options[p])
        absent[k, :len(options[p])] = False
    labels = torch.tensor([[tok.bos_token_id] + ids], device=DEVICE)
    embed = model.get_input_embeddings()
    text, choices = embed(labels), embed(table)
    at = torch.tensor(where, device=DEVICE) + 1                                        # after <bos>
    logits = torch.rand(table.shape, device=DEVICE)
    for _ in range(STEPS):
        logits = logits.detach().requires_grad_(True)
        weights = torch.nn.functional.gumbel_softmax(logits.masked_fill(absent, -1e9), tau=1)
        mixed = text.clone()
        mixed[0, at] = (weights[..., None] * choices).sum(1)
        loss = model(inputs_embeds=mixed, labels=labels).loss
        logits = logits - RATE * torch.autograd.grad(loss, logits)[0]
    best = logits.masked_fill(absent, -torch.inf).argmax(-1).tolist()
    return {ids[p]: options[p][i] for p, i in zip(where, best)}


for row in todo_substitutes("mip-greedy", name):
    options = [candidates(t) for t in tok(row["watermarked"], add_special_tokens=False)["input_ids"]]
    save_substitutes("mip-greedy", name, row, [o[:1] or None for o in options])

model = AutoModelForCausalLM.from_pretrained(GENERATOR, torch_dtype=torch.float32).to(DEVICE).eval().requires_grad_(False)
for row in todo_substitutes("mip-gumbel", name):
    ids = tok(row["watermarked"], add_special_tokens=False)["input_ids"]
    torch.manual_seed(row["seed"])
    chosen = gumbel(ids)
    save_substitutes("mip-gumbel", name, row, [[chosen[t]] if t in chosen else None for t in ids])
