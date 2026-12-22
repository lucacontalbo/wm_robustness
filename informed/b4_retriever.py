"""B4's proxy (Huang et al., 2025) as a retriever: how much distillation on the watermarked texts raised each token,
log P_w(x_t | x_<t) - log P_ini(x_t | x_<t), with P_w their distilled proxy (external/b4.py train) and P_ini
gemma-2-2b-it before distillation (by decision; the paper only uses the two inside its attack distribution, Eq. 4).
On the text alone, with <bos>, as the proxy was trained; fp32. Gemma tokens go to the generator (OPT) tokens by
character overlap (common.spread); the first token has no score.

python informed/b4_retriever.py KGW      -> out/retrievers/b4/scores/KGW.jsonl
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scores import save, todo
from ext import model_path
from common import EXTERNAL, GENERATOR, spread

name = sys.argv[1]
device = "cuda" if torch.cuda.is_available() else "cpu"
original = model_path("google/gemma-2-2b-it")
proxy = EXTERNAL / "B4" / "work" / name / "gemma-2-2b-it-distilled"
load = lambda path: AutoModelForCausalLM.from_pretrained(
    path, torch_dtype=torch.float32, attn_implementation="eager").to(device).eval()   # eager: Gemma-2's advice
models = [load(proxy), load(original)]
tok, opt = AutoTokenizer.from_pretrained(original), AutoTokenizer.from_pretrained(GENERATOR)

with torch.no_grad():
    for row in todo("b4", name):
        enc = tok(row["watermarked"], return_offsets_mapping=True, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        log_p = [m(ids).logits[0, :-1].log_softmax(-1).gather(-1, ids[0, 1:, None])[:, 0] for m in models]
        offsets = opt(row["watermarked"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        save("b4", name, row, spread(enc["offset_mapping"][0, 1:].tolist(), (log_p[0] - log_p[1]).tolist(), offsets))
