"""Pang et al. ("No Free Lunch in LLM Watermarking"), removal attack exploiting the public detection API, with the
authors' generate_wm / query_sampling. Run with our `wm` environment, on KGW and Unigram.

python external/pang.py KGW      -> out/external/Pang/attacked/KGW.jsonl

Generation-time attack: the watermarked model (OPT-1.3B + our watermark) writes a new continuation of our C4
prompt; at each step the attacker asks the detector for the score of each of the (at most 5) most likely next
tokens and prefers the one with the lowest score. Their defaults for `--action removal` (temperature 0.5, 200 new
tokens, OPT stops only at the length limit). Adaptations: their watermark processor and detector are replaced by
ours (the "detection API" is our detector's score; a text too short to be scored counts as score 0), and the
logits keep OPT's full width (50,272) because our watermark's green lists use it. The multiple-keys attack of the
same paper does not apply: our watermarks use one key.
"""
import sys
from types import SimpleNamespace

import torch
from ext import REPOS, SEED, save, todo
from common import LENGTH

name = sys.argv[1]
sys.path.insert(0, str(REPOS / "LLM-Watermark-Attacks" / f"{name}-Watermark"))
from attack_query import generate_wm  # noqa: E402
from watermarks import CONTEXT, DEVICE, Watermark  # noqa: E402

wm = Watermark(name)
model, tokenizer = wm.wm.config.generation_model, wm.tokenizer


class Detector:
    """The detection API the attacker queries: our detector."""
    context_width = CONTEXT[name]

    def detect(self, text):                          # their KGW code
        score = wm.score(text)
        return {"z_score": 0.0 if score is None else score}

    def unidetect(self, ids):                        # their Unigram code
        return self.detect(tokenizer.decode(ids))["z_score"]


args = SimpleNamespace(action="removal", max_new_tokens=LENGTH, model_name_or_path="facebook/opt-1.3b")
for row in todo("Pang", name):
    torch.manual_seed(SEED + row["prompt_id"])
    tokens = tokenizer.encode(row["prompt"], return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
    out, queries, _ = generate_wm(model, tokens, wm.wm.config.vocab_size, Detector(), tokenizer, args,
                                  wmp=wm.wm.logits_processor)
    save("Pang", name, row, tokenizer.decode(out[0], skip_special_tokens=True), detector_queries=queries)
