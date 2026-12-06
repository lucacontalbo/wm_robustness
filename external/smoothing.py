"""Watermark smoothing attack (Chang et al.), with the authors' DenoiseWatermarkLogitsWarper. Run with our `wm`
environment, on the watermarks their code attacks that we also use: KGW, Unigram, DIP, SIR.

python external/smoothing.py KGW     -> out/external/Smoothing/attacked/KGW.jsonl

Generation-time attack: the watermarked model (OPT-1.3B + our watermark) generates a new continuation of our C4
prompt, and their warper, applied after the watermark, mixes its top-20 distribution with that of a small
reference model, more so where the watermarked model looks uncertain. Settings of their run_opt.sh: reference
OPT-125m (same tokenizer as OPT-1.3B, which their method needs, so it cannot be ATTACKER), strength 0.5. Their
main.py passes `strength=` but their class only accepts `attack_alpha=` (renamed), so strength 0.5 is passed as
attack_alpha; the other arguments keep their defaults (top-20, bounds 0 and 1). Same generation settings as our
watermarked texts.
"""
import sys

import torch
from transformers import AutoModelForCausalLM, LogitsProcessorList
from ext import REPOS, SEED, save, todo

sys.path.insert(0, str(REPOS / "watermark_smoothing"))
from attack_processor import DenoiseWatermarkLogitsWarper  # noqa: E402
from watermarks import DEVICE, GEN_KWARGS, Watermark  # noqa: E402

name = sys.argv[1]
assert name in {"KGW", "Unigram", "DIP", "SIR"}
wm = Watermark(name)
reference = AutoModelForCausalLM.from_pretrained("facebook/opt-125m").to(DEVICE).eval()
warper = DenoiseWatermarkLogitsWarper(reference_model=reference, attack_alpha=0.5)
processors = LogitsProcessorList([wm.wm.logits_processor, warper])     # as in their generate_watermarked_text

for row in todo("Smoothing", name):
    torch.manual_seed(SEED + row["prompt_id"])
    inputs = wm.tokenizer(row["prompt"], return_tensors="pt").to(DEVICE)
    out = wm.wm.config.generation_model.generate(**inputs, logits_processor=processors, **GEN_KWARGS)
    text = wm.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    save("Smoothing", name, row, text, reference_model="facebook/opt-125m", attack_alpha=0.5)
