"""An instruction-tuned LLM that answers one prompt, greedily (run_fluency.py, run_paraphrase.py)."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from attack import DEVICE


class Rewriter:
    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(DEVICE).eval()

    @torch.no_grad()
    def __call__(self, prompt, text):
        """The answer to prompt, at most 2x the tokens of text (the one to rewrite)."""
        # one user turn (some templates have no system role); no thinking where it is optional
        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           enable_thinking=False, return_tensors="pt").to(DEVICE)
        pad = self.tok.eos_token_id if self.tok.pad_token_id is None else self.tok.pad_token_id
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, pad_token_id=pad,
                                  max_new_tokens=2 * len(self.tok(text)["input_ids"]))
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
