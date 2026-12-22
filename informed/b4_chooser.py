"""B4 as a token chooser: at each position, the most likely next token after the text on its left (with <bos>), by the
rule of their attack (attack/contra.py, ContrastiveProcessor, closed form, Eq. 2): the distribution furthest from the
distilled proxy's (external/b4.py train) within KL epsilon = 1.0 of gemma-2-2b-it's. Their constants: only the 21
most likely tokens of gemma-2-2b-it can be chosen; those on which the two models agree (or beyond the top 100) keep
their probability. Here gemma-2-2b-it only continues the text, with no paraphrase instruction (by decision), and the
token must exist in the generator's vocabulary and differ from the original one (else the token stays).

python informed/b4_chooser.py KGW      -> out/choosers/b4/substitutes/KGW.jsonl
"""
import importlib.util
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scores import save_substitutes, todo_substitutes
from ext import REPOS, model_path
from attack import DEVICE, vocabulary_map
from common import EXTERNAL, GENERATOR

name, BATCH, EPSILON = sys.argv[1], 32, 1.0
spec = importlib.util.spec_from_file_location(        # by path: MarkLLM also has a `utils` package
    "b4_func_utils", REPOS / "B4-watermark-attack" / "utils" / "func_utils.py")
b4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b4)

original = model_path("google/gemma-2-2b-it")
proxy = EXTERNAL / "B4" / "work" / name / "gemma-2-2b-it-distilled"
gemma, proxy = (AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="eager")
                .to(DEVICE).eval() for path in (original, proxy))
tok, opt = AutoTokenizer.from_pretrained(original, padding_side="left"), AutoTokenizer.from_pretrained(GENERATOR)
tok.pad_token = tok.pad_token or tok.eos_token
to_opt = vocabulary_map(tok, opt)


def contrast(p, q):
    """Their new scores from the log-probabilities of gemma-2-2b-it (p) and of the proxy (q)."""
    top = p.topk(100).values
    keep = ((q.exp() - p.exp()).abs() < 1 / p.shape[-1]) | (p < top[:, -1:])       # not optimized
    new, valid = p.clone(), ~keep.all(-1)
    if valid.any():
        _, h = b4.optimize_distribution(p.masked_fill(keep, -torch.inf)[valid].log_softmax(-1), q[valid], EPSILON)
        new[valid] = torch.where(keep[valid], p[valid], h)
    return new.masked_fill(p < top[:, -80, None], -torch.inf)


with torch.no_grad():
    for row in todo_substitutes("b4", name):
        ids, new = opt(row["watermarked"], add_special_tokens=False)["input_ids"], []
        for b in range(0, len(ids), BATCH):
            positions = range(b, min(b + BATCH, len(ids)))
            enc = tok([(tok.bos_token or "") + opt.decode(ids[:p]) for p in positions], add_special_tokens=False,
                      padding=True, return_tensors="pt").to(DEVICE)
            p, q = (m(**enc).logits[:, -1, :len(to_opt)].double().log_softmax(-1)      # their code checks the sums
                    for m in (gemma, proxy))
            same = to_opt == torch.tensor([ids[i] for i in positions], device=DEVICE)[:, None]
            score, choice = contrast(p, q).masked_fill(same | (to_opt == -1), -torch.inf).max(-1)
            new += [[t] if s > -torch.inf else None for s, t in zip(score.tolist(), to_opt[choice].tolist())]
        save_substitutes("b4", name, row, new)
