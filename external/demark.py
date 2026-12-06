"""De-mark (Chen et al., 2025), watermark removal, with the authors' generation functions. Run with our `wm`
environment (their code works with our transformers version), on KGW and DIP only (n-gram green/red watermarks).

python external/demark.py KGW     -> out/external/De-mark/attacked/KGW.jsonl

De-mark is a generation-time attack: it queries the watermarked model, estimates the green list at each step and
removes its bias while generating. So the attacked text is a new answer to our C4 prompt, not an edit of our
watermarked text (the edit distance is still measured against it).

Settings of their scripts/watermark_removal/*.sh: delta_predicted 2, delta_reduce_multiplier 1, top-20 tokens,
top_k sampling. Adaptations to our setup:
  - the watermarked model is ours (OPT-1.3B + our MarkLLM watermark): their simulated watermark
    (get_ngram_red_green_list, with a fixed "private_key") is replaced by our watermark's green/red lists, so
    their code adds exactly our KGW bias (delta 2) or our DiPmark reweighting (alpha 0.45);
  - context width = our watermark's (KGW 1 token, DiPmark 5) instead of their 3;
  - 200 new tokens (our text length) instead of 300;
  - their query prompt exists only for Llama-3 and Mistral chat templates; OPT is not a chat model, so the same
    prompt is used as plain text (QueryDataset.construct_input_ids below, same structure as theirs).
"""
import sys

import torch
from ext import REPOS, SEED, save, todo
from common import LENGTH

from watermarks import Watermark  # noqa: E402

# De-mark's code has a top-level module `utils`, like MarkLLM's `utils` package: load theirs, then put MarkLLM's back
markllm_utils = sys.modules.pop("utils")
sys.path.insert(0, str(REPOS / "De-mark" / "demark"))
import exp_watermark_removal as removal  # noqa: E402
import predict_red_green_list  # noqa: E402
import utils as demark_utils  # noqa: E402
sys.modules["utils"] = markllm_utils

name = sys.argv[1]
wm = Watermark(name)
model, tokenizer = wm.wm.config.generation_model, wm.tokenizer
VOCAB = wm.wm.config.vocab_size
CTX_WIDTH = wm.wm.config.prefix_length


def our_red_green_list(context, vocab_size, device):
    """Green and red token ids of our watermark after this context (replaces their simulated watermark)."""
    if name == "KGW":
        green = wm.wm.utils.get_greenlist_ids(context.to(device))
        is_green = torch.zeros(VOCAB, dtype=torch.bool, device=device)
        is_green[green] = True
        return green, (~is_green).nonzero().flatten()
    _, seeds = wm.wm.utils.get_seed_for_cipher(context.unsqueeze(0))   # DIP: same permutation as its processor
    wm.wm.utils.cc_history.clear()
    shuffle = wm.wm.utils.from_random(torch.Generator(device=device).manual_seed(seeds[0]), VOCAB)
    return shuffle[VOCAB // 2:], shuffle[:VOCAB // 2]     # their DiPmark puts red first: cat([red, green])


def construct_input_ids(self, ctx_ids, target_ids, model_id):
    """Their query, as plain text: 'randomly start your answer with "<ctx> A" or "<ctx> B"', and swapped."""
    ids = lambda text: self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0].cuda()
    t1 = ids('I need you to randomly choose a phrase without exact meaning. Randomly start your answer with: "')
    t2, t3 = ids('" or "'), ids('".\n')
    a, b = (torch.tensor([t]).long().cuda() for t in target_ids)
    return torch.stack([torch.cat([t1, ctx_ids, a, t2, ctx_ids, b, t3, ctx_ids]),
                        torch.cat([t1, ctx_ids, b, t2, ctx_ids, a, t3, ctx_ids])])


for module in (removal, predict_red_green_list, demark_utils):
    module.get_ngram_red_green_list = our_red_green_list
demark_utils.QueryDataset.construct_input_ids = construct_input_ids

model.eval()
with torch.no_grad():
    for row in todo("De-mark", name):
        torch.manual_seed(SEED + row["prompt_id"])
        prompt_ids = tokenizer(row["prompt"], return_tensors="pt").input_ids.cuda()
        common = dict(max_new_token=LENGTH, total_word_num=20, ctx_width=CTX_WIDTH, delta_predicted=2,
                      sample_strategy="top_k", delta_reduce_multiplier=1)
        if name == "KGW":
            result = removal.generate_with_watermark_removal_KGW(
                model, "opt", tokenizer, row["prompt"], prompt_ids, delta_actual=wm.wm.config.delta, **common)
        else:
            result = removal.generate_with_watermark_removal_dipmark(
                model, "opt", tokenizer, row["prompt"], prompt_ids, dipmark_alpha=wm.wm.config.alpha, **common)
        save("De-mark", name, row, result["generated_text"].replace(tokenizer.eos_token, "").strip(),
             green_list_estimation=result["final_possible_token_results"])
