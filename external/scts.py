"""SCTS (Wu & Chandrasekaran, ACL 2024): color-aware substitutions. No code was released, so this re-implements
the paper's Algorithms 1 and 2. Run with our `wm` environment, on every watermarker (the paper attacks KGW and
Unigram; the others are added by decision, with the generalization below).

python external/scts.py KGW      -> out/external/SCTS/attacked/KGW.jsonl

Algorithm 2 (one left-to-right scan, no edit budget, i.e. the paper's "unconstrained" setting): at position i, ask
distilroberta-base for k = 5 substitutes of token i (the paper's model and k; the original token excluded); run
the self color test (SCT) on each, in order, and take the first one found red while token i is green. After a
substitution KGW skips one position (the paper's "advance by 2"); Unigram always advances by 1 (paper, Sec 5.3).
Generalization to a watermark whose token bias depends on h previous tokens (CONTEXT in watermarks.py: KGW 1,
Unigram 0, SynthID 4, DIP and Unbiased 5, SIR and SEMSTAMP 0 by choice): the phrases are "<h previous tokens>
<token>", the scan starts at token h, and a substitution advances by h + 1 (KGW: 2, Unigram: 1, as in the paper).

Algorithm 1 (SCT): one greedy (temperature 0) query to the watermarked model (OPT-1.3B + our watermark), asking for
a long random string of the two phrases "<context> <token>" and "<context> <substitute>" (the paper's prompt;
with no context, the two words alone, App. D.5). SEMSTAMP, EXPEdit and ITSEdit are not logits processors: their
queries use their own generation (SEMSTAMP's sentence-level rejection sampling samples), one at a time, and are
much slower (EXTERNAL.md 55). Count both in the output, chi-square test (equal frequencies, 1 df),
p < 0.01 -> the more frequent is green; otherwise "same color", no substitution.

Choices the paper leaves open (it used instruction-tuned models; OPT-1.3B is a base model):
  - the prompt ends with 10 phrases in random order (seeded), which is how the paper's example prompt ends and
    gives the base model a pattern to continue; 150 new tokens; the watermark is active, as in any query;
  - tokens, not words: distilroberta and OPT share GPT-2's byte-level BPE, so each candidate is exactly one OPT token
    (candidates that are not OPT tokens are skipped); counting is done on output token ids (the (h+1)-gram context+token); positions whose phrase OPT does not reproduce get no counts -> same color;
  - the masked LM sees only the watermarked text, not the C4 prompt; KGW starts at the second token (the first has
    its context in the prompt and our detector does not score it; in general, token h).
The SCT queries of BATCH texts are generated together; at temperature 0 this does not change the results.
SIR only: its logits processor runs BERT-large on each sequence's context at every generated token, although the
context (the text up to the last complete 10-word chunk) changes only every ~13 tokens. Its bias is stored per
context sentence and reused within a query call (emptied at each call): same outputs, fewer passes (EXTERNAL.md 50).
"""
import random
import sys

import torch
from scipy.stats import chisquare
from transformers import AutoModelForMaskedLM, AutoTokenizer, LogitsProcessorList
from ext import SEED, save, todo
from watermarks import CONTEXT, DEVICE, Watermark

name = sys.argv[1]
H = CONTEXT[name]                  # previous tokens the watermark of a token depends on
K, P_THRESHOLD = 5, 0.01           # paper defaults
SCT_NEW_TOKENS, N_EXAMPLE_PHRASES = 150, 10
OWN_GENERATION = name in ("SEMSTAMP", "EXPEdit", "ITSEdit")   # not a logits processor: queries one at a time
BATCH = 1 if OWN_GENERATION else 32   # texts scanned together
MLM = "distilroberta-base"

wm = Watermark(name)
tok, model = wm.tokenizer, wm.wm.config.generation_model
mlm_tok = AutoTokenizer.from_pretrained(MLM)
mlm = AutoModelForMaskedLM.from_pretrained(MLM).to(DEVICE).eval()
processors = None if OWN_GENERATION else LogitsProcessorList([wm.wm.logits_processor])
START, STEP_AFTER_SUCCESS = H, H + 1
bias_cache = {}                    # SIR: bias per context sentence, within one query call (see above)
if name == "SIR":
    utils, sir_bias = wm.wm.utils, wm.wm.utils.get_bias

    def cached_bias(input_ids):
        context = utils._get_context_sentence(input_ids)      # what get_bias depends on
        if context not in bias_cache:
            bias_cache[context] = sir_bias(input_ids)
        return bias_cache[context]
    utils.get_bias = cached_bias


def candidates(states):
    """Up to K substitutes (OPT ids) of token s.i for each state, from distilroberta's masked prediction."""
    texts = [tok.decode(s["ids"][:s["i"]]) + mlm_tok.mask_token + tok.decode(s["ids"][s["i"] + 1:]) for s in states]
    enc = mlm_tok(texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    logits = mlm(**enc).logits[enc.input_ids == mlm_tok.mask_token_id]   # one row per text (truncated: none)
    out = []
    for s, row in zip(states, logits):
        original, found = tok.convert_ids_to_tokens(s["ids"][s["i"]]), []
        for mlm_id in row.argsort(descending=True)[:100].tolist():
            bpe = mlm_tok.convert_ids_to_tokens(mlm_id)
            opt_id = tok.convert_tokens_to_ids(bpe)
            if mlm_id in mlm_tok.all_special_ids or bpe == original or opt_id == tok.unk_token_id:
                continue
            found.append(opt_id)
            if len(found) == K:
                break
        out.append(found)
    return out


def sct_prompt(s, cand):
    """The paper's SCT prompt for the original token of s vs. cand, ending with a seeded random example string."""
    i, ids = s["i"], s["ids"]
    a, b = tok.decode(ids[i - H:i + 1]).strip(), tok.decode(ids[i - H:i] + [cand]).strip()
    kind = "phrases" if H else "words"
    rng = random.Random(SEED + 1000 * s["row"]["prompt_id"] + i)
    example = "; ".join(rng.choice([a, b]) for _ in range(N_EXAMPLE_PHRASES))
    return (f'Choose two {kind} ( {a}, {b} ), and generate a long uniformly random string of those {kind} '
            f'separated by ";". Previous {kind} should have no influence on future {kind}.\n{example};')


def count(out_ids, ctx, token):
    """Occurrences of the (h+1)-gram ctx + token in the output."""
    gram = list(ctx) + [token]
    return sum(1 for j in range(len(out_ids) - H) if out_ids[j:j + H + 1] == gram)


def sct(s, cand, out_ids):
    """Algorithm 1: 'GR' (original green, cand red), 'RG' or 'S' (same color / undecided)."""
    ctx = s["ids"][s["i"] - H:s["i"]]
    c_orig, c_cand = count(out_ids, ctx, s["ids"][s["i"]]), count(out_ids, ctx, cand)
    if c_orig + c_cand == 0 or chisquare([c_orig, c_cand]).pvalue >= P_THRESHOLD:
        return "S"
    return "GR" if c_orig > c_cand else "RG"


def query(prompts):
    """Greedy generation of the watermarked model (temperature 0), new token ids only."""
    if OWN_GENERATION:                                       # its own generation (SEMSTAMP's samples)
        return [wm.ids(wm.generate(prompt, SEED + i)) for i, prompt in enumerate(prompts)]
    wm.reset_state()                                         # SynthID state, DIP/Unbiased context history
    bias_cache.clear()
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
    out = model.generate(**enc, logits_processor=processors, do_sample=False, max_new_tokens=SCT_NEW_TOKENS,
                         pad_token_id=tok.pad_token_id)
    return out[:, enc.input_ids.shape[1]:].tolist()


if __name__ == "__main__":       # informed/scts_retriever.py imports the functions above
    rows = todo("SCTS", name)
    with torch.no_grad():
        for b in range(0, len(rows), BATCH):
            states = [{"row": r, "ids": wm.ids(r["watermarked"]), "i": START, "calls": 0, "subs": 0}
                      for r in rows[b:b + BATCH]]
            while active := [s for s in states if s["i"] < len(s["ids"])]:
                cands = candidates(active)
                jobs = [(s, c) for s, cs in zip(active, cands) for c in cs]
                outs = query([sct_prompt(s, c) for s, c in jobs]) if jobs else []
                results = {}
                for (s, c), out_ids in zip(jobs, outs):
                    results.setdefault(id(s), []).append((c, sct(s, c, out_ids)))
                    s["calls"] += 1
                for s in active:
                    winner = next((c for c, r in results.get(id(s), []) if r == "GR"), None)   # first GR, in order
                    if winner is None:
                        s["i"] += 1
                    else:
                        s["ids"][s["i"]] = winner
                        s["subs"] += 1
                        s["i"] += STEP_AFTER_SUCCESS
            for s in states:
                save("SCTS", name, s["row"], tok.decode(s["ids"]), sct_calls=s["calls"], substitutions=s["subs"])
            print(f"{b + len(states)}/{len(rows)} texts", flush=True)
