"""Retrievers: score each generator token of a text without knowing the watermark; the highest are edited first.

Each method scores the units of its own model (tokens or words); a generator token takes the highest score among the
units that overlap it in the text, and -inf if none does (it is then edited last). Ties are broken at random by
plan_edits, with the text's seed.

  random            : every token 0, so the order is the seeded random tie-break.
  self-information  : SIRA / BIRA. I(x_t) = -log p(x_t | x_<t) under a causal LM, on the text alone (no prompt, so
                      the first token has no value). Their code: Self-information-Rewrite-Attack/scripts/pre_attack.py,
                      Bias-Inversion-Rewriting-Attack/attack_utils/attacks.py.
  pll               : TSAPA (Eqs. 8, 12): each token is masked in turn and scored log P_MLM(t_i | x without t_i)
                      (Salazar et al.'s pseudo-log-likelihood); the lowest are the most suspicious, so the score is
                      -log P. Their code uses BERT without masking, which is not this formula.
  pos               : Topic-Based Watermarks (Sec. 5.3.1, eval/attacks/utils.py): NLTK's pos_tag on the words
                      split at whitespace; nouns, verbs, adjectives and adverbs (tags N*, V*, J*, R*) score 1, the
                      other words 0. Their code picks at random among the important words, as the ties here.
  entropy-roberta,  : Shi et al. 2024 (Sec. 4.3, 6.2): the prediction entropy H = -sum_v p(v) log p(v) of a word,
  entropy-llama       "estimated with a language model M ... by feeding M with the prefix or masked text without the
                      word", after the prompt. roberta: the masked text, with the word replaced by one mask (as their
                      utils.py builds it for T5, which then scores the loss of the actual word instead, not entropy).
                      llama: the prefix, H of the next token before the word's first token. Words and filters as in
                      their code: no first or last word,
                      punctuation, stop words (+ "also"), numbers, quotes, or capitalized words not after . ! ? ' "
                      (proper nouns). Words are runs of letters and digits, or single punctuation marks (theirs: NLTK
                      word_tokenize).
"""
import re

import nltk
import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from attack import DEVICE
from common import PLL_MODEL, SELF_INFORMATION_MODEL, spread

BATCH = 64         # masked copies of a text scored at once
NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "zero"]


class Retriever:
    def __init__(self, name, generator_tokenizer, model=None):   # model: a smaller stand-in, for tests
        self.name, self.gen_tok = name, generator_tokenizer
        if name != "random" and name != "pos":
            causal = name in ("self-information", "entropy-llama")       # the others are masked LMs
            model = model or (SELF_INFORMATION_MODEL if causal else PLL_MODEL)
            Model = AutoModelForCausalLM if causal else AutoModelForMaskedLM
            self.tok = AutoTokenizer.from_pretrained(model)
            dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32
            self.model = Model.from_pretrained(model, torch_dtype=dtype).to(DEVICE).eval()

    def scores(self, text, prompt):
        offsets = self.gen_tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        if self.name == "random":
            return [0.0] * len(offsets)
        spans, values = getattr(self, "_" + self.name.replace("-", "_"))(text, prompt)
        return spread(spans, values, offsets)

    @torch.no_grad()
    def _self_information(self, text, prompt):      # prompt unused, as in SIRA / BIRA
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        ids = enc["input_ids"].to(DEVICE)
        log_probs = self.model(ids).logits[0, :-1].float().log_softmax(-1)
        info = -log_probs.gather(-1, ids[0, 1:, None])[:, 0]
        return enc["offset_mapping"][0, 1:].tolist(), info.tolist()

    @torch.no_grad()
    def _pll(self, text, prompt):                   # prompt unused, as in TSAPA
        enc = self.tok(text, return_offsets_mapping=True, return_tensors="pt")
        ids, offsets = enc["input_ids"][0].to(DEVICE), enc["offset_mapping"][0].tolist()
        positions = [i for i, (s, e) in enumerate(offsets) if e > s]      # not <s>, </s>
        values = []
        for chunk in range(0, len(positions), BATCH):
            batch = positions[chunk:chunk + BATCH]
            masked = ids.repeat(len(batch), 1)
            masked[range(len(batch)), batch] = self.tok.mask_token_id
            log_probs = self.model(masked).logits[range(len(batch)), batch].float().log_softmax(-1)
            values += (-log_probs[range(len(batch)), ids[batch]]).tolist()
        return [offsets[i] for i in positions], values

    def _pos(self, text, prompt):                   # prompt unused, as in their attack
        words = list(re.finditer(r"\S+", text))
        tags = nltk.pos_tag([w.group() for w in words])
        return [w.span() for w in words], [float(tag.startswith(("N", "V", "J", "R"))) for _, tag in tags]

    @torch.no_grad()
    def _entropy_roberta(self, text, prompt):      # each word replaced by one mask, after the prompt
        words, values = entropy_words(text), []
        for chunk in range(0, len(words), BATCH):
            batch = words[chunk:chunk + BATCH]
            inputs = self.tok([prompt + " " + text[:w.start()] + self.tok.mask_token + text[w.end():] for w in batch],
                              return_tensors="pt", padding=True).to(DEVICE)
            where = inputs["input_ids"] == self.tok.mask_token_id                # one per row
            values += entropy(self.model(**inputs).logits[where]).tolist()
        return [w.span() for w in words], values

    @torch.no_grad()
    def _entropy_llama(self, text, prompt):        # next-token entropy before each word's first token
        words, shift = entropy_words(text), len(prompt) + 1
        enc = self.tok(prompt + " " + text, return_offsets_mapping=True, return_tensors="pt")
        h = entropy(self.model(enc["input_ids"].to(DEVICE)).logits[0])        # h[k]: entropy of token k + 1
        ends = enc["offset_mapping"][0, :, 1].tolist()
        first = [next(k for k, end in enumerate(ends) if end > shift + w.start()) for w in words]
        return [w.span() for w in words], [h[k - 1].item() for k in first]


def entropy(logits):
    log_p = logits.float().log_softmax(-1)
    return -(log_p.exp() * log_p).sum(-1)


def entropy_words(text):
    """Shi et al.'s candidate words (their lm_watermarking/utils.py), with their offsets in text."""
    words = list(re.finditer(r"\w+|[^\w\s]", text))
    stop = set(nltk.corpus.stopwords.words("english")) | {"also"}
    return [w for i, w in enumerate(words) if 0 < i < len(words) - 1
            and not (w.group()[0].isupper() and words[i - 1].group() not in [".", "!", "?", "'", '"'])
            and w.group().lower() not in stop and w.group().lower() not in NUMBERS
            and not w.group()[0].isdigit() and not re.match(r"[^\w\s]", w.group())]
