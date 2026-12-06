"""Uniform access to the MarkLLM watermarks: generate, detect, and per-token evidence.

The MarkLLM fixes applied here are listed in MAPPING.md.
"""
import math
import multiprocessing
import os
import sys
import zlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from common import GENERATOR, MARKLLM, WATERMARKS

# MarkLLM uses paths relative to its own folder, so we import it from there.
sys.path.insert(0, str(MARKLLM))
os.chdir(MARKLLM)
from utils.transformers_config import TransformersConfig
from watermark.auto_watermark import AutoWatermark

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GEN_KWARGS = dict(max_new_tokens=200, min_length=230, do_sample=True, top_k=50, no_repeat_ngram_size=4)
MIN_TOKENS = 8           # texts shorter than this get no score
EXPEDIT_RUNS = 500       # MarkLLM default is 100: too coarse for a 1% threshold

P_VALUE_METHODS = {"Unbiased", "EXPEdit", "ITSEdit"}   # score = -p

# Evidence of an unwatermarked token (on average).
NEUTRAL = {"KGW": 0.5, "Unigram": 0.5, "DIP": 0.5, "SEMSTAMP": 0.5, "SIR": 0.0,
           "Unbiased": 0.0, "SynthID": 0.5, "EXPEdit": 1.0, "ITSEdit": -1 / 3}

# Number of previous tokens a token's watermark depends on. Semantic methods (SIR, SEMSTAMP)
# are 0 by choice: we always take the most watermarked tokens, even if already affected.
CONTEXT = {"KGW": 1, "DIP": 5, "Unbiased": 5, "SynthID": 4,
           "Unigram": 0, "EXPEdit": 0, "ITSEdit": 0, "SIR": 0, "SEMSTAMP": 0}


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(GENERATOR)
    tokenizer.clean_up_tokenization_spaces = False   # decode() must not change the text
    return tokenizer


def aligned_costs(cost, gamma):
    """Cost of each token with the key it is matched to, None if it is a gap.

    Same dynamic program as MarkLLM's levenshtein.pyx; cost[i, j] = token i against key j.
    """
    m, k = cost.shape
    table = np.zeros((m + 1, k + 1))
    table[0], table[:, 0] = gamma * np.arange(k + 1), gamma * np.arange(m + 1)
    for i in range(1, m + 1):
        for j in range(1, k + 1):
            table[i, j] = min(table[i - 1, j] + gamma, table[i, j - 1] + gamma,
                              table[i - 1, j - 1] + cost[i - 1, j - 1])
    result, i, j = [None] * m, m, k
    while i > 0 and j > 0:
        if table[i, j] == table[i - 1, j - 1] + cost[i - 1, j - 1]:
            i, j = i - 1, j - 1
            result[i] = cost[i, j]
        elif table[i, j] == table[i - 1, j] + gamma:
            i -= 1
        else:
            j -= 1
    return result


class Watermark:
    def __init__(self, name, with_model=True):
        assert name in WATERMARKS
        self.name = name
        self.neutral, self.context = NEUTRAL[name], CONTEXT[name]
        self.tokenizer = load_tokenizer()
        model = AutoModelForCausalLM.from_pretrained(GENERATOR).to(DEVICE).eval() if with_model else None
        config = TransformersConfig(model=model, tokenizer=self.tokenizer, vocab_size=50272,
                                    device=DEVICE, **GEN_KWARGS)
        if name == "ITSEdit":   # AutoWatermark.load() crashes on ITSEdit
            from watermark.its_edit import ITSEdit
            self.wm = ITSEdit(f"config/{name}.json", config)
        else:
            self.wm = AutoWatermark.load(name, f"config/{name}.json", config)
        if name == "Unbiased":
            # MarkLLM draws a random key in every process; use the key in the config file.
            self.wm.config.hash_key = str(self.wm.config.config_dict["key"]).encode()
            self.wm.utils.value_transformation = float   # keep raw per-token scores

    def ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def generate(self, prompt, seed):
        """Watermarked continuation of the prompt, without the prompt."""
        torch.manual_seed(seed)
        if self.name == "SynthID":
            self.wm.logits_processor.state = None        # MarkLLM never resets it between texts
        if self.name == "ITSEdit":
            torch.manual_seed(self.wm.config.key)        # otherwise the detector uses another key
        text = self.wm.generate_watermarked_text(prompt)
        if self.name == "ITSEdit":                       # the only one that returns no prompt
            return text
        if text.startswith(prompt):
            return text[len(prompt):]
        raise ValueError(f"cannot strip the prompt: {prompt!r}")

    def reset_state(self):
        """Per-text state that MarkLLM's own generate_watermarked_text resets, for direct use of the processor."""
        if self.name == "SynthID":
            self.wm.logits_processor.state = None
        if hasattr(self.wm, "utils") and hasattr(self.wm.utils, "cc_history"):    # DIP, Unbiased
            self.wm.utils.state_indicator = 0
            self.wm.utils.cc_history.clear()

    def generate_batch(self, prompts, seed):
        """Like generate(), for many prompts at once. Only for watermarks that are a logits processor.
        DIP and Unbiased share their seen-context history across the batch (contexts rarely repeat across texts)."""
        self.reset_state()
        torch.manual_seed(seed)
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(DEVICE)
        out = self.wm.config.generation_model.generate(
            **inputs, logits_processor=LogitsProcessorList([self.wm.logits_processor]), **GEN_KWARGS)
        return self.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def score(self, text):
        """Detection score, higher = more watermarked. None if the text cannot be scored."""
        if len(self.ids(text)) < MIN_TOKENS or not text.strip():
            return None
        if self.name == "EXPEdit":
            score = self._expedit_pvalue(text)
        else:
            with torch.no_grad(), np.errstate(invalid="ignore", divide="ignore"):
                score = float(self.wm.detect_watermark(text)["score"])
        if math.isnan(score):
            return None
        return -score if self.name in P_VALUE_METHODS else score

    def evidence(self, text):
        """One value per token, higher = more watermarked. Unscored tokens get the neutral value."""
        with torch.no_grad():
            values = getattr(self, f"_evidence_{self.name.lower()}")(text, self.ids(text))
        return [self.neutral if v is None else float(v) for v in values]

    # ---- per-token evidence, one function per method ----

    def _evidence_kgw(self, text, ids):
        _, flags = self.wm.utils.score_sequence(torch.tensor(ids, device=DEVICE))
        return [None if f == -1 else f for f in flags]

    def _evidence_unigram(self, text, ids):
        _, flags = self.wm.utils.score_sequence(torch.tensor(ids))
        return flags

    def _evidence_dip(self, text, ids):
        self.wm.utils.state_indicator = 1
        _, flags = self.wm.utils.score_sequence(torch.tensor(ids, device=DEVICE))
        self.wm.utils.cc_history.clear()
        return [None if f == -1 else f for f in flags]

    def _evidence_unbiased(self, text, ids):
        self.wm.utils.state_indicator = 1
        _, values = self.wm.utils.score_sequence(text)
        self.wm.utils.cc_history.clear()
        return values

    def _evidence_synthid(self, text, ids):
        processor, ids = self.wm.logits_processor, torch.tensor([ids], device=DEVICE)
        g = processor.compute_g_values(ids)[0].float().mean(-1).tolist()
        new_context = processor.compute_context_repetition_mask(ids)[0].tolist()
        return [None] * (processor.ngram_len - 1) + [v if ok else None for v, ok in zip(g, new_context)]

    def _evidence_expedit(self, text, ids):
        xi = self.wm.utils.xi.numpy()
        _, shift = self.wm.utils.one_run(np.array(ids), xi)
        keys = xi[(shift + np.arange(len(ids))) % len(xi)]
        return [None if c is None else -c for c in aligned_costs(np.log(1 - keys[:, ids].T), 0.0)]

    def _evidence_itsedit(self, text, ids):
        # Same key as detect_watermark(): the first seed drawn after manual_seed(key).
        config, utils = self.wm.config, self.wm.utils
        torch.manual_seed(config.key)
        seed = torch.randint(2**32, (config.sequence_length,))[0]
        xi, pi = utils.transform_key_func(torch.Generator().manual_seed(int(seed)),
                                          config.pseudo_length, config.vocab_size)
        _, shift = utils.phi(torch.tensor(ids), config.pseudo_length, len(ids),
                             torch.Generator().manual_seed(int(seed)), utils.transform_key_func,
                             config.vocab_size, lambda x, y: self.wm.transform_edit_score(x, y, 1),
                             normalize=True)
        ranks = (torch.argsort(pi)[ids].float() / config.vocab_size).numpy()
        keys = xi[(shift + torch.arange(len(ids))) % len(xi), 0].numpy()
        return [None if c is None else -c for c in aligned_costs(np.abs(ranks[:, None] - keys), 1.0)]

    def _evidence_sir(self, text, ids):
        # A token's bias depends on all the chunks of words before its own chunk.
        utils = self.wm.utils
        chunks = ["".join(words) for words in utils.get_text_split(text)]
        ends = np.cumsum([len(c) for c in chunks])
        biases = [None]
        for i in range(1, len(chunks)):
            embedding = utils.get_embedding("".join(chunks[:i]).strip())
            output = utils.transform_model(embedding).cpu()[0].numpy()
            biases.append(-utils.scale_vector(output)[utils.mapping])
        values = []
        for token, (_, end) in zip(ids, self._offsets(text)):
            chunk = min(np.searchsorted(ends, end), len(chunks) - 1)
            values.append(None if biases[chunk] is None else biases[chunk][token])
        return values

    def _evidence_semstamp(self, text, ids):
        # 1 for tokens in sentences accepted by the detector, 0 otherwise; first sentence unscored.
        from nltk.tokenize import sent_tokenize
        config, utils = self.wm.config, self.wm.utils
        lsh, n_bins = utils.get_lsh_model(), 2 ** config.dimension_d
        sentences = sent_tokenize(text)
        hashes = lsh.get_hash(sentences)
        flags = [None]
        for previous, current in zip(hashes, hashes[1:]):
            utils.rng.manual_seed(config.prime_P * previous)
            accepted = torch.randperm(n_bins, device=DEVICE, generator=utils.rng)[:int(n_bins * config.gamma)]
            flags.append(int(current in accepted))
        ends, position = [], 0
        for sentence in sentences:
            position = text.index(sentence, position) + len(sentence)
            ends.append(position)
        return [flags[min(np.searchsorted(ends, end), len(flags) - 1)] for _, end in self._offsets(text)]

    def _offsets(self, text):
        return self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    # ---- EXPEdit detection: MarkLLM's test, reading only the key columns of the text's tokens ----

    def _expedit_pvalue(self, text):
        from watermark.exp_edit.cython_files.levenshtein import levenshtein
        tokens, columns = np.unique(self.ids(text), return_inverse=True)
        columns, n = columns.astype(np.int64), self.wm.config.pseudo_length
        shifts = [(j + np.arange(len(columns))) % n for j in range(n)]

        def statistic(key):
            return min(levenshtein(columns, key[shift], 0.0) for shift in shifts)

        observed = statistic(self.wm.utils.xi.numpy()[:, tokens])
        rng = np.random.default_rng(zlib.crc32(text.encode()))
        null = [statistic(rng.random((n, len(tokens)), dtype=np.float32)) for _ in range(EXPEDIT_RUNS)]
        return (sum(x <= observed for x in null) + 1) / (EXPEDIT_RUNS + 1)


_current = None   # the watermark used by the worker processes


def _score(text):
    return _current.score(text)


def score_all(name, texts):
    """Yield the score of each text. EXPEdit and ITSEdit are slow and CPU-only, so they use all cores."""
    global _current
    _current = Watermark(name, with_model=(name == "Unbiased"))   # only Unbiased needs the model to detect
    if name in ("EXPEdit", "ITSEdit"):
        torch.set_num_threads(1)
        with multiprocessing.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
            yield from pool.imap(_score, texts)
    else:
        yield from map(_score, texts)
