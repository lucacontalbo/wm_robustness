"""Token choosers other than LLaDA (attack.TokenChooser), for substitution only (common.CHOOSERS).

Each gives every token of a watermarked text its substitute, decided once on the original text, whatever the
retriever and the budget (by decision). A substitute is (start, end, new ids): new ids replace tokens start..end-1,
the whole word for synonym and typo. None: the token stays.

  random  : a uniformly random generator token, not the original nor a special one;
  synonym : the word's first WordNet synonym (most common sense first), capitalized like the word;
  typo    : two consecutive, different characters of the word swapped, at a random position;
  others  : read from out/choosers/<chooser>/substitutes/<NAME>.jsonl, written by informed/<chooser>_chooser.py.

Words are runs of letters (with an inner apostrophe); tokens outside words (punctuation, digits) have no synonym or
typo.
"""
import re

import numpy as np

from common import OUT, read_jsonl

WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def substitute(ids, positions, substitutes):
    """ids with the substitutes of the tokens at positions (a word chosen through several tokens: once)."""
    out = list(ids)
    for start, end, new in sorted({tuple(map(_freeze, substitutes[p])) for p in positions if substitutes[p]},
                                  reverse=True):
        out[start:end] = new
    return out


def _freeze(x):
    return tuple(x) if isinstance(x, list) else x


class Substitutes:
    def __init__(self, chooser, name, tokenizer):
        self.chooser, self.tok = chooser, tokenizer
        self.computed = None
        if chooser not in ("random", "synonym", "typo"):
            path = OUT / "choosers" / chooser / "substitutes" / f"{name}.jsonl"
            self.computed = {r["prompt_id"]: r["substitutes"] for r in read_jsonl(path)}
            if not self.computed:
                raise SystemExit(f"{path}: empty, run first informed/{chooser.split('-')[0]}_chooser.py {name}")
        self.tokens = np.setdiff1d(np.arange(len(tokenizer)), tokenizer.all_special_ids)

    def get(self, row, ids):
        """One substitute (or None) per token of ids; None if this text is not computed yet."""
        if self.computed is not None:
            return self.computed.get(row["prompt_id"])
        rng = np.random.default_rng(row["seed"])
        if self.chooser == "random":
            return [(p, p + 1, (int(rng.choice(self.tokens[self.tokens != token])),)) for p, token in enumerate(ids)]
        return self._by_word(row["watermarked"], len(ids), synonym if self.chooser == "synonym" else
                             lambda word: typo(word, rng))

    def _by_word(self, text, n, change):
        offsets = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        out = [None] * n
        for match in WORD.finditer(text):
            tokens = [p for p, (s, e) in enumerate(offsets) if s < match.end() and match.start() < e]
            new = change(match.group())
            if new is None or not tokens:
                continue
            start, end = tokens[0], tokens[-1] + 1
            before = text[offsets[start][0]:match.start()]       # e.g. the space of " word", if in its first token
            after = text[match.end():offsets[end - 1][1]]
            space = " " if not before and match.start() and text[match.start() - 1] == " " else ""
            span = (start, end, tuple(self.tok(space + before + new + after, add_special_tokens=False)["input_ids"]))
            for p in tokens:
                out[p] = span
        return out


def synonym(word):
    """The first WordNet lemma different from the word, in WordNet's order (most common sense first), or None."""
    from nltk.corpus import wordnet
    for synset in wordnet.synsets(word.lower()):
        for lemma in synset.lemma_names():
            if lemma.lower() != word.lower():
                lemma = lemma.replace("_", " ")
                return lemma[0].upper() + lemma[1:] if word[0].isupper() else lemma
    return None


def typo(word, rng):
    """The word with two consecutive, different characters swapped, or None if it has none."""
    pairs = [i for i in range(len(word) - 1) if word[i] != word[i + 1]]
    if not pairs:
        return None
    i = int(rng.choice(pairs))
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]
