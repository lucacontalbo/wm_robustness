"""The attack: choose which tokens to edit, then apply the edits (LLaDA fills the masks)."""
import math

import numpy as np
import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from common import TOKEN_CHOOSER

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OPERATIONS = ["substitution", "deletion", "insertion"]
MAX_STEPS = 32   # unmasking steps of the diffusion model


def plan_edits(evidence, neutral, context, setting, seed):
    """Order all positions from the first to the last to be edited: [(position, operation), ...].

    Repeatedly take the token with the most evidence (ties at random). The tokens whose watermark
    is broken by that edit, because it falls in their context, become neutral.
    An edit budget of k edits uses the first k entries, so budgets are nested.
    """
    rng = np.random.default_rng(seed)
    evidence, tie_break = list(evidence), rng.random(len(evidence))
    remaining, plan, operations = set(range(len(evidence))), [], {}
    while remaining:
        p = max(remaining, key=lambda i: (evidence[i], tie_break[i]))
        remaining.remove(p)
        operation = draw_operation(p, operations, rng) if setting == "mixed" else setting
        operations[p] = operation
        plan.append((p, operation))
        # an insertion goes before p, so p itself is affected as well
        first = p if operation == "insertion" else p + 1
        for q in range(first, min(first + context, len(evidence))):
            evidence[q] = neutral
    return plan


def draw_operation(p, operations, rng):
    """Mixed setting: draw one of the operations that does not put an insertion next to a deletion.

    Insertions go before their token, so deleting p - 1 and inserting before p are adjacent
    (together they would just be one substitution).
    """
    allowed = [op for op in OPERATIONS
               if not (op == "insertion" and operations.get(p - 1) == "deletion")
               and not (op == "deletion" and operations.get(p + 1) == "insertion")]
    return str(rng.choice(allowed))


def apply_edits(ids, edits):
    """Token list where each element is a token id, or ("mask", banned token or None)."""
    operations, out = dict(edits), []
    for p, token in enumerate(ids):
        operation = operations.get(p)
        if operation == "substitution":
            out.append(("mask", token))          # the original token is not allowed
        elif operation == "insertion":
            out += [("mask", None), token]
        elif operation != "deletion":
            out.append(token)
    return out


def vocabulary_map(tok, gen_tok):
    """For each token of tok, the generator token with the same string (-1 if there is none)."""
    special = set(tok.all_special_ids)
    strings = [tok.decode([i], clean_up_tokenization_spaces=False) for i in range(len(tok))]
    mapping = torch.full((len(strings),), -1, dtype=torch.long)
    for i, ids in enumerate(gen_tok(strings, add_special_tokens=False)["input_ids"]):
        # "�" marks an incomplete character
        if len(ids) == 1 and i not in special and "�" not in strings[i]:
            mapping[i] = ids[0]
    return mapping.to(DEVICE)


class TokenChooser:
    """Masked diffusion model that fills every mask with exactly one generator token."""

    def __init__(self, generator_tokenizer, name=TOKEN_CHOOSER):
        self.gen_tok = generator_tokenizer
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if "LLaDA" in name:
            self.model = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16)
            self.mask_id = 126336
        else:   # small masked LM, only for smoke tests
            self.model = AutoModelForMaskedLM.from_pretrained(name)
            self.mask_id = self.tok.mask_token_id
        self.model = self.model.to(DEVICE).eval()
        self.to_gen = self._map_vocabulary()

    def _map_vocabulary(self):
        mapping = vocabulary_map(self.tok, self.gen_tok)
        if self.mask_id < len(mapping):
            mapping[self.mask_id] = -1
        return mapping

    @torch.no_grad()
    def fill(self, prompt, tokens):
        """Replace the masks in `tokens` (see apply_edits), reading the prompt as left context."""
        # Build the chooser's input: prompt, then kept text re-tokenized, with one mask per edit.
        input_ids = self._encode(prompt)
        if self.tok.bos_token_id is not None:
            input_ids.insert(0, self.tok.bos_token_id)
        mask_positions, banned, run = [], [], []
        for item in tokens + [None]:             # None flushes the last run
            if isinstance(item, int):
                run.append(item)
                continue
            if run:
                input_ids += self._encode(self.gen_tok.decode(run))
                run = []
            if item is not None:
                mask_positions.append(len(input_ids))
                banned.append(item[1])
                input_ids.append(self.mask_id)

        x = torch.tensor([input_ids], device=DEVICE)
        todo = torch.ones(len(mask_positions), dtype=torch.bool, device=DEVICE)
        where = torch.tensor(mask_positions, dtype=torch.long, device=DEVICE)
        filled = torch.full_like(where, -1)
        blocked = self.to_gen.repeat(len(where), 1) == -1
        for row, token in enumerate(banned):
            if token is not None:
                blocked[row] |= self.to_gen == token

        # Each step fills the masks the model is most confident about, the rest stay masked.
        steps = min(len(where), MAX_STEPS)
        for step in range(steps):
            logits = self.model(x).logits[0, where, :len(self.to_gen)].float()
            probs, choice = logits.masked_fill(blocked, -math.inf).softmax(-1).max(-1)
            n_fill = math.ceil(int(todo.sum()) / (steps - step))
            chosen = probs.masked_fill(~todo, -1).topk(n_fill).indices
            x[0, where[chosen]] = choice[chosen]
            filled[chosen] = self.to_gen[choice[chosen]]
            todo[chosen] = False

        new = iter(filled.tolist())
        return [t if isinstance(t, int) else next(new) for t in tokens]

    def _encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]


def edit_distance(a, b):
    """Levenshtein distance between two token lists."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]
