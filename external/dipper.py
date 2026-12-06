"""DIPPER paraphrase (Krishna et al., 2023), with the authors' DipperParaphraser class.

python external/dipper.py KGW 60      -> out/external/DIPPER-60/attacked/KGW.jsonl     (lexical diversity 20, 40 or 60)

Settings of the authors' example: order diversity 0, sampling with top_p=0.75, 3 sentences at a time,
the C4 prompt as context.
"""
import sys

import torch
from ext import REPOS, SEED, save, todo

sys.path.insert(0, str(REPOS / "ai-detection-paraphrases" / "dipper_paraphrases"))
from paraphrase_minimal import DipperParaphraser  # noqa: E402

name, lex = sys.argv[1], int(sys.argv[2])
attack = f"DIPPER-{lex}"
dipper = DipperParaphraser()
for row in todo(attack, name):
    torch.manual_seed(SEED + row["prompt_id"])
    text = dipper.paraphrase(row["watermarked"], lex_diversity=lex, order_diversity=0, prefix=row["prompt"],
                             do_sample=True, top_p=0.75, top_k=None, max_length=512)
    save(attack, name, row, text.strip(), lex_diversity=lex, order_diversity=0)
