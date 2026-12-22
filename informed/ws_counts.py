"""WS's attacker in the setting of informed/ws_retriever.py (see there), also used by informed/ws_chooser.py."""
import sys

from ext import train_rows
from common import CONTEXT, EXTERNAL, attack_dir, read_jsonl
from ws import learn
from ws_base import N_QUERIES


def load(name):
    """Their attacker with its counts (learned once, then read from its cache) and their SpoofedProcessor."""
    base_path = EXTERNAL / "WS-B0" / "work" / name / "unwatermarked.jsonl"
    rows = train_rows(name, N_QUERIES)
    base = {r["prompt_id"]: r["text"] for r in read_jsonl(base_path)}
    if any(r["prompt_id"] not in base for r in rows):
        sys.exit(f"{base_path}: incomplete, run first (wm environment): python external/ws_base.py {name}")
    work = attack_dir("ws") / "work" / name
    work.mkdir(parents=True, exist_ok=True)
    attacker = learn(work, "selfhash", rows, base, paraphraser=False, h=CONTEXT[name])
    from src.attackers.processors import SpoofedProcessor
    return attacker, SpoofedProcessor(
        counts_base=attacker.counts_base, counts_wm=attacker.counts_wm, counts_wm_ft=None,
        prevctx_width=attacker.prevctx_width, vocab_size=len(attacker.vocab), cfg=attacker.cfg.generation,
        model_cfg=attacker.cfg.model, tokenizer=attacker.model.tokenizer)
