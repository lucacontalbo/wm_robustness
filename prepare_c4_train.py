"""Prompts for training the external attacks: C4 realnewslike documents not used in the tests.

python prepare_c4_train.py 40000      (once, on a login node: it streams C4 from the internet)

Each row has a prompt (the first PROMPT_TOKENS generator tokens of a document) and its human
continuation (the next LENGTH tokens). Documents that start like a test prompt are skipped.
"""
import sys

from datasets import load_dataset
from transformers import AutoTokenizer

from common import C4_TRAIN, GENERATOR, LENGTH, MARKLLM, append_jsonl, read_jsonl

PROMPT_TOKENS = 30   # MarkLLM's test prompts are 22 words on average, about 30 tokens

n = int(sys.argv[1])
tokenizer = AutoTokenizer.from_pretrained(GENERATOR)
start = lambda text: " ".join(text.split())[:80]
test_starts = {start(r["prompt"]) for r in read_jsonl(MARKLLM / "dataset/c4/processed_c4.json")}

C4_TRAIN.unlink(missing_ok=True)
count = 0
for document in load_dataset("allenai/c4", "realnewslike", split="train", streaming=True):
    if start(document["text"]) in test_starts:
        continue
    ids = tokenizer(document["text"], add_special_tokens=False)["input_ids"]
    if len(ids) < PROMPT_TOKENS + LENGTH:
        continue
    append_jsonl(C4_TRAIN, {"prompt_id": count, "prompt": tokenizer.decode(ids[:PROMPT_TOKENS]),
                            "human": tokenizer.decode(ids[PROMPT_TOKENS:PROMPT_TOKENS + LENGTH])})
    count += 1
    if count == n:
        break
print(f"wrote {count} prompts to {C4_TRAIN}")
