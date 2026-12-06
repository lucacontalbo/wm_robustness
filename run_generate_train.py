"""Watermarked texts to train the external attacks on. They are never attacked or tested.

python run_generate_train.py KGW 30000      -> out/train/KGW.jsonl (resumable)

Prompts come from prepare_c4_train.py, so they differ from the test prompts. Same generation and
length filter as run_generate.py; the logits-processor watermarks are generated in batches (B4 needs 100,000 texts);
SEMSTAMP, which rejects whole sentences, one text at a time.
"""
import sys

from tqdm import tqdm

from common import C4_TRAIN, LENGTH, OUT, SEED, append_jsonl, read_jsonl
from watermarks import Watermark

BATCHED = {"KGW", "Unigram", "Unbiased", "DIP", "SynthID", "SIR"}
BATCH_SIZE = 32

name, n = sys.argv[1], int(sys.argv[2])
path = OUT / "train" / f"{name}.jsonl"
wm = Watermark(name)
done = {r["prompt_id"] for r in read_jsonl(path)}
rows = [r for r in read_jsonl(C4_TRAIN) if r["prompt_id"] not in done]
step = BATCH_SIZE if name in BATCHED else 1

with tqdm(total=n, initial=len(done)) as bar:
    for i in range(0, len(rows), step):
        if len(done) >= n:
            break
        batch = rows[i:i + step]
        seed = SEED + batch[0]["prompt_id"]
        if name in BATCHED:
            texts = wm.generate_batch([r["prompt"] for r in batch], seed)
        else:
            texts = [wm.generate(batch[0]["prompt"], seed)]
        for row, text in zip(batch, texts):
            text = wm.tokenizer.decode(wm.ids(text)[:LENGTH])
            if len(wm.ids(text)) < 0.9 * LENGTH or len(done) >= n:
                continue
            append_jsonl(path, {**row, "watermarker": name, "seed": seed, "watermarked": text})
            done.add(row["prompt_id"])
            bar.update()

print(f"{name}: {len(done)} training texts in {path}")
if len(done) < n:
    sys.exit(f"only {len(done)} of {n}: prepare more prompts with prepare_c4_train.py")
