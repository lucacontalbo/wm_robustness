"""Step 1. Generate the watermarked texts.  python run_generate.py KGW"""
import sys

from tqdm import tqdm

from common import LENGTH, N_WATERMARKED, OUT, SEED, append_jsonl, load_prompts, read_jsonl
from watermarks import Watermark

name = sys.argv[1]
path = OUT / "watermarked" / f"{name}.jsonl"
wm = Watermark(name)
done = {r["prompt_id"] for r in read_jsonl(path)}
skipped = 0

for row in tqdm(load_prompts(wm.tokenizer)):
    if len(done) == N_WATERMARKED:
        break
    if row["prompt_id"] in done:
        continue
    seed = SEED + row["prompt_id"]
    text = wm.generate(row["prompt"], seed)
    text = wm.tokenizer.decode(wm.ids(text)[:LENGTH])   # same length as the human texts
    n = len(wm.ids(text))
    if n < 0.9 * LENGTH:                                # e.g. ITSEdit stops at the end-of-text token
        skipped += 1
        continue
    append_jsonl(path, {**row, "watermarker": name, "seed": seed, "watermarked": text,
                        "n_tokens": n, "evidence": wm.evidence(text)})
    done.add(row["prompt_id"])

print(f"{name}: {len(done)} texts, {skipped} skipped because too short")
