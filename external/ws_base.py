"""Base (unwatermarked) responses for Watermark Stealing (paper Sec. 3): continuations of the prompts of its 30,000
watermarked training texts, generated without a watermark.

  B1 (EXTERNAL.md 44): by the server's model, OPT-1.3B. ws.py calls generate() itself, in the ws environment.
  B0 (EXTERNAL.md 52): by the attacker's own model (ATTACKER), as in the paper's main results. Run in the wm
      environment, before ws.py (the ws environment's transformers 4.36 cannot load Llama 3.1):
      python external/ws_base.py KGW      -> out/external/WS-B0/work/KGW/unwatermarked.jsonl
"""
import sys

from ext import train_rows, work_dir
from common import ATTACKER, GENERATOR, LENGTH, SEED, append_jsonl, read_jsonl

N_QUERIES = 30000
GEN_KWARGS = dict(max_new_tokens=200, min_length=230, do_sample=True, top_k=50, no_repeat_ngram_size=4)  # watermarks.py


def generate(rows, model_id, path):
    """Continuations of the rows' prompts by model_id, without a watermark, appended to path. Batches of 32 seeded as in
    run_generate_train.py, cut to LENGTH tokens of the model. Resumable."""
    done = {r["prompt_id"] for r in read_jsonl(path)}
    missing = [r for r in rows if r["prompt_id"] not in done]
    if not missing:
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token          # Llama has none
    dtype = torch.float32 if model_id == GENERATOR else torch.bfloat16      # OPT as before; an 8B model in half
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to("cuda").eval()
    for i in range(0, len(missing), 32):
        batch = missing[i:i + 32]
        torch.manual_seed(SEED + batch[0]["prompt_id"])
        inputs = tokenizer([r["prompt"] for r in batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, **GEN_KWARGS, pad_token_id=tokenizer.pad_token_id)
        for row, ids in zip(batch, out[:, inputs["input_ids"].shape[1]:]):
            text = tokenizer.decode(ids, skip_special_tokens=True)
            text = tokenizer.decode(tokenizer(text, add_special_tokens=False)["input_ids"][:LENGTH])
            append_jsonl(path, {"prompt_id": row["prompt_id"], "text": text})
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":      # B0
    name = sys.argv[1]
    generate(train_rows(name, N_QUERIES), ATTACKER, work_dir("WS-B0", name) / "unwatermarked.jsonl")
