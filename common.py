"""Settings and small helpers shared by all steps."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKLLM = ROOT / "MarkLLM"
OUT = ROOT / "out"
EXTERNAL = OUT / "external"                 # one folder per external attack, same layout as OUT
C4_TRAIN = ROOT / "data" / "c4_train.jsonl"  # prompts for training attacks, disjoint from the test prompts

WATERMARKS = ["KGW", "Unigram", "Unbiased", "DIP", "SynthID", "EXPEdit", "ITSEdit", "SEMSTAMP", "SIR"]
SETTINGS = ["substitution", "deletion", "insertion", "mixed"]
BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]   # fraction of the original tokens

GENERATOR = "facebook/opt-1.3b"
TOKEN_CHOOSER = "GSAI-ML/LLaDA-8B-Instruct"
SIMILARITY_MODEL = "sentence-transformers/all-mpnet-base-v2"
PERPLEXITY_MODEL = "mistralai/Mistral-7B-v0.1"
ATTACKER = "meta-llama/Llama-3.1-8B-Instruct"   # the LLM of every external attack (ours uses TOKEN_CHOOSER)

N_HUMAN = 1000        # human texts used to calibrate the thresholds
N_WATERMARKED = 500   # watermarked texts to attack, per watermarker
LENGTH = 200          # text length in generator tokens
SEED = 0


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def append_jsonl(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_prompts(tokenizer):
    """First N_HUMAN C4 prompts whose human continuation has at least LENGTH tokens, cut to LENGTH."""
    prompts = []
    for i, row in enumerate(read_jsonl(MARKLLM / "dataset/c4/processed_c4.json")):
        ids = tokenizer(row["natural_text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= LENGTH:
            prompts.append({"prompt_id": i, "prompt": row["prompt"],
                            "human": tokenizer.decode(ids[:LENGTH])})
        if len(prompts) == N_HUMAN:
            break
    return prompts
