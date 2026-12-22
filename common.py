"""Settings and small helpers shared by all steps."""
import json
import math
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

# Number of previous tokens a token's watermark depends on. Semantic methods (SIR, SEMSTAMP)
# are 0 by choice: we always take the most watermarked tokens, even if already affected.
CONTEXT = {"KGW": 1, "DIP": 5, "Unbiased": 5, "SynthID": 4,
           "Unigram": 0, "EXPEdit": 0, "ITSEdit": 0, "SIR": 0, "SEMSTAMP": 0}

# Retrievers rank the tokens to edit; outputs in out/retrievers/<name>/. The blind ones (retrievers.py) know nothing of
# the watermark; the informed ones (informed/) learn it from its outputs, and write their scores first
INFORMED = ["scts", "mip", "ws", "conditional-frequency", "b4"]
RETRIEVERS = ["random", "self-information", "pll", "entropy-roberta", "entropy-llama", "pos"] + INFORMED
# Token choosers compared with LLaDA (TOKEN_CHOOSER), substitution only, after any retriever: run_attack.py KGW
# <retriever>+<chooser>; outputs in out/choosers/<chooser>/<retriever>/. The first three are in choosers.py; the
# others' substitutes are computed first, once per watermarker (informed/*_chooser.py), in <chooser>/substitutes/
CHOOSERS = ["random", "synonym", "typo", "mip-greedy", "mip-gumbel", "scts", "b4", "ws"]
SELF_INFORMATION_MODEL = ATTACKER            # SIRA / BIRA: a causal LM of the attacker; also entropy-llama's
PLL_MODEL = "FacebookAI/roberta-large"       # TSAPA's MLM (their Fig. 5); also entropy-roberta's

N_HUMAN = 1000        # human texts used to calibrate the thresholds
N_WATERMARKED = 500   # watermarked texts to attack, per watermarker
LENGTH = 200          # text length in generator tokens
SEED = 0


def attack_dir(attack=None):
    """Output folder of an attack: ours with the watermark evidence (None), a retriever, <retriever>+<chooser>, or an
    external attack."""
    if attack is None:
        return OUT
    if "+" in attack:
        retriever, chooser = attack.split("+")
        assert retriever in RETRIEVERS + ["evidence"] and chooser in CHOOSERS, attack
        return OUT / "choosers" / chooser / retriever
    return OUT / "retrievers" / attack if attack in RETRIEVERS else EXTERNAL / attack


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


def spread(spans, values, offsets):
    """Score of each generator token (offsets: its (start, end) characters): the highest value among the spans
    (another tokenizer's tokens or words, with their values) that overlap it, -inf if none."""
    return [max((v for (s, e), v in zip(spans, values) if s < end and start < e), default=-math.inf)
            for start, end in offsets]
