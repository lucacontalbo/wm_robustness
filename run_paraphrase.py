"""Baseline: an LLM paraphrases each watermarked text, asked in the prompt to change a share of its tokens (the
budget, as a token-level Levenshtein distance). Detection and metrics are the usual run_detect.py and
run_metrics.py, on the folder printed at the end (out/external/paraphrase/<llm>/<budget>/, an "external attack" for
them, whose budget column is the requested one and realized_budget the one obtained).

python run_paraphrase.py KGW 0.3 meta-llama/Llama-3.1-8B-Instruct

Resumable: the texts already in the output file are skipped, nothing is overwritten.
"""
import argparse
from pathlib import Path

from tqdm import tqdm

from attack import edit_distance
from common import OUT, append_jsonl, attack_dir, read_jsonl
from rewriter import Rewriter
from watermarks import load_tokenizer

PROMPT = """Paraphrase the text below, changing about {percent}% of its tokens: the token-level Levenshtein \
distance (insertions, deletions and substitutions of tokens) between your paraphrase and the original text must be \
about {percent}% of the number of tokens of the original text. Keep its meaning. Answer with the paraphrase only, \
without any comment.

Text:
{text}"""

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("budget")                    # as written here, also in the folder name
parser.add_argument("llm")                       # an instruction-tuned model: Hugging Face name or local path
args = parser.parse_args()
budget = float(args.budget)
attack = f"paraphrase/{Path(args.llm).name}/{args.budget}"
path = attack_dir(attack) / "attacked" / f"{args.name}.jsonl"

tokenizer = load_tokenizer()
ids = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
paraphrase = Rewriter(args.llm)
done = {r["prompt_id"] for r in read_jsonl(path)}
for row in tqdm(read_jsonl(OUT / "watermarked" / f"{args.name}.jsonl")):
    if row["prompt_id"] in done:
        continue
    text = paraphrase(PROMPT.format(percent=round(100 * budget), text=row["watermarked"]), row["watermarked"])
    old, new = ids(row["watermarked"]), ids(text)
    append_jsonl(path, {
        "watermarker": args.name, "prompt_id": row["prompt_id"], "seed": row["seed"], "setting": "paraphrase",
        "budget": budget, "rewriter": args.llm, "prompt": row["prompt"], "human": row["human"],
        "watermarked": row["watermarked"], "attacked": text,
        "n_tokens": len(old), "n_tokens_attacked": len(new), "edit_distance": edit_distance(old, new)})
print(attack)
