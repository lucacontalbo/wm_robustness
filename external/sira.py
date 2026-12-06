"""SIRA (Cheng et al., 2025), with the authors' scripts unchanged. Run with the `sira` environment.

python external/sira.py KGW       -> out/external/SIRA/attacked/KGW.jsonl

Their two scripts: pre_attack.py (paraphrase into a reference text, then blank the tokens with high
self-information, default threshold 30) and attack.py (the LLM fills the blanks using the reference).
Greedy decoding and 256 new tokens, as in their code; the LLM is ATTACKER instead of their Llama-3.2-3B.
"""
import json
import sys

from ext import ATTACKER, REPOS, model_path, run, save, test_rows, todo, work_dir

name = sys.argv[1]
repo = REPOS / "Self-information-Rewrite-Attack"
work = work_dir("SIRA", name)
rows = test_rows(name)
if not todo("SIRA", name):
    print(f"SIRA {name}: already done")
    sys.exit(0)

# their input format; unwatermarked_text is only carried along
with open(work / f"{name}_response.json", "w") as f:
    for row in rows:
        f.write(json.dumps({"prompt": row["prompt"], "watermarked_text": row["watermarked"],
                            "unwatermarked_text": row["human"]}) + "\n")

llm = model_path(ATTACKER)
run([sys.executable, "scripts/pre_attack.py", "--input_dir", work, "--result_dir", work, "--model_path", llm,
     "--threshold", 30, "--algorithms", name], cwd=repo, PYTHONPATH=repo)
run([sys.executable, "scripts/attack.py", "--input_dir", work, "--output_dir", work, "--model_path", llm,
     "--algorithms", name], cwd=repo, PYTHONPATH=repo)

with open(work / f"{name}_attack.json") as f:
    outputs = [json.loads(line) for line in f]
assert len(outputs) == len(rows), "attack.py did not finish: run again"
for row, out in zip(rows, outputs):
    assert out["watermarked_text"] == row["watermarked"]
    save("SIRA", name, row, out["attack_text"], ref_text=out["ref_text"], blank_text=out["blank_text"])
