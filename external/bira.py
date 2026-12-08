"""BIRA (Bias-Inversion Rewriting Attack), with the authors' BIRAAttack class. Run with the `bira` environment.

python external/bira.py KGW       -> out/external/BIRA/attacked/KGW.jsonl

Settings of their scripts/run_attack.sh for the local backend: Llama-3.1-8B-Instruct (their own choice, and
our ATTACKER), beta=-4.0, percentile 50, sampling, learning_rate 0.125, at most 20 iterations, 1500 new tokens.
"""
import os
import sys
from types import SimpleNamespace

import torch
from ext import ATTACKER, REPOS, ROOT, SEED, model_path, save, todo, work_dir

os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / ".cache" / "tiktoken")   # their oracle.py loads GPT-4's tokenizer at import

name = sys.argv[1]
repo = REPOS / "Bias-Inversion-Rewriting-Attack"
os.chdir(repo)                 # their code imports and reads files relative to the repository
sys.path.insert(0, str(repo))
from attack_utils.attacks import ATTACK_REGISTRY  # noqa: E402

# their config names the model 'meta-llama/Meta-Llama-3.1-8B-Instruct'; use our download's local folder: with an id,
# transformers 4.57.3 looks the model up online when loading the tokenizer, and the nodes are offline (EXTERNAL.md 41).
# The folder path still contains "Llama-3.1" and "Instruct", which their code checks
config = work_dir("BIRA") / "llama3.1-8b.yaml"
config.write_text((repo / "model_config" / "llama3.1-8b.yaml").read_text()
                  .replace("meta-llama/Meta-Llama-3.1-8B-Instruct", model_path(ATTACKER)))

args = SimpleNamespace(attack_algorithms="BIRA", backend="hf", model_cfg_path=str(config), use_sampling=True,
                       beta=-4.0, percentile=50, learning_rate=0.125, max_iter=20, max_new_tokens=1500,
                       threshold=30, model_name=None, api_model_name=None)
attack = ATTACK_REGISTRY["BIRA"](args)
attack.load_models()
for row in todo("BIRA", name):
    torch.manual_seed(SEED + row["prompt_id"])
    text, meta = attack.rewrite(row["watermarked"])
    save("BIRA", name, row, text, **meta)
