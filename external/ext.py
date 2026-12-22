"""Helpers shared by the external attacks. Standard library only: each attack runs in its own environment.

Every attack reads our watermarked texts (out/watermarked/<NAME>.jsonl) and writes
out/external/<ATTACK>/attacked/<NAME>.jsonl, which run_detect.py and run_metrics.py then score.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import ATTACKER, EXTERNAL, N_WATERMARKED, OUT, SEED, append_jsonl, read_jsonl  # noqa: E402

REPOS = ROOT / "external" / "repos"
KEEP = ["watermarker", "prompt_id", "seed", "prompt", "human", "watermarked"]


def test_rows(name):
    return read_jsonl(OUT / "watermarked" / f"{name}.jsonl")[:N_WATERMARKED]


def train_rows(name, n):
    """The first n watermarked training texts (run_generate_train.py); their prompts are not test prompts.
    SEMSTAMP: at most 10,000, its generation being too slow for more (EXTERNAL.md 53)."""
    n = min(n, 10_000) if name == "SEMSTAMP" else n
    rows = read_jsonl(OUT / "train" / f"{name}.jsonl")
    if len(rows) < n:
        sys.exit(f"{name}: {len(rows)} training texts, {n} needed: run run_generate_train.py {name} {n}")
    return rows[:n]


def attacked_path(attack, name):
    return EXTERNAL / attack / "attacked" / f"{name}.jsonl"


def todo(attack, name):
    """Test texts not attacked yet, so that a stopped run can resume."""
    done = {r["prompt_id"] for r in read_jsonl(attacked_path(attack, name))}
    return [r for r in test_rows(name) if r["prompt_id"] not in done]


def save(attack, name, row, attacked, **info):
    """Attack-specific fields (info) are kept, but may not overwrite the standard ones."""
    clash = set(info) & set(KEEP + ["setting", "budget", "attacked", "n_tokens", "k", "edit_distance"])
    assert not clash, f"attack-specific fields would overwrite standard ones: {clash}"
    append_jsonl(attacked_path(attack, name),
                 {**{k: row[k] for k in KEEP}, "setting": attack, "budget": None, "attacked": attacked, **info})


def work_dir(attack, name=""):
    """Folder for an attack's intermediate files (inputs in its own format, trained models, ...)."""
    path = EXTERNAL / attack / "work" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_path(model_id):
    """Local folder of a downloaded Hugging Face model, for code that wants a path instead of an id."""
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, local_files_only=True)


def run(cmd, cwd, **env):
    """Run one of the attack's own scripts, unchanged, from its repository."""
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **env}, check=True)
