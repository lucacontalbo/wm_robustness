"""Shared by the informed retrievers: their scores, one per generator (OPT) token of each test text, or None for a
token they cannot score (edited last). out/retrievers/<method>/scores/<NAME>.jsonl, read by run_attack.py."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "external"))   # ext.py, and the attacks reused
from ext import test_rows  # noqa: E402
from common import OUT, append_jsonl, attack_dir, read_jsonl  # noqa: E402


def todo(method, name):
    """Test texts not scored yet, so that a stopped run can resume."""
    done = {r["prompt_id"] for r in read_jsonl(attack_dir(method) / "scores" / f"{name}.jsonl")}
    return [r for r in test_rows(name) if r["prompt_id"] not in done]


def save(method, name, row, scores):
    scores = [None if s is None or s == -math.inf else float(s) for s in scores]
    append_jsonl(attack_dir(method) / "scores" / f"{name}.jsonl", {"prompt_id": row["prompt_id"], "scores": scores})


def todo_substitutes(chooser, name):
    """The same for the informed token choosers: out/choosers/<chooser>/substitutes/<NAME>.jsonl (choosers.py)."""
    done = {r["prompt_id"] for r in read_jsonl(OUT / "choosers" / chooser / "substitutes" / f"{name}.jsonl")}
    return [r for r in test_rows(name) if r["prompt_id"] not in done]


def save_substitutes(chooser, name, row, new):
    """new: for each generator token of the text, the ids that replace it, or None if it stays."""
    append_jsonl(OUT / "choosers" / chooser / "substitutes" / f"{name}.jsonl", {
        "prompt_id": row["prompt_id"], "substitutes": [ids and [p, p + 1, ids] for p, ids in enumerate(new)]})
