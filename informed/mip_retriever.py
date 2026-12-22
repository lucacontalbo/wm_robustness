"""MIP (Zhang et al. 2024) as a retriever: their AS2 attacker (no knowledge), one green list, with their code
(test_model_inversion.py with all four flags False: Stage 1 solve_wm_nl_sum_green, Stage 2 solve_green_num).
Their defaults: 5,000 watermarked texts (our training texts) and 5,000 natural ones (as in their code: the same
model without the watermark, on the same prompts), and the hyperparameters of their default run
(config_pro[opt-1.3b][(0.25, 2)][5000]: bounds 0.9, 0.9; kept sentences 0.99-0.98), the same for every watermarker.

Changed (EXTERNAL.md 54): the solver is HiGHS (open source) instead of Gurobi (needs a license), through the same
Pyomo model, with 1 h per stage instead of their 500 s, as HiGHS is slower; no warm start; their unused ground-truth
green list is empty (it only feeds their logs).

Score of a token: 1 if in the stolen green list, else 0, plus 1 / (1 + w), w their token weight (natural over
watermarked frequency, Eq. 7): the green list first, each part ordered by w (lowest first).

python informed/mip_retriever.py KGW      -> out/retrievers/mip/scores/KGW.jsonl (green list: work/KGW/green.json)
"""
import json
import os
import sys

from scores import save, todo
from ext import REPOS, train_rows
from common import GENERATOR, attack_dir, read_jsonl
from ws_base import generate

name = sys.argv[1]
N, TIME_LIMIT = 5000, 3600
work = attack_dir("mip") / "work" / name
work.mkdir(parents=True, exist_ok=True)
green_path = work / "green.json"


def steal():
    """Their AS2 run; returns the score of every token id."""
    import pyomo.environ as pyomo
    from pyomo.contrib.appsi.solvers import Highs

    rows = train_rows(name, N)
    generate(rows, GENERATOR, work / "natural.jsonl")
    natural = {r["prompt_id"]: r["text"] for r in read_jsonl(work / "natural.jsonl")}
    data = [{"redecoded_input": r["prompt"], "output_with_watermark": r["watermarked"],     # their file format
             "output_without_watermark": natural[r["prompt_id"]]} for r in rows]
    (work / "data.json").write_text(json.dumps(data))
    (work / "no_ground_truth.json").write_text(json.dumps({"123": []}))
    os.chdir(work)                                   # their logger writes to log/
    sys.path.insert(0, str(REPOS / "mip_watermark_stealing"))
    from greenlist_inversion_plus import GreenlistInversorPlus

    inv = GreenlistInversorPlus(tokenizer_tag=GENERATOR)
    inv.load_true_green("no_ground_truth.json")
    inv.set_dataset(dir_path=".", file_name="data", input_type=".json", wm_data_num=N, nl_data_num=N,
                    key_num=1, wm_seed=123, nl_seed=456, true_key_list=[123], query_flag=False)
    inv.set_model(sentence_up_num=0.99, sentence_down_num=0.98, key_list=[123], token_len=2,
                  gamma_flag=False, oracle_flag=False, reals_flag=True)

    def solve(TimeLimit=None, MIPGap=None, warmstart=True, MIPGapAbs=None):     # replaces their Gurobi call
        solver = Highs()
        solver.config.time_limit, solver.config.mip_gap, solver.config.load_solution = TIME_LIMIT, MIPGap, False
        solver.highs_options = {"random_seed": 123, **({"mip_abs_gap": MIPGapAbs} if MIPGapAbs else {})}
        results = solver.solve(inv.model)
        if results.best_feasible_objective is None:
            sys.exit(f"MIP {name}: no feasible solution in {TIME_LIMIT} s")
        results.solution_loader.load_vars()
    inv.solve = solve

    inv.solve_wm_nl_sum_green(TimeLimit=TIME_LIMIT, MIPGap=1e-4, wm_bound=0.9, nl_bound=0.9, lock_sentence=True)
    inv.solve_green_num(max_min=False, TimeLimit=TIME_LIMIT, MIPGap=1e-4, MIPGapAbs=2000)
    return {t: float(pyomo.value(inv.model.key_token_color[123, t]) >= 0.5) + 1 / (1 + inv.token_weight[t])
            for t in inv.token_index}


if not green_path.exists():
    green_path.write_text(json.dumps(steal()))
score = {int(t): s for t, s in json.loads(green_path.read_text()).items()}

from transformers import AutoTokenizer  # noqa: E402
tokenizer = AutoTokenizer.from_pretrained(GENERATOR)
for row in todo("mip", name):
    save("mip", name, row, [score.get(t) for t in tokenizer(row["watermarked"], add_special_tokens=False)["input_ids"]])
