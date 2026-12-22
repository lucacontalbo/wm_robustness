# Watermark edit robustness (part 2 of RESEARCH_OUTLINE.md)

    conda create -n wm python=3.11 -y && conda activate wm
    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
    ./setup.sh                        # login node, ~51 GB of models in .cache/
    mkdir -p logs
    sbatch --array=0-4,7-8 slurm/job.sbatch
    sbatch --array=5-6 --cpus-per-task=32 slurm/job.sbatch    # EXPEdit, ITSEdit

Steps, run per watermarker (`python <script> KGW`), all resumable except `run_metrics.py`:

| Script | Output in `out/` |
|---|---|
| `run_generate.py` | `watermarked/` : texts and per-token evidence |
| `run_calibrate.py` | `thresholds/` : threshold at 1% FPR on human text |
| `run_attack.py` | `attacked/` : 31 conditions per text |
| `run_detect.py` | `detected/` : scores and decisions before and after |
| `run_metrics.py` | `results/` (all metadata, JSONL) and `summary/` (one CSV row per condition) |

Retrievers (the same attack with the tokens ranked without the watermark, `retrievers.py`): `python run_attack.py KGW pll`,
then `run_detect.py` and `run_metrics.py` with the same two arguments; outputs in `out/retrievers/pll/`. On SLURM:
`sbatch --array=0,4,8 --job-name=pll slurm/job.sbatch pll`. Retrievers: random, self-information, pll,
entropy-roberta, entropy-llama, pos (`IMPLEMENTATION.md`). Informed retrievers, which learn the watermark from its
outputs (`informed/`): scts, mip, ws, conditional-frequency, b4. Their scores come first, e.g.
`sbatch --array=0 slurm/external.sbatch scores mip`, then `slurm/job.sbatch mip` as above (`TODO.md`).

Token choosers (substitution only, after any retriever or `evidence`; `choosers.py`, `informed/*_chooser.py`):
`python run_attack.py KGW pll+synonym`, then `run_detect.py` and `run_metrics.py` with the same argument, or
`sbatch --array=0 slurm/job.sbatch pll+synonym`; outputs in `out/choosers/synonym/pll/`. Choosers: random, synonym,
typo, mip-greedy, mip-gumbel, scts, b4, ws (`IMPLEMENTATION.md`, `TODO.md`); LLaDA's results are those of `pll`.

External attacks (published attacks run on the same texts, without budgets): `EXTERNAL.md`, code in `external/`,
setup `external/setup.sh`, jobs `slurm/external.sbatch`.

`watermarks.py` wraps MarkLLM, `attack.py` is the attack, `common.py` holds the settings.
Tests: `python -m pytest tests`.
