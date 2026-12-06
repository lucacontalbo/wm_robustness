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

External attacks (published attacks run on the same texts, without budgets): `EXTERNAL.md`, code in `external/`,
setup `external/setup.sh`, jobs `slurm/external.sbatch`.

`watermarks.py` wraps MarkLLM, `attack.py` is the attack, `common.py` holds the settings.
Tests: `python -m pytest tests`.
