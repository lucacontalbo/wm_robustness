# TODO

## Leonardo (login node, with nothing running)
1. `./setup.sh`: downloads RoBERTa-large, Llama-3.1-8B-Instruct, and the NLTK taggers and stop words.
2. `./slurm/submit_all.sh` (dry run), then `./slurm/submit_all.sh --submit`. This resumes SCTS-SIR and any other
   unfinished step. If a job times out, run the dry run and `--submit` again until everything is finished.
3. Blind retrievers on all nine: **run locally instead** (EXTERNAL.md 57, section "Local GPU" below); do not submit
   them here too. The Leonardo commands, if ever needed:
   ```
   for R in random self-information pll entropy-roberta entropy-llama pos; do
     sbatch --array=0-4,7-8 --job-name=$R slurm/job.sbatch $R
     sbatch --array=5-6 --cpus-per-task=32 --job-name=$R slurm/job.sbatch $R   # EXPEdit, ITSEdit
   done
   ```
   If a job times out, resubmit only that one, e.g. `sbatch --array=7 --job-name=pll slurm/job.sbatch pll`.

## WS in the (B0, D0) setting, on KGW, SynthID and SIR (not in `submit_all.sh`)
Outputs go to `out/external/WS-B0/`; WS (B1, D0) in `out/external/WS/` is not touched.
- Needs at least 30,000 training texts: check `wc -l out/train/{KGW,SynthID,SIR}.jsonl`. SIR may still be
  generating them in its train-texts job.
- Llama is already downloaded; nothing to set up.
```
for i in 0 4 8; do     # base responses by Llama (wm env, about 30,000 texts), then the attack (ws env), detect, metrics
  id=$(sbatch --parsable --array=$i --job-name=WS-B0-base slurm/external.sbatch WS-B0 base)
  sbatch --array=$i --job-name=WS-B0 --dependency=afterok:$id slurm/external.sbatch WS-B0
done
```
After a timeout, resubmit the same stage for that index only; both stages resume. The base stage takes an unknown
time, never run with Llama.

## Informed retrievers on all nine (scts, mip, ws, conditional-frequency, b4; not in `submit_all.sh`)
Indices: 0 KGW, 1 Unigram, 2 Unbiased, 3 DIP, 4 SynthID, 5 EXPEdit, 6 ITSEdit, 7 SEMSTAMP, 8 SIR. Every step resumes:
after a timeout, resubmit the same command for that index only.

0. Once, on the login node:
   ```
   conda activate wm && pip install pyomo==6.8.0 highspy                              # MIP's solver (EXTERNAL.md 54)
   git clone -q https://github.com/plll4zzx/mip_watermark_stealing external/repos/mip_watermark_stealing
   git -C external/repos/mip_watermark_stealing checkout -q 1f43c9f8496eebde20eef0e1c7c327aa04e81958
   ```
1. Training texts (KGW, SynthID: done; SIR: its chain continues):
   ```
   sbatch --array=1-3 --job-name=train-texts slurm/external.sbatch train-texts 100000   # batched
   sbatch --array=5,6 --job-name=train-texts slurm/external.sbatch train-texts 100000   # one text at a time
   sbatch --array=7   --job-name=train-texts slurm/external.sbatch train-texts 10000    # SEMSTAMP (EXTERNAL.md 53)
   ```
2. What the scores need, per watermarker:
   - `scts`: nothing, so it can start now. It is slow: attack whenever enough texts are scored (e.g. 50), and again later.
   - `mip`: 5,000 training texts.
   - `ws` (also writes `conditional-frequency`): WS-B0's base texts, which need 30,000 training texts (SEMSTAMP 10,000):
     `sbatch --array=<i> slurm/external.sbatch WS-B0 base`.
   - `b4`: B4's proxy, which needs 100,000 training texts (SEMSTAMP 10,000):
     `sbatch --array=<i> slurm/external.sbatch B4 train` (KGW, SynthID: done).
3. Scores, then the attack (attack, detect, metrics; `--cpus-per-task=32` for 5 and 6, as for the other retrievers):
   ```
   sbatch --array=<i> --job-name=scores-mip slurm/external.sbatch scores mip       # or scts, ws, b4
   sbatch --array=<i> --job-name=mip slurm/job.sbatch mip                          # or scts, ws, conditional-frequency, b4
   ```
   The attack covers only the texts scored so far; rerun it after more SCTS scores, and it adds the new ones.
   `ws` on Unbiased and DIP (h = 5) needs ~130 GB of RAM, more than the default 120 GB:
   `sbatch --array=2,3 --mem=200G --job-name=scores-ws slurm/external.sbatch scores ws`.

Expected over 24 h, never timed (resubmit until done):
- Training texts: EXPEdit and ITSEdit (100,000 generated one at a time: likely several days each), SEMSTAMP (10,000
  with sentence rejection: likely days), SIR (as before). Unigram, Unbiased and DIP are batched like KGW: about
  KGW's time.
- SCTS scores: about 200 queries of 150 tokens per text, 500 texts. Under 24 h is plausible only for the batched,
  fast watermarkers (KGW, Unigram, Unbiased, DIP, SynthID); SIR, EXPEdit, ITSEdit and SEMSTAMP take longer (SEMSTAMP
  by far).
- Under 24 h: B4 training (about 9 h), WS-B0's base texts (Llama, batches of 32), MIP (2 h of solver at most, plus
  5,000 OPT texts), WS scores, and each attack job, like the other retrievers.

## Token choosers (one retriever `<r>`, substitution only; not in `submit_all.sh`)
0. Once, on the login node (WordNet, GloVe vectors):
   ```
   (umask 077 && python -m nltk.downloader -d "$PWD/nltk_data" wordnet)
   curl -fL -o external/repos/glove-twitter-25.gz https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-twitter-25/glove-twitter-25.gz
   ```
1. Substitutes, once per watermarker, whatever the retriever (random, synonym, typo: none needed):
   `sbatch --array=<i> --job-name=subst-mip slurm/external.sbatch substitutes mip`      # or scts, b4, ws
   after: `mip`: scores mip; `scts`: scores scts; `b4`: B4 train; `ws`: WS-B0 base (2, 3: `--mem=200G`; not while
   `scores ws` runs for the same index: they share a folder).
2. `sbatch --array=<i> --job-name=<r>+<c> slurm/job.sbatch <r>+<c>`, c = random, synonym, typo, mip-greedy, mip-gumbel,
   scts, b4, ws (5, 6: `--cpus-per-task=32`). Informed `<r>`: its scores first. LLaDA: `slurm/job.sbatch <r>`.

## How `submit_all.sh` decides what to submit
- It never reruns finished work. It checks output files, not jobs: an attack is finished when
  `summary/<watermarker>.csv` exists. Training texts, models and watermarked texts are checked by line counts or
  model files.
- It does not check the queue. Running it while its jobs are pending or running submits them twice, so check
  `squeue --me` first.
- An attack that finished on bad output is redone only if you delete its summary CSV.

## Local GPU: blind retrievers on all nine (EXTERNAL.md 57)
1. Setup, once (project folder with the current code; README's `wm` env; `huggingface-cli login` for Llama, Mistral):
   `conda create -n wm python=3.11 -y && conda activate wm && pip install -r requirements.txt && ./setup.sh`
2. From Leonardo, through its datamover (no shell; only absolute paths, `$WORK` etc. undefined; 2FA SSH certificate,
   as for login, e.g. `step ssh login '<email>' --provisioner cineca-hpc`):
   `LEO=<user>@data.leonardo.cineca.it:<absolute project path>`
   `mkdir -p out logs && rsync -PravzHS "$LEO"/out/{watermarked,thresholds,detected} out/`
3. Run (in tmux; one job at a time; each resumes if rerun):
   ```
   for R in random self-information pll entropy-roberta entropy-llama pos; do for i in 0 1 2 3 4 5 6 7 8; do
     SLURM_SUBMIT_DIR=$PWD SLURM_ARRAY_TASK_ID=$i bash slurm/job.sbatch $R > logs/${R}_$i.out 2>&1
   done; done
   ```
4. Back to Leonardo: `rsync -PravzHS out/retrievers/ "$LEO"/out/retrievers/`
