# External attacks: what runs, and the choices made

Published attacks run on our watermarked texts, **without edit budgets**, using the authors' code wherever it
exists. Each wrapper in `external/` documents its own settings in its docstring; this file collects them.
How to set up and run: at the end.

## Common choices

| Topic | Choice |
|---|---|
| Input | Our 500 watermarked texts per watermarker (OPT-1.3B, 200 tokens): `out/watermarked/<NAME>.jsonl` |
| Output | `out/external/<ATTACK>/attacked/<NAME>.jsonl`, then `run_detect.py NAME ATTACK` and `run_metrics.py NAME ATTACK`: **same detector, threshold and metrics as our attack**, including the edit distance to our watermarked text |
| Budget | None: each attack runs in its default (unconstrained) mode |
| Parameters | Each repository's defaults (its scripts or README); every deviation is listed below |
| Attacker LLM | **Llama-3.1-8B-Instruct** (`ATTACKER` in `common.py`) wherever a method uses a general LLM, also where the paper used another one. Our own attack keeps LLaDA |
| Exceptions | B4 uses gemma-2-2b-it (its code's model, by decision). Models that *are* the method stay: DIPPER (DIPPER-x, WS), SCTS's distilroberta-base (the paper's), TSAPA's BERT scorers, RLCracker's P-SP/MiniLM rewards |
| Training texts | Attacks that learn from watermarked text get **our** watermark's output on C4 realnewslike documents that are not test prompts (`prepare_c4_train.py`, `run_generate_train.py`, same generation settings as the test texts) |
| Amounts | The defaults of each repository. WS: 30,000 (`nb_queries` in its scrubbing configs). RLCracker: 100 training + 20 validation (`train_100.json`, `validation_20.json` in its README). B4: **100,000**, by decision (the paper uses 200,000, Sec. 4.3.3, and reports 100,000 is also enough, Table 3). WS uses the first 30,000 of B4's texts. Adaptive generates its own: **30 prompts** × 32 surrogate keys, by decision a tenth of its default 296 (`--samples`; keys from `preprocess_dpo.py`) |
| Seeds | `SEED + prompt_id` per text where the code samples |
| Generation-time attacks | Not run, by decision (see Skipped) |

## Coverage

| Attack | Paper | Code | Watermarkers | Env | GPUs |
|---|---|---|---|---|---|
| DIPPER-20/40/60 | Krishna et al. 2023 | authors' `DipperParaphraser` | all 9 | wm | 1 |
| SCTS | Wu & Chandrasekaran 2024 | **re-implemented** (no code released) | KGW, Unigram | wm | 1 |
| SIRA | Cheng et al. 2025 | authors' scripts, unchanged | all 9 | sira | 1 |
| BIRA | Bias-Inversion Rewriting | authors' `BIRAAttack` | all 9 | bira | 1 |
| TSAPA | The Mark Fades | authors' `ga_brief_v2.py`, unchanged | all 9 | tsapa | 1 |
| RLCracker | RLCracker | authors' GRPO training (with LoRA) + generation | all 9 | rlcracker | 1 |
| Adaptive | Diaa et al. | authors' MarkLLM fork (data, DPO) | 8 (not SEMSTAMP) | adaptive | 2 data, 1 train and attack |
| B4 | Huang et al. 2025 | authors' `bi_contrastive_paraphrase`; proxy by Gu et al.'s distillation | KGW, Unigram | b4 | 1 |
| WS | Jovanović et al. 2024 | authors' attacker, scrubbing | KGW, Unigram | ws | 1 |

Attacks limited to some watermarkers only support those families in their code or method (green/red lists).

### Skipped
- **Revisiting the robustness of watermarking to paraphrasing attacks**: the green-list estimation code is not released.
- **Character-level perturbations**: skipped by decision.
- **Generation-time attacks: De-mark, Smoothing, Pang (detector-query and multiple-keys)**: skipped by decision. They
  do not edit our watermarked text but make the watermarked model write a new continuation of the same prompt, so
  edit distance, budget and similarity to our text would not mean the same as for the other attacks. Their
  wrappers (`external/demark.py`, `smoothing.py`, `pang.py`) and the per-attack notes below are kept, unused.
- **Adaptive on SEMSTAMP**: not in their MarkLLM fork.

## Per attack

**DIPPER** (`external/dipper.py`). Lexical diversity 20, 40, 60 (three attacks); order diversity 0; the C4 prompt as
context; 3 sentences at a time; sampling with top_p 0.75 (the authors' example). Model `kalpeshk2011/dipper-paraphraser-xxl`.

**SCTS** (`external/scts.py`). Re-implements the paper's Algorithms 1 and 2. Paper settings: distilroberta-base
gives k = 5 substitutes (original excluded); the self color test (SCT) is one greedy query of the watermarked model
asking for a random string of the two phrases, then a chi-square test with p < 0.01; one left-to-right scan; KGW
skips a position after a substitution, Unigram does not. Choices where the paper is silent, or where it used
instruction-tuned models and we have OPT-1.3B (a base model):
- the prompt is the paper's, ending with 10 phrases in seeded random order, so the base model has a pattern to continue; 150 new tokens; the watermark is on;
- tokens instead of words: distilroberta and OPT share GPT-2's BPE, so every candidate is one OPT token; counts are on token ids;
- the masked LM sees the text without the C4 prompt; KGW starts at the second token (the first one's context is in the prompt, and our detector does not score it);
- no budget: the paper's "unconstrained" setting (budget 1.0).

**SIRA** (`external/sira.py`). Their `pre_attack.py` (self-information threshold 30) and `attack.py`, unchanged;
greedy, 256 new tokens; LLM = ATTACKER instead of their Llama-3.2-3B.

**BIRA** (`external/bira.py`). Their `run_attack.sh` settings for the local backend: Llama-3.1-8B-Instruct (their
own default), beta −4.0, percentile 50, sampling, learning rate 0.125, at most 20 iterations, 1,500 new tokens.
Only change: the model id in their config (`Meta-Llama-3.1-8B-Instruct` → the id we download).

**TSAPA** (`external/tsapa.py`). Their `ga_brief_v2.py`, unchanged: article continuation, w1 = w2 = w3 = 2.0, seed
2025, population 40, 5 generations. Their default generator is an API model; here vLLM with ATTACKER (tensor
parallel 1), on 1 GPU: their script then puts its BERT scorers on the same GPU, and vLLM's memory share is set to
0.8 (their `VLLM_GPU_UTIL`, default 0.95) to leave room for them. Their script shuffles the texts with its seed: the wrapper reproduces the order to map
outputs back.

**RLCracker** (`external/rlcracker.py`, stages `train`, `attack`). One rephraser per watermarker, trained with their
`grpo_reph.py` and the command of their README (KL reward 0.9, semantic weight 15, perplexity weight 0.1,
temperature 0.7, completions of 10–600 tokens, 12 generations per prompt) on 100 training + 20 validation texts, as
in the paper. Policy = ATTACKER (their default is Qwen3-8B). **Changed, by decision, to run on 1 GPU instead of 4**
(full fine-tuning of an 8B model needs about 128 GB of training state):
- **LoRA instead of full fine-tuning**, with the LoRA settings already in their `config_grpo_demo_reph.yaml` (r 16,
  alpha 32, dropout 0.1, all attention and MLP projections; off there with `use_peft: false`). Their trainer then
  uses the model with the adapter switched off as the KL reference, so no second copy is loaded;
- **learning rate 1e-5** instead of their 5e-7, a full fine-tuning rate: LoRA usually needs a 10–100× higher rate,
  and their repository gives none for LoRA. This is my choice, not theirs;
- 12 completions per step × 4 accumulation steps = their 6 per GPU × 4 GPUs × 2 = 48 completions per update (their
  trainer needs the per-step batch to be a multiple of the 12 generations);
- vLLM (colocated, as in theirs) gets 40% of the GPU instead of 8% of each of 4 GPUs, since it holds a whole copy of
  the 8B model, which they split over 4 GPUs.

Attack: the adapter is merged into ATTACKER (vLLM loads full models only), then their `evaluation.py` generation
(system prompt, rephrase instruction 7, sampling at 0.7, 100–600 new tokens) through their own functions; their
evaluation script itself has hard-coded paths and detectors, so it is not called. The final trained model is used.

**Adaptive** (`external/adaptive.py`, stages `data`, `train`, `attack`). As in the paper the attacker does not know
the key: it watermarks its own texts (MarkMyWords training prompts, 30 per key instead of their 296, by decision) with **32 surrogate keys** (10, 20,
…, 320), paraphrases each 8 times, rates them, and trains with DPO (their `preprocess_dpo.py` and `dpo_train.py`
with `trainer_runner.sh` settings: LoRA r 32, alpha 16, lr 5e-4, 1 epoch). Changes:
- their `main()` changes the key only for KGW/Unigram; for the others it would train with the default key, which is
  also **our** key. The wrapper sets a surrogate key for every method (SynthID: 30 seeded keys; SIR, whose secret is
  its random token mapping: a seeded mapping per key);
- provider, paraphraser and judge are all ATTACKER; the judge is their local `LLMTextRater` (commented out in their
  code) instead of GPT-4o-mini; their paraphrasers were Qwen2.5-3B and Llama-3.2-3B;
- no wandb.

**B4** (`external/b4.py`, stages `train`, `attack`). Models: **gemma-2-2b-it** as paraphraser P_f, as the original
of the proxy P_w and as the student distilled into P_w, as in their `attack.sh` and released checkpoint (an exception
to the shared attacker, by decision). B4 needs P_w to imitate the watermarked distribution; their released one
imitates Llama-2 under Unigram with their key, so it does not apply, and P_w is trained with Gu et al.'s
`train_sampling_distill.py` (sampling-based distillation, the method named in B4's checkpoint) with the arguments of
their Llama script, which match B4's paper (App. C): batch 128 (theirs 8 × 4 GPUs × 4 accumulation; here 8 × 1 GPU ×
16, with gradient checkpointing), lr
1e-5 cosine, 500 warmup steps, blocks of 256 tokens, bf16; and the paper's **5 epochs**, keeping the epoch with the
best validation loss (5% of the texts held out, Gu's default split). Data: 100,000 (by decision; the paper's 200,000, with 100,000 reported as enough) of our watermarked training
texts, text only (paper Sec. 4.3.3; also `EN_SIZE` in the code). Attack: their `bi_contrastive_paraphrase`,
unchanged (10 beams, 300 new tokens, batch 32), with the **paper's** settings where `attack.sh` differs: the paper's
instruction 1 (prompt 3 in the code; `attack.sh` uses 4) and the closed-form solution (Eq. 2) with ε = 1.0
(`attack.sh`'s `kl_threshold` value; the paper sweeps ε and gives no single default). The paper's proxy for Llama-2
is the base Gemma-2-2B; the code's checkpoint name says gemma-2-2b-it, which is used here.

**WS** (`external/ws.py`). Their scrubbing configs (`configs/scrubbing/llama7b/dipper_dolly_lefthash.yaml` for KGW,
`..._gptwm.yaml` for Unigram): **DIPPER** paraphraser (lexical 60, order 20, 3 sentences), "fast" learning from
30,000 watermarked texts, seed 123. DIPPER is what their released scrubbing configs use for every scheme and every
server model; PEGASUS and GPT-3.5 configs exist only for the self-hash scheme. Like in the paper, the attacker learns
n-gram statistics in DIPPER's (T5) tokens while the watermark works on the server's tokens. Changes: their query
files are written from our training texts instead of being generated by their server; the "base" (unwatermarked)
queries are the human C4 continuations of the same prompts; no Neptune; their evaluator is replaced by the call it
makes (`generate("prompt ||| text")`).

*Not run (skipped by decision, see Skipped); kept for reference:*

**De-mark** (`external/demark.py`). Their `scripts/watermark_removal` settings: delta_predicted 2, multiplier 1,
top-20 tokens, top-k sampling. Adaptations: their simulated watermark is replaced by ours (KGW green lists; DiPmark
permutation), so the removal works against exactly our watermark; context width = our watermark's (KGW 1, DiPmark
5) instead of 3; 200 new tokens instead of 300; their query prompt exists only for Llama-3 and Mistral chat templates,
so the same wording is used as plain text for OPT.

**Smoothing** (`external/smoothing.py`). Their `run_opt.sh`: reference OPT-125m, strength 0.5, top-20, bounds 0 and 1.
Their `main.py` passes `strength=` but the class takes `attack_alpha=`, so 0.5 is passed as `attack_alpha`. Same
generation settings as our watermarked texts.

**Pang** (`external/pang.py`). Detector-query removal: at each step the attacker queries the detector on (at most 5)
likely next tokens and prefers the lowest score. Their `--action removal` defaults (temperature 0.5, 200 new
tokens). Their watermark and detector are replaced by ours (the "detection API" is our detector's score; a text too
short to score counts as 0); logits keep OPT's full width (50,272) because our green lists use it.

## Decisions and changes (log)

Each departure from the authors' defaults or from the first plan, in the order it was decided.

| # | What | Decision |
|---|---|---|
| 1 | Shared attacker LLM | Llama-3.1-8B-Instruct in every external attack (our own attack keeps LLaDA) |
| 2 | Training data | C4 realnewslike documents that are not test prompts, watermarked with our watermarks |
| 3 | Revisiting, character-level attack, Pang multiple keys | Skipped |
| 4 | SCTS | Re-implemented (no code); candidates from distilroberta-base, as in the paper |
| 5 | WS paraphraser | DIPPER, as in all their released scrubbing configs |
| 6 | Adaptive | Own DPO paraphraser per watermarker with surrogate keys; the released checkpoints are not used |
| 7 | B4 model | gemma-2-2b-it (their code's model), not the shared attacker |
| 8 | B4 attack | Paper settings where code and paper differ: instruction 1 (prompt 3), closed form, ε = 1.0 |
| 9 | B4 proxy training | Paper's 5 epochs, best validation epoch kept |
| 10 | EXPEdit, ITSEdit | Not run on Leonardo (their detection needs a full node of CPUs) |
| 11 | Training texts | 100,000 instead of 200,000 (B4; WS uses 30,000 of them) |
| 12 | Adaptive data | A tenth: 30 prompts per surrogate key instead of 296, still 32 keys |
| 13 | CPUs | 8 for every job |
| 14 | GPUs | 1 per job, except Adaptive data (2): TSAPA (vLLM memory 0.8), B4 train (batch 8 × 16 accumulation, gradient checkpointing, no FSDP) and attack (batch 16), Adaptive train (4 accumulation steps) |
| 15 | RLCracker | LoRA (their config's settings) instead of full fine-tuning, lr 1e-5, 12 × 4 accumulation, vLLM 40%: 1 GPU instead of 4 |
| 16 | B4 records | Its prompt number is saved as `b4_prompt_id` (it overwrote the text's `prompt_id`); `save()` now refuses attack-specific fields that would overwrite standard ones |
| 17 | Budget of external attacks | Per text, budget = edit distance (Levenshtein over OPT tokens: insertions, deletions, substitutions) / n_tokens, the reverse of our attack's round(budget × n_tokens) edits; can exceed 1. The summary has one row per external attack, with the mean budget. Attack-specific fields are kept in the per-text records |
| 18 | De-mark, Smoothing, Pang | Skipped: generation-time attacks write a new continuation instead of editing our text, so their budget and similarity are not comparable |

## Not verified yet

- **Only SCTS has run**: a CPU smoke test with OPT-125m on one text each. KGW: 650 SCT queries, 68 substitutions,
  z-score 3.84 → −0.71. Unigram: 1,000 SCT queries, 154 substitutions (no skip after a success, so many more),
  z-score 9.19 → −4.00, with clearly degraded fluency. The other wrappers have only been compiled; no external environment has been built and no
  attack has run on GPU.
- RLCracker on 1 GPU (8B policy + vLLM copy + LoRA training) should fit in 64 GB but is tight. DIPPER-XXL in fp32
  takes about 45 GB.
- One GPU for B4 training (full fine-tuning of a 2.6B model: about 45 GB) and for TSAPA (vLLM plus two BERT models)
  should fit in 64 GB, but has not been tried.
- SIRA's `attack.py` rewrites its output from the start, so after a timeout SIRA restarts from scratch.
- WS and B4 need the training texts first (KGW, Unigram: 100,000 each; several GPU-hours).

## Setup and run

    ./external/setup.sh               # login node: repositories at pinned commits, 7 conda envs, models, C4 prompts
    ./slurm/submit_all.sh             # dry run: prints the sbatch commands
    ./slurm/submit_all.sh --submit    # submits everything: our attack and all external attacks

`submit_all.sh` makes each step wait for the ones it needs (`afterok`): watermarked texts and thresholds → attacks
→ detection and metrics; training texts → training stages → attack. It skips finished steps, so after a failure or
a 24 h timeout: `scancel` the jobs still waiting (they never start once a dependency failed), fix the cause if
needed, and run it again. A step waits for **all** watermarkers of the step before it, so one slow watermarker
(e.g. SEMSTAMP generation) delays the next step for all of them.

Single steps can be submitted by hand with `slurm/external.sbatch` (usage in its header). Array indices follow
`NAMES`: 0 KGW, 1 Unigram, 2 Unbiased, 3 DIP, 4 SynthID, 5 EXPEdit, 6 ITSEdit, 7 SEMSTAMP, 8 SIR.
**EXPEdit and ITSEdit (5, 6) are skipped** by `submit_all.sh` (by decision: their detection needs a full node of
CPUs). Every job gets 8 CPUs.
