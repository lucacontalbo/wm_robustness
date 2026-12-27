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
| SCTS | Wu & Chandrasekaran 2024 | **re-implemented** (no code released) | 6, not SEMSTAMP (paper: KGW, Unigram) | wm | 1 |
| SIRA | Cheng et al. 2025 | authors' scripts, unchanged | all 9 | sira | 1 |
| BIRA | Bias-Inversion Rewriting | authors' `BIRAAttack` | all 9 | bira | 1 |
| TSAPA | The Mark Fades | authors' `ga_brief_v2.py`, unchanged | all 9 | tsapa | 1 |
| RLCracker | RLCracker | authors' GRPO training (with LoRA) + generation | all 9 | rlcracker | 1 |
| Adaptive | Diaa et al. | authors' MarkLLM fork (data, DPO) | 7 (SEMSTAMP added to their fork) | adaptive | 2 data, 1 train and attack |
| B4 | Huang et al. 2025 | authors' `bi_contrastive_paraphrase`; proxy by Gu et al.'s distillation | 6, not SEMSTAMP (paper: KGW, Unigram) | b4 | 1 |
| WS | Jovanović et al. 2024 | authors' attacker, scrubbing; setting (B1, D0) | 6, not SEMSTAMP (paper: KGW family) | ws | 1 |
| WS-B0 | same | same, setting (B0, D0), the paper's main one (52); not in `submit_all.sh` | as WS | wm base, then ws | 1 |

**`submit_all.sh` runs only KGW, SynthID and SIR** (by decision, to reduce the number of jobs): one watermarker per
family (green list; distortion-free, the deployed one; semantic), and every attack runs on all three. The table
below says what each attack supports; the code runs on all of it. SCTS, WS and
B4 were designed for, or only tested on, the KGW family; they use no internal information of the watermark (only
texts, queries, and the context length h of its token bias, a public setting), so they run unchanged on the others,
where they may simply work less well. "(paper: …)" marks these extensions, made by decision. SEMSTAMP is left out
of these three for now (see Skipped).

### Skipped
- **SCTS, WS and B4 on SEMSTAMP**: skipped for now, by decision, for time only (the code supports it). SEMSTAMP generates by
  rejecting whole sentences, one text at a time: B4 and WS would need 100,000 SEMSTAMP training texts, and SCTS about
  1,000 SEMSTAMP generations per attacked text. To add them later, put index 7 back in `NO_SEMSTAMP` in
  `slurm/submit_all.sh`.
- **Revisiting the robustness of watermarking to paraphrasing attacks**: the green-list estimation code is not released.
- **Character-level perturbations**: skipped by decision.
- **Generation-time attacks: De-mark, Smoothing, Pang (detector-query and multiple-keys)**: skipped by decision. They
  do not edit our watermarked text but make the watermarked model write a new continuation of the same prompt, so
  edit distance, budget and similarity to our text would not mean the same as for the other attacks. Their
  wrappers (`external/demark.py`, `smoothing.py`, `pang.py`) and the per-attack notes below are kept, unused.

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
- no budget: the paper's "unconstrained" setting (budget 1.0);
- **other watermarkers (by decision)**: the bias of a token depends on h previous tokens (`CONTEXT` in
  `watermarks.py`: KGW 1, Unigram 0, SynthID 4, DIP and Unbiased 5, SIR and SEMSTAMP 0). The phrases are "h previous
  tokens + token", the scan starts at token h and a substitution advances by h + 1: for KGW and Unigram this is
  exactly the paper's rule (2 and 1). This generalization is mine. SEMSTAMP is skipped for now; the code supports it:
  SEMSTAMP is not a logits processor, so its queries
  use its own generation (sentence-level rejection sampling, which samples instead of greedy), one at a time: very
  slow. For DIP, repeated contexts are not watermarked by design (its history), and the SCT prompt repeats phrases,
  so most DIP tests should come out "same color"; queries are batched, so DIP's history is shared by the 32 texts and
  5 candidates of a batch.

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
the key: it watermarks its own texts (SEMSTAMP, missing from their fork, is copied in from our patched MarkLLM by
`external/setup.sh`, with its secret `prime_P` replaced by a surrogate key) with **32 surrogate keys** (10, 20,
…, 320), paraphrases each 8 times, rates them, and trains with DPO (their `preprocess_dpo.py` and `dpo_train.py`
with `trainer_runner.sh` settings: LoRA r 32, alpha 16, lr 5e-4, 1 epoch). Changes:
- their `main()` changes the key only for KGW/Unigram; for the others it would train with the default key, which is
  also **our** key. The wrapper sets a surrogate key for every method (SynthID: 30 seeded keys; SIR, whose secret is
  its random token mapping: a seeded mapping per key);
- **provider = our defender** (decision 45): their provider is the watermarked model under attack (their Llama-3.1-8B-Instruct); here OPT-1.3B with our generation settings, vocabulary size and MarkLLM watermark configs (only the key replaced), on 30 of our C4 training prompts (by decision a tenth of their 296 MarkMyWords prompts, which need a chat model). Their pipeline keeps the prompt in each generated text, as in theirs;
- paraphraser and judge are ATTACKER; the judge is their local `LLMTextRater` (commented out in their
  code) instead of GPT-4o-mini; their paraphrasers were Qwen2.5-3B and Llama-3.2-3B;
- no wandb.

**B4** (`external/b4.py`, stages `train`, `attack`). On 6 watermarkers: the paper's KGW and Unigram, and by decision
Unbiased, DIP, SynthID and SIR (the method only needs watermarked texts); SEMSTAMP skipped for now. Models: **gemma-2-2b-it** as paraphraser P_f, as the original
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

**WS** (`external/ws.py`). Their scrubbing configs `configs/scrubbing/llama7b/dipper_dolly_<scheme>.yaml`, the scheme
chosen by the watermark's context h: `lefthash` (h = 1) for KGW; `gptwm` (h = 0) for Unigram and, by decision, SIR and
SEMSTAMP (SEMSTAMP skipped for now); `selfhash` (h = 3, their longest) for DIP and Unbiased (h = 5) and SynthID (h = 4), by decision. The
attacker only counts tokens in our texts, so the method is unchanged; the config only states the assumed scheme: **DIPPER** paraphraser (lexical 60, order 20, 3 sentences), "fast" learning from
30,000 watermarked texts, seed 123. DIPPER is what their released scrubbing configs use for every scheme and every
server model; PEGASUS and GPT-3.5 configs exist only for the self-hash scheme. Like in the paper, the attacker learns
n-gram statistics in DIPPER's (T5) tokens while the watermark works on the server's tokens. Changes: their query
files are written from our training texts instead of being generated by their server; the "base" (unwatermarked)
queries are, as in their code (the server with the watermark off), OPT-1.3B continuations of the same prompts
without a watermark (decision 44); no Neptune; their evaluator is replaced by the call it
makes (`generate("prompt ||| text")`).
Paper Sec. 3: both run without detector access (D0). WS uses the server's own unwatermarked responses (B1, their
App. B); **WS-B0** (`external/ws.py <NAME> B0`, outputs in `out/external/WS-B0/`) uses the attacker's own model
instead (B0, their main results; decision 52). Its base responses come first, from `external/ws_base.py` in the wm
environment (`external.sbatch WS-B0 base`).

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
| 14 | GPUs | 1 per job, except Adaptive data (2): TSAPA (vLLM memory 0.8), B4 train (batch 4 × 32 accumulation, see 33, gradient checkpointing, no FSDP) and attack (batch 16), Adaptive train (4 accumulation steps) |
| 15 | RLCracker | LoRA (their config's settings) instead of full fine-tuning, lr 1e-5, 12 × 4 accumulation, vLLM 40%: 1 GPU instead of 4 |
| 16 | B4 records | Its prompt number is saved as `b4_prompt_id` (it overwrote the text's `prompt_id`); `save()` now refuses attack-specific fields that would overwrite standard ones |
| 17 | Budget of external attacks | Per text, budget = edit distance (Levenshtein over OPT tokens: insertions, deletions, substitutions) / n_tokens, the reverse of our attack's round(budget × n_tokens) edits; can exceed 1. The summary has one row per external attack, with the mean budget. Attack-specific fields are kept in the per-text records |
| 18 | De-mark, Smoothing, Pang | Skipped: generation-time attacks write a new continuation instead of editing our text, so their budget and similarity are not comparable |
| 19 | SCTS, WS, B4 on the other watermarkers | They use no watermark internals, so they run unchanged on every watermarker (possibly with poor results). SCTS: context h from `CONTEXT`, generalizing the paper's skip rule; WS: the scheme config closest to h |
| 20 | Adaptive on SEMSTAMP | Our patched MarkLLM SemStamp is added to their fork (`external/setup.sh`); surrogate key = `prime_P` |
| 21 | Training texts | 100,000 for every watermarker except SEMSTAMP (120, for RLCracker), generated in batches of 32 |
| 22 | Job dependencies | One job per watermarker, waiting only for that watermarker's jobs |
| 23 | SEMSTAMP for SCTS, WS, B4 | Skipped for now (generation too slow); the code supports it |
| 24 | Watermarkers run | KGW, SynthID, SIR only (one per family), all attacks on each; training texts kept at 100,000 (B4's smallest validated size). If SIR's texts are too slow, lower it for SIR only, as an untested choice |
| 25 | RLCracker environment | Their requirements pin vllm 0.10.2 (needs transformers >= 4.55.2) and transformers 4.53.2, which cannot be installed together: transformers 4.55.2, the smallest version vllm accepts. vllm 0.10.2 also brings torch 2.8.0 (CUDA 12.8 build) |
| 26 | BIRA environment | `translate` added: their code imports it, their requirements do not list it |
| 27 | TSAPA environment and wrapper | `transformers==4.46.3`, `sentence-transformers==3.3.1`, `datasets==3.1.0` (matching the older huggingface-hub) (their requirements leave them open; the newest need torch >= 2.6, their vllm 0.6.3 installs torch 2.4). The wrapper tolerates the shared model links existing (three TSAPA jobs start together) |
| 28 | WS environment | `mkl<2024.1`: conda's torch 2.1 fails to load with mkl 2024.1+ (`undefined symbol: iJIT_NotifyEvent`) |
| 29 | RLCracker launcher | Their `ddp.yaml` instead of `zero2.yaml` (which needs DeepSpeed, not in their requirements): with one process ZeRO-2 shards nothing, so training is the same |
| 30 | Adaptive offline | GPT-4's tiktoken file (loaded by their `oracle.py` at import, unused with the local judge) is downloaded by `external/setup.sh`; `TIKTOKEN_CACHE_DIR` points to it |
| 31 | B4 environment | `datasets==2.21.0`: Gu's script passes `use_auth_token`, removed in datasets 3.x |
| 32 | Adaptive data | Their paraphraser starts a helper process that loads `adaptive.py` again: the data stage runs only in the main process (`__name__` check). After each surrogate key, its paraphraser process is stopped (`join`, the paraphrases are already saved) and its pipeline deleted, so the 32 keys do not pile up Llama copies on the GPU. Outputs unchanged |
| 33 | B4 train memory | Batch 4 × 32 accumulation instead of 8 × 16 (out of GPU memory on 64 GB: full fine-tuning of gemma-2-2b, 256k vocabulary); effective batch still 128; evaluation batch 4 too (only the speed of the validation loss changes) |
| 34 | RLCracker environment | `deepspeed==0.17.5`: their `GRPOTrainer_reph.py` imports it at the top, even with the DDP launcher |
| 35 | WS config | Their scrubbing configs lack `attacker.querying.end_at_batch_num`, which their config schema requires; set to 30000/64 rounded up (469). Unused: querying is skipped |
| 36 | BIRA offline | Same as 30: their `oracle.py` loads GPT-4's tiktoken file at import; `TIKTOKEN_CACHE_DIR` points to the cached file, also warmed for the bira env by `external/setup.sh` |
| 37 | TSAPA concurrency | Their script calls one vLLM `LLM` from several threads at once (10 texts in parallel; the first paraphrases are outside their semaphore), which vLLM does not support (CUDA illegal memory access). `external/tsapa_locked.py` runs `ga_brief_v2.py` unchanged with a lock around `LLM.generate`: calls are queued, nothing else changes |
| 38 | B4 train | (a) Gemma's config copied with `use_cache: false` and passed as `--config_name`: transformers 4.45 builds a float32 generation cache for Gemma-2 during the validation loss, which fails under bf16 (`Index put requires the source and destination dtypes match`). The loss uses no cache; their attack passes its own cache explicitly. (b) `--save_only_model`: checkpoints without Adam's state (10.5 GB instead of 31 GB); the `checkpoint-*` folders are deleted after training. A stopped run cannot resume: delete `gemma-2-2b-it-distilled` and run again (about 9 h) |
| 39 | Adaptive train | `rich` installed (imported by trl 0.11, missing). Batch 2 × 16 accumulation instead of 8 × 4: their script loads the 8B model in float32 (their runs used 3B models). Effective batch still 32 |
| 40 | RLCracker | conda `cuda-nvcc=12.8` in the rlcracker env and `CUDA_HOME` set to it: deepspeed runs `$CUDA_HOME/bin/nvcc -V` at import, and the compute nodes have none (pip's nvcc wheel only ships `ptxas`). `rlcracker.py` runs only in the main process (`__name__` check), since vLLM's spawned engine process loads it again |
| 41 | BIRA offline | Their config gets the local folder of ATTACKER instead of its id: with an id, transformers 4.57 looks the model up online when loading the tokenizer. The folder path still contains the names their code checks (`Llama-3.1`, `Instruct`) |
| 42 | TSAPA | (a) Their line 614 awaits the vLLM generator's `paraphrase_batch`, a plain function (`TypeError` at the "catastrophe" step); `tsapa_locked.py` replaces it with the form of their line 533 (run in an executor). Same call and prompt. (b) Their script is run on chunks of 50 texts, each saved before the next: their script cannot resume, and a 24 h timeout loses at most one chunk. Each run reseeds with their 2025, so the random stream differs from one 500-text run; algorithm and settings do not |
| 43 | TSAPA speed | The first run did not finish 10 texts in 35 minutes (about 30 h per watermarker). Their settings, made for their API generator, only set how much runs at once and are raised: vLLM `max_num_seqs` 8 → 256 and `max_num_batched_tokens` 1920 → 8192, their semaphore `CONCURRENCY_LIMIT` 1 → 50, texts attacked at once 10 → 50. The lock of 37 is replaced by a batcher: the vLLM calls waiting at the same time go to one `generate` (each prompt with its own sampling parameters), and each caller gets its own outputs. Prompts, sampling and the algorithm are unchanged |
| 44 | WS base queries | Their unwatermarked ("base") queries come from the same server model with the watermark off, on the same prompts; they were the human C4 continuations here, so WS also learned OPT-vs-human differences. Now OPT-1.3B continuations of the same 30,000 prompts, with our generation settings and no watermark, generated by `ws.py` (resumable). The earlier WS results (KGW, SynthID) are discarded and rerun |
| 45 | Adaptive provider | Their provider (the model that writes the surrogate-watermarked practice texts) is the watermarked model under attack, Llama-3.1-8B-Instruct in their code; it was ATTACKER here. Now our defender: OPT-1.3B with our generation settings, vocabulary size 50,272 and our MarkLLM watermark configs (only the key replaced; SIR's surrogate mapping has 50,272 entries), on 30 of our C4 training prompts. Rule for every attack: the defender's side is always ours (OPT-1.3B + our watermark); the attacker's side keeps what is peculiar to the method. The earlier Adaptive data (KGW, SynthID, SIR) is discarded and rerun |
| 46 | Adaptive train environment | `transformers==4.45.2` instead of 4.46.3 in the `adaptive` env. transformers 4.46 added `Trainer.get_batch_samples(epoch_iterator, num_batches)`, called in the training loop; trl 0.11.4's `DPOTrainer` has its own `get_batch_samples(model, batch)` (evaluation samples), which overrides it: `AttributeError: 'generator' object has no attribute 'generate'` at step 0. trl 0.11 targets transformers 4.45 (trl 0.12 renamed its method). Their DPO script and settings unchanged; the data stage is not rerun |
| 47 | B4 attack import | `external/b4.py attack` removes the project root from `sys.path` before importing their `attack.contra`. `ext.py` puts the root on the path, and our `attack.py` there shadows their `attack/` folder (a namespace package, no `__init__.py`): `ModuleNotFoundError: No module named 'attack.contra'; 'attack' is not a package`. Only the B4 process is affected (it does not use our `attack.py`; detection runs in its own process). Their code unchanged |
| 48 | RLCracker train memory | vLLM's share of the GPU 0.4 -> 0.3 and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. KGW ran out of GPU memory at step 134 of 1,000 (backward pass, 3.44 GB more needed, 3.9 GB lost to fragmentation), as completions grew longer (170 -> 255 tokens on average). Memory settings only: same batch (12 x 4), same outputs; vLLM keeps a smaller cache (slower generation). If still out of memory: 6 x 8 instead of 12 x 4 (not done) |
| 49 | RLCracker final evaluation | `--do_eval false`. Their config has `do_eval` true with `eval_strategy` no, so the trainer gets no validation set and `trainer.evaluate()` fails after the model is saved (SynthID: `ValueError: Trainer: evaluation requires an eval_dataset`), which blocks the attack job (afterok). That evaluation only reports metrics. The paper uses no validation set (100 training texts; no checkpoint selection or early stopping): the model at the end of training is used, as here. Docstring also corrected: the paper's learning rates are 1e-6 (2e-7 for Qwen3-4B), their config's 5e-7 |
| 50 | SCTS on SIR speed | SIR's bias is stored per context sentence and reused within each SCT query call (`external/scts.py` only; MarkLLM unchanged). SIR's logits processor runs BERT-large on each sequence's context at every generated token, but the context (text up to the last complete 10-word chunk) changes only every ~13 tokens: one batch of 32 texts took ~20 h, and the job timed out after 32 of 468. Same bias, same outputs; roughly 10x fewer BERT passes (not measured). The cache is emptied at each call |
| 51 | TSAPA memory | With 50 texts at once (43), their BERT scoring (`batch_calculate_pll`, in executor threads) ran many times at once on the GPU next to vLLM (0.8) and ran out of memory at the first scoring (SynthID, SIR). `tsapa_locked.py` runs it one call at a time (same function, arguments and batch size of 8), plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Scores unchanged; scoring is small next to generation (estimated a few % slower, not measured) |
| 52 | WS (B0, D0) | Added as WS-B0, next to WS (B1, D0), unchanged. In B0 (paper Sec. 3-4, their main setting) the base responses come from the attacker's model prompted with the same queries: here ATTACKER (Llama-3.1-8B-Instruct, bf16), plain continuation of the same 30,000 prompts with our generation settings (as the server, OPT-1.3B, is queried), cut to 200 of its own tokens. Generated by `external/ws_base.py` in the wm environment: the ws environment's transformers 4.36 cannot load Llama 3.1. WS's own OPT generation moved there as `generate()`, same outputs (checked byte-identical with OPT-125m on CPU, with a resume) |
| 53 | SEMSTAMP training texts | At most 10,000 instead of 100,000 (`ext.train_rows`), by decision: it generates one text at a time with sentence rejection, too slow for more. B4, WS, WS-B0 and the informed retrievers learn from 10,000 SEMSTAMP texts (WS's curves converge around 10,000, paper Fig. 3; B4 reports 100,000 as enough, not tested lower) |
| 54 | MIP solver (informed retriever) | Their code (Pyomo model, AS2) solved with HiGHS instead of Gurobi, which needs a license on Leonardo; 1 h per stage instead of their 500 s, by decision, as HiGHS is slower; no warm start (their Gurobi call passes one). Their ground-truth green list, used only in their logs, is empty. `informed/mip_retriever.py` |
| 55 | SCTS on EXPEdit, ITSEdit | Their MarkLLM classes are not logits processors, so the self color test queries use their own generation, one at a time, as for SEMSTAMP (before, `scts.py` failed on them; it was not run on them). Used by the SCTS retriever, which runs on all nine |
| 56 | Context of the informed retrievers | SCTS, WS and conditional frequency use the watermarker's context h (`CONTEXT`, now in `common.py`), as both papers assume it known; h = 0 where the bias has no fixed token context (SIR, SEMSTAMP, EXPEdit, ITSEdit): little signal expected. WS and conditional frequency use the paper's main scheme, selfhash (its scrubbing config: weights and strength unchanged), with h previous tokens instead of 3 (T5 tokens, as in the WS attack): their own scheme name `ff-anchored_minhash_prf-<h + 1>-True`, which their attacker uses only for h. The WS score is their SpoofedProcessor's output for that config (full context, strongest single token, empty context). Memory of their two count stores (watermarked, base) at 30,000 texts, extrapolated linearly from 2,000: about 17 GB at h = 3, 55 GB at h = 4, 130 GB at h = 5 (Unbiased, DIP: submitted with --mem=200G, TODO.md) |
| 57 | Where the blind retrievers run | The blind retrievers (random, self-information, pll, entropy-roberta, entropy-llama, pos) on all nine watermarkers run on a local 46 GB GPU instead of Leonardo, by decision: they need no training. Same code and scripts (`slurm/job.sbatch` run with bash, one job at a time), with the watermarked texts, thresholds and detection scores copied from Leonardo through its datamover (data.leonardo.cineca.it); their outputs are copied back. Not submitted on Leonardo (TODO.md) |
| 58 | EXPEdit, ITSEdit dropped | No new experiments on EXPEdit and ITSEdit (blind and informed retrievers, token choosers, training texts), by decision; earlier results on them are kept |
| 59 | SCTS on SEMSTAMP dropped | The SCTS retriever scored 7 SEMSTAMP texts in 24 h (500 needed), so it is not run on SEMSTAMP, by decision; mip, ws and b4 still run on it (10,000 training texts) |
| 60 | Retriever of the token choosers | All token choosers (random, synonym, typo, scts, mip-greedy, mip-gumbel, ws, b4) run with self-information as retriever, by decision, so only the chooser changes; each informed chooser applies its own rule at the selected positions (SCTS keeps the token unless its test finds it green and the alternative red) |
| 61 | Fluency rewrite setting | run_fluency.py: our attack (substitution only, by decision) at one budget, with a retriever and chooser chosen later; then an instruction-tuned LLM rewrites each attacked text: it sees the original, the attacked text with the new tokens between [[ and ]], and the budget, and is told to keep the new tokens and make the fewest further changes so that the total stays close to the budget. Chat template, one user turn, greedy, at most 2x the attacked tokens. Detection and metrics by the unchanged run_detect.py and run_metrics.py (out/external/fluency/<llm>/<retriever>_<chooser>/<budget>/); rewrite_summary/ adds the budgets before and after the rewrite and how many of the chooser's tokens the rewrite changed (aligned token lists) |
| 62 | Paraphrase comparisons | (i) Baseline run_paraphrase.py: Llama-3.1-8B-Instruct asked to paraphrase changing a share of tokens (token-level Levenshtein) equal to the budget, at our budgets. (ii) Figure 1 attacks with a paraphraser (DIPPER-20/40/60, WS, SIRA, BIRA, TSAPA, RLCracker, Adaptive, B4): their existing results, no budget control so not rerun; our system also runs at their realized budgets, to match their edits. Our rewriter uses the approach's LLM: Llama-3.1-8B-Instruct (SIRA, BIRA, TSAPA; RLCracker and Adaptive before fine-tuning; DIPPER and WS, not instruction-tuned), gemma-2-2b-it (B4) |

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
- RLCracker training memory: 64 GB ran out at step 134 with vLLM at 0.4 (decision 48); 0.3 not yet tested.
- B4's attack loads Gemma in fp16 (their choice), which can overflow; their code then stops early, and the wrapper
  exits with an error after saving what it has (the next run continues).
- TSAPA speed after 43 (batched calls) has not been measured; the first run took more than 35 minutes per 10 texts.
- TSAPA memory with the scoring lock (51) has not been tested.
- WS-B0 (52): the Llama base generation has only run with a stand-in (GPT-2, CPU); the attack itself not at all.
- Informed retrievers (`informed/`): see `IMPLEMENTATION.md`. MIP with HiGHS (54) on 5,000 + 5,000 texts has not been tried; its time and memory are unknown.
- WS and B4 need 100,000 training texts per watermarker first (batches of 32; never timed). SIR, whose processor
  embeds the context at every step, is likely the slowest.
- The SEMSTAMP port into Adaptive's fork has only been checked to apply and parse, not run.

## Setup and run

    ./external/setup.sh               # login node: repositories at pinned commits, 7 conda envs, models, C4 prompts
    ./slurm/submit_all.sh             # dry run: prints the sbatch commands
    ./slurm/submit_all.sh --submit    # submits everything: our attack and all external attacks

`submit_all.sh` makes each step wait for the ones it needs (`afterok`): watermarked texts and thresholds → attacks
→ detection and metrics; training texts → training stages → attack. It skips finished steps, so after a failure or
a 24 h timeout: `scancel` the jobs still waiting (they never start once a dependency failed), fix the cause if
needed, and run it again. Each job is for one watermarker and waits only for
that watermarker's earlier jobs, so a slow watermarker does not hold back the others. The 100,000
training texts may need more than one 24 h job: run the script again after a timeout, and it continues.

Single steps can be submitted by hand with `slurm/external.sbatch` (usage in its header). Array indices follow
`NAMES`: 0 KGW, 1 Unigram, 2 Unbiased, 3 DIP, 4 SynthID, 5 EXPEdit, 6 ITSEdit, 7 SEMSTAMP, 8 SIR.
**Only KGW, SynthID and SIR (0, 4, 8) are run** (`ALL` in `submit_all.sh`; the other indices can be added back
there). **EXPEdit and ITSEdit (5, 6) are skipped** by `submit_all.sh` (by decision: their detection needs a full node of
CPUs). Every job gets 8 CPUs.
