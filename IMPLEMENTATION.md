# What was implemented, and why

This implements **part 2** of `RESEARCH_OUTLINE.md`: how much substitution, deletion, insertion and a mix of
them weaken each watermark, at fixed edit budgets. Parts 1 (hypotheses) and 3, and the LLM judge, are not
included. How to run it: `README.md`. Implementations vs. papers: `MAPPING.md`.

## The experiment in one paragraph

For each of 9 watermarkers we generate 500 watermarked texts with OPT-1.3B, and calibrate a detection threshold
on 1,000 human texts. Each watermarked text is then attacked in 31 ways: 4 settings (substitution, deletion,
insertion, mixed) x 8 budgets (5, 10, 20, 30, 40, 50, 75, 100% of the text's tokens), except deletion at 100%,
which would leave nothing. We then run the detector again and measure what changed.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `run_generate.py` | 500 watermarked texts of 200 tokens, plus the evidence of each token |
| 2 | `run_calibrate.py` | Threshold = 99th percentile of the scores of 1,000 human texts |
| 3 | `run_attack.py` | Plans the edits, applies them, LLaDA fills the masks |
| 4 | `run_detect.py` | Score and decision before and after the attack |
| 5 | `run_metrics.py` | ASR, score change, similarity, perplexity, summary CSV |

Supporting code: `watermarks.py` (one interface to all MarkLLM watermarks), `attack.py` (the attack),
`common.py` (all settings). Every text is saved as JSONL with its metadata; one SLURM array task per watermarker.

## Choices

### Watermarkers
KGW, Unigram, Unbiased, DiPmark, SynthID, EXPEdit, ITSEdit, SemStamp, SIR, all from MarkLLM with default
parameters. From Kuditipudi et al. we use EXPEdit and ITSEdit; MarkLLM's `EXP` is a different method and is left out.

### Detection
- The score is made "higher = more watermarked". Unbiased, EXPEdit and ITSEdit return p-values, so we use `-p`.
- Detected means `score > threshold` (strictly), so at most 1% of the human texts are detected. The FPR obtained
  is saved, because scores that tie can make it lower than 1%.
- EXPEdit uses 500 random keys in its permutation test instead of MarkLLM's 100: with 100, the smallest p-value is
  about 1%, which is too coarse for a 1% threshold. This is an exception to "default parameters".
- A text that cannot be scored (too short, or with only one sentence for SemStamp) counts as **not detected**. It
  is flagged, and the summary also has the ASR without these texts (`asr_scored_only`).

### Retrieval: which tokens to edit
Each token gets an **evidence** value from the watermark itself (there is no threshold, tokens are ranked):

| Method | Evidence of a token |
|---|---|
| KGW, Unigram, DiPmark | 1 if green, 0 if red |
| SemStamp | 1 if in a sentence accepted by the detector, else 0 |
| SIR | its bias |
| Unbiased | its log-likelihood ratio, as the detector scores it |
| SynthID | mean g-value over the 30 layers |
| EXPEdit, ITSEdit | match with the key aligned to it (EXPEdit: `-log(1 - r)`; ITSEdit: negative distance) |

Tokens the detector does not score get a **neutral** value: what an unwatermarked token would score on average.

### Retrieval without the watermark (retrievers)
The same attack (settings, budgets, LLaDA, metrics), with the tokens ranked by a retriever from the literature instead
of the watermark evidence: `python run_attack.py KGW <retriever>`, outputs in `out/retrievers/<retriever>/`
(`attacked/`, `detected/`, `results/`, `summary/`). Code and formulas: `retrievers.py`.

| Retriever | Source | Score of a token (edited highest first) | Model |
|---|---|---|---|
| `random` | baseline | none: seeded random order | - |
| `self-information` | SIRA, BIRA | -log p(x_t \| x_<t), text alone | Llama-3.1-8B-Instruct |
| `pll` | TSAPA (Eqs. 8, 12) | -log P(t_i \| text with t_i masked), each token masked in turn | RoBERTa-large |
| `entropy-roberta` | Shi et al. 2024 | entropy of the prediction for a masked word, after the prompt | RoBERTa-large |
| `entropy-llama` | Shi et al. 2024 | entropy of the next-token prediction before a word, after the prompt | Llama-3.1-8B-Instruct |
| `pos` | Topic-Based Watermarks | 1 for nouns, verbs, adjectives, adverbs (NLTK), else 0 | - |

- Only the ranking changes: no watermark context, no budget other than ours (SIRA's 30th percentile, TSAPA's top 8
  and Shi et al.'s 20% are replaced by our budgets).
- Scores are computed on each model's tokens or words, and a generator token takes the highest score among those
  that overlap it. Tokens without a score (filtered out, or the first token for self-information) come last, in
  random order, so every budget can be reached.
- Differences from the authors' code: TSAPA's code runs BERT without masking, which is not the PLL of its paper; we
  use the paper's. Shi et al.'s code scores T5's loss on the actual word, which is not the entropy of the paper; we use
  the entropy, with their word filters (no stop words, punctuation, numbers, quotes, proper nouns, first or last
  word), with RoBERTa (masked text) or Llama (prefix) instead of T5, both options given in their Sec. 4.3.
- `share_edits_on_watermarked` still uses the watermark evidence, so it tells how many edits hit watermarked tokens.

**Informed retrievers** (`informed/`) learn the watermark from its outputs, without its key: from our watermarked
training texts (prompts disjoint from the test ones; 30,000 or as below, SEMSTAMP at most 10,000) or from queries
to the watermarked model. They run first, in their own environment, and write one score per generator token to
`out/retrievers/<name>/scores/<NAME>.jsonl` (`slurm/external.sbatch scores <name>`); `run_attack.py` then ranks by
these scores as above, and only the texts scored so far are attacked.

| Retriever | Source | Score of a token (edited highest first) | Learns from |
|---|---|---|---|
| `scts` | SCTS (Wu & Chandrasekaran 2024) | 1 if its self color test finds the token green and its substitute red, else 0; every position, k = 1, the watermarker's h | queries to the watermarked model |
| `mip` | MIP (Zhang et al. 2024), AS2 | in their stolen green list (1, else 0), then by their token weight | 5,000 watermarked + 5,000 unwatermarked OPT texts |
| `ws` | Watermark Stealing (B0, D0) | their score s* of the token after its h previous ones, with their main scheme, selfhash (scrubbing config), and the watermarker's h | 30,000 watermarked + WS-B0's Llama base texts |
| `conditional-frequency` | Sadasivan et al. 2023 | count(h previous tokens, token) / count(h previous tokens), watermarked texts only, same h as `ws` | WS's counts |
| `b4` | B4's proxy (Huang et al. 2025) | log P_proxy - log P_gemma-2-2b-it (what distillation on watermarked texts raised) | B4's distilled proxy |

Code, formulas and every change from the authors' code are in the docstrings of `informed/*_retriever.py`; the
decisions are in EXTERNAL.md (53-56); the changes from each
original method are summarized in INFORMED.md. Methods that need the context length h (SCTS, WS, conditional frequency) get
the watermarker's, as their papers assume it known (h = 0 for SIR, SEMSTAMP, EXPEdit and ITSEdit, whose bias has no
fixed token context: expect little signal there; and with B0's Llama base texts, WS's ratios there mostly reflect
OPT-vs-Llama word choice).

### Token choosers
To compare token choices, the retriever is fixed (`<retriever>+<chooser>`) and only substitution is run, with the same
positions and budgets. LLaDA is the substitution rows of `out/retrievers/<retriever>/`. The others choose each
token's substitute once, on the original text, for every retriever and budget; a token without substitute stays, so
fewer tokens may change than the budget says (`edit_distance` has the real number; a typo usually adds tokens).

| Chooser | Substitute of a token |
|---|---|
| `random` | a uniformly random OPT token |
| `synonym` | its word's first WordNet synonym |
| `typo` | its word with two consecutive characters swapped |
| `mip-greedy` | the nearest of its 10 GloVe neighbours that is not in MIP's stolen green list |
| `mip-gumbel` | among the same red neighbours, those with the lowest OPT-1.3B loss together (Gumbel-softmax) |
| `scts` | distilroberta's first substitute, if the color test says original green, substitute red (k = 1) |
| `b4` | the top next token of B4's rule (Eq. 2), from the left context |
| `ws` | the token with the lowest watermarked / base frequency ratio in WS's counts (selfhash mix, not floored at 0) |

### Clustering: scattered edits
Tokens are picked one at a time: always the one with the most evidence, ties at random with a fixed seed. After
each edit, the tokens whose watermark it broke (the edit falls in their context) are set to neutral, so tokens
that are still intact come first. Context length: KGW 1, SynthID 4, DiPmark and Unbiased 5. A substitution or
deletion at p affects the next tokens; an insertion before p affects p as well.

- Unigram, EXPEdit and ITSEdit have no context: an edit affects only its own token.
- SIR and SemStamp: affected tokens are not tracked, we just take the most watermarked ones. For SemStamp all
  tokens of accepted sentences tie, so the order among them is random.
- When the good tokens run out, less watermarked ones are used, so every budget up to 100% can be reached. The
  column `share_edits_on_watermarked` says how many edits hit a token whose original evidence was above neutral.
- Every position is edited at most once, on the original text. The edits of a smaller budget are part of the
  larger one's.

### Operations and token chooser
- *Substitution* replaces the token (the original one is excluded). *Deletion* removes it. *Insertion* adds a
  token right **before** the chosen one. *Mixed* draws one of the three at random for each edit, but never
  puts an insertion next to a deletion (deleting p and inserting before p+1), since together they are one
  substitution. So the three are not exactly equally likely: in a simulation, 35% substitutions at a 20% budget
  and 41% at 100%.
- LLaDA-8B-Instruct fills all the masks: it reads the C4 prompt plus the text, with **one mask per edit**. Only
  candidates that are exactly one OPT token are allowed (42,156 LLaDA tokens; 84% of OPT's vocabulary), so one
  edit is one OPT token. It fills the most confident masks first, greedily, in at most 32 steps.
- The output is re-tokenized with OPT, and the real edit distance is saved (`realized_budget`). It can differ
  from the planned budget, because neighbouring tokens may merge. In *mixed*, it is often **smaller** at high
  budgets: a deletion and an insertion separated only by substitutions still cancel out (simulated: 98% of the
  planned edits at a 50% budget, 89% at 100%; without the rule above, 94% and 84%).

### Generation
MarkLLM's README settings: 200 new tokens, sampling, `no_repeat_ngram_size=4` (and `top_k=50`, the Hugging Face
4.x default, written explicitly). Prompts and human texts are MarkLLM's processed C4 file. Only the continuation
is attacked and scored, never the prompt. Watermarked texts shorter than 180 tokens are skipped (ITSEdit can stop
early), so the next prompt is used. One random seed.

### Metrics
ASR = share of the texts detected before and not after. Similarity: all-mpnet-base-v2. Perplexity:
Mistral-7B-v0.1, mean and median. Score change is computed only on texts that can be scored before and after.

## Problems found in MarkLLM

| Method | Problem | What we did |
|---|---|---|
| ITSEdit | Each text is generated with a different key, but detection uses the first | Reset the seed before each text |
| ITSEdit | `AutoWatermark.load` crashes | Create the class directly |
| Unbiased | The key is random in every process | Use the `key` of the config file |
| SynthID | Generation state is never reset between texts | Reset it before each text |
| SynthID | Per-token visualization returns zeros | Computed from the detector's g-values |
| EXPEdit, ITSEdit | Visualization compares tokens with the wrong keys when the alignment has gaps | Follow the detector's alignment. On one test text the evidence went from 0.98 to 4.1 |
| EXPEdit | Detection is slow | Same test on only the needed key columns (12x faster on a test) |
| SemStamp | The sampling loop can run forever | `semstamp.patch` enforces `N_max` |

## Check before trusting results

- `MAPPING.md` compares code and methods by reading the code, not by reproducing the papers' numbers. Rows marked
  **verify** should be checked against the papers.
- SemStamp scores take few distinct values, so its real FPR may be well below 1%.
- Evidence of SIR may differ from the detector for the first token of each 10-word chunk, which the detector
  tokenizes separately.
- **100% substitution masks the whole text.** With the stand-in model it collapsed to repeated characters, which
  gives a misleadingly low perplexity (about 2) and, for KGW, a *higher* score after the attack. LLaDA may or may not
  do the same: read some of its 100% texts before using that budget.
- **p-value methods:** the mean score change is in p-value units. It saturates near 0, and Unbiased's p-value is a
  bound that can reach 10, so a few texts dominate its mean. ASR is not affected by this.
- **Testing is incomplete.** A CPU run with small models (OPT-125m, distilroberta, GPT-2), 1 text per method,
  4 human texts and 3 budgets, completed all 5 steps for KGW, Unigram, DiPmark, Unbiased, SynthID, EXPEdit and
  ITSEdit. It shows that the code runs, not that the numbers are right. EXPEdit and ITSEdit used 10 null keys.
  **SIR** and **SemStamp** were skipped as slow on CPU: SIR generated 2 texts in an earlier test; SemStamp was
  never seen to finish one. The pinned versions (Python 3.11,
  torch 2.5.1) were then tried the same way on KGW, Unbiased, SynthID, EXPEdit and ITSEdit, on CPU.
  LLaDA (apart from its tokenizer), OPT-1.3B, Mistral, GPU, SLURM and `setup.sh` as a
  whole were never run.
