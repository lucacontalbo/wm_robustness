# Informed retrievers: what changed from the original methods

All five are used only as **retrievers**: each gives a score to every token of a watermarked test text, and our
attack edits the highest-scored tokens first, with our budgets, settings and token chooser. None of them edits text.
Defender: always OPT-1.3B + our MarkLLM watermark. Decisions: EXTERNAL.md 53-56.

## Shared
| | Original | Ours |
|---|---|---|
| Output | an attacked (or spoofed) text | one score per OPT token, `out/retrievers/<name>/scores/<NAME>.jsonl`; None = unscored, edited last |
| Training data | each paper's own queries | our watermarked training texts (prompts disjoint from the test ones); SEMSTAMP at most 10,000 (53) |
| Other tokenizers | - | scores go to OPT tokens by character overlap, highest overlapping value (`common.spread`) |
| Context h | SCTS, WS: known to the attacker | the watermarker's h (`common.CONTEXT`): KGW 1, SynthID 4, DIP/Unbiased 5, others 0 (56) |
| Watermarkers | one family each | all nine |

## SCTS (Wu & Chandrasekaran, 2024)
| | Original | Ours |
|---|---|---|
| Use of the test | self color test on candidate positions, then substitutes tokens found green (until the budget) | the test at every position of the unedited text; score 1 if "original green, substitute red", else 0 |
| Substitutes tested (k) | 5 | 1 (time) |
| Context of the phrases | c, known | the watermarker's h (0 for SIR, SEMSTAMP, EXPEdit, ITSEdit: little signal expected) |
| Queried model | aligned chat LLM | OPT-1.3B + our watermark, greedy; SEMSTAMP, EXPEdit, ITSEdit through their own generation (55) |
| Texts | all | resumable; the texts scored so far can be attacked (e.g. the first 50) |

## MIP (Zhang et al., 2024), no-knowledge setting AS2
| | Original | Ours |
|---|---|---|
| Model | their Pyomo MIP, one green list, AS2 flags | same code, unchanged |
| Data | 5,000 watermarked + 5,000 natural texts | 5,000 of our training texts + OPT-1.3B without watermark on the same prompts (as their code) |
| Hyperparameters | their OPT-1.3B, γ 0.25, δ 2, 5,000 entry (0.9, 0.9, 0.99, 0.98) | same, for every watermarker |
| Solver | Gurobi, 500 s per stage, warm start | HiGHS (no license on Leonardo), 1 h per stage, no warm start (54) |
| Output | a green list (for spoofing/removal) | score = 1 if in the green list, else 0, plus 1/(1+w), w their token weight: green first, each part by w |

## Watermark Stealing (Jovanović et al., 2024), setting (B0, D0)
| | Original | Ours |
|---|---|---|
| Base texts | B0: the attacker's own model | Llama-3.1-8B-Instruct (ATTACKER) on the same 30,000 prompts (WS-B0's, 52) |
| Watermarked texts | 30,000 queries | 30,000 training texts (SEMSTAMP 10,000) |
| Scheme / config | main: selfhash (3 previous tokens + self), scrubbing config | selfhash scrubbing config (weights, strength unchanged), with the watermarker's h instead of 3 (`ff-anchored_minhash_prf-<h+1>-True`, used by their code only for h) |
| Use of s* | boosts the paraphraser's (DIPPER) logits | s* itself, from their SpoofedProcessor (full context, strongest single token, empty context), is the token's score; DIPPER not loaded |
| Tokens | T5 (DIPPER) | T5, mapped to OPT |
| Memory | - | grows as 2^h: ~130 GB at h = 5 (DIP, Unbiased: `--mem=200G`) |

## Conditional frequency (Sadasivan et al., 2023)
| | Original | Ours |
|---|---|---|
| Statistic | frequency of each token after each of the 181 most common words, from queries to the watermarked model | count(context, token) / count(context) in the watermarked texts |
| Context | the previous word | the watermarker's h previous tokens (unordered), from WS's counts (same data, same h) |
| Use | spoofing (builds a green list to imitate) | the frequency is the token's score (0 if the context was never seen) |

## B4 (Huang et al., 2025)
| | Original | Ours |
|---|---|---|
| Proxy | gemma-2-2b-it distilled on watermarked texts (their code) | same, per watermarker, on 100,000 training texts (SEMSTAMP 10,000) |
| Use of the proxy | inside the attack's sampling distribution (Eq. 4) | score = log P_proxy − log P_gemma-2-2b-it per token: what distillation raised |
| Input | prompt + response | the text alone, with `<bos>` (as the proxy was trained); fp32 |

## Changes to existing code
| File | Change | Effect on existing runs |
|---|---|---|
| `common.py` | `INFORMED` list; `spread` moved here from `retrievers.py`; `CONTEXT` moved here from `watermarks.py` (re-exported there) | none |
| `run_attack.py` | reads informed scores; attacks only the texts scored | none (byte-identical outputs checked) |
| `external/ext.py` | SEMSTAMP training texts capped at 10,000 | SEMSTAMP only |
| `external/ws.py` | `learn()` split out; optional `h` | none (WS attack: identical config/query files checked) |
| `external/scts.py` | functions importable; own generation for EXPEdit/ITSEdit | none (SCTS on KGW: byte-identical checked) |
| `slurm/external.sbatch` | `scores <name>` stage | none |
| `attack.py` | `vocabulary_map()` split out of `TokenChooser` | none (byte-identical checked) |

## Token choosers: what changed from the original methods
Substitution only; positions from any retriever; each substitute decided once on the original text. Where a method
gives no substitute, the token stays.

| Chooser | Original | Ours |
|---|---|---|
| `mip-greedy`, `mip-gumbel` | replace the tokens in the stolen green list by a red GloVe neighbour: the nearest, or the ones with the lowest OPT-1.3B loss | same candidates and settings (with their option that leaves stop words and words of 1-2 characters), at the retriever's positions; the original token is excluded |
| `scts` | first of 5 substitutes that tests red, left to right, each test seeing the earlier edits | k = 1, on the original text; same tests as the SCTS retriever (its scores are reused) |
| `b4` | beam search of gemma-2-2b-it paraphrasing the text, pushed away from the proxy | one token per position, the most likely by the same rule, gemma-2-2b-it only continuing the left context; OPT tokens only |
| `ws` | s* subtracted from DIPPER's logits; ratios below 1 set to 0 | no language model: lowest raw ratio in the selfhash mix, among tokens seen at least twice in the base texts. Ties (ratio 0 is common): a random one |
