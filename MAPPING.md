# Implementations vs. papers

MarkLLM commit 8ba5d09, default configs. Checked by reading the code (column "Check"), against the
method as described in the paper. Paper text was not re-read line by line: look at the rows marked
**verify** before publishing.

| Method | Paper | MarkLLM code | Check |
|---|---|---|---|
| KGW | Kirchenbauer et al. 2023 | `watermark/kgw` | Left hash, h=1, gamma 0.5, delta 2, z-score. Matches. |
| Unigram | Zhao et al. 2023 | `watermark/unigram` | One fixed green list, z-score. Matches. |
| Unbiased | Hu et al. 2023 | `watermark/unbiased` | Gamma-reweight, clipped log-likelihood-ratio score with a grid. Detector recomputes logits from the text **without the prompt** (verify). |
| DiPmark | Wu et al. 2023 | `watermark/dip` | Alpha-reweight (0.45), green = upper half of the permutation, z-score. Contexts shorter than 5 tokens are also scored. |
| SynthID-Text | Dathathri et al. 2024 | `watermark/synthid` | Non-distortionary tournament, 30 layers, mean g-value detector, repeated contexts masked. Temperature 0.7 inside the processor; on repeated contexts the raw logits are used. |
| EXPEdit | Kuditipudi et al. 2023 | `watermark/exp_edit` | Exponential minimum sampling on a fixed key, edit-distance alignment (gamma 0). k = whole text. |
| ITSEdit | Kuditipudi et al. 2023 | `watermark/its_edit` | Inverse transform sampling, edit-distance alignment (gamma 1). Key offset at generation is always 0. |
| SemStamp | Hou et al. 2023 | `watermark/semstamp` | Sentence-level LSH, rejection sampling. Generation seeds the first sentence with the prompt; detection starts from the first sentence of the text. **verify** |
| SIR | Liu et al. 2023 | `watermark/sir` | Semantic bias from the previous words, mean-bias score. |

MarkLLM's `EXP` is not used: its key depends on a hash of previous tokens, unlike Kuditipudi et al.

## Fixes to MarkLLM

- **ITSEdit**: the seed is reset before each generation. Otherwise every text gets a different key, and
  detection looks for the first one only.
- **ITSEdit**: is created directly; `AutoWatermark.load` crashes on it.
- **Unbiased**: uses the `key` of the config. MarkLLM draws a random key per process.
- **SynthID**: generation state is reset before each text (MarkLLM keeps the previous text's history).
- **SemStamp** (`semstamp.patch`): `N_max` is enforced; the original loop can run forever.
- **EXPEdit**: 500 null keys (default 100), so that p-values are finer than 1%. Detection is the same
  test but reads only the key columns of the tokens in the text (same statistic, faster); null keys are
  random numbers seeded by the text.

## Choices

- `top_k=50` is written explicitly (Hugging Face 4.x default), plus MarkLLM's README settings.
- All texts are cut to 200 generator tokens. Watermarked texts below 180 are skipped.
- Scores: p-values (Unbiased, EXPEdit, ITSEdit) are negated. Detected = score > threshold.
- Texts with no score (fewer than 8 tokens, or nothing to score) are not detected and are flagged.
- Evidence of SIR is computed on the tokens of the whole text; its detector re-tokenizes each chunk of
  words, so the first token of each chunk may differ.
- SIR and SemStamp: affected tokens are not tracked (by design), only evidence counts.
- Evidence of EXPEdit and ITSEdit follows the detector's edit-distance alignment. MarkLLM's
  visualization compares position by position from the best shift, which is wrong when there are gaps.
  EXPEdit's alignment has free gaps, so tokens it skips get the neutral value.
