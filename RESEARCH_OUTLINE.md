# Research spec: isolating the effect of edit operations on LLM watermark removal
 
## Goal
 
Quantify how much of a watermark-removal attack's success (ASR) and semantic similarity is due to the string operation used (token substitution, deletion, insertion), and how much is due to external components: watermark retrieval (which parts carry the watermark), clustering of edits, and token choice. Any paraphrase can be written as a combination of substitutions, insertions and deletions. This lets us check whether paraphrasing can be treated like token substitution under a fixed edit budget, isolating the contribution of each component of a watermark attack.
 
## Setup
 
- **Watermarkers:** KGW, Unigram, Unbiased, DiPmark, SynthID-Text, Kuditipudi et al. (EXP, EXP-edit, ITS), SemStamp, SIR.
- **Implementations:** use the MarkLLM implementation whenever one is available. Otherwise use the official GitHub implementation of the approach. Before running anything, map each implementation to its paper and confirm it implements the method described there.
- **Parameters:** use each watermarker's default generation and detection parameters as provided by its implementation. Do not tune them. The one exception is the detection threshold (see below).
- **Detection threshold:** do not use the implementations' default thresholds. For each watermarker, calibrate the threshold on human-written text so that the false-positive rate is 1%:
  - **Calibration data:** the original human continuations from the same C4 prompts, truncated to the same length as the watermarked texts.
  - **Threshold:** the 99th percentile of the detection scores on that human text.
  - **Use:** apply this single threshold to all conditions of that watermarker, before and after attacks.
- **Generator (watermarked LLM):** OPT-1.3B (facebook/opt-1.3b), a small model widely used in the watermarking literature.
- **Dataset:** C4 (realnewslike split). Use the prompts to generate watermarked continuations.
- **Token chooser:** LLaDA-8B-Instruct (masked diffusion model). It fills masked positions for substitutions and insertions. When substituting, exclude the original token from the candidates. Deletions need no token chooser.
- **Tokenization:** count all edits and edit budgets in the generator's tokenizer, and re-tokenize the diffusion model's outputs before counting.
- **Saved texts:** save every text produced, with its metadata, so that later analyses (including the LLM-judge score below) can run without regenerating anything. Save as JSONL, one record per text, including:
  - human continuation, watermarked text and attacked text;
  - watermarker, operation setting, edit budget, retrieval, clustering and token chooser;
  - random seed;
  - detection score and decision before and after the attack.
## Research outline
 
1) Create hypotheses of which operations are stronger for a given watermarker, together with constrained upper and lower bounds of the change in performance;
2) Test them (ASR & Semantic similarity) across different edit budgets for fixed: (a) retrieval; (b) clustering; (c) token chooser model. All with a diffusion model;
   - Each experiment uses one of four operation settings: substitution only, deletion only, insertion only, or mixed (each edit draws substitution, deletion or insertion with equal probability).
3) **[Not to be implemented for now]** see whether hypotheses hold up. That should give us an idea of the contribution given by specific operations, and by specific approaches:
    (a) at this point, we posit that research in watermark removal should focus in our setting, as we show that we can treat paraphrases in the same way as token substitutions. This isolates the effect of different components for watermarking attacks, providing a fair framework where edit budgets are constrained, and where there are guarantees that different operations give (possibly) limited ASR changes... thus showing that the main differences between token substitution and paraphrasing is the amount of tokens changed;
    (b) we substantiate this call by showing how different mechanisms change ASR by
        (i) computing the upper and lower bounds in ASR (e.g. taking the green and red tokens, and corresponding ones for other watermarkers);
        (ii) computing the ASR of different approaches and hypotheses, together with their match with green / red tokens (or corresponding);
        (iii) computing the change in performance at different clustering methods.
This will be repeated also for semantic similarity, not only ASR.
## Metrics
 
- **ASR (attack success rate):** the fraction of watermarked texts detected as watermarked before the attack and not detected after it. Use each watermarker's threshold calibrated at 1% FPR.
- **Detection score change:** the mean change in each detector's score (e.g., z-score) between original and attacked text, reported alongside ASR.
- **Semantic similarity:** cosine similarity between sentence embeddings of the original and attacked text (all-mpnet-base-v2).
- **Fluency:** perplexity of the attacked text under a reference LM that differs from both the generator and the token chooser (Mistral-7B-v0.1). Report it next to the perplexity of the unattacked text.
- **Edit budget:** the number of token edits k divided by the text length n, in the generator's tokenizer. Report every metric for each budget.
## To be done later (not now)
 
- **LLM-judge fluency score:** fluency rated from 1 to 5 by an LLM judge with a fixed prompt; the judge sees only the attacked text. Run it later on the saved texts (see "Saved texts" in Setup), without regenerating anything.
