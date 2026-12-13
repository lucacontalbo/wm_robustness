"""B4 (Huang et al., NAACL 2025), black-box scrubbing, with the authors' attack code. Its proxy P_w of the
watermarked distribution is trained with Gu et al.'s sampling-based watermark distillation (watermark-learnability,
the code B4's checkpoint name refers to). Run with the `b4` environment, on every watermarker: the method uses no
watermark internals (the paper only attacks KGW and Unigram among ours; the others are added by decision).

python external/b4.py train KGW     (1 GPU)   -> out/external/B4/work/KGW/gemma-2-2b-it-distilled
python external/b4.py attack KGW    (1 GPU)   -> out/external/B4/attacked/KGW.jsonl

Models: gemma-2-2b-it as paraphraser P_f, as the original of P_w and as the student distilled into P_w, as in their
attack.sh and released checkpoint (an exception to "Llama-3.1-8B-Instruct everywhere", by decision).

train: Gu et al.'s train_sampling_distill.py with the arguments of their scripts/train/train_llama_sampling_distill.sh
(batch 128: theirs is 8 x 4 GPUs x 4 accumulation, here 4 x 1 GPU x 32 (8 runs out of GPU memory), with gradient checkpointing; lr 1e-5
cosine, 500 warmup steps, blocks of 256 tokens, grouped texts, bf16), which match B4's paper (App. C: batch 128,
lr 1e-5 cosine, 500 warmup steps, 256 tokens), except
the epochs: the paper's 5, keeping the epoch with the best validation loss (5% of the texts held out, Gu's default
split). Data: N_TRAIN of our watermarked training texts (OPT-1.3B + our watermark, prompts disjoint from the test
ones), text only, as in Gu's train files; N_TRAIN = 100,000, by decision: the paper uses 200,000 (Sec. 4.3.3) but
reports that 100,000 is also enough (Table 3).
Two settings outside the method (EXTERNAL.md 38): the model config is a copy with use_cache false (transformers
4.45 builds a float32 generation cache for Gemma-2 during the validation loss, which fails under bf16; the loss does
not use a cache), and checkpoints keep only the weights (--save_only_model: 10.5 GB instead of 31 GB with Adam's
state). A run takes about 9 h, so it is not resumed: if one stops, delete gemma-2-2b-it-distilled and run again.
The checkpoint folders are deleted at the end; the best epoch is in gemma-2-2b-it-distilled itself.

attack: their bi_contrastive_paraphrase, unchanged (10 beams, 300 new tokens; batch 16 instead of
attack.sh's 32, for one GPU: beam search results do not depend on it), with the
paper's settings where they differ from attack.sh: instruction 1 of the paper (prompt 3 in their code; attack.sh
uses 4) and the closed-form solution (Eq. 2; attack.sh uses a fixed coefficient), with epsilon 1.0, the value of
attack.sh's kl_threshold (the paper sweeps epsilon and gives no single default).
"""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from ext import REPOS, ROOT, model_path, run, save, todo, train_rows, work_dir

stage, name = sys.argv[1], sys.argv[2]
MODEL = "google/gemma-2-2b-it"
N_TRAIN, BATCH, PROMPT_ID, EPSILON = 100_000, 16, 3, 1.0   # batch 16 (theirs 32): one GPU
work = work_dir("B4", name)
distilled = work / "gemma-2-2b-it-distilled"   # their code chooses fp16 when "gemma" is in the path

if stage == "train":
    data = work / "train.json"
    if not data.exists():
        data.write_text("\n".join(json.dumps({"text": r["watermarked"]}) for r in train_rows(name, N_TRAIN)))
    (work / "watermark_config.json").write_text(json.dumps({"type": name, "source": "MarkLLM config/" + name}))  # only copied
    config = work / "gemma_config"               # gemma's config with use_cache false (see above)
    config.mkdir(exist_ok=True)
    (config / "config.json").write_text(json.dumps(
        {**json.loads((Path(model_path(MODEL)) / "config.json").read_text()), "use_cache": False}))
    run([Path(sys.executable).parent / "torchrun", "--nproc_per_node=1", "--master_port=29511",
         "train_sampling_distill.py",
         "--model_name_or_path", model_path(MODEL), "--train_file", data,
         "--watermark_config_file", work / "watermark_config.json", "--config_name", config,
         "--per_device_train_batch_size", 4, "--gradient_accumulation_steps", 32, "--per_device_eval_batch_size", 4, "--do_train",
         "--gradient_checkpointing", "True",
         "--logging_steps", 1, "--output_dir", distilled, "--learning_rate", "1e-5",
         "--lr_scheduler_type", "cosine", "--warmup_steps", 500, "--block_size", 256, "--num_train_epochs", 5,
         "--do_eval", "--eval_strategy", "epoch", "--save_strategy", "epoch", "--save_total_limit", 1, "--save_only_model", "True",
         "--load_best_model_at_end", "True", "--metric_for_best_model", "eval_loss", "--group_texts", "True",
         "--tf32", "True", "--bf16", "True", "--report_to", "none"],
        cwd=REPOS / "watermark-learnability")
    for checkpoint in distilled.glob("checkpoint-*"):   # the final (best) model is saved in distilled itself
        shutil.rmtree(checkpoint)

elif stage == "attack":
    import os
    repo = REPOS / "B4-watermark-attack"
    sys.path.insert(0, str(repo))
    os.chdir(repo)                      # their processor writes debug tensors to .runtime/ on failure
    os.makedirs(".runtime", exist_ok=True)
    sys.path = [p for p in sys.path if p != str(ROOT)]   # our attack.py would shadow their attack/ folder (EXTERNAL.md 47)
    from attack.contra import bi_contrastive_paraphrase  # noqa: E402

    args = SimpleNamespace(debug=False, paraphrase_model=model_path(MODEL), amateur_model=str(distilled),
                           origin_model=model_path(MODEL), prompt_id=PROMPT_ID, closed_form=True,
                           kl_threshold=EPSILON, coef=1.0, batch_size=BATCH)
    rows = todo("B4", name)
    outputs = bi_contrastive_paraphrase(args, [r["watermarked"] for r in rows])   # all texts; stops early on error
    for row, text in zip(rows, outputs):
        save("B4", name, row, text.strip(), b4_prompt_id=PROMPT_ID, closed_form=True, epsilon=EPSILON,
             proxy=str(distilled))
    if len(outputs) < len(rows):
        sys.exit(f"B4 stopped after {len(outputs)} of {len(rows)} texts (see the error above): run again")
else:
    sys.exit("stage must be train or attack")
