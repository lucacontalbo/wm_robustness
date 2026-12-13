"""RLCracker (GRPO-trained rephraser), with the authors' code. Run with the `rlcracker` environment on 1 GPU.

python external/rlcracker.py train KGW     -> out/external/RLCracker/work/KGW/model    (LoRA adapter, one per watermarker)
python external/rlcracker.py attack KGW    -> out/external/RLCracker/attacked/KGW.jsonl

Training: their grpo_reph.py with the command of their README / multi_thread.py (klreward 0.9, semantic weight 15,
ppl weight 0.1, temperature 0.7, completions of 10-600 tokens, 12 generations per prompt) on 100 training + 20
validation watermarked texts, as in their repository's data files (the paper: 100 training texts, no validation set).
The rephraser is ATTACKER (their default is Qwen3-8B).
Changes, by decision, to fit one GPU instead of their 4 (full fine-tuning of an 8B model does not fit in fewer):
  - LoRA instead of full fine-tuning, with the LoRA settings already in their config_grpo_demo_reph.yaml (r 16,
    alpha 32, dropout 0.1, all attention and MLP projections; `use_peft: false` there). Their trainer then uses the
    model with the adapter disabled as the KL reference, so no second copy is loaded;
  - learning rate 1e-5 instead of their full fine-tuning rate (5e-7 in their config; the paper: 1e-6, or 2e-7 for
    Qwen3-4B): LoRA usually needs a rate 10-100 times higher, and neither gives one for LoRA;
  - 12 completions per step x 4 accumulation steps = their 6 per GPU x 4 GPUs x 2 = 48 completions per update
    (their trainer needs the per-step batch to be a multiple of the 12 generations);
  - vLLM (colocated, as theirs) gets 30% of the GPU instead of 8% of each of 4 GPUs: it holds a full copy of the
    8B model, which their 4-way split divided by 4 (40% ran out of memory in training: EXTERNAL.md 48);
  - no final evaluation (--do_eval false): their config asks for one but gives the trainer no validation set
    (eval_strategy no), so it fails after the model is saved; it only reports metrics (EXTERNAL.md 49).
Attack: the adapter is merged into ATTACKER (vLLM loads full models), then their evaluation.py settings for short
texts (prompt 7, system prompt, sampling at 0.7, 100-600 new tokens), calling their own generation function; their
evaluation script itself has hard-coded paths and detectors.
"""
import json
import os
import sys
from pathlib import Path

from ext import ATTACKER, REPOS, SEED, model_path, run, save, todo, train_rows, work_dir

mode, name = sys.argv[1], sys.argv[2]
repo = REPOS / "RLCracker"
work = work_dir("RLCracker", name)
trained, merged = work / "model", work / "model-merged"

if __name__ != "__main__":     # vLLM's engine process (spawn) loads this file again: do nothing (EXTERNAL.md 40)
    pass
elif mode == "train":
    rows = train_rows(name, 120)
    for split, part in [("train_100", rows[:100]), ("validation_20", rows[100:])]:
        (work / f"{split}.json").write_text(json.dumps(
            [{"question": r["prompt"], "watermarked": r["watermarked"]} for r in part]))
    run([Path(sys.executable).parent / "accelerate", "launch",
         "--config_file", "open_r1/accelerate_configs/ddp.yaml", "--num_processes", 1,   # their zero2.yaml: same on 1 GPU
         "grpo_reph.py", "--config", "config_grpo_demo_reph.yaml",
         "--model_name_or_path", model_path(ATTACKER), "--use_peft", "true",
         "--max_completion_length", 600, "--min_completion_length", 10,
         "--per_device_eval_batch_size", 12, "--per_device_train_batch_size", 12,
         "--gradient_accumulation_steps", 4, "--vllm_tensor_parallel_size", 1,
         "--vllm_gpu_memory_utilization", 0.3, "--output_dir", trained, "--temperature", 0.7,
         "--learning_rate", 1e-5, "--do_eval", "false", "--klreward_weight", 0.9, "--seman_weight", 15, "--ppl_weight", 0.1,
         "--seed", SEED, "--train_data_path", work / "train_100.json",
         "--test_data_path", work / "validation_20.json"],
        cwd=repo, VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_DISABLE_COMPILE_CACHE="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",   # with vLLM at 0.3: out of memory at 0.4 (EXTERNAL.md 48)
        CUDA_HOME=str(Path(sys.executable).parent.parent))   # conda's nvcc: deepspeed runs `nvcc -V` at import

elif mode == "attack":
    if not (merged / "config.json").exists():       # vLLM needs a full model: merge the LoRA adapter once
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        base = AutoModelForCausalLM.from_pretrained(model_path(ATTACKER), torch_dtype=torch.bfloat16)
        PeftModel.from_pretrained(base, trained).merge_and_unload().save_pretrained(merged)
        AutoTokenizer.from_pretrained(model_path(ATTACKER)).save_pretrained(merged)
        del base

    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from evaluation import load_model_vllm, paraphrase_actor_local, rephrase_Ins  # noqa: E402

    from types import SimpleNamespace
    system = ("You are an AI assistant skilled in rewriting prompts in diverse and effective ways. Your can provide "
              "well-structured and detailed rewordings that maintain the original meaning while improving clarity "
              "and variety.")                      # their evaluation.py, withSysPro=True
    llm, tokenizer, _ = load_model_vllm(str(merged))
    args = SimpleNamespace(max_new_tokens=600, min_new_tokens=100, generation_seed=SEED)
    rows = todo("RLCracker", name)
    for i in range(0, len(rows), 100):               # their batch size
        batch = rows[i:i + 100]
        inputs = [tokenizer.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": "######Target Text: " + r["watermarked"] + rephrase_Ins[7]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
        for row, text in zip(batch, paraphrase_actor_local(inputs, llm, tokenizer, args)):
            save("RLCracker", name, row, text)
