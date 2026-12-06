"""RLCracker (GRPO-trained rephraser), with the authors' code. Run with the `rlcracker` environment on 4 GPUs.

python external/rlcracker.py train KGW     -> out/external/RLCracker/work/KGW/model    (one rephraser per watermarker)
python external/rlcracker.py attack KGW    -> out/external/RLCracker/attacked/KGW.jsonl

Training: their grpo_reph.py with the command of their README / multi_thread.py (4 GPUs, lr 5e-7,
klreward 0.9, semantic weight 15, ppl weight 0.1, temperature 0.7, completions of 10-600 tokens) on 100
training + 20 validation watermarked texts, as in the paper. The rephraser is ATTACKER (their default is Qwen3-8B).
Attack: their evaluation.py settings for short texts (prompt 7, system prompt, sampling at 0.7, 100-600 new
tokens), calling their own generation function; their evaluation script itself has hard-coded paths and detectors.
"""
import json
import os
import sys
from pathlib import Path

from ext import ATTACKER, REPOS, SEED, model_path, run, save, todo, train_rows, work_dir

mode, name = sys.argv[1], sys.argv[2]
repo = REPOS / "RLCracker"
work = work_dir("RLCracker", name)
trained = work / "model"

if mode == "train":
    rows = train_rows(name, 120)
    for split, part in [("train_100", rows[:100]), ("validation_20", rows[100:])]:
        (work / f"{split}.json").write_text(json.dumps(
            [{"question": r["prompt"], "watermarked": r["watermarked"]} for r in part]))
    gpus = 4
    run([Path(sys.executable).parent / "accelerate", "launch",
         "--config_file", "open_r1/accelerate_configs/zero2.yaml", "--num_processes", gpus,
         "grpo_reph.py", "--config", "config_grpo_demo_reph.yaml",
         "--model_name_or_path", model_path(ATTACKER),
         "--max_completion_length", 600, "--min_completion_length", 10,
         "--per_device_eval_batch_size", 24 // gpus, "--per_device_train_batch_size", 24 // gpus,
         "--gradient_accumulation_steps", 2, "--vllm_tensor_parallel_size", gpus,
         "--vllm_gpu_memory_utilization", 0.08, "--output_dir", trained, "--temperature", 0.7,
         "--learning_rate", 5e-7, "--klreward_weight", 0.9, "--seman_weight", 15, "--ppl_weight", 0.1,
         "--seed", SEED, "--train_data_path", work / "train_100.json",
         "--test_data_path", work / "validation_20.json"],
        cwd=repo, VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_DISABLE_COMPILE_CACHE="1")

elif mode == "attack":
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from evaluation import load_model_vllm, paraphrase_actor_local, rephrase_Ins  # noqa: E402

    from types import SimpleNamespace
    system = ("You are an AI assistant skilled in rewriting prompts in diverse and effective ways. Your can provide "
              "well-structured and detailed rewordings that maintain the original meaning while improving clarity "
              "and variety.")                      # their evaluation.py, withSysPro=True
    llm, tokenizer, _ = load_model_vllm(str(trained))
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
