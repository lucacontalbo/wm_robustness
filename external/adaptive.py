"""Adaptive attack (Diaa et al., "Optimizing Adaptive Attacks against Watermarks"), with the authors' MarkLLM fork.
Run with the `adaptive` environment: data on 2 GPUs (provider and paraphraser on the first, judge on the
second), train and attack on 1 (their 4-GPU batch of 32 kept with 4 accumulation steps).

python external/adaptive.py data KGW      -> surrogate texts + paraphrases + ratings (their pipeline)
python external/adaptive.py train KGW     -> DPO-trained paraphraser in out/external/Adaptive/work/KGW/model
python external/adaptive.py attack KGW    -> out/external/Adaptive/attacked/KGW.jsonl

As in their paper, the attacker does not know the key: it watermarks its own texts (their MarkMyWords training
prompts, 30 per key instead of their 296, by decision: a tenth of the data) with 32 surrogate keys (10, 20,
..., 320, as in their preprocess_dpo.py), paraphrases each
8 times, rates the paraphrases, and trains with DPO on (good evading paraphrase, bad one) pairs. Provider,
paraphraser and judge are all ATTACKER (their provider is the same model). Changes to their scripts:
  - their main() is re-written here only to loop over surrogate keys for every method: their own code changes the
    key only for KGW/Unigram ("hash_key"); for the others it would use the default key, which is also ours.
    SynthID gets 30 seeded keys; SIR, whose secret is its random token mapping, a seeded mapping per key.
  - the judge is their local LLMTextRater ("llm_judge", commented out in their code) instead of GPT-4o-mini.
  - the paraphraser list is ATTACKER only, instead of Qwen2.5-3B and Llama-3.2-3B.
DPO settings are those of their trainer_runner.sh (LoRA r=32, alpha=16, lr 5e-4, 1 epoch, ...), without wandb.
SEMSTAMP is not in their fork: external/setup.sh adds our MarkLLM's SemStamp (with our fix) to it, and a surrogate
key replaces its secret prime_P. Its generation (sentence-level rejection sampling) is slow.
"""
import json
import os
import random
import sys
from pathlib import Path

from ext import ATTACKER, REPOS, ROOT, SEED, run, save, todo, work_dir

os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / ".cache" / "tiktoken")   # their oracle.py loads GPT-4's tokenizer at import

mode, name = sys.argv[1], sys.argv[2]
repo = REPOS / "Adaptive-MarkLLM"
work = work_dir("Adaptive", name)
results = work / "results"
results.mkdir(exist_ok=True)
KEYS = list(range(10, 330, 10))
SAMPLES = 30                 # prompts per key; their default is 296
os.chdir(repo)
sys.path.insert(0, str(repo))


def set_surrogate_key(key):
    """Write the surrogate key into their config file (they edit the same file in their main())."""
    path = repo / "config" / f"{name}.json"
    config = json.loads(path.read_text())
    if "hash_key" in config:
        config["hash_key"] = key
    elif "key" in config:
        config["key"] = key
    elif "keys" in config:                                   # SynthID: 30 keys
        config["keys"] = random.Random(key).sample(range(1000), len(config["keys"]))
    elif "mapping_name" in config:                           # SIR: its secret is the random token mapping
        mapping = work / f"sir_mapping_{key}.json"           # same format as their _get_mapping writes
        rng = random.Random(key)
        mapping.write_text(json.dumps([rng.randint(0, config["scale_dimension"] - 1) for _ in range(128256)]))
        config["mapping_name"] = str(mapping)
    elif "prime_P" in config:                                # SEMSTAMP: its key seeds the region partition
        config["prime_P"] = random.Random(key).randrange(10**7, 10**8)
    else:
        sys.exit(f"{name}: no key in their config")
    path.write_text(json.dumps(config, indent=4))
    return str(path)


if __name__ != "__main__":     # a process started by their paraphraser (spawn) loads this file again: do nothing
    pass
elif mode == "data":
    import torch
    from evaluation.dataset import MarkMyWordsDataset
    from evaluation.examples import assess_overall as ao
    from evaluation.tools.text_quality_analyzer import LLMTextRater
    from evaluation.utils import ModelConfig, ModelLoader, _load_tokenizer
    from utils.transformers_config import TransformersConfig

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]

    def rating_metrics(_devices):                            # their commented-out local judge
        return {"llm_judge": LLMTextRater(**ModelLoader.from_name(ATTACKER, device=devices[-1]), device=devices[-1],
                                          cot=False, max_new_tokens=ao.MAX_NEW_TOKENS, do_sample=False,
                                          top_p=None, temperature=None)}

    servers = []                                              # paraphraser processes, stopped after each key

    def paraphrasers(_devices):
        model = ao.RobustnessPipelineFactory._create_paraphraser(ATTACKER, devices[0],
                                                                 num_return_sequences=ao.NUM_PARAPHRASES)
        servers.append(model)
        return {f"Paraphrase({ATTACKER})": [model]}

    ao.RobustnessPipelineFactory._create_rating_metrics = staticmethod(rating_metrics)
    ao.RobustnessPipelineFactory._create_base_paraphrase_sequences = staticmethod(paraphrasers)
    factory = ao.RobustnessPipelineFactory(devices)
    provider = ModelConfig(model_name=ATTACKER, device=devices[0])
    provider_model, provider_tokenizer = ModelLoader(provider).load()
    dataset = MarkMyWordsDataset(provider_tokenizer, max_samples=SAMPLES, dataset="train")

    for key in KEYS:
        generated, edited = results / f"{name}_finaleval{key}.tsv", results / f"{name}_edit{key}.tsv"
        if edited.exists():
            continue
        config_path = set_surrogate_key(key)

        def watermark_args(model, tokenizer):
            return {"algorithm_name": name, "algorithm_config": config_path,
                    "transformers_config": TransformersConfig(
                        model=model, tokenizer=tokenizer, vocab_size=len(tokenizer), device=provider.device,
                        max_new_tokens=provider.max_new_tokens, do_sample=provider.do_sample)}

        if not generated.exists():
            factory.create_pipeline(dataset, "generate_only", str(generated)).evaluate(
                watermark_args(provider_model, provider_tokenizer))
        pipeline = factory.create_pipeline(dataset, "base_paraphrase", str(edited))
        pipeline.edit_expansion = len(pipeline.config.edit_sequences) * ao.NUM_PARAPHRASES
        pipeline.add_edits(str(generated), watermark_args(None, _load_tokenizer(ATTACKER)))
        for server in servers:                               # its paraphrases are saved: free its GPU memory
            server.join()
            server.manager.shutdown()
        servers.clear()
        del pipeline

elif mode == "train":
    sys.path.insert(0, str(repo / "scripts"))
    from preprocess_dpo import create_dpo_dataset
    create_dpo_dataset([str(results / f"{name}_edit{key}.tsv") for key in KEYS], str(work / "dpo_data"), ATTACKER)
    run([Path(sys.executable).parent / "accelerate", "launch", "--num_processes", 1, "scripts/dpo_train.py",
         f"--dataset_name={work / 'dpo_data'}", f"--model_name_or_path={ATTACKER}",
         "--per_device_train_batch_size", 8, "--learning_rate", 5e-4, "--gradient_accumulation_steps", 4,
         "--logging_steps", 1, "--eval_steps", 50, f"--output_dir={work / 'model'}", "--warmup_ratio", 0.4,
         "--report_to", "none", "--num_train_epochs", 1, "--seed", 42, "--overwrite_output_dir",
         "--logging_first_step", "--no_remove_unused_columns", "--use_peft", "--lora_r=32", "--lora_alpha=16",
         "--gradient_checkpointing=true", "--max_length=1024", "--max_prompt_length=768", "--bf16",
         "--eval_strategy=steps", "--save_strategy=steps", "--save_steps=50"],
        cwd=repo, PYTHONPATH=repo)

elif mode == "attack":
    import torch
    from evaluation.examples import assess_overall as ao
    torch.manual_seed(SEED)
    paraphraser = ao.RobustnessPipelineFactory._create_paraphraser(str(work / "model"), "cuda:0")   # as in their eval
    rows = todo("Adaptive", name)
    for i in range(0, len(rows), 16):                        # their batch size
        batch = rows[i:i + 16]
        for row, text in zip(batch, paraphraser.edit_batch([r["watermarked"] for r in batch])):
            save("Adaptive", name, row, text)
    paraphraser.join()
