"""Runs TSAPA's script (first argument) from its repository, with their vLLM calls batched together, three engine and
concurrency settings raised, and their line 614 fixed. Prompts, sampling parameters and the algorithm are unchanged
(EXTERNAL.md 37, 42, 43, 51).

1. Batched calls. Their asyncio pipeline attacks several texts at once and calls the same vllm.LLM from several
   threads (run_in_executor). vLLM's LLM class does not support concurrent calls (on the GPU: "CUDA error: an illegal
   memory access"). Here one call runs at a time, and it takes every call waiting at that moment: their prompts go to
   vLLM in one generate, each with its own SamplingParams, and each caller gets back its own outputs, in order.
2. Settings made for their API generator or their 32B model on 2 GPUs, which only set how much runs at once:
   - vLLM max_num_seqs 8 -> 256 and max_num_batched_tokens 1920 -> 8192: sequences decoded / tokens prefilled per step;
   - CONCURRENCY_LIMIT 1 -> TEXTS: their semaphore on crossover and mutation calls (an API rate limit);
   - texts attacked at once: 10 -> TEXTS (their pipeline gathers them, then writes them in order).
3. Their line 614 awaits the vLLM generator's paraphrase_batch, a plain function returning a list (TypeError when the
   "catastrophe" step runs). Replaced by the form of their own line 533 for that generator: run it in an executor.
4. Their BERT scoring (batch_calculate_pll) runs in executor threads, one per text chunk: with 50 texts at once, many
   ran on the GPU together and ran out of the memory vLLM leaves. Here one runs at a time (same function and
   arguments, EXTERNAL.md 51).
"""
import os
import sys
import threading
import types

import vllm

TEXTS = 50                                  # texts attacked at once (tsapa.py gives 50 per run)

generate = vllm.LLM.generate
pending, pending_lock, run_lock = [], threading.Lock(), threading.Lock()
pll_lock = threading.Lock()


def one_at_a_time(function, *args):        # 4. their scoring, one call at a time
    with pll_lock:
        return function(*args)


def batched_generate(self, prompts, sampling_params=None, **kwargs):
    request = {"prompts": list(prompts), "params": sampling_params, "outputs": None}
    with pending_lock:
        pending.append(request)
    with run_lock:                          # one generate at a time
        if request["outputs"] is None:      # not served by an earlier call: serve every waiting request
            with pending_lock:
                batch = pending[:]
                pending.clear()
            outputs = generate(self, [p for r in batch for p in r["prompts"]],
                               [r["params"] for r in batch for _ in r["prompts"]], **kwargs)   # in input order
            start = 0
            for r in batch:
                r["outputs"] = outputs[start:start + len(r["prompts"])]
                start += len(r["prompts"])
    return request["outputs"]


vllm.LLM.generate = batched_generate
sys.argv = sys.argv[1:]                     # as if their script were run directly
sys.path.insert(0, os.getcwd())             # their repository (cwd), as for `python ga_brief_v2.py`

source = open(sys.argv[0]).read()
for old, new in [
        ("max_num_batched_tokens=1920, max_num_seqs=8", "max_num_batched_tokens=8192, max_num_seqs=256"),
        ("CONCURRENCY_LIMIT: int = 1", f"CONCURRENCY_LIMIT: int = {TEXTS}"),
        ("for i in range(0, len(samples), 10):", f"for i in range(0, len(samples), {TEXTS}):"),
        ("batch = samples[i:i+10]", f"batch = samples[i:i+{TEXTS}]"),
        ("await self.gen.paraphrase_batch(pop[len(pop)//2:], self.prompts['catastrophe_prompt'])",
         "await asyncio.get_running_loop().run_in_executor(None, self.gen.paraphrase_batch, "
         "pop[len(pop)//2:], self.prompts['catastrophe_prompt'])"),
        ("run_in_executor(None, batch_calculate_pll, cleaned_candidates)",
         "run_in_executor(None, one_at_a_time, batch_calculate_pll, cleaned_candidates)")]:
    assert source.count(old) == 1, f"TSAPA's script changed: {old!r} not found once"
    source = source.replace(old, new)

main = types.ModuleType("__main__")          # run as the main module, as runpy.run_path does
main.__file__ = os.path.abspath(sys.argv[0])
main.one_at_a_time = one_at_a_time
sys.modules["__main__"] = main
exec(compile(source, main.__file__, "exec"), main.__dict__)
