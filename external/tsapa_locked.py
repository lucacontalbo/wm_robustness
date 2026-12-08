"""Runs TSAPA's script (first argument) unchanged, from its repository, with one vLLM generate call at a time.

Their asyncio pipeline attacks 10 texts at once and calls the same vllm.LLM from several threads (run_in_executor;
the first paraphrases of each chunk are not under their semaphore). vLLM's LLM class does not support concurrent
calls: on the GPU it fails with "CUDA error: an illegal memory access". With their default API generator the
concurrency is harmless. The lock only queues the calls: prompts, sampling and the algorithm are unchanged.
"""
import os
import runpy
import sys
import threading

import vllm

lock, generate = threading.Lock(), vllm.LLM.generate


def locked_generate(self, *args, **kwargs):
    with lock:
        return generate(self, *args, **kwargs)


vllm.LLM.generate = locked_generate
sys.argv = sys.argv[1:]                     # as if their script were run directly
sys.path.insert(0, os.getcwd())             # their repository (cwd), as for `python ga_brief_v2.py`
runpy.run_path(sys.argv[0], run_name="__main__")
