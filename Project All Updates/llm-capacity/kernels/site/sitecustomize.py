"""Inject kernels/sparse_penalty.py into vLLM in EVERY process (the engine core is a spawned child process).

Active only when LLMCAP_SPARSE_PENALTY=1 and this directory is on PYTHONPATH; it waits for vLLM's penalty
module to be imported and then swaps apply_penalties, so vLLM itself is not modified on disk.
"""
import importlib.abc
import os
import sys

if os.environ.get("LLMCAP_SPARSE_PENALTY") == "1":
    TARGET = "vllm.v1.sample.ops.penalties"

    class _Patch(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            sys.meta_path.insert(0, self)
            original = spec.loader.exec_module

            def exec_module(module):
                original(module)
                sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
                from kernels.sparse_penalty import apply_penalties_sparse
                module.apply_penalties = apply_penalties_sparse
                print(f"[sparse penalty] patched {TARGET} in pid {os.getpid()}", file=sys.stderr, flush=True)

            spec.loader.exec_module = exec_module
            return spec

    import importlib.util  # noqa: E402
    sys.meta_path.insert(0, _Patch())
