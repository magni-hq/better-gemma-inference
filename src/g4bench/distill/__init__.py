"""Self-distillation of the Gemma 4 12B MTP draft (google/gemma-4-12B-it-assistant) on the target's own greedy outputs.

* ``gen.py``   (GPU, ``g4bench modal script``): greedy target responses (vLLM, no speculation) to general chat prompts
  -> token-id shards on the ``g4repro-hf-cache`` Volume (``/cache/distill/data/<tag>``).
* ``train.py`` (GPU): recomputes the frozen target's last hidden state (post final norm, what vLLM feeds the drafter)
  and its last sliding / full layer K/V (what the draft attends to) on the fly, trains the draft with the serving
  recurrence unrolled, evaluates top-1 agreement and simulated chain acceptance, exports a BF16 checkpoint with the
  original keys/config (``/cache/distill/ckpt/<tag>``) that vLLM loads from a local path.
* ``common.py``: Modal-free helpers (paths, shard IO, acceptance simulation).
"""
