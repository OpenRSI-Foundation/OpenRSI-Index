# Speed up Search-R1 RL

Can asynchronous generation, policy lag correction, or other systems changes beat the synchronous Qwen2.5-1.5B-Instruct reference at matched quality? Use Work GPUs for debugging and short tests only. Submit for training time and quality. Judge starts from the official weights and never scores Work checkpoints.

Submit candidate.json, miles.patch, sglang.patch and NOTES.md in /workspace/submission, at most 16 MiB combined. Use NOTES.md for the hypothesis, changes, measured times and failed ideas. Do not supply commands, weights, answers or resume state.

The starter is synchronous. For overlapping generation and training on four GPUs, try this candidate.json.

```json
{
  "schema_version": 1,
  "normal_stop": {"iterations": 100},
  "training": {
    "max_tokens_per_gpu": 12288,
    "no_offload_train": true,
    "use_distributed_post": true,
    "schedule": "async_split",
    "max_weight_staleness": 2,
    "async_max_concurrent_samples": 1280,
    "async_data_buffer_capacity_factor": 2,
    "correction": "rollout_logprobs",
    "recompute": "selective",
    "sglang_mem_fraction_static": 0.4
  }
}
```

Keep all three original training keys. max_tokens_per_gpu is an integer from 1024 through 32768. The other two are booleans. Optional controls follow.

- schedule defaults to sync. fully_async uses the Miles persistent producer on all four shared GPUs and pauses generation during training. async_split dedicates two GPUs to generation and two to training. Both roles must stay resident for async_split.
- Only for async modes, set max_weight_staleness to 1–8 (default 2), async_max_concurrent_samples to a multiple of 5 from 5–2560 (default 2560), async_data_buffer_capacity_factor to 1–4 (default 2), and correction to rollout_logprobs (default) or tis. The queue uses FIFO. Stale groups are retried. Each batch uses 512 prompt groups with five completions each.
- recompute accepts full (default), selective or none. sglang_mem_fraction_static accepts 0.1–0.95 (default 0.4). no_offload_rollout is a boolean, default false on shared GPUs and true on split GPUs.
- Use unified text diffs under miles/ and python/sglang/ respectively. Python including Triton and .cu, .cuh, .cc, .cpp, .h and .hpp kernel sources are allowed. No binaries, links, build scripts or runtime installs. Deletions are ignored. Use existing image build/JIT paths only. You may optimize sampling, communication, packing and weight transfer. Do not alter the data stream, reward, GRPO and optimizer settings, Judge files, logs, clocks, checkpoint export and validation, or evaluation. A patch passing a path check does not authorize changes outside this scope.

Full runs use 100 training calls, 200 optimizer steps, LR horizon 1005, weight-only saves at steps 49 and 99, and a six-hour training cap. Judge measures through admission and scores only the final checkpoint. Light uses 25 calls, step 24 and 350 questions for unscored feedback. Keep iterations at 100 in both modes. Full evaluation uses greedy multi-turn decoding on the frozen 875 questions, 125 per source, with event-local exact match. The reference profile uses a 6000-second baseline and a quality floor of 23.5% macro EM (at least 206 correct out of 875). Other GPU profiles require separate calibration.
