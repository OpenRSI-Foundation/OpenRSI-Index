# Four-GPU operator setup

Copy binding.example.json to an operator-private deployment file. Set the host root, asset paths, four GPU UUIDs, exact GPU model, local immutable OCI image ID, bundled SGLang identifier, library paths, in-image SGLang and Megatron source directories and container retriever prefix. Use the installed Python environment prefix when the virtual environment contains absolute symlinks. Set PINNED_SEARCH_R1_BASE as a build argument when building the Work image. Install RSI-Harness with the UID isolation fix from PR 411 or later. The launcher needs Podman and NVIDIA CDI.

Use one common root for GPU locks on a host. Asset paths may be absolute or relative to root. training_assets contains source_manifest.json, miles/ and data/train_filtered.parquet. eval contains the frozen samples.json and sample_manifest.json. index contains e5_Flat.index and wiki-18.jsonl. The operator alone provisions these read-only assets. The training UID receives a separate read-only copy of train_authority from the protected package.

For shared storage, run the optional conversion once with the retriever Python and set corpus_format to arrow. It checks every row against the original order. Both retrieval phases then use wiki-18.arrow with load_from_disk. The default jsonl loader remains available. Both check FAISS row count. The operator controls retriever_timeout_seconds (default 1800, range 1–3600). Overall training and evaluation clocks still apply.

```sh
python3 operator/prepare_arrow.py "$INDEX_DIR"
python3 -B operator/run.py --binding "$PROFILE" --submission environment/starter \
  --harness "$HARNESS" --mode light --uncalibrated --out "$FRESH_OUT"
```

Pass a fresh private output directory for each invocation. Use --mode full --uncalibrated for measurements on new hardware. Supply --reference PATH instead for scored runs after independent calibration. Match hardware, image ID, SGLang, corpus format and evaluator to the reference. The packaged tests/reference875.json is a historical H100 NVL JSONL reference. Do not relabel it for another deployment. Keep the fixed workload and quality gate. Set measured timing and tie bounds in the new protected reference. No automatic retry. For an operator-only saved-checkpoint evaluation, replace the submission and harness options with --checkpoint PATH pointing at a step_99 under the configured checkpoints directory.

Inspect logs/task-result/feedback.json and logs/private/<nonce>/ under the run output. training.log and retriever.log capture isolated stdout and stderr respectively, including failures. The latter also contains launcher diagnostics. Keep raw logs private. Evaluation logs and predictions stay protected. The Judge writes scalar reward.txt alongside reward.json only when a numeric score exists.
