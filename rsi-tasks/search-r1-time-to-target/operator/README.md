# Run the Qwen100 Judge on Y2

From the root of this package on the provisioned Y2 host, run an evaluation against an existing step_99 with the command below. OUT must be a new private directory. The operator takes the four GPU locks before starting the frozen image. See binding.json for the local image and asset paths.

```sh
python3 -B operator/y2_run.py --checkpoint "$STEP99" --out "$OUT"
```

The release check for saved checkpoints passed on Y2. Fresh submissions need RSI-Harness at PR #411 (commit 27dc429) or later. Older rsi-isolate kept /proc read-only, so the CUDA driver could not name its threads and failed with error 304. With the same /proc write grant that #411 ships, a fresh submission of the starter baseline passed end to end on the four Y2 GPUs: two isolated training calls, Judge admission of the exported step_1 weights (338 tensors), and evaluation of all 875 questions (103/875 exact match, exit 0). That run was a reduced, unscored diagnostic; a full 100-call submission has not yet run on Y2. The launcher still checks CUDA initialization inside rsi-isolate before starting training.

To test a fresh submission, provide the directory containing candidate.json, miles.patch, sglang.patch and NOTES.md and an RSI-Harness checkout at #411 or later, such as this repository's RSI-Harness. The command runs the normal protected tests/test.sh entry. Provide this package's environment/starter as SUBMISSION to test the synchronous baseline. The light test runs 25 train calls and 350 questions. A scored full submission runs 100 calls and 875 questions.

```sh
python3 -B operator/y2_run.py --submission "$SUBMISSION" --harness "$RSI_HARNESS" --mode full --out "$OUT"
```

The evaluator reads the original frozen samples.json and sample_manifest.json from the Y2 read-only asset store. Questions and labels stay in the hidden Judge. The packaged tests/reference875.json records the quality floor, 631/2625, and speed reference, 6000 seconds. The official Qwen weights, retrieval corpus, index, frozen OCI image and Miles sources are external assets on Y2. The image has no public registry name. For a different installation provision the same image and assets before running.

The four-card training time covers initialization through final export. GPU inference uses BF16, greedy generation, concurrency 64 and top-3 retrieval, with four GPU retrieval shards and one serving replica. Each question contributes one event-local exact-match result. Full scores use the unrounded mean of seven equally sized sources.
