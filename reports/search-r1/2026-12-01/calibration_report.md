# Search-R1 baseline calibration report

Evidence snapshot: 2026-12-01, prior to the new pilot. This report publishes aggregate calibration only. Original results remain unchanged.

## Fixed protocol and results

Qwen2.5-3B synchronous Search-R1 training used one node with eight H100 GPUs. Three repeated trainings retained the historical numerical configuration, training seed 1234, rollout seed 42 and 1005-rollout schedule horizon. A native clean stop after iteration 499 produced the final checkpoint after 500 iterations. No new deterministic-kernel flags were enabled.

Evaluation uses all 51,703 examples and the equal-weight mean of seven source-level exact-match scores, with response-only v3 scoring. The gate is unrounded macro EM >= 0.33. The frozen historical time reference remains 19,825.276 seconds; full training cap is 21,600 seconds through final-save admission.

| Run | Time to final save (s) | Cap margin (s) | Macro EM (%) | 33% gate |
|---|---:|---:|---:|---|
| reference | 19825.276 | 1774.724 | 33.360567652 | PASS |
| r1 | 19072.880 | 2527.120 | 32.689927627 | FAIL |
| r2 | 19390.831 | 2209.169 | 32.039671941 | FAIL |
| r3 | 19478.196 | 2121.804 | 33.612146097 | PASS |

The unchanged baseline is not guaranteed to pass the current gate. Two of three new trainings missed it; these are valid calibration outcomes, not infrastructure failures. No retry or best-of selection replaces them.

Historical timing measures scheduler allocation start through rank-zero final checkpoint save success. It does not demonstrate the proposed protected Judge clock or checkpoint-admission boundary. Four-run mean time is 19,441.79575 s; sample SD 309.34248 s; approximate 95% mean CI [18,949.56283, 19,934.02867] s. The proposed tie interval uses that mean CI, not the wider single-run prediction interval. Four observations cannot establish reliable tail or cross-node behavior.

## Fixed-checkpoint generation variability

Each completed additional observation generates fresh outputs from the same checkpoint with matching samples/settings/scorer and pre/post weight hashes. CPU scoring replay on each output is deterministic. The historical original was generated with v2 and rescored using the matched v3 response-only scorer; this is distinct from fresh generation.

| Checkpoint | Original EM (%) | Repeat 1 (%) | Repeat 2 (%) | Range (pp) | Gate outcomes |
|---|---:|---:|---:|---:|---|
| reference | 33.360567652 | 33.155556042 | 33.282194798 | 0.205011610 | PASS / PASS / PASS |
| r1 | 32.689927627 | 32.734188414 | 32.849535486 | 0.159607859 | FAIL / FAIL / FAIL |
| r2 | 32.039671941 | PENDING | PENDING | PENDING | FAIL |
| r3 | 33.612146097 | 33.661562144 | 33.646097633 | 0.049416047 | PASS / PASS / PASS |

The r2 fixed-checkpoint repeats are a separate ongoing campaign, waiting outside the scheduler for idle capacity at this snapshot. No new r2 job was submitted by the pilot. Completed groups show no 33% crossing; r2 crossing remains unknown until both repeats finish. Ranges are descriptive and do not estimate gate-pass probabilities or separate all training/inference sources of variation.

## Resource and execution limitations

Training charged-memory peak reached exactly the 1000 GiB allocation. Charged page cache and possible limit censoring prevent deriving a validated RAM minimum from peak times 1.25. CPU consumption is sampled (observed peak about 42.38 cores), not a validated smaller allocation. GPU telemetry includes one timeout per repeated training. Reduced-allocation throughput validation: NOT RUN.

The 25-step light estimate is about 2,272.49 seconds (37.875 minutes; 5.05 GPU-hours at eight GPUs). It includes estimated final export and evaluation overhead; an actual protected light run has not yet validated it. Real Judge isolation, immutable timing/admission, safe patch overlay and end-to-end task execution remain acceptance prerequisites. Local mocked submission tests cannot establish those guarantees.

## Traceability and publication boundary

Recorded miles revision: 9011e812d091a7bbc57d508898b93a081f2497d0. Recorded Megatron revision: 8e43d38528aac22fef29d30db7a709041bf257cc. Recorded SGLang package: 0.5.24.dev104+gde700e6; its complete source revision and container content identity still require final manifest verification.

This initial publication covers existing measured calibration and the approved plan. The local baseline launch manifest, proposal reconciliation and Judge smoke evidence are being finalized separately. Private paths, machine/account identities, network endpoints, credentials, evaluation examples, answers and trajectories are intentionally excluded. No production Judge or pilot result is claimed here.
