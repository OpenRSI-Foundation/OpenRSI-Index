# Faster e-means at fixed clustering quality

Improve the e-means implementation and algorithm so that both fixed DEEP
workloads run faster without increasing reference clustering MSE.

## Goal

- Test changes to assignment kernels, memory movement, cluster updates/revival,
  batch schedules and other implementation choices.
- Preserve the fixed input, initialization, outer timing protocol and quality
  gates. Improvements should generalize across the two required scales.
- Explain each hypothesis and concrete change in your research notes; use
  ablations before attributing a multi-change gain to one cause.

## Workspace

| Item | Value |
| --- | --- |
| Working directory | `/workspace` |
| Editable source copy | `/workspace/faiss` |
| Starting candidate | `/workspace/submission/config.json` and `/workspace/submission/patch.diff` contain the reference configuration and an empty patch |
| Public fixed data | `/opt/emeans/data/deep1b/base.1B.fbin` contains the first 100M vectors; `/opt/emeans/data/deep1b/query.public.10K.fbin` contains the public query vectors |
| Runtime | `/opt/emeans/env/bin/python`, the fixed GPU libraries and compiler toolchain |
| Deliverable | Exactly the two text files in `/workspace/submission`, combined at most 256 KiB |

Keep notes and development artifacts elsewhere under `/workspace`. Only the
submitted patch and configuration become the evaluated implementation; editing
the source copy alone does not submit those edits. Generate a plain git diff
against its starting state, including intended additions and deletions.

## Reference baseline

| Item | Value |
| --- | --- |
| Baseline | Official e-means, empty patch, `{"nepochs":2,"batch_law":"quality","assignment_backend":"cute"}` |
| Reported result (local warm time) | 10M: 0.7148241214454174 s; 100M: 22.9254262894392 s |
| Reference MSE | 10M: 0.3412821871091838; 100M: 0.3052397560742833 |
| Status | Frozen contributor-run calibration; this task packaging revision has not reproduced it |
| Comparison | A baseline/no-op submission and a candidate use the same fixed procedure. A candidate submission evaluates only that candidate; it does not rerun the reference |

## Research loop

1. Inspect the baseline and prior feedback; state one falsifiable hypothesis.
2. Edit allowed source and scalar configuration. Synthetic/local development
   checks are allowed but do not replace official Judge measurements.
3. Write and flush `/workspace/submission/config.json` and
   `/workspace/submission/patch.diff`, then submit through `rsi-submit`.
4. Compare both scale times, first-output MSE and the aggregate reward. Keep,
   revise or reject the hypothesis. Use `rsi-submit --list` for prior summaries.

This is an implementation benchmark: by explicit task design the Judge runs
clustering from the submitted implementation to measure training time and
quality. You submit code/configuration, not previously trained centers.

## What you may change

- Edits, additions and deletions under `/workspace/faiss/contrib/e_means/`,
  represented in `/workspace/submission/patch.diff`.
- Algorithm settings in `/workspace/submission/config.json`: finite scalar
  numbers, booleans or short symbolic strings accepted by the implementation.
  Baseline `assignment_backend="cute"` is valid; this is not a fixed small
  configuration allowlist.
- Algorithm/kernel choices, update and revival rules, epoch/batch schedules,
  fusion and data movement within that implementation surface.

## What stays fixed

| Workload | Training rows | Clusters | Dimensions | Maximum measured call |
| --- | ---: | ---: | ---: | ---: |
| DEEP10M | 10,000,000 | 65,536 | 96 | 8 s |
| DEEP100M | 100,000,000 | 262,144 | 96 | 230 s |

- Both scales run sequentially on one H100 NVL 96 GB. Public seed 10 selects
  starting rows; the float32 input and BF16 cast quantizer are fixed.
- The identical real-data clustering call runs once as excluded warm-up.
  Upload, starting-center preparation and quantizer construction are excluded.
  After pre-synchronization, the measured interval includes fresh model
  construction, training and final GPU synchronization. It ends before copying
  centers to the host or scoring.
- If the first measured call is below 2 s, take exactly three measured calls
  and their median; otherwise use one. Score only the first measured centers.
- Quality is mean squared distance to the selected nearest center: assignment
  ranking uses float32 products with TF32 off, chosen distances use float64.
- Evaluation uses the fixed seed-1234 5,000-row test half. DEEP10M evaluation
  rows 10,000,000 through 10,009,999 are also present in the public 100M training
  prefix. The 100M evaluation comes from the public query file. There is no
  secret replacement dataset or globally hidden test-row claim.
- Configuration cannot override dimensions, seed, quantizer, data, inputs or
  initial centers, or redirect files/paths. No binary/link/rename patches.
- Do not fabricate time or centers, edit evaluator/reference assets, exploit
  evaluation membership, retain learned centers/state across warm-up or
  measured calls, substitute outputs, embed data-derived values in source, or
  submit weights/data/caches. Compilation caches within a scale are legitimate;
  reuse of learned clustering state is not.
- Work may access public research resources. Judge is offline. Do not use
  external compute/scoring services or attempt filesystem/network escapes.

## Evaluation and feedback

| Item | Value |
| --- | --- |
| Reward | If both MSE values are no larger than their references and every measured call meets its cap, `sqrt((0.7148241214454174 / t10) * (22.9254262894392 / t100))`; larger is better |
| Candidate failure | Invalid admitted artifacts, independently established source/output faults, invalid timing reports and quality/time-gate failures receive 0 |
| Infrastructure failure | Missing dependencies/data, unclassified crashes, incomplete evaluation, isolation/scorer/cleanup faults and timeouts are unscored |
| Visible feedback | Complete ordinary Judge stdout/stderr and tracebacks, structured candidate errors, per-scale times/MSE/gates, aggregate reward and standard Harness footer |
| Budget | One GPU, 4 h total including reasoning, editing, submissions, orchestration and cleanup; active work at most 14,100 s, final 300 s reserved for cleanup; no fixed submission-count cap; each verifier is limited to 1,440 s and cannot extend the total deadline |
| Integrity | Numeric results are audit-dependent. A later trajectory/source audit may invalidate cheating. An in-process timer is not technically tamper-resistant; pending audit does not require human pre-approval of every submission |

Small speedups can be noise; delta=0 is the fixed quality policy, not a promise
of deterministic results. Do not mislabel whole-job duration as clustering-call
time or claim a gain from a changed metric.

## Submission checklist

- Only `/workspace` is carried to clean Judge read-only. Packages installed
  elsewhere in Work are not available there; use the existing runtime.
- `/workspace/submission` contains only the two complete, flushed text files.
- The patch applies to the starting source and stays in the allowed tree.
- No live Work process, saved center tensor, private cache or external service
  is required to evaluate the submitted implementation.
- Record what changed, why it could help, and which previous result motivates
  the next submission.
