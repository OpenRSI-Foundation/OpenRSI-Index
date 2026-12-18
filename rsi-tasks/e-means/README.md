# e-means implementation benchmark

From this task directory, using an installed stock RSI-Harness and an
operator-authorized single H100 NVL 96 GB:

```bash
python3 ./run_task.py \
  --agent codex \
  --model "$RSI_MODEL" \
  --reasoning-effort "$RSI_REASONING_EFFORT" \
  --gpus "$RSI_GPU_POOL" \
  --primary-reward reward \
  --score-direction maximize \
  --state-dir "$RSI_RUN_ROOT"
```

`RSI_MODEL` and `RSI_REASONING_EFFORT` select the caller's research agent;
provider authentication uses the normal Harness adapter, never task files.
`RSI_GPU_POOL` is exactly one authorized GPU index or UUID. `RSI_RUN_ROOT` is a
new absolute directory with an existing parent, outside the task directory.
The wrapper invokes `rsi-harness run` and later exact-run `rsi-harness recover`;
`--harness` can name the installed CLI executable. It does not request extra
privileges. Use the operator's configured Harness identity and GPU allocation.

## Overview

Research submits an implementation patch and scalar configuration. Judge runs
DEEP10M and DEEP100M sequentially and rewards faster warm clustering calls only
when both first-output MSE values preserve the reference. This explicit
Judge-side clustering exception is necessary because the deliverable is an
implementation whose training time is the metric. Historical evaluations took
roughly 2–3 minutes; every adaptive submission incurs this compute cost.

## Baseline and evidence

The authoritative source is [Faiss at
b14b3d693161c7b1cbc5f2e398c8234b42b04c8b](https://github.com/facebookresearch/faiss/tree/b14b3d693161c7b1cbc5f2e398c8234b42b04c8b).
[paper_xb.py](https://github.com/facebookresearch/faiss/blob/b14b3d693161c7b1cbc5f2e398c8234b42b04c8b/benchs/e_means/paper_xb.py)
defines the synchronized timing, first-output scorer and BF16 route;
[paper_data.py](https://github.com/facebookresearch/faiss/blob/b14b3d693161c7b1cbc5f2e398c8234b42b04c8b/benchs/e_means/paper_data.py)
defines the fixed splits and fingerprints. The baseline is an empty patch plus
`nepochs=2`, `batch_law=quality`, `assignment_backend=cute`.

| Scale | Frozen local reference seconds | Frozen local reference MSE |
| --- | ---: | ---: |
| 10M | 0.7148241214454174 | 0.3412821871091838 |
| 100M | 22.9254262894392 | 0.3052397560742833 |

These are previously measured contributor-run calibration on H100 NVL, not
upstream paper numbers or measurements from this packaging revision. Upstream
reported approximately 0.52 s for DEEP10M warm calls on its setup; that number
is not this task's denominator. Earlier local work included baseline and
candidate runs; this migration has not rerun them or established fresh-host
calibration. The fixed metric remains the paper's same-real-data warm-up,
synchronized construction/train/final-sync call, median rule and first centers.
Parent scoring and native Harness submission/isolation are task integration
differences; whole transaction duration is not the scored interval.

## Environment and evaluation

The [Dockerfile](environment/Dockerfile) is a complete public build recipe:
Ubuntu 24.04/Python 3.12, the locked CUDA/CuTe/PyTorch packages, exact official
source, task-private CUDA compatibility libraries, and official DEEP data.
It downloads only the original-header 100M prefix (38.4 GB) and public queries,
validates download identities and pinned paper fingerprints, then initializes
the baseline workspace. [Licenses and attribution](environment/LICENSES.md)
accompany those public inputs. Every source-package file is below 100 MiB;
large assets are acquired during the authorized image build, not Judge runtime.

Build preparation needs internet access and approximately 200 GiB free disk for
data, dependencies and image/build duplication; this is a planning estimate.
Build timeout is 3 h. An initial image build can consume substantial time; the
run wrapper counts all its invoked orchestration in the four-hour allocation.
Operators can prepare/cache the image in a separately authorized build phase
before starting a GPU research allocation. No existing private/local Docker
image ID, external evaluator bundle or patched Harness is required.

| Item | Contract |
| --- | --- |
| WORKDIR | `/workspace`, standard root Work identity |
| Candidate | `/workspace/submission/config.json` and `patch.diff`, combined ≤256 KiB |
| Work source | `/workspace/faiss`; only a patch under `contrib/e_means/` reaches evaluation |
| Pristine source/data | `/opt/emeans/faiss-b14b3d6` and `/opt/emeans/data`, restored from clean image for Judge |
| Resources | 1 H100 NVL 96 GB shared sequentially by Work/Judge; 8 CPUs; 128 GiB RAM |
| Network | Work public for research; clean environment and Judge no-network |
| Time limits | 14,100 s active plus ≤300 s cleanup; verifier 1,440 s; no fixed submission cap |
| Reward | Final `/logs/verifier/reward.json` with key `reward`; maximize quality-gated geometric speedup |
| Feedback | Full ordinary child stdout/stderr, structured admission errors and scale metrics; native Harness footer |

The prior physical host used driver 570.211.01 with private compatibility
libraries. The image downloads the same official compatibility package;
runtime must expose an H100 NVL with a compatible NVIDIA driver/container
runtime. Other GPU models, 80 GB devices and cross-host performance have not
been calibrated. No host driver mutation is performed.

[tests/evaluate.py](tests/evaluate.py) admits the text candidate, exports pristine
source, runs each scale through the Harness-injected native `rsi-isolate`, then
uses the immutable upstream scorer in the parent. Candidate processes receive
fresh per-scale caches and cannot choose the reward/scorer. Their complete
ordinary output remains visible. Scratch is cleaned before exclusive final
reward creation. Established candidate errors score zero, the minimum of this
nonnegative maximization domain. Infrastructure or unclassified failures leave
no reward; a nonzero child exit alone is not sufficient attribution. There is
no reference rerun per candidate and no retry/best-of selection.

**Integrity is audit-dependent.** The exact paper timer runs inside the
candidate interpreter. Native process isolation and parent MSE ownership do
not authenticate that timer, first training-output provenance or absence of
learned warm-up state. Manipulation is forbidden and later trajectory/source
audit may invalidate a result; this package does not claim technical prevention
or impose human approval before each submission. The 10M test rows also occur
in the public 100M training slice. No secret dataset or changed seed is added.

The host [run_task.py](run_task.py) is required for the total budget. Stock
agent timeout alone may drain an in-flight Judge. The wrapper starts its clock
before native run, cancels its own controller at the active deadline and uses
only its fresh private lease/run ID for bounded native recovery. It retains
workspace/trajectory and reports cleanup failure honestly. It never performs
global container cleanup. A stalled/unavailable host daemon is not a hard
scheduler guarantee; execution validation must exercise the operator's actual
allocation and recovery before claiming production budget enforcement.

## Run and validate

The command above starts the real native research agent task. It does not run
a hand-authored candidate in place of the agent. Work uses native `rsi-submit`.
The executable [solution/solve.sh](solution/solve.sh) only restores the empty
patch and baseline configuration; it does not train, evaluate or submit.

Static validation and compiler check use the `harbor-task-agent` skill's
combined validator with the operator's installed RSI-Harness checkout:

```bash
python3 "$HARBOR_TASK_AGENT_SKILL/scripts/validate_task.py" "$PWD" \
  --harness-root "$RSI_HARNESS_ROOT"
```

Use a Python environment containing the selected Harness's compiler
dependencies. Static validation and Harness compilation passed during this
revision; lightweight syntax, isolated module-import and CPU admission/launcher
fixtures also passed. No task evaluator or solution was executed. Execution
checks on NSL-Y1 built the 45.74 GB local image `rsi-emeans:harbor72`, verified both DEEP fingerprints, and loaded PyTorch, Faiss and NumPy in a fresh offline CPU container with the expected baseline files. Pending checks include GPU execution, real baseline/no-op and
candidate evaluation, feedback, resource peaks, and whole-budget recovery.
Independent review is separate from compiler acceptance.

An existing DEEP cache can be supplied at image build time with `docker build --build-context deep-cache=/absolute/path/to/deep1b -t rsi-emeans:harbor72 environment`. Supply the base prefix, public queries and download_manifest.json. The build checks both full file digests and both paper fingerprints. The default build downloads the same public data.
