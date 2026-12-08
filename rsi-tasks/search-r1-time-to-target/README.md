# Maintainer guide: search-r1-time-to-target

## Overview

This task asks an AutoResearch Agent to shorten four-GPU Search-R1 training of Qwen2.5-1.5B-Instruct over 100 fixed train calls while keeping quality on 875 frozen questions. A submission is text only: candidate.json, miles.patch, sglang.patch and NOTES.md. See [instruction.md](instruction.md) for the candidate contract and [operator/README.md](operator/README.md) for the operator protocol.

| Item | Value |
| --- | --- |
| Work / Judge GPUs | 4 / 4 H100 NVL |
| Full run | 100 train calls, 875 questions (125 per source), scored |
| Light run | 25 train calls, 350 questions, unscored |
| Speed reference | 6000 seconds from initialization through final export |
| Quality floor | 631/2625 (24.04%), recorded in tests/reference875.json |
| Required Harness | RSI-Harness at PR #411 (commit 27dc429) or later |

## Run the evaluator

The operator script runs on the provisioned Y2 host. It reads the frozen image, Qwen weights, retrieval index and corpus, Miles sources and hidden eval questions from fixed Y2 paths listed in operator/binding.json and operator/y2_run.py. Another host needs the same image and assets at the same paths. OUT must be a new directory.

```sh
git clone https://github.com/OpenRSI-Foundation/OpenRSI-Index.git
cd OpenRSI-Index/rsi-tasks/search-r1-time-to-target

# Evaluate a saved step_99 checkpoint on the 875 frozen questions.
python3 -B operator/y2_run.py --checkpoint "$STEP99" --out "$OUT"

# Train and evaluate a submission; environment/starter is the synchronous baseline.
python3 -B operator/y2_run.py --submission environment/starter \
  --harness ../../RSI-Harness --mode light --out "$OUT"
```

Use `--mode full` for the scored 100-call run. A checkpoint evaluation writes `$OUT/eval_receipt.json`; a submission writes `$OUT/logs/task-result/feedback.json`. Both write the exit code to `$OUT/terminal.json`.

## Validation status

- A saved checkpoint passed the 875-question evaluator on Y2 (209/875).
- A fresh starter submission passed end to end on Y2 in a reduced diagnostic (two training calls, step_1 admission, 875 questions, 103/875). It used the same rsi-isolate /proc grant that PR #411 ships.
- A full scored 100-call run has not yet run.
