#!/bin/sh
set -eu
# Paths/mode/backend are Judge-owned inputs, never read from candidate.json.
: "${JUDGE_PYTHON:?}" "${JUDGE_SUBMISSION:?}" "${JUDGE_OUTPUT:?}" "${JUDGE_MODE:?}"
exec "$JUDGE_PYTHON" -m search_r1_task.entry --submission "$JUDGE_SUBMISSION" \
  --output "$JUDGE_OUTPUT" --mode "$JUDGE_MODE" --backend cpu --allow-mocked-execution
