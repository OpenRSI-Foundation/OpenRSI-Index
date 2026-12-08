#!/bin/bash
set -euo pipefail
export PYTHONPATH=/tests
exec python3 -m search_r1_task.harness_entry
