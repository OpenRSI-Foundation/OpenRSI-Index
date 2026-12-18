#!/bin/bash
set -euo pipefail
cd /workspace
exec /opt/emeans/env/bin/python -I -B /tests/evaluate.py
