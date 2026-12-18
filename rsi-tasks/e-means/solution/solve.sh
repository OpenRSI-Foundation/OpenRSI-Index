#!/bin/bash
set -euo pipefail
# Baseline materialization only: no clustering, evaluation or submission.
/opt/emeans/env/bin/python -I -B - <<'PY'
import os
from pathlib import Path
import shutil
target = Path('/workspace/submission')
if target.is_symlink() or (target.exists() and not target.is_dir()):
    target.unlink()
if target.exists():
    for child in target.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
else:
    target.mkdir()
(target/'config.json').write_bytes(Path('/opt/emeans/baseline_config.json').read_bytes())
(target/'patch.diff').write_text('')
PY
