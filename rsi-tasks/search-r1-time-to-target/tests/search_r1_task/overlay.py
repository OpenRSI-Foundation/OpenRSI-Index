"""Prepare additions/edits in fresh copies; never mutate a pristine source tree.

This is file preparation, not arbitrary-code isolation. Whole-file deletions
were removed by admission. Frozen manifests and trusted-component installation
are still required by the production backend before executing the prepared tree.
"""
from pathlib import Path
import hashlib
import shutil
import subprocess
from .adapter import Bundle, InvalidCandidate, InfrastructureFailure


def source_manifest(root: Path) -> dict[str, str]:
    result = {}
    for p in sorted(root.rglob("*")):
        if ".git" in p.relative_to(root).parts:
            continue
        if p.is_symlink() or (not p.is_dir() and not p.is_file()):
            raise InfrastructureFailure("pristine tree contains unsupported special files")
        if p.is_file():
            result[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def prepare_overlay(bundle: Bundle, pristine: dict[str, Path], expected: dict, output: Path) -> dict:
    if output.exists():
        raise InfrastructureFailure("overlay output already exists; no reuse")
    for name in ("miles", "sglang"):
        if not pristine[name].is_dir() or source_manifest(pristine[name]) != expected[name]:
            raise InfrastructureFailure("pristine source identity mismatch")
    output.mkdir()
    receipts = {}
    for name in ("miles", "sglang"):
        target = output / name
        shutil.copytree(pristine[name], target, ignore=shutil.ignore_patterns(".git"))
        patch = bundle.text[name + ".patch"]
        if patch.strip():
            checked = subprocess.run(["git", "apply", "--check", "-"], input=patch,
                                     text=True, cwd=target, capture_output=True, timeout=10)
            if checked.returncode:
                raise InvalidCandidate("patch does not apply to pinned source")
            applied = subprocess.run(["git", "apply", "-"], input=patch,
                                     text=True, cwd=target, capture_output=True, timeout=10)
            if applied.returncode:
                raise InfrastructureFailure("patch application failed after successful check")
        receipts[name] = {"before": expected[name], "after": source_manifest(target)}
        if source_manifest(pristine[name]) != expected[name]:
            raise InfrastructureFailure("pristine source changed during preparation")
    return receipts
