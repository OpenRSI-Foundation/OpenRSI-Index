"""Task-agnostic opt-in round controller for RSI-Harness.

Operates strictly on the Work container's WORKDIR and host-side run artifacts
(report, feedback/*.log, evolve_state.json, agent_output.txt). Never modifies
the Judge container or its image, and performs zero LLM calls.

Capabilities (all opt-in via ``CompileOptions.meta_harness``):
1. Best-checkpoint rollback: retains a host-side archive of the best-scoring
   Work WORKDIR and restores it automatically after consecutive regressions or
   failed rounds.
2. Structured failure memory: extracts concise error signatures and changed
   files from host-side artifacts and appends a compact summary to feedback.
3. Repeat-hypothesis deduplication: fingerprints WORKDIR before launching the
   Judge and rejects exact duplicates of prior failed/regressed submissions
   locally without consuming a Judge round.
4. Structured event ledger: appends every evaluated round, checkpoint save,
   rollback, deduplication rejection, and failure-memory update to
   ``meta_harness_events.jsonl``.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import os
import posixpath
import shutil
import tarfile
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from docker.errors import NotFound
from pydantic import BaseModel, ConfigDict, Field

from rsi_harness.models import (
    ContainerRef,
    RunPlan,
    SubmissionReport,
    SubmissionStatus,
)

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "node_modules",
        ".rsi_rounds",
    }
)
DEFAULT_MAX_TRACKED_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB
MAX_ERROR_SIGNATURE_CHARS = 180
MAX_CHANGED_FILES_SHOWN = 8
ROUNDS_DIR_NAME = ".rsi_rounds"
MAX_HISTORY_FILE_BYTES = 512 * 1024  # 512 KiB per archived file or diff side
MAX_DIFF_PATCH_BYTES = 2 * 1024 * 1024  # 2 MiB per round diff.patch
# Files Docker bind-mounts into every container. With a root WORKDIR they show
# up in the listing but cannot be replaced, so they are never tracked.
DOCKER_MOUNT_FILES: frozenset[str] = frozenset(
    {".dockerenv", "etc/hostname", "etc/hosts", "etc/resolv.conf"}
)
# Engine-owned paths that sit inside a root WORKDIR (/). The feedback mount
# holds the round history archive and grows after every round, so tracking it
# would change fingerprints and let rollback delete mounted feedback logs.
ENGINE_ROOT_PREFIXES: tuple[str, ...] = ("run/rsi-harness",)
ROOT_VIRTUAL_DIRS: frozenset[str] = frozenset({"proc", "sys", "dev", "run", "tmp"})
_RM_BATCH_SIZE = 500


def is_engine_owned_root_path(rel: str) -> bool:
    return any(
        rel == prefix or rel.startswith(prefix + "/")
        for prefix in ENGINE_ROOT_PREFIXES
    )
HISTORY_DIR_NAME = "rsi_rounds"
WORK_FEEDBACK_MOUNT = "/run/rsi-harness/feedback"
WORK_HISTORY_PATH = f"{WORK_FEEDBACK_MOUNT}/{HISTORY_DIR_NAME}"


class RoundControllerConfig(BaseModel):
    """Runtime settings for the opt-in round controller."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    rollback_after: int = Field(default=1, ge=1, strict=True)
    dedup_enabled: bool = True
    failure_memory_entries: int = Field(default=5, ge=0, strict=True)
    max_tracked_file_bytes: int = Field(
        default=DEFAULT_MAX_TRACKED_FILE_BYTES, ge=1, strict=True
    )


@dataclass(frozen=True, slots=True)
class WorkspaceSnapshot:
    """Deterministic fingerprint and per-file SHA-256 map of Work WORKDIR."""

    fingerprint: str
    file_hashes: Mapping[str, str]
    skipped_files: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DiffSummary:
    """File-level diff relative to the reference (best or initial) snapshot."""

    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.modified or self.removed)

    def format_compact(self, limit: int = MAX_CHANGED_FILES_SHOWN) -> str:
        items: list[str] = []
        for path in self.added:
            items.append(f"+{path}")
        for path in self.modified:
            items.append(f"~{path}")
        for path in self.removed:
            items.append(f"-{path}")
        if not items:
            return "no file changes"
        if len(items) <= limit:
            return ", ".join(items)
        shown = ", ".join(items[:limit])
        return f"{shown}, +{len(items) - limit} more"


@dataclass(frozen=True, slots=True)
class FailureMemoryEntry:
    """One failed or regressed round summarized strictly from host artifacts."""

    round_id: str
    status: str
    score: float | None
    score_delta: float | None
    fingerprint: str
    changed_files: str
    error_signature: str


class WorkWorkspaceController(Protocol):
    """Host-side operations on the Work container's WORKDIR only."""

    def snapshot(self, container: ContainerRef, workdir: str) -> WorkspaceSnapshot: ...

    def save_checkpoint(
        self,
        container: ContainerRef,
        workdir: str,
        checkpoint_path: Path,
        tracked_files: Sequence[str],
    ) -> None: ...

    def restore_checkpoint(
        self,
        container: ContainerRef,
        workdir: str,
        checkpoint_path: Path,
        current_tracked_files: Sequence[str],
        checkpoint_tracked_files: Sequence[str],
    ) -> None: ...

    def read_files(
        self,
        container: ContainerRef,
        workdir: str,
        relpaths: Sequence[str],
        *,
        max_bytes: int,
    ) -> dict[str, bytes | None]: ...


def compute_workspace_fingerprint(file_hashes: Mapping[str, str]) -> str:
    """Compute a deterministic SHA-256 over sorted (relative_path, sha256) pairs."""
    digest = hashlib.sha256()
    for relpath in sorted(file_hashes):
        digest.update(relpath.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hashes[relpath].encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def diff_snapshots(
    base: Mapping[str, str] | None, current: Mapping[str, str]
) -> DiffSummary:
    """Compute added, modified, and removed relative paths between snapshots."""
    if base is None:
        return DiffSummary(added=tuple(sorted(current)))
    added = tuple(sorted(path for path in current if path not in base))
    removed = tuple(sorted(path for path in base if path not in current))
    modified = tuple(
        sorted(
            path
            for path in current
            if path in base and current[path] != base[path]
        )
    )
    return DiffSummary(added=added, modified=modified, removed=removed)


def extract_error_signature(
    report: SubmissionReport,
    verifier_output_path: Path | None,
    *,
    max_chars: int = MAX_ERROR_SIGNATURE_CHARS,
) -> str:
    """Extract a concise, deterministic error signature from host-side artifacts."""
    if report.error:
        return _truncate_single_line(report.error, max_chars)
    if verifier_output_path is not None and verifier_output_path.is_file():
        try:
            text = verifier_output_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if text:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            keywords = (
                "Error:",
                "Exception:",
                "AssertionError",
                "FAILED",
                "Traceback",
                "CUDA out of memory",
                "OOM",
                "SyntaxError",
                "ValueError",
                "RuntimeError",
                "KeyError",
                "TypeError",
            )
            for line in reversed(lines[-80:]):
                if any(token in line for token in keywords):
                    return _truncate_single_line(line, max_chars)
            if lines:
                return _truncate_single_line(lines[-1], max_chars)
    if report.timed_out:
        return "verifier timed out"
    if report.exit_code is not None and report.exit_code != 0:
        return f"exit_code={report.exit_code}"
    if report.status != SubmissionStatus.COMPLETED:
        return report.status.value
    return "regressed below best score"


def _truncate_single_line(text: str, max_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max(0, max_chars - 3)] + "..."


def is_valid_score(report: SubmissionReport) -> bool:
    return (
        report.status == SubmissionStatus.COMPLETED
        and report.score is not None
        and math.isfinite(report.score)
    )


def is_strict_improvement(
    candidate: float,
    best: float | None,
    direction: Literal["maximize", "minimize"],
) -> bool:
    if best is None:
        return True
    if direction == "minimize":
        return candidate < best
    return candidate > best


def _safe_relpath(rel: str) -> bool:
    """Reject absolute paths and parent traversal before touching WORKDIR."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = rel.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def decode_history_text(data: bytes) -> str | None:
    """Return UTF-8 text, or None for binary content (NUL byte or bad UTF-8)."""
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def build_unified_diff(
    diff: DiffSummary,
    reference_files: Mapping[str, bytes | None],
    round_files: Mapping[str, bytes | None],
    *,
    reference_label: str,
    round_label: str,
    max_file_bytes: int = MAX_HISTORY_FILE_BYTES,
    max_patch_bytes: int = MAX_DIFF_PATCH_BYTES,
) -> str:
    """Unified diff of changed files between the reference and this round.

    Binary files, files above ``max_file_bytes``, and unreadable files are
    listed with a one-line note instead of their content. The whole patch is
    cut at ``max_patch_bytes`` with a trailing note.
    """
    chunks: list[str] = []

    def side(
        store: Mapping[str, bytes | None], path: str, present: bool
    ) -> tuple[list[str] | None, str | None]:
        if not present:
            return [], None
        data = store.get(path)
        if data is None:
            return None, "content unavailable (too large to track or unreadable)"
        if len(data) > max_file_bytes:
            return (
                None,
                f"file is {len(data)} bytes, above the {max_file_bytes} byte cap",
            )
        text = decode_history_text(data)
        if text is None:
            return None, "binary file"
        return text.splitlines(keepends=True), None

    entries: list[tuple[str, str]] = (
        [(path, "added") for path in diff.added]
        + [(path, "modified") for path in diff.modified]
        + [(path, "removed") for path in diff.removed]
    )
    for path, kind in sorted(entries):
        old_lines, old_note = side(reference_files, path, kind != "added")
        new_lines, new_note = side(round_files, path, kind != "removed")
        if old_lines is None or new_lines is None:
            note = old_note or new_note or "content unavailable"
            chunks.append(f"# {kind} {path}: {note}, content diff omitted\n")
            continue
        fromfile = "/dev/null" if kind == "added" else f"{reference_label}/{path}"
        tofile = "/dev/null" if kind == "removed" else f"{round_label}/{path}"
        for line in difflib.unified_diff(
            old_lines, new_lines, fromfile=fromfile, tofile=tofile
        ):
            if line.endswith("\n"):
                chunks.append(line)
            else:
                chunks.append(line + "\n\\ No newline at end of file\n")
    if not chunks:
        return "# no tracked file changes relative to the reference\n"
    patch = "".join(chunks)
    encoded = patch.encode("utf-8")
    if len(encoded) > max_patch_bytes:
        cut = encoded[:max_patch_bytes].decode("utf-8", errors="ignore")
        patch = cut + "\n# diff.patch truncated at the size cap\n"
    return patch


def select_history_files(
    diff: DiffSummary,
    round_files: Mapping[str, bytes | None],
    *,
    max_file_bytes: int = MAX_HISTORY_FILE_BYTES,
) -> tuple[dict[str, bytes], dict[str, str]]:
    """Pick changed text files to archive under files/, with skip reasons."""
    kept: dict[str, bytes] = {}
    skipped: dict[str, str] = {}
    for path in sorted((*diff.added, *diff.modified)):
        if not _safe_relpath(path):
            skipped[path] = "unsafe path"
            continue
        data = round_files.get(path)
        if data is None:
            skipped[path] = "content unavailable"
        elif len(data) > max_file_bytes:
            skipped[path] = f"{len(data)} bytes exceeds {max_file_bytes} byte cap"
        elif decode_history_text(data) is None:
            skipped[path] = "binary file"
        else:
            kept[path] = data
    return kept, skipped


class LocalDirWorkspaceController:
    """Filesystem-backed workspace controller for unit tests and local checks."""

    def __init__(
        self,
        root_dir: Path,
        *,
        ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
        max_tracked_file_bytes: int = DEFAULT_MAX_TRACKED_FILE_BYTES,
    ) -> None:
        self._root_dir = root_dir
        self._ignored_dirs = ignored_dirs
        self._max_tracked_file_bytes = max_tracked_file_bytes
        self._root_workdir = False

    def snapshot(self, container: ContainerRef, workdir: str) -> WorkspaceSnapshot:
        del container
        self._root_workdir = workdir == "/"
        file_hashes: dict[str, str] = {}
        skipped: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self._root_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in self._ignored_dirs)
            for filename in sorted(filenames):
                full_path = Path(dirpath) / filename
                if self._root_workdir and is_engine_owned_root_path(
                    full_path.relative_to(self._root_dir).as_posix()
                ):
                    continue
                if full_path.is_symlink() or not full_path.is_file():
                    continue
                rel = full_path.relative_to(self._root_dir).as_posix()
                size = full_path.stat().st_size
                if size > self._max_tracked_file_bytes:
                    skipped.append(rel)
                    continue
                file_hashes[rel] = hashlib.sha256(full_path.read_bytes()).hexdigest()
        return WorkspaceSnapshot(
            fingerprint=compute_workspace_fingerprint(file_hashes),
            file_hashes=file_hashes,
            skipped_files=tuple(sorted(skipped)),
        )

    def save_checkpoint(
        self,
        container: ContainerRef,
        workdir: str,
        checkpoint_path: Path,
        tracked_files: Sequence[str],
    ) -> None:
        del container, workdir
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".best_checkpoint.", suffix=".tar", dir=checkpoint_path.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tarfile.open(tmp_path, "w") as archive:
                for rel in sorted(tracked_files):
                    src = self._root_dir / rel
                    if src.is_file() and not src.is_symlink():
                        archive.add(src, arcname=rel, recursive=False)
            os.replace(tmp_path, checkpoint_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def restore_checkpoint(
        self,
        container: ContainerRef,
        workdir: str,
        checkpoint_path: Path,
        current_tracked_files: Sequence[str],
        checkpoint_tracked_files: Sequence[str],
    ) -> None:
        del container, workdir
        keep = set(checkpoint_tracked_files)
        removed_dirs: set[Path] = set()
        for rel in current_tracked_files:
            if rel not in keep:
                target = self._root_dir / rel
                if target.is_file() or target.is_symlink():
                    target.unlink(missing_ok=True)
                parent = target.parent
                while (
                    parent != self._root_dir
                    and parent.is_relative_to(self._root_dir)
                ):
                    removed_dirs.add(parent)
                    parent = parent.parent
        for directory in sorted(removed_dirs, key=lambda p: len(p.parts), reverse=True):
            try:
                directory.rmdir()
            except OSError:
                pass
        with tarfile.open(checkpoint_path, "r") as archive:
            archive.extractall(self._root_dir, filter="data")

    def read_files(
        self,
        container: ContainerRef,
        workdir: str,
        relpaths: Sequence[str],
        *,
        max_bytes: int,
    ) -> dict[str, bytes | None]:
        del container, workdir
        result: dict[str, bytes | None] = {}
        for rel in relpaths:
            if not _safe_relpath(rel):
                result[rel] = None
                continue
            target = self._root_dir / rel
            try:
                if target.is_symlink() or not target.is_file():
                    result[rel] = None
                elif target.stat().st_size > max_bytes:
                    result[rel] = None
                else:
                    result[rel] = target.read_bytes()
            except OSError:
                result[rel] = None
        return result


def _tar_name(name: str) -> str:
    while name.startswith("./"):
        name = name[2:]
    return name.lstrip("/")


class _LinkedMember:
    """A hard-link tar member viewed as the regular file it points to."""

    def __init__(self, info: tarfile.TarInfo, target: tarfile.TarInfo) -> None:
        self.name = info.name
        self.size = info.size
        self.target = target

    def isfile(self) -> bool:
        return True

    def islnk(self) -> bool:
        return False


_CONTAINER_SNAPSHOT_PY = """
import hashlib, json, os, sys
root = os.path.normpath(sys.argv[1])
max_bytes = int(sys.argv[2])
ignored = set(x for x in sys.argv[3].split(",") if x)
docker_mounts = {".dockerenv", "etc/hostname", "etc/hosts", "etc/resolv.conf"}
root_virtual = {"proc", "sys", "dev", "run", "tmp"}
is_root = root == "/"
root_dev = os.lstat("/").st_dev if is_root else None
hashes = {}
skipped = []
for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
    rel_dir = (
        ""
        if dirpath == root
        else os.path.relpath(dirpath, root).replace(os.sep, "/")
    )
    kept = []
    for d in sorted(dirnames):
        if d in ignored:
            continue
        if is_root and rel_dir == "" and d in root_virtual:
            continue
        rel_sub = d if not rel_dir else rel_dir + "/" + d
        if is_root and (
            rel_sub == "run/rsi-harness"
            or rel_sub.startswith("run/rsi-harness/")
        ):
            continue
        full_d = os.path.join(dirpath, d)
        try:
            st_d = os.lstat(full_d)
        except OSError:
            continue
        if is_root and st_d.st_dev != root_dev:
            continue
        kept.append(d)
    dirnames[:] = kept
    for fn in sorted(filenames):
        full_p = os.path.join(dirpath, fn)
        try:
            st = os.lstat(full_p)
        except OSError:
            continue
        if not os.path.isfile(full_p) or os.path.islink(full_p):
            continue
        rel = fn if not rel_dir else rel_dir + "/" + fn
        if is_root and (
            rel in docker_mounts
            or rel == "run/rsi-harness"
            or rel.startswith("run/rsi-harness/")
        ):
            continue
        if st.st_size > max_bytes:
            skipped.append(rel)
            continue
        h = hashlib.sha256()
        try:
            with open(full_p, "rb") as f:
                while True:
                    chunk = f.read(1048576)
                    if not chunk:
                        break
                    h.update(chunk)
        except OSError:
            continue
        hashes[rel] = h.hexdigest()
print(json.dumps({"hashes": hashes, "skipped": sorted(skipped)}))
""".strip()


_CONTAINER_SNAPSHOT_SH = """
set -u
root="$1"
max_bytes="$2"
cd "$root" || exit 1
if [ "$root" = "/" ]; then
  xdev="-xdev"
  extra_prune="-path ./proc -o -path ./sys -o -path ./dev"
  extra_prune="$extra_prune -o -path ./run -o -path ./tmp -o"
else
  xdev=""
  extra_prune=""
fi
find . $xdev \\( $extra_prune \\
  -name .git -o -name __pycache__ -o -name .pytest_cache \\
  -o -name .mypy_cache -o -name .ruff_cache -o -name .venv \\
  -o -name node_modules -o -name .rsi_rounds \\) -prune \\
  -o -type f ! -size +"${max_bytes}"c -exec sha256sum {} + 2>/dev/null
printf '__RSI_SKIPPED__\\n'
find . $xdev \\( $extra_prune \\
  -name .git -o -name __pycache__ -o -name .pytest_cache \\
  -o -name .mypy_cache -o -name .ruff_cache -o -name .venv \\
  -o -name node_modules -o -name .rsi_rounds \\) -prune \\
  -o -type f -size +"${max_bytes}"c -print 2>/dev/null
""".strip()


def _ancestor_dirs_deepest_first(
    relpaths: Sequence[str],
    *,
    ignored_dirs: frozenset[str],
) -> list[str]:
    """Return unique ancestor directory relpaths sorted deepest-first."""
    dirs: set[str] = set()
    for rel in relpaths:
        parts = rel.split("/")[:-1]
        for idx in range(len(parts), 0, -1):
            candidate = "/".join(parts[:idx])
            if any(part in ignored_dirs for part in parts[:idx]):
                continue
            dirs.add(candidate)
    return sorted(dirs, key=lambda d: (-d.count("/"), d))


class DockerWorkWorkspaceController:
    """Docker SDK implementation operating strictly on the Work container.

    Never buffers an unfiltered WORKDIR archive in host RAM and never loops
    per-file over ``get_archive``. Snapshots run inside the Work container
    (skipping >max_tracked_file_bytes files before reading them), checkpoints
    stream in a single tar pass straight to disk, and rollbacks batch file
    removals and prune empty directories.
    """

    def __init__(
        self,
        docker_client: Any,
        *,
        ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
        max_tracked_file_bytes: int = DEFAULT_MAX_TRACKED_FILE_BYTES,
    ) -> None:
        self._client = docker_client
        self._ignored_dirs = ignored_dirs
        self._max_tracked_file_bytes = max_tracked_file_bytes

    def _exec_stream_to_file(
        self,
        docker_container: Any,
        cmd: list[str],
        dest_file: Any,
        *,
        user: str = "0",
    ) -> tuple[int, str]:
        """Run a command inside Work and stream stdout directly to dest_file."""
        exec_info = self._client.api.exec_create(
            docker_container.id,
            cmd,
            stdout=True,
            stderr=True,
            user=user,
        )
        exec_id = exec_info["Id"]
        stream = self._client.api.exec_start(exec_id, stream=True, demux=True)
        stderr_chunks: list[bytes] = []
        stderr_bytes = 0
        for stdout_chunk, stderr_chunk in stream:
            if stdout_chunk:
                dest_file.write(stdout_chunk)
            if stderr_chunk and stderr_bytes < 4096:
                stderr_chunks.append(stderr_chunk[: 4096 - stderr_bytes])
                stderr_bytes += len(stderr_chunks[-1])
        inspect = self._client.api.exec_inspect(exec_id)
        exit_code = int(inspect.get("ExitCode", 1))
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        return exit_code, stderr_text

    def _stage_manifest(
        self, docker_container: Any, relpaths: Sequence[str]
    ) -> str:
        """Write a newline-delimited manifest to /tmp inside Work."""
        name = f".rsi_rc_manifest_{uuid.uuid4().hex}.txt"
        payload = ("\n".join(relpaths) + "\n").encode("utf-8")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as archive:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(payload))
        docker_container.put_archive("/tmp", buf.getvalue())
        return f"/tmp/{name}"

    def _filter_relpath(self, rel: str, *, is_root: bool) -> bool:
        if not rel or not _safe_relpath(rel):
            return False
        if is_root and rel.split("/")[0] in ROOT_VIRTUAL_DIRS:
            return False
        if is_root and rel in DOCKER_MOUNT_FILES:
            return False
        if is_root and is_engine_owned_root_path(rel):
            return False
        if any(part in self._ignored_dirs for part in rel.split("/")[:-1]):
            return False
        return True

    def _snapshot_via_python(
        self, docker_container: Any, workdir: str
    ) -> WorkspaceSnapshot | None:
        ignored_csv = ",".join(sorted(self._ignored_dirs))
        exec_res = docker_container.exec_run(
            [
                "python3",
                "-c",
                _CONTAINER_SNAPSHOT_PY,
                workdir,
                str(self._max_tracked_file_bytes),
                ignored_csv,
            ],
            demux=True,
            user="0",
        )
        exit_code = getattr(exec_res, "exit_code", exec_res[0])
        stdout, _stderr = getattr(exec_res, "output", exec_res[1])
        if exit_code != 0 or not stdout:
            return None
        try:
            data = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict) or "hashes" not in data:
            return None
        is_root = posixpath.normpath(workdir) == "/"
        file_hashes = {
            rel: digest
            for rel, digest in data["hashes"].items()
            if isinstance(rel, str)
            and isinstance(digest, str)
            and self._filter_relpath(rel, is_root=is_root)
        }
        skipped = sorted(
            rel
            for rel in data.get("skipped", ())
            if isinstance(rel, str) and self._filter_relpath(rel, is_root=is_root)
        )
        return WorkspaceSnapshot(
            fingerprint=compute_workspace_fingerprint(file_hashes),
            file_hashes=file_hashes,
            skipped_files=tuple(skipped),
        )

    def _snapshot_via_shell(
        self, docker_container: Any, workdir: str
    ) -> WorkspaceSnapshot | None:
        norm_workdir = posixpath.normpath(workdir)
        is_root = norm_workdir == "/"
        exec_res = docker_container.exec_run(
            [
                "sh",
                "-c",
                _CONTAINER_SNAPSHOT_SH,
                "sh",
                norm_workdir,
                str(self._max_tracked_file_bytes),
            ],
            demux=True,
            user="0",
        )
        exit_code = getattr(exec_res, "exit_code", exec_res[0])
        stdout, _stderr = getattr(exec_res, "output", exec_res[1])
        if exit_code != 0 or stdout is None:
            return None
        text = stdout.decode("utf-8", errors="replace")
        if "__RSI_SKIPPED__" not in text:
            return None
        hash_part, skipped_part = text.split("__RSI_SKIPPED__", 1)
        file_hashes: dict[str, str] = {}
        for line in hash_part.splitlines():
            if not line:
                continue
            cleaned = line[1:] if line.startswith("\\") else line
            if len(cleaned) < 67 or cleaned[64:66] not in ("  ", " *"):
                continue
            digest = cleaned[:64]
            rel = _tar_name(cleaned[66:])
            if not self._filter_relpath(rel, is_root=is_root):
                continue
            file_hashes[rel] = digest
        skipped: list[str] = []
        for line in skipped_part.splitlines():
            rel = _tar_name(line.strip())
            if rel and self._filter_relpath(rel, is_root=is_root):
                skipped.append(rel)
        return WorkspaceSnapshot(
            fingerprint=compute_workspace_fingerprint(file_hashes),
            file_hashes=file_hashes,
            skipped_files=tuple(sorted(set(skipped))),
        )

    def _snapshot_via_streaming_tar(
        self, docker_container: Any, workdir: str
    ) -> WorkspaceSnapshot:
        """Disk-backed streaming tar fallback (never buffers archive in RAM)."""
        norm_workdir = posixpath.normpath(workdir)
        is_root = norm_workdir == "/"
        file_hashes: dict[str, str] = {}
        skipped: list[str] = []
        with tempfile.TemporaryFile() as tmp:
            if is_root:
                exit_code, stderr_text = self._exec_stream_to_file(
                    docker_container,
                    [
                        "tar",
                        "-cf",
                        "-",
                        "--one-file-system",
                        "--exclude=./proc",
                        "--exclude=./sys",
                        "--exclude=./dev",
                        "--exclude=./run",
                        "--exclude=./tmp",
                        "-C",
                        "/",
                        ".",
                    ],
                    tmp,
                    user="0",
                )
                if exit_code != 0:
                    raise RuntimeError(
                        f"round-controller snapshot of / failed (exit {exit_code}): "
                        f"{stderr_text[:300]}"
                    )
            else:
                stream, _stat = docker_container.get_archive(workdir)
                for chunk in stream:
                    tmp.write(chunk)
            tmp.seek(0)
            base = posixpath.basename(norm_workdir.rstrip("/"))
            top = f"{base}/" if (base and not is_root) else ""
            with tarfile.open(fileobj=tmp, mode="r|*") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    name = _tar_name(member.name)
                    if top and name.startswith(top):
                        name = name[len(top) :]
                    if not self._filter_relpath(name, is_root=is_root):
                        continue
                    if member.size > self._max_tracked_file_bytes:
                        skipped.append(name)
                        continue
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        continue
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: extracted.read(1024 * 1024), b""):
                        digest.update(chunk)
                    file_hashes[name] = digest.hexdigest()
        return WorkspaceSnapshot(
            fingerprint=compute_workspace_fingerprint(file_hashes),
            file_hashes=file_hashes,
            skipped_files=tuple(sorted(skipped)),
        )

    def snapshot(self, container: ContainerRef, workdir: str) -> WorkspaceSnapshot:
        """Fingerprint WORKDIR without buffering large files in host RAM."""
        docker_container = self._client.containers.get(container.container_id)
        snap = self._snapshot_via_python(docker_container, workdir)
        if snap is not None:
            return snap
        snap = self._snapshot_via_shell(docker_container, workdir)
        if snap is not None:
            return snap
        return self._snapshot_via_streaming_tar(docker_container, workdir)

    def save_checkpoint(
        self,
        container: ContainerRef,
        workdir: str,
        checkpoint_path: Path,
        tracked_files: Sequence[str],
    ) -> None:
        """Save all tracked files in one streaming tar pass straight to disk."""
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".best_checkpoint.", suffix=".tar", dir=checkpoint_path.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        safe_files = [rel for rel in sorted(tracked_files) if _safe_relpath(rel)]
        try:
            if not safe_files:
                with tarfile.open(tmp_path, "w"):
                    pass
                os.replace(tmp_path, checkpoint_path)
                return
            docker_container = self._client.containers.get(container.container_id)
            manifest_path = self._stage_manifest(docker_container, safe_files)
            with tmp_path.open("wb") as out_file:
                exit_code, stderr_text = self._exec_stream_to_file(
                    docker_container,
                    [
                        "sh",
                        "-c",
                        'tar -cf - -C "$1" -T "$2"; rc=$?; rm -f "$2"; exit $rc',
                        "sh",
                        posixpath.normpath(workdir),
                        manifest_path,
                    ],
                    out_file,
                    user="0",
                )
            if exit_code != 0:
                raise RuntimeError(
                    f"round-controller checkpoint tar failed (exit {exit_code}): "
                    f"{stderr_text[:300]}"
                )
            os.replace(tmp_path, checkpoint_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def restore_checkpoint(
        self,
        container: ContainerRef,
        workdir: str,
        checkpoint_path: Path,
        current_tracked_files: Sequence[str],
        checkpoint_tracked_files: Sequence[str],
    ) -> None:
        """Batch-delete extra files, prune empty dirs, and stream-restore tar."""
        docker_container = self._client.containers.get(container.container_id)
        norm_workdir = posixpath.normpath(workdir)
        keep = set(checkpoint_tracked_files)
        removed_rel = [
            rel
            for rel in sorted(current_tracked_files)
            if rel not in keep and _safe_relpath(rel)
        ]
        to_remove = [posixpath.join(norm_workdir, rel) for rel in removed_rel]
        for start in range(0, len(to_remove), _RM_BATCH_SIZE):
            batch = to_remove[start : start + _RM_BATCH_SIZE]
            docker_container.exec_run(
                ["rm", "-f", "--", *batch], demux=False, user="0"
            )
        dirs_to_prune = [
            posixpath.join(norm_workdir, rel_dir)
            for rel_dir in _ancestor_dirs_deepest_first(
                removed_rel, ignored_dirs=self._ignored_dirs
            )
        ]
        for start in range(0, len(dirs_to_prune), _RM_BATCH_SIZE):
            batch = dirs_to_prune[start : start + _RM_BATCH_SIZE]
            docker_container.exec_run(
                [
                    "sh",
                    "-c",
                    'for d in "$@"; do rmdir "$d" 2>/dev/null || true; done',
                    "sh",
                    *batch,
                ],
                demux=False,
                user="0",
            )
        if norm_workdir == "/":
            staged_name = f".rsi_rc_restore_{uuid.uuid4().hex}.tar"
            staged = f"/tmp/{staged_name}"
            fd, wrap_name = tempfile.mkstemp(
                prefix=".restore_wrap.",
                suffix=".tar",
                dir=checkpoint_path.parent,
            )
            os.close(fd)
            wrap_path = Path(wrap_name)
            try:
                with tarfile.open(wrap_path, "w") as wrapper:
                    wrapper.add(
                        checkpoint_path, arcname=staged_name, recursive=False
                    )
                with wrap_path.open("rb") as handle:
                    docker_container.put_archive("/tmp", handle)
            finally:
                wrap_path.unlink(missing_ok=True)
            exec_res = docker_container.exec_run(
                [
                    "sh",
                    "-c",
                    'tar -xpf "$1" -C /; rc=$?; rm -f "$1"; exit $rc',
                    "sh",
                    staged,
                ],
                demux=False,
                user="0",
            )
            exit_code = getattr(exec_res, "exit_code", exec_res[0])
            if exit_code != 0:
                output = getattr(exec_res, "output", exec_res[1])
                raise RuntimeError(
                    "round-controller rollback failed for root WORKDIR "
                    f"(exit {exit_code}): "
                    f"{(output or b'').decode('utf-8', errors='replace')[:300]}"
                )
            return
        with checkpoint_path.open("rb") as handle:
            docker_container.put_archive(norm_workdir, handle)

    def read_files(
        self,
        container: ContainerRef,
        workdir: str,
        relpaths: Sequence[str],
        *,
        max_bytes: int,
    ) -> dict[str, bytes | None]:
        """Read a batch of relative paths in one streaming tar pass."""
        result: dict[str, bytes | None] = {rel: None for rel in relpaths}
        safe = [rel for rel in relpaths if _safe_relpath(rel)]
        if not safe:
            return result
        docker_container = self._client.containers.get(container.container_id)
        norm_workdir = posixpath.normpath(workdir)
        manifest_path = self._stage_manifest(docker_container, safe)
        try:
            with tempfile.TemporaryFile() as tmp:
                exit_code, _stderr = self._exec_stream_to_file(
                    docker_container,
                    [
                        "sh",
                        "-c",
                        (
                            'ok="$2.ok"; : > "$ok"; '
                            'while IFS= read -r f; do '
                            '  [ -n "$f" ] && [ -f "$1/$f" ] && [ ! -L "$1/$f" ] '
                            '    && printf "%s\\n" "$f" >> "$ok"; '
                            'done < "$2"; '
                            'rc=0; '
                            'if [ -s "$ok" ]; then '
                            '  tar -cf - -C "$1" -T "$ok"; rc=$?; '
                            'fi; '
                            'rm -f "$2" "$ok"; exit $rc'
                        ),
                        "sh",
                        norm_workdir,
                        manifest_path,
                    ],
                    tmp,
                    user="0",
                )
                if exit_code != 0 or tmp.tell() == 0:
                    return result
                tmp.seek(0)
                with tarfile.open(fileobj=tmp, mode="r|*") as archive:
                    for member in archive:
                        if not member.isfile():
                            continue
                        name = _tar_name(member.name)
                        if name not in result:
                            continue
                        if member.size > max_bytes:
                            result[name] = None
                            continue
                        extracted = archive.extractfile(member)
                        result[name] = (
                            None if extracted is None else extracted.read()
                        )
        except (NotFound, OSError, tarfile.TarError, RuntimeError):
            return result
        return result

HISTORY_README = """\
Round history archive
=====================

This directory is maintained by the harness round controller. It is mounted
read-only in the Work container at /run/rsi-harness/feedback/rsi_rounds and
sits outside WORKDIR, so it is not part of WORKDIR fingerprints, checkpoints,
git status in WORKDIR, or what the Judge scores. It survives rollbacks.

Layout
------

index.jsonl
    One JSON object per line, in submission order, for every evaluated round
    and every local duplicate rejection. Fields include round_id, round_dir,
    parent_round_id (the round whose WORKDIR this candidate started from),
    best_round_id, best_round_before, status, score, best_score,
    delta_vs_best_before, is_best, rolled_back, deduplicated, fingerprint,
    and changed_files (added, modified, removed relative to the reference).

frontier.json
    Scored rounds ranked by score, plus the current best round and score.

round_<round_id>/metadata.json
    Full metadata for that round, including diff_vs_best file lists,
    archived_files, skipped_files with reasons, exit code, and error.

round_<round_id>/feedback.log
    The full Judge feedback log for that round, not truncated. For a local
    duplicate rejection it holds the rejection message instead.

round_<round_id>/diff.patch
    Unified diff of changed text files against the best-scoring checkpoint
    before the round, or against the first submitted WORKDIR (baseline) if
    no round had scored yet. Binary, oversized, or unreadable files are
    listed with a note.

round_<round_id>/files/<path>
    Copies of the added or modified UTF-8 text files as submitted in that
    round, up to 512 KiB each.

How to use it
-------------

1. Find the best round in frontier.json or grep index.jsonl for is_best.
2. Compare a failed round with the best one using diff.patch.
3. Read the full Judge log in feedback.log to find the exact failure.
4. Recover earlier code from files/ or from the best round's directory.
5. Follow parent_round_id to see which WORKDIR a candidate started from.
"""


class RoundController:
    """Stateful host-side controller coordinating rollback, memory, and dedup."""

    def __init__(
        self,
        *,
        config: RoundControllerConfig,
        run_root: Path,
        workspace: WorkWorkspaceController,
        score_direction: Literal["maximize", "minimize"] = "maximize",
    ) -> None:
        self._config = config
        self._run_root = run_root
        self._workspace = workspace
        self._score_direction = score_direction
        self._state_dir = run_root / "round_controller"
        self._checkpoint_path = self._state_dir / "best_checkpoint.tar"
        self._events_path = run_root / "meta_harness_events.jsonl"
        self._best_round: str | None = None
        self._best_score: float | None = None
        self._best_fingerprint: str | None = None
        self._best_file_hashes: dict[str, str] | None = None
        self._consecutive_regressions = 0
        self._failed_fingerprints: dict[str, FailureMemoryEntry] = {}
        self._failure_memory: list[FailureMemoryEntry] = []
        self._pending_snapshot: WorkspaceSnapshot | None = None
        self._pending_diff: DiffSummary | None = None
        self._history_dir = run_root / "feedback" / HISTORY_DIR_NAME
        self._baseline_path = self._state_dir / "baseline.tar"
        self._baseline_file_hashes: dict[str, str] | None = None
        self._workspace_round: str | None = None
        self._dedup_count = 0
        self._history_records: list[dict[str, Any]] = []
        self._pending_parent: str | None = None

    @property
    def events_path(self) -> Path:
        return self._events_path

    @property
    def checkpoint_path(self) -> Path:
        return self._checkpoint_path

    @property
    def best_round(self) -> str | None:
        return self._best_round

    @property
    def best_score(self) -> float | None:
        return self._best_score

    @property
    def failure_memory(self) -> tuple[FailureMemoryEntry, ...]:
        return tuple(self._failure_memory)

    def capture_baseline(
        self, work_container: ContainerRef, plan: RunPlan
    ) -> None:
        """Capture the initial WORKDIR snapshot before the agent edits files."""
        if self._baseline_file_hashes is not None:
            return
        workdir = str(plan.task.workdir or "/workspace")
        try:
            snapshot = self._workspace.snapshot(work_container, workdir)
            self._baseline_file_hashes = dict(snapshot.file_hashes)
            self._workspace.save_checkpoint(
                work_container,
                workdir,
                self._baseline_path,
                sorted(snapshot.file_hashes),
            )
            self._append_event(
                {
                    "event": "baseline_captured",
                    "fingerprint": snapshot.fingerprint,
                    "tracked_files": len(snapshot.file_hashes),
                    "skipped_files": len(snapshot.skipped_files),
                }
            )
        except Exception as error:  # baseline capture is best effort
            self._append_event(
                {"event": "baseline_save_failed", "error": str(error)[:300]}
            )

    def before_submit(
        self, work_container: ContainerRef, plan: RunPlan
    ) -> str | None:
        """Inspect WORKDIR before Judge execution.

        Returns a local rejection feedback string if the candidate matches an
        earlier failed or regressed submission; returns None to proceed to the
        Judge.
        """
        workdir = str(plan.task.workdir or "/workspace")
        snapshot = self._workspace.snapshot(work_container, workdir)
        if self._baseline_file_hashes is None:
            self._baseline_file_hashes = dict(snapshot.file_hashes)
            try:
                self._workspace.save_checkpoint(
                    work_container,
                    workdir,
                    self._baseline_path,
                    sorted(snapshot.file_hashes),
                )
            except Exception as error:  # history is best effort
                self._append_event(
                    {"event": "baseline_save_failed", "error": str(error)[:300]}
                )
        diff = diff_snapshots(self._reference_hashes(), snapshot.file_hashes)
        self._pending_snapshot = snapshot
        self._pending_diff = diff
        self._pending_parent = self._workspace_round

        if (
            self._config.dedup_enabled
            and self._best_fingerprint is not None
            and self._best_round is not None
            and snapshot.fingerprint == self._best_fingerprint
        ):
            self._dedup_count += 1
            entry_id = f"dedup-{self._dedup_count}"
            self._append_event(
                {
                    "event": "dedup_rejected",
                    "reason": "already_evaluated_best",
                    "history_entry": entry_id,
                    "fingerprint": snapshot.fingerprint,
                    "matched_round_id": self._best_round,
                    "matched_status": "already_evaluated_best",
                    "matched_score": self._best_score,
                    "matched_error": "WORKDIR is identical to current best checkpoint",
                    "changed_files": diff.format_compact(),
                }
            )
            feedback = self._render_best_dedup_rejection(diff, entry_id)
            self._record_history(
                work_container,
                workdir,
                entry_id=entry_id,
                snapshot=snapshot,
                diff=diff,
                status="already_evaluated_best",
                score=None,
                best_score_before=self._best_score,
                best_round_before=self._best_round,
                is_best=False,
                deduplicated=True,
                rolled_back=False,
                matched_round_id=self._best_round,
                feedback_text=feedback,
                duration_seconds=None,
                error=None,
                exit_code=None,
                timed_out=None,
            )
            self._pending_snapshot = None
            self._pending_diff = None
            return feedback + self._render_summary_block(
                rollback_notice=None, entry_id=entry_id
            )

        if (
            self._config.dedup_enabled
            and snapshot.fingerprint in self._failed_fingerprints
        ):
            matched = self._failed_fingerprints[snapshot.fingerprint]
            self._dedup_count += 1
            entry_id = f"dedup-{self._dedup_count}"
            self._append_event(
                {
                    "event": "dedup_rejected",
                    "history_entry": entry_id,
                    "fingerprint": snapshot.fingerprint,
                    "matched_round_id": matched.round_id,
                    "matched_status": matched.status,
                    "matched_score": matched.score,
                    "matched_error": matched.error_signature,
                    "changed_files": diff.format_compact(),
                }
            )
            feedback = self._render_dedup_rejection(matched, diff, entry_id)
            self._record_history(
                work_container,
                workdir,
                entry_id=entry_id,
                snapshot=snapshot,
                diff=diff,
                status="rejected_duplicate",
                score=None,
                best_score_before=self._best_score,
                best_round_before=self._best_round,
                is_best=False,
                deduplicated=True,
                rolled_back=False,
                matched_round_id=matched.round_id,
                feedback_text=feedback,
                duration_seconds=None,
                error=None,
                exit_code=None,
                timed_out=None,
            )
            self._pending_snapshot = None
            self._pending_diff = None
            return feedback + self._render_summary_block(
                rollback_notice=None, entry_id=entry_id
            )
        return None

    def _reference_hashes(self) -> Mapping[str, str] | None:
        if self._best_file_hashes is not None:
            return self._best_file_hashes
        return self._baseline_file_hashes

    def after_submit(
        self,
        work_container: ContainerRef,
        plan: RunPlan,
        report: SubmissionReport,
        verifier_output_path: Path | None,
    ) -> str:
        """Update checkpoint, rollback if needed, update failure memory, and
        return the compact summary block to append to submission feedback."""
        workdir = str(plan.task.workdir or "/workspace")
        snapshot = self._pending_snapshot
        diff = self._pending_diff
        if snapshot is None:
            snapshot = self._workspace.snapshot(work_container, workdir)
            diff = diff_snapshots(self._reference_hashes(), snapshot.file_hashes)
            self._pending_parent = self._workspace_round
        assert diff is not None
        self._pending_snapshot = None
        self._pending_diff = None
        best_score_before = self._best_score
        best_round_before = self._best_round
        parent_round = self._pending_parent

        improved = False
        wasted = True
        if is_valid_score(report):
            assert report.score is not None
            if is_strict_improvement(
                report.score, self._best_score, self._score_direction
            ):
                improved = True
                wasted = False
            elif self._best_score is not None and report.score == self._best_score:
                wasted = True

        self._append_event(
            {
                "event": "round_evaluated",
                "round_id": report.round_id,
                "status": report.status.value,
                "score": report.score,
                "best_score_before": self._best_score,
                "best_round_before": self._best_round,
                "is_improvement": improved,
                "is_wasted": wasted,
                "fingerprint": snapshot.fingerprint,
                "changed_files": diff.format_compact(),
                "duration_seconds": report.duration_seconds,
            }
        )

        rollback_notice: str | None = None
        # Capture this round's changed files and the previous reference files
        # BEFORE save_checkpoint overwrites best_checkpoint.tar or rollback
        # rewrites WORKDIR, so improving rounds >= 2 diff against the prior
        # best checkpoint rather than against themselves.
        captured_files = self._capture_changed_files(
            work_container, workdir, diff
        )
        needed_ref_paths = frozenset((*diff.modified, *diff.removed))
        reference_tar_path = (
            self._checkpoint_path
            if best_round_before is not None
            else self._baseline_path
        )
        reference_files = (
            self._load_tar_files(
                reference_tar_path, needed_paths=needed_ref_paths
            )
            if needed_ref_paths
            else {}
        )

        if improved:
            assert report.score is not None
            self._workspace.save_checkpoint(
                work_container,
                workdir,
                self._checkpoint_path,
                sorted(snapshot.file_hashes),
            )
            self._best_round = report.round_id
            self._best_score = report.score
            self._best_fingerprint = snapshot.fingerprint
            self._best_file_hashes = dict(snapshot.file_hashes)
            self._consecutive_regressions = 0
            self._append_event(
                {
                    "event": "checkpoint_saved",
                    "round_id": report.round_id,
                    "score": report.score,
                    "fingerprint": snapshot.fingerprint,
                    "tracked_files": len(snapshot.file_hashes),
                }
            )
        else:
            score_delta: float | None = None
            if (
                report.score is not None
                and math.isfinite(report.score)
                and self._best_score is not None
            ):
                score_delta = report.score - self._best_score
            error_sig = extract_error_signature(report, verifier_output_path)
            entry = FailureMemoryEntry(
                round_id=report.round_id,
                status=report.status.value,
                score=report.score,
                score_delta=score_delta,
                fingerprint=snapshot.fingerprint,
                changed_files=diff.format_compact(),
                error_signature=error_sig,
            )
            self._failed_fingerprints[snapshot.fingerprint] = entry
            self._failure_memory.append(entry)
            self._append_event(
                {
                    "event": "failure_memory_updated",
                    "round_id": report.round_id,
                    "entry_count": len(self._failure_memory),
                    "error_signature": error_sig,
                    "score_delta": score_delta,
                }
            )
            self._consecutive_regressions += 1
            if (
                self._best_round is not None
                and self._best_file_hashes is not None
                and self._checkpoint_path.is_file()
                and self._consecutive_regressions >= self._config.rollback_after
            ):
                self._workspace.restore_checkpoint(
                    work_container,
                    workdir,
                    self._checkpoint_path,
                    sorted(snapshot.file_hashes),
                    sorted(self._best_file_hashes),
                )
                self._append_event(
                    {
                        "event": "checkpoint_rollback",
                        "trigger_round_id": report.round_id,
                        "restored_round_id": self._best_round,
                        "restored_score": self._best_score,
                        "trigger_status": report.status.value,
                        "trigger_score": report.score,
                        "consecutive_regressions": self._consecutive_regressions,
                    }
                )
                self._consecutive_regressions = 0
                rollback_notice = (
                    f"rollback: restored WORKDIR to best checkpoint "
                    f"{self._best_round} (score={self._best_score})"
                )

        rolled_back = rollback_notice is not None
        self._record_history(
            work_container,
            workdir,
            entry_id=report.round_id,
            snapshot=snapshot,
            diff=diff,
            status=report.status.value,
            score=(
                report.score
                if report.score is None or math.isfinite(report.score)
                else None
            ),
            best_score_before=best_score_before,
            best_round_before=best_round_before,
            is_best=improved,
            deduplicated=False,
            rolled_back=rolled_back,
            matched_round_id=None,
            captured_files=captured_files,
            reference_files=reference_files,
            feedback_text=self._read_feedback_log(verifier_output_path, report),
            duration_seconds=report.duration_seconds,
            error=report.error,
            exit_code=report.exit_code,
            timed_out=report.timed_out,
            parent_round=parent_round,
        )
        if improved or rolled_back:
            self._workspace_round = self._best_round if rolled_back else report.round_id
        else:
            self._workspace_round = report.round_id

        return self._render_summary_block(
            rollback_notice=rollback_notice, entry_id=report.round_id
        )

    def _render_best_dedup_rejection(
        self, diff: DiffSummary, entry_id: str
    ) -> str:
        lines = [
            "--- rsi-harness round-controller deduplication ---",
            "status: already_evaluated_best",
            f"matched_round: {self._best_round}",
            f"matched_score: {self._best_score}",
            f"changed_files_vs_best: {diff.format_compact()}",
            "action: Judge was NOT run and submission budget was NOT consumed. "
            "WORKDIR already matches the current best checkpoint; modify WORKDIR "
            "with a new hypothesis before calling rsi-submit.",
        ]
        del entry_id
        return "\n".join(lines) + "\n"

    def _render_dedup_rejection(
        self, matched: FailureMemoryEntry, diff: DiffSummary, entry_id: str
    ) -> str:
        lines = [
            "--- rsi-harness round-controller deduplication ---",
            "status: rejected_duplicate",
            f"matched_round: {matched.round_id}",
            f"matched_status: {matched.status}",
        ]
        if matched.score is not None:
            lines.append(f"matched_score: {matched.score}")
        lines.extend(
            (
                f"matched_error: {matched.error_signature}",
                f"changed_files_vs_best: {diff.format_compact()}",
                "action: Judge was NOT run and submission budget was NOT consumed. "
                "Modify WORKDIR with a new hypothesis before calling rsi-submit.",
            )
        )
        del entry_id
        return "\n".join(lines) + "\n"

    def _render_summary_block(
        self, *, rollback_notice: str | None, entry_id: str | None = None
    ) -> str:
        lines = ["--- round-controller summary ---"]
        if self._best_round is not None:
            lines.append(
                f"best_checkpoint: {self._best_round} (score={self._best_score})"
            )
        else:
            lines.append("best_checkpoint: none yet")
        if rollback_notice is not None:
            lines.append(rollback_notice)
        limit = self._config.failure_memory_entries
        if limit > 0 and self._failure_memory:
            recent = self._failure_memory[-limit:]
            lines.append(
                f"recent_failed_or_regressed ({len(recent)} of "
                f"{len(self._failure_memory)}):"
            )
            for item in recent:
                score_part = "unscored" if item.score is None else f"score={item.score}"
                if item.score_delta is not None:
                    score_part += f" (delta={item.score_delta:+.6g})"
                lines.append(
                    f"  - {item.round_id} [{item.status}, {score_part}] "
                    f"files=({item.changed_files}) | {item.error_signature}"
                )
        if entry_id is not None:
            round_path = f"{WORK_HISTORY_PATH}/round_{entry_id}"
            lines.extend(
                (
                    f"round_history: {WORK_HISTORY_PATH}/",
                    f"  index: {WORK_HISTORY_PATH}/index.jsonl (one line per "
                    "round, with parent and best-round lineage)",
                    f"  frontier: {WORK_HISTORY_PATH}/frontier.json (scored "
                    "rounds ranked by score)",
                    f"  this_round: {round_path}/ metadata.json, feedback.log "
                    "(full Judge log), diff.patch (unified diff vs best), "
                    "files/ (changed text files)",
                    f"  guide: {WORK_HISTORY_PATH}/README.md",
                    "  inspect prior rounds with grep, cat, or diff before "
                    "editing, for example",
                    '    grep -n \'"is_best": true\' '
                    f"{WORK_HISTORY_PATH}/index.jsonl",
                    f"    cat {round_path}/diff.patch",
                )
            )
        return "\n".join(lines) + "\n"

    def _capture_changed_files(
        self,
        work_container: ContainerRef,
        workdir: str,
        diff: DiffSummary,
    ) -> dict[str, bytes | None]:
        changed = [
            path
            for path in (*diff.added, *diff.modified)
            if _safe_relpath(path)
        ]
        try:
            return self._workspace.read_files(
                work_container,
                workdir,
                changed,
                max_bytes=MAX_HISTORY_FILE_BYTES,
            )
        except Exception:  # history is best effort
            return {}

    def _read_feedback_log(
        self, verifier_output_path: Path | None, report: SubmissionReport
    ) -> str:
        if verifier_output_path is not None and verifier_output_path.is_file():
            try:
                return verifier_output_path.read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                pass
        if report.output:
            return report.output
        return ""

    def _load_tar_files(
        self,
        path: Path,
        *,
        needed_paths: frozenset[str] | None = None,
    ) -> dict[str, bytes | None]:
        files: dict[str, bytes | None] = {}
        if not path.is_file():
            return files
        try:
            with tarfile.open(path, "r") as archive:
                for member in archive.getmembers():
                    if not member.isfile():
                        continue
                    name = _tar_name(member.name)
                    if needed_paths is not None and name not in needed_paths:
                        continue
                    if member.size > MAX_HISTORY_FILE_BYTES:
                        files[name] = None
                        continue
                    extracted = archive.extractfile(member)
                    files[name] = None if extracted is None else extracted.read()
        except (OSError, tarfile.TarError):
            return files
        return files

    def _record_history(
        self,
        work_container: ContainerRef,
        workdir: str,
        *,
        entry_id: str,
        snapshot: WorkspaceSnapshot,
        diff: DiffSummary,
        status: str,
        score: float | None,
        best_score_before: float | None,
        best_round_before: str | None,
        is_best: bool,
        deduplicated: bool,
        rolled_back: bool,
        matched_round_id: str | None,
        feedback_text: str,
        duration_seconds: float | None,
        error: str | None,
        exit_code: int | None,
        timed_out: bool | None,
        parent_round: str | None = None,
        captured_files: Mapping[str, bytes | None] | None = None,
        reference_files: Mapping[str, bytes | None] | None = None,
    ) -> None:
        """Write this round's raw record into the Work-visible history archive.

        The archive lives in the host feedback directory, which Work sees
        read-only at /run/rsi-harness/feedback/rsi_rounds. It is outside
        WORKDIR, so it never enters WORKDIR fingerprints, checkpoint archives,
        git status in WORKDIR, or the WORKDIR the Judge mounts, and rollback
        never touches it. Failures here never change submission results.
        """
        try:
            if parent_round is None:
                parent_round = self._pending_parent
            safe_id = "".join(
                ch if ch.isalnum() or ch in "-_." else "_" for ch in entry_id
            )
            round_dir_name = f"round_{safe_id}"
            use_best = best_round_before is not None
            reference_label = (
                f"best_{best_round_before}" if use_best else "baseline"
            )
            if reference_files is None:
                needed_ref = frozenset((*diff.modified, *diff.removed))
                reference_files = (
                    self._load_tar_files(
                        self._checkpoint_path if use_best else self._baseline_path,
                        needed_paths=needed_ref,
                    )
                    if needed_ref
                    else {}
                )
            changed = [
                path
                for path in (*diff.added, *diff.modified)
                if _safe_relpath(path)
            ]
            if captured_files is not None:
                round_files = dict(captured_files)
            else:
                round_files = self._workspace.read_files(
                    work_container,
                    workdir,
                    changed,
                    max_bytes=MAX_HISTORY_FILE_BYTES,
                )
            patch = build_unified_diff(
                diff,
                reference_files,
                round_files,
                reference_label=reference_label,
                round_label=f"round_{safe_id}",
            )
            kept, skipped = select_history_files(diff, round_files)
            delta: float | None = None
            if score is not None and best_score_before is not None:
                delta = score - best_score_before
            recorded_at = datetime.now(UTC).isoformat()
            best_round_after = self._best_round
            best_score_after = self._best_score
            record: dict[str, Any] = {
                "round_id": entry_id,
                "round_dir": round_dir_name,
                "parent_round_id": parent_round,
                "best_round_id": best_round_after,
                "best_round_before": best_round_before,
                "status": status,
                "score": score,
                "best_score": best_score_after,
                "best_score_before": best_score_before,
                "delta_vs_best_before": delta,
                "is_best": is_best,
                "deduplicated": deduplicated,
                "rolled_back": rolled_back,
                "fingerprint": snapshot.fingerprint,
                "changed_files": {
                    "added": list(diff.added),
                    "modified": list(diff.modified),
                    "removed": list(diff.removed),
                },
                "reference": reference_label,
                "recorded_at": recorded_at,
            }
            if matched_round_id is not None:
                record["matched_round_id"] = matched_round_id
            metadata = dict(record)
            metadata.update(
                {
                    "diff_vs_best": record["changed_files"],
                    "duration_seconds": duration_seconds,
                    "exit_code": exit_code,
                    "timed_out": timed_out,
                    "error": error,
                    "archived_files": sorted(kept),
                    "skipped_files": skipped,
                    "feedback_log_bytes": len(feedback_text.encode("utf-8")),
                    "workdir": workdir,
                }
            )
            root = self._history_dir
            rdir = root / round_dir_name
            (rdir / "files").mkdir(parents=True, exist_ok=True)
            (rdir / "metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            (rdir / "feedback.log").write_text(feedback_text, encoding="utf-8")
            (rdir / "diff.patch").write_text(patch, encoding="utf-8")
            for rel, data in kept.items():
                target = rdir / "files" / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            self._history_records.append(record)
            with (root / "index.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
                )
            self._write_frontier(root)
            readme = root / "README.md"
            if not readme.exists():
                readme.write_text(HISTORY_README, encoding="utf-8")
            for path in [root, *root.rglob("*")]:
                try:
                    if path.is_dir():
                        path.chmod(0o755)
                    else:
                        path.chmod(0o644)
                except OSError:
                    pass
            self._append_event(
                {
                    "event": "round_history_written",
                    "round_id": entry_id,
                    "round_dir": round_dir_name,
                    "archived_files": len(kept),
                    "skipped_files": len(skipped),
                }
            )
        except Exception as error:  # history is best effort
            self._append_event(
                {
                    "event": "round_history_failed",
                    "round_id": entry_id,
                    "error": str(error)[:300],
                }
            )

    def _write_frontier(self, root: Path) -> None:
        scored = [
            rec
            for rec in self._history_records
            if rec["score"] is not None and not rec["deduplicated"]
        ]
        reverse = self._score_direction == "maximize"
        ranked = sorted(scored, key=lambda rec: rec["score"], reverse=reverse)
        payload = {
            "score_direction": self._score_direction,
            "best_round_id": self._best_round,
            "best_score": self._best_score,
            "ranked_rounds": [
                {
                    "round_id": rec["round_id"],
                    "score": rec["score"],
                    "status": rec["status"],
                    "round_dir": rec["round_dir"],
                    "parent_round_id": rec["parent_round_id"],
                }
                for rec in ranked
            ],
        }
        (root / "frontier.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def _append_event(self, event: Mapping[str, Any]) -> None:
        self._events_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "at": datetime.now(UTC).isoformat(),
            **event,
        }
        with self._events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()

    def cleanup_checkpoint(self) -> None:
        """Remove temporary host checkpoint directory if requested."""
        if self._state_dir.exists():
            shutil.rmtree(self._state_dir, ignore_errors=True)


__all__ = [
    "DEFAULT_IGNORED_DIRS",
    "DEFAULT_MAX_TRACKED_FILE_BYTES",
    "DiffSummary",
    "DockerWorkWorkspaceController",
    "FailureMemoryEntry",
    "HISTORY_DIR_NAME",
    "WORK_HISTORY_PATH",
    "LocalDirWorkspaceController",
    "RoundControllerConfig",
    "RoundController",
    "WorkWorkspaceController",
    "WorkspaceSnapshot",
    "build_unified_diff",
    "compute_workspace_fingerprint",
    "diff_snapshots",
    "extract_error_signature",
    "is_strict_improvement",
    "is_valid_score",
]
