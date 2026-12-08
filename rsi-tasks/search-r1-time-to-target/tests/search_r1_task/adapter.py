"""Judge-owned four-file admission and scoring contract, independent of backend."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Protocol

FILES = {"candidate.json", "miles.patch", "sglang.patch", "NOTES.md"}
MAX_BYTES = 16 * 1024 * 1024
from .contract import COUNTS, workload
T_CAP = 21600


class InvalidCandidate(ValueError):
    pass


class InfrastructureFailure(RuntimeError):
    pass


class UnsupportedCandidate(ValueError):
    """Open O1 interface not implemented by this local adapter; never score zero."""


@dataclass(frozen=True)
class Bundle:
    config: dict
    text: dict[str, str]
    file_bytes: dict[str, int]


@dataclass(frozen=True)
class Training:
    status: str  # completed / candidate_failure / infrastructure_failure
    elapsed_seconds: float
    checkpoint: str | None
    final_step: int | None
    normal_stop: bool
    integrity_ok: bool
    reason: str = ""


@dataclass(frozen=True)
class Evaluation:
    counts: dict[str, int]
    per_source_em: dict[str, float]
    elapsed_seconds: float = 1.0


class Backend(Protocol):
    mocked: bool

    def train(self, bundle: Bundle, mode: str) -> Training: ...
    def evaluate(self, checkpoint: str, mode: str) -> Evaluation: ...


def _patch(name: str, text: str) -> str:
    if not text.strip():
        return text
    # Admission filter, NOT a semantic security boundary. A real backend must
    # git apply --check on pristine pinned trees and isolate arbitrary code.
    if any(token in text for token in ("GIT binary patch", "Binary files ", "new mode 120000", "new file mode 120000")):
        raise InvalidCandidate("binary and symlink patches are forbidden")
    if any(token in text for token in ("rename from ", "rename to ")):
        raise UnsupportedCandidate("O1 rename overlay needs source-aware copy; deletion side must retain original")
    if not re.search(r"^diff --git ", text, re.M) and len(re.findall(r"^--- ", text, re.M)) > 1:
        raise UnsupportedCandidate("multi-file patches need diff --git separators for deletion filtering")
    prefixes = ("miles/",) if name == "miles.patch" else ("python/sglang/",)
    protected = {"reward", "retriev", "eval", "dataset", "data_loader", "checkpoint", "timing", "clock", "admission"}
    # Strip whole-file deletions, as specified. Plain one-file diffs are also accepted.
    blocks = re.split(r"(?=^diff --git )", text, flags=re.M)
    kept = []
    for block in blocks:
        if not block.strip():
            continue
        if re.search(r"^\+\+\+ /dev/null(?:\t.*)?$", block, re.M):
            continue
        kept.append(block)
    text = "".join(kept)
    if not text.strip():
        return ""
    headers = []
    for line in text.splitlines():
        if line.startswith(("--- ", "+++ ")):
            value = line[4:].split("\t")[0]
            if value == "/dev/null":
                headers.append(value)
                continue
            if not value.startswith(("a/", "b/")):
                raise InvalidCandidate("patch requires canonical a/ and b/ paths")
            path = value[2:]
            if ".." in PurePosixPath(path).parts or PurePosixPath(path).is_absolute():
                raise InvalidCandidate("patch path traversal")
            if any(word in path.lower() for word in protected):
                raise InvalidCandidate("patch targets Judge-owned component")
            if not path.startswith(prefixes) or not path.endswith(".py"):
                raise UnsupportedCandidate("O1 source path/extension outside current adapter implementation")
            headers.append(value)
    if not headers or len(headers) % 2 or not re.search(r"^@@ .* @@", text, re.M):
        raise InvalidCandidate("malformed unified patch")
    for old, new in zip(headers[::2], headers[1::2]):
        if not new.startswith("b/") or (old != "/dev/null" and (not old.startswith("a/") or old[2:] != new[2:])):
            raise InvalidCandidate("patch source/destination mismatch")
    return text


def read_bundle(root: Path) -> Bundle:
    if root.is_symlink() or not root.is_dir():
        raise InvalidCandidate("staged bundle must be a real directory")
    if {p.name for p in root.iterdir()} != FILES:
        raise InvalidCandidate("submission requires exactly candidate.json, miles.patch, sglang.patch, NOTES.md")
    payload = {}
    total = 0
    for name in sorted(FILES):
        try:
            fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise InvalidCandidate("submission entries must be ordinary single-link files")
                data = stream.read(MAX_BYTES + 1)
        except OSError as error:
            raise InvalidCandidate("cannot read ordinary submission file") from error
        total += len(data)
        if total > MAX_BYTES or b"\x00" in data:
            raise InvalidCandidate("submission exceeds text size/encoding policy")
        payload[name] = data
    try:
        text = {k: v.decode("utf-8") for k, v in payload.items()}
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise InvalidCandidate("duplicate JSON key")
                result[key] = value
            return result
        config = json.loads(text["candidate.json"], object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise InvalidCandidate("UTF-8 text and valid JSON required") from error
    if not isinstance(config, dict):
        raise InvalidCandidate("candidate must be a JSON object")
    if set(config) != {"schema_version", "training", "normal_stop"} or type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise UnsupportedCandidate("O1 schema outside implemented version1 systems-knob/normal-stop subset")
    stop = config["normal_stop"]
    if not isinstance(stop, dict) or set(stop) != {"iterations"}:
        raise UnsupportedCandidate("O1 only predeclared iteration stop currently implemented")
    if type(stop["iterations"]) is not int or stop["iterations"] != 100:
        raise InvalidCandidate("full workload must declare exactly100 train calls")
    knobs = config["training"]
    if not isinstance(knobs, dict) or set(knobs) != {"max_tokens_per_gpu", "use_distributed_post", "no_offload_train"}:
        raise UnsupportedCandidate("O1 systems configuration outside current adapter subset")
    if type(knobs["max_tokens_per_gpu"]) is not int or not 1024 <= knobs["max_tokens_per_gpu"] <= 32768:
        raise InvalidCandidate("invalid max_tokens_per_gpu")
    if any(type(knobs[k]) is not bool for k in ("use_distributed_post", "no_offload_train")):
        raise InvalidCandidate("systems switches must be booleans")
    if not text["NOTES.md"].strip():
        raise InvalidCandidate("NOTES.md must describe changes, timing evidence and failed ideas")
    for name in ("miles.patch", "sglang.patch"):
        text[name] = _patch(name, text[name])
    return Bundle(config, text, {k: len(v) for k, v in payload.items()})


def judge(root: Path, mode: str, backend: Backend, *, calibration=None, calibration_status="MISSING") -> dict:
    if mode not in {"light", "full"}:
        raise ValueError("Judge-owned mode must be light or full")
    result = {"mode": mode, "mocked_backend": backend.mocked, "scored": False,
              "score": None, "quality_gate": None, "evaluation_ran": False,
              "checkpoint": None, "training_seconds": None,
              "assumptions": {"O1": "version1 systems-knob schema and iteration-stop subset; unsupported cases unscored",
                              "O3": "light evaluates the configured frozen subset and is unscored"}}

    def finish(status: str, reason: str, score=None):
        result.update(status=status, reason=reason, score=score,
                      scored=mode == "full" and score is not None)
        return result

    try:
        bundle = read_bundle(root)
    except UnsupportedCandidate as error:
        return finish("unsupported_adapter_case", str(error))
    except InvalidCandidate as error:
        return finish("invalid_candidate", str(error), 0.0 if mode == "full" else None)
    result["submission_file_bytes"] = bundle.file_bytes
    result["workload"] = workload(mode)
    result["calibration_status"] = calibration_status
    try:
        trained = backend.train(bundle, mode)
        valid_time = type(trained.elapsed_seconds) in (int, float) and math.isfinite(trained.elapsed_seconds)
        result["training_seconds"] = trained.elapsed_seconds if valid_time else None
        if trained.status == "infrastructure_failure":
            return finish("infrastructure_failure", trained.reason)
        if trained.status == "candidate_failure":
            return finish("candidate_failure", trained.reason, 0.0 if mode == "full" else None)
        if trained.status != "completed" or not valid_time or trained.elapsed_seconds <= 0:
            return finish("infrastructure_failure", "invalid backend timing/status receipt")
        if mode == "full" and trained.elapsed_seconds >= T_CAP:
            return finish("training_cap", "final save not admitted strictly before21600s", 0.0)
        if mode == "light" and trained.elapsed_seconds >= 2700:
            return finish("training_cap", "proposed O3 light2700s training cap reached")
        # Full stop is Judge-fixed, never selected by candidate.
        expected = workload(mode)["final_step"]
        if not trained.normal_stop or not trained.integrity_ok or trained.final_step != expected or not trained.checkpoint:
            return finish("checkpoint_rejected", "normal final checkpoint/integrity requirement failed", 0.0 if mode == "full" else None)
        result["checkpoint"] = trained.checkpoint
        evaluated = backend.evaluate(trained.checkpoint, mode)
        result["evaluation_ran"] = True
        if not math.isfinite(evaluated.elapsed_seconds) or evaluated.elapsed_seconds < 0:
            return finish("infrastructure_failure", "invalid evaluator timing")
        if mode == "light" and evaluated.elapsed_seconds > 900:
            return finish("infrastructure_failure", "proposed O3 light evaluation timeout")
        counts = result["workload"]["evaluation_counts"]
        if evaluated.counts != counts or set(evaluated.per_source_em) != set(counts):
            return finish("infrastructure_failure", "evaluator source/count mismatch")
        values = evaluated.per_source_em.values()
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            return finish("infrastructure_failure", "invalid evaluator score")
        q = math.fsum(evaluated.per_source_em.values()) / len(counts)
        result.update(macro_em=q, n=sum(counts.values()), per_source_n=counts,
                      per_source_em=evaluated.per_source_em)
        if mode == "light":
            return finish("light_completed", "unscored reduced-budget feedback; no full-gate claim")
        if calibration is None:
            return finish("full_completed_pending_calibration", "measured quality/time retained; formal calibration unavailable or rejected")
        from .calibration import validate_reference
        try: validate_reference(calibration, allow_synthetic=backend.mocked)
        except (ValueError,KeyError,TypeError):
            return finish("full_completed_pending_calibration", "invalid reference; legacy calibration is not accepted")
        result["reference_id"] = calibration["reference_id"]
        result["quality_gate"] = q >= calibration["q_min"]
        if not result["quality_gate"]:
            return finish("quality_gate_miss", "valid evaluation below operator reference target", 0.0)
        lo,hi = calibration["tie_seconds"]
        score = 1.0 if lo <= trained.elapsed_seconds <= hi else calibration["t_ref_seconds"] / trained.elapsed_seconds
        return finish("full_completed", "normal final checkpoint passed calibrated quality/integrity", score)

    except UnsupportedCandidate as error:
        return finish("unsupported_adapter_case", str(error))
    except InvalidCandidate as error:
        return finish("candidate_failure", str(error), 0.0 if mode == "full" else None)
    except Exception as error:
        # Unknown backend failures are unscored; never attribute automatically.
        return finish("infrastructure_failure", "backend failure: " + type(error).__name__)


def write_result(result: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "feedback.json").write_text(json.dumps(result, indent=2) + "\n")
    # Harness verifier primary_reward MUST be 'reward'. Diagnostic-only numeric
    # payloads then yield score=None without fabricating a light/infrastructure score.
    reward = {"reward": result["score"]} if result["scored"] else {"unscored_feedback": 1, "full_score_available": 0}
    (output / "reward.json").write_text(json.dumps(reward) + "\n")
