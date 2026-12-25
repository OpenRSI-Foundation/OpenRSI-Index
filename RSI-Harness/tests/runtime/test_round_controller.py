"""Unit tests for the opt-in round controller and its round history archive."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rsi_harness.models import (
    CompileOptions,
    ContainerRef,
    EvaluationRequest,
    SubmissionReport,
    SubmissionStatus,
)
from rsi_harness.runtime.round_controller import (
    LocalDirWorkspaceController,
    RoundController,
    RoundControllerConfig,
    compute_workspace_fingerprint,
    diff_snapshots,
    extract_error_signature,
)
from rsi_harness.runtime.submissions import (
    SubmissionService,
    create_submission_app,
)
from tests.factories import make_run_plan
from tests.fakes import FakeClock


class _FakeArtifacts:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.final_rounds: list[tuple[str, str]] = []

    def record_final_round(self, round_id: str, source: str) -> None:
        self.final_rounds.append((round_id, source))


class _ScriptedEvaluator:
    """Returns pre-scripted SubmissionReports and writes host feedback logs."""

    def __init__(
        self,
        outcomes: list[tuple[SubmissionStatus, float | None, str | None, str]],
    ) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[EvaluationRequest] = []

    def evaluate(self, request: EvaluationRequest) -> SubmissionReport:
        self.calls.append(request)
        idx = len(self.calls) - 1
        status, score, error, log_text = self._outcomes[idx]
        request.verifier_output.parent.mkdir(parents=True, exist_ok=True)
        request.verifier_output.write_text(log_text, encoding="utf-8")
        rewards = {"reward": score} if score is not None else {}
        return SubmissionReport(
            round_id=request.round_id,
            status=status,
            score=score,
            rewards=rewards,
            exit_code=0 if status == SubmissionStatus.COMPLETED else 1,
            timed_out=False,
            duration_seconds=1.25,
            error=error,
        )


def _setup_service(
    tmp_path: Path,
    outcomes: list[tuple[SubmissionStatus, float | None, str | None, str]],
    *,
    round_controller_config: RoundControllerConfig | None = None,
    score_direction: str = "maximize",
    max_submissions: int | None = 10,
) -> tuple[
    SubmissionService,
    str,
    Path,
    Path,
    _ScriptedEvaluator,
    RoundController | None,
]:
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "strategy.toml").write_text("fps = 1.0\n", encoding="utf-8")

    run_root = tmp_path / "run_root"
    run_root.mkdir()
    plan = make_run_plan(tmp_path / "plan")
    plan = plan.model_copy(
        update={
            "task": plan.task.model_copy(
                update={"score_direction": score_direction}
            )
        }
    )
    evaluator = _ScriptedEvaluator(outcomes)
    artifacts = _FakeArtifacts(run_root)
    clock = FakeClock()

    controller: RoundController | None = None
    if round_controller_config is not None and round_controller_config.enabled:
        controller = RoundController(
            config=round_controller_config,
            run_root=run_root,
            workspace=LocalDirWorkspaceController(workdir),
            score_direction=score_direction,  # type: ignore[arg-type]
        )

    service = SubmissionService(
        evaluator=evaluator,
        artifact_writer=artifacts,
        clock=clock,
        round_controller=controller,
    )
    token = service.register(
        run_id="run-rc-1",
        run_plan=plan,
        work_container=ContainerRef(container_id="work-cid", role="work"),
        max_submissions=max_submissions,
    )
    return service, token, workdir, run_root, evaluator, controller


def _read_events(events_path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_stock_off_by_default_parity(tmp_path: Path) -> None:
    """When round_controller is disabled (default), behavior is 100% stock."""
    assert CompileOptions().meta_harness is False
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.50, None, "ok 0.50\n"),
        (SubmissionStatus.COMPLETED, 0.20, None, "ok 0.20\n"),
    ]
    service, token, workdir, run_root, evaluator, controller = _setup_service(
        tmp_path, outcomes, round_controller_config=None
    )
    assert controller is None
    r1 = service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 0.2\n", encoding="utf-8")
    r2 = service.submit(token)

    assert "round-controller" not in r1
    assert "round-controller" not in r2
    assert len(evaluator.calls) == 2
    # Stock does NOT restore best workspace after regression.
    assert (workdir / "strategy.toml").read_text(encoding="utf-8") == "fps = 0.2\n"
    assert not (run_root / "meta_harness_events.jsonl").exists()


def test_best_checkpoint_rollback_on_regression_and_error(tmp_path: Path) -> None:
    """Best checkpoint is saved on improvement and restored on regression/error."""
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.40, None, "round 1 ok\n"),
        (SubmissionStatus.COMPLETED, 0.65, None, "round 2 improved\n"),
        (SubmissionStatus.COMPLETED, 0.30, None, "round 3 regressed\n"),
        (
            SubmissionStatus.VERIFIER_ERROR,
            None,
            None,
            "Traceback (most recent call last):\nValueError: bad fps=-1\n",
        ),
    ]
    service, token, workdir, run_root, evaluator, controller = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(enabled=True, rollback_after=1),
    )
    assert controller is not None

    # Round 1: 0.40 -> saved
    fb1 = service.submit(token)
    assert "best_checkpoint: agent-1 (score=0.4)" in fb1
    assert "rollback:" not in fb1

    # Round 2: 0.65 -> new best saved
    (workdir / "strategy.toml").write_text("fps = 2.0\n", encoding="utf-8")
    fb2 = service.submit(token)
    assert "best_checkpoint: agent-2 (score=0.65)" in fb2
    assert controller.best_round == "agent-2"
    assert controller.best_score == 0.65

    # Round 3: 0.30 -> regression + added junk file -> rolled back to agent-2
    (workdir / "strategy.toml").write_text("fps = 99.0\n", encoding="utf-8")
    (workdir / "junk.py").write_text("broken = True\n", encoding="utf-8")
    fb3 = service.submit(token)
    assert "rollback: restored WORKDIR to best checkpoint agent-2 (score=0.65)" in fb3
    assert (workdir / "strategy.toml").read_text(encoding="utf-8") == "fps = 2.0\n"
    assert not (workdir / "junk.py").exists()

    # Round 4: verifier error -> rolled back again and error signature captured
    (workdir / "strategy.toml").write_text("fps = -1\n", encoding="utf-8")
    fb4 = service.submit(token)
    assert "rollback: restored WORKDIR to best checkpoint agent-2 (score=0.65)" in fb4
    assert "ValueError: bad fps=-1" in fb4
    assert (workdir / "strategy.toml").read_text(encoding="utf-8") == "fps = 2.0\n"
    assert len(evaluator.calls) == 4

    events = _read_events(run_root / "meta_harness_events.jsonl")
    rollbacks = [e for e in events if e["event"] == "checkpoint_rollback"]
    saves = [e for e in events if e["event"] == "checkpoint_saved"]
    assert len(saves) == 2
    assert len(rollbacks) == 2
    assert rollbacks[0]["trigger_round_id"] == "agent-3"
    assert rollbacks[1]["trigger_round_id"] == "agent-4"


def test_rollback_after_threshold_and_minimize_direction(tmp_path: Path) -> None:
    """Respects rollback_after > 1 and minimize score_direction."""
    outcomes = [
        (SubmissionStatus.COMPLETED, 10.0, None, "lat 10\n"),
        (SubmissionStatus.COMPLETED, 12.0, None, "lat 12\n"),
        (SubmissionStatus.COMPLETED, 15.0, None, "lat 15\n"),
    ]
    service, token, workdir, _run_root, _eval, controller = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(enabled=True, rollback_after=2),
        score_direction="minimize",
    )
    assert controller is not None

    service.submit(token)
    assert controller.best_score == 10.0

    # First regression: below threshold (1 < 2), no rollback yet
    (workdir / "strategy.toml").write_text("batch = 4\n", encoding="utf-8")
    fb2 = service.submit(token)
    assert "rollback:" not in fb2
    assert (workdir / "strategy.toml").read_text(encoding="utf-8") == "batch = 4\n"

    # Second consecutive regression: hits threshold (2 >= 2), restores agent-1
    (workdir / "strategy.toml").write_text("batch = 8\n", encoding="utf-8")
    fb3 = service.submit(token)
    assert "rollback: restored WORKDIR to best checkpoint agent-1 (score=10.0)" in fb3
    assert (workdir / "strategy.toml").read_text(encoding="utf-8") == "fps = 1.0\n"


def test_repeat_hypothesis_deduplication_rejects_before_judge(tmp_path: Path) -> None:
    """Exact duplicate of a prior failed/regressed workspace is rejected locally."""
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.50, None, "good 0.50\n"),
        (SubmissionStatus.COMPLETED, 0.25, None, "bad 0.25\n"),
        (SubmissionStatus.COMPLETED, 0.70, None, "great 0.70\n"),
    ]
    service, token, workdir, run_root, evaluator, _ctrl = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(
            enabled=True, rollback_after=1, dedup_enabled=True
        ),
        max_submissions=3,
    )

    # Round 1: 0.50 (best)
    service.submit(token)

    # Round 2: 0.25 (regressed -> rolled back to 0.50)
    (workdir / "strategy.toml").write_text("fps = 0.1\n", encoding="utf-8")
    service.submit(token)
    assert len(evaluator.calls) == 2

    # Agent re-applies the exact same failed change and submits again:
    (workdir / "strategy.toml").write_text("fps = 0.1\n", encoding="utf-8")
    dedup_fb = service.submit(token)
    assert "status: rejected_duplicate" in dedup_fb
    assert "matched_round: agent-2" in dedup_fb
    assert "matched_score: 0.25" in dedup_fb
    assert "Judge was NOT run" in dedup_fb
    # Judge was NOT called and budget was NOT consumed!
    assert len(evaluator.calls) == 2

    # Now agent tries a genuinely new hypothesis -> Judge runs as agent-3
    (workdir / "strategy.toml").write_text("fps = 3.0\n", encoding="utf-8")
    fb3 = service.submit(token)
    assert "round: agent-3" in fb3
    assert "best_checkpoint: agent-3 (score=0.7)" in fb3
    assert len(evaluator.calls) == 3

    events = _read_events(run_root / "meta_harness_events.jsonl")
    dedups = [e for e in events if e["event"] == "dedup_rejected"]
    assert len(dedups) == 1
    assert dedups[0]["matched_round_id"] == "agent-2"


def test_structured_failure_memory_cap_and_http_app(tmp_path: Path) -> None:
    """Failure memory respects max entries and works through FastAPI HTTP route."""
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.50, None, "ok\n"),
        (SubmissionStatus.VERIFIER_ERROR, None, None, "RuntimeError: fail 1\n"),
        (SubmissionStatus.VERIFIER_ERROR, None, None, "RuntimeError: fail 2\n"),
        (SubmissionStatus.VERIFIER_ERROR, None, None, "RuntimeError: fail 3\n"),
    ]
    service, token, workdir, _run_root, _eval, _ctrl = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(
            enabled=True, rollback_after=1, failure_memory_entries=2
        ),
    )
    client = TestClient(create_submission_app(service))
    headers = {"Authorization": f"Bearer {token}"}

    r1 = client.post("/api/v1/submit", headers=headers)
    assert r1.status_code == 200

    for idx in (1, 2, 3):
        (workdir / "strategy.toml").write_text(f"try = {idx}\n", encoding="utf-8")
        resp = client.post("/api/v1/submit", headers=headers)
        assert resp.status_code == 200
        last_body = resp.text

    assert "recent_failed_or_regressed (2 of 3):" in last_body
    assert "RuntimeError: fail 1" not in last_body
    assert "RuntimeError: fail 2" in last_body
    assert "RuntimeError: fail 3" in last_body


def test_helpers_diff_fingerprint_and_error_signature(tmp_path: Path) -> None:
    fp1 = compute_workspace_fingerprint({"a.py": "111", "b.py": "222"})
    fp2 = compute_workspace_fingerprint({"b.py": "222", "a.py": "111"})
    assert fp1 == fp2

    diff = diff_snapshots(
        {"a.py": "111", "old.py": "999"},
        {"a.py": "333", "new.py": "444"},
    )
    assert diff.added == ("new.py",)
    assert diff.modified == ("a.py",)
    assert diff.removed == ("old.py",)
    assert diff.format_compact() == "+new.py, ~a.py, -old.py"

    log_file = tmp_path / "agent-1.log"
    log_file.write_text("info line\nCUDA out of memory. Tried to allocate 4 GiB\n")
    report = SubmissionReport(
        round_id="agent-1",
        status=SubmissionStatus.VERIFIER_ERROR,
        exit_code=1,
    )
    sig = extract_error_signature(report, log_file)
    assert "CUDA out of memory" in sig


def test_dedup_disabled_allows_identical_resubmission(tmp_path: Path) -> None:
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.50, None, "ok 0.50\n"),
        (SubmissionStatus.COMPLETED, 0.25, None, "bad 0.25\n"),
        (SubmissionStatus.COMPLETED, 0.25, None, "bad again 0.25\n"),
    ]
    service, token, workdir, _run_root, evaluator, _ctrl = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(
            enabled=True, rollback_after=1, dedup_enabled=False
        ),
    )
    service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 0.1\n", encoding="utf-8")
    service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 0.1\n", encoding="utf-8")
    fb3 = service.submit(token)
    assert "round: agent-3" in fb3
    assert len(evaluator.calls) == 3


def _history(run_root: Path) -> Path:
    return run_root / "feedback" / "rsi_rounds"


def _index(run_root: Path) -> list[dict[str, Any]]:
    return _read_events(_history(run_root) / "index.jsonl")


def test_history_archive_records_raw_rounds_and_lineage(tmp_path: Path) -> None:
    long_log = "start\n" + "".join(f"detail line {i}\n" for i in range(400))
    long_log += "ValueError: bad tile size\n" + "tail\n" * 50
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.40, None, "round 1 ok\n"),
        (SubmissionStatus.COMPLETED, 0.65, None, "round 2 improved\n"),
        (SubmissionStatus.VERIFIER_ERROR, None, None, long_log),
    ]
    service, token, workdir, run_root, _ev, _ctrl = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(enabled=True, rollback_after=1),
    )
    fb1 = service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 2.0\n", encoding="utf-8")
    (workdir / "kernel.py").write_text("TILE = 16\n", encoding="utf-8")
    service.submit(token)
    (workdir / "kernel.py").write_text("TILE = 0\n", encoding="utf-8")
    (workdir / "extra.py").write_text("x = 1\n", encoding="utf-8")
    fb3 = service.submit(token)

    hist = _history(run_root)
    index = _index(run_root)
    assert [row["round_id"] for row in index] == ["agent-1", "agent-2", "agent-3"]
    assert index[0]["parent_round_id"] is None
    assert index[1]["parent_round_id"] == "agent-1"
    assert index[1]["is_best"] is True
    third = index[2]
    assert third["parent_round_id"] == "agent-2"
    assert third["best_round_before"] == "agent-2"
    assert third["best_round_id"] == "agent-2"
    assert third["rolled_back"] is True
    assert third["deduplicated"] is False
    assert third["changed_files"] == {
        "added": ["extra.py"],
        "modified": ["kernel.py"],
        "removed": [],
    }

    r3 = hist / "round_agent-3"
    meta = json.loads((r3 / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "verifier_error"
    assert meta["rolled_back"] is True
    assert meta["reference"] == "best_agent-2"
    assert meta["diff_vs_best"]["added"] == ["extra.py"]
    # Full, uncompressed Judge log.
    assert (r3 / "feedback.log").read_text(encoding="utf-8") == long_log
    patch = (r3 / "diff.patch").read_text(encoding="utf-8")
    assert "--- best_agent-2/kernel.py" in patch
    assert "-TILE = 16" in patch
    assert "+TILE = 0" in patch
    assert "+++ round_agent-3/extra.py" in patch
    assert (r3 / "files" / "kernel.py").read_text(encoding="utf-8") == "TILE = 0\n"
    assert (r3 / "files" / "extra.py").read_text(encoding="utf-8") == "x = 1\n"

    frontier = json.loads((hist / "frontier.json").read_text(encoding="utf-8"))
    assert frontier["best_round_id"] == "agent-2"
    assert [r["round_id"] for r in frontier["ranked_rounds"]] == [
        "agent-2",
        "agent-1",
    ]
    assert (hist / "README.md").is_file()

    # Rollback restored the best WORKDIR but kept every history record.
    assert (workdir / "kernel.py").read_text(encoding="utf-8") == "TILE = 16\n"
    assert not (workdir / "extra.py").exists()
    assert (hist / "round_agent-1" / "feedback.log").is_file()
    assert (hist / "round_agent-2" / "diff.patch").is_file()

    # Feedback points the agent at the archive.
    assert "round_history: /run/rsi-harness/feedback/rsi_rounds/" in fb1
    assert "/run/rsi-harness/feedback/rsi_rounds/round_agent-3/" in fb3
    # The archive never lands inside WORKDIR.
    assert not (workdir / "rsi_rounds").exists()
    assert not (workdir / ".rsi_rounds").exists()


def test_history_records_dedup_rejection_and_binary_skip(tmp_path: Path) -> None:
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.50, None, "good\n"),
        (SubmissionStatus.COMPLETED, 0.25, None, "bad\n"),
    ]
    service, token, workdir, run_root, evaluator, _ctrl = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(enabled=True, rollback_after=1),
    )
    service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 0.1\n", encoding="utf-8")
    (workdir / "blob.bin").write_bytes(b"\x00\x01\x02")
    service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 0.1\n", encoding="utf-8")
    (workdir / "blob.bin").write_bytes(b"\x00\x01\x02")
    fb = service.submit(token)
    assert "status: rejected_duplicate" in fb
    assert "round_dedup-1/" in fb
    assert len(evaluator.calls) == 2

    index = _index(run_root)
    assert [row["round_id"] for row in index] == ["agent-1", "agent-2", "dedup-1"]
    dedup = index[2]
    assert dedup["deduplicated"] is True
    assert dedup["matched_round_id"] == "agent-2"
    assert dedup["status"] == "rejected_duplicate"
    d1 = _history(run_root) / "round_dedup-1"
    assert "rejected_duplicate" in (d1 / "feedback.log").read_text(encoding="utf-8")

    r2 = _history(run_root) / "round_agent-2"
    meta = json.loads((r2 / "metadata.json").read_text(encoding="utf-8"))
    assert meta["skipped_files"] == {"blob.bin": "binary file"}
    assert not (r2 / "files" / "blob.bin").exists()
    assert "binary file" in (r2 / "diff.patch").read_text(encoding="utf-8")
    assert "-fps = 1.0" in (r2 / "diff.patch").read_text(encoding="utf-8")


def test_history_excluded_from_fingerprint_and_default_off(tmp_path: Path) -> None:
    workdir = tmp_path / "ws"
    workdir.mkdir()
    (workdir / "a.py").write_text("a = 1\n", encoding="utf-8")
    controller = LocalDirWorkspaceController(workdir)
    ref = ContainerRef(container_id="x", role="work")
    before = controller.snapshot(ref, "/workspace").fingerprint
    (workdir / ".rsi_rounds").mkdir()
    (workdir / ".rsi_rounds" / "index.jsonl").write_text("{}\n", encoding="utf-8")
    assert controller.snapshot(ref, "/workspace").fingerprint == before

    outcomes = [(SubmissionStatus.COMPLETED, 0.5, None, "ok\n")]
    service, token, workdir2, run_root, _ev, ctrl = _setup_service(
        tmp_path, outcomes, round_controller_config=None
    )
    fb = service.submit(token)
    assert ctrl is None
    assert "round_history" not in fb
    assert not _history(run_root).exists()
    assert not (run_root / "round_controller").exists()


def test_unified_diff_helper_handles_removed_and_added() -> None:
    from rsi_harness.runtime.round_controller import build_unified_diff

    diff = diff_snapshots(
        {"keep.py": "1", "gone.py": "2"}, {"keep.py": "3", "new.py": "4"}
    )
    patch = build_unified_diff(
        diff,
        {"keep.py": b"x = 1\n", "gone.py": b"y = 2\n"},
        {"keep.py": b"x = 3\n", "new.py": b"z = 4\n"},
        reference_label="best_agent-1",
        round_label="round_agent-2",
    )
    assert "--- best_agent-1/gone.py" in patch
    assert "+++ /dev/null" in patch
    assert "--- /dev/null" in patch
    assert "+z = 4" in patch
    assert "-x = 1" in patch


def test_baseline_diff_hunks_on_multi_improvements_regression_and_best_dedup(
    tmp_path: Path,
) -> None:
    """Verify baseline capture before round 1, real unified diff hunks on
    round 1, round 2 (second improvement), and round 3 (regression), empty
    directory pruning on rollback, best-checkpoint re-submission dedup, and
    checkpoint cleanup on close."""
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.50, None, "round 1 ok 0.50\n"),
        (SubmissionStatus.COMPLETED, 0.80, None, "round 2 ok 0.80\n"),
        (SubmissionStatus.COMPLETED, 0.10, None, "round 3 regressed 0.10\n"),
    ]
    service, token, workdir, run_root, evaluator, controller = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(
            enabled=True, rollback_after=1
        ),
    )
    assert controller is not None

    # Round 1: modify baseline strategy.toml and add helper.py
    (workdir / "strategy.toml").write_text("fps = 2.0\n", encoding="utf-8")
    (workdir / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    service.submit(token)

    hist = run_root / "feedback" / "rsi_rounds"
    patch1 = (hist / "round_agent-1" / "diff.patch").read_text(encoding="utf-8")
    assert "-fps = 1.0" in patch1, patch1
    assert "+fps = 2.0" in patch1, patch1
    assert "+VALUE = 1" in patch1, patch1
    assert (hist / "round_agent-1" / "files" / "strategy.toml").is_file()
    assert (hist / "round_agent-1" / "files" / "helper.py").is_file()

    # Round 2 (second improvement): modify strategy.toml, remove helper.py, add fast.py
    (workdir / "strategy.toml").write_text("fps = 3.0\n", encoding="utf-8")
    (workdir / "helper.py").unlink()
    (workdir / "fast.py").write_text("SPEED = 3\n", encoding="utf-8")
    service.submit(token)

    patch2 = (hist / "round_agent-2" / "diff.patch").read_text(encoding="utf-8")
    assert "-fps = 2.0" in patch2, patch2
    assert "+fps = 3.0" in patch2, patch2
    assert "-VALUE = 1" in patch2, patch2
    assert "+SPEED = 3" in patch2, patch2
    assert (hist / "round_agent-2" / "files" / "fast.py").is_file()

    # Round 3 (regression): break strategy.toml and add bad_dir/junk.py -> rollback
    (workdir / "strategy.toml").write_text("fps = 0.0\n", encoding="utf-8")
    (workdir / "bad_dir").mkdir()
    (workdir / "bad_dir" / "junk.py").write_text("BROKEN = True\n", encoding="utf-8")
    r3 = service.submit(token)
    assert "rollback: restored WORKDIR to best checkpoint agent-2" in r3

    patch3 = (hist / "round_agent-3" / "diff.patch").read_text(encoding="utf-8")
    assert "-fps = 3.0" in patch3, patch3
    assert "+fps = 0.0" in patch3, patch3
    assert "+BROKEN = True" in patch3, patch3
    assert (workdir / "strategy.toml").read_text(encoding="utf-8") == "fps = 3.0\n"
    assert not (workdir / "bad_dir" / "junk.py").exists()
    assert not (workdir / "bad_dir").exists()

    # Round 4: unchanged re-submission of best checkpoint -> rejected locally
    calls_before = len(evaluator.calls)
    failures_before = len(controller.failure_memory)
    r4 = service.submit(token)
    assert len(evaluator.calls) == calls_before
    assert "status: already_evaluated_best" in r4
    assert "matched_round: agent-2" in r4
    assert len(controller.failure_memory) == failures_before

    index = [
        json.loads(line)
        for line in (hist / "index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert index[-1]["round_id"] == "dedup-1"
    assert index[-1]["status"] == "already_evaluated_best"
    assert index[-1]["deduplicated"] is True
    assert index[-1]["rolled_back"] is False

    # Teardown cleans up temporary checkpoint tarballs but keeps history & events
    assert controller.checkpoint_path.is_file()
    service.close()
    assert not controller.checkpoint_path.exists()
    assert controller.events_path.is_file()
    assert (hist / "index.jsonl").is_file()
