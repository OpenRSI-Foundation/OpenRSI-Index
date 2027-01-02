from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import rsi_harness.runtime.round_controller as rc
from rsi_harness.cli import app
from rsi_harness.models import (
    CompileOptions,
    ContainerRef,
    SubmissionStatus,
)
from rsi_harness.runtime.round_controller import (
    HISTORY_README,
    DockerWorkWorkspaceController,
    LocalDirWorkspaceController,
    NonWorkContainerError,
    RoundController,
    RoundControllerConfig,
    _safe_relpath,
)
from rsi_harness.runtime.submissions import SubmissionService
from tests.factories import make_run_plan
from tests.fakes import FakeClock
from tests.runtime.test_round_controller import (
    _FakeArtifacts,
    _ScriptedEvaluator,
    _setup_service,
)

WORK = ContainerRef(container_id="work-cid", role="work")
NON_WORK = [
    ContainerRef(container_id="judge-cid", role="judge"),
    ContainerRef(container_id="helper-cid", role="helper"),
]

INDEX_FIELDS: dict[str, tuple[type, ...]] = {
    "round_id": (str,),
    "round_dir": (str,),
    "parent_round_id": (str, type(None)),
    "best_round_id": (str, type(None)),
    "best_round_before": (str, type(None)),
    "status": (str,),
    "score": (int, float, type(None)),
    "best_score": (int, float, type(None)),
    "delta_vs_best_before": (int, float, type(None)),
    "is_best": (bool,),
    "rolled_back": (bool,),
    "deduplicated": (bool,),
    "fingerprint": (str,),
    "changed_files": (dict,),
}


class _ExplodingDockerClient:
    def __init__(self) -> None:
        self.containers = self

    def get(self, container_id: str) -> Any:
        raise AssertionError(f"Docker API reached for {container_id}")


def _local(tmp_path: Path) -> tuple[LocalDirWorkspaceController, Path]:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("a = 1\n", encoding="utf-8")
    return LocalDirWorkspaceController(root), root


@pytest.mark.parametrize("container", NON_WORK)
def test_local_workspace_refuses_non_work_containers(
    tmp_path: Path, container: ContainerRef
) -> None:
    controller, root = _local(tmp_path)
    checkpoint = tmp_path / "ckpt.tar"
    with pytest.raises(NonWorkContainerError):
        controller.snapshot(container, "/workspace")
    with pytest.raises(NonWorkContainerError):
        controller.save_checkpoint(container, "/workspace", checkpoint, ["a.py"])
    assert not checkpoint.exists()
    with pytest.raises(NonWorkContainerError):
        controller.restore_checkpoint(container, "/workspace", checkpoint, [], [])
    with pytest.raises(NonWorkContainerError):
        controller.read_files(container, "/workspace", ["a.py"], max_bytes=1024)
    assert (root / "a.py").read_text(encoding="utf-8") == "a = 1\n"


@pytest.mark.parametrize("container", NON_WORK)
def test_docker_workspace_refuses_non_work_before_docker_api(
    tmp_path: Path, container: ContainerRef
) -> None:
    controller = DockerWorkWorkspaceController(_ExplodingDockerClient())
    checkpoint = tmp_path / "ckpt.tar"
    with pytest.raises(NonWorkContainerError):
        controller.snapshot(container, "/workspace")
    with pytest.raises(NonWorkContainerError):
        controller.save_checkpoint(container, "/workspace", checkpoint, ["a.py"])
    with pytest.raises(NonWorkContainerError):
        controller.restore_checkpoint(container, "/workspace", checkpoint, [], [])
    with pytest.raises(NonWorkContainerError):
        controller.read_files(container, "/workspace", ["a.py"], max_bytes=1024)
    assert not checkpoint.exists()


def test_work_role_is_accepted_by_local_workspace(tmp_path: Path) -> None:
    controller, _root = _local(tmp_path)
    snapshot = controller.snapshot(WORK, "/workspace")
    assert set(snapshot.file_hashes) == {"a.py"}
    checkpoint = tmp_path / "ckpt.tar"
    controller.save_checkpoint(WORK, "/workspace", checkpoint, ["a.py"])
    assert checkpoint.is_file()
    assert "a.py" in controller.read_files(
        WORK, "/workspace", ["a.py"], max_bytes=1024
    )


_ALLOWED_IMPORT_ROOTS = frozenset(sys.stdlib_module_names) | {
    "docker",
    "pydantic",
    "rsi_harness",
}
_FORBIDDEN_CALL_NAMES = frozenset(
    {"urlopen", "urlretrieve", "create_connection", "popen"}
)


def test_round_controller_module_has_no_model_or_network_dependency() -> None:
    source = Path(rc.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            assert name not in _FORBIDDEN_CALL_NAMES, name
    assert roots <= _ALLOWED_IMPORT_ROOTS, sorted(roots - _ALLOWED_IMPORT_ROOTS)
    assert "docker.errors" in {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2"])
def test_checkpoint_patience_rejects_invalid_values(bad: object) -> None:
    with pytest.raises(ValidationError):
        CompileOptions(checkpoint_patience=bad)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RoundControllerConfig(rollback_after=bad)  # type: ignore[arg-type]


def test_checkpoint_patience_defaults_and_cli_minimum() -> None:
    assert CompileOptions().checkpoint_patience == 1
    assert CompileOptions().meta_harness is False
    rejected = CliRunner().invoke(app, ["run", "--checkpoint-patience", "0"])
    assert rejected.exit_code == 2
    assert "--checkpoint-patience" in rejected.output
    assert "x>=1" in rejected.output
    accepted = CliRunner().invoke(
        app, ["run", "--checkpoint-patience", "1", "/nonexistent-task"]
    )
    assert "--checkpoint-patience" not in accepted.output


@pytest.mark.parametrize("bad", [-1, True, 2.0])
def test_failure_memory_entries_rejects_invalid_values(bad: object) -> None:
    with pytest.raises(ValidationError):
        CompileOptions(meta_harness_failure_memory_entries=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "rel",
    ["", "/etc/passwd", "../x", "a/../b", "a/./b", "a//b", "a\\b", ".."],
)
def test_safe_relpath_rejects_escapes(rel: str) -> None:
    assert _safe_relpath(rel) is False


@pytest.mark.parametrize("rel", ["a.py", "pkg/mod.py", "dir/sub/file.txt"])
def test_safe_relpath_accepts_plain_relative_paths(rel: str) -> None:
    assert _safe_relpath(rel) is True


def _history_run(tmp_path: Path) -> tuple[Path, RoundController]:
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.40, None, "round 1 ok\n"),
        (SubmissionStatus.COMPLETED, 0.65, None, "round 2 improved\n"),
        (SubmissionStatus.VERIFIER_ERROR, None, None, "ValueError: bad\n"),
    ]
    service, token, workdir, run_root, _ev, controller = _setup_service(
        tmp_path,
        outcomes,
        round_controller_config=RoundControllerConfig(enabled=True),
    )
    assert controller is not None
    service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 2.0\n", encoding="utf-8")
    service.submit(token)
    (workdir / "strategy.toml").write_text("fps = 0.1\n", encoding="utf-8")
    service.submit(token)
    service.submit(token)
    return run_root, controller


def test_history_index_matches_documented_schema(tmp_path: Path) -> None:
    run_root, _controller = _history_run(tmp_path)
    hist = run_root / "feedback" / "rsi_rounds"
    rows = [
        json.loads(line)
        for line in (hist / "index.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["round_id"] for row in rows] == [
        "agent-1",
        "agent-2",
        "agent-3",
        "dedup-1",
    ]
    for row in rows:
        for field, types in INDEX_FIELDS.items():
            assert field in row, field
            assert isinstance(row[field], types), (field, row[field])
            assert field in HISTORY_README, field
        assert set(row["changed_files"]) == {"added", "modified", "removed"}
        assert row["round_dir"] == f"round_{row['round_id']}"
        for name in ("metadata.json", "feedback.log", "diff.patch"):
            assert (hist / row["round_dir"] / name).is_file(), name
        assert (hist / row["round_dir"] / "files").is_dir()
    assert rows[-1]["status"] == "already_evaluated_best"
    assert rows[-1]["matched_round_id"] == "agent-2"
    for name in ("index.jsonl", "frontier.json", "README.md"):
        assert (hist / name).is_file()
    frontier = json.loads((hist / "frontier.json").read_text(encoding="utf-8"))
    assert set(frontier) >= {
        "score_direction",
        "best_round_id",
        "best_score",
        "ranked_rounds",
    }


def test_event_ledger_records_each_documented_event(tmp_path: Path) -> None:
    run_root, controller = _history_run(tmp_path)
    events = [
        json.loads(line)
        for line in controller.events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    names = {event["event"] for event in events}
    assert {
        "baseline_captured",
        "round_evaluated",
        "checkpoint_saved",
        "failure_memory_updated",
        "checkpoint_rollback",
        "dedup_rejected",
        "round_history_written",
    } <= names
    assert all("at" in event for event in events)
    assert controller.events_path == run_root / "meta_harness_events.jsonl"


def test_history_write_failure_never_changes_submission_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcomes = [
        (SubmissionStatus.COMPLETED, 0.40, None, "round 1 ok\n"),
        (SubmissionStatus.COMPLETED, 0.65, None, "round 2 improved\n"),
    ]

    def run(root: Path, break_history: bool) -> list[str]:
        root.mkdir()
        workdir = root / "workdir"
        workdir.mkdir()
        (workdir / "strategy.toml").write_text("fps = 1.0\n", encoding="utf-8")
        run_root = root / "run_root"
        run_root.mkdir()
        plan = make_run_plan(root / "plan")
        controller = RoundController(
            config=RoundControllerConfig(enabled=True),
            run_root=run_root,
            workspace=LocalDirWorkspaceController(workdir),
        )
        if break_history:
            def boom(*_args: Any, **_kwargs: Any) -> None:
                raise OSError("history disk full")

            monkeypatch.setattr(controller, "_write_frontier", boom)
        service = SubmissionService(
            evaluator=_ScriptedEvaluator(list(outcomes)),
            artifact_writer=_FakeArtifacts(run_root),
            clock=FakeClock(),
            round_controller=controller,
        )
        token = service.register(
            run_id="run-rc-hist",
            run_plan=plan,
            work_container=WORK,
            max_submissions=10,
        )
        replies = [service.submit(token)]
        (workdir / "strategy.toml").write_text("fps = 2.0\n", encoding="utf-8")
        replies.append(service.submit(token))
        if break_history:
            events = controller.events_path.read_text(encoding="utf-8")
            assert "round_history_failed" in events
        return replies

    healthy = run(tmp_path / "healthy", break_history=False)
    broken = run(tmp_path / "broken", break_history=True)
    assert healthy == broken
    assert all("score:" in reply for reply in broken)
