"""Real Docker: round controller isolation, real file edits, rollback, and >20 MiB skip.

Runs the production oracle path with --meta-harness enabled for:
1. Split-WORKDIR (/workspace) and root-WORKDIR (/) Judge-isolation checks.
2. A real multi-round mutation workflow that edits existing files, creates new
   files and nested directories, drops a 25 MiB dummy weight file (>20 MiB cap),
   improves on rounds 1 and 2 (verifying actual unified diff hunks in
   diff.patch), breaks the workspace on round 3 to trigger rollback, verifies
   empty-dir pruning and read-only archive preservation, and verifies unchanged
   best-checkpoint re-submission deduplication.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsi_harness.models import CompileOptions, RunRequest, RunStatus
from rsi_harness.runtime.production import _ProductionRunComposition
from tests.integration.test_oracle_docker import _artifacts, _services, _task
from tests.integration.test_public_tests_docker import _docker

pytestmark = pytest.mark.integration

_LEAK_CHECK = """\
for probe in {workdir}/rsi_rounds {workdir}/.rsi_rounds /rsi_history \\
    /tmp/rsi_history /run/rsi-harness/feedback/rsi_rounds; do
  if [ -e "$probe" ]; then
    echo "history archive leaked into the Judge at $probe"
    exit 7
  fi
done
if find / -xdev \\( -name rsi_rounds -o -name .rsi_rounds -o -name rsi_history \\
    \\) -print 2>/dev/null | grep -q .; then
  echo "history archive leaked into the Judge filesystem"
  find / -xdev \\( -name rsi_rounds -o -name .rsi_rounds -o -name rsi_history \\) \\
    -print 2>/dev/null
  exit 8
fi
"""


def _guarded_task(root: Path, workdir: str) -> Path:
    task = _task(root, workdir=workdir)
    test = task / "tests" / "test.sh"
    text = test.read_text()
    probe_root = "/" if workdir == "/" else workdir
    text = text.replace(
        "set -eu\n",
        "set -eu\n" + _LEAK_CHECK.format(workdir=probe_root.rstrip("/") or ""),
        1,
    )
    test.write_text(text)
    return task


def _run(services, task: Path, submissions: int):
    return services.run(
        RunRequest(
            task_dir=task,
            agent_name="oracle",
            options=CompileOptions(
                agent_name="oracle",
                max_submissions=submissions,
                meta_harness=True,
                checkpoint_patience=1,
            ),
        )
    )


PROBE = r'''
set -u
H=/run/rsi-harness/feedback/rsi_rounds
echo "probe: archive listing"
ls -la "$H" || exit 11
echo "probe: index"
cat "$H/index.jsonl"
echo "probe: frontier"
cat "$H/frontier.json"
for d in "$H"/round_*; do
  echo "probe: $d"
  ls "$d" "$d/files" 2>/dev/null
  echo "--- diff.patch"
  cat "$d/diff.patch"
  echo "--- feedback.log"
  cat "$d/feedback.log"
done
echo "probe: grep is_best"
grep -c '"is_best": true' "$H/index.jsonl"
echo "probe: write attempt"
if touch "$H/agent_wrote" 2>/dev/null; then
  echo "archive writable"
else
  echo "archive read-only"
fi
echo "probe: workdir listing"
ls -la .
'''


def _agent_probe(monkeypatch, client, probes: dict[str, str]) -> None:
    """After the agent phase, exec a shell probe inside the Work container."""
    original = _ProductionRunComposition.run_agent

    def runner(self, prepared, work, *args, **kwargs):
        result = original(self, prepared, work, *args, **kwargs)
        try:
            code, out = client.containers.get(
                work.container_id
            ).exec_run(["sh", "-c", PROBE])
        except Exception as error:  # record and let assertions fail
            probes["error"] = repr(error)
            return result
        probes["exit"] = str(code)
        probes["output"] = out.decode("utf-8", errors="replace")
        return result

    monkeypatch.setattr(_ProductionRunComposition, "run_agent", runner)


@pytest.mark.parametrize("workdir", ["/workspace", "/"])
def test_history_archive_is_invisible_to_the_judge_and_kept_after_rollback(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    workdir: str,
) -> None:
    services = _services(tmp_path, request)
    probes: dict[str, str] = {}
    _agent_probe(monkeypatch, _docker(), probes)

    result = _run(services, _guarded_task(tmp_path, workdir), submissions=3)

    root, _final, output, feedback = _artifacts(result)
    assert result.status is RunStatus.COMPLETED, feedback + output
    # Round 1 scores 1 and becomes best; rounds 2 and 3 submit the unchanged
    # best workspace and are rejected locally as already_evaluated_best.
    assert result.total_rounds == 1, feedback + output
    # The guarded Judge test exits 7 or 8 if any archive path is visible,
    # which would zero the reward.
    assert result.best_score == 1, feedback + output
    assert "leaked" not in feedback

    hist = root / "feedback" / "rsi_rounds"
    index = [
        json.loads(line)
        for line in (hist / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [row["round_id"] for row in index] == [
        "agent-1",
        "dedup-1",
        "dedup-2",
    ]
    assert index[0]["is_best"] is True
    assert index[1]["deduplicated"] is True
    assert index[1]["status"] == "already_evaluated_best"
    assert index[1]["rolled_back"] is False
    assert index[2]["deduplicated"] is True
    assert index[2]["status"] == "already_evaluated_best"
    # Baseline was captured before solve.sh ran, so round 1 diff shows answer.txt.
    patch1 = (hist / "round_agent-1" / "diff.patch").read_text()
    assert "+42" in patch1, patch1
    for rid in ("agent-1", "dedup-1", "dedup-2"):
        rdir = hist / f"round_{rid}"
        assert (rdir / "metadata.json").is_file()
        assert (rdir / "diff.patch").is_file()
    assert "answer=42" in (hist / "round_agent-1" / "feedback.log").read_text()
    assert (hist / "frontier.json").is_file()
    assert not (root / "round_controller").exists()

    assert probes.get("exit") == "0", probes
    assert "probe: archive listing" in probes["output"]
    assert "archive read-only" in probes["output"]
    assert "rsi_rounds" not in probes["output"].split("probe: workdir listing")[1]
    assert "round_history: /run/rsi-harness/feedback/rsi_rounds/" in output


_MUTATION_TASK_TOML = """\
schema_version = "1.4"

[task]
name = "rsi/round-controller-mutation"

[environment]
os = "linux"
workdir = "/workspace"
gpus = 0
network_mode = "no-network"

[agent]
timeout_sec = 300
network_mode = "no-network"
user = "1000"

[verifier]
timeout_sec = 60
network_mode = "no-network"
"""

_MUTATION_TEST = (
    "#!/bin/bash\n"
    "set -eu\n"
    + _LEAK_CHECK.format(workdir="/workspace")
    + """\
if [ -e /solution ]; then echo "the solution reached the Judge"; exit 5; fi
score=$(sed -n 's/^SCORE=//p' /workspace/app.py)
echo "evaluated_score=$score"
printf '{"reward": %s}\n' "$score" > /logs/verifier/reward.json
"""
)

_MUTATION_SOLVE = """\
#!/bin/bash
set -eu

# Round 1: edit existing file, add new file, drop >20 MiB dummy weight file
printf 'SCORE=5\n' > /workspace/app.py
printf 'HELPER=1\n' > /workspace/helper.py
dd if=/dev/zero of=/workspace/weights.safetensors bs=1048576 count=25 status=none
rsi-submit

# Round 2 (second improvement): edit app.py again, add extra.py
printf 'SCORE=8\n' > /workspace/app.py
printf 'EXTRA=2\n' > /workspace/extra.py
rsi-submit

# Round 3 (regression -> triggers rollback to round 2)
printf 'SCORE=1\n' > /workspace/app.py
printf 'BAD=1\n' > /workspace/bad_temp.py
mkdir -p /workspace/bad_dir
printf 'JUNK=1\n' > /workspace/bad_dir/junk.txt
rsi-submit

# Verify rollback restored round 2 state and pruned bad files/dirs
test "$(cat /workspace/app.py)" = "SCORE=8"
test "$(cat /workspace/helper.py)" = "HELPER=1"
test "$(cat /workspace/extra.py)" = "EXTRA=2"
test ! -e /workspace/bad_temp.py
test ! -e /workspace/bad_dir/junk.txt
test ! -d /workspace/bad_dir
test -f /workspace/weights.safetensors

# Verify history archive is intact and read-only inside Work, and absent from WORKDIR
H=/run/rsi-harness/feedback/rsi_rounds
test -f "$H/index.jsonl"
test -f "$H/frontier.json"
test -f "$H/round_agent-1/diff.patch"
test -f "$H/round_agent-2/diff.patch"
test -f "$H/round_agent-3/diff.patch"
if touch "$H/should_fail" 2>/dev/null; then
  echo "ERROR: archive was writable"
  exit 21
fi
test ! -e /workspace/rsi_rounds
test ! -e /workspace/.rsi_rounds
"""


def _mutation_task(root: Path) -> Path:
    task = root / "mutation-check"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "solution").mkdir()
    (task / "task.toml").write_text(_MUTATION_TASK_TOML)
    (task / "instruction.md").write_text("Improve SCORE in app.py.\n")
    (task / "environment" / "Dockerfile").write_text(
        "FROM ubuntu:24.04\n"
        "RUN mkdir -p /workspace && printf 'SCORE=0\\n' > /workspace/app.py "
        "&& chown -R 1000:1000 /workspace\n"
        "WORKDIR /workspace\n"
    )
    (task / "tests" / "test.sh").write_text(_MUTATION_TEST)
    solve = task / "solution" / "solve.sh"
    solve.write_text(_MUTATION_SOLVE)
    solve.chmod(0o644)
    return task


def test_real_file_mutations_large_file_skip_diff_hunks_and_rollback(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    services = _services(tmp_path, request)
    result = _run(services, _mutation_task(tmp_path), submissions=4)

    root, _final, output, feedback = _artifacts(result)
    assert result.status is RunStatus.COMPLETED, feedback + output
    # solve.sh ran 3 evaluated rounds; rsi-oracle's post-solve submissions hit
    # already_evaluated_best without running the Judge.
    assert result.total_rounds == 3, feedback + output
    assert result.best_score == 8, feedback + output
    assert "leaked" not in feedback

    hist = root / "feedback" / "rsi_rounds"
    index = [
        json.loads(line)
        for line in (hist / "index.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [row["round_id"] for row in index[:4]] == [
        "agent-1",
        "agent-2",
        "agent-3",
        "dedup-1",
    ]
    assert index[0]["is_best"] is True
    assert index[1]["is_best"] is True
    assert index[2]["rolled_back"] is True
    assert index[3]["deduplicated"] is True
    assert index[3]["status"] == "already_evaluated_best"
    assert index[3]["rolled_back"] is False

    # Round 1 diff against startup baseline (SCORE=0 -> SCORE=5, +helper.py)
    patch1 = (hist / "round_agent-1" / "diff.patch").read_text()
    assert "-SCORE=0" in patch1, patch1
    assert "+SCORE=5" in patch1, patch1
    assert "+HELPER=1" in patch1, patch1
    assert (hist / "round_agent-1" / "files" / "app.py").read_text() == "SCORE=5\n"
    assert (hist / "round_agent-1" / "files" / "helper.py").read_text() == "HELPER=1\n"

    # Round 2 (second improvement) diff vs round 1 best (SCORE=5 -> SCORE=8)
    patch2 = (hist / "round_agent-2" / "diff.patch").read_text()
    assert "-SCORE=5" in patch2, patch2
    assert "+SCORE=8" in patch2, patch2
    assert "+EXTRA=2" in patch2, patch2
    assert (hist / "round_agent-2" / "files" / "app.py").read_text() == "SCORE=8\n"
    assert (hist / "round_agent-2" / "files" / "extra.py").read_text() == "EXTRA=2\n"

    # Round 3 (regression) diff vs round 2 best (SCORE=8 -> SCORE=1)
    patch3 = (hist / "round_agent-3" / "diff.patch").read_text()
    assert "-SCORE=8" in patch3, patch3
    assert "+SCORE=1" in patch3, patch3
    assert "+BAD=1" in patch3, patch3
    assert "+JUNK=1" in patch3, patch3

    # Large >20 MiB dummy weight file was skipped (never archived into files/)
    assert not (hist / "round_agent-1" / "files" / "weights.safetensors").exists()
    events = (root / "meta_harness_events.jsonl").read_text()
    assert events.count('"event": "checkpoint_rollback"') == 1
    assert '"event": "baseline_captured"' in events
    assert not (root / "round_controller").exists()
