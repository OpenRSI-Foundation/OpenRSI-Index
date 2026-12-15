"""Native operator controller. Needs installed isolation/mount/service bindings; no allocator."""

import argparse, json, os, shutil, subprocess, sys
import math, selectors, stat, struct, time
from pathlib import Path

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search_r1_task.adapter import read_bundle, InvalidCandidate, validate_source_path
from search_r1_task.contract import workload, MILES_REVISION
from search_r1_task.launch_plan import TRAIN_RUNTIME_ENV, training_plan
from search_r1_task.process_backend import isolated_candidate_command, digest
from search_r1_task.checkpoint import admit
from search_r1_task.retriever_config import retriever_config

EXECUTION = Path("/tests/platform/execution.json")


def command(request, execution, bundle, *, work_parent=Path("/judge-work")):
    c = workload(request["mode"])
    if request["workload"] != c or request["fixture"]:
        raise ValueError("wrong native workload")
    if execution["miles_revision"] != MILES_REVISION or execution["runtime"] != request["runtime"]:
        raise ValueError("installed source/runtime differs")
    base = Path(request["base_model"])
    root = work_parent / request["nonce"]
    out = root / "output"
    if len(request["nonce"]) != 32 or any(c not in "0123456789abcdef" for c in request["nonce"]):
        raise ValueError("invalid task nonce")
    plan = training_plan(
        bundle,
        request["mode"],
        base=str(base),
        output=str(out),
        authority=execution["train_authority"],
        python=execution["python"],
    )
    allowed_env = {
        "PATH",
        "LD_LIBRARY_PATH",
        "HF_HOME",
        "HOME",
        "TMPDIR",
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "RETRIEVER_PORT",
    }
    for role_env in (execution["environment"], execution["retriever_environment"]):
        if any(role_env[key] != value for key, value in TRAIN_RUNTIME_ENV.items() if key in role_env):
            raise ValueError("conflicting task runtime environment")
    allowed_env.update(TRAIN_RUNTIME_ENV)
    if not set(execution["environment"]) <= allowed_env:
        raise ValueError("unreviewed operator env override")
    plan["required_environment"].update(execution["environment"])
    plan["required_environment"]["PYTHONPATH"] = (
        execution["train_authority"]
        + ":"
        + str(root / "sources/sglang/python")
        + ":"
        + str(root / "sources/miles")
        + ":/judge-sources/Megatron-LM"
    )
    plan["ray_tmp"] = "/tmp/r" + request["nonce"][:12]
    plan["retriever_environment"] = execution["retriever_environment"]
    retrieval, grants = retriever_config(execution)
    plan.update(retrieval)
    reads = [
        Path(execution["train_authority"]),
        base,
        Path("/judge-assets/data/train_filtered.parquet"),
        Path("/judge-assets/index"),
        Path("/judge-assets/models/e5-base-v2"),
        *grants,
        Path("/judge-sources/Megatron-LM"),
        root / "sources",
        root / "training_plan.json",
    ]
    if any(p.is_relative_to("/tests") or p.is_relative_to("/logs/verifier") for p in reads):
        raise ValueError("overbroad grant")
    argv = isolated_candidate_command(
        execution["python"],
        [execution["train_authority"] + "/candidate_worker.py", str(root / "training_plan.json")],
        reads,
        [out, Path(plan["ray_tmp"])],
        21600 if request["mode"] == "full" else 2700,
        private_network=execution["private_network_verified"],
    )
    return plan, argv, out


def promote_hf(source, target):
    # Stop boundary precedes admission/copy. Never follow links or overwrite.
    source, target = Path(source), Path(target)
    if source.is_symlink() or target.exists():
        raise ValueError("unstable/consumed HF output")
    for path in source.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("linked/special export content")
    try:
        os.rename(source, target)
    except OSError as exc:
        import errno

        if exc.errno != errno.EXDEV:
            raise
        target.mkdir(mode=0o700)
        for step in source.iterdir():
            if not step.is_dir():
                raise ValueError("unexpected export tree")
            dest = target / step.name
            dest.mkdir(mode=0o700)
            for item in step.iterdir():
                from search_r1_task.checkpoint import metadata

                before = metadata(item)
                with item.open("rb") as inp, (dest / item.name).open("xb") as output:
                    shutil.copyfileobj(inp, output, 8 * 1024 * 1024)
                if metadata(item) != before or (dest / item.name).stat().st_size != before["bytes"]:
                    raise ValueError("export changed during cross-filesystem transfer")
    for path in target.rglob("*"):
        path.chmod(0o500 if path.is_dir() else 0o400)
    target.chmod(0o500)


def apply_patch(target, name, patch):
    # Check the actual Git destinations, including any extended diff headers.
    def git(*args):
        return subprocess.run(
            ["git", "apply", *args, "-"], input=patch.encode(), cwd=target, stdout=subprocess.PIPE, timeout=30
        )

    try:
        paths = git("--numstat", "-z")
        if paths.returncode or not paths.stdout:
            raise InvalidCandidate(f"{name} patch cannot be parsed")
        for row in paths.stdout.rstrip(b"\0").split(b"\0"):
            fields = row.split(b"\t", 2)
            if len(fields) != 3 or not fields[2]:
                raise InvalidCandidate("unsupported diff metadata")
            try:
                validate_source_path(name + ".patch", os.fsdecode(fields[2]))
            except ValueError as exc:
                raise InvalidCandidate("disallowed Git destination") from exc
        if git("--check").returncode:
            raise InvalidCandidate(f"{name} patch does not apply to pinned source")
        if git().returncode:
            raise InvalidCandidate(f"{name} patch application failed")
    except subprocess.TimeoutExpired as exc:
        raise InvalidCandidate(f"{name} patch exceeded 30 seconds") from exc


def run_isolated(argv, env, protected, timeout):
    # Only the controller opens the logs. No writable log fd crosses isolation.
    # Drain both streams concurrently, including during failed startup and teardown.
    with (
        (protected / "training.log").open("xb", buffering=0) as train,
        (protected / "retriever.log").open("xb", buffering=0) as retriever,
        selectors.DefaultSelector() as sel,
        subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
        ) as child,
    ):
        sel.register(child.stdout, selectors.EVENT_READ, train)
        sel.register(child.stderr, selectors.EVENT_READ, retriever)
        end = time.monotonic() + timeout
        while sel.get_map():
            if time.monotonic() >= end:
                child.terminate()
                raise subprocess.TimeoutExpired(argv, timeout)
            for key, _ in sel.select(0.25):
                data = os.read(key.fd, 65536)
                if data:
                    key.data.write(data)
                else:
                    sel.unregister(key.fd)
        return child.wait(timeout=max(0.1, end - time.monotonic()))


def rank_counts(out, c, world):
    folder = out / "rank_evidence"
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != {str(i) for i in range(world)}:
        raise ValueError("wrong rank set")
    for rank in range(world):
        root = folder / str(rank)
        expected = {f"step_{r}_{s}.json" for r in range(c["train_calls"]) for s in range(2)}
        if root.is_symlink() or {p.name for p in root.iterdir()} != expected | {"init.json"}:
            raise ValueError("wrong rank files")

        def read(name):
            path = root / name
            st = path.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > 65536:
                raise ValueError("invalid rank evidence file")
            row = json.loads(path.read_text())
            if row["rank"] != rank or row["world_size"] != world:
                raise ValueError("wrong rank identity")
            return row

        init = read("init.json")
        if init["trainer_seed"] != c["trainer_seed"]:
            raise ValueError("wrong trainer seed")
        for i in range(c["optimizer_steps"]):
            r, s = divmod(i, 2)
            row = read(f"step_{r}_{s}.json")
            if (
                row["pid"] != init["pid"]
                or row["rollout_id"] != r
                or row["step_id"] != s
                or row["optimizer_step_calls"] != i + 1
                or row["update_successful"] is not True
                or row["grad_norm_finite"] is not True
                or not math.isfinite(row["grad_norm"])
            ):
                raise ValueError("rank update rejected")
    return [c["optimizer_steps"]] * world


def execute(a, req):
    ex = json.loads(EXECUTION.read_text())
    bundle = read_bundle(Path(req["submission"]))
    for name, pin in ex["authority_sha256"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("native authority code pin mismatch")
    if not ex["authority_sha256"]:
        raise ValueError("native authority unpinned")
    plan, argv, out = command(req, ex, bundle)
    root = out.parent
    if root.parent.is_symlink() or not root.parent.is_dir():
        raise ValueError("operator /judge-work mount missing")
    root.mkdir(mode=0o755, exist_ok=False)
    root.chmod(0o755)
    out.mkdir(mode=0o700)
    sources = root / "sources"
    sources.mkdir(mode=0o755)
    Path(plan["ray_tmp"]).mkdir(mode=0o700, exist_ok=False)
    for name in ("miles", "sglang"):
        source = Path(ex["pristine_sources"][name])
        target = sources / name
        if source.is_symlink() or not source.is_dir():
            raise ValueError("missing pristine source")
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        patch = bundle.text[name + ".patch"]
        if patch.strip():
            apply_patch(target, name, patch)
    (root / "training_plan.json").write_text(json.dumps(plan))
    (root / "training_plan.json").chmod(0o644)
    protected = Path(a.request).parent
    (protected / "native_command.json").write_text(json.dumps(argv))
    # Access is granted by the existing rsi-isolate write capability. No world-writable directory.
    env = {"PATH": ex["path"], "PYTHONDONTWRITEBYTECODE": "1", **plan["required_environment"]}
    code = run_isolated(argv, env, protected, 21600 if req["mode"] == "full" else 2700)
    # Only the trusted worker maps a failed train subprocess to exit 42.
    # Isolation setup, retriever, Ray and unknown controller failures stay unscored.
    if code == 42:
        raise InvalidCandidate("candidate training process failed")
    if code == 124:
        raise InvalidCandidate("training cap reached")
    if code:
        raise RuntimeError(f"isolated worker failed ({code})")
    c = workload(req["mode"])
    hf = out / "hf"
    malformed = (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        struct.error,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    )
    try:
        if hf.is_symlink() or {x.name for x in hf.iterdir()} != {f"step_{s}" for s in c["export_steps"]}:
            raise ValueError("wrong export set")
        forbidden = out / "training_state_forbidden"
        if forbidden.is_symlink() or (
            forbidden.exists() and (not forbidden.is_dir() or any(forbidden.iterdir()))
        ):
            raise ValueError("training state present")
        for step in c["export_steps"]:
            admit(hf / f"step_{step}", req["mode"], Path(req["base_model"]), export_step=step)
    except malformed as exc:
        raise InvalidCandidate("invalid weights-only export") from exc
    try:
        rankcounts = rank_counts(out, c, plan["trainer_ranks"])
    except malformed as exc:
        raise InvalidCandidate("invalid optimizer evidence") from exc
    # Transport and independent re-checks of previously admitted files are Judge operations.
    promote_hf(hf, Path(req["checkpoint"]).parent)
    receipt = admit(Path(req["checkpoint"]), req["mode"], Path(req["base_model"]))
    result = {
        "nonce": req["nonce"],
        "status": "completed",
        "normal_stop": True,
        "final_step": c["final_step"],
        "checkpoint": req["checkpoint"],
        "workload": c,
        "runtime": req["runtime"],
        "initial_source": req["initial_source"],
        "optimizer_steps": c["optimizer_steps"],
        "export_steps": c["export_steps"],
        "schedule": plan["schedule"],
        "trainer_ranks": plan["trainer_ranks"],
        "optimizer_steps_per_rank": rankcounts,
        "descendants_terminal": True,
        "checkpoint_admission": receipt,
    }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--request", required=True)
    p.add_argument("--result", required=True)
    a = p.parse_args()
    req = json.loads(Path(a.request).read_text())
    try:
        result = execute(a, req)
    except InvalidCandidate as exc:
        import traceback

        traceback.print_exc()
        result = {"nonce": req["nonce"], "status": "candidate_failure", "reason": str(exc)[:256]}
    with Path(a.result).open("x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
