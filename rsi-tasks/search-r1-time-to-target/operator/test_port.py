"""Portability and failure-routing tests, no GPU or hidden assets required."""

import ast
import json
import os
import sys
from pathlib import Path
import types, asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

HERE = Path(__file__).resolve().parent
PACKAGED = HERE.name == "operator"
CODE = HERE.parent / "tests" if PACKAGED else HERE
sys.path.insert(0, str(CODE))
from search_r1_task import adapter, trusted_controller as tc, harness_entry
from search_r1_task.contract import workload, MILES_REVISION
from search_r1_task.launch_plan import training_plan
from search_r1_task.retriever_config import retriever_config
from search_r1_task.train_authority import candidate_worker
from search_r1_task.fixture_phase import write_model
from search_r1_task.calibration import load_reference


def bundle(path, **kw):
    path.mkdir()
    config = dict(max_tokens_per_gpu=12288, use_distributed_post=True, no_offload_train=True)
    config.update(kw)
    (path / "candidate.json").write_text(
        json.dumps(dict(schema_version=1, training=config, normal_stop=dict(iterations=100)))
    )
    for name in ["sglang.patch", "miles.patch"]:
        (path / name).write_text("")
    (path / "NOTES.md").write_text("test")
    return adapter.read_bundle(path)


@pytest.mark.parametrize("mode", ["full", "light"])
@pytest.mark.parametrize("schedule", ["sync", "fully_async", "async_split"])
def test_plan(mode, schedule, tmp_path):
    knobs = dict(schedule=schedule, recompute="none", sglang_mem_fraction_static=0.55)
    if schedule != "sync":
        knobs.update(correction="tis", max_weight_staleness=3, async_max_concurrent_samples=320)
    plan = training_plan(bundle(tmp_path / "bundle", **knobs), mode)
    args = plan["argv"]
    value = lambda flag: args[args.index(flag) + 1]
    assert value("--sglang-mem-fraction-static") == "0.55"
    assert not any(x.startswith("--recompute-") for x in args)
    assert ("--colocate" in args) == (schedule != "async_split")
    assert ("--fully-async" in args) == (schedule != "sync")
    assert (
        int(value("--actor-num-gpus-per-node"))
        == int(value("--rollout-num-gpus"))
        == plan["trainer_ranks"]
        == (2 if schedule == "async_split" else 4)
    )
    assert value("--num-rollout") == "1005" and value("--global-batch-size") == "1280"
    if schedule != "sync":
        assert value("--max-weight-staleness") == "3" and value("--async-max-concurrent-samples") == "320"
        assert "--use-tis" in args and "--use-rollout-logprobs" not in args
        assert "--async-submit-within-staleness" not in args


@pytest.mark.parametrize(
    "knobs",
    [
        {"sglang_mem_fraction_static": True},
        {"sglang_mem_fraction_static": float("nan")},
        {"no_offload_rollout": 1},
        {"correction": "tis"},
        {"recompute": "invalid"},
        {"schedule": "async_split", "no_offload_train": False},
        {"schedule": "fully_async", "max_weight_staleness": 0},
        {"schedule": "fully_async", "async_max_concurrent_samples": 101},
        {"schedule": "fully_async", "async_data_buffer_capacity_factor": 0.1},
        {"schedule": "fully_async", "correction": "arbitrary"},
    ],
)
def test_bad_options(knobs, tmp_path):
    with pytest.raises(adapter.InvalidCandidate):
        bundle(tmp_path / "bundle", **knobs)


@pytest.mark.parametrize("suffix", ["py", "cu", "cpp", "cuh"])
def test_real_git_apply(tmp_path, suffix):
    path = "miles/activation_checkpointing." + suffix
    (tmp_path / "miles").mkdir()
    (tmp_path / path).write_text("initial\n")
    diff = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-initial\n+changed\n"
    tc.apply_patch(tmp_path, "miles", adapter._patch("miles.patch", diff))
    assert (tmp_path / path).read_text() == "changed\n"
    with pytest.raises(adapter.InvalidCandidate):
        tc.apply_patch(tmp_path, "miles", diff)


@pytest.mark.parametrize(
    "name",
    ["train_authority/x.py", "eval/x.py", "reward.py", "data_loader.py", "args/algo.py", "optimizer.py"],
)
def test_protected(name):
    with pytest.raises(adapter.InvalidCandidate):
        adapter.validate_source_path("miles.patch", "miles/" + name)


@pytest.mark.parametrize("exitcode", [0, 1, 42])
def test_piped_logs(tmp_path, exitcode):
    script = (
        "import os,sys;os.write(1,b'train'*40000);os.write(2,b'retrieve'*40000);sys.exit("
        + str(exitcode)
        + ")"
    )
    assert tc.run_isolated([sys.executable, "-c", script], {}, tmp_path, 10) == exitcode
    assert (tmp_path / "training.log").read_bytes() == b"train" * 40000
    assert (tmp_path / "retriever.log").read_bytes() == b"retrieve" * 40000


@pytest.mark.parametrize("kind", ["git", "train", "checkpoint", "rank", "infra"])
def test_controller_failure(tmp_path, monkeypatch, kind):
    t = tmp_path
    candidate = t / "candidate"
    bundle(candidate)
    for name in ["miles", "sglang"]:
        (t / name).mkdir()
    if kind == "git":
        (candidate / "miles.patch").write_text(
            "--- a/miles/missing.py\n+++ b/miles/missing.py\n@@ -1 +1 @@\n-old\n+new\n"
        )
    path = Path(tc.__file__)
    ex = dict(
        pristine_sources={k: str(t / k) for k in ["miles", "sglang"]},
        authority_sha256={str(path): tc.digest(path)},
        path=os.environ["PATH"],
    )
    (t / "execution").write_text(json.dumps(ex))
    monkeypatch.setattr(tc, "EXECUTION", t / "execution")
    (t / "request").write_text(
        json.dumps(dict(nonce="a" * 32, submission=str(candidate), mode="light", base_model=str(t / "base")))
    )
    monkeypatch.setattr(
        sys, "argv", ["controller", "--request", str(t / "request"), "--result", str(t / "result")]
    )
    plan = dict(ray_tmp=str(t / "ray"), required_environment={}, trainer_ranks=4)
    monkeypatch.setattr(tc, "command", lambda *a: (plan, [], t / "run/output"))

    def run(*args):
        assert kind != "git"
        if kind == "rank":
            write_model(t / "base", complete=False)
            write_model(t / "run/output/hf/step_24")
        return {"train": 42, "infra": 125}.get(kind, 0)

    monkeypatch.setattr(tc, "run_isolated", run)
    if kind == "infra":
        with pytest.raises(RuntimeError):
            tc.main()
        assert not (t / "result").exists()
        return
    tc.main()
    verdict = json.loads((t / "result").read_text())
    assert verdict["status"] == "candidate_failure" and verdict["nonce"] == "a" * 32
    assert {"train": "training", "rank": "optimizer", "git": "patch", "checkpoint": "weights"}[
        kind
    ] in verdict["reason"]


@pytest.mark.parametrize("score", [None, 0.0, 1.23])
def test_rewards(tmp_path, score):
    report = {"scored": score is not None, "score": score}
    stage = tmp_path / "task-result"
    adapter.write_result(report, stage)
    harness_entry.publish(report, stage)
    assert (tmp_path / "reward.json").exists()
    text = tmp_path / "reward.txt"
    if score is None:
        assert not text.exists()
    else:
        assert (
            float(text.read_text()) == score == json.loads((tmp_path / "reward.json").read_text())["reward"]
        )


def test_retriever_profile():
    cfg, grants = retriever_config(
        {"corpus_format": "arrow", "retriever_prefix": "/custom", "retriever_timeout_seconds": 2400}
    )
    assert cfg["corpus_path"].endswith(".arrow") and cfg["retriever_timeout_seconds"] == 2400
    assert cfg["retriever_python"] == "/custom/envs/retriever/bin/python"
    assert retriever_config({})[0]["retriever_timeout_seconds"] == 1800
    for bad in [
        {"retriever_prefix": "/tests"},
        {"retriever_prefix": "/logs/verifier"},
        {"corpus_format": "csv"},
        {"retriever_timeout_seconds": 0},
        {"retriever_timeout_seconds": True},
    ]:
        with pytest.raises(ValueError):
            retriever_config(bad)


@pytest.mark.parametrize("correct,passed", [(205, False), (206, True)])
def test_single_evaluation_quality_boundary(tmp_path, correct, passed):
    reference = (
        CODE / "reference875.json" if PACKAGED else HERE.parent / "qwen100_judge_20261208/reference875.json"
    )
    ref = json.loads(reference.read_text())
    assert ref["q_min"] == 0.235
    counts = workload("full")["evaluation_counts"]
    assert list(counts.values()) == [125] * 7
    per_source = {k: (correct // 7 + (i < correct % 7)) / n for i, (k, n) in enumerate(counts.items())}
    backend = MagicMock(mocked=True)
    backend.train.return_value = adapter.Training("completed", 6000.0, "step_99", 99, True, True)
    backend.evaluate.return_value = adapter.Evaluation(counts, per_source)
    submission = tmp_path / "submission"
    bundle(submission)
    result = adapter.judge(submission, "full", backend, calibration=ref, calibration_status="VALID")
    assert result["quality_gate"] is passed
    assert result["score"] == (1.0 if passed else 0.0)
    assert result["status"] == ("full_completed" if passed else "quality_gate_miss")


def test_calibration_binding(tmp_path):
    reference = (
        CODE / "reference875.json" if PACKAGED else HERE.parent / "qwen100_judge_20261208/reference875.json"
    )
    ref = json.loads(reference.read_text())
    path = tmp_path / "ref.json"
    path.write_text(json.dumps(ref))
    assert load_reference(path, ref["runtime"])[1] == "VALID"
    for change in [dict(gpu_model="H200"), dict(corpus_format="arrow"), dict(image="other")]:
        assert load_reference(path, ref["runtime"] | change)[0] is None
    ref["runtime"]["gpu_model"] = "H200"
    ref.update(t_ref_seconds=5000, tie_seconds=[4900, 5100])
    path.write_text(json.dumps(ref))
    assert load_reference(path, ref["runtime"])[1] == "VALID"


@pytest.mark.parametrize("cause", ["retriever", "training"])
def test_worker_exit_mapping(tmp_path, monkeypatch, cause):
    plan = training_plan(bundle(tmp_path / "bundle"), "light", output=str(tmp_path))
    plan.update(retriever_environment={}, ray_tmp=str(tmp_path / "ray"))
    config = tmp_path / "plan"
    config.write_text(json.dumps(plan))
    monkeypatch.setattr(sys, "argv", ["worker", str(config)])
    ret, train = MagicMock(), MagicMock()
    ret.poll.return_value = 1 if cause == "retriever" else None
    train.wait.return_value = 17
    monkeypatch.setattr(candidate_worker.subprocess, "Popen", MagicMock(side_effect=[ret, train]))
    monkeypatch.setattr(candidate_worker.subprocess, "run", MagicMock())
    health = MagicMock()
    health.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(candidate_worker.urllib.request, "urlopen", health)
    if cause == "retriever":
        with pytest.raises(RuntimeError, match="retriever exited"):
            candidate_worker.main()
    else:
        assert candidate_worker.main() == 42


@pytest.mark.parametrize("mode", ["full", "light"])
@pytest.mark.parametrize("schedule", ["sync", "fully_async", "async_split"])
def test_actual_native_loop_exact_calls_export_sync(tmp_path, mode, schedule, monkeypatch):
    # Execute the actual trusted async loop body with lightweight RPC components;
    # not a native model/runtime assertion.

    path = CODE / "search_r1_task/train_authority/train_weights_only.py"
    tree = ast.parse(path.read_text())
    fn = next(x for x in tree.body if isinstance(x, ast.AsyncFunctionDef) and x.name == "train")
    fn.returns = None
    for arg in fn.args.args + fn.args.kwonlyargs:
        arg.annotation = None
    calls = []
    exports = []
    sync = []
    sequence = []
    n = workload(mode)["train_calls"]

    class Actor:
        async def train(self, r, data):
            calls.append(r)
            sequence.append("train")
            return []

        async def export_hf(self, r, path):
            exports.append(r)
            sequence.append("export")

        async def clear_memory(self):
            pass

    class Rollout:
        async def get(self, r):
            return r

        async def release(self, r):
            pass

    class IC:
        async def prepare_rollout(self, r):
            sequence.append("prepare")

        async def pause_generation(self, mode):
            assert mode == "retract"
            sequence.append("pause")

        async def flush_cache(self):
            sequence.append("flush")

        async def offload_kv(self):
            sequence.append("offload_kv")

        async def offload_weights(self):
            sequence.append("offload_weights")

        async def onload_kv(self):
            sequence.append("onload_kv")

        async def onload_weights(self):
            sequence.append("onload_weights")

        async def continue_generation(self):
            sequence.append("continue")

    actor = Actor()
    roll = Rollout()
    ic = IC()

    async def create(*a, **k):
        return ((ic, roll, 7), actor, None)

    async def update(*a, **k):
        sequence.append("sync")
        sync.append(k.get("rollout_id", -1) + 1)

    class Eval:
        def __init__(self, *a):
            pass

        async def drain(self):
            pass

    class Disposer:
        def add(self, *a):
            pass

    args = types.SimpleNamespace(
        fully_async=schedule != "sync",
        colocate=schedule != "async_split",
        update_weights_interval=1,
        pause_generation_mode="retract",
        colocate_memory_peak_device=None,
        use_critic=False,
        check_weight_update_equal=False,
        offload_rollout=schedule == "fully_async",
        num_rollout=1005,
        start_rollout_id=0,
        eval_interval=None,
        offload_train=False,
        save_trigger_sentinel=None,
        keep_recent_checkpoints=None,
        save_hf=str(tmp_path / "step_{rollout_id}"),
        debug_exit_after_rollout=n,
    )
    monkeypatch.setitem(
        sys.modules,
        "miles.utils.arguments",
        types.SimpleNamespace(validate_async_off_policy_correction=lambda args: None),
    )
    fake = types.ModuleType("training_observation")
    fake.admit_export = lambda *a: None
    old = sys.modules.get("training_observation")
    sys.modules["training_observation"] = fake
    ns = {
        "asyncio": asyncio,
        "os": os,
        "OrchestratorStartupInfo": object,
        "Disposer": Disposer,
        "init_orchestration_script": lambda *a, **k: None,
        "create_trainer_handles": lambda *a, **k: None,
        "compute_trainer_configs": lambda *a: None,
        "create_components": create,
        "maybe_start_api_server": lambda *a, **k: None,
        "maybe_start_mini_ft_controller": lambda *a: None,
        "update_weights": update,
        "emit": lambda *a, **k: None,
        "EvalDispatcher": Eval,
        "should_run_periodic_action": lambda *a: False,
        "remove_rollout_data_refs": lambda *a: None,
        "remove_train_output_refs": lambda *a: None,
        "put": lambda *a: None,
        "run": lambda: tmp_path,
        "export_steps": lambda: workload(mode)["export_steps"],
        "logger": types.SimpleNamespace(info=lambda *a: None),
        "lora_rollout_enabled": lambda *a: False,
    }
    monkeypatch.setenv("RUN", str(tmp_path))
    monkeypatch.setenv("HF", str(tmp_path / "base"))
    try:
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
        asyncio.run(ns["train"](types.SimpleNamespace(args=args), disposer=Disposer()))
    finally:
        if old is None:
            sys.modules.pop("training_observation", None)
        else:
            sys.modules["training_observation"] = old
    assert calls == list(range(n)) and exports == workload(mode)["export_steps"] and sync == list(range(n))
    assert sequence[-1] == "export"
    assert sequence.count("pause") == (n if schedule == "fully_async" else 0)
    assert sequence.count("continue") == (n - 1 if schedule == "fully_async" else 0)
    assert args.num_rollout == 1005


@pytest.mark.parametrize("world", [2, 4])
def test_rank_validation(tmp_path, world):
    c = workload("light")
    for rank in range(world):
        d = tmp_path / "rank_evidence" / str(rank)
        d.mkdir(parents=True)
        identity = {"rank": rank, "world_size": world, "pid": 10 + rank}
        (d / "init.json").write_text(json.dumps(dict(identity, trainer_seed=1234)))
        for step in range(50):
            r, i = divmod(step, 2)
            row = dict(
                identity,
                optimizer_step_calls=step + 1,
                rollout_id=r,
                step_id=i,
                update_successful=True,
                grad_norm_finite=True,
                grad_norm=0.3,
            )
            (d / f"step_{r}_{i}.json").write_text(json.dumps(row))
    assert tc.rank_counts(tmp_path, c, world) == [50] * world
    (d / "step_24_1.json").write_text(json.dumps(dict(row, grad_norm=float("nan"))))
    with pytest.raises(ValueError):
        tc.rank_counts(tmp_path, c, world)


def test_arrow(tmp_path, monkeypatch):
    import runpy

    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    datasets = pytest.importorskip("datasets")
    rows = [{"id": str(i), "contents": "case" + str(i)} for i in range(40, -1, -1)]
    j = tmp_path / "wiki-18.jsonl"
    j.write_text("".join(json.dumps(r) + "\n" for r in rows))
    script = HERE / "prepare_arrow.py" if PACKAGED else HERE / "operator875/prepare_arrow.py"
    runpy.run_path(str(script))["convert"](tmp_path)
    path = CODE / "search_r1_task/train_authority/retrieval_server.py"
    tree = ast.parse(path.read_text())
    func = next(f for f in tree.body if getattr(f, "name", "") == "load_corpus")
    ns = dict(Path=Path, datasets=datasets, json=json)
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"), ns)
    assert list(ns["load_corpus"](j)) == list(ns["load_corpus"](tmp_path / "wiki-18.arrow")) == rows


def test_portable_launcher(tmp_path, monkeypatch):
    """Exercise the packaged launcher without invoking GPU drivers or Podman."""
    import runpy
    import subprocess

    op = HERE if PACKAGED else HERE / "operator875"
    b = json.loads((op / "binding.example.json").read_text())
    b.update(
        root=str(tmp_path),
        selected_uuids=[f"GPU-00000000-0000-0000-0000-{i:012d}" for i in range(4)],
        image_id="sha256:" + "a" * 64,
        gpu_model="NVIDIA H200",
        sglang="test-image",
        training_python="/custom/bin/python",
        sglang_source="/custom/sglang",
        megatron_source="/custom/mcore",
        retriever_timeout_seconds=2400,
        corpus_format="arrow",
    )
    for key in ["base", "training_assets", "eval", "index", "e5", "retriever_env", "retriever_python_root"]:
        (tmp_path / b[key]).mkdir(parents=True)
    (tmp_path / b["training_assets"] / "source_manifest.json").write_text(
        json.dumps({"miles_commit": MILES_REVISION})
    )
    helper = tmp_path / "src/rsi_harness/judge_agent"
    helper.mkdir(parents=True)
    for f in ("rsi-isolate", "rsi_isolate.py", "judge_isolation.py"):
        (helper / f).touch()
    profile = tmp_path / "binding.json"
    profile.write_text(json.dumps(b))
    out = tmp_path / "new"
    submit = tmp_path / "candidate"
    bundle(submit, schedule="async_split")
    main = runpy.run_path(str(op / "run.py"))["main"]
    if not PACKAGED:
        deployment = tmp_path / "mock-task"
        (deployment / "tests/search_r1_task/train_authority").mkdir(parents=True)
        for name in ["native_authority.code_pins.json", "platform.operator-template.json"]:
            (deployment / "tests" / name).write_text("{}")
        monkeypatch.setitem(main.__globals__, "HERE", deployment)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--submission",
            str(submit),
            "--harness",
            str(tmp_path),
            "--binding",
            str(profile),
            "--out",
            str(out),
            "--uncalibrated",
        ],
    )

    def gpu(command, **kwargs):
        assert command[0] == "nvidia-smi"
        return (
            ""
            if "compute-apps" in command[1]
            else "".join(u + ", NVIDIA H200\n" for u in b["selected_uuids"])
        )

    monkeypatch.setattr(subprocess, "check_output", gpu)
    run = MagicMock(return_value=SimpleNamespace(returncode=17))
    monkeypatch.setattr(subprocess, "run", run)
    assert main() == 17 and run.call_count == 1
    argv = run.call_args.args[0]
    assert argv.count("--device") == 4 and b["image_id"] in argv
    exec_cfg = json.loads((out / "platform/execution.json").read_text())
    cfg = json.loads((out / "platform/launch-config.json").read_text())
    assert exec_cfg["runtime"]["gpu_model"] == "NVIDIA H200" and cfg["calibration"] is None
    assert exec_cfg["pristine_sources"]["sglang"] == "/custom/sglang"
    assert exec_cfg["path"].startswith("/custom/bin:") and cfg["megatron_source"] == "/custom/mcore"
    assert exec_cfg["corpus_format"] == "arrow" and exec_cfg["retriever_timeout_seconds"] == 2400
    (submit / "candidate.json").write_text("{")
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "rejected") if v == str(out) else v for v in sys.argv])
    assert main() == 0 and run.call_count == 1
    assert (tmp_path / "rejected/logs/reward.txt").read_text().strip() == "0.0"
