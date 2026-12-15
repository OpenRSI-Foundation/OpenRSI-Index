"""Run the packaged checkpoint evaluator on a provisioned four-GPU allocation."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tests"))
from search_r1_task.contract import MILES_REVISION, MODEL, REVISION, workload


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--submission", type=Path)
    parser.add_argument("--mode", choices=("full", "light"), default="full")
    parser.add_argument(
        "--harness", type=Path, help="RSI-Harness checkout with the deployment isolation helpers"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--binding", type=Path, required=True, help="operator deployment JSON")
    parser.add_argument("--reference", type=Path, default=HERE / "tests/reference875.json")
    parser.add_argument("--uncalibrated", action="store_true", help="record time and quality only")
    args = parser.parse_args()
    b = json.loads(args.binding.read_text())
    root = Path(b["root"]).resolve(strict=True)

    def asset(key):
        return (root / b[key]).resolve(strict=True)

    from search_r1_task.retriever_config import retriever_config

    retrieval = {k: b[k] for k in ("retriever_prefix", "retriever_runtime", "corpus_format")}
    retrieval["retriever_timeout_seconds"] = b.get("retriever_timeout_seconds", 1800)
    retriever_config(retrieval)
    prefix = retrieval["retriever_prefix"]
    runtime = {
        "image": b["image_id"],
        "sglang": b["sglang"],
        "gpu_model": b["gpu_model"],
        "corpus_format": retrieval["corpus_format"],
        "evaluator": "project-search-r1-eval875-event-local-v2-dual",
    }
    if args.mode == "light":
        args.uncalibrated = True
    if args.checkpoint is None and not args.uncalibrated:
        from search_r1_task.calibration import load_reference

        reference, status = load_reference(args.reference, runtime)
        if reference is None:
            raise ValueError("profile needs its own calibration or --uncalibrated: " + status)

    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None
    if args.submission:
        if not args.harness:
            parser.error("a submitted training run requires --harness")
        from search_r1_task.adapter import (
            read_bundle,
            InvalidCandidate,
            UnsupportedCandidate,
            write_result,
            invalid_submission,
        )

        try:
            bundle = read_bundle(args.submission)
        except (InvalidCandidate, UnsupportedCandidate) as exc:
            # The convenience launcher also reports preflight rejections as Judge feedback.
            result = invalid_submission(args.mode, False, exc)
            out = args.out.resolve()
            out.mkdir(mode=0o700, parents=True, exist_ok=False)
            from search_r1_task.harness_entry import publish

            write_result(result, out / "logs/task-result")
            publish(result, out / "logs/task-result")
            write(out / "terminal.json", {"returncode": 0, "end": time.time(), "preflight": True})
            return 0
    if checkpoint and (
        checkpoint.name != "step_99"
        or not checkpoint.is_relative_to(asset("checkpoints"))
        or args.mode != "full"
    ):
        raise ValueError("expected a saved step_99")
    base = asset("base")
    uuids = b["selected_uuids"]
    import re

    if (
        len(set(uuids)) != 4
        or len(uuids) != 4
        or not all(re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", u) for u in uuids)
    ):
        raise ValueError("four distinct GPU UUIDs required")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", b["image_id"]):
        raise ValueError("supply a pinned local image ID")
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with ExitStack() as held:
        for key in sorted(uuids):
            fd = held.enter_context((root / (".gpu-" + key + ".lock")).open("a"))
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
        )
        if set(apps.splitlines()) & set(uuids):
            raise RuntimeError("one of the four assigned GPUs is in use")
        platform = out / "platform"
        platform.mkdir()
        (out / "home").mkdir()
        (out / "tmp").mkdir()
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True
        )
        models = dict(line.split(", ", 1) for line in devices.splitlines())
        if any(models.get(u) != runtime["gpu_model"] for u in uuids):
            raise ValueError("profile hardware mismatch")
        env = {
            "HOME": "/work/home",
            "TMPDIR": "/tmp",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "NVIDIA_VISIBLE_DEVICES": "void",
            "HF_HOME": "/work/home/hf",
            "LD_LIBRARY_PATH": b["training_ld_library_path"],
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
        }
        if checkpoint:
            write(
                platform / "execution.json",
                {
                    **retrieval,
                    "runtime": runtime,
                    "python": b["training_python"],
                    "environment": env,
                    "retriever_environment": {"LD_LIBRARY_PATH": b["retriever_ld_library_path"]},
                },
            )
        nonce = uuid.uuid4().hex
        if checkpoint:
            write(
                out / "eval_request.json",
                {
                    "nonce": nonce,
                    "workload": workload("full"),
                    "mode": "full",
                    "runtime": runtime,
                    "fixture": False,
                    "base_model": "/instruct_hf",
                    "checkpoint": str(checkpoint),
                },
            )
        memory = "96g" if checkpoint else "192g"
        cmd = [
            *b["podman_argv"],
            "run",
            "--name",
            "qwen100-eval-" + nonce[:12],
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "8192",
            "--cpus",
            "32" if checkpoint else "56",
            "--memory",
            memory,
            "--memory-swap",
            memory,
            "--shm-size",
            "40g" if checkpoint else "80g",
            "--timeout",
            "5400" if checkpoint else "27000",
            "--entrypoint",
            b["training_python"],
        ]
        for key in uuids:
            cmd.extend(["--device", "nvidia.com/gpu=" + key])
        mounts = [
            (HERE / "tests/search_r1_task", "/tests/search_r1_task", "ro"),
            (platform, "/tests/platform", "ro"),
            (asset("eval"), "/tests/eval-assets/eval875", "ro"),
            (asset("retriever_env"), prefix + "/envs/retriever", "ro"),
            (asset("retriever_python_root"), prefix + "/runtime/" + retrieval["retriever_runtime"], "ro"),
            (asset("index"), "/judge-assets/index", "ro"),
            (asset("e5"), "/judge-assets/models/e5-base-v2", "ro"),
            (base, "/instruct_hf", "ro"),
            (out / "tmp", "/tmp", "rw"),
        ]
        if checkpoint:
            mounts += [(checkpoint, checkpoint, "ro"), (out, "/work", "rw")]
        else:
            assets = asset("training_assets")
            if json.loads((assets / "source_manifest.json").read_text())["miles_commit"] != MILES_REVISION:
                raise ValueError("pristine Miles revision differs")
            submit = out / "submission"
            submit.mkdir()
            for name, value in bundle.text.items():
                (submit / name).write_text(value)
            helper = args.harness.resolve() / "src/rsi_harness/judge_agent"
            for f in ("rsi-isolate", "rsi_isolate.py", "judge_isolation.py"):
                if not (helper / f).is_file():
                    raise ValueError("missing Harness isolation helper: " + f)
            for d in ("judge-work", "logs", "sources"):
                (out / d).mkdir(mode=0o700)
                if d != "logs":
                    (out / d).chmod(0o755)
            # Container root owns the protected /tests directory. Only its sibling
            # train_authority is mounted separately and granted to the training uid.
            protected = out / "tests"
            shutil.copytree(HERE / "tests", protected)
            protected.chmod(0o700)
            (protected / "platform").mkdir()
            (protected / "eval-assets/eval875").mkdir(parents=True)
            mounts = [(s, d, m) for s, d, m in mounts if d != "/tests/search_r1_task"]
            mounts = [(protected, "/tests", "ro"), *mounts]
            authority = out / "train-authority"
            shutil.copytree(HERE / "tests/search_r1_task/train_authority", authority)
            authority.chmod(0o755)
            for item in authority.rglob("*"):
                item.chmod(0o755 if item.is_dir() else 0o644)
            mounts += [
                (authority, "/judge-authority", "ro"),
                (helper, "/opt/rsi-isolate", "ro"),
                (helper / "rsi-isolate", "/usr/local/bin/rsi-isolate", "ro"),
                (assets / "miles", "/pristine/miles", "ro"),
                (assets / "data/train_filtered.parquet", "/judge-assets/data/train_filtered.parquet", "ro"),
                (out / "sources", "/judge-sources", "rw"),
                (out / "judge-work", "/judge-work", "rw"),
                (out / "logs", "/logs/verifier", "rw"),
                (submit, "/workspace/submission", "ro"),
            ]
            for cap in ("SETUID", "SETGID", "CHOWN", "DAC_OVERRIDE", "FOWNER", "KILL"):
                cmd += ["--cap-add", cap]
            env = {
                "PATH": str(Path(b["training_python"]).parent) + ":/usr/local/bin:/usr/bin:/bin",
                "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                "NVIDIA_VISIBLE_DEVICES": "void",
                "RSI_JUDGE_ISOLATION_FALLBACK": "none",
                "RSI_JUDGE_NETNS": "private",
                "PYTHONDONTWRITEBYTECODE": "1",
                "LD_LIBRARY_PATH": b["training_ld_library_path"],
            }
            training_env = {k: env[k] for k in ("PATH", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")}
            execution = {
                **retrieval,
                "miles_revision": MILES_REVISION,
                "runtime": runtime,
                "python": b["training_python"],
                "path": env["PATH"],
                "train_authority": "/judge-authority",
                "authority_sha256": json.loads((protected / "native_authority.code_pins.json").read_text()),
                "pristine_sources": {"miles": "/pristine/miles", "sglang": b["sglang_source"]},
                "environment": training_env,
                "retriever_environment": {"LD_LIBRARY_PATH": b["retriever_ld_library_path"]},
                "private_network_verified": True,
            }
            write(platform / "execution.json", execution)
            write(
                platform / "initial_source.json",
                {
                    "model": MODEL,
                    "revision": REVISION,
                    **dict.fromkeys(("path", "actor", "reference", "rollout"), "/instruct_hf"),
                },
            )
            cfg = json.loads((protected / "platform.operator-template.json").read_text())
            cfg.update(
                base_model="/instruct_hf",
                mode=args.mode,
                runtime=runtime,
                template_only=False,
                megatron_source=b["megatron_source"],
                allocation_deadline_monotonic=time.monotonic() + 27000,
            )
            # The container checks the actual isolation, private interface set and
            # CUDA devices before it activates the supplied platform settings.
            cfg["calibration"] = None
            if not args.uncalibrated:
                write(platform / "reference.json", reference)
                cfg["calibration"] = "/tests/platform/reference.json"
            write(platform / "launch-config.json", cfg)
            write(platform / "uuids.json", uuids)
            mounts = [(s, d, "rw" if d == "/tests/platform" else m) for s, d, m in mounts]
        for src, dest, mode in mounts:
            cmd.extend(["-v", f"{src}:{dest}:{mode}"])
        for key, value in env.items():
            cmd.extend(["--env", f"{key}={value}"])
        entry = (
            [
                "/tests/search_r1_task/evaluate_checkpoint.py",
                "--reference-checkpoint",
                str(checkpoint),
                "--request",
                "/work/eval_request.json",
                "--result",
                "/work/eval_receipt.json",
            ]
            if checkpoint
            else ["/tests/search_r1_task/activate_platform.py"]
        )
        cmd += [b["image_id"], "-I", *entry]
        write(out / "launch.json", {"argv": cmd, "start": time.time(), "owner": os.getpid()})
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode
        if args.submission and rc == 0:
            feedback = json.loads((out / "logs/task-result/feedback.json").read_text())
            if feedback["status"] == "infrastructure_failure" or (
                not args.uncalibrated and feedback["status"] == "full_completed_pending_calibration"
            ):
                print(feedback["reason"], file=sys.stderr)
                rc = 1
        write(out / "terminal.json", {"returncode": rc, "end": time.time()})
        return rc


if __name__ == "__main__":
    sys.exit(main())
