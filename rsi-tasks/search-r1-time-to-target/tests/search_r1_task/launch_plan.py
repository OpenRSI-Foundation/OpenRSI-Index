"""Fixed Instruct100 training argv from the successful recipe, no shell evaluation."""

import json
from pathlib import Path
from .retriever_config import retriever_config
from .contract import workload, MODEL, REVISION
from .adapter import InfrastructureFailure, validate_systems

# Ray keeps 48 scheduling CPUs. Avoid allocating an idle worker and native
# thread pools for every CPU before the four-rank job has requested them.
TRAIN_RUNTIME_ENV = {
    "SGLANG_AUTO_NUMA_BIND": "0",
    "RAY_enable_worker_prestart": "0",
    "RAY_prestart_worker_first_driver": "0",
    "OPENBLAS_NUM_THREADS": "4",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "RAYON_NUM_THREADS": "4",
    "TOKIO_WORKER_THREADS": "4",
}


def training_plan(
    bundle,
    mode,
    *,
    base="/judge-assets/base/Qwen2.5-1.5B-Instruct",
    output="/candidate-output/run",
    authority="/judge-authority",
    python="/opt/sglang/bin/python3",
):
    c = workload(mode)
    args = json.loads(Path(__file__).with_name("reference_argv.json").read_text())
    knobs = bundle.config["training"]
    validate_systems(knobs)
    schedule = knobs.get("schedule", "sync")
    split = schedule == "async_split"
    ranks = 2 if split else c["hardware"]["gpus"]

    def setval(flag, value):
        if args.count(flag) != 1:
            raise InfrastructureFailure("ambiguous reference argv: " + flag)
        args[args.index(flag) + 1] = str(value)

    for flag, value in {
        "--actor-num-gpus-per-node": ranks,
        "--rollout-num-gpus": ranks,
        "--hf-checkpoint": base,
        "--ref-load": base,
        "--save": output + "/training_state_forbidden",
        "--save-hf": output + "/hf/step_{rollout_id}",
        "--save-debug-event-data": output + "/debug_events",
        "--prompt-data": "/judge-assets/data/train_filtered.parquet",
        "--custom-generate-function-path": "generate_search_r1_baseline.generate",
        "--custom-rm-path": "generate_search_r1_baseline.reward_func",
        "--custom-megatron-before-train-step-hook-path": "rank_evidence.before_train_step",
        "--max-tokens-per-gpu": bundle.config["training"]["max_tokens_per_gpu"],
    }.items():
        setval(flag, value)
    for key, flag in [
        ("use_distributed_post", "--use-distributed-post"),
        ("no_offload_train", "--no-offload-train"),
    ]:
        if not bundle.config["training"][key]:
            args.remove(flag)
    if "sglang_mem_fraction_static" in knobs:
        setval("--sglang-mem-fraction-static", knobs["sglang_mem_fraction_static"])
    recompute = knobs.get("recompute", "full")
    if recompute != "full":
        for flag in ("--recompute-granularity", "--recompute-method", "--recompute-num-layers"):
            i = args.index(flag)
            del args[i : i + 2]
        if recompute == "selective":
            args.extend(["--recompute-granularity", "selective"])
    if knobs.get("no_offload_rollout", split):
        args.append("--no-offload-rollout")
    if split:
        args.remove("--colocate")
    if schedule != "sync":
        args.extend(
            [
                "--fully-async",
                "--num-gpus-per-node",
                "4",
                "--pause-generation-mode",
                "retract",
                "--update-weights-interval",
                "1",
                "--async-unused-samples-handler",
                "retry",
                "--max-weight-staleness",
                str(knobs.get("max_weight_staleness", 2)),
                "--async-max-concurrent-samples",
                str(knobs.get("async_max_concurrent_samples", 2560)),
                "--async-data-buffer-capacity-factor",
                str(knobs.get("async_data_buffer_capacity_factor", 2.0)),
                "--use-tis" if knobs.get("correction") == "tis" else "--use-rollout-logprobs",
            ]
        )
    if "--load" in args or args[args.index("--num-rollout") + 1] != "1005":
        raise InfrastructureFailure("resume/horizon mismatch")
    # Miles allocates SGLang service ports starting at 20000.
    ports = {"retriever": 19000, "ray_head": 19011, "worker_min": 12000, "worker_max": 12999}
    return {
        "ports": ports,
        "schedule": schedule,
        "trainer_ranks": ranks,
        **retriever_config({})[0],
        "argv": [python, authority + "/train_driver.py", *args],
        "workload": c,
        "initialization": {
            "model": MODEL,
            "revision": REVISION,
            "actor": base,
            "reference": base,
            "rollout": base,
        },
        "export_steps": c["export_steps"],
        "required_environment": {
            **TRAIN_RUNTIME_ENV,
            "PYTHONPATH": authority
            + ":/candidate-source/sglang/python:/candidate-source/miles:/judge-sources/Megatron-LM",
            "SEARCH_R1_URL": f"http://127.0.0.1:{ports['retriever']}/retrieve",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "RUN": output,
            "HF": base,
            "JUDGE_MODE": mode,
            "JUDGE_SCHEDULE": schedule,
        },
        "launch_attempted": False,
    }
