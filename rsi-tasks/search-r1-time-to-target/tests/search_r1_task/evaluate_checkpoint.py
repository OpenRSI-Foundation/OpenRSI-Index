"""Operator evaluator entry. Run inside the private, pristine Judge GPU environment."""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
from types import SimpleNamespace
from urllib.request import Request, urlopen

# The Judge invokes the script with -I. Only the installed Judge package is trusted.
if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search_r1_task.contract import COUNTS, workload
from search_r1_task.eval_em import em_check, generated_answer
from search_r1_task.frozen_eval_rollout import question, run_one

FULL_MANIFEST = "f686d2ff92d51fea846e6b1e4fff9f1f460ad61e43cae613a0a80655f82ef737"
EXECUTION = Path("/tests/platform/execution.json")
DATA = Path("/tests/eval-assets/eval875")
SAMPLES_SHA256 = "4f837ef183ac73561842704b18049ad7708b5b6d31013b43a45fa114f84ab670"
from search_r1_task.retriever_config import retriever_config
RETRIEVER_SCRIPT = Path(__file__).resolve().parent / "train_authority" / "retrieval_server.py"
RETRIEVER = "http://127.0.0.1:19000/retrieve"
SERVER = "http://127.0.0.1:19001"


def select_samples(mode, directory=DATA):
    counts = workload(mode)["evaluation_counts"]
    raw = (directory / "samples.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SAMPLES_SHA256:
        raise ValueError("frozen 875 prompts or labels changed")
    rows = json.loads(raw)
    manifest = [{"id": r["test_row_id"], "source": r["data_source"], "question": question(r["prompt"])}
                for r in rows]
    if (hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != FULL_MANIFEST
            or manifest != json.loads((directory / "sample_manifest.json").read_text())
            or len({m["id"] for m in manifest}) != 875
            or Counter(r["data_source"] for r in rows) != COUNTS):
        raise ValueError("frozen 875 sample IDs, order or counts changed")
    seen = Counter()
    selected = []
    for row in rows:
        source = row["data_source"]
        if seen[source] < counts[source]:
            selected.append(dict(row, id=row["test_row_id"]))
            seen[source] += 1
    return selected


def start_service(stack, argv, env, log_path, url, payload=None, readiness_seconds=600):
    stream = stack.enter_context(log_path.open("xb"))
    # Inherit the evaluator process group so ProcessBackend can reap descendants on timeout.
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream,
                             stderr=subprocess.STDOUT, env=env)

    def close():
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    stack.callback(close)
    request = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    deadline = time.monotonic() + readiness_seconds
    while child.poll() is None and time.monotonic() < deadline:
        try:
            with urlopen(request, timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"service failed readiness check; see {log_path.name}")


async def evaluate(rows, tokenizer, predictions):
    import aiohttp

    args = SimpleNamespace(max_turns=4, retriever_url=RETRIEVER, sglang_url=SERVER + "/generate")
    expected = {r["id"]: r for r in rows}
    remaining = iter(rows)
    sem = asyncio.Semaphore(64)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600, sock_connect=30)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=64)) as session:
        with predictions.open("x") as stream:
            async def worker():
                for row in remaining:
                    prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
                    response = await run_one(session, args, tokenizer, prompt, sem)
                    events = response["events"]
                    # Keep generated turns private. Replay uses the Judge-owned row and its gold.
                    record = {"id": row["id"], "turns": [event["text"] for event in events]}
                    stream.write(json.dumps(record) + "\n")

            await asyncio.gather(*(worker() for _ in range(min(len(rows), 64))))
    return score_predictions(predictions, expected)


def score_predictions(path, expected):
    counts = Counter()
    correct = Counter()
    seen = set()
    with path.open() as records:
        for line in records:
            record = json.loads(line)
            index = record["id"]
            if index in seen or index not in expected:
                raise ValueError("duplicate or unknown test ID")
            seen.add(index)
            row = expected[index]
            source = row["data_source"]
            answer = generated_answer([{"text": turn} for turn in record["turns"]])
            targets = row["reward_model"]["ground_truth"]["target"]
            counts[source] += 1
            correct[source] += int(answer is not None and em_check(answer, targets))
    if seen != expected.keys():
        raise ValueError("incomplete predictions")
    return dict(counts), {s: correct[s] / n for s, n in counts.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path,
                        help="operator-only read-only source for a saved reference")
    args = parser.parse_args()
    req = json.loads(args.request.read_text())
    fixed = workload(req["mode"])
    checkpoint = Path(req["checkpoint"])
    if req["fixture"] is not False or req["workload"] != fixed:
        raise ValueError("invalid physical evaluation contract")
    if args.reference_checkpoint is not None:
        from search_r1_task.checkpoint import admit
        if (req["mode"] != "full" or not checkpoint.is_absolute()
                or checkpoint != args.reference_checkpoint or checkpoint.name != "step_99"):
            raise ValueError("reference requires the original 100-call checkpoint")
        admit(checkpoint, "full", Path(req["base_model"]))
    elif checkpoint != args.request.parent / "hf" / f"step_{fixed['final_step']}":
        raise ValueError("wrong checkpoint for this evaluation")
    execution = json.loads(EXECUTION.read_text())
    if execution["runtime"] != req["runtime"]:
        raise ValueError("evaluator runtime differs from the training image")
    retrieval,_ = retriever_config(execution)
    python = Path(execution["python"])
    if not python.is_absolute() or not python.is_file():
        raise ValueError("operator evaluation interpreter missing")
    # The Harness interpreter may differ from the image's SGLang/Transformers venv.
    env = os.environ | execution["environment"] | {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "RETRIEVER_PORT": "19000",
        "OMP_NUM_THREADS": "8", "TOKENIZERS_PARALLELISM": "false",
    }
    if Path(sys.executable) != python:
        os.execve(python, [str(python), "-I", str(Path(__file__).resolve()), *sys.argv[1:]], env)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    initial = AutoTokenizer.from_pretrained(req["base_model"], local_files_only=True)
    if tokenizer.get_vocab() != initial.get_vocab() or tokenizer.chat_template != initial.chat_template:
        raise ValueError("tokenizer differs from official Instruct initialization")
    rows = select_samples(req["mode"])
    private = args.request.parent
    with ExitStack() as services:
        # Training has already exited. Both evaluation services share this fresh
        # private cache on the writable temp mount of the read-only image.
        home = Path(services.enter_context(tempfile.TemporaryDirectory(prefix="qwen-eval-", dir="/tmp")))
        cache_env = {"HOME": str(home), "XDG_CACHE_HOME": str(home / "cache"),
                     "HF_HOME": str(home / "hf"), "HF_DATASETS_CACHE": str(home / "hf/datasets")}
        env.update(cache_env)
        retriever_env = env | execution["retriever_environment"] | cache_env | {"RETRIEVER_PORT": "19000"}
        start_service(services, [retrieval["retriever_python"], str(RETRIEVER_SCRIPT), "--index_path",
                      "/judge-assets/index/e5_Flat.index", "--corpus_path", retrieval["corpus_path"],
                      "--topk", "3", "--retriever_name", "e5", "--retriever_model",
                      "/judge-assets/models/e5-base-v2", "--faiss_gpu"], retriever_env, private / "eval-retriever.log",
                      RETRIEVER, {"queries": ["who wrote hamlet"], "topk": 3, "return_scores": False},
                      retrieval["retriever_timeout_seconds"])
        start_service(services, [sys.executable, "-I", "-m", "sglang.launch_server", "--model-path",
                      str(checkpoint), "--host", "127.0.0.1", "--port", "19001", "--dp-size", "1",
                      "--tp-size", "1", "--base-gpu-id", "0", "--dtype", "bfloat16", "--mem-fraction-static", "0.65",
                      "--max-total-tokens", "262144", "--max-running-requests", "64", "--chunked-prefill-size", "2048", "--context-length", "4096",
                      "--random-seed", "0", "--log-level", "warning"], env, private / "eval-sglang.log",
                      SERVER + "/health")
        counts, em = asyncio.run(evaluate(rows, tokenizer, private / "eval-turns.private.jsonl"))
    if counts != fixed["evaluation_counts"]:
        raise ValueError("incorrect number of evaluated examples")
    with args.result.open("x") as output:
        json.dump({"nonce": req["nonce"], "checkpoint": str(checkpoint), "workload": fixed,
                   "counts": counts, "per_source_em": em, "runtime": req["runtime"],
                   "full_manifest_sha256": FULL_MANIFEST, "fixture": False,
                   "saved_reference": args.reference_checkpoint is not None}, output)


if __name__ == "__main__":
    main()
