"""Single isolated candidate tree; trusted retriever, Ray and native train loop."""

import json, os, subprocess, sys, time, urllib.request
from pathlib import Path


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    env = dict(os.environ, **plan["required_environment"])
    children = []
    ports = plan["ports"]
    env["RETRIEVER_PORT"] = str(ports["retriever"])

    def start(cmd, name, child_env=None):
        stream = sys.stderr if name == "retriever.log" else sys.stdout
        p = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, env=child_env or env
        )
        children.append(p)
        return p

    try:
        root = "/judge-assets"
        authority = Path(__file__).parent
        ret = start(
            [
                plan["retriever_python"],
                str(authority / "retrieval_server.py"),
                "--index_path",
                root + "/index/e5_Flat.index",
                "--corpus_path",
                plan["corpus_path"],
                "--topk",
                "3",
                "--retriever_name",
                "e5",
                "--retriever_model",
                root + "/models/e5-base-v2",
                "--faiss_gpu",
            ],
            "retriever.log",
            env
            | plan["retriever_environment"]
            | {"RETRIEVER_PORT": env["RETRIEVER_PORT"], "PYTHONPATH": str(authority)},
        )
        end = time.monotonic() + plan["retriever_timeout_seconds"]
        while time.monotonic() < end:
            if ret.poll() is not None:
                raise RuntimeError("retriever exited")
            try:
                request = urllib.request.Request(
                    env["SEARCH_R1_URL"],
                    data=json.dumps(
                        {"queries": ["who wrote hamlet"], "topk": 3, "return_scores": False}
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("retriever readiness")
        ray_command = [
            "ray",
            "start",
            "--head",
            "--node-ip-address",
            "127.0.0.1",
            "--num-gpus",
            str(plan["workload"]["hardware"]["gpus"]),
            "--num-cpus",
            "48",
            "--disable-usage-stats",
            "--temp-dir",
            plan["ray_tmp"],
            "--port",
            str(ports["ray_head"]),
            "--min-worker-port",
            str(ports["worker_min"]),
            "--max-worker-port",
            str(ports["worker_max"]),
        ]
        subprocess.run(
            ray_command, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env, check=True, timeout=120
        )
        env["RAY_ADDRESS"] = f"127.0.0.1:{ports['ray_head']}"
        code = start(plan["argv"], "training.log").wait()
        if ret.poll() is not None:
            raise RuntimeError("retriever exited during training")
        print(f"train subprocess exit={code}", flush=True)
        return 42 if code else 0
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        # rsi-isolate owns final descendant teardown, including daemonized Ray workers.


if __name__ == "__main__":
    raise SystemExit(main())
