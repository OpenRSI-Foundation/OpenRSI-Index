"""Task-owned subprocess entry. No production backend is silently substituted."""
import argparse
import json
from pathlib import Path
from .adapter import judge, write_result
from .cpu_backend import CPUBackend


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--submission", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["light", "full"], required=True)
    p.add_argument("--backend", choices=["cpu"], required=True)
    p.add_argument("--allow-mocked-execution", action="store_true")
    a = p.parse_args()
    if not a.allow_mocked_execution:
        p.error("CPU backend requires explicit --allow-mocked-execution; real executor unavailable")
    backend = CPUBackend()
    result = judge(a.submission, a.mode, backend)
    result["backend_events"] = backend.events
    result["limitations"] = "CPU synthetic training/eval/checkpoint/clock; physical isolation and real timing NOT validated"
    write_result(result, a.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
