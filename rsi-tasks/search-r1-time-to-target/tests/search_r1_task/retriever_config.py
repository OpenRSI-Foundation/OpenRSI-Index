"""One operator-only binding for training and evaluation retrieval."""
from pathlib import Path
import re


def retriever_config(execution):
    seconds = execution.get("retriever_timeout_seconds", 1800)
    if type(seconds) is not int or not 1 <= seconds <= 3600:
        raise ValueError("retriever timeout must be 1..3600 seconds")
    fmt = execution.get("corpus_format", "jsonl")
    if execution.get("runtime",{}).get("corpus_format",fmt) != fmt:
        raise ValueError("corpus and runtime differ")
    if fmt not in ("jsonl", "arrow"):
        raise ValueError("unknown corpus format")
    prefix = execution.get("retriever_prefix", "/judge-env")
    runtime = execution.get("retriever_runtime", "cpython-3.10.19")
    if (not re.fullmatch(r"(/[-a-zA-Z0-9_]+)+", prefix)
            or Path(prefix).parts[1] in {"tests","logs","proc","dev","sys","workspace","judge-work"}
            or not re.fullmatch(r"cpython-[0-9]+(\.[0-9]+){1,2}", runtime)):
        raise ValueError("invalid retriever installation")
    env = Path(prefix)/"envs/retriever"
    corpus = "/judge-assets/index/wiki-18." + fmt
    return ({"retriever_python": str(env / "bin/python"), "corpus_path": corpus,
             "retriever_timeout_seconds": seconds}, [env, Path(prefix)/"runtime"/runtime])
