"""Paper call timing with injectable dependencies; no GPU imports.

This is review-dependent execution code, not an isolation/security boundary.
"""
from dataclasses import dataclass
import math
import statistics
import time


@dataclass(frozen=True)
class Scale:
    name: str
    n: int
    k: int
    d: int = 96


SCALES = (Scale("deep1b-10M", 10_000_000, 65_536),
          Scale("deep1b-100M", 100_000_000, 262_144))
SEED = 10


def scale_for(dataset):
    """Return a canonical parent-selected workload; reject aliases and dimensions."""
    if not isinstance(dataset, str):
        raise ValueError("dataset must be a canonical scale name")
    for scale in SCALES:
        if dataset == scale.name:
            return scale
    raise ValueError("unsupported canonical dataset: " + dataset)


class PhaseFailure(Exception):
    def __init__(self, phase, cause, durations=()):
        super().__init__(str(cause))
        self.phase = phase
        self.cause = cause
        self.durations = list(durations)


def timed_call(call, *, sync, free, capture, clock=time.perf_counter):
    """paper_xb.py:140-159: same call warms and measures; first output wins."""
    durations = []
    phase = "warmup"
    try:
        call()  # discard warm-up output; deliberately the identical call/data
        phase = "warmup_sync"
        sync()
        first = None
        for index in range(3):
            phase = f"prepare_call_{index + 1}"
            free()
            sync()
            phase = f"measured_call_{index + 1}"
            start = clock()
            out = call()
            sync()
            elapsed = clock() - start
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Measured elapsed time must be finite and positive")
            durations.append(elapsed)
            if index == 0:
                phase = "capture_first_output"
                first = capture(out)  # host copy AFTER stopping the clock
            del out
            if durations[0] >= 2.0:
                break
        return first, statistics.median(durations), durations
    except Exception as exc:
        raise PhaseFailure(phase, exc, durations) from exc


def failure(phase, exc, durations=()):
    return {"status": "failed", "failure_phase": phase,
            "error_type": type(exc).__name__, "error": str(exc),
            "seconds_calls": list(durations), "score_eligible": False}


def run_case(scale, prepare, *, clock=time.perf_counter):
    """Preparation and scoring are outside timed_call; never retry for quality."""
    case = None
    phase = "prepare"
    durations = []
    result = None
    try:
        case = prepare(scale)
        first, seconds, durations = timed_call(
            case.call, sync=case.sync, free=case.free, capture=case.capture, clock=clock)
        phase = "score_first_output"
        quality = case.score(first)
        if not math.isfinite(quality) or quality < 0:
            raise ValueError("MSE must be finite and nonnegative")
        result = {"status": "ok", "seconds": seconds, "seconds_calls": durations,
                  "test_mse": quality, "centers_from_measured_call": 1,
                  "score_eligible": False}
    except PhaseFailure as exc:
        result = failure(exc.phase, exc.cause, exc.durations)
    except Exception as exc:
        result = failure(phase, exc, durations)
    finally:
        if case is not None:
            try:
                case.close()
            except Exception as exc:
                if result is not None and result["status"] == "failed":
                    result["cleanup_error"] = str(exc)
                else:
                    result = failure("cleanup", exc, durations)
    return {"dataset": scale.name, "n": scale.n, "k": scale.k, "d": scale.d,
            "seed": SEED, "input": "cast", **result}


def run_scales(dispatch):
    """Blocking dispatch: finish one scale before starting the next, even on failure."""
    results = []
    for scale in SCALES:
        try:
            result = dispatch(scale)
        except Exception as exc:
            result = failure("dispatch", exc)
        results.append({**result, "dataset": scale.name, "n": scale.n, "k": scale.k})
    return results
