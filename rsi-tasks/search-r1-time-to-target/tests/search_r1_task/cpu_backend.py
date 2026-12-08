"""Synthetic training/evaluation for CPU integration only; never a real score."""
from .adapter import Bundle, Training, Evaluation, COUNTS


class CPUBackend:
    mocked = True

    def __init__(self):
        self.events = []
        self.quality = None

    def train(self, bundle: Bundle, mode: str) -> Training:
        self.events.append("train")
        tokens = bundle.config["training"]["max_tokens_per_gpu"]
        # An explicit synthetic response model: actual submitted systems knob
        # changes downstream quality. This does not predict real model behavior.
        self.quality = 0.26 if tokens >= 12288 else 0.20
        step = bundle.config["normal_stop"]["iterations"] - 1 if mode == "full" else 24
        return Training("completed", 5000.0 if mode == "full" else 600.0,
                        f"mock://step_{step}", step, True, True)

    def evaluate(self, checkpoint: str, mode: str) -> Evaluation:
        self.events.append("evaluate")
        assert checkpoint.startswith("mock://") and self.quality is not None
        return Evaluation(COUNTS.copy() if mode == "full" else {k: 50 for k in COUNTS},
                          {k: self.quality for k in COUNTS})
