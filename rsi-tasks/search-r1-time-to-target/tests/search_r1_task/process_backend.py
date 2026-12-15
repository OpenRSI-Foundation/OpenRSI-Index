"""Protected-controller lifecycle integration, with explicit CPU-fixture mode.

Production commands are operator-installed, hash-pinned Judge components. A
candidate cannot supply a command, receipt path, clock or evaluator. This module
does not allocate GPUs. Physical platform gates are checked before subprocesses.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from .adapter import Bundle, Training, Evaluation, InfrastructureFailure


def digest(path):
    # Small operator-installed executable authority only, never model data.
    p=Path(path)
    if p.stat().st_size>1024*1024:raise InfrastructureFailure('code pin exceeds1MiB')
    return hashlib.sha256(p.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Platform:
    controller: Path
    evaluator: Path
    python: str
    scratch: Path
    controller_sha256: str
    evaluator_sha256: str
    base_model: Path | None = None
    initial_source_receipt: dict | None = None
    runtime: dict | None = None
    authority_sha256: dict | None = None
    fixture: bool = False
    physical_isolation_verified: bool = False
    private_network_verified: bool = False
    input_identity_verified: bool = False
    owned_allocation_verified: bool = False
    allocation_deadline_monotonic: float | None = None
    light_train_seconds: float = 2700
    full_train_seconds: float = 21600
    evaluation_seconds: float = 5400

    def verify(self):
        for p,expected in ((self.controller,self.controller_sha256),(self.evaluator,self.evaluator_sha256)):
            if p.is_symlink() or not p.is_file() or digest(p)!=expected:
                raise InfrastructureFailure("trusted controller/evaluator missing")
        if self.authority_sha256:
            for name,expected in self.authority_sha256.items():
                p=Path(name)
                if p.is_symlink() or not p.is_file() or digest(p)!=expected:raise InfrastructureFailure('authority helper code pin mismatch')
        elif not self.fixture:
            raise InfrastructureFailure('protected helper code pins missing')
        keys={"image","sglang","evaluator"}
        if not self.fixture:
            keys.update({"gpu_model","corpus_format"})
        if type(self.runtime) is not dict or set(self.runtime)!=keys or not all(isinstance(v,str) and v for v in self.runtime.values()):
            raise InfrastructureFailure("operator runtime identity incomplete")
        from .checkpoint import initial_source
        if self.base_model is None or self.initial_source_receipt is None:
            raise InfrastructureFailure("official initial model receipt missing")
        initial_source(self.initial_source_receipt,self.base_model)
        if not self.fixture:
            if not all((self.physical_isolation_verified,
                        self.private_network_verified, self.input_identity_verified,
                        self.owned_allocation_verified)):
                raise InfrastructureFailure("production isolation/network/identity/allocation gates incomplete")
            if self.allocation_deadline_monotonic is None or self.allocation_deadline_monotonic <= time.monotonic():
                raise InfrastructureFailure("missing or expired independent allocation deadline")
            # Runtime image must install these Harness primitives read-only.
            if not Path("/usr/local/bin/rsi-isolate").is_file():
                raise InfrastructureFailure("Harness rsi-isolate not installed in Judge")


class ProcessBackend:
    """Run trusted train controller once, then pristine evaluator after admission."""

    def __init__(self, platform: Platform):
        self.platform = platform
        self.mocked = platform.fixture
        self.events = []
        self.checkpoint = None
        self.run = None
        self.nonce = None

    def _command(self, script: Path, request: Path, result: Path) -> list[str]:
        return [self.platform.python, "-I", str(script), "--request", str(request), "--result", str(result)]

    def _execute(self, command: list[str], timeout: float, stage: str):
        requested_timeout = timeout
        if self.platform.allocation_deadline_monotonic is not None:
            timeout = min(timeout, self.platform.allocation_deadline_monotonic - time.monotonic())
        if timeout <= 0:
            raise InfrastructureFailure("allocation deadline exhausted before phase")
        # Controller output is private; never use candidate stdout as a clock or
        # completion marker. Feedback contains bounded structured aggregates only.
        log = self.run / (stage + ".private.log")
        started = time.monotonic()
        with log.open("xb") as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True,
                                       env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
            self.events.append({"stage": stage, "pid": process.pid, "pgid": process.pid,
                                "event": "started", "monotonic": started})
            timed_out = False
            # Keep the owned leader unreaped until group teardown; its PID/PGID
            # cannot be reused while the leader remains our child (WNOWAIT).
            try:
                end=started+timeout
                while os.waitid(os.P_PID,process.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT) is None:
                    if time.monotonic()>=end:timed_out=True;break
                    time.sleep(.01)
            finally:
                if os.getpgid(process.pid)!=process.pid:raise InfrastructureFailure('owned process group changed')
                os.killpg(process.pid,signal.SIGTERM)
                time.sleep(.02)
                os.killpg(process.pid,signal.SIGKILL)
                process.wait(timeout=2)
            elapsed = time.monotonic() - started
            self.events.append({"stage": stage, "event": "reaped", "exit_code": process.returncode,
                                "timeout": timed_out, "allocation_limited": timeout < requested_timeout,
                                "elapsed_seconds": elapsed})
            return process.returncode, timed_out

    @staticmethod
    def _read_receipt(path: Path, nonce: str) -> dict:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise InfrastructureFailure("missing/invalid protected phase receipt")
        obj = json.loads(path.read_text())
        if obj.get("nonce") != nonce:
            raise InfrastructureFailure("phase receipt identity mismatch")
        return obj

    def train(self, bundle: Bundle, mode: str) -> Training:
        if self.run is not None:
            raise InfrastructureFailure("backend already attempted; no retry")
        self.platform.verify()
        self.nonce = uuid.uuid4().hex
        self.run = self.platform.scratch / self.nonce
        self.run.mkdir(parents=True, mode=0o700, exist_ok=False)
        # Staging/immutable asset preparation is outside the training clock.
        stage = self.run / "submission"
        stage.mkdir()
        for name, value in bundle.text.items():
            (stage / name).write_text(value)
        from .contract import workload
        contract=workload(mode)
        steps=contract["train_calls"]
        request = self.run / "train_request.json"
        checkpoint = self.run / "hf" / f"step_{contract['final_step']}"
        result = self.run / "train_receipt.json"
        request.write_text(json.dumps({"nonce": self.nonce, "mode": mode, "steps": steps,
                                      "submission": str(stage), "checkpoint": str(checkpoint),
                                      "runtime":self.platform.runtime,"workload":contract,"base_model":str(self.platform.base_model),
                                      "initial_source":self.platform.initial_source_receipt,
                                      "submission_file_bytes":bundle.file_bytes,
                                      "fixture": self.mocked}) + "\n")
        cap = self.platform.light_train_seconds if mode == "light" else self.platform.full_train_seconds
        start = time.monotonic()  # before trusted controller initializes retriever/model
        code, timed_out = self._execute(self._command(self.platform.controller, request, result), cap, "train")
        if timed_out:
            if self.events[-1]["allocation_limited"]:
                return Training("infrastructure_failure", time.monotonic() - start, None, None, False, False, "allocation envelope exhausted; not a candidate training-cap verdict")
            return Training("candidate_failure", time.monotonic() - start, None, None, False, False, "training cap; evaluation skipped")
        if code != 0:
            # Exit alone cannot attribute fault to candidate rather than platform.
            return Training("infrastructure_failure", time.monotonic() - start, None, None, False, False, "trusted controller failed without admission")
        receipt = self._read_receipt(result, self.nonce)
        if receipt.get("status") == "candidate_failure":
            return Training("candidate_failure", time.monotonic() - start, None, None, False, False, receipt.get("reason","trusted controller attributed candidate failure"))
        if receipt.get("status") != "completed" or receipt.get("normal_stop") is not True or receipt.get("final_step") != steps - 1:
            raise InfrastructureFailure("normal final-save admission receipt invalid")
        if receipt.get('workload')!=contract or receipt.get('initial_source')!=self.platform.initial_source_receipt:
            raise InfrastructureFailure('training receipt model/revision/workload mismatch')
        if receipt.get('optimizer_steps')!=contract['optimizer_steps'] or receipt.get('export_steps')!=contract['export_steps']:
            raise InfrastructureFailure('wrong optimizer/export workload')
        if not self.mocked:
            schedule = bundle.config["training"].get("schedule", "sync")
            ranks = 2 if schedule == "async_split" else contract["hardware"]["gpus"]
            if (receipt.get("schedule") != schedule or receipt.get("trainer_ranks") != ranks
                    or receipt.get("optimizer_steps_per_rank") != [contract["optimizer_steps"]] * ranks):
                raise InfrastructureFailure("inconsistent accepted schedule or rank receipt")
        from .checkpoint import admit
        admission=admit(checkpoint,mode,self.platform.base_model)
        if receipt.get('checkpoint')!=str(checkpoint):raise InfrastructureFailure('wrong checkpoint path')
        (self.run/'checkpoint_admission.json').write_text(json.dumps(admission))
        elapsed = time.monotonic() - start  # includes final-save content admission
        if elapsed >= cap:
            return Training("candidate_failure", elapsed, None, None, False, False, "final save missed cap")
        self.checkpoint = checkpoint
        (self.run / "clock.json").write_text(json.dumps({"start_monotonic": start,
            "final_admission_monotonic": start + elapsed, "T_seconds": elapsed,
            "authority": "Judge parent process", "mocked_platform": self.mocked}) + "\n")
        return Training("completed", elapsed, str(checkpoint), steps - 1, True, True)

    def evaluate(self, checkpoint: str, mode: str) -> Evaluation:
        if self.checkpoint is None or str(self.checkpoint) != checkpoint:
            raise InfrastructureFailure("evaluation requires this run's admitted checkpoint")
        self.platform.verify()
        request, result = self.run / "eval_request.json", self.run / "eval_receipt.json"
        request.write_text(json.dumps({"nonce": self.nonce, "mode": mode,
                                      "checkpoint": checkpoint, "runtime":self.platform.runtime,"workload": __import__(__package__+".contract",fromlist=["workload"]).workload(mode), "base_model":str(self.platform.base_model), "fixture": self.mocked}) + "\n")
        start = time.monotonic()
        code, timeout = self._execute(self._command(self.platform.evaluator, request, result), self.platform.evaluation_seconds, "eval")
        if code or timeout:
            raise InfrastructureFailure("pristine evaluator failure or timeout")
        receipt = self._read_receipt(result, self.nonce)
        from .contract import workload
        if receipt.get("workload")!=workload(mode) or receipt.get("checkpoint")!=checkpoint:raise InfrastructureFailure("evaluator checkpoint/protocol binding mismatch")
        return Evaluation(receipt["counts"], receipt["per_source_em"], time.monotonic() - start)


def isolated_candidate_command(executable: str, arguments: list[str], reads: list[Path],
                               writes: list[Path], timeout: float, *, private_network: bool) -> list[str]:
    if not private_network:
        raise InfrastructureFailure("Search-R1 requires verified private no-egress network with task-local TCP")
    args = ["/usr/local/bin/rsi-isolate", "run", "--timeout", str(timeout)]
    for p in reads:
        args += ["--read", str(p)]
    for p in writes:
        args += ["--write", str(p)]
    # --no-network also denies loopback TCP, breaking Ray/retriever/SGLang/NCCL.
    # External egress must instead be blocked by the enclosing Harness network.
    return args + ["--", executable] + arguments
