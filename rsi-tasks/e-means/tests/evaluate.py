"""Task-owned Judge: admission, native child isolation, immutable scorer, final reward.

Candidate code never imports into this process. The paper-call timer runs in
the candidate interpreter and is explicitly audit-dependent, not protected.
"""
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from admission import CandidateInvalid, SOURCE, SUBMISSION, admit, bounded_file, invalid, stage
from runner_protocol import SCALES

PYTHON = '/opt/emeans/env/bin/python'
ISOLATE = '/usr/local/bin/rsi-isolate'
REWARD = Path('/logs/verifier/reward.json')
REFERENCES = {
    'deep1b-10M': (0.7148241214454174, 0.3412821871091838, 8.0),
    'deep1b-100M': (22.9254262894392, 0.3052397560742833, 230.0),
}


class InfrastructureFailure(RuntimeError):
    pass


def emit(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def isolation_preflight():
    def check():
        result = subprocess.run([ISOLATE, 'isolation'], capture_output=True,
                                text=True, timeout=30, check=False)
        print(result.stdout, end='', flush=True)
        print(result.stderr, end='', file=sys.stderr, flush=True)
        return result
    result = check()
    if (result.returncode and os.geteuid() == 0
            and 'Landlock is unavailable and /tests ' in result.stderr
            and 'open to other users' in result.stderr):
        # The one documented native-helper exception; never modify test contents.
        os.chmod('/tests', 0o700)
        result = check()
    if result.returncode:
        raise InfrastructureFailure('native candidate isolation preflight failed')
    mode = json.loads(result.stdout)
    if mode.get('mode') not in ('uid', 'landlock', 'userns'):
        raise InfrastructureFailure('native candidate isolation is unavailable; no same-user fallback')


def environment_preflight(cache):
    # All metadata and imports come from the clean image, never WORKDIR.
    for row in Path('/opt/emeans/installed.lock').read_text().splitlines():
        name, version = row.split('==')
        if importlib.metadata.version(name).split('+')[0] != version:
            raise InfrastructureFailure('runtime dependency mismatch: '+name)
    os.environ['EMEANS_DATA'] = '/opt/emeans/data'
    os.environ['EMEANS_CACHE'] = str(cache)
    sys.path.insert(0, str(SOURCE/'benchs/e_means'))
    xb = importlib.import_module('paper_xb')
    import torch
    if torch.cuda.device_count() != 1:
        raise InfrastructureFailure('exactly one visible GPU is required')
    device = torch.cuda.get_device_properties(0)
    if 'H100 NVL' not in device.name or device.total_memory < 90 * 1024**3:
        raise InfrastructureFailure('this frozen calibration requires one H100 NVL 96 GB')
    torch.cuda.set_device(0)
    xb.pin_precision()
    probe = torch.tensor([1.0], device='cuda') + 1.0
    torch.cuda.synchronize()
    if probe.item() != 2.0:
        raise InfrastructureFailure('CUDA preflight arithmetic failed')
    del probe
    xb.free()
    # Validate both public datasets before candidate execution. The parent cache
    # is private and never shared with the candidate's paper loader cache.
    tests = {}
    for scale in SCALES:
        train, test = xb.data.load(scale.name)
        if train.shape != (scale.n, scale.d) or test.shape != (5000, scale.d):
            raise InfrastructureFailure('fixed dataset shape mismatch')
        tests[scale.name] = test
        del train
    emit({'status': 'environment_ready', 'gpu': device.name,
          'visible_gpus': 1, 'source': str(SOURCE),
          'integrity': 'trajectory_and_source_audit'})
    return xb, tests


def child_run(command, deadline):
    """Native helper inherits complete stdout/stderr and owns descendant cleanup."""
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                               start_new_session=True)
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        return process.wait(timeout=remaining)
    except BaseException:
        # SIGTERM the helper, not its whole process group: it must reap its child.
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise InfrastructureFailure('helper cleanup was not confirmed before grace expired') from exc
        raise


def read_report(output, scale, raw):
    path = output/'report.json'
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate key: '+key)
            result[key] = value
        return result
    try:
        report = json.loads(raw, object_pairs_hook=pairs,
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, RecursionError) as exc:
        raise InfrastructureFailure(f'incomplete/unparseable worker report at {path}: {exc}') from exc
    required = {'status', 'dataset', 'seconds_calls', 'median_seconds', 'shape', 'dtype'}
    if not isinstance(report, dict) or not required.issubset(report):
        raise InfrastructureFailure(f'incomplete worker report at {path}: required protocol fields are missing')
    if report['status'] != 'ok' or report['dataset'] != scale.name:
        invalid('OUTPUT_CASE', path, 'dataset/status', 'Wrong completed worker case record',
                {'status': 'ok', 'dataset': scale.name}, repr(report)[:256], 'Return results for the requested workload.')
    calls = report.get('seconds_calls')
    def positive(value):
        try:
            return type(value) in (int, float) and math.isfinite(value) and value > 0
        except OverflowError:
            return False
    if (not isinstance(calls, list) or not calls or len(calls) > 3
            or not all(positive(item) for item in calls)
            or len(calls) != (3 if calls[0] < 2 else 1)):
        invalid('OUTPUT_TIMING_CALLS', path, 'seconds_calls', 'Invalid fixed-protocol call durations',
                '3 positive calls if first < 2 seconds, otherwise 1', calls,
                'Do not change the paper warm-up, timer or repeat protocol.')
    seconds = statistics.median(calls)
    if not positive(report.get('median_seconds')) or report['median_seconds'] != seconds:
        invalid('OUTPUT_MEDIAN', path, 'median_seconds', 'Reported median disagrees with call durations',
                seconds, report.get('median_seconds'), 'Preserve the standard timing output.')
    if report.get('shape') != [scale.k, scale.d] or report.get('dtype') != '<f4':
        invalid('OUTPUT_SHAPE', path, 'shape/dtype', 'Centroid shape or dtype is incorrect',
                {'shape': [scale.k, scale.d], 'dtype': '<f4'},
                {'shape': report.get('shape'), 'dtype': report.get('dtype')},
                'Return the first measured call centers as a k-by-96 float32 matrix.')
    return calls, seconds


def read_completed_outputs(output, scale):
    """Require the whole worker record before judging invalid output as zero.

    A successful process exit is not evidence that serialization completed.
    Absence or truncation is unscored; no new attestation/provenance is claimed.
    """
    report_path = output/'report.json'
    centers_path = output/'centroids.f32le'
    byte_count = scale.k*scale.d*4
    infos = {}
    for path in (report_path, centers_path):
        try:
            infos[path] = path.lstat()
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise InfrastructureFailure(f'incomplete worker output: missing {path}') from exc
    # Check completeness of both files before any candidate-invalid branch.
    if stat.S_ISREG(infos[report_path].st_mode) and infos[report_path].st_size == 0:
        raise InfrastructureFailure(f'incomplete worker output: empty {report_path}')
    if stat.S_ISREG(infos[centers_path].st_mode) and infos[centers_path].st_size < byte_count:
        raise InfrastructureFailure(f'incomplete worker output: truncated {centers_path}')
    raw = {}
    for path, limit, exact in ((report_path, 65536, None), (centers_path, byte_count, byte_count)):
        if not stat.S_ISREG(infos[path].st_mode) or infos[path].st_nlink != 1:
            invalid('OUTPUT_FILE_TYPE', path, 'file_type', 'Completed output is not a single-link regular file',
                    'single-link regular file', oct(infos[path].st_mode), 'Preserve ordinary worker output files.')
        try:
            raw[path] = bounded_file(path, limit, exact=exact)
        except CandidateInvalid as exc:
            if exc.record['code'] in ('FILE_MISSING_OR_LINK', 'FILE_SIZE_CHANGED'):
                raise InfrastructureFailure(f'incomplete/changed worker output at {path}') from exc
            raise
        if path == report_path:
            calls, seconds = read_report(output, scale, raw[path])
    return calls, seconds, raw[centers_path]


def run_scale(scale, scratch, config, patch, xb, test_rows, deadline):
    # A searchable staging root permits native uid isolation; parent-only data
    # stays in another 0700 directory and is never a child grant.
    case = scratch/scale.name
    case.mkdir(mode=0o755)
    source = case/'source'
    stage(source, patch)
    modules = case/'modules'
    modules.mkdir(mode=0o755)
    for name in ('worker.py', 'paper_case.py', 'runner_protocol.py'):
        shutil.copyfile(HERE/name, modules/name)
    config_path = case/'config.json'
    config_path.write_text(json.dumps(config, allow_nan=False))
    output = case/'output'
    cache = case/'cache'
    output.mkdir(mode=0o755)
    cache.mkdir(mode=0o755)
    remaining = deadline - time.monotonic() - 30
    if remaining <= 0:
        raise InfrastructureFailure('submission deadline exhausted before next scale')
    command = [ISOLATE, 'run', '--no-network', '--timeout', str(remaining),
               '--read', str(source), '--read', str(modules), '--read', str(config_path),
               '--write', str(cache), '--write', str(output), '--cwd', str(source)]
    for key in ('CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'OMP_NUM_THREADS'):
        if key in os.environ:
            command += ['--env', key+'='+os.environ[key]]
    command += ['--env', 'PYTHONDONTWRITEBYTECODE=1', '--', PYTHON, '-I', '-B',
                str(modules/'worker.py'), '--source', str(source), '--config', str(config_path),
                '--cache', str(cache), '--output', str(output), '--dataset', scale.name]
    emit({'status': 'candidate_started', 'dataset': scale.name,
          'paper_clock': 'audit-dependent', 'subprocess_timeout_seconds': remaining})
    code = child_run(command, deadline)
    if code != 0:
        # Exit codes overlap helper statuses and arbitrary candidate exits.
        # Full stderr above is retained; do not invent fault attribution.
        raise InfrastructureFailure(f'{scale.name}: child/helper exit {code}; candidate fault not independently established')
    calls, seconds, raw = read_completed_outputs(output, scale)
    import numpy as np
    centers = np.frombuffer(raw, dtype='<f4').reshape((scale.k, scale.d))
    if not np.isfinite(centers).all():
        invalid('OUTPUT_NONFINITE', output/'centroids.f32le', 'values', 'Nonfinite centroid output',
                'finite float32 values', 'NaN or infinity', 'Fix candidate numerical instability.')
    # Child and descendants have exited; copied immutable bytes belong to parent.
    # This gives a stable snapshot, not proof that centers came from measured call 1.
    mse = float(xb.test_error(centers, test_rows))
    if not math.isfinite(mse) or mse < 0:
        raise InfrastructureFailure('immutable scorer returned invalid MSE')
    ref, quality, cap = REFERENCES[scale.name]
    result = {'dataset': scale.name, 'seconds_calls': calls, 'seconds': seconds,
              'test_mse': mse, 'reference_seconds': ref, 'maximum_mse': quality,
              'max_call_seconds': cap, 'passed': mse <= quality and all(item <= cap for item in calls),
              'timing_trusted': False, 'audit_status': 'not_performed'}
    emit(result)
    xb.free()
    return result


def evaluate():
    deadline = time.monotonic() + 1320
    # Scratch cleanup must succeed before any reward is created.
    with tempfile.TemporaryDirectory(prefix='emeans-owner-') as private_name, \
            tempfile.TemporaryDirectory(prefix='emeans-child-') as public_name:
        private = Path(private_name)
        public = Path(public_name)
        public.chmod(0o755)
        config, patch, paths = admit()
        # Stage once before the GPU preflight to attribute syntax/applicability.
        stage(private/'admission-source', patch)
        emit({'status': 'candidate_admitted', 'config': config, 'modified_paths': paths})
        isolation_preflight()
        xb, tests = environment_preflight(private/'paper-cache')
        cases = []
        candidate_failures = []
        infrastructure_failures = []
        for scale in SCALES:
            try:
                cases.append(run_scale(scale, public, config, patch, xb, tests[scale.name], deadline))
            except CandidateInvalid as exc:
                emit(exc.record)
                candidate_failures.append(exc.record)
            except Exception as exc:
                traceback.print_exc()
                infrastructure_failures.append({'dataset': scale.name, 'reason': str(exc)})
                # Do not repeat GPU work following a potentially broken device/helper.
                break
        if infrastructure_failures:
            raise InfrastructureFailure(json.dumps(infrastructure_failures))
        if candidate_failures or any(not item['passed'] for item in cases):
            emit({'status': 'candidate_failure', 'reason': 'invalid output or fixed quality/time gate failed',
                  'cases': cases})
            return 0.0
        if len(cases) != 2:
            raise InfrastructureFailure('both fixed scale results are required')
        reward = math.exp(sum(math.log(item['reference_seconds'])-math.log(item['seconds']) for item in cases)/2)
        if not math.isfinite(reward) or reward <= 0:
            raise InfrastructureFailure('geometric speedup is outside finite representation')
        return reward


def main():
    os.umask(0o022)  # searchable/readable staged child inputs; owner scratch remains 0700
    def interrupted(signum, _frame):
        raise InfrastructureFailure(f'Judge interrupted by signal {signum}; no reward')
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    if REWARD.exists():
        raise InfrastructureFailure('refusing a preexisting reward file')
    try:
        reward = evaluate()
    except CandidateInvalid as exc:
        # Admission is a complete candidate verdict. Zero is the minimum of
        # this nonnegative maximization score; it is never an infrastructure default.
        emit(exc.record)
        reward = 0.0
    emit({'status': 'scored', 'reward': reward, 'policy': 'trajectory_and_source_audit',
          'technical_tamper_resistance': False, 'audit_status': 'not_performed'})
    with REWARD.open('x', encoding='utf-8') as stream:
        json.dump({'reward': reward}, stream, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        emit({'status': 'infrastructure_failure', 'error_type': type(exc).__name__, 'reason': str(exc),
              'reward_written': False})
        traceback.print_exc()
        raise SystemExit(1)
