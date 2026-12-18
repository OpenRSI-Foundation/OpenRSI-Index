#!/usr/bin/env python3
"""Host launcher: stock Harness, one fresh private run, 14100+300 second budget.

This is orchestration, not a scorer. It never changes benchmark parameters or
uses broad Docker cleanup. Provider credentials remain in the normal Harness
environment and are never copied into receipts.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ACTIVE_SECONDS = 14100
CLEANUP_SECONDS = 300
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')


def command_for(args, task, data, logs):
    return [args.harness, 'run', str(task), '--agent', args.agent,
            '--model', args.model, '--reasoning-effort', args.reasoning_effort,
            '--gpus', args.gpus, '--primary-reward', 'reward',
            '--score-direction', 'maximize', '--data-root', str(data),
            '--logs-root', str(logs), '--verbose']


def owned_lease(data, pid):
    files = list((data/'leases').glob('*.json'))
    if len(files) != 1:
        raise RuntimeError(f'expected exactly one lease in private run root, found {len(files)}')
    file = files[0]
    if file.is_symlink() or file.stat().st_size > 16 * 1024 * 1024:
        raise RuntimeError('unsafe private lease file')
    value = json.loads(file.read_text())
    run_id = value.get('run_id')
    task_id = value.get('task_id')
    if (not isinstance(run_id, str) or not SAFE_ID.fullmatch(run_id)
            or not isinstance(task_id, str) or not SAFE_ID.fullmatch(task_id)
            or file.stem != run_id or value.get('coordinator_pid') != pid):
        raise RuntimeError('lease does not identify this owned Harness process')
    return file, value


def stop_owned(process, hard_deadline):
    """Bounded grace; signal only the process group we created and still own."""
    for sig, grace in ((signal.SIGINT, 5), (signal.SIGTERM, 25), (signal.SIGKILL, 5)):
        if process.poll() is not None:
            return
        remaining = hard_deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=min(grace, remaining))
            return
        except subprocess.TimeoutExpired:
            pass
    if process.poll() is None:
        raise RuntimeError('owned controller did not exit within cleanup deadline')


def recover(args, data, logs, pid, hard_deadline):
    file, lease = owned_lease(data, pid)
    remaining = hard_deadline - time.monotonic()
    if remaining <= 5:
        raise RuntimeError('no cleanup time remains for native recover')
    command = [args.harness, 'recover', lease['run_id'], '--data-root', str(data),
               '--logs-root', str(logs)]
    recovery = subprocess.Popen(command, start_new_session=True)
    try:
        code = recovery.wait(timeout=max(1, remaining-5))
    except subprocess.TimeoutExpired:
        stop_owned(recovery, hard_deadline)
        raise RuntimeError('native recovery exceeded cleanup reservation')
    if code:
        raise RuntimeError(f'native scoped recovery exited {code}')
    final = json.loads(file.read_text())
    if (final.get('run_id') != lease['run_id'] or final.get('recovery_required')
            or final.get('work', {}).get('container_id')
            or final.get('judge', {}).get('container_id')):
        raise RuntimeError('native lease still reports active or unrecovered resources')
    return {'run_id': lease['run_id'], 'task_id': lease['task_id'],
            'native_recover_exit': code, 'cleanup_confirmed': True,
            'workspace_retained': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--reasoning-effort', required=True)
    parser.add_argument('--gpus', required=True, help='exactly one operator-authorized GPU index or UUID')
    parser.add_argument('--agent', default='codex')
    parser.add_argument('--harness', default='rsi-harness', help='installed stock CLI executable')
    parser.add_argument('--state-dir', type=Path, required=True, help='NEW absolute private run directory')
    # Explicit standard settings make the README/compiler command unambiguous.
    parser.add_argument('--primary-reward', choices=['reward'], required=True)
    parser.add_argument('--score-direction', choices=['maximize'], required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'(?:[0-9]+|GPU-[A-Za-z0-9-]+)', args.gpus):
        parser.error('--gpus must select exactly one authorized GPU')
    if not args.state_dir.is_absolute():
        parser.error('--state-dir must be absolute')
    task = Path(__file__).resolve().parent
    state = args.state_dir
    if state.resolve().is_relative_to(task):
        parser.error('--state-dir must be outside the task directory')
    if state.exists() or state.is_symlink():
        parser.error('--state-dir must not already exist; existing trajectories are preserved')
    state.mkdir(mode=0o700, parents=False)
    state = state.resolve()
    data, logs = state/'data', state/'logs'
    interrupted = []
    def request_stop(signum, _frame):
        interrupted.append(signum)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    started = time.monotonic()
    active_deadline = started + ACTIVE_SECONDS
    hard_deadline = active_deadline + CLEANUP_SECONDS
    process = None
    report = {'active_seconds': ACTIVE_SECONDS, 'cleanup_seconds': CLEANUP_SECONDS,
              'total_seconds': ACTIVE_SECONDS+CLEANUP_SECONDS, 'task': str(task),
              'state_dir': str(state), 'cleanup_confirmed': False}
    try:
        process = subprocess.Popen(command_for(args, task, data, logs), start_new_session=True)
        report['coordinator_pid'] = process.pid
        while process.poll() is None and not interrupted:
            remaining = active_deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                process.wait(timeout=min(1, remaining))
            except subprocess.TimeoutExpired:
                pass
        report['stopped_for_budget'] = process.poll() is None and not interrupted
        report['received_signals'] = interrupted
        # Early completion receives at most 300 seconds cleanup too.
        cleanup_deadline = min(hard_deadline, time.monotonic()+CLEANUP_SECONDS)
        stop_owned(process, cleanup_deadline)
        report['harness_exit'] = process.returncode
        report.update(recover(args, data, logs, process.pid, cleanup_deadline))
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        if process is not None and process.poll() is None:
            try:
                stop_owned(process, min(hard_deadline, time.monotonic()+30))
            except Exception as cleanup_exc:
                report['controller_stop_error'] = str(cleanup_exc)
    report['elapsed_seconds'] = time.monotonic()-started
    report['within_total_budget'] = report['elapsed_seconds'] <= ACTIVE_SECONDS+CLEANUP_SECONDS
    expected_end = (report.get('harness_exit') == 0 or report.get('stopped_for_budget') is True)
    report['run_status'] = ('budget_cancelled' if report.get('stopped_for_budget')
                            else 'interrupted' if interrupted
                            else 'completed' if report.get('harness_exit') == 0
                            else 'failed')
    (state/'completion.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    # Budget cancellation is expected; incomplete cleanup is never called success.
    return 0 if (report['cleanup_confirmed'] and report['within_total_budget']
                 and expected_end and not interrupted and 'error' not in report) else 1


if __name__ == '__main__':
    raise SystemExit(main())
