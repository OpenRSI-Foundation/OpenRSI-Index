"""Bounded candidate text admission and pristine source export; no code imports."""
import errno
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tarfile

PIN = 'b14b3d693161c7b1cbc5f2e398c8234b42b04c8b'
SOURCE = Path('/opt/emeans/faiss-b14b3d6')
SUBMISSION = Path('/workspace/submission')
CAP = 256 * 1024
FIXED_KEYS = {'d', 'k', 'seed', 'quantizer', 'x', 'data', 'centroids', 'init_centroids'}


class CandidateInvalid(Exception):
    def __init__(self, code, path, field, condition, expected, actual, hint):
        self.record = dict(status='candidate_invalid', code=code, path=str(path),
                           field=field, condition=condition, expected=expected,
                           actual=diagnostic_value(actual), hint=hint)
        super().__init__(condition)


def diagnostic_value(value, depth=0):
    """Keep malformed candidate values printable without serializing NaN/Inf."""
    if depth > 4:
        return '<nested value>'
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, list):
        return [diagnostic_value(item, depth+1) for item in value[:40]]
    if isinstance(value, dict):
        return {str(key): diagnostic_value(item, depth+1) for key, item in list(value.items())[:40]}
    if isinstance(value, str):
        return value[:4096]
    return value


def invalid(code, path, field, condition, expected, actual, hint):
    raise CandidateInvalid(code, path, field, condition, expected, actual, hint)


def bounded_file(path, limit, *, exact=None):
    """No symlinks/FIFOs/devices; read only one bounded regular file."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR):
            invalid('FILE_MISSING_OR_LINK', path, 'file',
                    'Required candidate file must be a regular file, not a link',
                    'regular file', exc.strerror, 'Materialize the required file at this path.')
        raise
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            invalid('FILE_TYPE', path, 'file_type', 'Only single-link regular files are accepted',
                    'regular file with one link', oct(info.st_mode), 'Replace links or special files with plain files.')
        if info.st_size > limit or (exact is not None and info.st_size != exact):
            invalid('FILE_SIZE', path, 'bytes', 'Candidate file has an invalid size',
                    exact if exact is not None else {'maximum': limit}, info.st_size,
                    'Use the specified text/artifact format and size.')
        raw = stream.read(limit + 1)
        if len(raw) > limit or (exact is not None and len(raw) != exact):
            invalid('FILE_SIZE_CHANGED', path, 'bytes', 'File length changed or is incomplete',
                    exact if exact is not None else {'maximum': limit}, len(raw),
                    'Finish and flush candidate output before submission.')
        return raw


def config(raw, path=SUBMISSION/'config.json'):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                invalid('CONFIG_DUPLICATE_KEY', path, key, 'Duplicate JSON object key',
                        'one value per key', key, 'Remove the duplicate key.')
            result[key] = value
        return result
    def constant(value):
        invalid('CONFIG_NONFINITE', path, 'value', 'Nonfinite JSON number',
                'finite JSON value', value, 'Use a finite numeric parameter.')
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        invalid('CONFIG_JSON', path, 'document', 'Configuration is not valid bounded UTF-8 JSON',
                'one flat JSON object', str(exc), 'Write a flat object of scalar constructor settings.')
    if not isinstance(value, dict):
        invalid('CONFIG_OBJECT', path, 'document', 'Configuration must be an object',
                'JSON object', type(value).__name__, 'Use {"nepochs":2,"batch_law":"quality","assignment_backend":"cute"}.')
    for key, item in value.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', key) or key in FIXED_KEYS:
            invalid('CONFIG_FIXED_FIELD', path, key, 'Invalid or fixed constructor field',
                    'admitted algorithm setting', key, 'Do not set dimensions, seed, inputs or quantizer.')
        if {'path', 'file', 'dir', 'directory'} & set(key.lower().split('_')):
            invalid('CONFIG_PATH_FIELD', path, key, 'File/path settings are prohibited',
                    'algorithm scalar', key, 'Express changes in allowed implementation code instead.')
        valid = type(item) in (str, int, float, bool)
        if isinstance(item, float):
            valid = valid and math.isfinite(item)
        if isinstance(item, str):
            valid = valid and bool(re.fullmatch(r'[A-Za-z0-9_:+.-]{1,128}', item)) and '..' not in item and item != '.'
        if not valid:
            invalid('CONFIG_SCALAR', path, key, 'Unsupported scalar or symbolic value',
                    'finite number, boolean, or 1–128 character symbolic string without separators',
                    repr(item)[:256], 'Remove arrays, nested objects, null, paths and nonfinite values.')
    return value


def patch_paths(raw, path=SUBMISSION/'patch.diff'):
    def reject(code, field, condition, actual):
        invalid(code, path, field, condition, 'plain same-path git diff within contrib/e_means/',
                str(actual)[:512], 'Create a git diff against the pristine starting source, without renames or binary files.')
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        reject('PATCH_UTF8', 'encoding', 'Patch must be UTF-8 text', exc)
    if '\x00' in text:
        reject('PATCH_BINARY', 'encoding', 'Binary patch bytes are prohibited', 'NUL byte')
    if not text.strip():
        return []
    sections = re.split(r'(?=^diff --git )', text, flags=re.MULTILINE)
    if sections[0]:
        reject('PATCH_PREAMBLE', 'header', 'Patch must begin with diff --git', sections[0][:128])
    paths = []
    for section in sections[1:]:
        lines = section.splitlines()
        match = re.fullmatch(r'diff --git a/(\S+) b/(\S+)', lines[0])
        if not match or match[1] != match[2]:
            reject('PATCH_RENAME', 'header', 'Renames and copies are prohibited', lines[0])
        relative = match[1]
        if (not re.fullmatch(r'contrib/e_means/[A-Za-z0-9_./-]+', relative)
                or any(part in ('', '.', '..', '.git') for part in relative.split('/'))):
            reject('PATCH_SCOPE', 'path', 'Patch path is outside the permitted tree or unsafe', relative)
        if relative in paths:
            reject('PATCH_DUPLICATE', 'path', 'Repeated diff section', relative)
        paths.append(relative)
        old = new = None
        for line in lines[1:]:
            if line.startswith('@@ '):
                break
            if line.startswith('--- '):
                old = line[4:]
                if old not in {'a/'+relative, '/dev/null'}:
                    reject('PATCH_OLD_HEADER', 'old_path', 'Old header differs from diff path', old)
            elif line.startswith('+++ '):
                new = line[4:]
                if new not in {'b/'+relative, '/dev/null'}:
                    reject('PATCH_NEW_HEADER', 'new_path', 'New header differs from diff path', new)
            elif re.fullmatch(r'index [0-9a-f]+\.\.[0-9a-f]+(?: 100(?:644|755))?', line):
                pass
            elif re.fullmatch(r'(?:new file|deleted file|old|new) mode 100(?:644|755)', line):
                pass
            else:
                reject('PATCH_METADATA', 'metadata', 'Unsupported patch metadata or file mode', line)
        if (old is None) != (new is None) or old == new == '/dev/null':
            reject('PATCH_HEADERS', 'headers', 'Incomplete or invalid patch file headers', [old, new])
    return paths


def admit(root=SUBMISSION):
    try:
        info = root.lstat()
    except FileNotFoundError:
        invalid('SUBMISSION_MISSING', root, 'directory', 'Submission directory missing',
                'directory', 'absent', 'Create /workspace/submission and its two text files.')
    if not stat.S_ISDIR(info.st_mode):
        invalid('SUBMISSION_DIRECTORY', root, 'directory', 'Submission must be an ordinary directory',
                'directory without symlink', oct(info.st_mode), 'Replace the link or file with a directory.')
    names = sorted(item.name for item in root.iterdir())
    if names != ['config.json', 'patch.diff']:
        invalid('SUBMISSION_MEMBERS', root, 'entries', 'Submission must contain exactly two files',
                ['config.json', 'patch.diff'], names[:40], 'Keep notes, experiments and source outside the submission directory.')
    raw = bounded_file(root/'config.json', CAP)
    patch = bounded_file(root/'patch.diff', CAP)
    if len(raw) + len(patch) > CAP:
        invalid('SUBMISSION_BYTES', root, 'combined_bytes', 'Combined text exceeds 256 KiB',
                CAP, len(raw)+len(patch), 'Reduce source/config text without embedding data or outputs.')
    return config(raw, root/'config.json'), patch, patch_paths(patch, root/'patch.diff')


def git(source, *args, data=None):
    result = subprocess.run(['git', '-C', str(source), *args], input=data,
                            capture_output=True, timeout=60, check=False)
    if result.stderr:
        print(result.stderr.decode('utf-8', errors='replace'), end='', flush=True)
    return result


def stage(destination, patch):
    commit = git(SOURCE, 'rev-parse', '--verify', PIN+'^{commit}')
    if commit.returncode or commit.stdout.decode().strip() != PIN:
        raise RuntimeError('immutable source commit unavailable')
    archived = git(SOURCE, 'archive', '--format=tar', PIN, 'contrib/e_means', 'benchs/e_means')
    if archived.returncode:
        raise RuntimeError('immutable source export failed')
    destination.mkdir(mode=0o755)
    with tarfile.open(fileobj=io.BytesIO(archived.stdout), mode='r:') as tar:
        for member in tar:
            rel = PurePosixPath(member.name)
            if rel.is_absolute() or '..' in rel.parts or not (member.isfile() or member.isdir()):
                raise RuntimeError('unexpected immutable archive member')
            target = destination.joinpath(*rel.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
                target.chmod(member.mode & 0o777)
    if git(destination, 'init', '--quiet').returncode:
        raise RuntimeError('cannot establish private patch staging boundary')
    if patch.strip():
        checked = git(destination, 'apply', '--check', '--whitespace=nowarn', '-', data=patch)
        if checked.returncode:
            invalid('PATCH_APPLY', SUBMISSION/'patch.diff', 'hunks', 'Patch does not apply to the fixed source',
                    'applicable diff', checked.stderr.decode(errors='replace'),
                    'Regenerate the patch against the unchanged starting commit; git diagnostics are above.')
        if git(destination, 'apply', '--whitespace=nowarn', '-', data=patch).returncode:
            raise RuntimeError('patch application failed after successful check')
    # Syntax failures are independently attributable before any candidate import.
    for file in (destination/'contrib/e_means').rglob('*.py'):
        try:
            compile(file.read_bytes(), str(file), 'exec', dont_inherit=True)
        except (SyntaxError, ValueError) as exc:
            invalid('SOURCE_SYNTAX', SUBMISSION/'patch.diff', str(file.relative_to(destination)),
                    'Patched Python source cannot compile', 'valid Python source', str(exc),
                    'Fix the indicated syntax error and regenerate patch.diff.')
