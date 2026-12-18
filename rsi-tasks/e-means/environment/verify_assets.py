"""Build-only CPU check: official file identities and pinned paper fingerprints."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path('/opt/emeans')
PIN = 'b14b3d693161c7b1cbc5f2e398c8234b42b04c8b'
EXPECTED = {
    'base.1B.fbin': (38400000008, 1000000000,
        'b5dadde259a20589955807ab680169b13130ee15452fe5da17915fc2d483e798'),
    'query.public.10K.fbin': (3840008, 10000,
        '8438fc763f14e0f9741fda15b3e11215aef089ce17d1ad47d53b52a7c9fda5bb'),
}


def main():
    actual = subprocess.check_output(['git', '-C', str(ROOT/'faiss-b14b3d6'),
                                     'rev-parse', 'HEAD'], text=True).strip()
    if actual != PIN:
        raise RuntimeError('wrong official source commit')
    for line in (ROOT/'installed.lock').read_text().splitlines():
        name, version = line.split('==')
        if importlib.metadata.version(name).split('+')[0] != version:
            raise RuntimeError('locked dependency mismatch: '+name)
    data = ROOT/'data/deep1b'
    manifest = json.loads((data/'download_manifest.json').read_text())
    records = {Path(row['url']).name: row for row in manifest['assets']}
    for name, (length, rows, digest) in EXPECTED.items():
        path = data/name
        if path.stat().st_size != length or records[name]['sha256'] != digest:
            raise RuntimeError('official data identity mismatch: '+name)
        with path.open('rb') as stream:
            if '--verify-cached-bytes' in sys.argv:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise RuntimeError('cached DEEP bytes differ from official data: '+name)
                stream.seek(0)
            if struct.unpack('<II', stream.read(8)) != (rows, 96):
                raise RuntimeError('wrong original header: '+name)
    # The downloader computed full prefix/query digests while streaming. Do not
    # reread 38.4 GB just to duplicate that check. The pinned loader also checks
    # all evaluation rows and 1000 sampled training rows at each fixed scale.
    with tempfile.TemporaryDirectory(prefix='emeans-build-check-') as cache:
        os.environ['EMEANS_DATA'] = str(ROOT/'data')
        os.environ['EMEANS_CACHE'] = cache
        sys.path.insert(0, str(ROOT/'faiss-b14b3d6/benchs/e_means'))
        import paper_data
        for dataset in ('deep1b-10M', 'deep1b-100M'):
            train, test = paper_data.load(dataset)
            print(json.dumps({'dataset': dataset, 'train_shape': train.shape,
                              'test_shape': test.shape, 'fingerprints': 'PASS'}))


if __name__ == '__main__':
    main()
