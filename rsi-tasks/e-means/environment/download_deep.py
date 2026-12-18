"""Only two official DEEP objects, strict bounded Range, durable resumable prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import urllib.request

BASE = 'https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/'
ASSETS = [('base.1B.fbin', 38_400_000_008, 384_000_000_008, 1_000_000_000),
          ('query.public.10K.fbin', 3_840_008, 3_840_008, 10_000)]
CHUNK = 64 * 1024 * 1024


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def fetch(url, start, end, total, opener=urllib.request.urlopen):
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}',
                                              'Accept-Encoding': 'identity'})
    with opener(req, timeout=90) as response:
        expected = f'bytes {start}-{end}/{total}'
        if response.status != 206 or response.headers.get('Content-Range') != expected:
            raise ValueError(f'Range rejected before body read: {response.status}, {response.headers.get("Content-Range")}, expected {expected}')
        length = end - start + 1
        if response.headers.get('Content-Length') != str(length):
            raise ValueError('Wrong Content-Length')
        if response.headers.get('Content-Encoding', 'identity') != 'identity':
            raise ValueError('Encoded response rejected')
        data = response.read(length + 1)
        if len(data) != length:
            raise ValueError(f'Wrong body length: {len(data)} != {length}')
        return data


def download(root, name, length, total, rows, *, chunk=CHUNK, getter=fetch):
    root.mkdir(parents=True, exist_ok=True)
    final = root / name
    part = root / (name + '.partial')
    journal = root / (name + '.ranges.json')
    identity = dict(url=BASE + name, downloaded_length=length, source_length=total,
                    original_header_rows=rows, dimension=96)
    if journal.exists():
        state = json.loads(journal.read_text())
        if any(state.get(k) != v for k, v in identity.items()):
            raise ValueError('Resume identity mismatch')
    else:
        if part.exists() or final.exists():
            raise FileExistsError('Unowned data file: refusing overwrite')
        state = dict(identity, chunks=[], status='partial')
        save(journal, state)
    path = final if final.exists() else part
    if not path.exists():
        path.touch(exist_ok=False)
    digest = hashlib.sha256()
    offset = 0
    with path.open('rb') as f:
        for record in state['chunks']:
            data = f.read(record['length'])
            if record['start'] != offset or hashlib.sha256(data).hexdigest() != record['sha256'] or len(data) != record['length']:
                raise ValueError('Resume chunk corrupted')
            digest.update(data); offset += len(data)
    if final.exists():
        if offset != length or final.stat().st_size != length or state.get('sha256') != digest.hexdigest():
            raise ValueError('Completed asset mismatch')
        return state
    if part.stat().st_size < offset:
        raise ValueError('Partial file shorter than journal')
    start_time, initial = time.monotonic(), offset
    with part.open('r+b') as f:
        f.truncate(offset); f.seek(offset)  # only uncommitted tail of our owned partial
        while offset < length:
            end = min(offset + chunk, length) - 1
            data = getter(identity['url'], offset, end, total)
            if offset == 0 and struct.unpack('<II', data[:8]) != (rows, 96):
                raise ValueError('Original fbin header mismatch')
            f.write(data); f.flush(); os.fsync(f.fileno())
            state['chunks'].append(dict(start=offset, length=len(data), sha256=hashlib.sha256(data).hexdigest()))
            digest.update(data); offset += len(data)
            save(journal, state)
            if len(state['chunks']) % 16 == 0 or offset == length:
                rate = (offset - initial) / max(time.monotonic() - start_time, .001)
                print(json.dumps(dict(file=name, bytes=offset, total=length,
                                      MBps=round(rate / 1e6, 2), eta_seconds=round((length-offset)/max(rate, 1)))), flush=True)
    state.update(status='complete', sha256=digest.hexdigest())
    save(journal, state)
    part.replace(final)
    return state


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('root', type=Path)
    args = parser.parse_args()
    records = [download(args.root, *asset) for asset in ASSETS]
    save(args.root / 'download_manifest.json', dict(assets=records, license='CC-BY-4.0',
         attribution='Yandex Research; Artem Babenko and Victor Lempitsky, CVPR 2016; Yandex Research release 2021-04-26',
         license_url='https://creativecommons.org/licenses/by/4.0/',
         release_url='https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search',
         note='base hash covers only original-header 100M prefix, not full 1B object'))

if __name__ == '__main__':
    main()
