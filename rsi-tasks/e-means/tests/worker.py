"""Isolated candidate interpreter. Its clock/output/state claims need audit."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

# -I deliberately omits sibling imports; only the parent-staged module root is added.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_protocol import scale_for, timed_call
from paper_case import PaperCase


def main():
    parser = argparse.ArgumentParser()
    for name in ('source', 'config', 'cache', 'output', 'dataset'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    output = Path(args.output)
    scale = scale_for(args.dataset)
    config = json.loads(Path(args.config).read_text())  # parent-admitted immutable copy
    case = None
    try:
        case = PaperCase(scale, Path(args.source), Path('/opt/emeans/data'),
                         Path(args.cache), config)
        centers, seconds, calls = timed_call(case.call, sync=case.sync,
            free=case.free, capture=case.capture, clock=time.perf_counter)
        raw = centers.astype('<f4', copy=False).tobytes(order='C')
        with (output/'centroids.f32le').open('xb') as stream:
            stream.write(raw)
        report = {'status': 'ok', 'dataset': scale.name,
                  'seconds_calls': calls, 'median_seconds': seconds,
                  'shape': list(centers.shape), 'dtype': '<f4',
                  'technical_tamper_resistance': False}
        (output/'report.json').write_text(json.dumps(report, allow_nan=False))
    except Exception:
        # Full tracebacks remain visible; a crash alone is not candidate fault.
        traceback.print_exc()
        raise
    finally:
        if case is not None:
            case.close()


if __name__ == '__main__':
    main()
