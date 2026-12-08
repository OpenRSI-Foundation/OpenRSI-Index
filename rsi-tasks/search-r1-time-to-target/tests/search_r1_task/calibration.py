"""Trusted operator reference. Candidate submission never selects this file."""
import json,math
from pathlib import Path
from .contract import workload

REFERENCE_SECONDS = 100 * 60

def validate_reference(ref, *, allow_synthetic=False):
 if type(ref) is not dict or set(ref)!={'schema_version','workload','runtime','q_min','t_ref_seconds','tie_seconds','reference_id','kind'}:raise ValueError('calibration schema; legacy scores not accepted')
 if ref['schema_version']!=1 or ref['workload']!=workload('full'):raise ValueError('calibration protocol/model/revision/hardware/workload mismatch')
 if ref['kind'] not in (['measured','synthetic_cpu_fixture'] if allow_synthetic else ['measured']):raise ValueError('synthetic calibration is not a formal reference')
 if not isinstance(ref['reference_id'],str) or not ref['reference_id']:raise ValueError('reference id missing')
 runtime=ref['runtime']
 if type(runtime) is not dict or set(runtime)!={'image','sglang','evaluator'} or not all(isinstance(v,str) and v for v in runtime.values()):raise ValueError('runtime versions missing')
 vals=[ref['q_min'],ref['t_ref_seconds'],*ref['tie_seconds']]
 if len(ref['tie_seconds'])!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in vals):raise ValueError('invalid calibration values')
 q,t,lo,hi=vals
 if ref['kind']=='measured' and t!=REFERENCE_SECONDS:raise ValueError('four-GPU scoring reference must be 100 minutes')
 if not (0<=q<=1 and 0<lo<=t<=hi<21600):raise ValueError('invalid calibration range')
 return ref

def load_reference(path,runtime,*,allow_synthetic=False):
 if path is None or not Path(path).exists():return None,'MISSING'
 p=Path(path)
 try:
  if p.is_symlink() or not p.is_file() or p.stat().st_size>65536:raise ValueError('invalid calibration file')
  r=validate_reference(json.loads(p.read_text()),allow_synthetic=allow_synthetic)
  if r['runtime']!=runtime:raise ValueError('calibration runtime differs from installed execution')
  return r,'VALID'
 except (ValueError,KeyError,TypeError,OSError) as e:return None,'REJECTED: '+str(e)
