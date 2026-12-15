"""Normal hidden entry. Only operator-owned platform controls executables/calibration."""
import argparse,json,shutil,sys
from pathlib import Path
from .adapter import judge,write_result
from .process_backend import Platform,ProcessBackend
from .calibration import load_reference

def execute(platform_file,submission,output,*,allow_cpu_fixture=False):
 if not platform_file.is_file():
  result={'status':'infrastructure_failure','scored':False,'score':None,'reason':'protected platform/controller not installed; no launch','launch_attempted':False,'mocked_backend':False}
 else:
  config=json.loads(platform_file.read_text())
  fixture=config.get('fixture',False)
  if fixture and not allow_cpu_fixture:raise ValueError('CPU fixture forbidden in normal production entry')
  root=platform_file.parent
  def protected_path(name):
   p=Path(config[name])
   if not p.is_absolute():p=root/p
   if p.is_symlink():raise ValueError('linked authority input')
   return p
  source=json.loads(protected_path('initial_source').read_text())
  platform=Platform(controller=protected_path('controller'),evaluator=protected_path('evaluator'),python=sys.executable,
     controller_sha256=config['controller_sha256'],evaluator_sha256=config['evaluator_sha256'],scratch=output.parent/'private',
     base_model=Path(config['base_model']),initial_source_receipt=source,runtime=config['runtime'],authority_sha256=config.get('authority_sha256'),fixture=fixture,
     physical_isolation_verified=config.get('physical_isolation_verified',False),private_network_verified=config.get('private_network_verified',False),
     input_identity_verified=config.get('input_identity_verified',False),owned_allocation_verified=config.get('owned_allocation_verified',False),
     allocation_deadline_monotonic=config.get('allocation_deadline_monotonic'),evaluation_seconds=config.get('evaluation_seconds',5400))
  reference,status=load_reference(protected_path('calibration') if config.get('calibration') else None,platform.runtime,allow_synthetic=fixture)
  backend=ProcessBackend(platform)
  result=judge(submission,config['mode'],backend,calibration=reference,calibration_status=status)
  result['backend_events']=backend.events
  result['protected_run']=str(backend.run) if backend.run else None
  result['runtime']=platform.runtime
  result['cpu_fixture']=fixture
 write_result(result,output)
 return result

def publish(result, output):
 shutil.copyfile(output/'reward.json',output.parent/'reward.json')
 if result["scored"]:
  (output.parent/"reward.txt").write_text(str(result["score"])+"\n")


def main():
 p=argparse.ArgumentParser()
 # These flags are supplied by immutable tests/test.sh, never candidate.json.
 p.add_argument('--operator-root',type=Path,default=Path('/tests/platform'))
 p.add_argument('--submission',type=Path,default=Path('/workspace/submission'))
 p.add_argument('--output',type=Path,default=Path('/logs/verifier/task-result'))
 p.add_argument('--cpu-fixture',action='store_true')
 a=p.parse_args()
 result=execute(a.operator_root/'platform.json',a.submission,a.output,allow_cpu_fixture=a.cpu_fixture)
 publish(result,a.output)
 print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
