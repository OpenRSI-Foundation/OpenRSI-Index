"""Native operator controller. Needs installed isolation/mount/service bindings; no allocator."""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
if __package__ in ('',None):sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from search_r1_task.adapter import read_bundle
from search_r1_task.contract import workload,MILES_REVISION
from search_r1_task.launch_plan import TRAIN_RUNTIME_ENV, training_plan
from search_r1_task.process_backend import isolated_candidate_command,digest
from search_r1_task.checkpoint import admit
EXECUTION=Path('/tests/platform/execution.json')

def command(request,execution,bundle,*,work_parent=Path("/judge-work")):
 c=workload(request['mode'])
 if request['workload']!=c or request['fixture']:raise ValueError('wrong native workload')
 if execution['miles_revision']!=MILES_REVISION or execution['runtime']!=request['runtime']:raise ValueError('installed source/runtime differs')
 base=Path(request['base_model']);root=work_parent/request['nonce'];out=root/'output'
 if len(request['nonce'])!=32 or any(c not in '0123456789abcdef' for c in request['nonce']):raise ValueError('invalid task nonce')
 plan=training_plan(bundle,request['mode'],base=str(base),output=str(out),authority=execution['train_authority'],python=execution['python'])
 allowed_env={'PATH','LD_LIBRARY_PATH','HF_HOME','HOME','TMPDIR','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','RETRIEVER_PORT'}
 for role_env in (execution['environment'], execution['retriever_environment']):
  if any(role_env[key] != value for key,value in TRAIN_RUNTIME_ENV.items() if key in role_env):
   raise ValueError('conflicting task runtime environment')
 allowed_env.update(TRAIN_RUNTIME_ENV)
 if not set(execution['environment'])<=allowed_env:raise ValueError('unreviewed operator env override')
 plan['required_environment'].update(execution['environment'])
 plan['required_environment']['PYTHONPATH']=execution['train_authority']+':'+str(root/'sources/sglang/python')+':'+str(root/'sources/miles')+':/judge-sources/Megatron-LM'
 plan['ray_tmp']='/tmp/r'+request['nonce'][:12]
 plan['retriever_environment']=execution['retriever_environment']
 reads=[Path(execution['train_authority']),base,Path('/judge-assets/data/train_filtered.parquet'),Path('/judge-assets/index'),Path('/judge-assets/models/e5-base-v2'),Path('/data/team-openrsi/fqjiang-searchr1/envs/retriever'),Path('/data/team-openrsi/fqjiang-searchr1/runtime/cpython-3.10.19'),Path('/judge-sources/Megatron-LM'),root/'sources',root/'training_plan.json']
 if any(p.is_relative_to('/tests') or p.is_relative_to('/logs/verifier') for p in reads):raise ValueError('overbroad grant')
 argv=isolated_candidate_command(execution['python'],[execution['train_authority']+'/candidate_worker.py',str(root/'training_plan.json')],reads,[out,Path(plan['ray_tmp'])],21600 if request['mode']=='full' else 2700,private_network=execution['private_network_verified'])
 return plan,argv,out

def promote_hf(source,target):
 # Stop boundary precedes admission/copy. Never follow links or overwrite.
 source,target=Path(source),Path(target)
 if source.is_symlink() or target.exists():raise ValueError('unstable/consumed HF output')
 for path in source.rglob('*'):
  if path.is_symlink() or not (path.is_dir() or path.is_file()):raise ValueError('linked/special export content')
 try:os.rename(source,target)
 except OSError as exc:
  import errno
  if exc.errno!=errno.EXDEV:raise
  target.mkdir(mode=0o700)
  for step in source.iterdir():
   if not step.is_dir():raise ValueError('unexpected export tree')
   dest=target/step.name;dest.mkdir(mode=0o700)
   for item in step.iterdir():
    from search_r1_task.checkpoint import metadata
    before=metadata(item)
    with item.open('rb') as inp,(dest/item.name).open('xb') as output:shutil.copyfileobj(inp,output,8*1024*1024)
    if metadata(item)!=before or (dest/item.name).stat().st_size!=before['bytes']:raise ValueError('export changed during cross-filesystem transfer')
 for path in target.rglob('*'):
  path.chmod(0o500 if path.is_dir() else 0o400)
 target.chmod(0o500)

def main():
 p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--result',required=True);a=p.parse_args()
 req=json.loads(Path(a.request).read_text());ex=json.loads(EXECUTION.read_text());bundle=read_bundle(Path(req['submission']))
 for name,pin in ex['authority_sha256'].items():
  path=Path(name)
  if path.is_symlink() or digest(path)!=pin:raise ValueError('native authority code pin mismatch')
 if not ex['authority_sha256']:raise ValueError('native authority unpinned')
 plan,argv,out=command(req,ex,bundle);root=out.parent
 if root.parent.is_symlink() or not root.parent.is_dir():raise ValueError('operator /judge-work mount missing')
 root.mkdir(mode=0o755,exist_ok=False);root.chmod(0o755)
 out.mkdir(mode=0o700);sources=root/'sources';sources.mkdir(mode=0o755)
 Path(plan['ray_tmp']).mkdir(mode=0o700,exist_ok=False)
 for name in ('miles','sglang'):
  source=Path(ex['pristine_sources'][name]);target=sources/name
  if source.is_symlink() or not source.is_dir():raise ValueError('missing pristine source')
  shutil.copytree(source,target,ignore=shutil.ignore_patterns('.git','__pycache__'))
  patch=bundle.text[name+'.patch']
  if patch.strip():
   for flags in (['--check'],[]):subprocess.run(['git','apply',*flags,'-'],input=patch,text=True,cwd=target,check=True,timeout=30)
 (root/'training_plan.json').write_text(json.dumps(plan));(root/'training_plan.json').chmod(0o644)
 protected=Path(a.request).parent
 (protected/'native_command.json').write_text(json.dumps(argv))
 # Access is granted by the existing rsi-isolate write capability. No world-writable directory.
 env={'PATH':ex['path'],'PYTHONDONTWRITEBYTECODE':'1',**plan['required_environment']}
 with (protected/'native.private.log').open('xb') as log:q=subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=21600 if req['mode']=='full' else 2700)
 if q.returncode:raise RuntimeError('isolated native training failed; no acceptance')
 c=workload(req['mode']);hf=out/'hf'
 if {x.name for x in hf.iterdir()}!={f'step_{s}' for s in c['export_steps']}:raise ValueError('wrong export set')
 forbidden=out/'training_state_forbidden'
 if forbidden.exists() and (not forbidden.is_dir() or any(forbidden.iterdir())):raise ValueError('optimizer/resume payload forbidden')
 # Isolation returns only after its owned descendants have been terminated.
 # Check both exports while their original link counts and metadata are observable.
 for step in c['export_steps']:
  admit(hf / f'step_{step}', req['mode'], Path(req['base_model']), export_step=step)
 promote_hf(hf,Path(req['checkpoint']).parent)
 receipt=admit(Path(req['checkpoint']),req['mode'],Path(req['base_model']))
 rankcounts=[]
 for rank in range(c['hardware']['gpus']):
  folder=out/'rank_evidence'/str(rank);rows=[json.loads((folder/f'step_{r}_{s}.json').read_text()) for r in range(c['train_calls']) for s in range(2)]
  if any(x['rank']!=rank or x['world_size']!=c['hardware']['gpus'] or not x['update_successful'] or not x['grad_norm_finite'] for x in rows):raise ValueError('rank optimizer evidence failed')
  if [x['optimizer_step_calls'] for x in rows]!=list(range(1,c['optimizer_steps']+1)):raise ValueError('optimizer count mismatch')
  rankcounts.append(len(rows))
 result={'nonce':req['nonce'],'status':'completed','normal_stop':True,'final_step':c['final_step'],'checkpoint':req['checkpoint'],'workload':c,'runtime':req['runtime'],'initial_source':req['initial_source'],'optimizer_steps':c['optimizer_steps'],'export_steps':c['export_steps'],'optimizer_steps_per_rank':rankcounts,'descendants_terminal':True,'checkpoint_admission':receipt}
 with Path(a.result).open('x') as f:json.dump(result,f)
if __name__=='__main__':main()
