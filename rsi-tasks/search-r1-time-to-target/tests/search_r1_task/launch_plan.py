"""Fixed Instruct100 training argv from the successful recipe, no shell evaluation."""
import json
from pathlib import Path
from .contract import workload,MODEL,REVISION
from .adapter import InfrastructureFailure

# Ray keeps 48 scheduling CPUs. Avoid allocating an idle worker and native
# thread pools for every CPU before the four-rank job has requested them.
TRAIN_RUNTIME_ENV = {
    'SGLANG_AUTO_NUMA_BIND': '0',
    'RAY_enable_worker_prestart': '0',
    'RAY_prestart_worker_first_driver': '0',
    'OPENBLAS_NUM_THREADS': '4',
    'OMP_NUM_THREADS': '4',
    'MKL_NUM_THREADS': '4',
    'RAYON_NUM_THREADS': '4',
    'TOKIO_WORKER_THREADS': '4',
}

def training_plan(bundle,mode,*,base='/judge-assets/base/Qwen2.5-1.5B-Instruct',output='/candidate-output/run',authority='/judge-authority',python='/opt/sglang/bin/python3'):
 c=workload(mode);args=json.loads(Path(__file__).with_name('reference_argv.json').read_text())
 def setval(flag,value):
  if args.count(flag)!=1:raise InfrastructureFailure('ambiguous reference argv: '+flag)
  args[args.index(flag)+1]=str(value)
 for flag,value in {'--actor-num-gpus-per-node':c['hardware']['gpus'],'--rollout-num-gpus':c['hardware']['gpus'],'--hf-checkpoint':base,'--ref-load':base,'--save':output+'/training_state_forbidden','--save-hf':output+'/hf/step_{rollout_id}','--save-debug-event-data':output+'/debug_events','--prompt-data':'/judge-assets/data/train_filtered.parquet','--custom-generate-function-path':'generate_search_r1_baseline.generate','--custom-rm-path':'generate_search_r1_baseline.reward_func','--custom-megatron-before-train-step-hook-path':'rank_evidence.before_train_step','--max-tokens-per-gpu':bundle.config['training']['max_tokens_per_gpu']}.items():setval(flag,value)
 for key,flag in [('use_distributed_post','--use-distributed-post'),('no_offload_train','--no-offload-train')]:
  if not bundle.config['training'][key]:args.remove(flag)
 if '--load' in args or args[args.index('--num-rollout')+1]!='1005':raise InfrastructureFailure('resume/horizon mismatch')
 # Miles allocates SGLang service ports starting at 20000.
 ports = {'retriever': 19000, 'ray_head': 19011, 'worker_min': 12000, 'worker_max': 12999}
 return {'ports': ports, 'argv':[python,authority+'/train_driver.py',*args],'workload':c,'initialization':{'model':MODEL,'revision':REVISION,'actor':base,'reference':base,'rollout':base},'export_steps':c['export_steps'],'required_environment':{**TRAIN_RUNTIME_ENV,'PYTHONPATH':authority+':/candidate-source/sglang/python:/candidate-source/miles:/judge-sources/Megatron-LM', 'SEARCH_R1_URL':f"http://127.0.0.1:{ports['retriever']}/retrieve",'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','RUN':output,'HF':base,'JUDGE_MODE':mode},'launch_attempted':False}
