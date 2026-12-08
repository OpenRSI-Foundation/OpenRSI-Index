"""Trusted native orchestrator, exact100/25 calls without changing1005 worker horizon."""
from dataclasses import replace
import os,runpy,sys
from pathlib import Path
from contract import workload
from training_observation import put,run

def controlled_startup(info,mode):
 c=workload(mode)
 assert info.args.num_rollout==info.all_args.num_rollout==1005
 assert info.args.start_rollout_id in (None,0) and info.args.debug_exit_after_rollout is None
 assert info.all_args.debug_exit_after_rollout is None and info.args.save_interval==50
 assert not info.args.use_critic and info.args.save_trigger_sentinel is None and info.args.keep_recent_checkpoints is None
 assert info.all_args.rollout_seed==42 and info.all_args.raw_megatron.base_args['seed']==1234
 assert info.all_args.ref_load==info.all_args.hf_checkpoint==os.environ['HF']
 return replace(info,args=info.args.model_copy(update={'debug_exit_after_rollout':c['train_calls']}))

def main():
 import miles.utils.orchestration_utils as orchestration
 original=orchestration.parse_orchestrator_startup_info
 def parse():
  info=controlled_startup(original(),os.environ['JUDGE_MODE'])
  put(run()/'stop_control.json',{'workload':workload(os.environ['JUDGE_MODE']),'worker_horizon':info.all_args.num_rollout,'worker_stop':info.all_args.debug_exit_after_rollout})
  return info
 orchestration.parse_orchestrator_startup_info=parse
 runpy.run_path(str(Path(__file__).with_name('train_weights_only.py')),run_name='__main__')
if __name__=='__main__':main()
