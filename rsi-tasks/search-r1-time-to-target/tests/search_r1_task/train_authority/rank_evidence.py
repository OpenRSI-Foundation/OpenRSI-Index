"""Per-rank actual optimizer evidence via the native Miles hook
`--custom-megatron-before-train-step-hook-path rank_evidence.before_train_step`
(model.py:620-626 calls it on every rank before each step with the live optimizer).
On first call it wraps this rank's optimizer instance `step` once: the original step runs
unchanged and its own return (update_successful, grad_norm, num_zeros) is passed back
unchanged; we only record it. No loss recomputation, no fabricated rank/count."""
import math,os
from pathlib import Path
from training_observation import put,run

def _root(rank):return run()/'rank_evidence'/str(rank)

def before_train_step(fn_args,rollout_id,step_id,model,optimizer,opt_param_scheduler):
    import torch.distributed as dist
    rank,world=dist.get_rank(),dist.get_world_size()
    state=getattr(optimizer,'_qwen_debug_state',None)
    if state is None:
        if optimizer is None:raise RuntimeError('No optimizer on this rank')
        _root(rank).mkdir(parents=True,exist_ok=False)
        TRAINER_SEED=1234
        if fn_args.seed!=TRAINER_SEED:raise RuntimeError('Actual worker trainer seed differs')
        put(_root(rank)/'init.json',{'rank':rank,'world_size':world,'optimizer_type':type(optimizer).__name__,'trainer_seed':fn_args.seed})
        state={'rank':rank,'calls':0,'current':None}
        original=optimizer.step
        def step(*a,**k):
            result=original(*a,**k)
            ok,grad,zeros=result
            grad=float(grad.item() if hasattr(grad,'item') else grad)
            state['calls']+=1
            r,s=state['current']
            put(_root(rank)/f'step_{r}_{s}.json',{'rank':rank,'world_size':world,'rollout_id':r,'step_id':s,
                'optimizer_step_calls':state['calls'],'update_successful':bool(ok),'grad_norm':grad,
                'grad_norm_finite':math.isfinite(grad),
                'lr':[float(g['lr']) for g in optimizer.param_groups] if hasattr(optimizer,'param_groups') else None})
            return result
        optimizer.step=step;optimizer._qwen_debug_state=state
    state['current']=(rollout_id,step_id)
