import json,os,time
from pathlib import Path
from contract import workload
from checkpoint import admit

def run():return Path(os.environ['RUN'])
def export_steps():return workload(os.environ['JUDGE_MODE'])['export_steps']
def put(path,row):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(dict(row,pid=os.getpid(),utc=time.time()),f)
def emit(event,**row):put(run()/'events'/(event+'.json'),dict(row,event=event))
def admit_export(path, base, rollout_id, folder):
    if Path(folder) != run() or Path(path) != run() / "hf" / f"step_{rollout_id}":
        raise ValueError("export path does not match the training run")
    receipt = admit(path, os.environ["JUDGE_MODE"], base, export_step=rollout_id)
    put(run() / f"export_{rollout_id}.json", receipt)
