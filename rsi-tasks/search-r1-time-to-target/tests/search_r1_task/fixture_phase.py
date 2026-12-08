"""Explicit CPU fixture only: real process/clock/safetensors layout, synthetic tensors/quality."""
import argparse,json,math,os,struct,sys,time
from pathlib import Path
if __package__ in ('',None):sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from search_r1_task.contract import ARCH,workload
from search_r1_task.checkpoint import schema

def write_model(p,*,complete=True):
 p=Path(p);p.mkdir(parents=True,exist_ok=False)
 (p/'config.json').write_text(json.dumps(ARCH))
 (p/'tokenizer.json').write_text('{"fixture":true}')
 (p/'tokenizer_config.json').write_text('{"fixture":true}')
 if complete:(p/'.complete').write_text('CPU_SYNTHETIC_VALUES_NOT_A_MODEL\n')
 offset=0;h={}
 for name,shape in schema().items():
  size=math.prod(shape)*2;h[name]={'dtype':'BF16','shape':shape,'data_offsets':[offset,offset+size]};offset+=size
 header=json.dumps(h).encode();header+=b' '*((-len(header))%8)
 with (p/'model.safetensors').open('xb') as f:f.write(struct.pack('<Q',len(header)));f.write(header);f.truncate(8+len(header)+offset)

def main():
 p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--result',required=True);a=p.parse_args()
 r=json.loads(Path(a.request).read_text());assert r['fixture'] is True
 c=workload(r['mode']);assert r['workload']==c
 if 'submission' in r:
  assert r['steps']==c['train_calls'];write_model(Path(r['checkpoint']))
  cfg=json.loads((Path(r['submission'])/'candidate.json').read_text());quality=.26 if cfg['training']['max_tokens_per_gpu']>=12288 else .20
  Path(a.result).with_name('fixture_quality.json').write_text(json.dumps(quality))
  out={'nonce':r['nonce'],'status':'completed','normal_stop':True,'final_step':c['final_step'],'checkpoint':r['checkpoint'],'workload':c,'runtime':r['runtime'],'initial_source':r['initial_source'],'optimizer_steps':c['optimizer_steps'],'export_steps':c['export_steps'],'descendants_terminal':True}
 else:
  quality=json.loads(Path(a.result).with_name('fixture_quality.json').read_text())
  out={'nonce':r['nonce'],'checkpoint':r['checkpoint'],'workload':c,'counts':c['evaluation_counts'],'per_source_em':{k:quality for k in c['evaluation_counts']}}
 Path(a.result).write_text(json.dumps(out))
if __name__=='__main__':main()
