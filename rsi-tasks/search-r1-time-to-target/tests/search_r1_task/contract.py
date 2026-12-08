"""Operator-owned Qwen100 contract; no historical calibration fallback."""
MODEL='Qwen/Qwen2.5-1.5B-Instruct'
REVISION='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
MILES_REVISION='9011e812d091a7bbc57d508898b93a081f2497d0'
PROTOCOL='search-r1-qwen15-instruct-100-frozen875-event-local-v2'
HARDWARE={'gpus':4,'model':'NVIDIA H100 NVL','host':'Y2','nodes':1}
COUNTS = dict.fromkeys(('nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle'), 125)
ARCH={'model_type':'qwen2','num_hidden_layers':28,'hidden_size':1536,'intermediate_size':8960,'num_attention_heads':12,'num_key_value_heads':2,'vocab_size':151936,'tie_word_embeddings':True,'rope_theta':1000000.0}
def workload(mode):
 if mode not in ('full','light'):raise ValueError('unknown mode')
 return {'model':MODEL,'revision':REVISION,'miles_revision':MILES_REVISION,'protocol':PROTOCOL,'hardware':HARDWARE,'train_calls':100 if mode=='full' else 25,'optimizer_steps':200 if mode=='full' else 50,'lr_horizon':1005,'export_steps':[49,99] if mode=='full' else [24],'final_step':99 if mode=='full' else 24,'weights_only':True,'trainer_seed':1234,'rollout_seed':42,'evaluation_counts':COUNTS if mode=='full' else {k:50 for k in COUNTS}}
