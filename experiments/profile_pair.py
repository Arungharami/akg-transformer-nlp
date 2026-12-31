"""Synchronized warm encoder timing, including tokenization and device transfers."""
import json
import sys
import time
import random
import resource
from pathlib import Path

from experiments.recovery import complete, write
from src.transformerbench.data import load_training, split_training
from src.transformerbench.input_quality import corrupt
from src.transformerbench.resource_profiler import summarize


def run(source, output, *paths):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg=json.loads(Path('configs/banking77-pilot.json').read_text())
    pilot=split_training(load_training(source,cfg)[0],cfg)['pilot']
    docs={'clean':pilot.text.tolist(),'swap30':[corrupt(r.text,r.id,'swap',.3)[0] for r in pilot.itertuples()]}
    device='cuda' if torch.cuda.is_available() else 'cpu'
    sync=torch.cuda.synchronize if device=='cuda' else lambda: None
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    records={}
    models=[]
    for directory in map(Path,paths):
        config=json.loads((directory/'run-config.json').read_text())
        if not complete(directory,config):
            raise ValueError('Invalid manifest')
        start=time.perf_counter()
        tokenizer=AutoTokenizer.from_pretrained(directory/'model')
        model=AutoModelForSequenceClassification.from_pretrained(directory/'model').to(device).eval()
        sync()
        name=config['model']
        records[name]={'load_seconds':time.perf_counter()-start}
        models.append((name,tokenizer,model,config['max_length']))
    rng=random.Random(42)
    with torch.inference_mode():
        for key,texts in docs.items():
            for size in (1,8,16,32):
                ids=list(range(len(texts)))
                rng.shuffle(ids)
                groups=[texts[:size]]*4+[[texts[j] for j in ids[i:i+size]] for i in range(0,len(ids)-size+1,size)]
                samples={m[0]:[] for m in models}
                for j,batch in enumerate(groups):
                    rng.shuffle(models)
                    for name,tok,model,limit in models:
                        sync()
                        t=time.perf_counter()
                        inputs=tok(batch,padding=True,truncation=True,max_length=limit,return_tensors='pt')
                        mid=time.perf_counter()
                        model(**inputs.to(device)).logits.argmax(1).cpu()
                        sync()
                        end=time.perf_counter()
                        if j>=4:
                            samples[name].append(((mid-t)*1000,(end-t)*1000))
                        elif j==0 and key=='clean' and size==1:
                            records[name]['first_ms']=(end-t)*1000
                for name,v in samples.items():
                    stats=summarize([s[1] for s in v])
                    stats['examples_s']=size*stats.pop('requests_per_second')
                    records[name][f'{key}_batch{size}']=dict(batch_ms=stats,tokenization_ms=summarize([s[0] for s in v]))
                write(Path(output),dict(device=device,static_only=records,peak_bytes_cuda=torch.cuda.max_memory_allocated()
                     if device=='cuda' else None,peak_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    run(*sys.argv[1:])
