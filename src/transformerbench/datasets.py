"""Optional train-only adapters. Do not assume redistribution rights from Hub access."""
import re
import hashlib
import pandas as pd
from .data import normalized, split_training

SOURCES = {
    'ag_news': ('fancyzhx/ag_news',120000,('World','Sports','Business','Sci/Tech')),
    'imdb': ('stanfordnlp/imdb',25000,('neg','pos')),
}


def prepare(dataset,revision,license_record,cfg):
    """Require an externally reviewed rights record and an immutable dataset revision."""
    source,count,labels=SOURCES[dataset]
    if not re.fullmatch('[0-9a-f]{40}',revision):
        raise ValueError('Pin the dataset commit')
    if (license_record.get('source')!=source or license_record.get('revision')!=revision
            or license_record.get('research_use_verified') is not True or not license_record.get('terms_url')):
        raise ValueError('Review source terms for this revision')
    from datasets import load_dataset
    data=load_dataset(source,revision=revision,split='train',streaming=True)
    if tuple(data.features['label'].names)!=labels:
        raise ValueError('Class mapping changed')
    rows=pd.DataFrame.from_records((i,r['text'],r['label']) for i,r in enumerate(data))
    rows.columns=['id','text','label']
    if len(rows)!=count:
        raise ValueError('Training release length mismatch')
    return partition(rows,dataset,revision,license_record,cfg)


def partition(rows,dataset,revision,license_record,cfg):
    source,_,labels=SOURCES[dataset]
    rows=rows.copy()
    if rows.id.duplicated().any() or set(rows.label)!=set(range(len(labels))):
        raise ValueError('Identity or class mismatch')
    rows['id']=source+':train:'+rows.id.astype(str)
    rows['label']=rows.label.map(dict(enumerate(labels)))
    text=rows.text.map(normalized)
    if text.eq('').any():
        raise ValueError('Empty document')
    rows['group']=text.map(lambda v:hashlib.sha256(v.encode()).hexdigest())
    conflicts=rows.groupby('group').label.transform('nunique')>1
    unique=rows.loc[~conflicts].drop_duplicates('group')
    sizes=unique.text.str.split().str.len()
    parts=split_training(unique,cfg)
    manifest=dict(source=source,revision=revision,license_record=license_record,scope='train',
                  input_count=len(rows),retained=len(unique),conflicting_rows=int(conflicts.sum()),
                  sha256=hashlib.sha256(rows.to_json(orient='records',lines=True).encode()).hexdigest(),
                  labels=labels,counts=unique.label.value_counts().to_dict(),
                  word_lengths=sizes.quantile([.5,.95,1]).tolist(),
                  partitions={name:len(frame) for name,frame in parts.items()},
                  near_duplicate_review='pending',tokenizer_review='pending')
    return parts,manifest
