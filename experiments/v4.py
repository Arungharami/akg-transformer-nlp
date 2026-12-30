"""Classical live CPU study or paired encoder replay. Never reads the official test."""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from experiments.routing_study import baseline, fit_router, score, thresholds
from experiments.run_banking77_pilot import paired_bootstrap
from experiments.verify_pair import load_pair
from src.transformerbench.data import load_training, split_training
from src.transformerbench.calibration import fit_temperature, probabilities, metrics
from src.transformerbench.routing import observable_features
from src.transformerbench.input_quality import FAMILIES, corrupt
from src.transformerbench.gain_estimator import OutcomeRouter, targets
from src.transformerbench.cost_estimator import conditional
from src.transformerbench.feasibility import break_even
from src.transformerbench.resource_profiler import summarize
from experiments.recovery import write, digest


def bench(docs,light,strong,temp,router,cut,preds,out):
    clock=time.perf_counter_ns
    def invoke(method,text):
        start=clock()
        if method=='svm':
            pred=strong.predict([text])[0]
            return pred,[(clock()-start)/1e6,0,0]
        p=probabilities(light.predict_log_proba([text]),temp)
        a=p.argmax()
        mid=clock()
        run=method=='four' and router.scores(observable_features([text],p))[0]>=cut
        gate=clock()
        pred=strong.predict([text])[0] if run else a
        end=clock()
        return pred,[(end-start)/1e6,(gate-mid)/1e6,(end-gate)/1e6 if run else 0]
    rng=np.random.default_rng(42)
    samples={m:np.zeros((len(docs),3)) for m in ('nb','svm','four')}
    for m in samples:
        for text in docs[:15]:
            invoke(m,text)
    for i in rng.permutation(len(docs)):
        for m in rng.permutation(list(samples)):
            pred,samples[m][i]=invoke(m,docs[i])
            if pred!=preds[m][i]:
                raise ValueError('Replay and online decisions disagree')
    np.savez_compressed(out,**samples)
    stats={m:summarize(v[:,0]) for m,v in samples.items()}
    a,b,h=samples['nb'][:,0],samples['svm'][:,0],samples['four'][:,1]
    mask=samples['four'][:,2]>0
    return dict(methods=stats,gate_ms=h.mean(),break_even=break_even(a.mean(),h.mean(),b.mean(),b.mean()),
                estimated_ms=conditional(a,h,mask,b),above_2ms=float((samples['four'][:,0]>2).mean()))


def run(args):
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('configs/banking77-pilot.json').read_text())
    frame,audit=load_training(args.input,cfg)
    parts=split_training(frame,cfg)
    names=sorted(frame.label.unique())
    def labels(d):
        return d.label.map(dict(zip(names,range(len(names))))).to_numpy()
    train,cal,route,pilot=[parts[k] for k in ('train','calibration','routing','pilot')]
    y=labels(pilot)
    report=dict(dataset=audit,seed=42,official_test=False,script=digest(Path(__file__)),
                partitions={k:len(v) for k,v in parts.items()},conditions={})
    if args.pair:
        p,b,cache,report['models']=load_pair(args.pair,parts,names,cfg)
        report['mode']='encoder replay'
    else:
        light=make_pipeline(TfidfVectorizer(),MultinomialNB(alpha=.1))
        strong=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=25000),
                             baseline('tfidf-linear-svm',cfg)[-1])
        light.fit(train.text,labels(train))
        strong.fit(train.text,labels(train))
        temp=fit_temperature(light.predict_log_proba(cal.text),labels(cal))
        def predict(texts):
            return probabilities(light.predict_log_proba(texts),temp),strong.predict(texts)
        p,b=predict(route.text)
        report.update(mode='classical CPU',temperature=temp,cpu=next((s.split(':')[1].strip() for s in
                      Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s),'unknown'))
    ridge,fit,tune=fit_router(route.text.tolist(),p,b,labels(route),42)
    x=observable_features(route.text,p)
    def model(features):
        return OutcomeRouter().fit(features[fit],p.argmax(1)[fit],b[fit],labels(route)[fit])
    router,short=model(x),model(x[:,:3])
    def priority(x):
        return dict(confidence=1-x[:,0],entropy=x[:,2],margin=-x[:,1],ridge=ridge.scores(x,1.),
                    four=router.scores(x),uncertainty_only=short.scores(x[:,:3]))
    limits=thresholds(priority(x),tune)
    report.update(thresholds=limits,target=.25,router_fit=len(fit),tune=len(tune))
    trials=[('clean',0)]+[(kind,i) for kind in FAMILIES for i in range(5,31,5)]
    for kind,i in trials:
        key='clean' if not i else kind+str(i)
        if args.pair and key not in cache:
            continue
        edits=[corrupt(r.text,r.id,kind,i/100) if i else (r.text,0,0) for r in pilot.itertuples()]
        docs,changed,eligible=zip(*edits)
        pp,bb=cache[key] if args.pair else predict(docs)
        aa=pp.argmax(1)
        xx=observable_features(docs,pp)
        q=router.probabilities(xx)
        actual=targets(aa,bb,y)
        masks={k:v>=limits[k] for k,v in priority(xx).items()}
        masks['random']=np.random.default_rng(42).permutation(masks['four'])
        masks.update(nb=np.zeros(len(y),bool),svm=np.ones(len(y),bool))
        preds={k:np.where(m,bb,aa) for k,m in masks.items()}
        rows={k:score(y,aa,bb,m) for k,m in masks.items()}
        for k in ('nb','svm'):
            rows[k]={m:rows[k][m] for m in ('n','accuracy','macro_f1')}
        if args.pair:
            rows['first']=rows.pop('nb')
            rows['second']=rows.pop('svm')
        cm=metrics(pp,y)
        row=dict(kind=kind,requested=i/100,achieved=sum(changed)/max(1,sum(eligible)),
                 changed_inputs=sum(a!=b for a,b in zip(docs,pilot.text)),policies=rows,
                 calibration={k:cm[k] for k in ('ece','mean_confidence','nll','brier_multiclass')},
                 correction_mse=np.mean((q[:,1]-(actual==1))**2),harm_mse=np.mean((q[:,2]-(actual==2))**2))
        report['conditions'][key]=row
        row['delta_rate']=(rows['four']['escalations']-report['conditions']['clean']['policies']['four']['escalations'])/len(y)
        np.savez_compressed(root/(key+'.npz'),ids=pilot.id.to_numpy(str),truth=y,q=q,first=aa,second=bb,
                            first_confidence=pp.max(1),**masks)
        if key in ('clean','swap30'):
            row['reliability']=cm['reliability']
            row['comparisons']={}
            for ref in ('confidence','ridge','svm'):
                ci=paired_bootstrap(y,preds[ref],preds['four'],77,1000,42)
                ci['contrast']='four minus '+('second' if args.pair and ref=='svm' else ref)
                win=int(((preds['four']==y)&(preds[ref]!=y)).sum())
                loss=int(((preds['four']!=y)&(preds[ref]==y)).sum())
                ci.update(wins=win,losses=loss,p_bonferroni=min(1,6*binomtest(win,win+loss).pvalue) if win+loss else 1)
                row['comparisons'][ci['contrast'].split()[-1]]=ci
            if not args.pair:
                row['timing']=bench(docs,light,strong,temp,router,limits['four'],preds,root/(key+'-timing.npz'))
            pd.DataFrame({'label':names,'f1':f1_score(y,preds['four'],average=None)}).to_csv(root/(key+'-class.csv'),index=False)
        print(key,rows['four']['escalations'],flush=True)
    report['process_peak_rss_linux_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(root/'study.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--pair',nargs=2)
    with threadpool_limits(1):
        run(parser.parse_args())
