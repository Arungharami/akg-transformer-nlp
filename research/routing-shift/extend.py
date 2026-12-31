"""Paired budget sweep and crossed resampling on train-only BANKING77."""
from pathlib import Path
import sys
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from experiments.routing_study import baseline, fit_router
from src.transformerbench.calibration import fit_temperature, probabilities
from src.transformerbench.data import load_training,split_training
from src.transformerbench.input_quality import corrupt
from src.transformerbench.routing import observable_features
from src.transformerbench.gain_estimator import OutcomeRouter


def run(source,root):
    cfg=json.loads(Path('configs/banking77-pilot.json').read_text())
    frame,_=load_training(source,cfg)
    parts=split_training(frame,cfg)
    train,cal,route,pilot=[parts[k] for k in ('train','calibration','routing','pilot')]
    mapping={s:i for i,s in enumerate(sorted(frame.label.unique()))}
    def y(part):
        return part.label.map(mapping).to_numpy()
    light=make_pipeline(TfidfVectorizer(),MultinomialNB(alpha=.1)).fit(train.text,y(train))
    strong=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=25000),
                         baseline('tfidf-linear-svm',cfg)[-1]).fit(train.text,y(train))
    temp=fit_temperature(light.predict_log_proba(cal.text),y(cal))
    p=probabilities(light.predict_log_proba(route.text),temp)
    b=strong.predict(route.text)
    x=observable_features(route.text,p)
    import pandas as pd
    cache={}
    for kind,level in [('clean',0),('repeat',.05),('repeat',.1),('repeat',.3),('delete',.3),('swap',.3)]:
        for edit in ([1729] if not level else [1729,1730,1731]):
            docs=[corrupt(r.text,r.id,kind,level,edit)[0] if level else r.text for r in pilot.itertuples()]
            pp=probabilities(light.predict_log_proba(docs),temp)
            cache[kind,int(level*100),edit]=observable_features(docs,pp),pp.argmax(1),strong.predict(docs)
    from sklearn.ensemble import HistGradientBoostingRegressor
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),dtype=np.float32)
    ref=v.fit_transform(train.text)
    keep=(v.transform(pilot.text)@ref.T).max(axis=1).toarray().ravel()<.95
    assert keep.sum()==975
    truth=y(pilot)
    cls=y(route)
    a=p.argmax(1)
    gain=(b==cls).astype(float)-(a==cls).astype(float)
    def macro(pred,idx):
        cm=np.bincount(77*truth[idx]+pred[idx],minlength=77**2).reshape(77,77)
        return (2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))).mean()
    rows=[]
    for seed in range(100):
        _,fit,tune=fit_router(route.text.tolist(),p,b,cls,seed)
        full=OutcomeRouter().fit(x[fit],a[fit],b[fit],cls[fit])
        reduced=OutcomeRouter().fit(x[fit,:7],a[fit],b[fit],cls[fit])
        tree=HistGradientBoostingRegressor(max_iter=40,learning_rate=.08,max_leaf_nodes=7,
                min_samples_leaf=20,l2_regularization=1,random_state=seed).fit(x[fit],gain[fit])
        gates={'full':full.scores,'reduced':lambda z:reduced.scores(z[:,:7]),
               'tree':tree.predict,'confidence':lambda z:1-z[:,0],'margin':lambda z:-z[:,1]}
        for name,score in gates.items():
            cut=np.quantile(score(x[tune]),.75,method='higher')
            for (kind,level,edit),(features,aa,bb) in cache.items():
                scores=score(features)
                rank=np.argsort(np.argsort(-scores,kind='stable'))
                for budget in (-1,50,100,250,500,750):
                    m=scores>=cut if budget==-1 else rank<budget
                    if budget>0:
                        assert m.sum()==budget
                    pred=np.where(m,bb,aa)
                    fixed=(m&(aa!=truth)&(bb==truth)).sum()
                    harm=(m&(aa==truth)&(bb!=truth)).sum()
                    assert (pred==truth).sum()-(aa==truth).sum()==fixed-harm
                    rows.append([seed,kind,level,edit,name,budget,int(m.sum()),macro(pred,slice(None)),
                                 macro(pred,keep),int(fixed),int(harm)])
    pd.DataFrame(rows,columns='split kind level edit gate budget calls f1 f1_screened fixed harmed'.split()).to_csv(root/'budget.csv',index=False)
    # Resample independently within fixed, non-overlapping halves. Cross the same tuning samples with every fit.
    _,fit,tune=fit_router(route.text.tolist(),p,b,cls,42)
    rng=np.random.default_rng(770)
    fits=rng.choice(fit,(40,500))
    tunes=rng.choice(tune,(40,500))
    rows=[]
    for i,ids in enumerate(fits):
        model=OutcomeRouter().fit(x[ids],a[ids],b[ids],cls[ids])
        cuts=np.quantile(model.scores(x)[tunes],.75,axis=1,method='higher')
        for (kind,level,edit),(features,aa,bb) in cache.items():
            counts=(model.scores(features)[:,None]>=cuts[None,:]).sum(0)
            rows.extend([i,j,kind,level,edit,int(n)] for j,n in enumerate(counts))
    pd.DataFrame(rows,columns='fit tune kind level edit calls'.split()).to_csv(root/'crossed.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(1):
        run(sys.argv[1],Path(sys.argv[2]))
