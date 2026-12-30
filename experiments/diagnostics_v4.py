"""Screen contamination and assess router split sensitivity with fixed base fits."""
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
from experiments.recovery import write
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
    report={}
    for key in ('clean','swap','repeat','delete'):
        docs=[corrupt(r.text,r.id,key,.3)[0] if key!='clean' else r.text for r in pilot.itertuples()]
        pp=probabilities(light.predict_log_proba(docs),temp)
        xx=observable_features(docs,pp)
        bb=strong.predict(docs)
        rows=[]
        for seed in (42,73,101,137,211):
            _,fit,tune=fit_router(route.text.tolist(),p,b,y(route),seed)
            model=OutcomeRouter().fit(x[fit],p.argmax(1)[fit],b[fit],y(route)[fit])
            cut=np.quantile(model.scores(x[tune]),.75,method='higher')
            mask=model.scores(xx)>=cut
            pred=np.where(mask,bb,pp.argmax(1))
            if seed==42:
                with np.load(root/((key if key=='clean' else key+'30')+'.npz')) as z:
                    np.testing.assert_equal(mask,z['four'])
                    np.testing.assert_equal(bb,z['second'])
                    np.testing.assert_equal(pp.argmax(1),z['first'])
            rows.append(dict(split_seed=seed,macro_f1=float(f1_score(y(pilot),pred,average='macro')),calls=int(mask.sum())))
        report[key]=rows
    v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),dtype=np.float32)
    ref=v.fit_transform(train.text)
    nearest=(v.transform(pilot.text)@ref.T).max(axis=1).toarray().ravel()
    report['train_pilot_cosine_screen']={str(t):int((nearest>=t).sum()) for t in (.90,.95,.99)}
    report['train_class_range']=[int(train.label.value_counts().min()),int(train.label.value_counts().max())]
    report['whitespace_tokens_p50_p95_max']=np.percentile(frame.text.str.split().str.len(),[50,95,100]).tolist()
    write(root/'diagnostics.json',report)


if __name__=='__main__':
    with threadpool_limits(1):
        run(sys.argv[1],Path(sys.argv[2]))
