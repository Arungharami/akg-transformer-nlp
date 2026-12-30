"""Run legitimate exploratory classical baselines on BANKING77 official training only."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.transformerbench.data import load_training, split_training, split_manifest
from src.transformerbench.calibration import fit_temperature, probabilities, metrics
from src.transformerbench.robustness import perturb


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n")


def make_pipeline(name, cfg):
    if name == "tfidf-logreg":
        clf = LogisticRegression(max_iter=1000, C=4.0, random_state=cfg["seed"])
    elif name == "tfidf-linear-svm":
        clf = LinearSVC(C=1.0, random_state=cfg["seed"], max_iter=5000)
    else:
        raise ValueError(name)
    return Pipeline([("vectorizer",TfidfVectorizer(ngram_range=(1,2), min_df=cfg["min_df"],
                                                   max_features=cfg["max_features"])),
                     ("classifier",clf)])


def scores(y, pred, num_classes):
    cls = np.arange(num_classes)
    return {"accuracy":float(accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,labels=cls,average="macro",zero_division=0)),
            "macro_precision":float(precision_score(y,pred,labels=cls,average="macro",zero_division=0)),
            "macro_recall":float(recall_score(y,pred,labels=cls,average="macro",zero_division=0))}


def latencies(model, docs):
    rng = np.random.default_rng(123)
    subset = list(np.asarray(docs)[rng.choice(len(docs),size=min(300,len(docs)),replace=False)])
    for t in subset[:20]:
        model.decision_function([t])
    samples=[]
    for t in subset:
        start=time.perf_counter_ns()
        model.decision_function([t])
        samples.append((time.perf_counter_ns()-start)/1e6)
    return {"sample_count":len(samples),"mean_ms":float(np.mean(samples)),
            "median_ms":float(np.median(samples)),"p95_ms":float(np.quantile(samples,.95)),
            "scope":"single text vectorization + classifier decision scores, warm resident; excludes calibration/routing"}
    

def paired_bootstrap(y,a,b,k,repeats,seed):
    rng=np.random.default_rng(seed)
    def macro(x,p):
        cm=np.bincount(x*k+p,minlength=k*k).reshape(k,k)
        d=cm.sum(axis=0)+cm.sum(axis=1)
        return np.divide(2*cm.diagonal(),d,out=np.zeros(k),where=d>0).mean()
    # Within-class resampling preserves representation in this 77-class pilot.
    groups=[np.flatnonzero(y==i) for i in range(k)]
    diffs=[]
    for _ in range(repeats):
        idx=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups if len(g)])
        diffs.append(macro(y[idx],b[idx])-macro(y[idx],a[idx]))
    return {"contrast":"tfidf-linear-svm minus tfidf-logreg","estimate":float(macro(y,b)-macro(y,a)),
            "ci95":[float(v) for v in np.quantile(diffs,[.025,.975])],
            "resamples":repeats,"method":"paired stratified example bootstrap; one fitted seed only; exploratory"}


def run(csv_path,config_path,output):
    cfg=json.loads(Path(config_path).read_text())
    output=Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be new or empty")
    output.mkdir(parents=True,exist_ok=True)
    frame,audit=load_training(csv_path,cfg)
    parts=split_training(frame,cfg)
    manifest=split_manifest(parts)
    write_json(output/"split_manifest.json",manifest)
    class_names=sorted(frame.label.unique())
    mapping={c:i for i,c in enumerate(class_names)}
    y={k:f.label.map(mapping).to_numpy(dtype=int) for k,f in parts.items()}
    pilot=parts["pilot"]
    scenarios=[("clean",0.0,pilot.text.tolist(),0,0)]
    for kind,levels in cfg["perturbations"].items():
        for level in levels:
            out=[perturb(r.text,r.id,kind,level,cfg["perturbation_seed"]) for r in pilot.itertuples()]
            scenarios.append((kind,level,[x[0] for x in out],sum(x[1]["eligible_words"] for x in out),sum(x[1]["modified_words"] for x in out)))
    summary={"status":"exploratory_real_data_pilot","scientific_claims":"not final; original test partition unused",
             "dataset":cfg["dataset"],"config":cfg,"audit":audit,"split_sizes":{k:len(v) for k,v in parts.items()},
             "split_manifest_sha256":hashlib.sha256((output/"split_manifest.json").read_bytes()).hexdigest(),
             "config_sha256":hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
             "implementation_sha256":{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
              [Path(__file__),Path("src/transformerbench/data.py"),Path("src/transformerbench/calibration.py"),Path("src/transformerbench/robustness.py")]},
             "environment":{"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"platform":platform.platform(),"cpu_threads":cfg["cpu_threads"]},
             "class_names":class_names,"models":[],"limitations":["single seed","internal pilot holdout, not official test","near-duplicate audit pending","corruption label preservation not manually verified","no transformer training","no GPU/electrical energy measurements","timings specific to this environment"]}
    rows=[]; clean_predictions=[]
    with threadpool_limits(limits=cfg["cpu_threads"]):
        for name in ("tfidf-logreg","tfidf-linear-svm"):
            print("Fitting",name,flush=True)
            model=make_pipeline(name,cfg)
            start=time.perf_counter()
            model.fit(parts["train"].text,y["train"])
            duration=time.perf_counter()-start
            if not np.array_equal(model.classes_,np.arange(len(class_names))):
                raise RuntimeError("Class order disagreement")
            cal=model.decision_function(parts["calibration"].text)
            temp=fit_temperature(cal,y["calibration"])
            result={"model":name,"fit_seconds":duration,"temperature":temp,
                    "warm_cpu_timing":latencies(model,pilot.text),"scenarios":[]}
            for kind,severity,docs,eligible,modified in scenarios:
                logits=model.decision_function(docs)
                p=probabilities(logits,temp)
                pred=p.argmax(axis=1)
                raw=metrics(probabilities(logits),y["pilot"],cfg["ece_bins"])
                calibrated=metrics(p,y["pilot"],cfg["ece_bins"])
                result["scenarios"].append({"kind":kind,"severity":severity,"eligible_words":eligible,
                    "modified_words":modified,"realized_rate":modified/eligible if eligible else None,
                    **scores(y["pilot"],pred,len(class_names)),
                    "raw_calibration":{k:v for k,v in raw.items() if k!="risk_coverage"},
                    "calibrated":{k:v for k,v in calibrated.items() if k!="risk_coverage"}})
                if kind=="clean":
                    clean_predictions.append(pred)
                    write_json(output/f"{name}-risk-coverage.json",calibrated["risk_coverage"])
                for i,r in enumerate(pilot.itertuples()):
                    rows.append({"id":r.id,"model":name,"corruption":kind,"severity":severity,
                                 "label":int(y["pilot"][i]),"prediction":int(pred[i]),
                                 "confidence":float(p[i].max()),"correct":bool(pred[i]==y["pilot"][i])})
            summary["models"].append(result)
            print(name, result["scenarios"][0]["macro_f1"],flush=True)
    summary["paired_clean_macro_f1"]=paired_bootstrap(y["pilot"],*clean_predictions,len(class_names),cfg["bootstrap_repeats"],cfg["seed"])
    pd.DataFrame(rows).to_csv(output/"predictions.csv",index=False)
    write_json(output/"summary.json",summary)
    print("Wrote",output,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--config",default="configs/banking77-pilot.json")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    run(a.input,a.config,a.output)
