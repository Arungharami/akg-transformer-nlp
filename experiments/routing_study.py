"""Exploratory routing on original BANKING77 training rows. No official test loader."""
import argparse
import json
import hashlib
from pathlib import Path
import time
import platform
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from experiments.run_banking77_pilot import make_pipeline as baseline, write_json
from src.transformerbench.calibration import fit_temperature, probabilities
from src.transformerbench.data import load_training, split_training
from src.transformerbench.routing import GainRouter, observable_features
from src.transformerbench.robustness import perturb


def outcomes(y, a, b, mask):
    x, z = (a == y), (b == y)
    return {k: int((mask & v).sum()) for k, v in
            zip(('fixed', 'harmed', 'both_right', 'both_wrong'),
                (~x & z, x & ~z, x & z, ~x & ~z))}


def score(y, a, b, mask):
    pred = np.where(mask, b, a)
    return dict(n=len(y), escalations=int(mask.sum()), **outcomes(y, a, b, mask),
                accuracy=float((pred == y).mean()), macro_f1=float(f1_score(y, pred, average='macro')))


def fit_router(texts, p, b, y, seed):
    idx = np.arange(len(y))
    train, tune = train_test_split(idx, test_size=.5, random_state=seed, stratify=y)
    x = observable_features(texts, p)
    router = GainRouter().fit(x[train], p.argmax(1)[train], b[train], y[train])
    return router, train, tune


def priority(router, texts, p):
    # Uniform incremental cost of one additional call. No latency assumption.
    return {'confidence': 1-p.max(1), 'gain': router.scores(observable_features(texts, p), 1.)}


def thresholds(scores, tune, target=.25):
    return {k: float(np.quantile(v[tune], 1-target, method='higher')) for k, v in scores.items()}


def evaluate(y, texts, p, b, router, limits, seed):
    a = p.argmax(1)
    masks = {'light': np.zeros(len(a), bool), 'fallback': np.ones(len(a), bool)}
    for k, s in priority(router, texts, p).items():
        masks[k] = s >= limits[k]
    rows = {k: score(y, a, b, m) for k, m in masks.items()}
    # Diagnostic random allocation at identical observed call count, without labels.
    for k in limits:
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(100):
            mask = rng.permutation(masks[k])
            vals.append(f1_score(y, np.where(mask, b, a), average='macro'))
        rows[k]['random_mean_f1'] = float(np.mean(vals))
    rows['fallback'] = {k:v for k,v in rows['fallback'].items() if k in ('n','macro_f1','accuracy')}
    rows['fallback']['escalations'] = 0
    return rows, masks


def run(args):
    cfg = json.loads(Path('configs/banking77-pilot.json').read_text())
    frame, audit = load_training(args.input, cfg)
    parts = split_training(frame, cfg)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    names = sorted(frame.label.unique())
    labels = lambda d: d.label.map(dict(zip(names, range(len(names))))).to_numpy()
    pilot, route, cal, train = (parts[k] for k in ('pilot','routing','calibration','train'))
    y = labels(pilot)
    scenarios = {'clean': pilot.text.tolist()}
    for level in (.1, .2, .3):
        scenarios[f'swap{int(level*100)}'] = [perturb(r.text, r.id, 'swap', level, 1729)[0]
                                                for r in pilot.itertuples()]
    summary = dict(scope='BANKING77 train only / exploratory / seed 42', source=audit,
                   fit_count=len(train), calibration_count=len(cal), conditions={})
    if args.pair:
        from experiments.verify_pair import load_pair
        p, b, test, provenance = load_pair(args.pair, parts, names, cfg)
        summary['models'] = provenance
    else:
        light = make_pipeline(TfidfVectorizer(), MultinomialNB(alpha=.1))
        strong = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5),
                                              min_df=3, max_features=25000),
                               baseline('tfidf-linear-svm', cfg)[-1])
        for model in (light, strong):
            model.fit(train.text, labels(train))
        t = fit_temperature(light.predict_log_proba(cal.text), labels(cal))
        def outputs(docs):
            return probabilities(light.predict_log_proba(docs), t), strong.predict(docs)
        p, b = outputs(route.text)
        test = {k: outputs(v) for k,v in scenarios.items()}
        summary.update(models=['word TF-IDF + MultinomialNB', 'character TF-IDF + LinearSVC'],
                       temperature=t)
    router, fit, tune = fit_router(route.text.tolist(), p, b, labels(route), 42)
    limits = thresholds(priority(router, route.text.tolist(), p), tune)
    summary.update(router_fit=len(fit), policy_tune=len(tune), thresholds=limits, target=.25)
    write_json(out/'router-ids.json', {k: route.id.iloc[v].tolist() for k,v in [('fit',fit),('tune',tune)]})
    records = []
    for key, docs in scenarios.items():
        pp, bb = test[key]
        rows, masks = evaluate(y, docs, pp, bb, router, limits, 42)
        summary['conditions'][key] = rows
        for i, sid in enumerate(pilot.id):
            records.append([sid,key,y[i],pp[i].argmax(),bb[i],pp[i].max(),int(masks['confidence'][i]),int(masks['gain'][i])])
        print(key, [(k,round(v['macro_f1'],4),v['escalations']) for k,v in rows.items()],flush=True)
    pd.DataFrame(records,columns=['id','condition','truth','light','fallback','confidence','confidence_route','gain_route']).to_csv(out/'decisions.csv',index=False)
    if not args.pair:
        # One input per call. Charge vectorization, calibration, route, fallback and final label.
        def invoke(k, doc):
            if k == 'fallback':
                return strong.predict([doc])[0]
            prob = probabilities(light.predict_log_proba([doc]), t)
            if k == 'gain':
                s = router.scores(observable_features([doc], prob), 1.)[0]
            elif k == 'confidence':
                s = 1-prob.max()
            if k != 'light' and s >= limits[k]:
                return strong.predict([doc])[0]
            return prob.argmax()
        timings = {k:[] for k in rows}
        rng = np.random.default_rng(42)
        for doc in scenarios['clean'][:15]:
            for k in rows:
                invoke(k,doc)
        for i in rng.permutation(len(y)):
            doc = scenarios['clean'][i]
            for k in rng.permutation(list(rows)):
                start = time.perf_counter_ns()
                pred = invoke(k,doc)
                timings[k].append((time.perf_counter_ns()-start)/1e6)
                if pred != (records[i][4] if (k=='fallback' or (k in limits and records[i][6+(k=='gain')])) else records[i][3]):
                    raise ValueError('Online and batch outputs disagree')
        write_json(out/'timings.json',timings)
        summary['warm_ms'] = {k:dict(mean=float(np.mean(a)),p50=float(np.median(a)),p95=float(np.quantile(a,.95)),
                                     p99=float(np.quantile(a,.99))) for k,a in timings.items()}
        summary['host'] = platform.platform()
    summary['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_json(out/'summary.json',summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--pair', nargs=2, metavar=('LIGHT','FALLBACK'))
    with threadpool_limits(limits=1):
        run(parser.parse_args())
