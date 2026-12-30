"""Offline cascade replay primitives. Measured model costs must come from deployment profiling."""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score


def observable_features(texts, probs):
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or len(texts) != len(p) or not np.isfinite(p).all() or p.shape[1] < 2 or np.any(p<0) or not np.allclose(p.sum(1),1):
        raise ValueError("Invalid light-model probabilities")
    ordered=np.sort(p,axis=1)
    entropy=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)
    lexical=[]
    for t in texts:
        n=max(1,len(t))
        words=t.split()
        lexical.append([np.log1p(n),np.log1p(len(words)),
                        sum(not c.isalnum() and not c.isspace() for c in t)/n,
                        sum(c.isupper() for c in t)/n,
                        sum(a==b for a,b in zip(t,t[1:]))/n])
    return np.column_stack([p.max(1),ordered[:,-1]-ordered[:,-2],entropy,np.asarray(lexical)])


class GainRouter:
    """Learn conditional net correctness gain on routing-fit rows, never test labels.

    Target = correct(strong) - correct(light), so escalation can be harmful.
    Ridge is a simple exploratory baseline, not a claimed novel algorithm.
    """
    def __init__(self, alpha=1.0):
        self.model=Ridge(alpha=alpha)

    def fit(self, features, light_pred, strong_pred, labels):
        light,strong,y=map(np.asarray,(light_pred,strong_pred,labels))
        if light.shape != y.shape or strong.shape != y.shape or y.ndim != 1 or len(features)!=len(y):
            raise ValueError("Unaligned router fit arrays")
        target=(strong==y).astype(float)-(light==y).astype(float)
        self.model.fit(features,target)
        return self

    def scores(self, features, fallback_ms):
        delta=self.model.predict(features)
        cost=np.broadcast_to(np.asarray(fallback_ms,dtype=float),delta.shape)
        if not np.isfinite(cost).all() or (cost<=0).any():
            raise ValueError("Fallback cost must be positive")
        return delta/cost


@dataclass(frozen=True)
class Policy:
    threshold: float
    budget_ms: float


def replay(light, strong, priority, base_ms, fallback_ms, policy, can_reside=True):
    """Full-coverage offline replay, with prospective per-item budget check.

    Cost vectors must include the relevant routing overhead. This is not live timing.
    No actual labels are consumed for replay.
    """
    a,b,s=map(np.asarray,(light,strong,priority))
    if a.ndim!=1 or b.shape!=a.shape or s.shape!=a.shape or len(a)==0:
        raise ValueError("Unaligned replay arrays")
    base=np.broadcast_to(np.asarray(base_ms,dtype=float),a.shape)
    extra=np.broadcast_to(np.asarray(fallback_ms,dtype=float),a.shape)
    feasible=np.broadcast_to(np.asarray(can_reside,dtype=bool),a.shape)
    if not np.isfinite(s).all() or not np.isfinite(base).all() or not np.isfinite(extra).all() or (base<0).any() or (extra<=0).any() or policy.budget_ms<=0:
        raise ValueError("Invalid score/cost/budget")
    route=(s>=policy.threshold)&((base+extra)<=policy.budget_ms)&feasible
    cost=base+route*extra
    return np.where(route,b,a),route,cost


def select_threshold(light,strong,priority,labels,base_ms,fallback_ms,*,budget_ms,margin,classes,can_reside=True):
    """Tune on routing-validation only; return None if no candidate is feasible.

    Primary full-coverage criterion: macro-F1 no worse than static strong minus margin,
    and empirical replay P95 below budget. Never tune on evaluation holdout.
    """
    y=np.asarray(labels)
    if margin<0 or y.shape!=np.asarray(light).shape:
        raise ValueError("Invalid margin or label shape")
    f1=lambda p:f1_score(y,p,labels=classes,average="macro",zero_division=0)
    target=f1(strong)-margin
    best=None
    scores=np.asarray(priority,dtype=float)
    thresholds=np.unique(np.r_[np.nextafter(scores.max(),np.inf),np.quantile(scores,np.linspace(0,1,101))])
    for threshold in thresholds:
        policy=Policy(float(threshold),budget_ms)
        pred,route,cost=replay(light,strong,scores,base_ms,fallback_ms,policy,can_reside)
        quality=f1(pred)
        if quality>=target and np.quantile(cost,.95)<=budget_ms:
            record=(float(cost.mean()),-quality,float(route.mean()),policy)
            if best is None or record[:3]<best[:3]:
                best=record
    return None if best is None else best[3]
