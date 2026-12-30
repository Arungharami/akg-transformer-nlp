from math import isfinite
from .decision_explanation import trace


def decide(gain,harm,threshold,base,extra,budget,resident=True,selective=False,penalty=0.):
    if (not all(map(isfinite,(gain,harm,threshold,base,extra,budget,penalty))) or
        min(gain,harm,base,penalty)<0 or gain+harm>1 or min(extra,budget)<=0):
        raise ValueError('Invalid probabilities or resource constraint')
    net = gain-harm
    if base>budget:
        return trace('abstain','base exceeds budget',net,0)
    if net-penalty*extra/budget<threshold:
        return trace('accept','below utility threshold',net,base)
    if not resident or base+extra>budget:
        return trace('abstain' if selective else 'accept','resource constraint',net,base)
    return trace('escalate','feasible gain',net,base+extra)
