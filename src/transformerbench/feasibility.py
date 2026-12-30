from math import isfinite


def break_even(first,overhead,extra,reference):
    if not all(map(isfinite,(first,overhead,extra,reference))) or min(first,overhead)<0 or min(extra,reference)<=0:
        raise ValueError('Invalid latency profile')
    return (reference-first-overhead)/extra
