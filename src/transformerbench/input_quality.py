"""Deterministic, paired perturbations. Denominator is eligible units within family."""
import hashlib
import random
import re
from .robustness import perturb

FAMILIES = ('swap','case','typo','delete','repeat','punctuation','space','drop','truncate')


def corrupt(text, sid, kind, level, seed=1729):
    if kind not in FAMILIES or not 0 <= level <= 1:
        raise ValueError("Invalid corruption")
    if kind in ('swap','case'):
        out, stats = perturb(text,sid,kind,level,seed)
        return out, stats['modified_words'], stats['eligible_words']
    rng = random.Random(hashlib.sha256(f'{seed}|{sid}|{kind}'.encode()).digest())
    pattern = r'\s+' if kind=='space' else r'\S+' if kind in ('drop','truncate') else '[a-zA-Z]'
    spans = list(re.finditer(pattern,text))
    if kind != 'truncate':
        rng.shuffle(spans)
    else:
        spans.reverse()
    n = round(level*len(spans))
    for m in sorted(spans[:n],key=lambda m:-m.start()):
        c = m.group()
        change = {'space':'','drop':'','truncate':'','repeat':c+c,'punctuation':c+'!',
                  'typo':rng.choice('abcdefghijklmnopqrstuvwxyz'.replace(c.lower(),'')),'delete':''}
        text = text[:m.start()]+change[kind]+text[m.end():]
    return text,n,len(spans)
