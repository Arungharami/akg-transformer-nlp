"""Validate saved decisions and estimate paired, stratified uncertainty within one seed."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.run_banking77_pilot import paired_bootstrap, write_json


def check(root):
    path = Path(root)
    summary = json.loads((path/'summary.json').read_text())
    data = pd.read_csv(path/'decisions.csv')
    clean = data[data.condition == 'clean']
    if clean.id.duplicated().any() or len(clean) != 1001:
        raise ValueError('Expected 1001 unique pilot records')
    result = {}
    for key, methods in summary['conditions'].items():
        d = data[data.condition == key]
        if not d[['id','truth']].reset_index(drop=True).equals(clean[['id','truth']].reset_index(drop=True)):
            raise ValueError('Unpaired examples')
        y = d.truth.to_numpy()
        pred = {}
        for name in ('gain','confidence'):
            s = methods[name]
            mask = d[name+'_route'].to_numpy(dtype=bool)
            pred[name] = np.where(mask,d.fallback,d.light)
            if (sum(s[k] for k in ['fixed','harmed','both_right','both_wrong']) != mask.sum()
                or mask.sum() != s['escalations'] or
                (pred[name]==y).sum()-(d.light==y).sum() != s['fixed']-s['harmed']):
                raise ValueError('Decision accounting mismatch')
        result[key] = {}
        for ref in ['confidence','fallback']:
            base = pred[ref] if ref in pred else d.fallback.to_numpy()
            v = paired_bootstrap(y,base,pred['gain'],77,1000,42)
            v['contrast'] = 'gain minus '+ref
            if not np.isclose(v['estimate'],methods['gain']['macro_f1']-methods[ref]['macro_f1']):
                raise ValueError('Inconsistent macro F1')
            result[key][ref] = v
    write_json(path/'intervals.json',result)


if __name__ == '__main__':
    check(sys.argv[1])
