"""Recompute outcomes and macro F1 from private row exports before aggregation."""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from experiments.recovery import digest


def audit(root):
    report=json.loads((root/'study.json').read_text())
    if report['script']!=digest(Path('experiments/v4.py')) or report['official_test'] or len(report['conditions'])!=55:
        raise ValueError('Study provenance mismatch')
    with np.load(root/'clean.npz') as z:
        ids,y=z['ids'],z['truth']
    if len(set(ids))!=len(ids) or len(ids)!=1001:
        raise ValueError('Invalid IDs')
    for key,row in report['conditions'].items():
        with np.load(root/(key+'.npz')) as z:
            np.testing.assert_array_equal(ids,z['ids'])
            np.testing.assert_array_equal(y,z['truth'])
            np.testing.assert_allclose(z['q'].sum(1),1)
            for k,s in row['policies'].items():
                mask=z[k]
                pred=np.where(mask,z['second'],z['first'])
                np.testing.assert_allclose(f1_score(y,pred,average='macro'),s['macro_f1'])
                np.testing.assert_allclose((pred==y).mean(),s['accuracy'])
                if 'fixed' in s:
                    a,b=z['first']==y,z['second']==y
                    np.testing.assert_equal([s[n] for n in ('fixed','harmed','both_right','both_wrong')],
                                            [int((v&mask).sum()) for v in (~a&b,a&~b,a&b,~a&~b)])
                    np.testing.assert_equal(mask.sum(),s['escalations'])
        if 'timing' in row:
            with np.load(root/(key+'-timing.npz')) as t:
                for k,s in row['timing']['methods'].items():
                    np.testing.assert_allclose(t[k][:,0].mean(),s['mean'])
    print('Verified',len(report['conditions']),'conditions')


if __name__=='__main__':
    audit(Path(sys.argv[1]))
