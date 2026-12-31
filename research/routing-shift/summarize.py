"""Recompute the compact release tables from aggregate runs."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

def analyze(root):
    d=pd.read_csv(root/'budget.csv')
    c=pd.read_csv(root/'crossed.csv')
    keys=['kind','level']
    assert len(d)==48000 and len(c)==25600
    assert not d.isna().any().any() and not c.isna().any().any()
    assert not d.duplicated(keys+['split','edit','gate','budget']).any()
    assert not c.duplicated(keys+['fit','tune','edit']).any()
    assert ((d.budget==-1)|(d.budget==d.calls)).all()
    assert (d.fixed+d.harmed<=d.calls).all()
    assert d.f1.between(0,1).all() and d.f1_screened.between(0,1).all()
    g=d.groupby(keys+['budget','gate','split']).mean(numeric_only=True)
    stats=g.groupby(level=[0,1,2,3])[['calls','f1','f1_screened','fixed','harmed']].median()
    stats[['Q1','Q3']]=g.groupby(level=[0,1,2,3]).calls.quantile([.25,.75]).unstack()
    stats.to_csv(root/'results.csv',float_format='%.7f')
    diff=g.xs('full',level='gate')-g.xs('reduced',level='gate')
    diff.groupby(level=[0,1,2])[['f1','f1_screened']].median().to_csv(root/'paired.csv',float_format='%.7f')
    rows=[]
    for (kind,level),v in c.groupby(keys):
        z=v.groupby(['fit','tune']).calls.mean().unstack().values
        assert z.shape==(40,40)
        centered=z-z.mean()
        a=centered.mean(1)[:,None]
        b=centered.mean(0)[None,:]
        fractions=np.array([np.mean(q*q) for q in (a,b,centered-a-b)])/np.var(z)
        np.testing.assert_allclose(fractions.sum(),1.)
        rows.append([kind,level,z.std(),*fractions])
    pd.DataFrame(rows,columns='kind level sd fit tune interaction'.split()).to_csv(root/'variation.csv',index=False,float_format='%.7f')

if __name__=='__main__':
    analyze(Path(sys.argv[1]))
