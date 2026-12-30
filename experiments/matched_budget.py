"""Post hoc diagnostic. Same number of calls for all rules, batch information required."""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from experiments.run_banking77_pilot import paired_bootstrap
from experiments.recovery import write


def run(root):
    results={}
    for source in sorted(root.glob('*.npz')):
        if 'timing' in source.name:
            continue
        with np.load(source) as z:
            y,a,b=z['truth'],z['first'],z['second']
            scores={'four':z['q'][:,1]-z['q'][:,2],'confidence':1-z['first_confidence']}
            result={}
            for k in {250,int(z['four'].sum())}:
                preds={}
                rows={}
                for name,score in scores.items():
                    mask=np.zeros(len(y),bool)
                    mask[np.argsort(-score,kind='stable')[:k]]=True
                    preds[name]=np.where(mask,b,a)
                    rows[name]=dict(macro_f1=float(f1_score(y,preds[name],average='macro')),
                                    fixed=int((mask&(a!=y)&(b==y)).sum()),harmed=int((mask&(a==y)&(b!=y)).sum()))
                if source.stem in ('repeat30','clean') and k==250:
                    rows['interval']=paired_bootstrap(y,preds['confidence'],preds['four'],77,1000,42)
                    rows['interval']['contrast']='four minus confidence, fixed 250 calls'
                result[str(k)]=rows
            results[source.stem]=result
    write(root/'matched.json',results)


if __name__=='__main__':
    run(Path(sys.argv[1]))
