import numpy as np


def summarize(samples):
    a = np.asarray(samples,float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or min(a)<=0:
        raise ValueError('Invalid sample')
    m = a.mean()
    se = a.std()/np.sqrt(len(a))
    return dict(n=len(a),mean=m,std=a.std(),ci95=[m-1.96*se,m+1.96*se],
                requests_per_second=1000/m,**{'p'+str(i):np.percentile(a,i) for i in (50,90,95,99)})
