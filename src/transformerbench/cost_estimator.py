import numpy as np


def conditional(base, overhead, mask, incremental):
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.ndim!=1 or not len(mask):
        raise ValueError('Boolean decisions required')
    a,h,b = [np.broadcast_to(np.asarray(x,float),mask.shape) for x in (base,overhead,incremental)]
    if not np.isfinite([a,h,b]).all() or (a<0).any() or (h<0).any() or (b<=0).any():
        raise ValueError('Invalid costs')
    return float(np.mean(a+h+mask*b))
