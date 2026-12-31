import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def targets(a,b,y):
    a,b,y = map(np.asarray,(a,b,y))
    if a.shape != b.shape or b.shape != y.shape or y.ndim != 1:
        raise ValueError('Misaligned outcomes')
    # both right, correction, harm, both wrong
    return (a!=y).astype(int)+2*(b!=y)


class OutcomeRouter:
    def fit(self,x,a,b,y):
        self.model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        self.model.fit(x,targets(a,b,y))
        return self

    def probabilities(self,x):
        out = np.zeros((len(x),4))
        out[:,self.model.classes_] = self.model.predict_proba(x)
        return out

    def scores(self,x):
        q = self.probabilities(x)
        return q[:,1]-q[:,2]
