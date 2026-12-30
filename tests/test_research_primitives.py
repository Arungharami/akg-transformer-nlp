import unittest
import numpy as np
import pandas as pd
from src.transformerbench.data import split_training, normalized
from src.transformerbench.calibration import fit_temperature, probabilities, metrics
from src.transformerbench.robustness import perturb
from src.transformerbench.routing import GainRouter, Policy, replay, select_threshold, observable_features


class TestResearchPrimitives(unittest.TestCase):
    def test_splits_disjoint_reproducible(self):
        d=pd.DataFrame({"id":[str(i) for i in range(200)],"group":[str(i) for i in range(200)],
                        "label":[str(i%4) for i in range(200)]})
        c={"fractions":{"train":.65,"calibration":.15,"routing":.1,"pilot":.1},"split_seed":42}
        a,b=split_training(d,c),split_training(d,c)
        self.assertEqual(set(a),set(b))
        for k in a:
            self.assertEqual(a[k].id.tolist(),b[k].id.tolist())
        self.assertEqual(pd.concat(a.values()).group.nunique(),len(d))
        self.assertEqual(normalized("  HeLLo\tWORLD  "),"hello world")

    def test_calibration(self):
        logits=np.array([[5.,0.],[5.,0.],[0.,5.],[0.,5.]])
        y=np.array([0,1,1,0])
        t=fit_temperature(logits,y)
        self.assertGreater(t,0)
        new=metrics(probabilities(logits,t),y)
        old=metrics(probabilities(logits),y)
        self.assertLessEqual(new["nll"],old["nll"]+1e-12)
        self.assertTrue(np.allclose(probabilities(logits,t).sum(1),1))

    def test_ece_and_brier_perfect(self):
        a=metrics(np.eye(2),np.array([0,1]))
        self.assertEqual(a["ece"],0)
        self.assertEqual(a["brier_multiclass"],0)
        self.assertEqual(a["aurc_step"],0)

    def test_corruptions_deterministic_and_clean(self):
        s="beautiful garden wonderful mountain"
        self.assertEqual(perturb(s,"0","swap",.5,3),perturb(s,"0","swap",.5,3))
        self.assertEqual(perturb(s,"0","case",0,3)[0],s)
        a=perturb(s,"0","swap",1,3)
        self.assertEqual(len(a[0]),len(s))
        self.assertGreater(a[1]["modified_words"],0)
        self.assertLessEqual(a[1]["modified_words"],a[1]["eligible_words"])

    def test_replay_counts_both_models_and_residency(self):
        pred,route,cost=replay([0,0,0],[1,1,1],[1.,1.,0.],[2,2,2],[5,10,5],Policy(.5,8),[True,True,False])
        np.testing.assert_array_equal(route,[True,False,False])
        np.testing.assert_array_equal(pred,[1,0,0])
        np.testing.assert_array_equal(cost,[7,2,2])

    def test_infeasible_threshold(self):
        self.assertIsNone(select_threshold([0,0],[1,1],[1,2],[1,1],2,5,budget_ms=2,margin=0,classes=[0,1]))

    def test_gain_router_negative_escalation(self):
        p=np.array([[.9,.1],[.51,.49],[.2,.8],[.4,.6]])
        x=observable_features(["ok","long text","bad","yes"],p)
        r=GainRouter().fit(x,[0,0,1,1],[1,1,0,0],[0,1,1,0])
        self.assertEqual(r.scores(x,4).shape,(4,))

if __name__=="__main__":
    unittest.main()
