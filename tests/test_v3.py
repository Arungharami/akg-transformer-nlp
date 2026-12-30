import unittest
import pandas as pd
import numpy as np
from experiments.verify_pair import aligned
from experiments.routing_study import outcomes, thresholds, score


class RoutingTests(unittest.TestCase):
    def test_partition_outcomes(self):
        y = np.zeros(4, int)
        a, b = np.array([0,0,1,1]), np.array([0,1,0,1])
        self.assertEqual(list(outcomes(y,a,b,np.ones(4,bool)).values()), [1]*4)
        self.assertEqual(score(y,a,b,np.array([False,False,True,False]))['accuracy'], .75)

    def test_tune_only(self):
        self.assertEqual(thresholds({'a':np.array([1.,2.,3.,42.])},[0,1,2])['a'],3.)

    def test_logits_guard(self):
        d = pd.DataFrame({'id':['a','b']})
        arrays = {'pilot_ids':np.array(['a','b']), 'scores':np.eye(2)}
        self.assertEqual(aligned(arrays,'pilot',d,'scores',2).shape,(2,2))
        with self.assertRaises(ValueError):
            aligned(arrays,'pilot',d,'scores',3)
        arrays['pilot_ids'] = arrays['pilot_ids'][::-1]
        with self.assertRaises(ValueError):
            aligned(arrays,'pilot',d,'scores',2)
        arrays['pilot_ids'] = arrays['pilot_ids'][::-1]
        arrays['scores'][0,0] = np.nan
        with self.assertRaises(ValueError):
            aligned(arrays,'pilot',d,'scores',2)
