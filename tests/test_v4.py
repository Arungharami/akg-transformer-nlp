import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import recovery as r
from src.transformerbench.gain_estimator import OutcomeRouter, targets
from src.transformerbench.inference_engine import decide
from src.transformerbench.cost_estimator import conditional
from src.transformerbench.feasibility import break_even
from src.transformerbench.policy_optimizer import choose
from src.transformerbench.resource_profiler import summarize
from src.transformerbench.input_quality import FAMILIES, corrupt


class V4(unittest.TestCase):
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for i in range(3):
                r.checkpoint(root,lambda p:p.write_text(str(i)),i,{})
            latest,backup=r.generations(root,{})
            latest.write_text('broken')
            self.assertEqual(r.generations(root,{}),[backup])
            self.assertFalse(r.generations(root,{'revision':'different'}))
            self.assertFalse(r.complete(root,{}))

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'model').mkdir()
            for path in ('run-config.json','summary.json','logits.npz','split-manifest.json',
                         'model/config.json','model/tokenizer_config.json','model/model.safetensors'):
                (root/path).write_text('{}')
            r.write(root/'manifest.json',r.inventory(root))
            self.assertTrue(r.complete(root,{}))
            (root/'logits.npz').write_text('truncated')
            self.assertFalse(r.complete(root,{}))

    def test_outcomes(self):
        a,b,y=[0,1,0,1],[0,0,1,1],[0]*4
        np.testing.assert_equal(targets(a,b,y),np.arange(4))
        x=np.eye(4)
        model=OutcomeRouter().fit(x,a,b,y)
        np.testing.assert_allclose(model.probabilities(x).sum(1),1)
        self.assertGreater(model.scores(x)[1],model.scores(x)[2])

    def test_resources(self):
        self.assertLess(break_even(2,1,1,1),0)
        self.assertEqual(conditional(1,.5,[True,False],[3,9]),3.)
        self.assertEqual(decide(.4,.1,.1,1,2,2)['action'],'accept')
        self.assertEqual(decide(.4,.1,.1,1,2,3)['action'],'escalate')
        self.assertEqual(decide(.4,.1,.1,1,2,2,selective=True)['action'],'abstain')
        self.assertEqual(summarize([1,2,3])['p50'],2)
        c=dict(mean=1,p95=2,memory_mb=1,macro_f1=.9)
        self.assertEqual(choose({'a':dict(c,adaptive=True,rate=.2,break_even=-1),'b':c},.8,2,2),'b')
        self.assertIsNone(choose({'a':c},.8,1,1))
        with self.assertRaises(ValueError):
            decide(.9,.2,.1,1,2,3)

    def test_edits(self):
        text='please replace my broken card'
        for kind in FAMILIES:
            self.assertEqual(corrupt(text,'a',kind,0)[0],text)
            a=corrupt(text,'a',kind,.3)
            self.assertEqual(a,corrupt(text,'a',kind,.3))
            self.assertLessEqual(a[1],a[2])
