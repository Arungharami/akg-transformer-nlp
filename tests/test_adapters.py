import unittest
import pandas as pd
from src.transformerbench.datasets import partition,prepare


class OptionalTasks(unittest.TestCase):
    def test_closed_without_terms_or_pin(self):
        for key in ('ag_news','imdb'):
            for pin in ('main','a'*40):
                with self.assertRaises(ValueError):
                    prepare(key,pin,{},{})

    def test_fixture(self):
        cfg={'split_seed':42,'fractions':dict(train=.65,calibration=.15,routing=.10,pilot=.10)}
        for key,k in [('imdb',2),('ag_news',4)]:
            rows=pd.DataFrame(dict(id=range(401),text=['row '+str(i) for i in range(400)]+['ROW 0'],
                                   label=[i%k for i in range(401)]))
            parts,report=partition(rows,key,'fixture',{},cfg)
            self.assertEqual(report['retained'],400)
            self.assertTrue(all(frame.label.nunique()==k for frame in parts.values()))
            self.assertEqual(len(set(pd.concat(parts.values()).group)),400)
