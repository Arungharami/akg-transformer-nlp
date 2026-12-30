"""Release only aggregates and a small demonstration vocabulary for authored examples."""
import json
import sys
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from src.transformerbench.data import load_training,split_training
from experiments.audit_v4 import audit

examples=['My card was declined at the store','How do I reset my PIN','My transfer has not arrived','Where is my replacement card']


def export(root,source):
    audit(root)
    cfg=json.loads(Path('configs/banking77-pilot.json').read_text())
    parts=split_training(load_training(source,cfg)[0],cfg)
    vec=TfidfVectorizer().fit(parts['train'].text)
    study=json.loads((root/'study.json').read_text())
    study['examples']=[dict(text=s,tokens=[[t,vec.vocabulary_.get(t)] for t in vec.build_analyzer()(s)]) for s in examples]
    Path('results/pilot/v4/study.json').write_text(json.dumps(study,separators=(',',':'),default=int)+'\n')


if __name__=='__main__':
    export(Path(sys.argv[1]),sys.argv[2])
