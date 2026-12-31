"""Offline software trial with a random miniature DistilBERT. No research data or weights."""
from pathlib import Path
import tempfile
from unittest.mock import patch
import json
import sys
import numpy as np


def smoke():
    import torch
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast
    import transformers
    from experiments import train_transformer_pilot as trainer, recovery
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        vocab=root/'vocab.txt'
        vocab.write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nblue\nitem\n')
        tok=DistilBertTokenizerFast(vocab_file=str(vocab))
        def fresh(*args,**kwargs):
            return DistilBertForSequenceClassification(DistilBertConfig(
                vocab_size=len(tok),dim=12,n_layers=1,n_heads=2,hidden_dim=16,num_labels=2,
                max_position_embeddings=32))
        source=root/'train.csv'
        source.write_text('text,category\n'+''.join(f'item {i} {c},{c}\n' for i in range(360)
                          for c in ('red','blue')))
        cfg=json.loads(Path('configs/banking77-pilot.json').read_text())
        cfg.update(expected_rows=720,expected_classes=2,sha256=recovery.digest(source))
        config=root/'config.json'
        recovery.write(config,cfg)
        def execute(out,resume=False):
            args=['trial','--input',str(source),'--config',str(config),'--output',str(out),
                  '--model',trainer.MODELS[0],'--revision','a'*40,'--allow-cpu','--epochs','1',
                  '--batch-size','4']
            if resume:
                args.append('--resume')
            with patch.object(sys,'argv',args),patch.object(transformers.AutoTokenizer,'from_pretrained',return_value=tok),patch.object(transformers.AutoModelForSequenceClassification,'from_pretrained',side_effect=fresh):
                trainer.main()
        a,b=root/'continuous',root/'resumed'
        execute(a)
        original=recovery.checkpoint
        def stop(*args):
            original(*args)
            raise KeyboardInterrupt
        with patch.object(recovery,'checkpoint',side_effect=stop):
            try:
                execute(b)
            except KeyboardInterrupt:
                pass
            else:
                raise AssertionError('Expected interruption')
        assert json.loads((b/'state.json').read_text())['state']=='INTERRUPTED'
        assert (b/'step-000000100.pt').exists()
        execute(b,True)
        def compare():
            with np.load(a/'logits.npz') as expected,np.load(b/'logits.npz') as actual:
                assert sorted(expected.files)==sorted(actual.files)
                for key in expected.files:
                    np.testing.assert_array_equal(expected[key],actual[key])
        compare()
        (b/'logits.npz').write_bytes(b'bad export')
        execute(b,True)
        compare()
        assert recovery.complete(b,json.loads((b/'run-config.json').read_text()))
        print('Software fixture only. Interrupted training and repaired export match uninterrupted logits.')


if __name__=='__main__':
    smoke()
