"""Validate exported pilot logits before comparing separately trained encoders."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from src.transformerbench.calibration import probabilities, fit_temperature
from src.transformerbench.data import split_manifest
from experiments.train_transformer_pilot import MODELS


def aligned(arrays, split, part, key, width):
    ids = arrays[split + '_ids']
    x = arrays[key]
    if not np.array_equal(ids, part.id.to_numpy(dtype=str)):
        raise ValueError('ID/order mismatch: ' + key)
    if x.shape != (len(part), width) or not np.isfinite(x).all():
        raise ValueError('Invalid logits: ' + key)
    return x


def load_pair(paths, parts, names, cfg):
    predictions, provenance = [], []
    digest = hashlib.sha256(Path('configs/banking77-pilot.json').read_bytes()).hexdigest()
    for folder, model in zip(paths, MODELS, strict=True):
        root = Path(folder)
        run = json.loads((root/'run-config.json').read_text())
        report = json.loads((root/'summary.json').read_text())
        if (run['model'] != model or run['dataset_sha256'] != cfg['sha256'] or
                run['split_config_sha256'] != digest or run['seed'] != cfg['seed'] or
                not re.fullmatch('[0-9a-f]{40}',run['revision']) or report['run_config'] != run or
                report['official_test_evaluated'] is not False or len(report['epoch_losses']) != run['epochs']):
            raise ValueError('Unexpected model, training status, seed or provenance')
        if json.loads((root/'split-manifest.json').read_text()) != split_manifest(parts):
            raise ValueError('Partition manifest mismatch')
        with np.load(root/'logits.npz',allow_pickle=False) as z:
            if list(z['class_names']) != names:
                raise ValueError('Class order mismatch')
            def read(split, suffix=''):
                return aligned(z, split, parts[split], split+suffix+'_logits', len(names))
            y = parts['calibration'].label.map(dict(zip(names,range(len(names))))).to_numpy()
            t = fit_temperature(read('calibration'), y)
            if not np.isclose(t, report['temperature']):
                raise ValueError('Calibration disagreement')
            arrays = dict(routing=read('routing'), clean=read('pilot'))
            for i in [10,20,30]:
                arrays['swap'+str(i)] = read('pilot','_swap_'+str(i/100))
            predictions.append({k: probabilities(v,t) for k,v in arrays.items()})
            provenance.append(dict(model=model, revision=run['revision'],temperature=t,
                                   logits_sha256=hashlib.sha256((root/'logits.npz').read_bytes()).hexdigest()))
    first, second = predictions
    return first['routing'], second['routing'].argmax(1), {
        k:(first[k], second[k].argmax(1)) for k in first if k != 'routing'}, provenance
