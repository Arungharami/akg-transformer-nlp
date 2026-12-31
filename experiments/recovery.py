"""Local trusted runs only. Publish complete, hashed generations via atomic rename."""
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
        return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))
    tmp.replace(path)


def identity(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def status(root, state):
    write(root/'state.json', {'state': state})


def checkpoint(root, save, step, config):
    path = root/f'step-{step:09}.pt'
    tmp = path.with_suffix('.tmp')
    save(tmp)
    tmp.replace(path)
    write(path.with_suffix('.json'), dict(sha256=digest(path), run=identity(config)))
    status(root, 'CHECKPOINTED')
    for old in generations(root, config)[2:]:
        old.unlink()
        old.with_suffix('.json').unlink()


def generations(root, config):
    valid = []
    for path in sorted(root.glob('step-*.pt'), reverse=True):
        try:
            meta = json.loads(path.with_suffix('.json').read_text())
            if meta == dict(sha256=digest(path), run=identity(config)):
                valid.append(path)
        except (OSError, ValueError):
            continue
    return valid


def inventory(root):
    files = [root/k for k in ('summary.json','logits.npz','split-manifest.json','run-config.json',
                             'model/config.json','model/tokenizer_config.json')]
    if not list((root/'model').glob('*.safetensors')):
        raise ValueError('Missing weights')
    files.extend(p for p in (root/'model').rglob('*') if p.is_file())
    return {str(p.relative_to(root)): digest(p) for p in set(files)}


def complete(root, config):
    try:
        return (json.loads((root/'run-config.json').read_text()) == config and
                json.loads((root/'manifest.json').read_text()) == inventory(root))
    except (OSError, ValueError):
        return False
