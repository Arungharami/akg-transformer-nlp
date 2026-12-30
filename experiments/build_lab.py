import json
from pathlib import Path

root = Path('results/pilot/v3')
html = Path('website/lab.html').read_text()
for key, filename in [('__DATA__','summary'),('__CI__','intervals')]:
    data = json.loads((root / (filename+'.json')).read_text())
    html = html.replace(key,json.dumps(data,allow_nan=False).replace('<',r'\u003c'))
Path('website/index.html').write_text(html)
