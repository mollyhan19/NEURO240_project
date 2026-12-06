"""Validate final-report figure inputs and exact numeric evidence (no inference)."""
import hashlib
import json
from pathlib import Path
import pandas as pd
from PIL import Image


def main():
    root=Path('results/report_figures')
    m=json.loads((root/'manifest.json').read_text())
    for path,digest in m['inputs'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    assert hashlib.sha256(Path('src/report_figures.py').read_bytes()).hexdigest()==m['runner_sha256']
    e=pd.read_csv(root/'manuscript_evidence.csv')
    for row in e.itertuples():
        q=pd.read_csv(row.source).query(row.selector)
        assert len(q)==1,(row.source,row.selector)
        value=float(q[row.metric].iloc[0])*row.scale
        assert abs(value-row.reported)<=row.tolerance,(row.metric,value,row.reported)
    for f in m['figures']:
        p=Path(f['png']);assert p.with_suffix('.pdf').exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==f['png_sha256']
        with Image.open(p) as im:assert im.width==2600
    refs=json.loads((root/'references.json').read_text())['references']
    assert len(refs)==18 and all(r['url'].startswith('https://') for r in refs)
    print(f'PASS: {len(e)} numeric claims, {len(m["figures"])} PNG/PDF pairs, {len(refs)} linked references; input hashes match')


if __name__=='__main__':main()
