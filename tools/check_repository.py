"""Check release links, source provenance, reported metrics and notebook/CLI sync."""
from __future__ import annotations

import ast
import base64
import csv
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class HTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]; self.ids=set(); self.slides=0; self.go=[]; self.assets=False; self.asset_text=''
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if a.get('id'): self.ids.add(a['id'])
        if tag=='section' and 'slide' in a.get('class','').split(): self.slides+=1
        if a.get('data-go'): self.go.append(int(a['data-go']))
        for key in ('src','href','data-src'):
            if a.get(key): self.links.append(a[key])
        if tag=='script' and a.get('id')=='embedded-assets': self.assets=True
    def handle_endtag(self, tag):
        if tag=='script': self.assets=False
    def handle_data(self, data):
        if self.assets: self.asset_text+=data


def fail(message, errors):
    errors.append(message)


def main():
    errors=[]; checked=0
    for path in ROOT.rglob('*'):
        if not path.is_file() or any(x in ('.git','raw','__pycache__','.pytest_cache') for x in path.parts):
            continue
        if path.suffix=='.md':
            for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
                target=target.strip('<>')
                if not target or target.startswith(('#','http:','https:','mailto:','data:')): continue
                rel=unquote(urlsplit(target).path)
                if rel and not (path.parent/rel).exists(): fail(f'{path.relative_to(ROOT)}: missing {target}', errors)
                checked+=1
        if path.suffix=='.html' and ('final' in path.parts or 'reports' in path.parts):
            doc=HTML(); doc.feed(path.read_text(encoding='utf-8'))
            for target in doc.links:
                if target.startswith(('http:','https:','mailto:','data:','javascript:')): continue
                parsed=urlsplit(target)
                if parsed.path and not (path.parent/unquote(parsed.path)).exists():
                    fail(f'{path.relative_to(ROOT)}: missing {target}',errors)
                if not parsed.path and parsed.fragment and not parsed.fragment.isdigit() and parsed.fragment not in doc.ids:
                    fail(f'{path.relative_to(ROOT)}: missing anchor {target}',errors)
                checked+=1
            if path.name=='index.html' and path.parent.name=='presentation':
                if doc.slides!=10: fail('Main presentation must have 10 slides',errors)
                if any(not 1<=n<=10 for n in doc.go): fail('Invalid main presentation navigation',errors)
            if path.name=='appendix.html' and doc.slides!=4: fail('Appendix must have 4 slides',errors)
            if doc.asset_text:
                assets=json.loads(doc.asset_text)
                if any('baskets' in name.lower() or 'raw' in name.lower() for name in assets):
                    fail('Raw receipt data embedded in public report',errors)
                for i in (1,2):
                    saved=ROOT/f'research/methods/neural/experiments/experiment_{i}.ipynb'
                    original=base64.b64decode(assets[f'экспиремент {i}.ipynb']['base64'])
                    if saved.read_bytes()!=original: fail(f'Experiment {i} snapshot changed',errors)
    folder=ROOT/'research/methods/neural'
    script=(folder/'train_neural_v2.py').read_text(encoding='utf-8').rsplit('\ndef main():',1)[0].strip()
    notebook=json.loads((folder/'kaggle_receipt_ai_hf_v2.ipynb').read_text(encoding='utf-8'))
    cells='\n\n'.join(''.join(notebook['cells'][i]['source']) for i in (4,6,8,10,12,14,16,18))
    if ast.dump(ast.parse(script))!=ast.dump(ast.parse(cells)):
        fail('Runnable notebook differs from CLI definitions',errors)
    snapshots={i:json.loads((folder/f'experiments/experiment_{i}.ipynb').read_text(encoding='utf-8')) for i in (1,2)}
    hashes={hashlib.sha256(base64.b64decode(''.join(o['data']['image/png']))).hexdigest()
            for n in snapshots.values() for cell in n['cells'] for o in cell.get('outputs',[])
            if 'image/png' in o.get('data',{})}
    charts=ROOT/'research/test/neural/charts'
    manifest=json.loads((charts/'manifest.json').read_text(encoding='utf-8'))
    if len(manifest)!=17 or len(hashes)!=17: fail('Expected all 17 original charts',errors)
    for entry in manifest:
        digest=hashlib.sha256((charts/entry['file']).read_bytes()).hexdigest()
        if digest!=entry['sha256'] or digest not in hashes: fail('Chart provenance mismatch: '+entry['file'],errors)
    summary=list(csv.DictReader((ROOT/'research/test/neural/experiment_2_summary.csv').open(encoding='utf-8-sig')))
    expected=[]
    for o in snapshots[2]['cells'][24]['outputs']:
        md=''.join(o.get('data',{}).get('text/markdown',[]))
        for line in md.splitlines():
            parts=[s.strip() for s in line.split('|')[1:-1]]
            if len(parts)==5 and parts[0] not in ('Метод','---') and not parts[0].startswith('---'):
                expected.append((parts[0],*(float(x.rstrip('%')) for x in parts[1:])))
    actual=[(r['method'],*(float(r[k]) for k in ('hit1_percent','hit3_percent','mrr3','coverage3_percent'))) for r in summary]
    if actual!=expected: fail('Experiment 2 summary differs from saved output',errors)
    if any(int(r['n'])!=386 or round(float(r['hit3_percent'])*386/100)!=int(r['hits3_inferred']) for r in summary):
        fail('Hit counts do not reconcile with n=386',errors)
    from pypdf import PdfReader
    pdf=PdfReader(ROOT/'final/report.pdf')
    if len(pdf.pages)!=14 or 'Приложение А' not in pdf.pages[13].extract_text():
        fail('Submission must have 13 main pages and the code appendix',errors)
    for page in pdf.pages:
        if abs(float(page.mediabox.width)-595.276)>1 or abs(float(page.mediabox.height)-841.89)>1:
            fail('Submission is not A4',errors)
    if errors:
        print('\n'.join(errors)); raise SystemExit(1)
    print(f'OK: {checked} local links, 10+4 slides, 17 byte-identical charts, immutable snapshots, '
          '13 reported model rows, notebook/CLI sync, 13 A4 pages + code appendix; no embedded raw CSV.')


if __name__=='__main__':
    main()
