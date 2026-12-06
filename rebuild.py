"""Recover source text locally, replay the recorded edits, and verify the published scores."""
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urljoin
from html import unescape
import hashlib, csv, json, re, unicodedata, shutil
import pypdfium2 as pdf
from lxml import html
from pypdf import PdfReader
import numpy as np
from analyze import run, read, write
from lexical import compare
from scorer import REVISION
from chart import figure

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'local' / 'inputs'
ARCHIVE = 'https://www.iitk.ac.in/doms/mtech-alumni'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def fetch(url, filename):
    path = CACHE / filename
    if not path.exists():
        request = Request(url, headers={'User-Agent':'Mozilla/5.0 (academic replication)'})
        with urlopen(request, timeout=90) as response:
            data = response.read()
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    return path

def verify(data, expected, label):
    if sha(data) != expected:
        raise ValueError(f'{label} differs from the original study input. Consult the source notes or use the score-level notebook.')

def norm(text):
    text = unicodedata.normalize('NFKC', text)
    return '\n'.join(re.sub(r'[^\S\n]+', ' ', line).strip() for line in text.splitlines() if line.strip())

def cv_rows():
    index = fetch(ARCHIVE, 'archive.html').read_text(encoding='utf8', errors='replace')
    urls = [urljoin(ARCHIVE, unescape(x).replace(' ', '%20')).replace('/docs/mtech/', '/docs/students/mtech/') for x in re.findall(r'href=["\']([^"\']+)', index)]
    lookup = {sha(url.encode()):url for url in urls}
    rows = []
    for item in read(ROOT / 'cv_fingerprints.csv'):
        rid = item['Resume_ID']
        local = CACHE / f'{rid}.pdf'
        if not local.exists():
            url = lookup.get(item['source_url_sha256'])
            if not url:
                raise ValueError(f'The university index no longer lists the original link for {rid}.')
            local = fetch(url, local.name)
        verify(local.read_bytes(), item['source_pdf_sha256'], rid)
        with pdf.PdfDocument(local) as doc:
            text = norm('\n'.join(page.get_textpage().get_text_bounded() for page in doc))
        lines = text.splitlines()
        first = next(i for i,line in enumerate(lines[:18]) if re.match(r'^(academic (?:detail|qualif)|education(?:al)?(?:\s|$)|year (?:degree|qualification)|internship\b)',line,re.I))
        lines = [l for l in lines[first:] if sha(l.upper().encode()) != item['repeat_header_sha256']]
        if item['line_numbered'] == 'yes':
            lines = [re.sub(r'(?:^|\s)\d{1,2}$','',l) for l in lines]
        text = '\n'.join(l for l in lines if l.strip() and not re.search(r'@|(?:\+91[\s-]*\d)|linkedin\.com|gmail\.com|github\.com/|(?:https?://)|\b\d{10}\b',l,re.I))
        verify(text.encode(), item['original_text_sha256'], rid+' scoring text')
        rows.append(dict(Resume_ID=rid, Original=text))
    return rows

def job_text(jid, path):
    flat = lambda s: ' '.join(s.split())
    if jid in ['J1', 'J3']:
        pages = PdfReader(path).pages
        text = flat(' '.join(page.extract_text() for page in (pages[2:4] if jid=='J1' else pages)))
        if jid=='J1': return text[text.index('Role Objective'):text.index('Location:')]
        return text[text.index('As a Profile'):text.index('Why Join Us')]
    tree = html.fromstring(path.read_bytes())
    if jid=='J5':
        card = next(el for el in tree.xpath('//div[@class="card"]') if 'seeking enthusiastic Fresher graduates' in el.text_content() and 'platform' in el.text_content())
        text = flat(' '.join(card.itertext()))
        return text[:text.index('About Company')]
    schema = json.loads(tree.xpath('//script[@type="application/ld+json"]/text()')[0])
    text = flat(norm(' '.join(html.fromstring(schema['description']).itertext())))
    if jid=='J2': return text[text.index('ABOUT THE ROLE'):]
    return text[text.index('Develop and apply'):text.lower().index('how you’ll grow')]

def main():
    out = ROOT / 'local' / 'results'
    out.mkdir(parents=True, exist_ok=True)
    write(out/'originals.csv', cv_rows())
    jobs = read(ROOT/'jobs.csv')
    for j in jobs:
        jid=j['JD_ID']
        suffix = '.pdf' if jid in ['J1','J3'] else '.html'
        path = fetch(j['source_url'], jid+suffix)
        j['scored_text'] = j['title']+'. '+job_text(jid, path)
        verify(j['scored_text'].encode(), j['text_sha256'], jid)
    write(out/'job_postings.csv', jobs)
    shutil.copyfile(ROOT/'baseline_groups.csv',out/'baseline_groups.csv')
    modeldir = CACHE/'model'
    for fname, expected in json.loads((ROOT/'model_hashes.json').read_text()).items():
        path=fetch(f'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}/{fname}', 'model/'+Path(fname).name)
        verify(path.read_bytes(), expected, fname)
    run(out,modeldir,json.loads((ROOT/'edits.json').read_text(encoding='utf8')))
    compare(out)
    for f,cols in [('scores.csv',['match_score']),('candidate_results.csv',['rank_before','rank_after','change']),('gap_results.csv',['before','after']),('keyword_check.csv',['change'])]:
        ref, got = read(ROOT/f),read(out/f)
        assert len(ref)==len(got)
        for a,b in zip(ref,got):
            for col in cols: np.testing.assert_allclose(float(a[col]),float(b[col]),rtol=0,atol=.001)
    figure(out,out/'score-change.png')
    print('Verified 250 semantic scores, both rankings, both gaps and the secondary keyword check.')

if __name__=='__main__':
    main()

