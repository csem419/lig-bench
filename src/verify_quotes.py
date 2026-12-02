"""Check that every Track A evidence quote appears in its source paper (alphanumeric-only comparison,
which ignores PDF extraction artifacts such as soft hyphens, line-break hyphens and spacing)."""
import json, re, sys, unicodedata, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = {'ikram2025': 'ikram2025', 'wanjari2023': 'wanjari2023', 'tao2017': 'tao2017',
         'settu2021': 'settu2021', 'wang2026': 'carbonfiber_keyboard'}
def norm(t):
    return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKC', t).lower())
txt_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'papers_txt')
cache = {k: norm(open(os.path.join(txt_dir, f'{v}.raw.txt')).read()) for k, v in FILES.items()}
missing = []
for line in open(os.path.join(ROOT, 'data', 'ligbench.jsonl')):
    it = json.loads(line)
    if it['track'] == 'A' and norm(it['evidence']) not in cache[it['source_key']]:
        missing.append(it['id'])
print('Track A quotes verified;', 'missing:', missing if missing else 'none')
