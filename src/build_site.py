"""Assemble the website from the template and the shared scorer.

site/index.html  - page body only (the claude.ai artifact host adds the document skeleton)
docs/index.html  - complete HTML document for GitHub Pages (Settings > Pages > branch main, folder /docs)
"""
import os, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = open(os.path.join(ROOT, "site", "index.template.html")).read()
s = open(os.path.join(ROOT, "site", "scorer.js")).read()
assert "/*__SCORER__*/" in t
page = t.replace("/*__SCORER__*/", s)
open(os.path.join(ROOT, "site", "index.html"), "w").write(page)

cut = page.index('<header class="tape">')
head, body = page[:cut], page[cut:]
doc = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
       '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
       '<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}'
       'body{margin:0;font-size:14px}img{max-width:100%}[hidden]{display:none!important}</style>\n'
       + head + '\n</head>\n<body>\n' + body + '\n</body>\n</html>\n')
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
open(os.path.join(ROOT, "docs", "index.html"), "w").write(doc)
shutil.copy(os.path.join(ROOT, "site", "site-data.json"), os.path.join(ROOT, "docs", "site-data.json"))
open(os.path.join(ROOT, "docs", ".nojekyll"), "w").write("")
print("site/index.html and docs/index.html built")
