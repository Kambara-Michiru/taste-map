"""江戸料理レシピデータセット（CODH、CC BY-SA 4.0）の食材と調味料を data/processed/edo_tamago.csv に保存する。"""
import csv, html, re, time, urllib.request
from pathlib import Path

BASE = "http://codh.rois.ac.jp/edo-cooking/tamago-hyakuchin/recipe/"
OUT = Path(__file__).resolve().parent.parent / "data/processed/edo_tamago.csv"


def get(url):
    time.sleep(1)
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


ids = sorted(set(re.findall(r"\b(\d{3})\.html", get(BASE))))
rows = []
for i in ids:
    url = f"{BASE}{i}.html.ja"
    t = get(url)
    cell = lambda k: (m := re.search(rf"<th>{k}</th>\s*<td>(.*?)</td>", t, re.S)) and html.unescape(re.sub("<[^>]+>", "", m[1])).strip() or ""
    name = re.search(r'<div class="content_head">.*?<h2>(.*?)</h2>', t, re.S)
    rows.append([i, html.unescape(name[1]) if name else "", cell("主な食材"), cell("調味料"), cell("主な調理法"), url])
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "name", "ingredients", "seasonings", "methods", "url"])
    w.writerows(rows)
print(len(rows), "品。食材あり", sum(bool(r[2]) for r in rows))
