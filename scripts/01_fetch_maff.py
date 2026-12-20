"""農水省「うちの郷土料理」のページを1秒に1件ずつ取得し、data/raw/maff_html に置く。
途中で止めても、取得済みのページは飛ばして再開する。標準ライブラリだけで動く。"""
import re, time, urllib.request
from pathlib import Path

BASE = "https://www.maff.go.jp/j/keikaku/syokubunka/k_ryouri/"
OUT = Path(__file__).resolve().parent.parent / "data/raw/maff_html"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; personal-research)"})
    for n in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            err = e
            time.sleep(5 * (n + 1))
        finally:
            time.sleep(1)
    print("失敗", url, err, flush=True)
    return None


top = get(BASE + "index.html")
areas = sorted(set(re.findall(r"search_menu/area/([a-z]+)\.html", top)))
print("都道府県ページ", len(areas), flush=True)
slugs = set()
for a in areas:
    html = get(f"{BASE}search_menu/area/{a}.html")
    found = set(re.findall(r'menu/([\w\-]+)\.html"', html or ""))
    print(a, len(found), flush=True)
    slugs |= found - {"index"}
print("料理ページ", len(slugs), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
for i, s in enumerate(sorted(slugs), 1):
    f = OUT / f"{s}.html"
    if not f.exists() and (html := get(f"{BASE}search_menu/menu/{s}.html")):
        f.write_text(html)
    if i % 200 == 0:
        print(i, "件目", flush=True)
print("完了", len(list(OUT.glob("*.html"))), flush=True)
