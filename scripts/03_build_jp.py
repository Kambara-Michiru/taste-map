"""郷土料理のページから食材だけを取り出し、表記をそろえて表にする。
出力: maff_dishes.csv（料理）、maff_ingredients.csv（料理×食材）、jp_ingredient_counts.csv、jp_pairs.csv（NPMI）"""
import csv, html, math, re, unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data/raw/maff_html", ROOT / "data/processed"
URL = "https://www.maff.go.jp/j/keikaku/syokubunka/k_ryouri/search_menu/menu/"
alias, fg_name = {}, {}
for line in (ROOT / "data/aliases.txt").read_text().splitlines():
    if line and not line.startswith("#"):
        name, en, raws = (x.strip() for x in line.split("|"))
        alias.update({r: "" if name == "-" else name for r in raws.split()})
        fg_name[name] = en
text = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", " ", s))).strip()


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"【[^】]*】|\[[^\]]*\]|<[^>]*>|〈[^〉]*〉|《[^》]*》", "", s)
    s = re.sub(r"\([^)]*\)?", "", s)
    s = re.sub(r"^[\sA-Za-z0-9・●○◎☆★※＊*◆■□▲△◇〇:]+", "", s)
    s = re.split(r"[、,/／]|または|又は|もしくは", s)[0]
    s = re.sub(r"\s+", "", s)
    return alias.get(s, s)


dishes, pairs_in = [], []
for f in sorted(RAW.glob("*.html")):
    t = f.read_text()
    title = text((re.search(r"<title>(.*?)</title>", t, re.S) or [0, ""])[1])
    name, _, pref = title.split("|")[0].strip().rpartition(" ")
    m = re.search(r'<ul class="menu_material.*?(?=<h2|<div class="sub_navi)', t, re.S)
    raws = [text(x) for x in re.findall(r'<ul class="list">\s*<li>(.*?)</li>', m[0], re.S)] if m else []
    got = []
    for r in raws:
        n = norm(r)
        if n:
            pairs_in.append([f.stem, r, n])
            got.append(n)
    dishes.append([f.stem, name or pref, pref if name else "", len(set(got)), URL + f.name])

by = {}
for d, _, n in pairs_in:
    by.setdefault(d, set()).add(n)
c = Counter(n for s in by.values() for n in s)
p = Counter(x for s in by.values() for x in combinations(sorted(s), 2))
N = len(by)
rows = []
for (a, b), k in p.items():
    if k >= 2:
        pmi = math.log(k * N / (c[a] * c[b]))
        rows.append([a, b, k, round(pmi / -math.log(k / N), 4)])


def save(name, head, data):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(data)


save("maff_dishes.csv", ["dish_id", "name", "pref", "n_ingredients", "url"], dishes)
save("maff_ingredients.csv", ["dish_id", "raw", "name"], pairs_in)
save("jp_ingredient_counts.csv", ["name", "dishes"], c.most_common())
save("jp_pairs.csv", ["a", "b", "dishes", "npmi"], sorted(rows, key=lambda r: -r[3]))
fg = {r["name"]: r["node_id"] for r in csv.DictReader((ROOT / "data/raw/flavorgraph/nodes_191120.csv").open())}
deg = Counter()
for r in csv.DictReader((ROOT / "data/raw/flavorgraph/edges_191120.csv").open()):
    if r["edge_type"] == "ingr-ingr":
        deg.update([r["id_1"], r["id_2"]])
jp_deg = Counter(x for r in rows for x in r[:2])
missing = [e for e in fg_name.values() if e and e not in fg]
if missing:
    print("FlavorGraph に無い名前:", missing)
save("bridge_jp_flavorgraph.csv", ["name", "flavorgraph_name", "dishes", "jp_links", "flavorgraph_links"],
     [[n, e if e in fg else "", c[n], jp_deg[n], deg[fg[e]] if e in fg else 0] for n, e in fg_name.items() if n != "-"])
print(f"料理 {len(dishes)}（材料あり {N}）、食材 {len(c)}（2品以上 {sum(v > 1 for v in c.values())}）、組み合わせ {len(rows)}")
