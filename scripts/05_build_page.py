"""学習した地図から、1つのファイルで動く画面 app/map.html を作る。実行: python scripts/05_build_page.py"""
import base64, csv, importlib, json, re
from collections import defaultdict
from itertools import combinations
import numpy as np
import umap

T = importlib.import_module("04_train_map")
d = np.load(T.EX / "embedding.npz"); names = list(d["names"])
ja = dict(re.findall(r"([^\s=]+)=(.+?)(?=\s+[^\s=]+=|$)", (T.ROOT / "data/hub_names_ja.txt").read_text().split("\n", 1)[1].strip()))
count = {"jp:" + r["name"]: int(r["dishes"]) for r in T.read(T.PR / "jp_ingredient_counts.csv")}
bridge = {"jp:" + r["name"]: r["flavorgraph_name"] for r in T.read(T.PR / "bridge_jp_flavorgraph.csv")}
world, chem, by, _ = T.load()
# 描くもの: 郷土料理3品以上の食材、対応表にある食材、訳のある世界の食材
keep = [i for i, n in enumerate(names) if count.get(n, 0) >= 3 or n in bridge or (n[:3] == "fg:" and n[3:] in ja)]
ix = {names[i]: k for k, i in enumerate(keep)}
V = T.unit(d["vec"][keep])
xy = umap.UMAP(n_neighbors=12, min_dist=0.35, metric="cosine", random_state=7).fit_transform(V)
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0)).max()
nodes = []
for k, i in enumerate(keep):
    n = names[i]
    kind = "w" if n[:3] == "fg:" else "b" if bridge.get(n) else "j"
    nodes.append([ja[n[3:]] if kind == "w" else n[3:], kind, count.get(n, 0), round(float(xy[k, 0]), 4), round(float(xy[k, 1]), 4)])
wl = [[ix[a], ix[b], round(s, 2)] for (a, b), s in world.items() if a in ix and b in ix]
info = {r["dish_id"]: r for r in T.read(T.PR / "maff_dishes.csv")}
pair = defaultdict(list)
for did, s in by.items():
    for a, b in combinations(sorted(ix[x] for x in s if x in ix), 2):
        pair[a, b].append(did)
used = sorted({x for v in pair.values() for x in v[:3]}); di = {x: i for i, x in enumerate(used)}
jl = [[a, b, len(v), [di[x] for x in v[:3]]] for (a, b), v in pair.items()]
data = {"nodes": nodes, "dim": V.shape[1], "vec": base64.b64encode(np.round(V / np.abs(V).max() * 127).astype(np.int8).tobytes()).decode(),
        "world": wl, "jp": jl, "dishes": [[info[x]["name"], info[x]["pref"], info[x]["url"]] for x in used]}
out = (T.ROOT / "app/template.html").read_text().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
(T.ROOT / "app/map.html").write_text(out)
(T.ROOT / "app/data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))  # 紹介ページ（index.html）が読む
print(f"食材 {len(nodes)}（" + "、".join(f"{k} {sum(n[1] == k for n in nodes)}" for k in "jbw") + f"）、{len(out) // 1024} KB、同じ名前 {len(nodes) - len({n[0] for n in nodes})}")
