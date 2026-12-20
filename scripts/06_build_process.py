"""機械学習の5つの段階を、本物のデータで描くページ app/process.html を作る。
実行: python scripts/06_build_process.py （?step=1〜5 で1段階ずつ表示）"""
import importlib, json, re
from collections import defaultdict
import numpy as np

T = importlib.import_module("04_train_map")
ja = dict(re.findall(r"([^\s=]+)=(.+?)(?=\s+[^\s=]+=|$)", (T.ROOT / "data/hub_names_ja.txt").read_text().split("\n", 1)[1].strip()))
world, chem, by, kind = T.load()
jp = T.npmi_pairs(list(by.values()))[0]
L = {"world": world, "jp": jp, "chem": chem}
nb = {k: defaultdict(dict) for k in L}
for k, e in L.items():
    for (a, b), w in e.items():
        nb[k][a][b] = w; nb[k][b][a] = w


def name(n):
    if n.startswith("jp:"): return n[3:]
    if kind.get(n) == "ingredient": return ja.get(n[3:])
    return n[3:] if re.fullmatch(r"[A-Za-z][A-Za-z-]{2,15}", n[3:]) else None  # 長い化合物名は図に入らないので使わない


C = "jp:しょうが"
# 1. しそのまわり: それぞれのつながりで強い相手
FAMOUS = {"citral", "geraniol", "linalool", "zingiberene", "gingerol", "camphor", "eugenol", "limonene", "borneol", "myrcene", "cineole", "nerol", "curcumin", "thymol", "menthol"}  # 名前を聞いたことのある香りの成分を先に
together = defaultdict(int)
for s_ in by.values():
    if C in s_:
        for x in s_: together[x] += 1
rank = {"world": lambda b: -nb["world"][C][b], "jp": lambda b: -nb["jp"][C][b] if together[b] >= 4 else 9, "chem": lambda b: (b[3:].lower() not in FAMOUS, b.lower())}
ring = {k: [(name(b), together[b] if k == "jp" else round(nb[k][C][b], 2)) for b in sorted(nb[k][C], key=rank[k]) if name(b)][:6] for k in L}
# 2. 本物の歩き方で、しそから歩く（3種類のつながりを含み、名前のわかる食材だけの道を選ぶ）
rng = np.random.default_rng(3)
for _ in range(20000):
    cur, steps = C, []
    for _ in range(9):
        ks = [k for k in L if nb[k][cur]]
        deg = len(nb["jp"][cur])
        p = np.array([T.LAYERS[k] * (deg / (deg + T.TRUST) if k == "jp" else 1) for k in ks]); k = ks[rng.choice(len(ks), p=p / p.sum())]
        cand = list(nb[k][cur]); w = np.array([nb[k][cur][c] for c in cand])
        nxt = cand[rng.choice(len(cand), p=w / w.sum())]
        steps.append([k, nxt]); cur = nxt
    names = [name(n) for _, n in steps]
    if all(names) and len({k for k, _ in steps}) == 3 and len(set(names)) == 9 and name(C) not in names:
        break
walk = [name(C)] + names; layers = [k for k, _ in steps]
# 3. 64個の数字（1回目の学習分）
d = np.load(T.EX / "embedding.npz"); ix = {n: i for i, n in enumerate(d["names"])}
V = T.unit(d["vec"])
near = [n for n in (-(V @ V[ix[C]])).argsort() if d["names"][n].startswith("jp:") and d["names"][n] != C][:2]
keys = [C] + [d["names"][n] for n in near] + ["fg:chocolate"]
vec = {name(n): T.unit(d["vec"][:, :64])[ix[n]].round(3).tolist() for n in keys}
sim = {name(n): round(float(V[ix[C]] @ V[ix[n]]), 2) for n in keys}

out = {"ring": ring, "walk": walk, "layers": layers, "vec": vec, "sim": sim}
html = (T.ROOT / "app/process_template.html").read_text().replace("/*PROCESS*/null", json.dumps(out, ensure_ascii=False))
(T.ROOT / "app/process.html").write_text(html)
print(json.dumps({k: out[k] for k in ("ring", "walk", "layers", "sim")}, ensure_ascii=False, indent=0))
