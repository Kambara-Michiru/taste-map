"""味の地図を学習する。
3種類のつながり（世界のレシピ、郷土料理、香りの化合物）の上をランダムに歩き、
近くに出てきた食材どうしが近くなるよう、食材をベクトルにする（node2vec と同じ skip-gram + negative sampling）。
  python scripts/04_train_map.py --eval   郷土料理の2割を隠して精度を確かめる → experiments/01_map/eval.json
  python scripts/04_train_map.py          全部のデータで学習 → experiments/01_map/embedding.npz"""
import argparse, csv, json, math, time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
FG, PR, EX = ROOT / "data/raw/flavorgraph", ROOT / "data/processed", ROOT / "experiments/01_map"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
LAYERS = {"world": 0.1, "jp": 1.0, "chem": 0.03}  # 歩くとき、どのつながりを選びやすいか（seed 10, 11 の分け方で選んだ）

TRUST = 60  # 郷土料理でのつながりが少ない食材ほど、世界側を歩きやすくする強さ


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def npmi_pairs(dishes, min_dishes=2):
    c = Counter(n for s in dishes for n in s)
    p = Counter(x for s in dishes for x in combinations(sorted(s), 2))
    N, out = len(dishes), {}
    for (a, b), k in p.items():
        if k >= min_dishes:
            v = math.log(k * N / (c[a] * c[b])) / -math.log(k / N)
            if v > 0:
                out[a, b] = v
    return out, c


def load():
    bridge = {r["flavorgraph_name"]: r["name"] for r in read(PR / "bridge_jp_flavorgraph.csv") if r["flavorgraph_name"]}
    ids, kind = {}, {}
    for r in read(FG / "nodes_191120.csv"):
        # 郷土料理と対応する食材は "jp:名前" に1つにまとめる
        key = "jp:" + bridge[r["name"]] if r["name"] in bridge else "fg:" + r["name"]
        ids[r["node_id"]], kind[key] = key, r["node_type"]
    world, chem = {}, {}
    for r in read(FG / "edges_191120.csv"):
        e = (ids[r["id_1"]], ids[r["id_2"]])
        (world if r["edge_type"] == "ingr-ingr" else chem)[e] = float(r["score"] or 0) or 0.1
    by = defaultdict(set)
    for r in read(PR / "maff_ingredients.csv"):
        by[r["dish_id"]].add("jp:" + r["name"])
    return world, chem, dict(by), kind


class Layer:
    """1種類のつながり。重みに比例して次の食材を選ぶ"""
    def __init__(self, edges, idx):
        n, nb = len(idx), defaultdict(list)
        for (a, b), w in edges.items():
            nb[idx[a]].append((idx[b], w)); nb[idx[b]].append((idx[a], w))
        self.start, self.deg, to, cum = np.zeros(n, int), np.zeros(n, int), [], []
        for i in range(n):
            self.start[i], self.deg[i] = len(to), len(nb[i])
            s = sum(w for _, w in nb[i]); acc = 0
            for j, w in nb[i]:
                acc += w / s; to.append(j); cum.append(i + min(acc, 1 - 1e-9))
        self.to, self.cum = np.array(to, int), np.array(cum)

    def step(self, cur, rng):
        k = np.searchsorted(self.cum, cur + rng.random(len(cur)))
        return self.to[np.clip(k, self.start[cur], self.start[cur] + self.deg[cur] - 1)]


def walk(layers, probs, jp_k, starts, length, rng):
    out, cur = [starts], starts
    for _ in range(length - 1):
        p = np.stack([w * (l.deg[cur] > 0) * (l.deg[cur] / (l.deg[cur] + TRUST + 1e-9) if k == jp_k else 1)
                      for k, (l, w) in enumerate(zip(layers, probs))], 1)
        pick = (np.cumsum(p / p.sum(1, keepdims=True), 1) < rng.random((len(cur), 1))).sum(1).clip(max=len(layers) - 1)
        nxt = cur.copy()
        for k, l in enumerate(layers):
            m = (pick == k) & (l.deg[cur] > 0)
            if m.any():
                nxt[m] = l.step(cur[m], rng)
        out.append(nxt); cur = nxt
    return np.stack(out, 1)


def train(edge_layers, seed=0, dim=64, epochs=6, walks=10, length=24, window=2, neg=8, batch=32768, on_epoch=None):
    """on_epoch(ep, names, vec, loss) を渡すと、1周ごとに途中の結果を受け取れる（学習曲線用）"""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    names = sorted({x for e in edge_layers.values() for p in e for x in p})
    idx = {n: i for i, n in enumerate(names)}
    layers = [Layer(e, idx) for e in edge_layers.values()]
    probs = [LAYERS[k] for k in edge_layers]
    jp_k = list(edge_layers).index("jp") if "jp" in edge_layers else -1
    has_jp = layers[jp_k].deg > 0 if jp_k >= 0 else np.zeros(len(names), bool)
    starts = np.concatenate([np.arange(len(names))] * walks + [np.flatnonzero(has_jp)] * walks * 4)  # 数の少ない郷土料理側から多めに歩く
    emb = torch.nn.Embedding(len(names), dim).to(DEV); ctx = torch.nn.Embedding(len(names), dim).to(DEV)
    torch.nn.init.uniform_(emb.weight, -0.5 / dim, 0.5 / dim); torch.nn.init.zeros_(ctx.weight)
    opt = torch.optim.Adam([*emb.parameters(), *ctx.parameters()], lr=0.01)
    for ep in range(epochs):
        W = walk(layers, probs, jp_k, rng.permutation(starts), length, rng)
        freq = np.bincount(W.ravel(), minlength=len(names)) ** 0.75
        table = torch.tensor(rng.choice(len(names), 2_000_000, p=freq / freq.sum()), device=DEV)
        c = np.concatenate([W[:, d:].ravel() for d in range(1, window + 1)] + [W[:, :-d].ravel() for d in range(1, window + 1)])
        o = np.concatenate([W[:, :-d].ravel() for d in range(1, window + 1)] + [W[:, d:].ravel() for d in range(1, window + 1)])
        keep = rng.permutation(np.flatnonzero(c != o)); c, o = (torch.tensor(x[keep], device=DEV) for x in (c, o))
        for g in opt.param_groups:
            g["lr"] = 0.01 * (1 - ep / epochs)
        tot, steps = 0.0, 0
        for i in range(0, len(c), batch):
            v, u = emb(c[i:i + batch]), ctx(o[i:i + batch])
            ng = ctx(table[torch.randint(len(table), (len(v), neg), device=DEV)])
            loss = -(F.logsigmoid((v * u).sum(1)) + F.logsigmoid(-(ng @ v[:, :, None]).squeeze(2)).sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if steps % 50 == 0: tot += loss.item()
            steps += 1
        print(f"  epoch {ep + 1}/{epochs} loss {tot / math.ceil(steps / 50):.3f}", flush=True)
        if on_epoch: on_epoch(ep + 1, names, emb.weight.detach().cpu().numpy(), tot / math.ceil(steps / 50))
    return names, emb.weight.detach().cpu().numpy()


def unit(V):
    """平均を引いて長さを1にそろえる（全体に共通する向きを消すと、違いが見えやすい）"""
    V = V - V.mean(0)
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def train_many(edge_layers, seeds, **kw):
    """学習は毎回少し違う結果になるので、何回か学習してつなげ、偶然のぶれを減らす"""
    runs = [train(edge_layers, s, **kw) for s in seeds]
    return runs[0][0], np.concatenate([unit(E) for _, E in runs], 1)


def evaluate(seeds=(0, 1, 2)):
    """隠した料理から食材を1つ抜き、残りの食材だけで当てられるか（郷土料理の全食材から順位をつける）"""
    world, chem, by, _ = load()
    ds = sorted(by); res = defaultdict(list); n_q = []
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(len(ds)); cut = len(ds) // 5
        test, tr = [by[ds[i]] for i in order[:cut]], [by[ds[i]] for i in order[cut:]]
        jp, cnt = npmi_pairs(tr)
        cand = sorted({x for p in jp for x in p}); ci = {x: i for i, x in enumerate(cand)}
        Q = [([ci[x] for x in s if x in ci and x != t], ci[t]) for s in test for t in s if t in ci and len([x for x in s if x in ci]) >= 3]
        pop = np.array([cnt[x] for x in cand], float); pop_rank = (-pop).argsort().argsort()
        rare = pop < 30  # よく使う調味料を除いた、難しい問題
        S = {"popularity": None}
        M = np.zeros((len(cand),) * 2)
        for (a, b), v in jp.items(): M[ci[a], ci[b]] = M[ci[b], ci[a]] = v
        S["npmi"] = M
        for name, layers in {"jp": {"jp": jp}, "world+chem": {"world": world, "chem": chem}, "all": {"world": world, "jp": jp, "chem": chem}, "all x5": {"world": world, "jp": jp, "chem": chem}}.items():
            names, E = train_many(layers, range(seed * 10, seed * 10 + (5 if name == "all x5" else 1))); ix = {n: i for i, n in enumerate(names)}
            known = np.array([x in ix for x in cand]); V = np.zeros((len(cand), E.shape[1]))
            V[known] = unit(E[[ix[x] for x, k in zip(cand, known) if k]])
            S["map:" + name] = V @ V.T
        new = np.array([M[rest, t].max() == 0 for rest, t in Q])  # 学習側で、残りのどの食材とも結びついていない
        rr = np.array([rare[t] for _, t in Q])
        n_q.append([len(Q), int(rr.sum()), int((rr & new).sum()), len(cand)])
        for name, sim in S.items():
            r = []
            for rest, t in Q:
                s = pop.copy() if sim is None else sim[rest].mean(0)
                s[rest] = -1e9
                r.append((s > s[t]).sum() + ((s == s[t]).sum() - 1) / 2 + 1)
            r = np.array(r)
            res[name].append([(r <= 10).mean(), np.median(r), (r[rr] <= 10).mean(), np.median(r[rr]), np.median(r[rr & new])])
    out = {"questions_rare_rarenew_candidates": n_q, "columns": ["hit@10", "median_rank", "rare_hit@10", "rare_median_rank", "rare_new_median_rank"],
           "mean": {k: np.round(np.mean(v, 0), 3).tolist() for k, v in res.items()}, "per_seed": {k: np.round(v, 3).tolist() for k, v in res.items()}}
    EX.mkdir(parents=True, exist_ok=True)
    (EX / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("questions_rare_rarenew_candidates", "columns", "mean")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", action="store_true"); a = ap.parse_args()
    t = time.time()
    if a.eval:
        evaluate()
    else:
        world, chem, by, _ = load()
        L = {"world": world, "jp": npmi_pairs(list(by.values()))[0], "chem": chem}
        names, E = train_many(L, range(5), epochs=10)
        _, E2 = train_many(L, range(5, 10), epochs=10)
        show = [i for i, n in enumerate(names) if n.startswith("jp:")]  # 別の5回と、近い10食材がどれだけ重なるか
        top = lambda X, k: [set(r) for r in (-(X @ X.T) + 9 * np.eye(len(X))).argsort(1)[:, :k]]
        same = lambda X, Y: round(float(np.mean([len(a & b) / 10 for a, b in zip(top(unit(X[show]), 10), top(unit(Y[show]), 10))])), 3)
        stab = {"1回どうし": same(E[:, :64], E2[:, :64]), "5回どうし": same(E, E2)}
        EX.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(EX / "embedding.npz", names=np.array(names), vec=E)
        (EX / "stability.json").write_text(json.dumps(stab, ensure_ascii=False))
        print(len(names), E.shape, stab)
    print(f"{time.time() - t:.0f}秒")
