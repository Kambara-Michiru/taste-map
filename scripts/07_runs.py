"""学習の回数（何回やり直して合わせるか）と、学習の進み方（学習曲線）を測る。
  python scripts/07_runs.py  → experiments/02_runs/results.json

- 安定性：全部のデータで、別々に R 回ずつ学習した2つの地図を比べ、郷土料理側の食材の「近い10食材」が何割同じか。
- 当てる力：04 の evaluate() と同じ問題（郷土料理の2割を隠し、料理から抜いた食材を当てる）。3通りの分け方の平均。
- 学習曲線：1周（epoch）ごとの損失、当てる力、安定性。学習の設定は本番（04 の epochs=10）と同じ。"""
import importlib, json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
T = importlib.import_module("04_train_map")
OUT = T.ROOT / "experiments/02_runs"
R_LIST, MAX_R, EPOCHS, SPLITS = [1, 2, 3, 5, 10], 10, 10, (0, 1, 2)


def topk_overlap(X, Y, k=10):
    """2つの地図で、各食材の近いk食材が何割同じか"""
    def top(Z):
        Z = T.unit(Z); S = Z @ Z.T; np.fill_diagonal(S, -9)
        return np.argsort(-S, 1)[:, :k]
    a, b = top(X), top(Y)
    return float(np.mean([len(set(p) & set(q)) / k for p, q in zip(a, b)]))


def questions(seed, by):
    """04 の evaluate() と同じ分け方と問題"""
    ds = sorted(by)
    order = np.random.default_rng(seed).permutation(len(ds)); cut = len(ds) // 5
    test, tr = [by[ds[i]] for i in order[:cut]], [by[ds[i]] for i in order[cut:]]
    jp, cnt = T.npmi_pairs(tr)
    cand = sorted({x for p in jp for x in p}); ci = {x: i for i, x in enumerate(cand)}
    Q = [([ci[x] for x in s if x in ci and x != t], ci[t]) for s in test for t in s if t in ci and len([x for x in s if x in ci]) >= 3]
    rare = np.array([cnt[x] for x in cand], float) < 30
    return jp, cand, Q, rare


def score(names, E, cand, Q, rare):
    """[hit@10, 順位の中央値, 珍しい食材の hit@10, 珍しい食材の順位の中央値]"""
    ix = {n: i for i, n in enumerate(names)}
    known = np.array([x in ix for x in cand]); V = np.zeros((len(cand), E.shape[1]))
    V[known] = T.unit(E[[ix[x] for x, k in zip(cand, known) if k]])
    sim = V @ V.T; r = []
    for rest, t in Q:
        s = sim[rest].mean(0); s[rest] = -1e9
        r.append((s > s[t]).sum() + ((s == s[t]).sum() - 1) / 2 + 1)
    r = np.array(r); rr = np.array([rare[t] for _, t in Q])
    return [float((r <= 10).mean()), float(np.median(r)), float((r[rr] <= 10).mean()), float(np.median(r[rr]))]


def main():
    t0 = time.time()
    world, chem, by, _ = T.load()
    res = {"settings": {"R": R_LIST, "epochs": EPOCHS, "splits": list(SPLITS), "dim": 64}}

    # 1) 当てる力：分け方ごとに10回学習し、先頭の R 回を合わせる。1回目ごとに学習曲線も取る
    acc = defaultdict(list); curve_acc = defaultdict(list)
    for sp in SPLITS:
        jp, cand, Q, rare = questions(sp, by)
        L = {"world": world, "jp": jp, "chem": chem}
        runs = []
        for i in range(MAX_R):
            hist = []
            cb = (lambda ep, n, v, loss, h=hist: h.append(score(n, v, cand, Q, rare)))
            names, E = T.train(L, sp * 10 + i, epochs=EPOCHS, on_epoch=cb)
            runs.append(T.unit(E)); curve_acc[sp].append(hist)
            print(f"[当てる力] 分け方{sp} {i + 1}/{MAX_R}  {time.time() - t0:.0f}秒", flush=True)
        for R in R_LIST:
            acc[R].append(score(names, np.concatenate(runs[:R], 1), cand, Q, rare))
    res["accuracy"] = {"columns": ["hit@10", "median_rank", "rare_hit@10", "rare_median_rank"],
                       "by_R": {R: {"mean": np.mean(v, 0).tolist(), "per_split": v} for R, v in acc.items()},
                       "curve_per_epoch": {sp: v for sp, v in curve_acc.items()}}

    # 2) 安定性：全部のデータで A 組・B 組を10回ずつ学習。1周ごとの、郷土料理側の食材のベクトルも残す
    L = {"world": world, "jp": T.npmi_pairs(list(by.values()))[0], "chem": chem}
    snaps = {"A": [], "B": []}; loss = {"A": [], "B": []}; show = None
    for g, base in (("A", 0), ("B", 100)):
        for i in range(MAX_R):
            s, l = [], []
            def cb(ep, n, v, lo, s=s, l=l):
                nonlocal show
                if show is None:
                    show = [k for k, x in enumerate(n) if x.startswith("jp:")]
                s.append(T.unit(v)[show]); l.append(lo)
            T.train(L, base + i, epochs=EPOCHS, on_epoch=cb)
            snaps[g].append(s); loss[g].append(l)
            print(f"[安定性] {g}組 {i + 1}/{MAX_R}  {time.time() - t0:.0f}秒", flush=True)
    stab = {}
    for R in R_LIST:
        # 重ならない組み合わせを全部比べる（R=1 なら10組、R=5 なら2組、R=10 なら1組）
        vals = [topk_overlap(np.concatenate([snaps["A"][j][-1] for j in range(k * R, k * R + R)], 1),
                             np.concatenate([snaps["B"][j][-1] for j in range(k * R, k * R + R)], 1)) for k in range(MAX_R // R)]
        stab[R] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n_pairs": len(vals)}
    # 1周ごとの安定性（1回どうし10組の平均、5回どうし2組の平均）
    stab_curve = {R: [float(np.mean([topk_overlap(np.concatenate([snaps["A"][j][e] for j in range(k * R, k * R + R)], 1),
                                                  np.concatenate([snaps["B"][j][e] for j in range(k * R, k * R + R)], 1)) for k in range(MAX_R // R)]))
                      for e in range(EPOCHS)] for R in (1, 5)}
    res["stability"] = {"n_ingredients": len(show), "by_R": stab, "curve_per_epoch": stab_curve}
    res["loss_per_epoch"] = loss["A"] + loss["B"]
    res["seconds"] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({"accuracy": {R: v["mean"] for R, v in res["accuracy"]["by_R"].items()}, "stability": stab}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
