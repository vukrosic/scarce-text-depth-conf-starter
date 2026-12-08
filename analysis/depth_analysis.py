"""Best depth at a fixed number of unique tokens: tables, rules, Figure 1 and Figure 2.

    python3 analysis/depth_analysis.py

Reads runs/index_rows.jsonl (setting A, reused) and runs/new.jsonl (setting B, new runs).
Writes runs/summary.json and figs/fig1_best_depth.png, figs/fig2_fixed_params.png.

Best loss of a cell (depth, unique tokens): vertex of a parabola in log learning rate through the lowest
loss and its two neighbours; the lowest tested loss when the best rate is at the edge of the rate grid
(flagged). Best depth: the depth with the lowest cell loss; when it has neighbours on both sides, also the
vertex of a parabola in log depth through it and its two neighbours.
"""
import json, math, os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(p):
    p = os.path.join(ROOT, p)
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def vertex(xs, ys):
    """parabola through 3 points (x in log units); returns (x*, y*)."""
    (x0, x1, x2), (y0, y1, y2) = xs, ys
    d = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / d
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / d
    c = (x1 * x2 * (x1 - x2) * y0 + x2 * x0 * (x2 - x0) * y1 + x0 * x1 * (x0 - x1) * y2) / d
    if a <= 0:
        i = min(range(3), key=lambda k: ys[k]); return xs[i], ys[i]
    xv = -b / (2 * a)
    xv = min(max(xv, x0), x2)
    return xv, a * xv * xv + b * xv + c


def best_of(pts):
    """pts: list of (lr, loss). returns dict(best, lr, edge, n)."""
    pts = sorted(pts)
    i = min(range(len(pts)), key=lambda k: pts[k][1])
    if 0 < i < len(pts) - 1:
        xv, yv = vertex([math.log(pts[j][0]) for j in (i - 1, i, i + 1)], [pts[j][1] for j in (i - 1, i, i + 1)])
        return {"best": min(yv, pts[i][1]), "lr": math.exp(xv), "edge": False, "n": len(pts)}
    return {"best": pts[i][1], "lr": pts[i][0], "edge": "low" if i == 0 else "high", "n": len(pts)}


def cells(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append((r["lr"], r["val_loss"]))
    return {k: best_of(v) for k, v in g.items() if len(v) >= 2}


def best_depth(byL):
    """byL: {layers: loss}. returns dict(argmin, vertex, edge)."""
    Ls = sorted(byL)
    i = min(range(len(Ls)), key=lambda k: byL[Ls[k]])
    out = {"argmin": Ls[i], "edge": i == 0 or i == len(Ls) - 1}
    if 0 < i < len(Ls) - 1:
        xv, _ = vertex([math.log(Ls[j]) for j in (i - 1, i, i + 1)], [byL[Ls[j]] for j in (i - 1, i, i + 1)])
        out["vertex"] = round(math.exp(xv), 2)
    return out


def main():
    A = load("runs/index_rows.jsonl")
    B = [dict(r, lr=r["config"]["lr"]) for r in load("runs/new.jsonl")
         if r.get("val_loss") is not None and r.get("config", {}).get("steps") == 128]
    S = {"A": {}, "B": {}}

    # ---- setting A: width 64, depth 1/2/3/6, 488 steps x 2,048 tokens
    cA = cells([r for r in A if r["d"] == 64], lambda r: (r["layers"], r["unique_tokens"]))
    params = {}
    for r in A:
        params[(r["d"], r["layers"])] = r["params"]
    tokA = 488 * 16 * 128
    Us = sorted({u for (_, u) in cA if all((L, u) in cA for L in (1, 2, 3, 6))})
    S["A"]["unique_tokens"] = Us
    S["A"]["tokens_seen"] = tokA
    S["A"]["table"] = {str(u): {str(L): round(cA[(L, u)]["best"], 4) for L in (1, 2, 3, 6)} for u in Us}
    S["A"]["edge_lr"] = [f"L{L} U{u} {c['edge']}" for (L, u), c in cA.items() if c["edge"] and u in Us]
    S["A"]["best"] = {str(u): best_depth({L: cA[(L, u)]["best"] for L in (1, 2, 3, 6)}) for u in Us}
    S["A"]["epochs"] = {str(u): round(tokA / u, 2) for u in Us}
    S["A"]["params"] = {str(L): params[(64, L)] for L in (1, 2, 3, 6)}
    S["A"]["best_lr"] = {str(u): {str(L): round(cA[(L, u)]["lr"], 5) for L in (1, 2, 3, 6)} for u in Us}
    # gap of 6 layers over 1 layer, and of 1 layer over the best depth
    S["A"]["six_minus_one"] = {str(u): round(cA[(6, u)]["best"] - cA[(1, u)]["best"], 4) for u in Us}

    # ---- fixed parameters: 3-layer width sweep, interpolated in log total parameters
    c3 = cells([r for r in A if r["layers"] == 3], lambda r: (r["d"], r["unique_tokens"]))
    fixed = {}
    for u in Us:
        pts = sorted((params[(d, 3)], c3[(d, u)]["best"], d) for (d, uu) in c3 if uu == u and (d, 3) in params)
        row = {}
        for L in (1, 2, 6):
            P = params[(64, L)]
            for (p0, y0, d0), (p1, y1, d1) in zip(pts, pts[1:]):
                if p0 <= P <= p1 or (L == 1 and abs(P - p0) / P < 0.02):
                    t = (math.log(P) - math.log(p0)) / (math.log(p1) - math.log(p0)) if p1 > p0 else 0
                    y3 = y0 + max(0.0, min(1.0, t)) * (y1 - y0)
                    row[str(L)] = {"params": P, "loss_L": round(cA[(L, u)]["best"], 4), "loss_3_layers": round(y3, 4),
                                   "three_minus_L": round(y3 - cA[(L, u)]["best"], 4), "between_widths": [d0, d1]}
                    break
        fixed[str(u)] = row
    S["A"]["fixed_params"] = fixed
    # same comparison at equal block (non-embedding) parameters
    ne = {}
    for r in A:
        ne[(r["d"], r["layers"])] = r["nonemb_params"]
    fixed_ne = {}
    for u in Us:
        pts = sorted((ne[(d, 3)], c3[(d, u)]["best"], d) for (d, uu) in c3 if uu == u and (d, 3) in ne)
        row = {}
        for L in (1, 2, 6):
            P = ne[(64, L)]
            for (p0, y0, d0), (p1, y1, d1) in zip(pts, pts[1:]):
                if p0 <= P <= p1:
                    t = (math.log(P) - math.log(p0)) / (math.log(p1) - math.log(p0))
                    y3 = y0 + t * (y1 - y0)
                    row[str(L)] = {"block_params": P, "three_minus_L": round(y3 - cA[(L, u)]["best"], 4),
                                   "between_widths": [d0, d1]}
                    break
        fixed_ne[str(u)] = row
    S["A"]["fixed_block_params"] = fixed_ne
    S["A"]["block_params"] = {f"{d}x{L}": v for (d, L), v in sorted(ne.items())}
    S["A"]["total_params"] = {f"{d}x{L}": v for (d, L), v in sorted(params.items())}
    # 1 layer at width 64 against the best 3-layer model of any tested width
    S["A"]["one_layer_vs_best_3layer"] = {str(u): round(min(c3[(d, u)]["best"] for (d, uu) in c3 if uu == u)
                                                        - cA[(1, u)]["best"], 4) for u in Us}
    S["A"]["three_layer_widths"] = {str(u): {str(d): round(c3[(d, u)]["best"], 4) for (d, uu) in sorted(c3) if uu == u} for u in Us}

    # ---- setting B: width 32, depth 1/2/4/8/12, 128 steps x 512 tokens (new runs)
    if B:
        tokB = 128 * 8 * 64
        cB = cells(B, lambda r: (r["config"]["layers"], r["config"]["unique_tokens"]))
        LsB = sorted({L for (L, _) in cB})
        UsB = sorted({u for (_, u) in cB})
        S["B"]["tokens_seen"] = tokB
        S["B"]["layers"] = LsB
        S["B"]["unique_tokens"] = UsB
        S["B"]["epochs"] = {str(u): round(tokB / u, 2) for u in UsB}
        S["B"]["table"] = {str(u): {str(L): round(cB[(L, u)]["best"], 4) for L in LsB if (L, u) in cB} for u in UsB}
        S["B"]["edge_lr"] = [f"L{L} U{u} {c['edge']}" for (L, u), c in cB.items() if c["edge"]]
        S["B"]["best"] = {str(u): best_depth({L: cB[(L, u)]["best"] for L in LsB if (L, u) in cB}) for u in UsB
                          if sum((L, u) in cB for L in LsB) >= 3}
        S["B"]["params"] = {str(r["config"]["layers"]): r["params"] for r in B}
        S["B"]["n_runs"] = len(B)
        S["B"]["seconds_max"] = max(r.get("seconds", 0) for r in B)
    # least-squares slope of loss against log2(layers): positive means each doubling of depth costs loss
    for key in ("A", "B"):
        X = S[key]
        if X.get("table"):
            X["depth_slope"] = {}
            for u, tab in X["table"].items():
                common = [L for L in tab if key == "A" or int(L) <= 4]   # width 32: depths run at every level
                xs = [math.log2(int(L)) for L in common]; ys = [tab[L] for L in common]
                if len(xs) >= 3:
                    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                    X["depth_slope"][u] = round(sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                                                / sum((x - mx) ** 2 for x in xs), 4)
    S["rules"] = score_rules(S)
    S["n_reused"] = len(A)
    S["n_new"] = len(B)
    json.dump(S, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
    figures(S, cA, B and cB)
    for n, o in S["rules"].items():
        print(f"{o['mean']:.4f} {o['max']:.4f} {n} {o['pred']}")
    if B:
        print(json.dumps({k: S["B"][k] for k in ("table", "best", "edge_lr")}, indent=1))


BYTES_PER_TOKEN = 4.41315 / (2.51643 * math.log(2))   # from one row's loss and bits per byte (same tokenizer)
C_PUB = 0.0203 * math.log(2) * BYTES_PER_TOKEN       # 0.0203 bits per byte in nats per token
R_STAR = 15.4                                        # Muennighoff et al. 2023, repeated-data half-life


def loss_at(tab, L):
    """loss at depth L, linear in log depth between tested depths, clipped to the tested range."""
    Ls = sorted(int(k) for k in tab)
    L = min(max(L, Ls[0]), Ls[-1])
    for a, b in zip(Ls, Ls[1:]):
        if a <= L <= b:
            t = (math.log(L) - math.log(a)) / (math.log(b) - math.log(a))
            return tab[str(a)] + t * (tab[str(b)] - tab[str(a)])
    return tab[str(Ls[0])]


def score_rules(S):
    """Each rule predicts a depth for every unique-token level; score = loss at that depth minus the
    level's lowest loss (regret), averaged over levels and settings."""
    out = {}
    for key, per_layer in (("A", 53408), ("B", 13408)):
        X = S[key]
        if not X.get("table"):
            continue
        Us = [u for u in X["unique_tokens"] if str(u) in X["best"]]
        fresh_u = min(Us, key=lambda u: abs(X["epochs"][str(u)] - 1))
        f = X["table"][str(fresh_u)]
        Lf = X["best"][str(fresh_u)].get("vertex", X["best"][str(fresh_u)]["argmin"])
        Ls = sorted(int(k) for k in f)
        for u in Us:
            R = X["epochs"][str(u)]
            tab = X["table"][str(u)]
            best = min(tab.values())
            Dfrac = (1 + R_STAR * (1 - math.exp(-(R - 1) / R_STAR))) / R
            law = {L: f[str(L)] + C_PUB * ((R - 1) * per_layer * L / u) ** 1.07 for L in Ls}
            preds = {
                "fresh-data depth (Kaplan et al. 2020)": Lf,
                "effective-data shrink (Muennighoff et al. 2023)": Lf * Dfrac,
                "repeated-token cost law (2610.05591)": best_depth(law).get("vertex", best_depth(law)["argmin"]),
                "deep and thin (Liu et al. 2024)": Ls[-1],
                "20 unique tokens per parameter (Hoffmann et al. 2022)": u / 20 / per_layer,
                "always 1 layer (plain row)": Ls[0],
            }
            for name, L in preds.items():
                o = out.setdefault(name, {"regret": {}, "pred": {}})
                o["pred"][f"{key}:{u}"] = round(min(max(L, Ls[0]), Ls[-1]), 2)
                o["regret"][f"{key}:{u}"] = round(loss_at(tab, L) - best, 4)
    for name, o in out.items():
        v = list(o["regret"].values())
        o["mean"] = round(sum(v) / len(v), 4)
        o["max"] = round(max(v), 4)
    return out


def ulab(u):
    return f"{u / 1e6:.0f}M" if u > 9e5 else f"{u / 1000:.1f}k".replace(".0k", "k") if u < 1e4 else f"{round(u / 1000)}k"


def figures(S, cA, cB):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    # (a) setting A: loss above the best depth vs depth
    Us = S["A"]["unique_tokens"]
    for k, u in enumerate(Us):
        tab = S["A"]["table"][str(u)]
        Ls = sorted(int(L) for L in tab)
        y = [tab[str(L)] - min(tab.values()) for L in Ls]
        col = cmap(k / max(1, len(Us) - 1))
        ax[0].plot(Ls, y, "o-", color=col, label=f"{ulab(u)} unique ({S['A']['epochs'][str(u)]:g} ep.)")
        b = S["A"]["best"][str(u)]["argmin"]
        ax[0].plot([b], [0], "*", color=col, ms=13, mec="k", mew=0.5)
    ax[0].set_xscale("log", base=2); ax[0].set_xticks([1, 2, 3, 6]); ax[0].set_xticklabels(["1", "2", "3", "6"])
    ax[0].set_xlabel("layers"); ax[0].set_ylabel("loss above the best depth")
    ax[0].set_title("(a) width 64, 1M tokens seen", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False)
    # (b) setting B
    if S["B"].get("table"):
        UsB = S["B"]["unique_tokens"]
        for k, u in enumerate(UsB):
            tab = S["B"]["table"][str(u)]
            Ls = sorted(int(L) for L in tab)
            y = [tab[str(L)] - min(tab.values()) for L in Ls]
            col = cmap(k / max(1, len(UsB) - 1))
            ax[1].plot(Ls, y, "s-", color=col, label=f"{ulab(u)} unique ({S['B']['epochs'][str(u)]:g} ep.)")
            if str(u) in S["B"]["best"]:
                b = S["B"]["best"][str(u)]["argmin"]
                ax[1].plot([b], [0], "*", color=col, ms=13, mec="k", mew=0.5)
        ax[1].set_xscale("log", base=2); Ls = S["B"]["layers"]; ax[1].set_xticks(Ls); ax[1].set_xticklabels([str(L) for L in Ls])
        ax[1].set_xlabel("layers"); ax[1].set_ylabel("loss above the best depth")
        ax[1].set_title("(b) width 32, 66k tokens seen", fontsize=9)
        ax[1].legend(fontsize=7, frameon=False)
    # (c) loss change per doubling of layers against epochs, both settings
    for key, col, mk, lab in (("A", "#1f5fa8", "o", "width 64, 1-6 layers (a)"), ("B", "#c0392b", "s", "width 32, 1-4 layers (b)")):
        X = S[key]
        if not X.get("depth_slope"):
            continue
        us = sorted(X["depth_slope"], key=lambda u: X["epochs"][u])
        ax[2].plot([X["epochs"][u] for u in us], [X["depth_slope"][u] for u in us], mk + "-", color=col, label=lab)
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks([1, 2, 4, 8, 16]); ax[2].set_xticklabels(["1", "2", "4", "8", "16"])
    ax[2].set_xlabel("epochs (tokens seen / unique tokens)"); ax[2].set_ylabel("loss change per doubling of layers")
    ax[2].set_title("(c) above 0: fewer layers are better", fontsize=9)
    ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figs", "fig1_best_depth.png"), dpi=160)

    # Figure 2: the 3-layer width sweep against total parameters, with the width-64 depth points
    fig, ax = plt.subplots(1, len(Us), figsize=(11, 2.9), sharey=False)
    tw = S["A"]["three_layer_widths"]
    tp = S["A"]["total_params"]
    for k, u in enumerate(sorted(Us, key=lambda u: -S["A"]["epochs"][str(u)])):
        a = ax[k]
        ws = sorted(int(d) for d in tw[str(u)])
        a.plot([tp[f"{d}x3"] for d in ws], [tw[str(u)][str(d)] for d in ws], "-", color="0.55", lw=1.4,
               label="3 layers, widths 16-192")
        for d in ws:
            a.annotate(str(d), (tp[f"{d}x3"], tw[str(u)][str(d)]), fontsize=6, color="0.4",
                       xytext=(0, 4), textcoords="offset points", ha="center")
        for L, col, mk in (("1", "#1f5fa8", "o"), ("2", "#27ae60", "s"), ("6", "#c0392b", "^")):
            a.plot([tp[f"64x{L}"]], [S["A"]["table"][str(u)][L]], mk, color=col, ms=7, mec="k", mew=0.4,
                   label=f"{L} layer{'s' if L != '1' else ''}, width 64")
        a.set_xscale("log")
        ep = S["A"]["epochs"][str(u)]
        lab = f"{u / 1e6:.0f}M" if u > 9e5 else f"{u / 1000:.0f}k"
        a.set_title(f"{lab} unique tokens ({ep:g} epoch{'s' if ep != 1 else ''})", fontsize=8)
        a.set_xlabel("total parameters")
        if k == 0:
            a.set_ylabel("validation loss")
            a.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figs", "fig2_fixed_params.png"), dpi=160)


if __name__ == "__main__":
    main()
