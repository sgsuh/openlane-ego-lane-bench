#!/usr/bin/env python3
"""Fit the output gate on the rows of a training split run and report it on a validation split run.
Both runs need gate_rows.pkl (collect.py). Logistic regression (Newton's method, L2 1e-2) on standardized inputs
(log of the LOG features, missing values filled with the training median); the threshold is chosen on the training
split only (highest training F1 on a 0.05 grid, or --threshold). Writes the model as JSON for write_header.py.

  python3 tools/gate/train.py output/train_x output/val_x --out output/train_x/gate.json
"""
import argparse, json, pickle, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as gf


def load(run):
    d = pickle.load(open(run / "gate_rows.pkl", "rb"))
    return d["rows"], d["fn"]


def scores(rows, fn, prob, thresholds):
    out = np.array([r["outcome"] for r in rows])
    tp0, fp0 = (out == "tp").sum(), (out != "tp").sum()
    res = []
    for t in thresholds:
        cut = prob > t
        ctp = (cut & (out == "tp")).sum()
        tp, fp, fn_t = tp0 - ctp, fp0 - (cut & (out != "tp")).sum(), fn + ctp
        P, R = tp / (tp + fp), tp / (tp + fn_t)
        res.append((t, cut.sum(), ctp, P, R, 2 * P * R / (P + R)))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train", type=Path)
    ap.add_argument("validation", type=Path, nargs="?")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threshold", type=float, help="Fixed threshold instead of the best training F1")
    ap.add_argument("--l2", type=float, default=1e-2)
    a = ap.parse_args()

    rows, fn = load(a.train)
    feats = gf.FEATURES
    median = [float(np.nanmedian([np.nan if r[k] is None else r[k] for r in rows])) for k in feats]
    X = np.array([[(np.log(abs(v) + 1e-6) if k in gf.LOG else float(v))
                   for k, f in zip(feats, median) for v in [f if r[k] is None else r[k]]] for r in rows])
    y = np.array([r["outcome"] != "tp" for r in rows], float)
    mean, std = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + a.l2 * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + a.l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    model = dict(features=feats, log=[k in gf.LOG for k in feats], median=median, mean=mean.tolist(),
                 std=std.tolist(), weights=w[:-1].tolist(), bias=float(w[-1]), training_run=str(a.train))

    grid = [round(t, 2) for t in np.arange(0.5, 0.951, 0.05)]
    report = {}
    for name, run in (("training", a.train), ("validation", a.validation)):
        if run is None:
            continue
        rs, f = (rows, fn) if run == a.train else load(run)
        prob = np.array([gf.probability(r, model) for r in rs])
        report[name] = scores(rs, f, prob, [1.0] + grid)
    best = max(report["training"][1:], key=lambda x: x[5])[0]
    model["threshold"] = a.threshold if a.threshold is not None else best
    json.dump(model, open(a.out, "w"), indent=1)

    for name, res in report.items():
        print(f"{name}: no gate P {res[0][3]:.3f} R {res[0][4]:.3f} F1 {res[0][5]:.3f}")
        for t, n, ctp, P, R, F in res[1:]:
            mark = " <-" if t == model["threshold"] else ""
            print(f"  t {t:.2f} gated {n:6d} (tp {ctp:5d})  P {P:.3f} R {R:.3f} F1 {F:.3f}{mark}")
    std_w = sorted(zip(feats, w[:-1]), key=lambda kv: -abs(kv[1]))
    print("standardized weights:", ", ".join(f"{k} {v:+.2f}" for k, v in std_w))
    print(f"threshold {model['threshold']:.2f} -> {a.out}")


if __name__ == "__main__":
    main()
