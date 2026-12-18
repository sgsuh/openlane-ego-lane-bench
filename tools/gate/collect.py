#!/usr/bin/env python3
"""Collect the output gate training rows of a --debug run: the inputs of every lane reported before the gate and
its benchmark outcome without the gate (tp, fp or mismatch), plus the FN count without the gate as evaluate.py
counts it (a mismatch is both a false positive and a false negative).
Writes <run>/gate_rows.pkl. Run from the repository root.

  python3 tools/gate/collect.py output/train_x --split training
"""
import argparse, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
import features as gf

GRID = np.arange(10.0, 40.0 + 1e-6, 1.0)


class EvalArgs:  # evaluate.py defaults
    min_quality = 2
    min_samples = 5
    match_threshold = 0.5


def collect_segment(job):
    path, label_dir = job
    lines = [gf.ungate(json.loads(l)) for l in open(path)]
    outcome, fn = {}, 0
    for i, p in enumerate(lines):
        label = json.load(open(label_dir / path.stem / f"{p['timestamp']}.json"))
        for r in ev.evaluate_frame(p, label, GRID, EvalArgs):
            outcome[(i, r["side"])] = r["outcome"]
            fn += r["outcome"] in ("fn", "mismatch")
    rows = [dict(seg=path.stem, i=i, side=s, outcome=outcome[(i, s)], **v) for i, s, v in gf.segment_rows(lines)]
    return rows, fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--split", choices=["training", "validation"], default="validation")
    ap.add_argument("--data-root", type=Path, default=Path("/data/openlane"))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    label_dir = ev.label_directory(a.data_root, a.split)
    files = sorted((a.run / a.split).glob("*.jsonl"))
    with Pool(a.jobs) as pool:
        parts = pool.map(collect_segment, [(f, label_dir) for f in files])
    rows = [r for rs, _ in parts for r in rs]
    fn = sum(n for _, n in parts)
    pickle.dump(dict(split=a.split, rows=rows, fn=fn), open(a.run / "gate_rows.pkl", "wb"))
    count = {k: sum(r["outcome"] == k for r in rows) for k in ("tp", "fp", "mismatch")}
    print(f"{a.run}: {len(files)} segments, {len(rows)} reported lanes before the gate {count}, fn {fn}")


if __name__ == "__main__":
    main()
