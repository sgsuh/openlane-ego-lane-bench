#!/usr/bin/env python3
"""Compare the detector's gate probability (debug wrong_probability) with the Python model on a --debug run.

  python3 tools/gate/check.py output/val_x/validation output/train_x/gate.json
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as gf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", type=Path, help="Directory with <segment>.jsonl predictions of a --debug run")
    ap.add_argument("model", type=Path)
    a = ap.parse_args()
    m = json.load(open(a.model))
    n = differ = 0
    worst = 0.0
    for f in sorted(a.pred.glob("*.jsonl")):
        lines = [json.loads(l) for l in open(f)]
        for i, s, v in gf.segment_rows(lines):
            py = gf.probability(v, m)
            cc = lines[i]["debug"][s]["wrong_probability"]
            n += 1
            worst = max(worst, abs(py - cc))
            differ += (py > m["threshold"]) != (cc > m["threshold"])
    print(f"{n} lanes reported before the gate, max |python - detector| {worst:.1e}, decisions differ {differ}")
    sys.exit(1 if differ > n * 1e-3 else 0)


if __name__ == "__main__":
    main()
