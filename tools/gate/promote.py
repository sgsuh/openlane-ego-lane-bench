#!/usr/bin/env python3
"""Held-back lane model (include/promote_model.h): rows, fit, header and check.

A held-back lane has a valid fit but is not reported because of the smoothed score (score lag), the kalman init
frame, or the smoothed output view range below 14 m. LaneDetector::promoteHeldBackLanes reports it with its tracked
curve and the view range fitted in this frame (at most 20 m) when the model finds it likely correct. Only the
output changes, so a --debug run with --promote off gives the training rows of this model and of the output gate.

  # rows: every held-back lane with a fitted view range >= 14 m, scored as if reported -> <run>/promote_rows.pkl
  python3 tools/gate/promote.py collect output/train_x --split training
  python3 tools/gate/promote.py collect output/val_x
  # fit on training; prints F1 by threshold on both runs (with the run's own output as the base)
  python3 tools/gate/promote.py train output/train_x output/val_x --out output/train_x/promote.json --threshold 0.5
  python3 tools/gate/promote.py header output/train_x/promote.json --note "<commit>, seed 0" > include/promote_model.h
  # detector against the Python model (a --debug run with --promote off)
  python3 tools/gate/promote.py check output/val_x output/train_x/promote.json
"""
import argparse, copy, json, math, pickle, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
import features as gf
from write_header import literal, array

GRID = np.arange(10.0, 40.0 + 1e-6, 1.0)
SCORE_Q2 = 25.0        # LaneDetector::promote_score_threshold_
MIN_VIEW_RANGE = 14.0  # LaneDetector::min_reliable_view_range_
MAX_VIEW_RANGE = 20.0  # LaneDetector::max_promoted_view_range_


class EvalArgs:  # evaluate.py defaults
    min_quality = 2
    min_samples = 5
    match_threshold = 0.5


# Order and names must match PromoteFeature in include/promote_model.h
FEATURES = {"view_range": "kPromoteViewRange", "fit_view_range": "kPromoteFitViewRange",
            "out_view_range": "kPromoteOutViewRange", "abs_c1": "kPromoteAbsHeading",
            "abs_c2": "kPromoteAbsCurvature", "offset30_minus_12": "kPromoteFarBend", "offset12": "kPromoteOffset12",
            "num_lane_feature": "kPromoteLaneFeatures", "num_detected_feature": "kPromoteDetectedFeatures",
            "num_inliers": "kPromoteInliers", "inlier_ratio": "kPromoteInlierRatio", "raw_score": "kPromoteRawScore",
            "score": "kPromoteScore", "speed": "kPromoteSpeed", "other_reported": "kPromoteOtherReported",
            "err_c0": "kPromoteOffsetError", "err_c1": "kPromoteHeadingError", "cand_run": "kPromoteHeldFrames",
            "since_reported": "kPromoteFramesSinceReported", "detection_mode": "kPromoteDetectionMode",
            "parallel": "kPromoteParallel", "st5a": "kPromoteScoreLag", "st5c": "kPromoteKalmanInit",
            "st5d": "kPromoteShortViewRange"}
NAMES = list(FEATURES)
LOG = {"view_range", "fit_view_range", "out_view_range", "abs_c1", "abs_c2", "offset30_minus_12",
       "num_lane_feature", "num_detected_feature", "num_inliers", "speed", "err_c0", "err_c1", "cand_run",
       "since_reported"}


def stage(p, side):
    """Held-back stage of a side as promoteHeldBackLanes decides it: 'a' score lag, 'c' kalman init, 'd' view range."""
    dbg, d, q = p["debug"], p["debug"][side], p[side]
    if not (dbg["start_detection"] and dbg["speed_gate"] and d["num_detected_feature"] > 0 and d["valid"]):
        return None
    if gf.gated(p, side):
        return None
    if q["quality"] == 1 and d["score"] >= SCORE_Q2 and q["view_range"] < MIN_VIEW_RANGE:
        return "d"
    if q["quality"] < 2:
        e = d["prediction_error"]
        if abs(e[0] - 1.0) < 1e-6 and abs(e[3] - 1.0) < 1e-6:
            return "c"
        if d["raw_score"] >= SCORE_Q2:
            return "a"
    return None


def promoted_curve(p, side):
    """Tracked curve shifted to the marking center as the detector reports it (0.05 m, double marking 0.15 m)."""
    c = list(p["debug"][side]["track_curve"])
    c[3] += (1 if side == "left" else -1) * (0.15 if p[side]["dual"] else 0.05)
    return c


def segment_rows(lines):
    """Yield (frame index, side, input dict) for every candidate, as promoteHeldBackLanes computes the inputs."""
    held = {"left": 0, "right": 0}
    since = {"left": 99, "right": 99}
    for i, p in enumerate(lines):
        for s, o in (("left", "right"), ("right", "left")):
            if gf.promoted(p, s):
                raise SystemExit("run with --promote off: promoted lanes hide their held-back state")
            since[s] = 0 if p[s]["quality"] >= 2 else since[s] + 1
            st = stage(p, s)
            held[s] = held[s] + 1 if st else 0
            d = p["debug"][s]
            if not st or d["view_range"] < MIN_VIEW_RANGE:
                continue
            c = promoted_curve(p, s)
            e = d["prediction_error"]
            yield i, s, dict(
                view_range=d["view_range"], fit_view_range=d["view_range"], out_view_range=p[s]["view_range"],
                abs_c1=abs(c[2]), abs_c2=abs(c[1]),
                offset30_minus_12=abs(gf.curve_y(c, 30.0) - gf.curve_y(c, 12.0) - 18 * c[2]),
                offset12=(1 if s == "left" else -1) * gf.curve_y(c, 12.0),
                num_lane_feature=d["num_lane_feature"], num_detected_feature=d["num_detected_feature"],
                num_inliers=d["num_inliers"], inlier_ratio=d["inlier_ratio"], raw_score=d["raw_score"],
                score=d["score"], speed=p["vehicle_speed"], other_reported=int(p[o]["quality"] >= 2),
                err_c0=abs(e[3]), err_c1=abs(e[2]), cand_run=held[s], since_reported=since[s],
                detection_mode=int(p["debug"]["detection_mode"]), parallel=int(p["debug"]["parallel"]),
                st5a=int(st == "a"), st5c=int(st == "c"), st5d=int(st == "d"))


def collect_segment(job):
    path, label_dir = job
    lines = [json.loads(l) for l in open(path)]
    rows = []
    for i, s, v in segment_rows(lines):
        p = copy.deepcopy(lines[i])
        p[s].update(quality=2, view_range=min(v["view_range"], MAX_VIEW_RANGE), curve=promoted_curve(p, s))
        label = json.load(open(label_dir / path.stem / f"{p['timestamp']}.json"))
        outcome = next(r["outcome"] for r in ev.evaluate_frame(p, label, GRID, EvalArgs) if r["side"] == s)
        rows.append(dict(seg=path.stem, i=i, side=s, outcome=outcome, **v))
    return rows


def transform(rows, model):
    X = np.array([[float(r[k]) for k in NAMES] for r in rows])
    for j, k in enumerate(NAMES):
        if k in LOG:
            X[:, j] = np.log(np.abs(X[:, j]) + 1e-6)
    return X if model is None else (X - np.array(model["mean"])) / np.array(model["std"])


def probability(rows, model):
    z = transform(rows, model) @ np.array(model["weights"]) + model["bias"]
    return 1 / (1 + np.exp(-z))


def load(run):
    d = pickle.load(open(Path(run) / "promote_rows.pkl", "rb"))
    return d["rows"], d["base"]


def cmd_collect(a):
    label_dir = ev.label_directory(a.data_root, a.split)
    files = sorted((a.run / a.split).glob("*.jsonl"))
    with Pool(a.jobs) as pool:
        rows = [r for rs in pool.map(collect_segment, [(f, label_dir) for f in files]) for r in rs]
    rep = json.load(open(a.run / "report.json"))["overall"]
    base = dict(tp=rep["tp"], fp=rep["fp"], fn=rep["fn"])
    pickle.dump(dict(split=a.split, rows=rows, base=base), open(a.run / "promote_rows.pkl", "wb"))
    count = {k: sum(r["outcome"] == k for r in rows) for k in ("tp", "fp", "mismatch")}
    print(f"{a.run}: {len(files)} segments, {len(rows)} held-back lanes {count}")


def cmd_train(a):
    rows, _ = load(a.train)
    X = transform(rows, None)
    y = np.array([r["outcome"] == "tp" for r in rows], float)
    mean, std = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-Z @ w))
        w -= np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + a.l2 * np.eye(len(w)), Z.T @ (p - y) + a.l2 * w)
    model = dict(features=NAMES, log=[k in LOG for k in NAMES], mean=mean.tolist(), std=std.tolist(),
                 weights=w[:-1].tolist(), bias=float(w[-1]), threshold=a.threshold, training_run=str(a.train),
                 rows=len(rows))
    json.dump(model, open(a.out, "w"), indent=1)
    for run in [a.train] + a.validation:
        rs, base = load(run)
        prob = probability(rs, model)
        out = np.array([r["outcome"] for r in rs])
        P0 = base["tp"] / (base["tp"] + base["fp"])
        R0 = base["tp"] / (base["tp"] + base["fn"])
        print(f"{run}: without P {P0:.3f} R {R0:.3f} F1 {2 * P0 * R0 / (P0 + R0):.4f}")
        for t in (0.4, 0.5, 0.6, 0.7, 0.8):
            sel = prob >= t
            tp, fp = (sel & (out == "tp")).sum(), (sel & (out != "tp")).sum()
            TP, FP, FN = base["tp"] + tp, base["fp"] + fp, base["fn"] - tp
            P, R = TP / (TP + FP), TP / (TP + FN)
            mark = " <-" if t == a.threshold else ""
            print(f"  t {t:.2f} reported {sel.sum():6d} (tp {tp:5d})  P {P:.3f} R {R:.3f} F1 {2 * P * R / (P + R):.4f}{mark}")
    print("standardized weights:", ", ".join(f"{k} {v:+.2f}" for k, v in sorted(zip(NAMES, w[:-1]), key=lambda kv: -abs(kv[1]))))


def cmd_header(a):
    m = json.load(open(a.model))
    assert m["features"] == NAMES
    enum = "".join(f"\t{FEATURES[k]},\n" for k in NAMES)
    print(f"""#pragma once

#include <array>
#include <cmath>

namespace egolane {{

// Logistic model of the probability that a held-back lane (valid fit, not reported because of the smoothed score,
// the kalman init frame or the smoothed view range) is correct when reported with its tracked curve and the view
// range fitted in this frame (at most 20 m). Generated by tools/gate/promote.py; fit with Newton's method (L2 1e-2)
// on the held-back lanes of the OpenLane training split ({a.note}), each labeled by the benchmark matching; never on
// validation.
enum PromoteFeature {{
{enum}\tkNumPromoteFeatures
}};

struct PromoteModel {{
	// log(|value| + 1e-6) before standardization
	static constexpr std::array<bool, kNumPromoteFeatures> log_transform = {{{array(m["log"], lambda b: "true" if b else "false")}}};
	static constexpr std::array<float, kNumPromoteFeatures> mean = {{{array(m["mean"])}}};
	static constexpr std::array<float, kNumPromoteFeatures> scale = {{{array(m["std"])}}};
	static constexpr std::array<float, kNumPromoteFeatures> weight = {{{array(m["weights"])}}};
	static constexpr float bias = {literal(m["bias"])};

	// Lanes at or above this probability are reported (chosen on the training split together with the gate threshold)
	static constexpr float threshold = {literal(m["threshold"])};

	static float probability(const std::array<float, kNumPromoteFeatures>& values) {{
		double z = bias;

		for(int i = 0; i < kNumPromoteFeatures; ++i) {{
			double a = values[i];

			if(log_transform[i]) {{
				a = std::log(std::abs(a) + 1e-6);
			}}

			z += weight[i] * (a - mean[i]) / scale[i];
		}}

		return static_cast<float>(1.0 / (1.0 + std::exp(-z)));
	}}
}};

}}  // namespace egolane""")


def cmd_check(a):
    model = json.load(open(a.model))
    diffs, differ, n = [], 0, 0
    for f in sorted((a.run / a.split).glob("*.jsonl")):
        lines = [json.loads(l) for l in open(f)]
        cand = list(segment_rows(lines))
        if cand:
            prob = probability([v for _, _, v in cand], model)
            for (i, s, _), pp in zip(cand, prob):
                q = lines[i]["debug"][s]["promote_probability"]
                diffs.append(abs(pp - q))
                differ += (pp >= model["threshold"]) != (q >= model["threshold"])
        n += len(cand)
        # Every lane the detector scored is a candidate here too
        n_det = sum(l["debug"][s]["promote_probability"] >= 0 for l in lines for s in gf.SIDES)
        if n_det != len(cand):
            print(f"{f.stem}: detector {n_det} candidates, python {len(cand)}")
    print(f"{n} held-back lanes, max |python - detector| {max(diffs, default=0):.1e}, decisions differ {differ}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("run", type=Path)
    c.add_argument("--split", choices=["training", "validation"], default="validation")
    c.add_argument("--data-root", type=Path, default=Path("/data/openlane"))
    c.add_argument("--jobs", type=int, default=8)
    t = sub.add_parser("train")
    t.add_argument("train", type=Path)
    t.add_argument("validation", type=Path, nargs="*")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--threshold", type=float, default=0.5)
    t.add_argument("--l2", type=float, default=1e-2)
    h = sub.add_parser("header")
    h.add_argument("model", type=Path)
    h.add_argument("--note", required=True)
    k = sub.add_parser("check")
    k.add_argument("run", type=Path)
    k.add_argument("model", type=Path)
    k.add_argument("--split", choices=["training", "validation"], default="validation")
    a = ap.parse_args()
    dict(collect=cmd_collect, train=cmd_train, header=cmd_header, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
