#!/usr/bin/env python3
"""Evaluate ego lane predictions against OpenLane ground truth.

Predictions are the per-segment JSON Lines files written by `openlane_ego_lane`.
Ground truth ego lanes are the OpenLane lanes with attribute 2 (left) and 3 (right).

Both are compared in the detector's world frame: origin on the ground right below
the camera, x forward, y left (meters). Lateral errors are sampled on a regular
longitudinal grid inside the evaluation range.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SIDES = {"left": 2, "right": 3}

# OpenLane lane categories
DASHED_CATEGORIES = {1, 3, 7, 9}
SOLID_CATEGORIES = {2, 4, 8, 10}
WHITE_CATEGORIES = {1, 2, 3, 4, 5, 6}
YELLOW_CATEGORIES = {7, 8, 9, 10, 11, 12}

# Detector codes
PRED_TYPE_SOLID = 1
PRED_TYPE_DASHED = 2
PRED_COLOR_WHITE = 0
PRED_COLOR_YELLOW = 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", type=Path, default=Path("output/validation"), help="Directory with <segment>.jsonl predictions")
    parser.add_argument("--data-root", type=Path, default=Path("/data/openlane"), help="OpenLane root directory")
    parser.add_argument("--split", choices=["training", "validation"], default="validation")
    parser.add_argument("--min-quality", type=int, default=2, help="Minimum detector quality to count a lane as detected")
    parser.add_argument("--x-range", type=float, nargs=2, default=[10.0, 40.0], metavar=("MIN", "MAX"), help="Longitudinal evaluation range [m]")
    parser.add_argument("--bin-size", type=float, default=10.0, help="Distance bin size for error statistics [m]")
    parser.add_argument("--step", type=float, default=1.0, help="Longitudinal sampling step [m]")
    parser.add_argument("--match-threshold", type=float, default=0.5, help="Mean lateral error for a true positive [m]")
    parser.add_argument("--min-samples", type=int, default=5, help="Minimum samples for a ground truth lane or a prediction/GT overlap")
    parser.add_argument("--report", type=Path, help="Write the full report as JSON")
    return parser.parse_args()


def label_directory(data_root, split):
    if split == "training":
        return data_root / "lane3d_1000_training" / "training"
    return data_root / "lane3d_1000_validation_test" / "validation"


def scenario_lists(data_root, split):
    """Map scenario name -> set of file paths, from the OpenLane test case lists."""
    if split != "validation":
        return {}

    scenarios = {}
    for path in sorted((data_root / "lane3d_1000_validation_test" / "test").glob("1000_*.txt")):
        name = path.stem.replace("1000_", "")
        scenarios[name] = {line.strip() for line in path.open() if line.strip()}
    return scenarios


def ground_truth_lane(label, attribute):
    """Return (x, y, category) of the ego lane in the world frame, sorted by x, or None."""
    rotation = np.array(label["extrinsic"])[:3, :3]
    best = None
    category = None

    for lane in label["lane_lines"]:
        if lane["attribute"] != attribute:
            continue

        xyz = np.array(lane["xyz"], dtype=float)
        visibility = np.array(lane.get("visibility", np.ones(xyz.shape[1])), dtype=float)
        xyz = xyz[:, visibility > 0.5]

        if xyz.shape[1] < 2:
            continue

        # Camera axes (x forward, y left, z up) -> world axes, origin below the camera
        world = rotation @ xyz

        # Keep the longest lane if several share the attribute
        if best is None or world.shape[1] > best.shape[1]:
            best = world
            category = lane["category"]

    if best is None:
        return None

    order = np.argsort(best[0])
    return best[0][order], best[1][order], category


def sample_ground_truth(gt, grid):
    """Interpolate the ground truth lateral offset on the grid; NaN outside its extent."""
    values = np.full(grid.shape, np.nan)

    if gt is None:
        return values

    x, y, _ = gt
    inside = (grid >= x[0]) & (grid <= x[-1])
    values[inside] = np.interp(grid[inside], x, y)
    return values


def sample_prediction(pred, grid):
    """Evaluate the predicted cubic on the grid; NaN beyond the view range."""
    c3, c2, c1, c0 = pred["curve"]
    values = ((c3 * grid + c2) * grid + c1) * grid + c0
    values[grid > pred["view_range"]] = np.nan
    return values


def gt_type(category):
    if category in DASHED_CATEGORIES:
        return PRED_TYPE_DASHED
    if category in SOLID_CATEGORIES:
        return PRED_TYPE_SOLID
    return None


def gt_color(category):
    if category in WHITE_CATEGORIES:
        return PRED_COLOR_WHITE
    if category in YELLOW_CATEGORIES:
        return PRED_COLOR_YELLOW
    return None


def evaluate_frame(pred_line, label, grid, args):
    """Return one record per side with the detection outcome and lateral errors."""
    records = []

    for side, attribute in SIDES.items():
        pred = pred_line[side]
        gt = ground_truth_lane(label, attribute)

        gt_values = sample_ground_truth(gt, grid)
        has_gt = np.count_nonzero(~np.isnan(gt_values)) >= args.min_samples

        detected = pred["quality"] >= args.min_quality and pred["view_range"] > grid[0]

        record = {"side": side, "has_gt": has_gt, "detected": detected, "errors": None}

        if detected and has_gt:
            errors = np.abs(sample_prediction(pred, grid) - gt_values)
            overlap = ~np.isnan(errors)

            if np.count_nonzero(overlap) >= args.min_samples:
                record["errors"] = errors
                matched = float(np.nanmean(errors)) < args.match_threshold
            else:
                matched = False

            record["outcome"] = "tp" if matched else "mismatch"

            if matched:
                category = gt[2]
                record["type_correct"] = None if gt_type(category) is None else pred["type"] == gt_type(category)
                record["color_correct"] = None if gt_color(category) is None else pred["color"] == gt_color(category)
        elif detected:
            record["outcome"] = "fp"
        elif has_gt:
            record["outcome"] = "fn"
        else:
            record["outcome"] = "tn"

        records.append(record)

    return records


def summarize(records, grid, bins):
    counts = defaultdict(int)
    for record in records:
        counts[record["outcome"]] += 1

    # A mismatched prediction is both a false positive and a false negative
    tp = counts["tp"]
    fp = counts["fp"] + counts["mismatch"]
    fn = counts["fn"] + counts["mismatch"]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    num_gt = sum(1 for r in records if r["has_gt"])
    num_detected_with_gt = sum(1 for r in records if r["has_gt"] and r["detected"])

    errors = [r["errors"] for r in records if r["errors"] is not None]
    error_bins = []

    for low, high in bins:
        in_bin = (grid >= low) & (grid < high)
        values = np.concatenate([e[in_bin] for e in errors]) if errors else np.array([])
        values = values[~np.isnan(values)]

        error_bins.append({
            "range": [low, high],
            "samples": int(values.size),
            "mean": float(np.mean(values)) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
            "p90": float(np.percentile(values, 90)) if values.size else None,
        })

    def accuracy(key):
        values = [r[key] for r in records if r.get(key) is not None]
        return {"accuracy": sum(values) / len(values) if values else None, "samples": len(values)}

    return {
        "lanes": len(records),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "availability": num_detected_with_gt / num_gt if num_gt else 0.0,
        "lateral_error": error_bins,
        "type": accuracy("type_correct"),
        "color": accuracy("color_correct"),
    }


def format_value(value, fmt="{:.3f}"):
    return "-" if value is None else fmt.format(value)


def print_summary(title, summary):
    print(f"\n== {title} ==")
    print(f"lanes {summary['lanes']}  TP {summary['tp']}  FP {summary['fp']}  FN {summary['fn']}")
    print(f"precision {summary['precision']:.3f}  recall {summary['recall']:.3f}  F1 {summary['f1']:.3f}  availability {summary['availability']:.3f}")
    print(f"type accuracy {format_value(summary['type']['accuracy'])} (n={summary['type']['samples']})  "
          f"color accuracy {format_value(summary['color']['accuracy'])} (n={summary['color']['samples']})")
    print(f"{'range [m]':>12} {'samples':>8} {'mean':>7} {'median':>7} {'p90':>7}")
    for b in summary["lateral_error"]:
        low, high = b["range"]
        print(f"{f'{low:.0f}-{high:.0f}':>12} {b['samples']:>8} {format_value(b['mean']):>7} {format_value(b['median']):>7} {format_value(b['p90']):>7}")


def main():
    args = parse_args()

    x_min, x_max = args.x_range
    grid = np.arange(x_min, x_max + 1e-6, args.step)
    edges = np.arange(x_min, x_max + 1e-6, args.bin_size)
    bins = [(low, min(low + args.bin_size, x_max + 1e-6)) for low in edges if low < x_max]

    label_dir = label_directory(args.data_root, args.split)
    pred_files = sorted(args.pred.glob("*.jsonl"))

    if not pred_files:
        sys.exit(f"No predictions in {args.pred}")

    records = []
    file_paths = []

    for pred_file in pred_files:
        segment = pred_file.stem

        for line in pred_file.open():
            pred_line = json.loads(line)
            label_path = label_dir / segment / f"{pred_line['timestamp']}.json"

            with label_path.open() as f:
                label = json.load(f)

            for record in evaluate_frame(pred_line, label, grid, args):
                records.append(record)
                file_paths.append(pred_line["file_path"])

    report = {
        "settings": {
            "split": args.split,
            "segments": len(pred_files),
            "min_quality": args.min_quality,
            "x_range": [x_min, x_max],
            "match_threshold": args.match_threshold,
        },
        "overall": summarize(records, grid, bins),
        "sides": {side: summarize([r for r in records if r["side"] == side], grid, bins) for side in SIDES},
        "scenarios": {},
    }

    for name, paths in scenario_lists(args.data_root, args.split).items():
        subset = [r for r, p in zip(records, file_paths) if p in paths]
        if subset:
            report["scenarios"][name] = summarize(subset, grid, bins)

    print(f"split {args.split}, {len(pred_files)} segments, x range {x_min:.0f}-{x_max:.0f} m, "
          f"match threshold {args.match_threshold} m, min quality {args.min_quality}")
    print_summary("overall", report["overall"])
    for side, summary in report["sides"].items():
        print_summary(side, summary)

    if report["scenarios"]:
        print("\n== scenarios ==")
        low, high = bins[0]
        print(f"{'scenario':>16} {'lanes':>7} {'precision':>9} {'recall':>7} {'F1':>7} {f'mean err {low:.0f}-{high:.0f}':>15}")
        for name, s in report["scenarios"].items():
            print(f"{name:>16} {s['lanes']:>7} {s['precision']:>9.3f} {s['recall']:>7.3f} {s['f1']:>7.3f} "
                  f"{format_value(s['lateral_error'][0]['mean']):>15}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport written to {args.report}")


if __name__ == "__main__":
    main()
