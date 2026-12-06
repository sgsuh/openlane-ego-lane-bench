#!/usr/bin/env python3
"""Select a small set of OpenLane segments and copy them to a local directory.

The selection mixes three groups so that a fast development loop still covers the
cases that matter:
  1. segments with the highest share of yellow ego lane markings,
  2. segments from each scenario list (curve, night, intersection, ...),
  3. random segments to fill up the requested count.

The copied directory keeps the OpenLane layout, so it can be used as --data-root.
Only the standard library is required.
"""

import argparse
import json
import random
import shutil
from pathlib import Path

YELLOW_CATEGORIES = set(range(7, 13))
EGO_ATTRIBUTES = {2, 3}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="OpenLane root directory")
    parser.add_argument("--dst", type=Path, required=True, help="Output root directory")
    parser.add_argument("--split", choices=["training", "validation"], default="validation")
    parser.add_argument("--count", type=int, default=30, help="Total number of segments")
    parser.add_argument("--yellow", type=int, default=10, help="Number of yellow-heavy segments")
    parser.add_argument("--per-scenario", type=int, default=2, help="Segments per scenario list")
    parser.add_argument("--frame-stride", type=int, default=20, help="Label sampling stride for the yellow ranking")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manifest", type=Path, help="Write the selected segments to this file")
    parser.add_argument("--from-manifest", type=Path, help="Copy the segments listed in this file instead of selecting")
    parser.add_argument("--dry-run", action="store_true", help="Select only, do not copy")
    return parser.parse_args()


def label_subdir(split):
    if split == "training":
        return Path("lane3d_1000_training") / "training"
    return Path("lane3d_1000_validation_test") / "validation"


def image_subdir(split):
    return Path("images") / "images" / split


def yellow_share(segment_dir, stride):
    """Share of ego lanes with a yellow category, sampled every `stride` frames."""
    yellow = 0
    total = 0

    for path in sorted(segment_dir.glob("*.json"))[::stride]:
        with path.open() as f:
            label = json.load(f)

        for lane in label["lane_lines"]:
            if lane["attribute"] in EGO_ATTRIBUTES:
                total += 1
                yellow += lane["category"] in YELLOW_CATEGORIES

    return yellow / total if total else 0.0


def scenario_segments(src, split):
    """Map scenario name -> set of segment names, from the OpenLane test case lists."""
    if split != "validation":
        return {}

    scenarios = {}
    for path in sorted((src / "lane3d_1000_validation_test" / "test").glob("1000_*.txt")):
        name = path.stem.replace("1000_", "")
        segments = set()
        for line in path.open():
            parts = line.strip().split("/")
            if len(parts) >= 2:
                segments.add(parts[1])
        scenarios[name] = segments
    return scenarios


def select_segments(args):
    rng = random.Random(args.seed)
    all_segments = sorted(p.name for p in (args.src / label_subdir(args.split)).iterdir() if p.is_dir())

    selected = {}

    print(f"Ranking {len(all_segments)} segments by yellow ego lane share ...")
    shares = {s: yellow_share(args.src / label_subdir(args.split) / s, args.frame_stride) for s in all_segments}

    for segment in sorted(all_segments, key=lambda s: shares[s], reverse=True)[: args.yellow]:
        selected[segment] = f"yellow ({shares[segment]:.2f})"

    for name, segments in scenario_segments(args.src, args.split).items():
        candidates = sorted(s for s in segments if s in shares and s not in selected)
        for segment in rng.sample(candidates, min(args.per_scenario, len(candidates))):
            selected[segment] = f"scenario {name}"

    remaining = [s for s in all_segments if s not in selected]
    for segment in rng.sample(remaining, max(0, min(args.count - len(selected), len(remaining)))):
        selected[segment] = "random"

    return selected


def copy_segment(args, segment):
    for subdir, pattern in ((label_subdir(args.split), "*.json"), (image_subdir(args.split), "*.jpg")):
        src = args.src / subdir / segment
        dst = args.dst / subdir / segment
        dst.mkdir(parents=True, exist_ok=True)

        for path in src.glob(pattern):
            target = dst / path.name
            if not target.exists() or target.stat().st_size != path.stat().st_size:
                shutil.copy2(path, target)


def copy_scenario_lists(args):
    if args.split != "validation":
        return

    src = args.src / "lane3d_1000_validation_test" / "test"
    dst = args.dst / "lane3d_1000_validation_test" / "test"
    dst.mkdir(parents=True, exist_ok=True)

    for path in src.glob("1000_*.txt"):
        shutil.copy2(path, dst / path.name)


def main():
    args = parse_args()

    if args.from_manifest:
        selected = {}
        for line in args.from_manifest.open():
            line = line.strip()
            if line and not line.startswith("#"):
                segment, _, reason = line.partition(" ")
                selected[segment] = reason.strip("# ").strip()
    else:
        selected = select_segments(args)

    for segment, reason in selected.items():
        print(f"{segment}  {reason}")
    print(f"{len(selected)} segments selected")

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("w") as f:
            f.write(f"# OpenLane {args.split} development subset (seed {args.seed})\n")
            for segment, reason in selected.items():
                f.write(f"{segment}  # {reason}\n")

    if args.dry_run:
        return

    for index, segment in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] copying {segment}")
        copy_segment(args, segment)

    copy_scenario_lists(args)
    print(f"Done: {args.dst}")


if __name__ == "__main__":
    main()
