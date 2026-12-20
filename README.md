# openlane-ego-lane-bench

Run and evaluate a classical ego lane detector (edge detection → RANSAC curve fitting → Kalman filter tracking) on the [OpenLane](https://github.com/OpenDriveLab/OpenLane) dataset.

## Layout
```
apps/openlane_runner.cpp   Runs the detector over OpenLane segments frame by frame
include/, src/             Ego lane detection algorithm (egolane library)
tools/evaluate.py          Evaluates predictions against OpenLane ground truth
tools/gate/                Fits the output gate (include/output_gate.h) on the training split
docker/Dockerfile          Development image (Ubuntu 22.04, OpenCV, Eigen, nlohmann-json)
compose.yaml               Development container setup
.devcontainer/             VS Code Dev Container configuration
```

## Data
OpenLane is not included in this repository. Download it from the official repository and arrange it as follows.
```
<OPENLANE_ROOT>/
├── images/images/{training,validation}/<segment>/*.jpg
├── lane3d_1000_training/training/<segment>/*.json
└── lane3d_1000_validation_test/
    ├── validation/<segment>/*.json
    └── test/1000_*.txt            (scenario lists, optional)
```

## Build
```bash
# OPENLANE_ROOT defaults to /mnt/d/openlane and is mounted read-only at /data/openlane in the container.
OPENLANE_ROOT=/mnt/d/openlane docker compose up -d --build
docker compose exec dev bash

# Inside the container
cmake -S . -B build -G Ninja
cmake --build build
```
In VS Code, "Reopen in Container" opens the same environment.

## Run
```bash
# All validation segments
build/openlane_ego_lane --split validation --output output

# A single segment, saving debug images
build/openlane_ego_lane --segment <segment-name> --save-vis vis

# Show the debug window (requires WSLg or an X server)
build/openlane_ego_lane --max-segments 1 --visualize

# Use the original (B+G)/2 intensity image instead of the default (R+G)/2
build/openlane_ego_lane --intensity bg

# Change the RANSAC seed (default 0) to measure run-to-run variation
build/openlane_ego_lane --seed 1

# Output the tracked inner edge of the marking instead of the marking center
build/openlane_ego_lane --lane-reference inner

# Add the state behind the lane quality decision to each line (for analysis)
build/openlane_ego_lane --debug

# Without the output gate, without the held-back lane model, or without the line fallback for fits beyond the curvature limit
build/openlane_ego_lane --output-gate off --promote off --line-fallback 0
```

Predictions are written to `output/<split>/<segment>.jsonl`, one line per frame.
```json
{"timestamp": "...", "file_path": "validation/<segment>/<timestamp>.jpg",
 "vehicle_speed": 65.2, "yaw_rate": 4.45,
 "left":  {"curve": [c3, c2, c1, c0], "view_range": 35.0, "quality": 2, "type": 1, "color": 0},
 "right": {"curve": [c3, c2, c1, c0], "view_range": 30.0, "quality": 2, "type": 2, "color": 0}}
```
- Frame: origin on the ground right below the camera, x forward, y left (meters)
- Curve: `y = c3·x³ + c2·x² + c1·x + c0`, valid up to `view_range`
- `quality`: 0 (none) to 3; 2 or more is reliable. A lane whose `view_range` is below 14 m, or that the output gate finds likely wrong, is reported with at most quality 1
- `type`: 0 none, 1 solid, 2 dashed; `color`: 0 white, 1 yellow, 2 blue; `dual`: 1 for a double marking; `marker_width`: measured marking width [m]
- `vehicle_speed` (km/h) and `yaw_rate` (deg/s) are derived from the label `pose`
- With `--debug`, a `debug` object records why a side is or is not reported: the speed gate (3 km/h), the feature histogram warm-up, feature counts per stage, the curve fit valid flag and `invalid_reason` (1 few points, 2 few inliers, 3 fewer than 5 inliers closer than 20 m, 4 no curve model, 5 curvature too large), the Kalman prediction error, the quality score before (`raw_score`) and after smoothing (`score`), the tracked curve and roi, and whether a lost side was re-detected next to the opposite lane (`redetected`), and in detection mode the initial curves (`detection_roi`) and the inner lane candidates (`candidates`: start x, start y, end x, end y, length)
- `moved_inward`: bit 0 left, bit 1 right: track moved to a parallel line inside a too wide lane
- `band`: image bands 0.25-0.6 m beside the output curve at 8-20 m (median intensity and saturation inside and outside, intensity standard deviations), and `wrong_probability`: the output gate probability (0 when the lane is not reported)
- `line_fallback`: mean absolute residual [m] of the line that replaced an over-curved fit in this frame, -1 if none (stale while the speed gate is closed, like `valid`)
- `gate_curve`: the output curve the output gate and `band` use; it differs from the reported `curve` only when an S-shaped cubic is reported as its quadratic
- `held`: 1 when the vehicle is stopped and the side reports the output of the last moving frame (see the changes below); the gate refit tools skip such lanes
- `promote_probability`: the held-back lane model probability that a held-back lane is correct (-1 when the lane is not held back, see Output gate), and `promoted`: 1 when the lane is reported by it with its tracked curve; the gate refit tools skip such lanes

## Evaluate
```bash
python3 tools/evaluate.py --pred output/validation --split validation --report output/report_validation.json
```

Ground truth ego lanes are the OpenLane lanes with attribute 2 (left) and 3 (right), transformed into the detector frame with the camera extrinsic. Only visible ground truth points are used.

For each frame and side:
- **Detected**: prediction `quality >= --min-quality` (default 2)
- **Ground truth present**: at least `--min-samples` (default 5) ground truth samples inside `--x-range` (default 10–40 m)
- Lateral error is sampled every `--step` meters (default 1 m) where both the prediction (up to its view range) and the ground truth exist
- **TP**: mean lateral error below `--match-threshold` (default 0.5 m) over at least `--min-samples` overlapping samples
- A detection that does not match counts as both FP and FN; a detection without ground truth is FP; a missed ground truth is FN

Reported metrics:
| Metric | Description |
|---|---|
| precision / recall / F1 | Detection metrics from the TP / FP / FN counts above |
| availability | Fraction of ground truth lanes with a detection, regardless of accuracy |
| lateral error | Mean / median / p90 absolute lateral error per distance bin (`--bin-size`, default 10 m) |
| type / color accuracy | Solid vs. dashed and white vs. yellow agreement on TP lanes with a single-line ground truth category |
| scenarios | Per-scenario metrics from the OpenLane case lists (curve, night, intersection, ...) |

## Output gate
`include/output_gate.h` holds a logistic model that reports a likely wrong lane with quality 1 (see Adaptations). `include/promote_model.h` holds a second one that reports a held-back lane (a valid fit not reported because of the smoothed score, the Kalman start frame or the smoothed view range) with its tracked curve when it is likely correct. Their inputs come from the detector's output, so a change in detection shifts them: refit both on the training split after such a change. The detector writes the gate probability of every lane it reports before the gate (`wrong_probability` in the `--debug` output), so a gated run also gives the result without the gate. The held-back lane model changes only the output, so one `--debug` run with `--promote off` gives the training rows of both models.

```bash
# 1. --debug runs of the changed detector on both splits (training: about 3-4 h from an external drive)
build/openlane_ego_lane --split training --debug --promote off --output output/train_x
build/openlane_ego_lane --split validation --debug --promote off --output output/val_x

# 2. Inputs and outcome (without the gate) of every lane reported before the gate: <run>/gate_rows.pkl
python3 tools/gate/collect.py output/train_x --split training
python3 tools/gate/collect.py output/val_x --split validation

# 3. Fit on training only; the threshold is the best training F1 (or --threshold). Prints both splits by threshold
python3 tools/gate/train.py output/train_x output/val_x --out output/train_x/gate.json

# 4. New header, rebuild, and check the detector against the Python model on a new --debug run
python3 tools/gate/write_header.py output/train_x/gate.json --note "<commit>, seed 0" > include/output_gate.h
cmake --build build
build/openlane_ego_lane --split validation --debug --output output/val_y
python3 tools/gate/check.py output/val_y/validation output/train_x/gate.json

# 5. Held-back lane model: rows (each held-back lane scored as if reported), fit, header, check
python3 tools/gate/promote.py collect output/train_x --split training
python3 tools/gate/promote.py collect output/val_x
python3 tools/gate/promote.py train output/train_x output/val_x --out output/train_x/promote.json --threshold 0.5
python3 tools/gate/promote.py header output/train_x/promote.json --note "<commit>, seed 0" > include/promote_model.h
cmake --build build
build/openlane_ego_lane --split validation --debug --promote off --output output/val_z
python3 tools/gate/promote.py check output/val_z output/train_x/promote.json
```
The validation numbers of step 3 are offline; confirm the refit over seeds 0/1/2 on the validation split before keeping it.

## Development subset
Running the full validation split from an external drive is I/O bound (about 50 minutes). For quick iterations, copy a small, fixed subset to a local disk.

```bash
# Re-create the subset listed in configs/dev_segments_validation.txt (30 segments, about 4 GB)
python3 tools/make_subset.py --src /mnt/d/openlane --dst ~/data/openlane-dev \
    --from-manifest configs/dev_segments_validation.txt

# Or select a new subset: yellow-heavy segments, segments per scenario list, and random ones
python3 tools/make_subset.py --src /mnt/d/openlane --dst ~/data/openlane-dev \
    --count 30 --manifest configs/dev_segments_validation.txt
```

The subset is mounted at `/data/openlane-dev` in the container (`OPENLANE_DEV_ROOT` overrides the host path, default `~/data/openlane-dev`). Recreate the container after creating it for the first time.

```bash
build/openlane_ego_lane --data-root /data/openlane-dev --split validation --output output/dev
python3 tools/evaluate.py --data-root /data/openlane-dev --pred output/dev/validation --split validation
```

## Adaptations for OpenLane
- Camera intrinsic and extrinsic parameters are read per segment from the label JSON, and the ground plane projection is built from them.
- Images are used as-is with a pinhole model (OpenLane provides no distortion coefficients).
- Processing runs at a quarter of 1920×1280.
- Edge detection uses a (R+G)/2 intensity image by default. The original (B+G)/2 image leaves yellow markings with almost no contrast on asphalt; on the development subset, (R+G)/2 raises yellow lane recall from 0.00 to 0.14 and F1 from 0.275 to 0.347.
- The detector tracks the inner edge of a marking, while OpenLane labels the marking center (the center of both lines for a double marking). By default the output curve is shifted outward by half of a nominal 10 cm marking (and by half of the double marking span when a double marking is detected). On the development subset this removes the 4-5 cm inward bias on white markings and lowers the 10-20 m median lateral error from 0.063 m to 0.036 m.
- Solid vs. dashed recognition measures the share of image rows between 5 and 30 m covered by features on the lane curve. The Waymo front camera sees the ground only from about 7 m, so the original code counted rows below the image and could never reach its 0.75 solid threshold. The range is now clipped to the image and the threshold lowered to 0.4; on the development subset, type accuracy rises from 0.556 to 0.802 without changing detection.
- The type of a side is the majority of its last 20 recognized types. The original filter started every lane as solid, counted dashed frames without forgetting them, and needed more than 20 of them to switch; its state also stayed with the side when the track moved to another line. The history now restarts with a new track and moves to the other side with a lane change. On the full validation split, type accuracy rises from 0.811 to 0.922 with no change in detection; most of the old errors were in the first 20 frames of a track (accuracy 0.66-0.71).
- The double marking test requires both lines to start within 20 m (originally 10 m, which leaves only about 3 m of visible ground for this camera). Over three RANSAC seeds on the development subset, F1 rises by 0.003 to 0.010 per seed (mean 0.327 -> 0.333), a gain about the size of the seed-to-seed spread. Widening the other near-range limits (feature histogram 10 m, lane candidate search 15 m) lowered F1 and they are unchanged.
- When the Kalman filter starts tracking a lane, it reports the maximum prediction error, which keeps a new lane at quality 0 for 3-4 frames. Many lanes are (re)acquired in OpenLane segments, and the delay removed correct and wrong lanes alike (precision after the delay was still about 0.5). The delay is now skipped for a new lane at a plausible ego lane position: at least 0.8 m to the side at 12 m, a view range of 12 m, 60 inliers, and a lane width of at least 2.5 m when the opposite lane is reliable. On the full validation split, F1 rises from 0.429 to 0.465 (precision 0.671 -> 0.656, recall 0.315 -> 0.360); removing the delay for every new lane reaches F1 0.475 but drops precision to 0.593.
- Edge peaks need a response of 75 (originally 150) from the steerable edge filter. On the full validation split, ground truth markings that detection mode never sees have a median marking-to-road intensity difference of 12-20 in the (R+G)/2 image, against 40-47 for reported lanes; with 150, a marking needs a difference of about 19 (near) to 37 (beyond 15 m) to give an edge at all. The right lane filter angle was also computed from image rows only, which fixed it at 135 degrees; it now follows the lane direction like the left one. Together, F1 rises from 0.499 to 0.578 (precision 0.674 -> 0.666, recall 0.396 -> 0.511; seed 1: 0.502 -> 0.581). Threshold 75 alone gives 0.571, 100 with the angle fix 0.560, 60 with the angle fix 0.565; the angle fix alone at 150 gives 0.497.
- While tracking, each side is searched only around its own tracked curve, and lane pair detection runs only when both sides are lost. A side that lost its features therefore stayed lost while the opposite lane was tracked: its curve had usually drifted (on the full validation split, 70% of these curves were more than 0.5 m from the ground truth, with a 0.3 m search window). Such a side is now searched within 1.0 m of the opposite lane shifted by the estimated lane width, and tracking restarts there. On the full validation split, F1 rises from 0.465 to 0.499 (precision 0.656 -> 0.674, recall 0.360 -> 0.396).
- A side can lock on the outer of two parallel lines, such as a bike, bus or parking lane line next to the lane line. When both sides are tracked and the lane is wider than 3.8 m at 12 m, each single-marking side looks for a parallel line 0.35-1.25 m inside it; if one persists for 3 frames at a stable offset, the track moves to it. On the full validation split this fires only 17 times but corrects long runs: F1 0.620 -> 0.625 (seed 0) and 0.620 -> 0.631 (seed 1), with precision, recall and lateral error all improving.
- Lanes with an output view range below 14 m are reported with quality 1 (not reliable). This follows the benchmark rather than the detector: lanes are scored from 10 m with at least 5 samples at 1 m spacing, so a shorter lane can never match and counts as a false positive. On the full validation split 15% of the reported lanes were that short; 45% of them had no ground truth lane, 41% matched the ground truth within 0.3 m between 7 and 14 m, and 8% were wrong. Precision rises from 0.666 to 0.787 and F1 from 0.578 to 0.620 with no change in true positives; most of this gain comes from the scoring rule, not from better detection.
- An output gate reports a lane with quality 1 when a logistic model finds it likely wrong (no ground truth lane, or a different lane). Its 16 inputs come from the reported lane: view range, frames reported in a row, heading, curvature, bend beyond 12 m, lateral offset at 12 m, feature, inlier and score values, vehicle speed, whether the other side is reported, and the image beside the lane (a lane on a curb or in clutter has a different or uneven road surface on its outer side). The model was fit on the training split only and the threshold (0.70) chosen there. On the full validation split (mean of seeds 0/1/2), precision rises from 0.791 to 0.832 and F1 from 0.626 to 0.632, higher on every seed.
- A curve fit beyond the curvature limit (radius 25 m) was dropped. These are mostly wild cubic fits on gentle curves (the ground truth of 93% of them is within the limit); the fit is now replaced by the least squares line through the same inliers when its mean absolute residual is at most 0.1 m (`--line-fallback`). Alone it trades precision for recall (F1 0.629, precision 0.771); with the output gate, F1 rises to 0.640 (0.641 / 0.638 / 0.639 over seeds 0/1/2) with precision 0.821 and recall 0.524, against 0.626 / 0.791 / 0.517 without both. Curve F1 rises from 0.548 to 0.587 and intersection F1 from 0.424 to 0.443; extreme weather F1 falls from 0.539 to 0.524, and the 30-40 m lateral error rises from 0.141 to 0.148 m.
- The output view range is smoothed over frames and starts from 0 with a new lane, so a new lane stayed below the 14 m reporting limit for a few frames even when it was seen far enough. Lanes held back only by this limit were the largest single group of missed ground truth (8% of it), and 57% of those within 5 frames of the track start had a fitted view range of 14 m or more in that frame. Up to 5 frames after quality 0, a lane whose smoothed view range is still below 14 m is now output with the view range fitted in this frame when that reaches 14 m. On the full validation split (seeds 0/1/2), F1 rises from 0.641 / 0.638 / 0.639 to 0.650 / 0.647 / 0.649 (precision 0.821 -> 0.812, recall 0.524 -> 0.540), higher in every scenario, with the same lateral error.
- A plausible new lane (the same test that skips the Kalman start delay) also starts its smoothed quality score from its own score instead of the score left by the lost track. On the full validation split (seeds 0/1/2), F1 rises from 0.650 / 0.647 / 0.649 to 0.653 / 0.648 / 0.650 with the same precision (0.812). Retried behind the output gate in the same comparison: removing the 3 km/h speed gate lowers F1 on every seed (0.647 / 0.645 / 0.645, precision 0.802), and holding the last output while stopped (offline) raises F1 by 0.006 at a precision cost of 0.013 and is not used.
- The line fallback now applies only to a fit whose inliers reach 14 m or more and include at least 95% of the side's features. In extreme weather the fallback fired mostly where there was no ground truth lane (76-82% of its frames): a straight streak off the lane (likely wet road or clutter) became a line that kept a wrong track alive, and the false positives followed 1-50 frames later. Over the full validation split, fallbacks on fits shorter than 14 m or with an inlier ratio below 0.95 lost true positives and added false positives. With both limits (seeds 0/1/2), F1 rises from 0.653 / 0.648 / 0.650 to 0.656 / 0.656 / 0.651 (precision 0.812 -> 0.820, recall 0.542 -> 0.544) and extreme weather F1 from 0.537 to 0.550 (0.551 without the fallback); the 10-20 / 30-40 m lateral error rises from 0.100 / 0.146 to 0.103 / 0.151 m. The 14 m limit alone gives the same F1 (0.654) with precision 0.815, the same lateral error and extreme weather F1 0.547.
- When the tracking roi correction moves a side inward from a lane wider than 3.8 m, the side drops its tracked feature points. A track on the outer of two parallel lines (a bike or parking lane line 1.2-1.5 m outside the lane line) was found again by the correction, which moved the curve to the inner line every few frames, but few features were near the moved curve, so the fit took the points tracked from the outer line and went straight back. Dropping the points on every correction lowers F1 (0.650: the points also hold the track when the histogram peak is wrong), so only this case drops them. On the full validation split (seeds 0/1/2), F1 rises from 0.656 / 0.656 / 0.651 to 0.657 / 0.656 / 0.654 (precision 0.820 -> 0.823), outward mismatches fall by 24% (450 / 393 / 477 -> 322 / 335 / 366) and the 10-20 / 30-40 m lateral error from 0.103 / 0.151 to 0.096 / 0.148 m. Widening the inner line search to 1.85 m instead gives the same F1 with fewer fixed tracks, and nothing on top of this.
- A reported cubic whose curvature changes sign within its view range (an S shape) is replaced in the output by its least squares quadratic over [0, view range]; tracking keeps the cubic. On curves the fit chooses a cubic in about 10% of the reported frames, and 30-42% of those were mismatches. On the full validation split (seeds 0/1/2), F1 rises from 0.657 / 0.656 / 0.654 to 0.660 / 0.659 / 0.656 (precision 0.823 -> 0.826, recall 0.545 -> 0.547), the 10-20 / 30-40 m lateral error falls from 0.096 / 0.148 to 0.094 / 0.143 m and curve F1 from 0.625 to 0.631; no scenario is lower. Changing the fit itself instead (a quadratic or no fit in place of a cubic, a line only when clearly better than the quadratic, a wider tracking roi far ahead, other Kalman process noise) lowered F1 on the curve segments.
- The tracking roi correction compares the peaks of the lane feature histogram, which holds the lateral positions of feature starts closer than 10 m, with each curve at 7 m instead of at 0 m, and shifts the curve sideways by the difference, keeping its heading and curvature (it used to set the offset to the peak, zero the shape or copy the other side's, and restart the Kalman filter). On curves and with a heading, the offset at 0 m differs from the peak by more than 0.2 m on a correctly tracked lane, so the correction fired on good tracks and the restarted filter dropped the lane for a few frames. On the full validation split seed 0, corrections of a reported lane on curves fall from 304 to 115 and the ground truth frames lost after them from 1,189 to 572 (all scenarios). Over seeds 0/1/2, F1 rises from 0.660 / 0.659 / 0.656 to 0.668 / 0.665 / 0.664 (precision 0.826 -> 0.823, recall 0.547 -> 0.559), curve F1 from 0.631 to 0.656; night F1 falls from 0.624 to 0.618 and the 30-40 m lateral error rises from 0.143 to 0.146 m. A reference distance of 6 m gives 0.665 (precision 0.822), 9 m 0.665 (seed 0); the reference distance alone or the shape alone gains less.
- While the vehicle is stopped (3 km/h or less, where the lanes are not fitted), a side reported in the last moving frame with an output gate probability below 0.5 keeps being reported unchanged. Holding every such lane added about as many false positives as true positives: stopped scenes at intersections often have no ego lane label. The gate probability of the last moving frame separates them (most lanes reach a stop with a probability above 0.5, since the gate weighs low speed as a risk). On the full validation split (seeds 0/1/2), F1 rises from 0.668 / 0.665 / 0.664 to 0.679 / 0.673 / 0.670 (precision 0.823 -> 0.825, recall 0.559 -> 0.570), intersection F1 from 0.474 to 0.495 and extreme weather F1 from 0.547 to 0.578; the 10-20 m lateral error rises from 0.094 to 0.096 m. The validation stops come from few segments, so the same rule was checked on the training split (748b9c9 run, 798 segments, offline): F1 0.646 -> 0.653 with precision 0.803 -> 0.804; a limit of 0.6 or no limit lowers precision on both splits (training 0.794 / 0.788).
- Lanes are searched from the first moving frame of a segment. The lane feature histogram used to collect 10 moving frames first; it is a running average normalized every frame, so its peaks are usable after one. Every segment lost its first 9 frames, 5% of the ground truth side-frames, and 45% of those frames have a ground truth ego lane. On the full validation split (seeds 0/1/2), F1 rises from 0.679 / 0.673 / 0.670 to 0.691 / 0.693 / 0.694 (precision 0.825 -> 0.825, recall 0.570 -> 0.597), with the same lateral error. The first 20 frames of the segments gain about 1,100 true positives and 170 false positives per seed; later frames change both ways (a different start changes the tracks), by -430 to +120 true positives. Intersection F1 rises from 0.495 to 0.522, night from 0.618 to 0.638, extreme weather from 0.578 to 0.599. A warm-up of 3, 5 or 7 frames gains less (seed 0: 0.681, 0.683, 0.678).
- A lane with a valid fit can still be held back: by the smoothed quality score (it lags a new or recovered track), by the start frame of the Kalman filter, or by the smoothed output view range below 14 m. These held-back lanes were 13% of the ground truth side-frames, and reporting them all is mostly wrong; their output curve was also the last reported one, not the current track. A second logistic model (`include/promote_model.h`, 24 inputs: fit, score, prediction error, curve shape, speed, held-back stage and frame counts) now reports a held-back lane with its tracked curve and the view range fitted in this frame when its probability of being correct is at least 0.5 (`--promote off` disables it). It was fit on the training split, where 38% of the 13,918 held-back lanes with a fitted view range of 14 m or more are correct. At the same time the output gate was refit on the current detector and its threshold lowered from 0.70 to 0.60 (both thresholds chosen on the training split, where F1 is flat over 0.55-0.70 and 0.4-0.6). On the full validation split (seeds 0/1/2), F1 rises from 0.691 / 0.693 / 0.694 to 0.708 / 0.712 / 0.713 (precision 0.825 -> 0.831, recall 0.597 -> 0.621), higher in every scenario (curve 0.662 -> 0.678, extreme weather 0.599 -> 0.628, intersection 0.522 -> 0.541, night 0.638 -> 0.661); the 10-20 / 30-40 m lateral error rises from 0.097 / 0.144 to 0.099 / 0.153 m. The held-back lane model alone (old gate, seed 0) gives 0.7065 with precision 0.820, as predicted offline; the refit gate alone gives about +0.001 F1 and +0.006 precision (offline).
- A lane reported by the held-back lane model is reported up to 20 m at most. These are new tracks, less accurate far ahead than established ones (30-40 m error of matched lanes 0.153 against 0.107 m), and the few wrong ones raised the mean error most. The model is refit with the outcomes at the shorter view range. On the full validation split (seeds 0/1/2), F1 changes from 0.708 / 0.712 / 0.713 to 0.709 / 0.712 / 0.714 with the same precision (0.831), and the 20-30 / 30-40 m lateral error falls from 0.127 / 0.153 to 0.120 / 0.144 m, the 30-40 m error of the detector before the held-back lane model. Offline on seed 0, a cap of 25 m gives 20-30 / 30-40 m errors of 0.127 / 0.137 m and 30 m 0.131 / 0.140 m (20 m: 0.122 / 0.137 m); 16 m lowers F1.
- Lane width defaults and limits follow US roads (3.7 m default, 2.5–5.0 m range).
- The detector assumes a flat road, so accuracy is expected to drop on slopes.

## License
- Code in this repository: Apache License 2.0 (`LICENSE`)
- OpenLane data: CC BY-NC-SA 4.0. Images come from the Waymo Open Dataset and are subject to the Waymo Dataset License Agreement for Non-Commercial Use. Check both licenses and their citation requirements before using the data.
