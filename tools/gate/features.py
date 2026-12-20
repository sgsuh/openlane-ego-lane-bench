"""Inputs of the output gate (include/output_gate.h), computed from a --debug prediction file as the detector computes them.

The detector runs the gate on each lane it would report without it (quality >= 2 and output view range >= 14 m);
a gated lane is written with quality 1 and its gate probability (debug wrong_probability > 0). Unreported lanes
have wrong_probability 0, so the pre-gate state of every lane can be read back from the output.
"""
import math

# Order, names and transforms must match OutputGateFeature in include/output_gate.h (write_header.py checks the names)
FEATURES = ["view_range", "age", "abs_c1", "abs_c2", "offset30_minus_12", "num_lane_feature", "other_reported",
            "inlier_ratio", "offset12", "score", "num_inliers", "speed",
            "band_abs_diff", "band_sat_diff", "band_std_out", "band_std_in"]
LOG = {"view_range", "age", "abs_c1", "abs_c2", "offset30_minus_12", "num_lane_feature", "num_inliers", "speed",
       "band_abs_diff", "band_sat_diff", "band_std_out", "band_std_in"}
SIDES = ("left", "right")


def curve_y(c, x):
    return ((c[0] * x + c[1]) * x + c[2]) * x + c[3]


def gated(line, side):
    """True if the output gate lowered this lane to quality 1."""
    return line[side]["quality"] == 1 and line["debug"][side].get("wrong_probability", 0.0) > 0.0


def held(line, side):
    """True if the lane is the output of the last moving frame, held while the vehicle is stopped (no gate input)."""
    return line["debug"][side].get("held", 0) == 1


def promoted(line, side):
    """True if a held-back lane was reported by the held-back lane model (not by the tracker, no gate input)."""
    return line["debug"][side].get("promoted", 0) == 1


def reported_before_gate(line, side):
    return not held(line, side) and not promoted(line, side) and (line[side]["quality"] >= 2 or gated(line, side))


def ungate(line):
    """The prediction line as it would be without the output gate (gated lanes get quality 2)."""
    for side in SIDES:
        if gated(line, side):
            line[side]["quality"] = 2
    return line


def segment_rows(lines):
    """Yield (frame index, side, feature dict) for every lane reported before the gate.
    Missing values (band values of a lane shorter than 10 m or clipped by the image) are None."""
    age = {s: 0 for s in SIDES}
    for i, p in enumerate(lines):
        reported = {s: reported_before_gate(p, s) for s in SIDES}
        for s, other in (("left", "right"), ("right", "left")):
            age[s] = age[s] + 1 if reported[s] else 0
            if not reported[s]:
                continue
            # The gate sees the curve before an S-shaped cubic is reported as its quadratic (runs before that change
            # have no gate_curve and report the same curve)
            q, d = p[s], p["debug"][s]
            c = d.get("gate_curve", q["curve"])
            b = d["band"]
            measured = b["n"] > 0
            yield i, s, dict(
                view_range=q["view_range"], age=age[s], abs_c1=abs(c[2]), abs_c2=abs(c[1]),
                offset30_minus_12=abs(curve_y(c, 30.0) - curve_y(c, 12.0) - 18 * c[2]),
                num_lane_feature=d["num_lane_feature"], other_reported=int(reported[other]),
                inlier_ratio=d["inlier_ratio"], offset12=(1 if s == "left" else -1) * curve_y(c, 12.0),
                score=d["score"], num_inliers=d["num_inliers"], speed=p["vehicle_speed"],
                band_abs_diff=abs(b["outer"] - b["inner"]) if measured else None,
                band_sat_diff=abs(b["outer_saturation"] - b["inner_saturation"]) if measured else None,
                band_std_out=b["outer_std"] if measured else None,
                band_std_in=b["inner_std"] if measured else None)


def transform(values, model):
    """Standardized model inputs of one feature dict (fill, log, standardize), as OutputGateModel::probability."""
    z = []
    for k, lg, fill, mu, sd in zip(model["features"], model["log"], model["median"], model["mean"], model["std"]):
        a = fill if values[k] is None else values[k]
        z.append(((math.log(abs(a) + 1e-6) if lg else a) - mu) / sd)
    return z


def probability(values, model):
    z = model["bias"] + sum(w * x for w, x in zip(model["weights"], transform(values, model)))
    return 1.0 / (1.0 + math.exp(-z))
