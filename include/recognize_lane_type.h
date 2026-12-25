#pragma once

#include <array>
#include <deque>
#include <memory>
#include <vector>

#include "calibrate_camera.h"
#include "common.h"

namespace egolane {
// Inputs of the last single-frame type decision, for analysis only
struct LaneTypeStats {
	int   raw_type      = 0;     // single-frame type (0 none, 1 solid, 2 dotted)
	int   rows          = 0;     // image rows of the recognition range (denominator of the ratio)
	int   on_curve      = 0;     // selected feature points within lane_type_recognition_y_error_ of the curve
	int   on_curve_far  = 0;     // part of on_curve beyond 15 m
	int   near_curve    = 0;     // feature points within 0.3 m of the curve
	int   in_range      = 0;     // feature points in the row range, any distance to the curve
	float max_x         = 0.0f;  // farthest on-curve feature point [m]
	int   history_size  = 0;     // votes in the type history after this frame
	int   dotted_votes  = 0;
	int   rows_selected = 0;     // distinct rows with an on-curve point: selected features
	int   rows_inner    = 0;     // inner lane candidates
	int   rows_all      = 0;     // all clustered features of the side (numerator of the ratio)
};

class LaneTypeRecognizer {
   public:
	LaneTypeRecognizer();
	virtual ~LaneTypeRecognizer();

	// lane_feature: selected features of the side (none when none of them is on the curve)
	// clustered_feature: all clustered features of the side (solid or dotted by their row coverage)
	// lane_color: color of the side in this frame (LaneColorRecognizer, 1 = yellow)
	int recognizeLaneType(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, const std::vector<LaneFeature>& clustered_feature, std::array<float, 4>& lane_param, int lane_color);
	// Distinct image rows of the recognition range with a feature point within the type tolerance of the curve
	int countOnCurveRows(std::shared_ptr<CameraCalibration>& cam_calib, const std::vector<LaneFeature>& lane_feature, const std::array<float, 4>& lane_param) const;

	// Type of a side by majority over its last recognized types (lane_pos: 0 left, 1 right)
	int trackLaneType(int lane_type, int lane_pos);

	// Forget the type of a side whose track starts on a new line
	void resetLaneType(int lane_pos);

	// Hand the type of a side to the other after a lane change, and forget it on the old side
	void moveLaneType(int from_pos, int to_pos);

	LaneTypeStats last_stats_;           // set by recognizeLaneType
	std::array<LaneTypeStats, 2> stats_;  // per side, completed by trackLaneType

	const int lane_type_none_   = 0;
	const int lane_type_solid_  = 1;
	const int lane_type_dotted_ = 2;

   protected:
	const int lane_type_recog_min_distance_ = 5;
    // const int lane_type_recog_min_distance_ = 1;
    
	const int lane_type_recog_max_distance_ = 30;

	const float lane_type_recognition_y_error_ = 0.1f;
	// Share of image rows in the recognition range with an on-curve point of any clustered feature above which a
	// marking is solid. Counting distinct rows of all clustered features recovers the rows of solid markings that
	// roi selection and inner candidate selection drop; on OpenLane, white dashes reach a share of about 0.47.
	const float dotted_lane_ratio_             = 0.45f;
	// Yellow markings are mostly solid on OpenLane (88% of the yellow lanes), and their features cover fewer rows
	const float dotted_lane_ratio_yellow_      = 0.35f;
	const int   lane_color_yellow_             = 1;

	// While the history is short, switching from solid to dotted needs this lead of dotted votes: the single-frame
	// decision calls a solid marking dotted far more often than the reverse
	const int min_dotted_lead_short_history_ = 2;
	const int short_type_history_            = 10;

	std::array<std::deque<int>, 2> type_history_;
	std::array<int, 2>             tracked_lane_type_;
};
}  // namespace egolane