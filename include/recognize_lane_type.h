#pragma once

#include <array>
#include <deque>
#include <memory>
#include <vector>

#include "calibrate_camera.h"
#include "common.h"

namespace egolane {
class LaneTypeRecognizer {
   public:
	LaneTypeRecognizer();
	virtual ~LaneTypeRecognizer();

	int recognizeLaneType(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& lane_param);
	// Type of a side by majority over its last recognized types (lane_pos: 0 left, 1 right)
	int trackLaneType(int lane_type, int lane_pos);

	// Forget the type of a side whose track starts on a new line
	void resetLaneType(int lane_pos);

	// Hand the type of a side to the other after a lane change, and forget it on the old side
	void moveLaneType(int from_pos, int to_pos);

	const int lane_type_none_   = 0;
	const int lane_type_solid_  = 1;
	const int lane_type_dotted_ = 2;

   protected:
	const int lane_type_recog_min_distance_ = 5;
    // const int lane_type_recog_min_distance_ = 1;
    
	const int lane_type_recog_max_distance_ = 30;

	const float lane_type_recognition_y_error_ = 0.1f;
	// Share of image rows in the recognition range covered by on-curve features above which a
	// marking is solid. Lowered from 0.75: on OpenLane, dashed markings stay below 0.5 and solid
	// markings have a median of about 0.6.
	const float dotted_lane_ratio_             = 0.4f;

	std::array<std::deque<int>, 2> type_history_;
	std::array<int, 2>             tracked_lane_type_;
};
}  // namespace egolane