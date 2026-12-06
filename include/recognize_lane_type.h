#pragma once

#include <array>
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
	int trackLaneType(int lane_type, int lane_pos);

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

	int left_dotted_lane_hysteresis_;
	int right_dotted_lane_hysteresis_;
	int left_dotted_lane_count_;
	int right_dotted_lane_count_;
	int tracked_lane_type_left_;
	int tracked_lane_type_right_;
};
}  // namespace egolane