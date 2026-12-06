#include "recognize_lane_type.h"

#include <algorithm>

namespace egolane {
LaneTypeRecognizer::LaneTypeRecognizer() {
	left_dotted_lane_hysteresis_  = 0;
	right_dotted_lane_hysteresis_ = 0;

	left_dotted_lane_count_  = 0;
	right_dotted_lane_count_ = 0;

	tracked_lane_type_left_  = lane_type_solid_;
	tracked_lane_type_right_ = lane_type_solid_;
}

LaneTypeRecognizer::~LaneTypeRecognizer() {
}

int LaneTypeRecognizer::recognizeLaneType(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& lane_param) {
	int num_lane_feature = lane_feature.size();

	float min_u;
	float min_v;
	float max_u;
	float max_v;

	// Compute the image coordinate of the region for lane type recognition
	cam_calib->convertWorld2Image(static_cast<float>(lane_type_recog_min_distance_), 0.0f, min_u, min_v);
	cam_calib->convertWorld2Image(static_cast<float>(lane_type_recog_max_distance_), 0.0f, max_u, max_v);

	float error_y = lane_type_recognition_y_error_;

	// Convert lane parameters
	float c3 = lane_param[0];
	float c2 = lane_param[1];
	float c1 = lane_param[2];
	float c0 = lane_param[3];

	// Clip the region to the image: the near end of the range can be below the bottom row
	min_v = std::min(min_v, static_cast<float>(g_image_quarter_height - 1));

	// Compute the height of the region in the image coordinate
	int lane_length = static_cast<int>(min_v - max_v);

	// Count the number of feature points
	int feature_length = 0;

	for(int index_i = 0; index_i < num_lane_feature; ++index_i) {
		for(int index_j = 0; index_j < lane_feature[index_i].length_line_; ++index_j) {
			if(lane_feature[index_i].roi_ > 0) {
				continue;
			}

			if(lane_feature[index_i].point_y_[index_j] >= static_cast<int>(max_v) && lane_feature[index_i].point_y_[index_j] <= static_cast<int>(min_v)) {
				// Convert the feature point into the world coordinate
				float world_x;
				float world_y;

				cam_calib->convertImage2World(static_cast<float>(lane_feature[index_i].point_x_[index_j]), static_cast<float>(lane_feature[index_i].point_y_[index_j]), world_x, world_y);

				// Compute the y-coordinate of the lane curve
				float test = c3 * std::pow(world_x, 3) + c2 * std::pow(world_x, 2) + c1 * world_x + c0;

				// If the distance between the feature point and the lane curve is within the threshold
				if(std::abs(test - world_y) < error_y) {
					feature_length++;
				}
			}
		}
	}

	// Compute the ratio of the number of feature points to the height of the region
	float feature_ratio = feature_length / static_cast<float>(lane_length);

	int lane_type;

	if(feature_ratio > dotted_lane_ratio_) {
		// Solid line
		lane_type = lane_type_solid_;
	} else if(feature_ratio == 0.0f) {
		// None
		lane_type = lane_type_none_;
	} else {
		// Dotted line
		lane_type = lane_type_dotted_;
	}

	return lane_type;
}

int LaneTypeRecognizer::trackLaneType(int lane_type, int lane_pos) {
	int tracked_lane_type = 0;

	// If left lane
	if(lane_pos == 0) {
		if(left_dotted_lane_hysteresis_ == 0 && lane_type == lane_type_dotted_) {
			left_dotted_lane_count_++;
		} else if(left_dotted_lane_hysteresis_ == 1 && lane_type == lane_type_solid_) {
			left_dotted_lane_count_--;
		}

		// If solid lane
		if(left_dotted_lane_hysteresis_ == 0) {
			if(left_dotted_lane_count_ > g_num_frame_to_track_lane_type) {
				left_dotted_lane_count_ = g_num_frame_to_track_lane_type;

				// Set dotted lane flag
				left_dotted_lane_hysteresis_ = 1;
				tracked_lane_type_left_      = lane_type_dotted_;
			}

			// If the current lane type is dotted
		} else {
			if(left_dotted_lane_count_ < 0) {
				left_dotted_lane_count_ = 0;

				// Clear dotted lane flag
				left_dotted_lane_hysteresis_ = 0;

				tracked_lane_type_left_ = lane_type_solid_;
			}
		}

		tracked_lane_type = tracked_lane_type_left_;

		// If right lane
	} else if(lane_pos == 1) {
		if(right_dotted_lane_hysteresis_ == 0 && lane_type == lane_type_dotted_) {
			right_dotted_lane_count_++;
		} else if(right_dotted_lane_hysteresis_ == 1 && lane_type == lane_type_solid_) {
			right_dotted_lane_count_--;
		}

		// If solid lane
		if(right_dotted_lane_hysteresis_ == 0) {
			if(right_dotted_lane_count_ > g_num_frame_to_track_lane_type) {
				right_dotted_lane_count_ = g_num_frame_to_track_lane_type;

				// Set dotted lane flag
				right_dotted_lane_hysteresis_ = 1;
				tracked_lane_type_right_      = lane_type_dotted_;
			}

			// If the current lane type is dotted
		} else {
			if(right_dotted_lane_count_ < 0) {
				right_dotted_lane_count_ = 0;

				// Clear dotted lane flag
				right_dotted_lane_hysteresis_ = 0;
				tracked_lane_type_right_      = lane_type_solid_;
			}
		}

		tracked_lane_type = tracked_lane_type_right_;
	}

	return tracked_lane_type;
}
}  // namespace egolane