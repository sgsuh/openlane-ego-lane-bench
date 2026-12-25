#include "recognize_lane_type.h"

#include <algorithm>

namespace egolane {
LaneTypeRecognizer::LaneTypeRecognizer() {
	tracked_lane_type_ = {lane_type_solid_, lane_type_solid_};
}

LaneTypeRecognizer::~LaneTypeRecognizer() {
}

int LaneTypeRecognizer::recognizeLaneType(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, const std::vector<LaneFeature>& clustered_feature, std::array<float, 4>& lane_param, int lane_color) {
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
	last_stats_        = LaneTypeStats{};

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

				last_stats_.in_range++;
				if(std::abs(test - world_y) < 0.3f) {
					last_stats_.near_curve++;
				}
				if(std::abs(test - world_y) < error_y) {
					last_stats_.on_curve_far += world_x > 15.0f;
					last_stats_.max_x = std::max(last_stats_.max_x, world_x);
				}

				// If the distance between the feature point and the lane curve is within the threshold
				if(std::abs(test - world_y) < error_y) {
					feature_length++;
				}
			}
		}
	}

	// Share of the rows of the region covered by on-curve points of all clustered features
	last_stats_.rows_all = countOnCurveRows(cam_calib, clustered_feature, lane_param);

	float feature_ratio = lane_length > 0 ? last_stats_.rows_all / static_cast<float>(lane_length) : feature_length / static_cast<float>(lane_length);

	int lane_type;

	const float solid_ratio = lane_color == lane_color_yellow_ ? dotted_lane_ratio_yellow_ : dotted_lane_ratio_;

	if(feature_length == 0) {
		// None: no selected feature on the curve (the solid gate of the reliability decision relies on this)
		lane_type = lane_type_none_;
	} else if(feature_ratio > solid_ratio) {
		// Solid line
		lane_type = lane_type_solid_;
	} else {
		// Dotted line
		lane_type = lane_type_dotted_;
	}

	last_stats_.raw_type = lane_type;
	last_stats_.rows     = lane_length;
	last_stats_.on_curve = feature_length;

	return lane_type;
}

int LaneTypeRecognizer::countOnCurveRows(std::shared_ptr<CameraCalibration>& cam_calib, const std::vector<LaneFeature>& lane_feature, const std::array<float, 4>& lane_param) const {
	float min_u;
	float min_v;
	float max_u;
	float max_v;

	cam_calib->convertWorld2Image(static_cast<float>(lane_type_recog_min_distance_), 0.0f, min_u, min_v);
	cam_calib->convertWorld2Image(static_cast<float>(lane_type_recog_max_distance_), 0.0f, max_u, max_v);
	min_v = std::min(min_v, static_cast<float>(g_image_quarter_height - 1));

	const int top    = static_cast<int>(max_v);
	const int bottom = static_cast<int>(min_v);

	if(bottom < top) {
		return 0;
	}

	std::vector<char> covered(bottom - top + 1, 0);

	for(const auto& feature : lane_feature) {
		if(feature.roi_ > 0) {
			continue;
		}

		for(int j = 0; j < feature.length_line_; ++j) {
			const int v = feature.point_y_[j];

			if(v < top || v > bottom) {
				continue;
			}

			float world_x;
			float world_y;
			cam_calib->convertImage2World(static_cast<float>(feature.point_x_[j]), static_cast<float>(v), world_x, world_y);

			const float y = ((lane_param[0] * world_x + lane_param[1]) * world_x + lane_param[2]) * world_x + lane_param[3];

			if(std::abs(y - world_y) < lane_type_recognition_y_error_) {
				covered[v - top] = 1;
			}
		}
	}

	return static_cast<int>(std::count(covered.begin(), covered.end(), 1));
}

int LaneTypeRecognizer::trackLaneType(int lane_type, int lane_pos) {
	auto& history = type_history_[lane_pos];
	int&  tracked = tracked_lane_type_[lane_pos];

	// Majority of the types recognized in the last frames; frames without features do not vote
	if(lane_type != lane_type_none_) {
		history.push_back(lane_type);

		if(static_cast<int>(history.size()) > g_num_frame_to_track_lane_type) {
			history.pop_front();
		}
	}

	const int num_dotted = std::count(history.begin(), history.end(), lane_type_dotted_);
	const int num_solid  = static_cast<int>(history.size()) - num_dotted;

	// A tie keeps the current type; a short history leaves solid only with a clear dotted lead
	const int dotted_lead = static_cast<int>(history.size()) < short_type_history_ ? min_dotted_lead_short_history_ : 1;

	if(tracked == lane_type_solid_ && num_dotted - num_solid >= dotted_lead) {
		tracked = lane_type_dotted_;
	} else if(num_solid > num_dotted) {
		tracked = lane_type_solid_;
	}

	stats_[lane_pos]              = last_stats_;
	stats_[lane_pos].raw_type     = lane_type;
	stats_[lane_pos].history_size = static_cast<int>(history.size());
	stats_[lane_pos].dotted_votes = num_dotted;

	return tracked;
}

void LaneTypeRecognizer::resetLaneType(int lane_pos) {
	type_history_[lane_pos].clear();
	tracked_lane_type_[lane_pos] = lane_type_solid_;
}

void LaneTypeRecognizer::moveLaneType(int from_pos, int to_pos) {
	type_history_[to_pos]      = type_history_[from_pos];
	tracked_lane_type_[to_pos] = tracked_lane_type_[from_pos];
	resetLaneType(from_pos);
}
}  // namespace egolane