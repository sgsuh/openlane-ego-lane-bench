#include <cmath>
#include <iostream>

#include "decide_lane_reliability.h"

namespace egolane {
LaneReliabilityDecision::LaneReliabilityDecision() {
	left_score_  = 0.0f;
	right_score_ = 0.0f;
}

LaneReliabilityDecision::~LaneReliabilityDecision() {
}

int LaneReliabilityDecision::decideLaneQuality(int lane_parallel_flag, int position, std::array<float, 4>& prediction_error, float view_range, int valid_flag, float inlier_ratio, int num_inlier_points) {
	int lane_quality = 3;

	float score;

	// If the detection result is invalid, reset score
	if(valid_flag == 0) {
		if(position == 0) {
			left_score_ = 0.0f;
		} else {
			right_score_ = 0.0f;
		}

		score = 0.0f;
	} else {
		score = std::abs(prediction_error[0]) * score_curvature_derivative_error_weight_ + std::abs(prediction_error[1]) * score_curvature_error_weight_ + std::abs(prediction_error[2]) * score_heading_angle_error_weight_ + std::abs(prediction_error[3]) * score_offset_error_weight_ + view_range * score_view_range_weight_ + inlier_ratio * score_inlier_ratio_weight_ + score_bias_;

		score += (num_inlier_points - min_reliable_inlier_points) * score_insufficient_feature_points_;

		// If the common curve model is not used, give penalty
		if(lane_parallel_flag == 0) {
			score += score_unparallel_penalty_;
		}
	}

	last_raw_score_[position == 0 ? 0 : 1] = score;

	if(position == 0) {
		left_score_ = restart_score_[0] ? score : left_score_ * (1.0f - score_weight_) + score * score_weight_;
		restart_score_[0] = 0;
		score       = left_score_;
	} else {
		right_score_ = restart_score_[1] ? score : right_score_ * (1.0f - score_weight_) + score * score_weight_;
		restart_score_[1] = 0;
		score        = right_score_;
	}

	last_score_[position == 0 ? 0 : 1] = score;

	if(score >= min_score_quality_3_) {
		lane_quality = 3;
	} else if(score >= min_score_quality_2_) {
		lane_quality = 2;
	} else if(score >= min_score_quality_1_) {
		lane_quality = 1;
	} else {
		lane_quality = 0;
	}

	return lane_quality;
}

float LaneReliabilityDecision::trackViewRange(float vehicle_speed, float view_range_measurement, float view_range_estimation) {
	view_range_estimation = view_range_measurement * view_range_current_weight_ + view_range_estimation * view_range_prev_weight_;

	if(view_range_estimation > view_range_max_) {
		view_range_estimation = view_range_max_;
	}

	return view_range_estimation;
}
}  // namespace egolane