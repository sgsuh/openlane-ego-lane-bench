#pragma once

#include <array>

namespace egolane {
class LaneReliabilityDecision {
   public:
	LaneReliabilityDecision();
	virtual ~LaneReliabilityDecision();

	int decideLaneQuality(int lane_parallel_flag, int position, std::array<float, 4>& prediction_error, float view_range, int valid_flag, float inlier_ratio, int num_inlier_points);

	// Score of the last decision per side (0: left, 1: right), for analysis only
	float last_raw_score_[2] = {0.0f, 0.0f};
	float last_score_[2]     = {0.0f, 0.0f};
	// The next decision of this side (0: left, 1: right) starts the score smoothing from its own score
	void restartScore(int position) { restart_score_[position == 0 ? 0 : 1] = 1; }

	float trackViewRange(float vehicle_speed, float view_range_measurement, float view_range_estimation);

   protected:
	int restart_score_[2] = {0, 0};

	// const int min_reliable_inlier_points = 40;
	const int min_reliable_inlier_points = 10;

	const float score_curvature_derivative_error_weight_ = -473.219677280463f;
	// const float score_curvature_derivative_error_weight_ = -50.0f;

	const float score_curvature_error_weight_ = -1000.0f;
	// const float score_curvature_error_weight_ = -50.0f;

	const float score_heading_angle_error_weight_ = -100.0f;
	// const float score_heading_angle_error_weight_ = -50.0f;

	const float score_offset_error_weight_         = -50.0f;
	const float score_view_range_weight_           = 0.0837363233025948f;
	const float score_inlier_ratio_weight_         = 60.0737934850693f;
	const float score_bias_                        = 20.6663534135422f;
	const float score_insufficient_feature_points_ = 0.5f;
	const float score_unparallel_penalty_          = -10.0f;
	const float score_weight_                      = 0.5f;

	// const float min_score_quality_3_ = 70.0f;
	// const float min_score_quality_2_ = 50.0f;
	// const float min_score_quality_1_ = 40.0f;

	const float min_score_quality_3_ = 35.0f;
	const float min_score_quality_2_ = 25.0f;
	const float min_score_quality_1_ = 20.0f;

	const float view_range_current_weight_ = 0.4f;
	const float view_range_prev_weight_    = 0.6f;
	const float view_range_max_            = 200.0f;

	float left_score_;
	float right_score_;
};
}  // namespace egolane