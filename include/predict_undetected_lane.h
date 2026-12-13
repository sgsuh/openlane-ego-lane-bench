#pragma once

#include <array>

namespace egolane {
class UndetectedLanePrediction {
   public:
	UndetectedLanePrediction();
	virtual ~UndetectedLanePrediction();

	int predictOppositeLane(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float lane_width, float left_view_range, float right_view_range, int left_mark_type, int right_mark_type, float left_mark_width, float right_mark_width, int left_quality, int right_quality, float vehicle_speed, float& left_view_range_out, float& right_view_range_out, std::array<float, 4>& left_curve_out, std::array<float, 4>& right_curve_out);

   protected:
	void prepareLanePrediction(int left_lane_quality, int right_lane_quality, float left_view_range, float right_view_range, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float lane_width, int left_mark_type, int right_mark_type, float left_mark_width, float right_mark_width, float vehicle_speed);

	const int lane_quality_hysteresis_th_      = 10;
	const int lane_quality_hysteresis_release_ = 20;
	const int lane_quality_hysteresis_max_     = 30;
	const int lane_marktype_duration_min_      = 15;

	// const float vehicle_speed_th_ = 60.0f;
	const float vehicle_speed_th_        = 6.0f;
	const float vehicle_position_th_     = 0.2f;
	const float lane_width_weight_       = 0.1f;
	const float lane_view_range_th_      = 30.0f;
	const float lane_width_upbound_      = 3.8f;
	const float lane_width_lowbound_     = 2.8f;
	const float lane_curvature_th_       = 0.005f;
	const float lane_head_angle_diff_th_ = 0.1f;
	const float lane_width_diff_th_      = 0.2f;

	int left_quality_hysteresis_score_;
	int right_quality_hysteresis_score_;

	int left_quality_filtered_;
	int right_quality_filtered_;

	int left_quality_filtered_prev_;
	int right_quality_filtered_prev_;

	int draw_left_virtual_lane_;
	int draw_right_virtual_lane_;

	int left_mark_type_previous_;
	int right_mark_type_previous_;

	int duration_left_mark_type_;
	int duration_right_mark_type_;

	float lane_width_avg_;

	// Set after the first call of predictOppositeLane
	int initialized_ = 0;
};
}  // namespace egolane