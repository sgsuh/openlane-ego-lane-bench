#include <cfloat>
#include <cmath>

#include "common.h"
#include "predict_undetected_lane.h"

namespace egolane {
UndetectedLanePrediction::UndetectedLanePrediction() {
	left_quality_hysteresis_score_  = lane_quality_hysteresis_th_ / 2;
	right_quality_hysteresis_score_ = lane_quality_hysteresis_th_ / 2;

	left_quality_filtered_  = 0;
	right_quality_filtered_ = 0;

	left_quality_filtered_prev_  = 0;
	right_quality_filtered_prev_ = 0;

	draw_left_virtual_lane_  = 0;
	draw_right_virtual_lane_ = 0;

	left_mark_type_previous_  = g_lane_type_none;
	right_mark_type_previous_ = g_lane_type_none;

	duration_left_mark_type_  = 0;
	duration_right_mark_type_ = 0;

	lane_width_avg_ = 3.5f;
}

UndetectedLanePrediction::~UndetectedLanePrediction() {
}

void UndetectedLanePrediction::prepareLanePrediction(int left_lane_quality, int right_lane_quality, float left_view_range, float right_view_range, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float lane_width, int left_mark_type, int right_mark_type, float left_mark_width, float right_mark_width, float vehicle_speed) {
	// Lane quality filtering
	if(left_lane_quality == 3) {
		left_quality_hysteresis_score_ += 20;
	} else if(left_lane_quality == 2) {
		left_quality_hysteresis_score_ += 10;
	} else if(left_lane_quality == 1) {
		left_quality_hysteresis_score_ += 5;
	} else {
		left_quality_hysteresis_score_ -= 20;
	}

	left_quality_hysteresis_score_ = std::max(std::min(left_quality_hysteresis_score_, lane_quality_hysteresis_max_), 0);

	if(left_quality_hysteresis_score_ < lane_quality_hysteresis_th_) {
		left_quality_filtered_ = 0;
	} else if(left_quality_hysteresis_score_ < lane_quality_hysteresis_release_ && !left_quality_filtered_) {
		left_quality_filtered_ = 0;
	} else {
		// Left lane is valid
		left_quality_filtered_ = 1;
	}

	if(!left_quality_filtered_ && left_quality_filtered_prev_) {
		draw_left_virtual_lane_ = 1;
	} else if(left_quality_filtered_) {
		draw_left_virtual_lane_ = 0;
	}

	if(right_lane_quality == 3) {
		right_quality_hysteresis_score_ += 20;
	} else if(right_lane_quality == 2) {
		right_quality_hysteresis_score_ += 10;
	} else if(right_lane_quality == 1) {
		right_quality_hysteresis_score_ += 5;
	} else {
		right_quality_hysteresis_score_ -= 20;
	}

	right_quality_hysteresis_score_ = std::max(std::min(right_quality_hysteresis_score_, lane_quality_hysteresis_max_), 0);

	if(right_quality_hysteresis_score_ < lane_quality_hysteresis_th_) {
		right_quality_filtered_ = 0;
	} else if(right_quality_hysteresis_score_ < lane_quality_hysteresis_release_ && !right_quality_filtered_) {
		right_quality_filtered_ = 0;
	} else {
		// Right lane is valid
		right_quality_filtered_ = 1;
	}

	if(!right_quality_filtered_ && right_quality_filtered_prev_) {
		draw_right_virtual_lane_ = 1;
	} else if(right_quality_filtered_) {
		draw_right_virtual_lane_ = 0;
	}

	// Calculate lane mark type duration
	if(left_mark_type != g_lane_type_none && left_mark_type == left_mark_type_previous_) {
		duration_left_mark_type_++;
		duration_left_mark_type_ = std::min(duration_left_mark_type_, 100);
	} else {
		duration_left_mark_type_ = 0;
	}

	if(right_mark_type != g_lane_type_none && right_mark_type == right_mark_type_previous_) {
		duration_right_mark_type_++;
		duration_right_mark_type_ = std::min(duration_right_mark_type_, 100);
	} else {
		duration_right_mark_type_ = 0;
	}

	// Calculate average lane width
	float vehicle_position_in_lane = (!lane_width) ? FLT_MAX : (left_curve[3] + right_curve[3]) / lane_width;

	if(left_quality_filtered_ && right_quality_filtered_) {
		float vehicle_speed_weight = vehicle_speed / vehicle_speed_th_;
		float lane_quality_weight  = 0.0f;

		if(left_lane_quality >= 2 && right_lane_quality >= 2) {
			lane_quality_weight = 1.0f;
		}

		if(left_lane_quality == 3 && right_lane_quality == 3) {
			lane_quality_weight = lane_quality_weight * 1.3f;
		}

		float lane_width_weight = lane_width_weight_ * ((std::abs(vehicle_position_in_lane) <= vehicle_position_th_) + (duration_left_mark_type_ >= lane_marktype_duration_min_ && duration_right_mark_type_ >= lane_marktype_duration_min_) + (left_view_range >= lane_view_range_th_ && right_view_range >= lane_view_range_th_) + (left_mark_width > 0 && right_mark_width > 0) + (lane_width <= lane_width_upbound_ && lane_width >= lane_width_lowbound_));

		float learning_rate = std::min(lane_width_weight * vehicle_speed_weight, 1.0f);

		// wavg[n] = (1 - r) * wavg[n - 1] * r * wcur
		lane_width_avg_ = ((1.0f - learning_rate) * lane_width_avg_) + (learning_rate * lane_width);
	}
}

int UndetectedLanePrediction::predictOppositeLane(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float lane_width, float left_view_range, float right_view_range, int left_mark_type, int right_mark_type, float left_mark_width, float right_mark_width, int left_quality, int right_quality, float vehicle_speed, float& left_view_range_out, float& right_view_range_out, std::array<float, 4>& left_curve_out, std::array<float, 4>& right_curve_out) {
	static int initialized          = 0;
	int        lane_prediction_flag = 0;

	if(initialized) {
		prepareLanePrediction(left_quality, right_quality, left_view_range, right_view_range, left_curve, right_curve, lane_width, left_mark_type, right_mark_type, left_mark_width, right_mark_width, vehicle_speed);

		if(draw_left_virtual_lane_ && !draw_right_virtual_lane_ && std::abs(right_curve[1]) < lane_curvature_th_) {
			if(left_view_range > lane_view_range_th_ && std::abs(left_curve[2] - right_curve[2]) < lane_head_angle_diff_th_ && std::abs(left_curve[3] - right_curve[3] - lane_width_avg_) < lane_width_diff_th_) {
				left_curve_out  = left_curve;
				right_curve_out = right_curve;

				left_view_range_out  = left_view_range;
				right_view_range_out = right_view_range;
			} else {
				left_curve_out  = right_curve;
				right_curve_out = right_curve;

				left_curve_out[3] += lane_width_avg_;

				left_view_range_out  = right_view_range;
				right_view_range_out = right_view_range;

				lane_prediction_flag |= 0x02;
			}
		} else if(!draw_left_virtual_lane_ && draw_right_virtual_lane_ && std::abs(left_curve[1]) < lane_curvature_th_) {
			if(right_view_range > lane_view_range_th_ && std::abs(left_curve[2] - right_curve[2]) < lane_head_angle_diff_th_ && std::abs(left_curve[3] - right_curve[3] - lane_width_avg_) < lane_width_diff_th_) {
				left_curve_out  = left_curve;
				right_curve_out = right_curve;

				left_view_range_out  = left_view_range;
				right_view_range_out = right_view_range;
			} else {
				left_curve_out  = left_curve;
				right_curve_out = left_curve;

				right_curve_out[3] -= lane_width_avg_;

				left_view_range_out  = left_view_range;
				right_view_range_out = left_view_range;

				lane_prediction_flag |= 0x01;
			}
		} else {
			left_curve_out  = left_curve;
			right_curve_out = right_curve;

			left_view_range_out  = left_view_range;
			right_view_range_out = right_view_range;

			lane_prediction_flag = 0;
		}
	} else {
		left_curve_out  = left_curve;
		right_curve_out = right_curve;

		left_view_range_out  = left_view_range;
		right_view_range_out = right_view_range;

		lane_prediction_flag = 0;
	}

	// Update parameters
	initialized                  = 1;
	left_quality_filtered_prev_  = left_quality_filtered_;
	right_quality_filtered_prev_ = right_quality_filtered_;
	left_mark_type_previous_     = left_mark_type;
	right_mark_type_previous_    = right_mark_type;

	return lane_prediction_flag;
}
}  // namespace egolane