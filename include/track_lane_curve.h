#pragma once

#include <array>

#include "common.h"
#include "kalman_filter.h"

namespace egolane {
class LaneCurveTrack {
   public:
	LaneCurveTrack();
	virtual ~LaneCurveTrack();

	void initializeLaneTrack(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float yaw_rate, float vehicle_speed);
	void trackFeaturePoints(float dx, float dy, float vehicle_yaw, CurveParam& curve_param);

	std::array<float, 4> trackLaneCurve(std::array<float, 4>& curve_param, int& initialization_flag, float vehicle_speed, float yaw_rate, float time_step, int lane_position, int equation_valid, int corrected_roi);

	// 1 if the kalman filter of the side (0: left, 1: right) was (re)initialized in the last call
	int initialized_[2] = {0, 0};

   protected:
	void initializeKalmanFilter(KalmanFilter5x5& kalman_filter, std::array<float, 4>& curve, float yaw, float v);
	void updateStateTransitionMatrix(KalmanFilter5x5& kalman_filter, float v, float yaw);
	void predictKalmanFilter(KalmanFilter5x5& kalman_filter);
	void correctKalmanFilter(KalmanFilter5x5& kalman_filter, std::array<float, 5>& z);

	float computeMahalanobisDistance(KalmanFilter5x5& kalman_filter, std::array<float, 5>& z);

	const float max_speed_to_ignore_yaw_           = 20.0f;
	const float max_yaw_rate_noise_                = 0.6f;
	const float max_tracking_mahalanobis_distance_ = 0.07f;
	// const float max_tracking_mahalanobis_distance_ = 0.15f;
    
	const float max_tracking_mahalanobis_distance_sharp_curve_ = 0.15f;
	const float min_sharp_curve_yaw_rate_                      = 4.5f;
	const float curvature_prediction_error_weight_             = 2.0f;
	// const float curvature_prediction_error_weight_ = 1.0f;

	KalmanFilter5x5 kalman_filter_left_;
	KalmanFilter5x5 kalman_filter_right_;
};
}  // namespace egolane