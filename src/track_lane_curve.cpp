#include <cmath>

#include "track_lane_curve.h"

namespace egolane {
LaneCurveTrack::LaneCurveTrack() {
}

LaneCurveTrack::~LaneCurveTrack() {
}

void LaneCurveTrack::updateStateTransitionMatrix(KalmanFilter5x5& kalman_filter, float v, float yaw) {
	float vx;

	if(yaw == 0.0f) {
		vx = v;
	} else {
		vx = v * std::sin(yaw) / yaw;
	}

	kalman_filter.a_.setZero();

	kalman_filter.a_(0, 0) = 1.0f;
	kalman_filter.a_(1, 0) = 3.0f * vx;
	kalman_filter.a_(1, 1) = 1.0f;
	kalman_filter.a_(2, 0) = 3.0f * vx * vx;
	kalman_filter.a_(2, 1) = 2.0f * vx;
	kalman_filter.a_(2, 2) = 1.0f;
	kalman_filter.a_(2, 4) = -1.0f;
	kalman_filter.a_(3, 0) = vx * vx * vx;
	kalman_filter.a_(3, 1) = vx * vx;
	kalman_filter.a_(3, 2) = vx;
	kalman_filter.a_(3, 3) = 1.0f;
	kalman_filter.a_(3, 4) = -vx;
	kalman_filter.a_(4, 4) = 1.0f;
}

void LaneCurveTrack::initializeKalmanFilter(KalmanFilter5x5& kalman_filter, std::array<float, 4>& curve, float yaw, float v) {
	// Initialize state transition matrix
	updateStateTransitionMatrix(kalman_filter, v, yaw);

	// Initialize measurement matrix
	kalman_filter.h_.setIdentity();

	// Initialize error covariance matrix
	kalman_filter.p_.setZero();

	kalman_filter.p_(0, 0) = 0.0001f;
	kalman_filter.p_(1, 1) = 0.01f;
	kalman_filter.p_(2, 2) = 1.0f;
	kalman_filter.p_(3, 3) = 1.0f;
	kalman_filter.p_(4, 4) = 10.0f;

	// Process noise covariance matrix
	kalman_filter.q_.setZero();

	kalman_filter.q_(0, 0) = 0.00001f;
	kalman_filter.q_(1, 1) = 0.001;
	kalman_filter.q_(2, 2) = 0.1f;
	kalman_filter.q_(3, 3) = 0.1f;
	kalman_filter.q_(4, 4) = 0.001f;

	// Measurement noise covariance matrix
	kalman_filter.r_.setZero();

	kalman_filter.r_(0, 0) = 0.00001f;
	kalman_filter.r_(1, 1) = 0.001f;
	kalman_filter.r_(2, 2) = 0.1f;
	kalman_filter.r_(3, 3) = 1.0f;
	kalman_filter.r_(4, 4) = 0.01f;

	// State vector
	kalman_filter.x_(0, 0) = curve[0];
	kalman_filter.x_(1, 0) = curve[1];
	kalman_filter.x_(2, 0) = curve[2];
	kalman_filter.x_(3, 0) = curve[3];
	kalman_filter.x_(4, 0) = yaw;
}

void LaneCurveTrack::initializeLaneTrack(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float yaw_rate, float vehicle_speed) {
	float vehicle_speed_mps = vehicle_speed / 3.6f;  // vehicle speed in m/s

	float vehicle_unit_speed = vehicle_speed_mps / 10.0f;  // v(m/s) * dt

	float vehicle_phi = yaw_rate / 10.0f;  // phi = yaw rate * dt

	initializeKalmanFilter(kalman_filter_left_, left_curve, vehicle_phi * M_PI / 180.0f, vehicle_unit_speed);
	initializeKalmanFilter(kalman_filter_right_, right_curve, vehicle_phi * M_PI / 180.0f, vehicle_unit_speed);
}

void LaneCurveTrack::trackFeaturePoints(float dx, float dy, float vehicle_yaw, CurveParam& curve_param) {
	// If the feature points to track are valid, put them into the feature array and perform ransac process compute the sin and cos of the vhicle yaw
	float sin_yaw = std::sin(-vehicle_yaw);
	float cos_yaw = std::cos(-vehicle_yaw);

	// Track left features
	if(curve_param.left_track_valid_ == 1) {
		for(int index_i = 0; index_i < curve_param.num_left_tracked_feature_; ++index_i) {
			// x(t) = (x(t - 1) - dx) cos(phi) + (y(t - 1) - dy) sin(phi)
			// y(t) = -(x(t - 1) - dx) sin(phi) + (y(t - 1) - dy) cos(phi)
			// Estimate the current position of the left nearest feature point using vehicle egomotion
			float x_track = (curve_param.left_tracked_feature_x_[index_i] - dx) * cos_yaw - (curve_param.left_tracked_feature_y_[index_i] - dy) * sin_yaw;
			float y_track = (curve_param.left_tracked_feature_x_[index_i] - dx) * sin_yaw + (curve_param.left_tracked_feature_y_[index_i] - dy) * cos_yaw;

			curve_param.left_tracked_feature_x_[index_i] = x_track;
			curve_param.left_tracked_feature_y_[index_i] = y_track;
		}
	}

	// Track right features
	if(curve_param.right_track_valid_ == 1) {
		for(int index_i = 0; index_i < curve_param.num_right_tracked_feature_; ++index_i) {
			// Estimate the current position of the right nearest feature point using vehicle egomotion
			float x_track = (curve_param.right_tracked_feature_x_[index_i] - dx) * cos_yaw - (curve_param.right_tracked_feature_y_[index_i] - dy) * sin_yaw;
			float y_track = (curve_param.right_tracked_feature_x_[index_i] - dx) * sin_yaw + (curve_param.right_tracked_feature_y_[index_i] - dy) * cos_yaw;

			curve_param.right_tracked_feature_x_[index_i] = x_track;
			curve_param.right_tracked_feature_y_[index_i] = y_track;
		}
	}
}

void LaneCurveTrack::predictKalmanFilter(KalmanFilter5x5& kalman_filter) {
	// Predict state
	// xp = a * x
	kalman_filter.xp_ = kalman_filter.a_ * kalman_filter.x_;

	// Predict noise covariance matrix
	// pp = a * p * at + q
	kalman_filter.pp_ = kalman_filter.a_ * kalman_filter.p_ * kalman_filter.a_.transpose() + kalman_filter.q_;
}

float LaneCurveTrack::computeMahalanobisDistance(KalmanFilter5x5& kalman_filter, std::array<float, 5>& z) {
	Eigen::Matrix<float, 5, 5> inv_p = kalman_filter.p_.fullPivLu().permutationP().inverse();
	Eigen::Matrix<float, 5, 1> error;

	for(int i = 0; i < 5; ++i) {
		error(i, 0) = kalman_filter.xp_(i, 0) - z[i];
	}

	error(1, 0) *= curvature_prediction_error_weight_;

	Eigen::Matrix<float, 1, 1> mahalanobis_error = error.transpose() * (inv_p * error);

	return mahalanobis_error(0, 0);
}

void LaneCurveTrack::correctKalmanFilter(KalmanFilter5x5& kalman_filter, std::array<float, 5>& z) {
	// Compute kalman gain
	// k = pp * ht * inv(h * pp * ht + r)
	Eigen::Matrix<float, 5, 5> k = kalman_filter.pp_ * kalman_filter.h_.transpose() * (kalman_filter.h_ * kalman_filter.pp_ * kalman_filter.h_.transpose() + kalman_filter.r_).inverse();

	// Correct state vector
	// x = xp + k * (z - h * xp)
	Eigen::Matrix<float, 5, 1> z_mat;

	for(int i = 0; i < 5; ++i) {
		z_mat(i, 0) = z[i];
	}

	kalman_filter.x_ = kalman_filter.xp_ + k * (z_mat - kalman_filter.h_ * kalman_filter.xp_);

	// Correct error covariance matrix
	// p = (i - k * h) * pp
	Eigen::Matrix<float, 5, 5> i5 = Eigen::Matrix<float, 5, 5>::Identity();

	kalman_filter.p_ = (i5 - k * kalman_filter.h_) * kalman_filter.pp_;
}

std::array<float, 4> LaneCurveTrack::trackLaneCurve(std::array<float, 4>& curve_param, int& initialization_flag, float vehicle_speed, float yaw_rate, float time_step, int lane_position, int equation_valid, int corrected_roi) {
	std::array<float, 4> prediction_error{};

	const float pi = M_PI;

	// Vehicle speed in m/s
	float vehicle_speed_mps = vehicle_speed / 3.6f;

	// v(m/s) * dt
	float vehicle_unit_speed = vehicle_speed_mps * time_step;

	// Yaw rate noise filtering
	if(vehicle_speed < max_speed_to_ignore_yaw_ && std::abs(yaw_rate) < max_yaw_rate_noise_) {
		yaw_rate = 0.0f;
	}

	// Phi = yawrate * dt
	float vehicle_phi = yaw_rate * time_step;

	float c3 = curve_param[0];
	float c2 = curve_param[1];
	float c1 = curve_param[2];
	float c0 = curve_param[3];

	std::array<float, 5> measurement5;
	float                max_prediction_error = max_tracking_mahalanobis_distance_;

	if(std::abs(yaw_rate) > min_sharp_curve_yaw_rate_) {
		max_prediction_error = max_tracking_mahalanobis_distance_sharp_curve_;
	}

	initialized_[lane_position == 0 ? 0 : 1] = 0;

	// If kalman filter is not initialized
	if((initialization_flag == 0 || corrected_roi != 0) && equation_valid == 1) {
		initialized_[lane_position == 0 ? 0 : 1] = 1;

		if(lane_position == 0) {
			initializeKalmanFilter(kalman_filter_left_, curve_param, vehicle_phi * M_PI / 180.0f, vehicle_unit_speed);
		} else {
			initializeKalmanFilter(kalman_filter_right_, curve_param, vehicle_phi * M_PI / 180.0f, vehicle_unit_speed);
		}

		// When the kalman filter is initialized, reset the prediction error vector
		for(int i = 0; i < 4; ++i) {
			prediction_error[i] = 1.0f;
		}

		initialization_flag = 1;

		// If kalman filter is initialized and measurement is valid, perform measurement update.
	} else if(equation_valid == 1) {
		if(lane_position == 0) {
			updateStateTransitionMatrix(kalman_filter_left_, vehicle_unit_speed, vehicle_phi * M_PI / 180.0f);
			predictKalmanFilter(kalman_filter_left_);

			measurement5[0] = c3;
			measurement5[1] = c2;
			measurement5[2] = c1;
			measurement5[3] = c0;
			measurement5[4] = vehicle_phi * M_PI / 180.0f;

			// Compute mahalanobis error
			float mahalanobis_error = computeMahalanobisDistance(kalman_filter_left_, measurement5);

			if(mahalanobis_error > max_prediction_error) {
				kalman_filter_left_.x_ = kalman_filter_left_.xp_;
				kalman_filter_left_.p_ = kalman_filter_left_.pp_;
			} else {
				correctKalmanFilter(kalman_filter_left_, measurement5);
			}

			prediction_error[0] = kalman_filter_left_.xp_(0, 0) - c3;
			prediction_error[1] = kalman_filter_left_.xp_(1, 0) - c2;
			prediction_error[2] = kalman_filter_left_.xp_(2, 0) - c1;
			prediction_error[3] = kalman_filter_left_.xp_(3, 0) - c0;
		} else {
			updateStateTransitionMatrix(kalman_filter_right_, vehicle_unit_speed, vehicle_phi * M_PI / 180.0f);
			predictKalmanFilter(kalman_filter_right_);

			measurement5[0] = c3;
			measurement5[1] = c2;
			measurement5[2] = c1;
			measurement5[3] = c0;
			measurement5[4] = vehicle_phi * M_PI / 180.0f;

			// Compute mahalanobis error
			float mahalanobis_error = computeMahalanobisDistance(kalman_filter_right_, measurement5);

			if(mahalanobis_error > max_prediction_error && corrected_roi == 0) {
				// if(mahalanobis_error > max_prediction_error) {
				kalman_filter_right_.x_ = kalman_filter_right_.xp_;
				kalman_filter_right_.p_ = kalman_filter_right_.pp_;
			} else {
				correctKalmanFilter(kalman_filter_right_, measurement5);
			}

			prediction_error[0] = kalman_filter_right_.xp_(0, 0) - c3;
			prediction_error[1] = kalman_filter_right_.xp_(1, 0) - c2;
			prediction_error[2] = kalman_filter_right_.xp_(2, 0) - c1;
			prediction_error[3] = kalman_filter_right_.xp_(3, 0) - c0;
		}
	} else {
		initialization_flag = 0;
	}

	if(lane_position == 0) {
		curve_param[0] = kalman_filter_left_.x_(0, 0);
		curve_param[1] = kalman_filter_left_.x_(1, 0);
		curve_param[2] = kalman_filter_left_.x_(2, 0);
		curve_param[3] = kalman_filter_left_.x_(3, 0);
	} else {
		curve_param[0] = kalman_filter_right_.x_(0, 0);
		curve_param[1] = kalman_filter_right_.x_(1, 0);
		curve_param[2] = kalman_filter_right_.x_(2, 0);
		curve_param[3] = kalman_filter_right_.x_(3, 0);
	}

	return prediction_error;
}

}  // namespace egolane