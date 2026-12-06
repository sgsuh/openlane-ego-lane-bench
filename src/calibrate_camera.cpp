#include <iostream>

#include <Eigen/Core>
#include <opencv2/core/eigen.hpp>
#include <opencv2/opencv.hpp>

#include "calibrate_camera.h"

namespace egolane {
CameraCalibration::CameraCalibration(const Eigen::Matrix3f& intrinsic, const Eigen::Matrix4f& extrinsic) {
	// Lane detection runs on the quarter resized image
	new_matrix_ = Eigen::Matrix3f::Identity();

	new_matrix_(0, 0) = intrinsic(0, 0) / 4.0f;
	new_matrix_(0, 2) = intrinsic(0, 2) / 4.0f;
	new_matrix_(1, 1) = intrinsic(1, 1) / 4.0f;
	new_matrix_(1, 2) = intrinsic(1, 2) / 4.0f;

	// World coordinate: origin on the ground right below the camera, x forward, y left
	// Direction vectors of the world axes expressed in the optical camera coordinate (x right, y down, z forward)
	Eigen::Matrix3f optical_from_camera;

	optical_from_camera << 0.0f, -1.0f, 0.0f,
	    0.0f, 0.0f, -1.0f,
	    1.0f, 0.0f, 0.0f;

	Eigen::Matrix3f optical_from_vehicle = optical_from_camera * extrinsic.block<3, 3>(0, 0).transpose();

	const float camera_height = extrinsic(2, 3);

	// computeProjectionMatrix() uses the columns as (right, up, forward)
	rotation_matrix_.col(0) = -optical_from_vehicle.col(1);
	rotation_matrix_.col(1) = optical_from_vehicle.col(2);
	rotation_matrix_.col(2) = optical_from_vehicle.col(0);

	translation_matrix_ = Eigen::MatrixXf(3, 1);
	translation_matrix_ = -camera_height * optical_from_vehicle.col(2);

	computeProjectionMatrix(rotation_matrix_, translation_matrix_);
	computeCameraVanishingPoint(vanishing_x0_, vanishing_y0_);

	// auto_fix_delta_yaw_ = 0.0f;
	// auto_fix_delta_horizon_ = 3.0f;

	auto_fix_delta_yaw_     = 0.0f;
	auto_fix_delta_horizon_ = 0.0f;
	auto_fix_yaw_           = vanishing_x0_ + auto_fix_delta_yaw_;
	auto_fix_horizon_       = vanishing_y0_ + auto_fix_delta_horizon_;
	default_horizon_        = auto_fix_horizon_;
	default_yaw_            = auto_fix_yaw_;

	correctProjectionMatrix(auto_fix_yaw_, auto_fix_horizon_);

	init_auto_fix_          = 0;
	single_calib_init_flag_ = 1;
}

CameraCalibration::~CameraCalibration() {
}

void CameraCalibration::computeProjectionMatrix(Eigen::Matrix3f& r, Eigen::MatrixXf& t) {
	Eigen::Matrix3f rt;

	// Convert the coordinate system
	rt(0, 0) = r(0, 2);
	rt(0, 1) = -r(0, 0);
	rt(0, 2) = t(0, 0);
	rt(1, 0) = r(1, 2);
	rt(1, 1) = -r(1, 0);
	rt(1, 2) = t(1, 0);
	rt(2, 0) = r(2, 2);
	rt(2, 1) = -r(2, 0);
	rt(2, 2) = t(2, 0);

	// Multiply intrinsic camera parameter matrix k
	pm_ = new_matrix_ * rt;

	// Matrix inverse
	inv_pm_ = pm_.inverse();
}

void CameraCalibration::correctProjectionMatrix(float van_x, float van_y) {
	float vanishing_x0;
	float vanishing_y0;

	computeCameraVanishingPoint(vanishing_x0, vanishing_y0);

	float error_u = van_x - vanishing_x0;
	float error_v = van_y - vanishing_y0;

	float roll_angle = 0.0f;

	float pitch = error_v / new_matrix_(1, 1);
	float yaw   = error_u / new_matrix_(0, 0);

	// Rotation with respecte to z-axis (Roll)
	Eigen::Matrix3f rz;

	rz << std::cos(roll_angle), -std::sin(roll_angle), 0.0f,
	    std::sin(roll_angle), std::cos(roll_angle), 0.0f,
	    0.0f, 0.0f, 1.0f;

	// Rotation with respect to x-axis (Pitch)
	Eigen::Matrix3f rx;

	rx << 1.0f, 0.0f, 0.0f,
	    0.0f, std::cos(pitch), -std::sin(pitch),
	    0.0f, std::sin(pitch), std::cos(pitch);

	// Rotation with respect to y-axis (Yaw)
	Eigen::Matrix3f ry;

	ry << std::cos(yaw), 0.0f, std::sin(yaw),
	    0.0f, 1.0f, 0.0f,
	    -std::sin(yaw), 0.0f, std::cos(yaw);

	Eigen::Matrix3f rt = rx * ry * rz * rotation_matrix_;

	// Compute projection matrix and its inverse
	computeProjectionMatrix(rt, translation_matrix_);
}

void CameraCalibration::computeCameraVanishingPoint(float& u, float& v) {
	u = pm_(0, 0) / pm_(2, 0);
	v = pm_(1, 0) / pm_(2, 0);
}

void CameraCalibration::convertWorld2Image(float x, float y, float& u, float& v) {
	float wu = pm_(0, 0) * x + pm_(0, 1) * y + pm_(0, 2);
	float wv = pm_(1, 0) * x + pm_(1, 1) * y + pm_(1, 2);
	float w  = pm_(2, 0) * x + pm_(2, 1) * y + pm_(2, 2);

	u = wu / w;
	v = wv / w;
}

void CameraCalibration::convertImage2World(float u, float v, float& x, float& y) {
	float wx = inv_pm_(0, 0) * u + inv_pm_(0, 1) * v + inv_pm_(0, 2);
	float wy = inv_pm_(1, 0) * u + inv_pm_(1, 1) * v + inv_pm_(1, 2);
	float w  = inv_pm_(2, 0) * u + inv_pm_(2, 1) * v + inv_pm_(2, 2);

	x = wx / w;
	y = wy / w;
}

void CameraCalibration::convertLineWorld2Image(float slope_world, float offset_world, float& slope_image, float& offset_image) {
	Eigen::Matrix<float, 2, 2> a;

	a(0, 0) = pm_(1, 0) + pm_(1, 1) * slope_world;
	a(0, 1) = pm_(2, 0) + pm_(2, 1) * slope_world;
	a(1, 0) = pm_(1, 2) + pm_(1, 1) * offset_world;
	a(1, 1) = pm_(2, 2) + pm_(2, 1) * offset_world;

	Eigen::Matrix<float, 2, 1> b;

	b(0, 0) = pm_(0, 0) + pm_(1, 1) * slope_world;
	b(1, 0) = pm_(0, 2) + pm_(1, 1) * offset_world;

	Eigen::Matrix<float, 2, 1> x = a.fullPivLu().solve(b);

	slope_image  = x(0, 0);
	offset_image = x(1, 0);
}

void CameraCalibration::initializeSPC(float van_u, float van_v) {
	estimated_van_u_ = van_u;
	estimated_van_v_ = van_v;

	// Initialize min/max horizon and yaw
	min_horizon_ = 0xfff;
	max_horizon_ = -0xfff;
	min_yaw_     = 0xfff;
	max_yaw_     = -0xfff;

	spc_status_      = status_running_;
	num_calib_frame_ = 0;
}

void CameraCalibration::estimateVanishingPoint(float um, float vm, float& ue, float& ve) {
	estimated_van_u_ = estimated_van_u_ * previous_vanishing_point_weight_ + um * current_vanishing_point_weight_;
	estimated_van_v_ = estimated_van_v_ * previous_vanishing_point_weight_ + vm * current_vanishing_point_weight_;

	// Estimate of vanishing point (u, v)
	ue = estimated_van_u_;
	ve = estimated_van_v_;
}

int CameraCalibration::calibAutoFix(float current_auto_fix_u, float current_auto_fix_v, float measure_u, float measure_v, float& estimated_u, float& estimated_v, float vehicle_yaw, float vehicle_speed, int op_mode) {
	int ret_value       = status_running_;
	int correction_flag = 0;

	// Test for vehicle speed and vehicle yaw
	if(vehicle_speed < min_vehicle_speed_ || vehicle_yaw > max_yaw_rate_range_ || vehicle_yaw < -max_yaw_rate_range_) {
		return status_invalid_frame_;
	}

	// Kalman filtering
	estimateVanishingPoint(measure_u, measure_v, estimated_u, estimated_v);

	// Increase the number of frame processed to estimate kalman filter
	num_calib_frame_++;

	// Compute yaw and horizon error
	float yaw_error     = current_auto_fix_u - estimated_u;
	float horizon_error = current_auto_fix_v - estimated_v;

	// Update min/max horizon
	if(horizon_error < min_horizon_) {
		min_horizon_ = horizon_error;
	}

	if(horizon_error > max_horizon_) {
		max_horizon_ = horizon_error;
	}

	// Update min/max yaw
	if(yaw_error < min_yaw_) {
		min_yaw_ = yaw_error;
	}

	if(yaw_error > max_yaw_) {
		max_yaw_ = yaw_error;
	}

	float horizon_range = max_horizon_ - min_horizon_;
	float yaw_range     = max_yaw_ - min_yaw_;

	// Test for convergence
	if(std::abs(horizon_range) >= pitch_convergence_range_ || std::abs(yaw_range) >= yaw_convergence_range_) {
		num_calib_frame_ = 1;

		min_horizon_ = 0xfff;
		max_horizon_ = -0xfff;
		min_yaw_     = 0xfff;
		max_yaw_     = -0xfff;
	}

	if((num_calib_frame_ % spc_num_calib_frame_ == 0) || (num_calib_frame_ % auto_fix_num_calib_frame_ == 0)) {
		// Auto fix is processed when spc is being operated or the horizon error is greater than the threshold
		if(op_mode == operation_mode_spc_ || (op_mode == operation_mode_autofix_ && (std::abs(horizon_error) >= autofix_horizon_threshold_ || std::abs(yaw_error) >= autofix_yaw_threshold_))) {
			correction_flag = 1;
		}

		// Test for convergence
		if(correction_flag == 1) {
			// Test for success
			if(estimated_u < max_yaw_range_ && estimated_u > min_yaw_range_ && estimated_v < max_horizon_range_ && estimated_v > min_horizon_range_) {
				// Bound the auto fix angle to prevent mis-correction
				if(estimated_u > current_auto_fix_u + yaw_bound_) {
					estimated_u = current_auto_fix_u + yaw_bound_;
				} else if(estimated_u < current_auto_fix_u - yaw_bound_) {
					estimated_u = current_auto_fix_u - yaw_bound_;
				}

				if(estimated_v > current_auto_fix_v + horizon_bound_) {
					estimated_v = current_auto_fix_v + horizon_bound_;
				} else if(estimated_v < current_auto_fix_v - horizon_bound_) {
					estimated_v = current_auto_fix_v - horizon_bound_;
				}

				// Vanishing point is converged and in the acceptable range
				ret_value = status_success_;
			} else {
				// Converged but vanishing point is not in the acceptable range
				ret_value = status_out_of_range_;
			}
		} else if(op_mode == operation_mode_spc_ && num_calib_frame_ == max_calib_frame_) {
			ret_value        = status_timeout_;
			num_calib_frame_ = 0;
		}

		// Reset min/max horizon and yaw at every frames
		min_horizon_ = 0xfff;
		max_horizon_ = -0xfff;
		min_yaw_     = 0xfff;
		max_yaw_     = -0xfff;

		if(op_mode == operation_mode_autofix_) {
			num_calib_frame_ = 0;
		}
	}

	return ret_value;
}

int CameraCalibration::autoFixRotation(float vehicle_speed, float yaw_rate, float lane_vanishing_x, float lane_vanishing_y) {
	int ret_val = 0;

	// If the autofix routine is not initialized yet
	if(init_auto_fix_ == 0) {
		float van_calib_u;
		float van_calib_v;

		computeCameraVanishingPoint(van_calib_u, van_calib_v);

		van_estimated_x_ = van_calib_u;
		van_estimated_y_ = van_calib_v;

		initializeSPC(auto_fix_yaw_, auto_fix_horizon_);

		// Initialized
		init_auto_fix_ = 1;
	} else {
		int auto_fix_result = calibAutoFix(auto_fix_yaw_, auto_fix_horizon_, lane_vanishing_x, lane_vanishing_y, van_estimated_x_, van_estimated_y_, yaw_rate, vehicle_speed, operation_mode_autofix_);

		// If stable vanishing point to be used in autofix is found
		if(auto_fix_result == status_success_) {
			// Update autofix vanishing point
			auto_fix_yaw_     = van_estimated_x_;
			auto_fix_horizon_ = van_estimated_y_;

			auto_fix_delta_yaw_     = auto_fix_yaw_ - vanishing_x0_;
			auto_fix_delta_horizon_ = auto_fix_horizon_ - vanishing_y0_;

			ret_val = 1;
		}
	}

	return ret_val;
}

int CameraCalibration::isAvailabilityCurrentLane(int lane_quality, float view_range_estimation, std::array<float, 4>& curve, int single_calib_init_flag) {
	float weighting_factor = 1.0f;

	if(single_calib_init_flag) {
		weighting_factor = 0.9f;
	}

	if(lane_quality < thres_lane_quality_calib_) {
		return 0;
	}

	if(view_range_estimation < thres_viewrange_calib_) {
		return 0;
	}

	if(std::abs(curve[1]) > thres_curvature_calib_ * weighting_factor) {
		return 0;
	}

	if(std::abs(curve[2]) > thres_heading_ang_calib_ * weighting_factor) {
		return 0;
	}

	return 1;
}

void CameraCalibration::calculateVanishingDataLane(CurveParam& curve_param, int is_available_lane_left, int is_available_lane_right) {
	static int num_cons_lane_loss_both  = 0;
	static int num_cons_lane_loss_left  = 0;
	static int num_cons_lane_loss_right = 0;

	// Calculate if both lane is available
	if(is_available_lane_left == 1 && is_available_lane_right == 1) {
		float left_line_slope;
		float left_line_offset;
		float right_line_slope;
		float right_line_offset;

		convertLineWorld2Image(curve_param.left_curve_[2], curve_param.left_curve_[3], left_line_slope, left_line_offset);
		convertLineWorld2Image(curve_param.right_curve_[2], curve_param.right_curve_[3], right_line_slope, right_line_offset);

		float both_lane_van_v = (right_line_offset - left_line_offset) / (left_line_slope - right_line_slope);
		float both_lane_van_u = left_line_slope * both_lane_van_v + left_line_offset;

		num_both_lane_van_uv_++;
		sum_both_lane_van_u_ += both_lane_van_u;
		sum_square_both_lane_van_u_ += both_lane_van_u * both_lane_van_u;
		sum_both_lane_van_v_ += both_lane_van_v;
		sum_square_both_lane_van_v_ += both_lane_van_v * both_lane_van_v;

		num_cons_lane_loss_both = 0;
	} else {
		num_cons_lane_loss_both = std::min(num_cons_lane_loss_both++, 255);

		if(num_cons_lane_loss_both > static_cast<int>(thres_num_cons_laneloss_)) {
			num_both_lane_van_uv_       = 0;
			sum_both_lane_van_u_        = 0.0f;
			sum_square_both_lane_van_u_ = 0.0f;
			sum_both_lane_van_v_        = 0.0f;
			sum_square_both_lane_van_v_ = 0.0f;
		}
	}

	if(is_available_lane_left == 1) {
		float left_line_slope;
		float left_line_offset;

		convertLineWorld2Image(curve_param.left_curve_[2], curve_param.left_curve_[3], left_line_slope, left_line_offset);

		float left_van_v = (auto_fix_yaw_ - left_line_offset) / left_line_slope;

		num_left_van_v_++;
		sum_left_van_v_ += left_van_v;
		sum_square_left_van_v_ += left_van_v * left_van_v;

		num_cons_lane_loss_left = 0;
	} else {
		num_cons_lane_loss_left = std::min(num_cons_lane_loss_left++, 255);

		if(num_cons_lane_loss_left > static_cast<int>(thres_num_cons_laneloss_)) {
			num_left_van_v_        = 0;
			sum_left_van_v_        = 0.0f;
			sum_square_left_van_v_ = 0.0f;
		}
	}

	if(is_available_lane_right == 1) {
		float right_line_slope;
		float right_line_offset;

		convertLineWorld2Image(curve_param.right_curve_[2], curve_param.right_curve_[3], right_line_slope, right_line_offset);

		float right_van_v = (auto_fix_yaw_ - right_line_offset) / right_line_slope;

		num_right_van_v_++;
		sum_right_van_v_ += right_van_v;
		sum_square_right_van_v_ += right_van_v * right_van_v;

		num_cons_lane_loss_right = 0;
	} else {
		num_cons_lane_loss_right = std::min(num_cons_lane_loss_right++, 255);

		if(num_cons_lane_loss_right > static_cast<int>(thres_num_cons_laneloss_)) {
			num_right_van_v_        = 0;
			sum_right_van_v_        = 0.0f;
			sum_square_right_van_v_ = 0.0f;
		}
	}
}

void CameraCalibration::manageVanishingData() {
	if(num_both_lane_van_uv_ == thres_num_valid_lane_frame_calib_) {
		float avg_both_lane_van_u        = sum_both_lane_van_u_ / num_both_lane_van_uv_;
		float avg_square_both_lane_van_u = sum_square_both_lane_van_u_ / num_both_lane_van_uv_;
		float var_both_lane_van_u        = avg_square_both_lane_van_u - avg_both_lane_van_u * avg_both_lane_van_u;

		float avg_both_lane_van_v        = sum_both_lane_van_v_ / num_both_lane_van_uv_;
		float avg_square_both_lane_van_v = sum_square_both_lane_van_v_ / num_both_lane_van_uv_;
		float var_both_lane_van_v        = avg_square_both_lane_van_v - avg_both_lane_van_v * avg_both_lane_van_v;

		if(std::abs(avg_both_lane_van_v - default_horizon_) < thres_diff_origin_van_v_calib_ && std::abs(avg_both_lane_van_u - default_yaw_) < thres_diff_origin_van_u_calib_ && var_both_lane_van_u < thres_var_van_u_calib_ && var_both_lane_van_v < thres_var_van_v_calib_) {
			auto_fix_yaw_     = avg_both_lane_van_u * calib_current_vanishing_point_weight_ + auto_fix_yaw_ * calib_previous_vanishing_point_weight_;
			auto_fix_horizon_ = avg_both_lane_van_v * calib_current_vanishing_point_weight_ + auto_fix_horizon_ * calib_previous_vanishing_point_weight_;

			correctProjectionMatrix(auto_fix_yaw_, auto_fix_horizon_);

			auto_fix_delta_yaw_     = auto_fix_yaw_ - vanishing_x0_;
			auto_fix_delta_horizon_ = auto_fix_horizon_ - vanishing_y0_;

			sum_left_van_v_         = 0.0f;
			num_left_van_v_         = 0;
			sum_square_left_van_v_  = 0.0f;
			sum_right_van_v_        = 0.0f;
			num_right_van_v_        = 0;
			sum_square_right_van_v_ = 0.0f;
		}

		num_both_lane_van_uv_       = 0;
		sum_both_lane_van_u_        = 0.0f;
		sum_square_both_lane_van_u_ = 0.0f;
		sum_both_lane_van_v_        = 0.0f;
		sum_square_both_lane_van_v_ = 0.0f;
	}

	if(num_left_van_v_ == thres_num_valid_lane_frame_calib_) {
		float avg_left_van_v        = sum_left_van_v_ / num_left_van_v_;
		float avg_square_left_van_v = sum_square_left_van_v_ / num_left_van_v_;
		float var_left_van_v        = avg_square_left_van_v - avg_left_van_v * avg_left_van_v;

		if(std::abs(avg_left_van_v - default_horizon_) < thres_diff_origin_van_v_calib_ && var_left_van_v < thres_var_van_v_calib_) {
			auto_fix_horizon_ = avg_left_van_v * calib_current_vanishing_point_weight_ + auto_fix_horizon_ * calib_previous_vanishing_point_weight_;

			correctProjectionMatrix(auto_fix_yaw_, auto_fix_horizon_);

			auto_fix_delta_horizon_ = auto_fix_horizon_ - vanishing_y0_;

			num_both_lane_van_uv_       = 0;
			sum_both_lane_van_u_        = 0.0f;
			sum_square_both_lane_van_u_ = 0.0f;
			sum_both_lane_van_v_        = 0.0f;
			sum_square_both_lane_van_v_ = 0.0f;

			sum_right_van_v_        = 0.0f;
			num_right_van_v_        = 0;
			sum_square_right_van_v_ = 0.0f;
		}

		sum_left_van_v_        = 0.0f;
		num_left_van_v_        = 0;
		sum_square_left_van_v_ = 0.0f;
	}

	if(num_right_van_v_ == thres_num_valid_lane_frame_calib_) {
		float avg_right_van_v        = sum_right_van_v_ / num_right_van_v_;
		float avg_square_right_van_v = sum_square_right_van_v_ / num_right_van_v_;
		float var_right_van_v        = avg_square_right_van_v - avg_right_van_v * avg_right_van_v;

		if(std::abs(avg_right_van_v - default_horizon_) < thres_diff_origin_van_v_calib_ && var_right_van_v < thres_var_van_v_calib_) {
			auto_fix_horizon_ = avg_right_van_v * calib_current_vanishing_point_weight_ + auto_fix_horizon_ * calib_previous_vanishing_point_weight_;

			correctProjectionMatrix(auto_fix_yaw_, auto_fix_horizon_);

			auto_fix_delta_horizon_ = auto_fix_horizon_ - vanishing_y0_;

			num_both_lane_van_uv_       = 0;
			sum_both_lane_van_u_        = 0.0f;
			sum_square_both_lane_van_u_ = 0.0f;
			sum_both_lane_van_v_        = 0.0f;
			sum_square_both_lane_van_v_ = 0.0f;

			sum_left_van_v_        = 0.0f;
			num_left_van_v_        = 0;
			sum_square_left_van_v_ = 0.0f;
		}

		sum_right_van_v_        = 0.0f;
		num_right_van_v_        = 0;
		sum_square_right_van_v_ = 0.0f;
	}
}

void CameraCalibration::calibAutoFixBySingleLane(CurveParam& curve_param, int left_lane_quality, int right_lane_quality, float left_view_range_estimation, float right_view_range_estimation, float vehicle_speed, float yaw_rate) {
	is_available_lane_left_  = 0;
	is_available_lane_right_ = 0;

	// Check calibration condition
	if(vehicle_speed < thres_min_veh_spd_kph_ || std::abs(yaw_rate) > thres_max_veh_yaw_rps_) {
		num_both_lane_van_uv_       = 0;
		sum_both_lane_van_u_        = 0.0f;
		sum_square_both_lane_van_u_ = 0.0f;
		sum_both_lane_van_v_        = 0.0f;
		sum_square_both_lane_van_v_ = 0.0f;

		num_left_van_v_        = 0;
		sum_left_van_v_        = 0.0f;
		sum_square_left_van_v_ = 0.0f;

		num_right_van_v_        = 0;
		sum_right_van_v_        = 0.0f;
		sum_square_right_van_v_ = 0.0f;

		return;
	}

	// Update vanishing point date
	// Check the availability of current lane
	is_available_lane_left_  = isAvailabilityCurrentLane(left_lane_quality, left_view_range_estimation, curve_param.left_curve_, single_calib_init_flag_);
	is_available_lane_right_ = isAvailabilityCurrentLane(right_lane_quality, right_view_range_estimation, curve_param.right_curve_, single_calib_init_flag_);

	calculateVanishingDataLane(curve_param, is_available_lane_left_, is_available_lane_right_);

	manageVanishingData();
}
}  // namespace egolane