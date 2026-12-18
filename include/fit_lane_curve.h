#pragma once

#include <memory>
#include <random>
#include <vector>

#include "calibrate_camera.h"
#include "common.h"

namespace egolane {
class LaneCurveFitting {
   public:
	LaneCurveFitting();
	virtual ~LaneCurveFitting();

	// RANSAC sampling uses a generator owned by this object, so results do not depend on what ran before
	void setRandomSeed(unsigned int seed) { rng_.seed(seed); }

	// Mean absolute residual [m] up to which a fit beyond the curvature limit is replaced by a line (0: off, default 0.1)
	void setLineFallback(float max_residual) { line_fallback_max_residual_ = max_residual; }

	int fitLaneEquation(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, CurveParam& curve_param, float& left_view_range, float& right_view_range, float& left_inlier_ratio, float& right_inlier_ratio, int& num_left_inlier_points, int& num_right_inlier_points);

	int num_left_point_;
	int num_right_point_;

	int num_left_inlier_;
	int num_right_inlier_;

	int lane_parallel_flag_;

	// Why the last fit of each side (0: left, 1: right) is invalid, for analysis only
	// 0: valid, 1: few points, 2: few inliers, 3: few inliers closer than 20 m, 4: no curve model, 5: curvature too large
	int invalid_reason_[2] = {0, 0};
	float line_fallback_residual_[2] = {-1.0f, -1.0f};  // mean abs residual of the line that replaced the fit, -1 if none

	std::vector<float> left_x_;
	std::vector<float> left_y_;
	std::vector<float> right_x_;
	std::vector<float> right_y_;

	std::vector<float> left_x_inlier_;
	std::vector<float> left_y_inlier_;
	std::vector<float> right_x_inlier_;
	std::vector<float> right_y_inlier_;

   protected:
	int sampleIndex(int num_points) { return static_cast<int>(rng_() % static_cast<unsigned int>(num_points)); }

	std::mt19937 rng_{0};

	float line_fallback_max_residual_      = 0.1f;
	float line_fallback_min_view_range_    = 14.0f;  // furthest inlier [m]
	float line_fallback_min_inlier_ratio_  = 0.95f;

	float fallBackToLine(const std::vector<float>& x, const std::vector<float>& y, float inlier_ratio, std::array<float, 4>& curve) const;

	void findQuadraticCurveInlier(std::vector<float>& feature_x, std::vector<float>& feature_y, std::vector<float>& inlier_x, std::vector<float>& inlier_y);
	void findCubicCurveInlier(std::vector<float>& feature_x, std::vector<float>& feature_y, std::vector<float>& inlier_x, std::vector<float>& inlier_y);
	void computeSummationsForCurveFitting();
	void fitPoints2CommonCurveEquations(std::array<std::array<float, 4>, 3>& left_curves, std::array<std::array<float, 4>, 3>& right_curves);
	void fitPoints2CurveEquations(std::array<std::array<float, 4>, 3>& lane_curves, int position);

	int computeCommonFittingErrors(std::array<std::array<float, 4>, 3>& left_curves, std::array<std::array<float, 4>, 3>& right_curves);
	int computeFittingErrors(std::vector<float>& x, std::vector<float>& y, std::array<std::array<float, 4>, 3>& curve_params);

	const int min_feature_point_for_curve_fitting_           = 12;
	const int min_feature_point_for_curve_fitting_close_roi_ = 10;

	// const int min_feature_point_for_curve_fitting_ = 6;
	// const int min_feature_point_for_curve_fitting_close_roi_ = 5;

	const int max_ransac_iteration_ = 100;

	const float fitting_error_threshold_line_ = 0.025f;
	// const float fitting_error_threshold_line_ = 0.015f;
    
	const float fitting_error_threshold_quad_ = 0.035f;
	// const float fitting_error_threshold_quad_ = 0.025f;

	const float fitting_error_threshold_cubic_ = 0.040f;
	// const float fitting_error_threshold_cubic_ = 0.025f;

	const float max_distance_close_roi_ = 8.0f;

	// const float min_distance_for_cubic_curve_ = 20.0f;
	const float min_distance_for_cubic_curve_ = 10.0f;
    // const float min_distance_for_cubic_curve_ = 0.5f;

	const float inlier_threshold_             = 0.05f;

	// const float inlier_threshold_ = 0.1f;
	const float max_curvature_derivative_ = 0.001f;

	// const float c3_max_                   = 7.62e-5;
	const float c3_max_ = 15.0e-5;

	// const float c2_max_ = 0.01f;
	const float c2_max_ = 0.02f;

	// const float max_common_curve_fitting_heading_angle_error_ = 0.0262f;
	const float max_common_curve_fitting_heading_angle_error_ = 0.05f;

	float sum_left_weight_;
	float sum_left_x_;
	float sum_left_x2_;
	float sum_left_x3_;
	float sum_left_x4_;
	float sum_left_x5_;
	float sum_left_x6_;
	float sum_left_y_;
	float sum_left_xy_;
	float sum_left_x2y_;
	float sum_left_x3y_;

	float sum_right_weight_;
	float sum_right_x_;
	float sum_right_x2_;
	float sum_right_x3_;
	float sum_right_x4_;
	float sum_right_x5_;
	float sum_right_x6_;
	float sum_right_y_;
	float sum_right_xy_;
	float sum_right_x2y_;
	float sum_right_x3y_;

	float heading_angle_difference_;
};
}  // namespace egolane