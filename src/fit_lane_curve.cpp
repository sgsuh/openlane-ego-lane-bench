#include <Eigen/Dense>
#include <iostream>
#include <algorithm>

#include "fit_lane_curve.h"

namespace egolane {
LaneCurveFitting::LaneCurveFitting() {
	sum_left_weight_ = 0.0f;
	sum_left_x_      = 0.0f;
	sum_left_x2_     = 0.0f;
	sum_left_x3_     = 0.0f;
	sum_left_x4_     = 0.0f;
	sum_left_x5_     = 0.0f;
	sum_left_x6_     = 0.0f;
	sum_left_y_      = 0.0f;
	sum_left_xy_     = 0.0f;
	sum_left_x2y_    = 0.0f;
	sum_left_x3y_    = 0.0f;

	sum_right_weight_ = 0.0f;
	sum_right_x_      = 0.0f;
	sum_right_x2_     = 0.0f;
	sum_right_x3_     = 0.0f;
	sum_right_x4_     = 0.0f;
	sum_right_x5_     = 0.0f;
	sum_right_x6_     = 0.0f;
	sum_right_y_      = 0.0f;
	sum_right_xy_     = 0.0f;
	sum_right_x2y_    = 0.0f;
	sum_right_x3y_    = 0.0f;

	lane_parallel_flag_ = 0;

	heading_angle_difference_ = 0.0f;

	num_left_inlier_  = 0;
	num_right_inlier_ = 0;
}

LaneCurveFitting::~LaneCurveFitting() {
}

void LaneCurveFitting::findQuadraticCurveInlier(std::vector<float>& feature_x, std::vector<float>& feature_y, std::vector<float>& inlier_x, std::vector<float>& inlier_y) {
	int num_feature_points = feature_x.size();

	const int max_iteration = max_ransac_iteration_;
	const int fbit          = 15;

	int num_inlier     = 0;
	int num_max_inlier = 0;
	int num_iteration  = 0;

	std::array<int, 3> sample_index;

	// Inlier threshold : 10cm
	float inlier_threshold = inlier_threshold_;

	float c2_opt;
	float c1_opt;
	float c0_opt;

	while(num_iteration < max_iteration) {
		// Select 3 samples
		sample_index[0] = sampleIndex(num_feature_points);
		sample_index[1] = sampleIndex(num_feature_points);

		while(sample_index[1] == sample_index[0]) {
			sample_index[1] = sampleIndex(num_feature_points);
		}

		sample_index[2] = sampleIndex(num_feature_points);

		while(sample_index[2] == sample_index[0] || sample_index[2] == sample_index[1]) {
			sample_index[2] = sampleIndex(num_feature_points);
		}

		float x1 = feature_x[sample_index[0]];
		float x2 = feature_x[sample_index[1]];
		float x3 = feature_x[sample_index[2]];

		float y1 = feature_y[sample_index[0]];
		float y2 = feature_y[sample_index[1]];
		float y3 = feature_y[sample_index[2]];

		// Compute the quadratic polynomial using the three sample points and lagrange polynomial
		float factor1 = y1 / ((x1 - x2) * (x1 - x3));
		float factor2 = y2 / ((x2 - x1) * (x2 - x3));
		float factor3 = y3 / ((x3 - x1) * (x3 - x2));

		float c2 = factor1 + factor2 + factor3;
		float c1 = -factor1 * (x2 + x3) - factor2 * (x1 + x3) - factor3 * (x1 + x2);
		float c0 = factor1 * x2 * x3 + factor2 * x1 * x3 + factor3 * x1 * x2;

		// Count the number of inliers
		num_inlier = 0;

		for(int index = 0; index < num_feature_points; ++index) {
			// y = c2 * x * x + c1 * x + c0
			float y_est = c2 * feature_x[index] * feature_x[index] + c1 * feature_x[index] + c0;

			// Adaptive threshold
			inlier_threshold = inlier_threshold_;

			num_inlier += std::abs(y_est - feature_y[index]) < inlier_threshold;
		}

		if(num_inlier > num_max_inlier) {
			num_max_inlier = num_inlier;
			c2_opt         = c2;
			c1_opt         = c1;
			c0_opt         = c0;
		}

		num_iteration++;
	}

	if(num_max_inlier == 0) {
		inlier_x.clear();
		inlier_y.clear();

		return;
	}

	// Collect inlier
	num_inlier = 0;

	inlier_x.clear();
	inlier_y.clear();

	for(int index = 0; index < num_feature_points; ++index) {
		// y = c2 * x * x + c1 * x + c0
		float y_est      = c2_opt * feature_x[index] * feature_x[index] + c1_opt * feature_x[index] + c0_opt;
		inlier_threshold = inlier_threshold_;

		if(std::abs(y_est - feature_y[index]) < inlier_threshold) {
			inlier_x.emplace_back(feature_x[index]);
			inlier_y.emplace_back(feature_y[index]);
		}
	}
}

void LaneCurveFitting::findCubicCurveInlier(std::vector<float>& feature_x, std::vector<float>& feature_y, std::vector<float>& inlier_x, std::vector<float>& inlier_y) {
	int num_feature_points = feature_x.size();

	const int max_iteration = max_ransac_iteration_;

	int num_inlier     = 0;
	int num_max_inlier = 0;
	int num_iteration  = 0;

	// Sample indices, 4 samples are used for cubic curve fitting
	std::array<int, 4> sample_index;

	int skip_count = 0;

	float max_curvature_derivative = max_curvature_derivative_;
	float inlier_threshold         = inlier_threshold_;

	float c3_opt;
	float c2_opt;
	float c1_opt;
	float c0_opt;

	while(num_iteration < max_iteration) {
		// Select 4 samples
		// 1st sample
		sample_index[0] = sampleIndex(num_feature_points);

		// 2nd sample
		sample_index[1] = sampleIndex(num_feature_points);

		while(sample_index[1] == sample_index[0]) {
			sample_index[1] = sampleIndex(num_feature_points);
		}

		// 3rd sample
		sample_index[2] = sampleIndex(num_feature_points);

		while(sample_index[2] == sample_index[0] || sample_index[2] == sample_index[1]) {
			sample_index[2] = sampleIndex(num_feature_points);
		}

		// 4th sample
		sample_index[3] = sampleIndex(num_feature_points);

		while(sample_index[3] == sample_index[0] || sample_index[3] == sample_index[1] || sample_index[3] == sample_index[2]) {
			sample_index[3] = sampleIndex(num_feature_points);
		}

		float x1 = feature_x[sample_index[0]];
		float x2 = feature_x[sample_index[1]];
		float x3 = feature_x[sample_index[2]];
		float x4 = feature_x[sample_index[3]];

		float y1 = feature_y[sample_index[0]];
		float y2 = feature_y[sample_index[1]];
		float y3 = feature_y[sample_index[2]];
		float y4 = feature_y[sample_index[3]];

		// Compute 3rd curve parameters exploiting lagrange polynomial and vandermonde matirx to reduce computational complexity
		float factor1 = y1 / ((x1 - x2) * (x1 - x3) * (x1 - x4));
		float factor2 = y2 / ((x2 - x1) * (x2 - x3) * (x2 - x4));
		float factor3 = y3 / ((x3 - x1) * (x3 - x2) * (x3 - x4));
		float factor4 = y4 / ((x4 - x1) * (x4 - x2) * (x4 - x3));

		float c3 = factor1 + factor2 + factor3 + factor4;
		float c2 = -(factor1 * (x2 + x3 + x4) + factor2 * (x1 + x3 + x4) + factor3 * (x1 + x2 + x4) + factor4 * (x1 + x2 + x3));
		float c1 = factor1 * (x2 * x3 + x2 * x4 + x3 * x4) + factor2 * (x1 * x3 + x1 * x4 + x3 * x4) + factor3 * (x1 * x2 + x1 * x4 + x2 * x4) + factor4 * (x1 * x2 + x1 * x3 + x2 * x3);
		float c0 = -(factor1 * (x2 * x3 * x4) + factor2 * (x1 * x3 * x4) + factor3 * (x1 * x2 * x4) + factor4 * (x1 * x2 * x3));

		// Count the number of inliers
		num_inlier = 0;

		for(int index = 0; index < num_feature_points; ++index) {
			float y_est = c3 * feature_x[index] * feature_x[index] * feature_x[index] + c2 * feature_x[index] * feature_x[index] + c1 * feature_x[index] + c0;

			// Adaptive threshold
			inlier_threshold = inlier_threshold_;
			num_inlier += std::abs(y_est - feature_y[index]) < inlier_threshold;
		}

		if(num_inlier > num_max_inlier) {
			num_max_inlier = num_inlier;

			c3_opt = c3;
			c2_opt = c2;
			c1_opt = c1;
			c0_opt = c0;
		}

		num_iteration++;
	}

	if(num_max_inlier == 0) {
		inlier_x.clear();
		inlier_y.clear();

		return;
	}

	// Collect inliers
	num_inlier = 0;

	inlier_x.clear();
	inlier_y.clear();

	for(int index = 0; index < num_feature_points; ++index) {
		float y_est = c3_opt * feature_x[index] * feature_x[index] * feature_x[index] + c2_opt * feature_x[index] * feature_x[index] + c1_opt * feature_x[index] + c0_opt;

		// Adaptive threshold
		inlier_threshold = inlier_threshold_;

		if(std::abs(y_est - feature_y[index]) < inlier_threshold) {
			inlier_x.emplace_back(feature_x[index]);
			inlier_y.emplace_back(feature_y[index]);
		}
	}
}

void LaneCurveFitting::computeSummationsForCurveFitting() {
	float weight = 1.0f;

	sum_left_x4_     = 0.0f;
	sum_left_x3_     = 0.0f;
	sum_left_x2_     = 0.0f;
	sum_left_x_      = 0.0f;
	sum_left_x2y_    = 0.0f;
	sum_left_xy_     = 0.0f;
	sum_left_y_      = 0.0f;
	sum_left_x5_     = 0.0f;
	sum_left_x6_     = 0.0f;
	sum_left_x3y_    = 0.0f;
	sum_left_weight_ = 0.0f;

	sum_right_x4_     = 0.0f;
	sum_right_x3_     = 0.0f;
	sum_right_x2_     = 0.0f;
	sum_right_x_      = 0.0f;
	sum_right_x2y_    = 0.0f;
	sum_right_xy_     = 0.0f;
	sum_right_y_      = 0.0f;
	sum_right_x5_     = 0.0f;
	sum_right_x6_     = 0.0f;
	sum_right_x3y_    = 0.0f;
	sum_right_weight_ = 0.0f;

	int num_left_point = left_x_inlier_.size();

	for(int index_i = 0; index_i < num_left_point; ++index_i) {
		sum_left_x6_ += std::pow(left_x_inlier_[index_i], 6) * weight;
		sum_left_x5_ += std::pow(left_x_inlier_[index_i], 5) * weight;
		sum_left_x4_ += std::pow(left_x_inlier_[index_i], 4) * weight;
		sum_left_x3_ += std::pow(left_x_inlier_[index_i], 3) * weight;
		sum_left_x2_ += std::pow(left_x_inlier_[index_i], 2) * weight;
		sum_left_x_ += left_x_inlier_[index_i] * weight;

		sum_left_x3y_ += std::pow(left_x_inlier_[index_i], 3) * weight * left_y_inlier_[index_i];
		sum_left_x2y_ += std::pow(left_x_inlier_[index_i], 2) * weight * left_y_inlier_[index_i];
		sum_left_xy_ += left_x_inlier_[index_i] * weight * left_y_inlier_[index_i];
		sum_left_y_ += left_y_inlier_[index_i] * weight;

		sum_left_weight_ += weight;
	}

	int num_right_point = right_x_inlier_.size();

	for(int index_i = 0; index_i < num_right_point; ++index_i) {
		sum_right_x6_ += std::pow(right_x_inlier_[index_i], 6) * weight;
		sum_right_x5_ += std::pow(right_x_inlier_[index_i], 5) * weight;
		sum_right_x4_ += std::pow(right_x_inlier_[index_i], 4) * weight;
		sum_right_x3_ += std::pow(right_x_inlier_[index_i], 3) * weight;
		sum_right_x2_ += std::pow(right_x_inlier_[index_i], 2) * weight;
		sum_right_x_ += right_x_inlier_[index_i] * weight;

		sum_right_x3y_ += std::pow(right_x_inlier_[index_i], 3) * weight * right_y_inlier_[index_i];
		sum_right_x2y_ += std::pow(right_x_inlier_[index_i], 2) * weight * right_y_inlier_[index_i];
		sum_right_xy_ += right_x_inlier_[index_i] * weight * right_y_inlier_[index_i];
		sum_right_y_ += right_y_inlier_[index_i];

		sum_right_weight_ += weight;
	}
}

void LaneCurveFitting::fitPoints2CommonCurveEquations(std::array<std::array<float, 4>, 3>& left_curves, std::array<std::array<float, 4>, 3>& right_curves) {
	// Straight lane fitting
	Eigen::Matrix<float, 4, 4> a1;

	a1(0, 0) = sum_left_x2_ + sum_right_x2_;
	a1(0, 1) = sum_left_x2_ - sum_right_x2_;
	a1(0, 2) = sum_left_x_;
	a1(0, 3) = sum_right_x_;

	a1(1, 0) = sum_left_x2_ - sum_right_x2_;
	a1(1, 1) = sum_left_x2_ + sum_right_x2_;
	a1(1, 2) = sum_left_x_;
	a1(1, 3) = -sum_right_x_;

	a1(2, 0) = sum_left_x_;
	a1(2, 1) = sum_left_x_;
	a1(2, 2) = sum_left_weight_;
	a1(2, 3) = 0.0f;

	a1(3, 0) = sum_right_x_;
	a1(3, 1) = -sum_right_x_;
	a1(3, 2) = 0.0f;
	a1(3, 3) = sum_right_weight_;

	Eigen::Matrix<float, 4, 1> b1;

	b1(0, 0) = sum_left_xy_ + sum_right_xy_;
	b1(1, 0) = sum_left_xy_ - sum_right_xy_;
	b1(2, 0) = sum_left_y_;
	b1(3, 0) = sum_right_y_;

	Eigen::Matrix<float, 4, 1> param1 = a1.fullPivLu().solve(b1);

	float angle_diff = param1(1, 0);

	left_curves[0][0] = param1(0, 0) + angle_diff;
	left_curves[0][1] = param1(2, 0);

	right_curves[0][0] = param1(0, 0) - angle_diff;
	right_curves[0][1] = param1(3, 0);

	// Quadratic curves with independent slopes and curvatures
	Eigen::Matrix<float, 5, 5> a2;

	a2(0, 0) = sum_left_x4_ + sum_right_x4_;
	a2(0, 1) = sum_left_x3_ + sum_right_x3_;
	a2(0, 2) = sum_left_x3_ - sum_right_x3_;
	a2(0, 3) = sum_left_x2_;
	a2(0, 4) = sum_right_x2_;

	a2(1, 0) = sum_left_x3_ + sum_right_x3_;
	a2(1, 1) = sum_left_x2_ + sum_right_x2_;
	a2(1, 2) = sum_left_x2_ - sum_right_x2_;
	a2(1, 3) = sum_left_x_;
	a2(1, 4) = sum_right_x_;

	a2(2, 0) = sum_left_x3_ - sum_right_x3_;
	a2(2, 1) = sum_left_x2_ - sum_right_x2_;
	a2(2, 2) = sum_left_x2_ + sum_right_x2_;
	a2(2, 3) = sum_left_x_;
	a2(2, 4) = -sum_right_x_;

	a2(3, 0) = sum_left_x2_;
	a2(3, 1) = sum_left_x_;
	a2(3, 2) = sum_left_x_;
	a2(3, 3) = sum_left_weight_;
	a2(3, 4) = 0.0f;

	a2(4, 0) = sum_right_x2_;
	a2(4, 1) = sum_right_x_;
	a2(4, 2) = -sum_right_x_;
	a2(4, 3) = 0.0f;
	a2(4, 4) = sum_right_weight_;

	Eigen::Matrix<float, 5, 1> b2;

	b2(0, 0) = sum_left_x2y_ + sum_right_x2y_;
	b2(1, 0) = sum_left_xy_ + sum_right_xy_;
	b2(2, 0) = sum_left_xy_ - sum_right_xy_;
	b2(3, 0) = sum_left_y_;
	b2(4, 0) = sum_right_y_;

	Eigen::Matrix<float, 5, 1> param2 = a2.fullPivLu().solve(b2);

	angle_diff = param2(2, 0);

	left_curves[1][0] = param2(0, 0);
	left_curves[1][1] = param2(1, 0) + angle_diff;
	left_curves[1][2] = param2(3, 0);

	right_curves[1][0] = param2(0, 0);
	right_curves[1][1] = param2(1, 0) - angle_diff;
	right_curves[1][2] = param2(4, 0);

	// Cubic curve fitting
	Eigen::Matrix<float, 6, 6> a3;

	a3(0, 0) = sum_left_x6_ + sum_right_x6_;
	a3(0, 1) = sum_left_x5_ + sum_right_x5_;
	a3(0, 2) = sum_left_x4_ + sum_right_x4_;
	a3(0, 3) = sum_left_x4_ - sum_right_x4_;
	a3(0, 4) = sum_left_x3_;
	a3(0, 5) = sum_right_x3_;

	a3(1, 0) = sum_left_x5_ + sum_right_x5_;
	a3(1, 1) = sum_left_x4_ + sum_right_x4_;
	a3(1, 2) = sum_left_x3_ + sum_right_x3_;
	a3(1, 3) = sum_left_x3_ - sum_right_x3_;
	a3(1, 4) = sum_left_x2_;
	a3(1, 5) = sum_right_x2_;

	a3(2, 0) = sum_left_x4_ + sum_right_x4_;
	a3(2, 1) = sum_left_x3_ + sum_right_x3_;
	a3(2, 2) = sum_left_x2_ + sum_right_x2_;
	a3(2, 3) = sum_left_x2_ - sum_right_x2_;
	a3(2, 4) = sum_left_x_;
	a3(2, 5) = sum_right_x_;

	a3(3, 0) = sum_left_x4_ - sum_right_x4_;
	a3(3, 1) = sum_left_x3_ - sum_right_x3_;
	a3(3, 2) = sum_left_x2_ - sum_right_x2_;
	a3(3, 3) = sum_left_x2_ + sum_right_x2_;
	a3(3, 4) = sum_left_x_;
	a3(3, 5) = -sum_right_x_;

	a3(4, 0) = sum_left_x3_;
	a3(4, 1) = sum_left_x2_;
	a3(4, 2) = sum_left_x_;
	a3(4, 3) = sum_left_x_;
	a3(4, 4) = sum_left_weight_;
	a3(4, 5) = 0.0f;

	a3(5, 0) = sum_right_x3_;
	a3(5, 1) = sum_right_x2_;
	a3(5, 2) = sum_right_x_;
	a3(5, 3) = -sum_right_x_;
	a3(5, 4) = 0.0f;
	a3(5, 5) = sum_right_weight_;

	Eigen::Matrix<float, 6, 1> b3;

	b3(0, 0) = sum_left_x3y_ + sum_right_x3y_;
	b3(1, 0) = sum_left_x2y_ + sum_right_x2y_;
	b3(2, 0) = sum_left_xy_ + sum_right_xy_;
	b3(3, 0) = sum_left_xy_ - sum_right_xy_;
	b3(4, 0) = sum_left_y_;
	b3(5, 0) = sum_right_y_;

	Eigen::Matrix<float, 6, 1> param3 = a3.fullPivLu().solve(b3);

	angle_diff = param3(3, 0);

	left_curves[2][0] = param3(0, 0);
	left_curves[2][1] = param3(1, 0);
	left_curves[2][2] = param3(2, 0) + angle_diff;
	left_curves[2][3] = param3(4, 0);

	right_curves[2][0] = param3(0, 0);
	right_curves[2][1] = param3(1, 0);
	right_curves[2][2] = param3(2, 0) - angle_diff;
	right_curves[2][3] = param3(5, 0);
}

int LaneCurveFitting::computeCommonFittingErrors(std::array<std::array<float, 4>, 3>& left_curves, std::array<std::array<float, 4>, 3>& right_curves) {
	int model_degree = 0;

	std::vector<float> sum_abs_error(3, 0.0f);
	std::vector<float> abs_error(3, 0.0f);

	float error_threshold_line  = fitting_error_threshold_line_;
	float error_threshold_quad  = fitting_error_threshold_quad_;
	float error_threshold_cubic = fitting_error_threshold_cubic_;

	int num_left_point = left_x_inlier_.size();

	for(int index_i = 0; index_i < num_left_point; ++index_i) {
		// 1st eq
		float f     = left_curves[0][0] * left_x_inlier_[index_i] + left_curves[0][1];
		float error = f - left_y_inlier_[index_i];
		sum_abs_error[0] += std::abs(error);

		// 2nd eq
		f     = left_curves[1][0] * std::pow(left_x_inlier_[index_i], 2) + left_curves[1][1] * left_x_inlier_[index_i] + left_curves[1][2];
		error = f - left_y_inlier_[index_i];
		sum_abs_error[1] += std::abs(error);

		// 3rd eq
		f     = left_curves[2][0] * std::pow(left_x_inlier_[index_i], 3) + left_curves[2][1] * std::pow(left_x_inlier_[index_i], 2) + left_curves[2][2] * left_x_inlier_[index_i] + left_curves[2][3];
		error = f - left_y_inlier_[index_i];
		sum_abs_error[2] += std::abs(error);
	}

	int num_right_point = right_x_inlier_.size();

	for(int index_i = 0; index_i < num_right_point; ++index_i) {
		// 1st eq
		float f     = right_curves[0][0] * right_x_inlier_[index_i] + right_curves[0][1];
		float error = f - right_y_inlier_[index_i];
		sum_abs_error[0] += std::abs(error);

		// 2nd eq
		f     = right_curves[1][0] * std::pow(right_x_inlier_[index_i], 2) + right_curves[1][1] * right_x_inlier_[index_i] + right_curves[1][2];
		error = f - right_y_inlier_[index_i];
		sum_abs_error[1] += std::abs(error);

		// 3rd eq
		f     = right_curves[2][0] * std::pow(right_x_inlier_[index_i], 3) + right_curves[2][1] * std::pow(right_x_inlier_[index_i], 2) + right_curves[2][2] * right_x_inlier_[index_i] + right_curves[2][3];
		error = f - right_y_inlier_[index_i];
		sum_abs_error[2] += std::abs(error);
	}

	abs_error[0] = sum_abs_error[0] / static_cast<float>(num_left_point + num_right_point);
	abs_error[1] = sum_abs_error[1] / static_cast<float>(num_left_point + num_right_point);
	abs_error[2] = sum_abs_error[2] / static_cast<float>(num_left_point + num_right_point);

	// Determine model degree

	if(abs_error[0] < error_threshold_line && abs_error[0] / abs_error[1] < 1.2f) {
		model_degree = 1;
	} else if(abs_error[1] > error_threshold_quad && abs_error[2] < error_threshold_cubic) {
		// if(std::abs(left_curves[2][0]) <= c3_max_ && std::abs(left_curves[2][1]) <= c2_max_) {
		// 	model_degree = 3;
		// } else {
		// 	model_degree = 0;
		// }
        model_degree = 3;
	} //else if(abs_error[1] <= error_threshold_quad && std::abs(left_curves[1][0]) <= c2_max_) {
    else if(abs_error[1] <= error_threshold_quad) {
		model_degree = 2;
	} else {
		model_degree = 0;
	}

	return model_degree;
}

void LaneCurveFitting::fitPoints2CurveEquations(std::array<std::array<float, 4>, 3>& lane_curves, int position) {
	float weight     = 1.0f;
	float sum_weight = 0.0f;

	float sum_x4  = 0.0f;
	float sum_x3  = 0.0f;
	float sum_x2  = 0.0f;
	float sum_x   = 0.0f;
	float sum_x2y = 0.0f;
	float sum_xy  = 0.0f;
	float sum_y   = 0.0f;

	float sum_x5  = 0.0f;
	float sum_x6  = 0.0f;
	float sum_x3y = 0.0f;

	// If left lane
	if(position == 0) {
		sum_x6 = sum_left_x6_;
		sum_x5 = sum_left_x5_;
		sum_x4 = sum_left_x4_;
		sum_x3 = sum_left_x3_;
		sum_x2 = sum_left_x2_;
		sum_x  = sum_left_x_;

		sum_x3y = sum_left_x3y_;
		sum_x2y = sum_left_x2y_;
		sum_xy  = sum_left_xy_;
		sum_y   = sum_left_y_;

		sum_weight = sum_left_weight_;

		// If right lane
	} else {
		sum_x6 = sum_right_x6_;
		sum_x5 = sum_right_x5_;
		sum_x4 = sum_right_x4_;
		sum_x3 = sum_right_x3_;
		sum_x2 = sum_right_x2_;
		sum_x  = sum_right_x_;

		sum_x3y = sum_right_x3y_;
		sum_x2y = sum_right_x2y_;
		sum_xy  = sum_right_xy_;
		sum_y   = sum_right_y_;

		sum_weight = sum_right_weight_;
	}

	// Straight lane fitting
	// Compute determinant
	float determinant = (sum_x2 * sum_weight) - (sum_x * sum_x);

	lane_curves[0][0] = ((sum_weight * sum_xy) - (sum_x * sum_y)) / determinant;
	lane_curves[0][1] = (-(sum_x * sum_xy) + (sum_x2 * sum_y)) / determinant;

	// Quadratic curves with independent slopes and curvatures
	Eigen::Matrix<float, 3, 3> a1;

	a1(0, 0) = sum_x4;
	a1(0, 1) = sum_x3;
	a1(0, 2) = sum_x2;

	a1(1, 0) = sum_x3;
	a1(1, 1) = sum_x2;
	a1(1, 2) = sum_x;

	a1(2, 0) = sum_x2;
	a1(2, 1) = sum_x;
	a1(2, 2) = sum_weight;

	Eigen::Matrix<float, 3, 1> b1;

	b1(0, 0) = sum_x2y;
	b1(1, 0) = sum_xy;
	b1(2, 0) = sum_y;

	Eigen::Matrix<float, 3, 1> param1 = a1.fullPivLu().solve(b1);

	lane_curves[1][0] = param1(0, 0);
	lane_curves[1][1] = param1(1, 0);
	lane_curves[1][2] = param1(2, 0);

	// Cubic curve fitting
	Eigen::Matrix<float, 4, 4> a2;

	a2(0, 0) = sum_x6;
	a2(0, 1) = sum_x5;
	a2(0, 2) = sum_x4;
	a2(0, 3) = sum_x3;

	a2(1, 0) = sum_x5;
	a2(1, 1) = sum_x4;
	a2(1, 2) = sum_x3;
	a2(1, 3) = sum_x2;

	a2(2, 0) = sum_x4;
	a2(2, 1) = sum_x3;
	a2(2, 2) = sum_x2;
	a2(2, 3) = sum_x;

	a2(3, 0) = sum_x3;
	a2(3, 1) = sum_x2;
	a2(3, 2) = sum_x;
	a2(3, 3) = sum_weight;

	Eigen::Matrix<float, 4, 1> b2;

	b2(0, 0) = sum_x3y;
	b2(1, 0) = sum_x2y;
	b2(2, 0) = sum_xy;
	b2(3, 0) = sum_y;

	Eigen::Matrix<float, 4, 1> param2 = a2.fullPivLu().solve(b2);

	lane_curves[2][0] = param2(0, 0);
	lane_curves[2][1] = param2(1, 0);
	lane_curves[2][2] = param2(2, 0);
	lane_curves[2][3] = param2(3, 0);
}

int LaneCurveFitting::computeFittingErrors(std::vector<float>& x, std::vector<float>& y, std::array<std::array<float, 4>, 3>& curve_params) {
	int model_degree = 0;

	std::vector<float> sum_abs_error(3, 0.0f);
	std::vector<float> abs_error(3, 0.0f);

	float error_threshold_line = fitting_error_threshold_line_;
	float error_threshold_quad = fitting_error_threshold_quad_;

	int num_point = x.size();

	for(int index_i = 0; index_i < num_point; ++index_i) {
		// 1st eq
		float f     = curve_params[0][0] * x[index_i] + curve_params[0][1];
		float error = f - y[index_i];
		sum_abs_error[0] += std::abs(error);

		// 2nd eq
		f     = curve_params[1][0] * std::pow(x[index_i], 2) + curve_params[1][1] * x[index_i] + curve_params[1][2];
		error = f - y[index_i];
		sum_abs_error[1] += std::abs(error);

		// 3rd eq
		f     = curve_params[2][0] * std::pow(x[index_i], 3) + curve_params[2][1] * std::pow(x[index_i], 2) + curve_params[2][2] * x[index_i] + curve_params[2][3];
		error = f - y[index_i];
		sum_abs_error[2] += std::abs(error);
	}

	abs_error[0] = sum_abs_error[0] / static_cast<float>(num_point);
	abs_error[1] = sum_abs_error[1] / static_cast<float>(num_point);
	abs_error[2] = sum_abs_error[2] / static_cast<float>(num_point);

	if(abs_error[0] < error_threshold_line) {
		model_degree = 1;
	} else if(abs_error[1] > error_threshold_quad) {
		// if(std::abs(curve_params[2][0]) <= c3_max_ && std::abs(curve_params[2][1]) <= c2_max_) {
		// 	model_degree = 3;
		// } else {
		// 	model_degree = 2;
		// }
        model_degree = 3;

	} //else if(abs_error[1] <= error_threshold_quad && std::abs(curve_params[1][0]) <= c2_max_)
    else if(abs_error[1] <= error_threshold_quad)
	{
		model_degree = 2;
	} else {
		model_degree = 0;
	}

	return model_degree;
}

float LaneCurveFitting::fallBackToLine(const std::vector<float>& x, const std::vector<float>& y, float inlier_ratio, std::array<float, 4>& curve) const {
	const int n = x.size();

	if(line_fallback_max_residual_ <= 0.0f || n < 3) {
		return -1.0f;
	}

	// A short or loosely supported fit is mostly a straight streak off the lane (wet road, clutter): a line there
	// keeps a wrong track alive, so only a long fit that most of the features agree with falls back
	if(inlier_ratio < line_fallback_min_inlier_ratio_ || *std::max_element(x.begin(), x.end()) < line_fallback_min_view_range_) {
		return -1.0f;
	}

	double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;

	for(int i = 0; i < n; ++i) {
		sx += x[i];
		sy += y[i];
		sxx += x[i] * x[i];
		sxy += x[i] * y[i];
	}

	const double det = n * sxx - sx * sx;

	if(std::abs(det) < 1e-9) {
		return -1.0f;
	}

	const double slope  = (n * sxy - sx * sy) / det;
	const double offset = (sy - slope * sx) / n;

	double residual = 0.0;

	for(int i = 0; i < n; ++i) {
		residual += std::abs(slope * x[i] + offset - y[i]);
	}

	if(residual / n > line_fallback_max_residual_) {
		return -1.0f;
	}

	curve = {0.0f, 0.0f, static_cast<float>(slope), static_cast<float>(offset)};

	return static_cast<float>(residual / n);
}

int LaneCurveFitting::fitLaneEquation(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, CurveParam& curve_param, float& left_view_range, float& right_view_range, float& left_inlier_ratio, float& right_inlier_ratio, int& num_left_inlier_points, int& num_right_inlier_points) {
	int num_left_feature  = left_lane_feature.size();
	int num_right_feature = right_lane_feature.size();

	std::array<std::array<float, 4>, 3> left_curves;
	std::array<std::array<float, 4>, 3> right_curves;

	int fitting_completed = 0;
	int model_degree      = 0;

	// Lane valid flag
	// 0: invalid, 1: left is valid, 2: right is valid, 3: both are valid
	int lane_valid_flag = 3;

	float left_furthest_x  = 0.0f;
	float left_closest_x   = 100.0f;
	float right_furthest_x = 0.0f;

	int num_left_close_feature_points  = 0;
	int num_right_close_feature_points = 0;

	left_x_.clear();
	left_y_.clear();
	right_x_.clear();
	right_y_.clear();

	// Initialize the number of inlier points
	num_left_inlier_points  = 0;
	num_right_inlier_points = 0;

	float error_threshold_line_left = fitting_error_threshold_line_;
	float error_threshold_quad_left = fitting_error_threshold_quad_;

	float error_threshold_line_right = fitting_error_threshold_line_;
	float error_threshold_quad_right = fitting_error_threshold_quad_;

	// Get the points of the extracted left lane features
	for(int index_i = 0; index_i < num_left_feature; ++index_i) {
		for(int index_j = 0; index_j < left_lane_feature[index_i].length_line_; ++index_j) {
			// Convert into world coordinate
			float x;
			float y;

			cam_calib->convertImage2World(static_cast<float>(left_lane_feature[index_i].point_x_[index_j]), static_cast<float>(left_lane_feature[index_i].point_y_[index_j]), x, y);

			// Increase the number of feature points only if the distance of the current feature is positive (under the vanishing point)

			left_furthest_x = std::max(left_furthest_x, x);
			left_closest_x  = std::min(left_closest_x, x);

			num_left_close_feature_points += (x > 0 && x <= max_distance_close_roi_);

			if(x > 0.0f) {
				left_x_.emplace_back(x);
				left_y_.emplace_back(y);
			}
		}
	}

	num_left_point_ = left_x_.size();

	// If the feature points being tracked are valid, put them into the feature array and perform ransac process
	if(curve_param.left_track_valid_ == 1 && (num_left_point_ < min_feature_point_for_curve_fitting_ || num_left_close_feature_points < min_feature_point_for_curve_fitting_close_roi_)) {
		for(int index_i = 0; index_i < curve_param.num_left_tracked_feature_; ++index_i) {
			// Put the tracked features into the feature point array
			left_x_.emplace_back(curve_param.left_tracked_feature_x_[index_i]);
			left_y_.emplace_back(curve_param.left_tracked_feature_y_[index_i]);
		}
	}

	// Get the points of the extracted right lane features
	for(int index_i = 0; index_i < num_right_feature; ++index_i) {
		for(int index_j = 0; index_j < right_lane_feature[index_i].length_line_; ++index_j) {
			// Convert into the world coordinate
			float x;
			float y;

			cam_calib->convertImage2World(static_cast<float>(right_lane_feature[index_i].point_x_[index_j]), static_cast<float>(right_lane_feature[index_i].point_y_[index_j]), x, y);

			// Increase the number of feature points only if the distance of the current feature is positive (under the vanishing point)
			right_furthest_x = std::max(right_furthest_x, x);
			num_right_close_feature_points += (x > 0 && x <= max_distance_close_roi_);

			if(x > 0.0f) {
				right_x_.emplace_back(x);
				right_y_.emplace_back(y);
			}
		}
	}

	num_right_point_ = right_x_.size();

	// If the feature points being tracked are valid, put them into the feature array and perform ransac process
	if(curve_param.right_track_valid_ == 1 && (num_right_point_ < min_feature_point_for_curve_fitting_ || num_right_close_feature_points < min_feature_point_for_curve_fitting_close_roi_)) {
		for(int index_i = 0; index_i < curve_param.num_right_tracked_feature_; ++index_i) {
			// Put the tracked features into the feature point array
			right_x_.emplace_back(curve_param.right_tracked_feature_x_[index_i]);
			right_y_.emplace_back(curve_param.right_tracked_feature_y_[index_i]);
		}
	}

	num_left_point_  = left_x_.size();
	num_right_point_ = right_x_.size();

	// Check whether the number of feature points is greater than the threshold
	// If the number of feature points is small, the curve fitting result can be incorrect
	lane_valid_flag = ((num_right_point_ >= min_feature_point_for_curve_fitting_ && num_right_feature > 0)
	                   << 1)
	                  | (num_left_point_ >= min_feature_point_for_curve_fitting_ && num_left_feature > 0);

	invalid_reason_[0] = (lane_valid_flag & 0x01) ? 0 : 1;
	invalid_reason_[1] = (lane_valid_flag & 0x02) ? 0 : 1;
	line_fallback_residual_[0] = -1.0f;
	line_fallback_residual_[1] = -1.0f;

	// If no lane is valid, do not compute lane equation
	if(lane_valid_flag == 0) {
		return lane_valid_flag;
	}

	// Find inliers using ransac

	left_x_inlier_.clear();
	left_y_inlier_.clear();

	right_x_inlier_.clear();
	right_y_inlier_.clear();

	if(lane_valid_flag & 0x01) {
		if(left_furthest_x < min_distance_for_cubic_curve_) {
			findQuadraticCurveInlier(left_x_, left_y_, left_x_inlier_, left_y_inlier_);
		} else {
			findCubicCurveInlier(left_x_, left_y_, left_x_inlier_, left_y_inlier_);
		}
	}

	if(lane_valid_flag & 0x02) {
		if(right_furthest_x < min_distance_for_cubic_curve_) {
			findQuadraticCurveInlier(right_x_, right_y_, right_x_inlier_, right_y_inlier_);
		} else {
			findCubicCurveInlier(right_x_, right_y_, right_x_inlier_, right_y_inlier_);
		}
	}

	num_left_inlier_  = left_x_inlier_.size();
	num_right_inlier_ = right_x_inlier_.size();

	int left_valid      = 0;
	int left_valid_cnt  = 0;
	int right_valid     = 0;
	int right_valid_cnt = 0;

	for(int i = 0; i < num_left_inlier_; ++i) {
		float tmp = left_x_inlier_[i];

		if((tmp < 20.0f) && (tmp > 0.0f)) {
			left_valid_cnt++;

			if(left_valid_cnt == 5) {
				left_valid = 1;

				break;
			}
		}
	}

	for(int i = 0; i < num_right_inlier_; ++i) {
		float tmp = right_x_inlier_[i];

		if((tmp < 20.0f) && (tmp > 0.0f)) {
			right_valid_cnt++;

			if(right_valid_cnt == 5) {
				right_valid = 1;

				break;
			}
		}
	}

	// Check the number of inliers. If the number of inliers is less than the threshold, clear valid flag not to compute the lane equation
	for(int side = 0; side < 2; ++side) {
		const int num_inlier = side == 0 ? num_left_inlier_ : num_right_inlier_;
		const int near_valid = side == 0 ? left_valid : right_valid;

		if(invalid_reason_[side] == 0) {
			invalid_reason_[side] = num_inlier < min_feature_point_for_curve_fitting_ ? 2 : (near_valid ? 0 : 3);
		}
	}

	lane_valid_flag = (((num_right_inlier_ >= min_feature_point_for_curve_fitting_) && right_valid) << 1 | ((num_left_inlier_ >= min_feature_point_for_curve_fitting_) && left_valid));

	if(lane_valid_flag == 0) {
		lane_valid_flag = 0;

		return lane_valid_flag;
	}

	if(num_left_point_ > 0) {
		left_inlier_ratio = num_left_inlier_ / static_cast<float>(num_left_point_);
	} else {
		left_inlier_ratio = 0.0f;
	}

	if(num_right_point_ > 0) {
		right_inlier_ratio = num_right_inlier_ / static_cast<float>(num_right_point_);
	} else {
		right_inlier_ratio = 0.0f;
	}

	// Lane curve fitting
	left_furthest_x = 0.0f;

	for(int index_i = 0; index_i < num_left_inlier_; ++index_i) {
		left_furthest_x = std::max(left_furthest_x, left_x_inlier_[index_i]);
	}

	right_furthest_x = 0.0f;

	for(int index_i = 0; index_i < num_right_inlier_; ++index_i) {
		right_furthest_x = std::max(right_furthest_x, right_x_inlier_[index_i]);
	}

	// Common curve fitting

	computeSummationsForCurveFitting();

	if(lane_valid_flag == 0x03) {
		fitPoints2CommonCurveEquations(left_curves, right_curves);

		model_degree = computeCommonFittingErrors(left_curves, right_curves);

		if(model_degree == 3) {
			curve_param.left_curve_[0] = left_curves[2][0];
			curve_param.left_curve_[1] = left_curves[2][1];
			curve_param.left_curve_[2] = left_curves[2][2];
			curve_param.left_curve_[3] = left_curves[2][3];

			curve_param.right_curve_[0] = right_curves[2][0];
			curve_param.right_curve_[1] = right_curves[2][1];
			curve_param.right_curve_[2] = right_curves[2][2];
			curve_param.right_curve_[3] = right_curves[2][3];

			fitting_completed   = 1;
			lane_parallel_flag_ = 1;
		} else if(model_degree == 2) {
			curve_param.left_curve_[0] = 0.0f;
			curve_param.left_curve_[1] = left_curves[1][0];
			curve_param.left_curve_[2] = left_curves[1][1];
			curve_param.left_curve_[3] = left_curves[1][2];

			curve_param.right_curve_[0] = 0.0f;
			curve_param.right_curve_[1] = right_curves[1][0];
			curve_param.right_curve_[2] = right_curves[1][1];
			curve_param.right_curve_[3] = right_curves[1][2];

			fitting_completed   = 1;
			lane_parallel_flag_ = 1;
		} else if(model_degree == 1) {
			curve_param.left_curve_[0] = 0.0f;
			curve_param.left_curve_[1] = 0.0f;
			curve_param.left_curve_[2] = left_curves[0][0];
			curve_param.left_curve_[3] = left_curves[0][1];

			curve_param.right_curve_[0] = 0.0f;
			curve_param.right_curve_[1] = 0.0f;
			curve_param.right_curve_[2] = right_curves[0][0];
			curve_param.right_curve_[3] = right_curves[0][1];

			fitting_completed   = 1;
			lane_parallel_flag_ = 1;
		} else {
			fitting_completed   = 0;
			lane_parallel_flag_ = 0;
		}

		// Compute the heading angle difference
		heading_angle_difference_ = std::abs(curve_param.left_curve_[2] - curve_param.right_curve_[2]);
	}

	// Left curve fitting
	if(lane_valid_flag & 0x01 && fitting_completed == 0) {
		fitPoints2CurveEquations(left_curves, 0);

		// Compute the fitting error and select equation

		model_degree = computeFittingErrors(left_x_inlier_, left_y_inlier_, left_curves);

		if(model_degree == 1) {
			curve_param.left_curve_[0] = 0.0f;
			curve_param.left_curve_[1] = 0.0f;
			curve_param.left_curve_[2] = left_curves[0][0];
			curve_param.left_curve_[3] = left_curves[0][1];
		} else if(model_degree == 3) {
			curve_param.left_curve_[0] = left_curves[2][0];
			curve_param.left_curve_[1] = left_curves[2][1];
			curve_param.left_curve_[2] = left_curves[2][2];
			curve_param.left_curve_[3] = left_curves[2][3];
		} else if(model_degree == 2) {
			curve_param.left_curve_[0] = 0.0f;
			curve_param.left_curve_[1] = left_curves[1][0];
			curve_param.left_curve_[2] = left_curves[1][1];
			curve_param.left_curve_[3] = left_curves[1][2];
		} else {
			// Invalidate left curve
			lane_valid_flag &= 0x02;
			invalid_reason_[0] = 4;
		}
	}

	// Right curve fitting
	if(lane_valid_flag & 0x02 && fitting_completed == 0) {
		fitPoints2CurveEquations(right_curves, 1);

		// Compute the fitting error and select lane equation

		model_degree = computeFittingErrors(right_x_inlier_, right_y_inlier_, right_curves);

		if(model_degree == 1) {
			curve_param.right_curve_[0] = 0.0f;
			curve_param.right_curve_[1] = 0.0f;
			curve_param.right_curve_[2] = right_curves[0][0];
			curve_param.right_curve_[3] = right_curves[0][1];
		} else if(model_degree == 3) {
			curve_param.right_curve_[0] = right_curves[2][0];
			curve_param.right_curve_[1] = right_curves[2][1];
			curve_param.right_curve_[2] = right_curves[2][2];
			curve_param.right_curve_[3] = right_curves[2][3];
		} else if(model_degree == 2) {
			curve_param.right_curve_[0] = 0.0f;
			curve_param.right_curve_[1] = right_curves[1][0];
			curve_param.right_curve_[2] = right_curves[1][1];
			curve_param.right_curve_[3] = right_curves[1][2];
		} else {
			// Invalidate right curve
			lane_valid_flag &= 0x01;
			invalid_reason_[1] = 4;
		}
	}

	// A fit beyond the curvature limit is mostly a wild cubic through points on a gentle curve: replace it with
	// the least squares line through the same inliers when that line fits them closely
	if((lane_valid_flag & 0x01) && std::abs(curve_param.left_curve_[1]) > g_max_lane_curvature) {
		line_fallback_residual_[0] = fallBackToLine(left_x_inlier_, left_y_inlier_, left_inlier_ratio, curve_param.left_curve_);
	}

	if((lane_valid_flag & 0x02) && std::abs(curve_param.right_curve_[1]) > g_max_lane_curvature) {
		line_fallback_residual_[1] = fallBackToLine(right_x_inlier_, right_y_inlier_, right_inlier_ratio, curve_param.right_curve_);
	}

	// If the radius of the curve is smaller than the threshold(50m), the fitting result is invalid
	float left_curvature  = std::abs(curve_param.left_curve_[1]);
	float right_curvature = std::abs(curve_param.right_curve_[1]);

	if((lane_valid_flag & 0x01) && left_curvature > g_max_lane_curvature) {
		invalid_reason_[0] = 5;
	}

	if((lane_valid_flag & 0x02) && right_curvature > g_max_lane_curvature) {
		invalid_reason_[1] = 5;
	}

	if(left_curvature > g_max_lane_curvature && right_curvature > g_max_lane_curvature) {
		lane_valid_flag = 0;
	} else if(right_curvature > g_max_lane_curvature) {
		// Invalidate right curve
		lane_valid_flag &= 0x01;
		left_view_range = left_furthest_x;
	} else if(left_curvature > g_max_lane_curvature) {
		// Invalidate left curve
		lane_valid_flag &= 0x02;
		right_view_range = right_furthest_x;
	} else {
		left_view_range  = left_furthest_x;
		right_view_range = right_furthest_x;
	}

	// If some feature points are in the range in which the feature points to be tracked are updated, sample feature points to track for fitting lane equation in the next frame
	// If the left lane is valid
	if(lane_valid_flag & 0x01) {
		curve_param.left_tracked_feature_x_.clear();
		curve_param.left_tracked_feature_y_.clear();

		for(int index_i = 0; index_i < num_left_inlier_; ++index_i) {
			curve_param.left_tracked_feature_x_.emplace_back(left_x_inlier_[index_i]);
			curve_param.left_tracked_feature_y_.emplace_back(left_y_inlier_[index_i]);

			curve_param.left_track_valid_ = 1;
		}

		curve_param.num_left_tracked_feature_ = curve_param.left_tracked_feature_x_.size();
	}

	// If the right lane is valid
	if(lane_valid_flag & 0x02) {
		curve_param.right_tracked_feature_x_.clear();
		curve_param.right_tracked_feature_y_.clear();

		for(int index_i = 0; index_i < num_right_inlier_; ++index_i) {
			curve_param.right_tracked_feature_x_.emplace_back(right_x_inlier_[index_i]);
			curve_param.right_tracked_feature_y_.emplace_back(right_y_inlier_[index_i]);

			curve_param.right_track_valid_ = 1;
		}

		curve_param.num_right_tracked_feature_ = curve_param.right_tracked_feature_x_.size();
	}

	left_view_range  = left_furthest_x;
	right_view_range = right_furthest_x;

	// The number of inlier points to be used in deciding lane quality
	num_left_inlier_points  = num_left_inlier_;
	num_right_inlier_points = num_right_inlier_;

	return lane_valid_flag;
}
}  // namespace egolane