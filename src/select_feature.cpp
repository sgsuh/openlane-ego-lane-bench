#include <iostream>

#include "common.h"
#include "select_feature.h"

namespace egolane {
FeatureSelection::FeatureSelection() {
	histogram_accumulation_count_ = 0;

	left_multiple_lane_type_count1_ = 0;
	left_multiple_lane_type_count2_ = 0;
	left_multiple_lane_type_count3_ = 0;

	right_multiple_lane_type_count1_ = 0;
	right_multiple_lane_type_count2_ = 0;
	right_multiple_lane_type_count3_ = 0;

	left_dual_lane_count_  = 0;
	right_dual_lane_count_ = 0;

	left_dual_lane_decision_  = 0;
	right_dual_lane_decision_ = 0;

	left_corrected_offset_prev_  = 0.0f;
	right_corrected_offset_prev_ = 0.0f;

	max_detection_range_left_  = 0.0f;
	max_detection_range_right_ = 0.0f;

	stable_lane_detection_count_ = 0;
}

FeatureSelection::~FeatureSelection() {
}

void FeatureSelection::makeInitialLaneROI(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve) {
	const float default_lane_width = g_default_lane_width;

	// Initial roi is straight lane
	left_curve[0] = 0.0f;
	left_curve[1] = 0.0f;
	left_curve[2] = 0.0f;
	left_curve[3] = default_lane_width / 2.0f;

	right_curve[0] = 0.0f;
	right_curve[1] = 0.0f;
	right_curve[2] = 0.0f;
	right_curve[3] = -default_lane_width / 2.0f;
}

void FeatureSelection::initLaneFeatureHistogram() {
	histogram_accumulation_count_ = 0;
	histogram_available_          = 0;

	lane_feature_histogram_.resize(num_histogram_frame_ * num_histogram_bin_);
	sum_lane_feature_histogram_.resize(num_histogram_bin_);

	left_correction_count_  = 0;
	right_correction_count_ = 0;
}

std::array<float, 2> FeatureSelection::determineLaneTrackROIWidth(std::shared_ptr<CameraCalibration>& cam_calib, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int left_quality, int right_quality, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, int tar_seam_area_flag, int road_marking_flag) {
	float left_lane_track_roi_width;
	float right_lane_track_roi_width;

	int num_left_lane_feature  = left_lane_feature.size();
	int num_right_lane_feature = right_lane_feature.size();

	int unstable = 0;

	const float test_roi_width           = 1.0f;
	const int   max_noise_feature_length = 10;

	float left_track_roi_width_est  = feature_selection_roi_width_normal_;
	float right_track_roi_width_est = feature_selection_roi_width_normal_;

	if(tar_seam_area_flag == 0) {
		if(road_marking_flag == 0) {
			left_lane_track_roi_width  = feature_selection_roi_width_normal_;
			right_lane_track_roi_width = feature_selection_roi_width_normal_;
		} else {
			left_lane_track_roi_width  = feature_selection_roi_width_narrow_;
			right_lane_track_roi_width = feature_selection_roi_width_narrow_;
		}
	} else if(left_quality >= 2 && right_quality >= 2) {
		// Test if there is any feature near the current lane
		for(int index_i = 0; index_i < num_left_lane_feature; ++index_i) {
			if(left_lane_feature[index_i].length_line_ <= max_noise_feature_length) {
				continue;
			}

			float x;
			float y;

			cam_calib->convertImage2World(static_cast<float>(left_lane_feature[index_i].start_point_x_), static_cast<float>(left_lane_feature[index_i].start_point_y_), x, y);

			if(x < 0.0f) {
				continue;
			}

			float y_est   = left_curve[0] * std::pow(x, 3) + left_curve[1] * std::pow(x, 2) + left_curve[2] * x + left_curve[3];
			float y_error = std::abs(y_est - y);

			if(y_error <= test_roi_width && y_error > 0.05f) {
				unstable                 = 1;
				left_track_roi_width_est = std::max(std::min(left_track_roi_width_est, y_error / 2.0f), feature_selection_roi_width_narrow_);
			}
		}

		for(int index_i = 0; index_i < num_right_lane_feature; ++index_i) {
			if(right_lane_feature[index_i].length_line_ <= max_noise_feature_length) {
				continue;
			}

			float x;
			float y;

			cam_calib->convertImage2World(static_cast<float>(right_lane_feature[index_i].start_point_x_), static_cast<float>(right_lane_feature[index_i].start_point_y_), x, y);

			if(x < 0.0f) {
				continue;
			}

			float y_est   = right_curve[0] * std::pow(x, 3) + right_curve[1] * std::pow(x, 2) + right_curve[2] * x + right_curve[3];
			float y_error = std::abs(y_est - y);

			if(y_error <= test_roi_width && y_error > 0.05f) {
				unstable                  = 1;
				right_track_roi_width_est = std::max(std::min(right_track_roi_width_est, y_error / 2.0f), feature_selection_roi_width_narrow_);
			}
		}

		left_lane_track_roi_width  = left_track_roi_width_est;
		right_lane_track_roi_width = right_track_roi_width_est;
	} else {
		stable_lane_detection_count_ = 0;

		left_lane_track_roi_width  = feature_selection_roi_width_normal_;
		right_lane_track_roi_width = feature_selection_roi_width_normal_;
	}

	std::array<float, 2> lane_track_roi_width = {left_lane_track_roi_width, right_lane_track_roi_width};

	return lane_track_roi_width;
}

int FeatureSelection::computeLaneFeatureHistogram(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, float vehicle_speed) {
	int num_left_lane_feature  = left_lane_feature.size();
	int num_right_lane_feature = right_lane_feature.size();

	if(vehicle_speed <= 0.0f) {
		return 0;
	}

	float u;
	float v;

	cam_calib->convertWorld2Image(feature_histogram_roi_, 0.0f, u, v);

	int upper_bound = static_cast<int>(v);

	if(histogram_accumulation_count_ == 0) {
		feature_histogram_acc_.clear();
		feature_histogram_acc_.resize(num_histogram_bin_, 0);
	}

	current_feature_histogram_.clear();
	current_feature_histogram_.resize(num_histogram_bin_);

	// Left lane
	for(int index_i = 0; index_i < num_left_lane_feature; ++index_i) {
		// If the current lane feature is in the roi
		if(left_lane_feature[index_i].roi_ == 0 && left_lane_feature[index_i].start_point_y_ > upper_bound) {
			int feature_length;

			if(left_lane_feature[index_i].length_line_ > max_histogram_increment_) {
				feature_length = max_histogram_increment_ + static_cast<int>((left_lane_feature[index_i].length_line_ - max_histogram_increment_) * 0.1f);
			} else {
				feature_length = left_lane_feature[index_i].length_line_;
			}

			float x;
			float y;

			cam_calib->convertImage2World(static_cast<float>(left_lane_feature[index_i].start_point_x_), static_cast<float>(left_lane_feature[index_i].start_point_y_), x, y);

			int position = static_cast<int>(y * 10);
			position += num_histogram_bin_ / 2;

			// Buffer boundary check
			if(position < 0 || position >= num_histogram_bin_) {
				continue;
			}

			current_feature_histogram_[position] = std::max(current_feature_histogram_[position], feature_length);
		}
	}

	// Right lane
	for(int index_i = 0; index_i < num_right_lane_feature; ++index_i) {
		// If the current lane feature is in the roi
		if(right_lane_feature[index_i].roi_ == 0 && right_lane_feature[index_i].start_point_y_ > upper_bound) {
			int feature_length;

			if(right_lane_feature[index_i].length_line_ > max_histogram_increment_) {
				feature_length = max_histogram_increment_ + static_cast<int>((right_lane_feature[index_i].length_line_ - max_histogram_increment_) * 0.1f);
			} else {
				feature_length = right_lane_feature[index_i].length_line_;
			}

			float x;
			float y;

			cam_calib->convertImage2World(static_cast<float>(right_lane_feature[index_i].start_point_x_), static_cast<float>(right_lane_feature[index_i].start_point_y_), x, y);

			int position = static_cast<int>(y * 10);
			position += num_histogram_bin_ / 2;

			// Buffer boundary check
			if(position < 0 || position >= num_histogram_bin_) {
				continue;
			}

			current_feature_histogram_[position] = std::max(current_feature_histogram_[position], feature_length);
		}
	}

	// Accumulation and normalization
	int norm_factor = 0;

	// Left accumulation and normalization
	for(int index_i = 0; index_i < num_histogram_bin_ / 2; ++index_i) {
		if(feature_histogram_acc_[index_i] < 0) {
			feature_histogram_acc_[index_i] += 10;
		} else {
			feature_histogram_acc_[index_i] = (feature_histogram_acc_[index_i] * 8 + current_feature_histogram_[index_i] * 2) / 10;

			if(feature_histogram_acc_[index_i] > 100) {
				feature_histogram_acc_[index_i] = 100;
			}
		}

		if(feature_histogram_acc_[index_i] > 0) {
			norm_factor += feature_histogram_acc_[index_i];
		}
	}

	if(norm_factor == 0) {
		norm_factor = 1;
	}

	for(int index_i = 0; index_i < num_histogram_bin_ / 2; ++index_i) {
		if(feature_histogram_acc_[index_i] >= 0) {
			sum_lane_feature_histogram_[index_i] = feature_histogram_acc_[index_i] * 100 / norm_factor;
		} else {
			sum_lane_feature_histogram_[index_i] = 0;
		}
	}

	norm_factor = 0;

	// Right accumulation and normalization
	for(int index_i = num_histogram_bin_ / 2; index_i < num_histogram_bin_; ++index_i) {
		if(feature_histogram_acc_[index_i] < 0) {
			feature_histogram_acc_[index_i] += 10;
		} else {
			feature_histogram_acc_[index_i] = (feature_histogram_acc_[index_i] * 8 + current_feature_histogram_[index_i] * 2) / 10;

			if(feature_histogram_acc_[index_i] > 100) {
				feature_histogram_acc_[index_i] = 100;
			}
		}

		if(feature_histogram_acc_[index_i] > 0) {
			norm_factor += feature_histogram_acc_[index_i];
		}
	}

	if(norm_factor == 0) {
		norm_factor = 1;
	}

	for(int index_i = num_histogram_bin_ / 2; index_i < num_histogram_bin_; ++index_i) {
		if(feature_histogram_acc_[index_i] >= 0) {
			sum_lane_feature_histogram_[index_i] = feature_histogram_acc_[index_i] * 100 / norm_factor;
		} else {
			sum_lane_feature_histogram_[index_i] = 0;
		}
	}

	int current_frame_index = histogram_accumulation_count_;

	// Rolling buffer count
	histogram_accumulation_count_++;

	if(histogram_accumulation_count_ >= num_histogram_frame_) {
		histogram_accumulation_count_ = num_histogram_frame_;
		histogram_available_          = 1;
	}

	return histogram_available_;
}

float FeatureSelection::computeMultiLaneWeight(float error) {
	const float x1 = 0.3f;
	const float x2 = 0.6f;

	const float p12 = -3.8513f;
	const float p11 = -0.4248f;
	const float p10 = 1.0107f;

	const float p22 = 1.7826f;
	const float p21 = -3.0158f;
	const float p20 = 1.2681f;

	float x      = std::abs(error);
	float weight = 0.0f;

	// Interval 1
	if(x < x1) {
		weight = p12 * x * x + p11 * x + p10;

		// Interval 2
	} else if(x < x2) {
		weight = p22 * x * x + p21 * x + p20;
	} else {
		weight = 0.0f;
	}

	return weight;
}

int FeatureSelection::findLeftInnerLaneFeatures(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature_in, std::array<float, 4>& left_curve, std::vector<LaneFeature>& left_feature_inner) {
	int left_lane_feature_number = left_lane_feature_in.size();

	int dual_lane_flag = 0;

	left_feature_inner.clear();
	left_feature_outer_.clear();

	if(left_lane_feature_number == 0) {
		return dual_lane_flag;
	}

	std::vector<float> left_start_x;
	std::vector<float> left_start_y;
	std::vector<float> left_end_x;
	std::vector<float> left_end_y;

	
	int sum_outer_feature_length = 0;
	int sum_inner_feature_length = 0;
	int num_selected             = 0;

	float inner_feature_length = 0.0f;
	float outer_feature_length = 0.0f;
	float sum_abs_error        = 0.0f;
	float mean_abs_error       = 0.0f;
	float sum_weighted_error   = 0.0f;
	float delta_offset         = 0.0f;

	float c3 = left_curve[0];
	float c2 = left_curve[1];
	float c1 = left_curve[2];
	float c0 = left_curve[3];

	float sum_weight = 0.0f;

	// Compute the lane equation in real world coordinate for the left lane candidates
	for(int index_feature = 0; index_feature < left_lane_feature_number; ++index_feature) {
		float x;
		float y;

		// Convert the start and end points into the world coordinate

		cam_calib->convertImage2World(static_cast<float>(left_lane_feature_in[index_feature].start_point_x_), static_cast<float>(left_lane_feature_in[index_feature].start_point_y_), x, y);

		left_start_x.emplace_back(x);
		left_start_y.emplace_back(y);

		cam_calib->convertImage2World(static_cast<float>(left_lane_feature_in[index_feature].end_point_x_), static_cast<float>(left_lane_feature_in[index_feature].end_point_y_), x, y);

		left_end_x.emplace_back(x);
		left_end_y.emplace_back(y);
	}

	// Compute decision boundary offset

	for(int i = 0; i < left_lane_feature_number; ++i) {
		// Test for feature length
		if(left_lane_feature_in[i].length_line_ == 0) {
			continue;
		}

		for(int j = inner_lane_selection_subsample_begin_; j < left_lane_feature_in[i].length_line_; j += inner_lane_selection_subsample_step_) {
			float x;
			float y;

			// If close roi feature
			if(left_lane_feature_in[i].roi_ == 0) {
				cam_calib->convertImage2World(static_cast<float>(left_lane_feature_in[i].point_x_[j]), static_cast<float>(left_lane_feature_in[i].point_y_[j]), x, y);

				// If far roi feature
			}

			float y_est = c3 * x * x * x + c2 * x * x + c1 * x + c0;

			if(x < max_distance_for_inner_lane_feature_selection_ && x > 0.0f && std::abs(y_est - y) < max_multi_lane_feature_range_) {
				float abs_error = std::abs(y_est - y);
				float weight    = computeMultiLaneWeight(y_est - y);

				sum_weighted_error += (y_est - y) * weight;
				sum_abs_error += abs_error;
				sum_weight += weight;

				num_selected++;
			}
		}
	}

	// Compute decision boundary
	// Compute the amount of shift on the y-axis
	if(num_selected != 0) {
		mean_abs_error = sum_abs_error / num_selected;
		delta_offset   = -sum_weighted_error / sum_weight;
	} else {
		mean_abs_error = 0.0f;
		delta_offset   = 0.0f;
	}

	left_delta_offset_ = delta_offset;

	int correct_classification = 1;
	int iteration              = 0;

	// Delta boundary offset correction
	float delta_correction = multi_lane_decision_boundary_correction_;

	// Decreasing rate
	float delta_correction_dec_rate = multi_lane_decision_boundary_correction_dec_rate_;

	while(iteration < multi_lane_decision_boundary_correction_iteration_ && correct_classification == 1) {
		inner_feature_length     = 0.0f;
		outer_feature_length     = 0.0f;
		sum_inner_feature_length = 0;
		sum_outer_feature_length = 0;

		inner_feature_index_.clear();
		outer_feature_index_.clear();

		// Divide the lane features into inner and outer
		correct_classification = 0;

		for(int i = 0; i < left_lane_feature_number; ++i) {
			//      Outer roi       Inner roi
			//  |               | |             |
			//                  Lane equation of the previous frame + boundary offset = decision boundary

			// If the length of the i-th line is shorter than pixels in image coordinate
			if(left_lane_feature_in[i].length_line_ == 0) {
				continue;
			}

			// Compute error between the lane equation and features
			float x                  = left_start_x[i];
			float y_est              = c3 * x * x * x + c2 * x * x + c1 * x + c0;
			float estimation_error_y = y_est + delta_offset - left_start_y[i];

			if(std::abs(estimation_error_y) > max_multi_lane_feature_range_) {
				continue;
			}

			// Test for inner roi

			if(estimation_error_y > outer_lane_feature_margin_) {
			
				inner_feature_index_.emplace_back(i);
				sum_inner_feature_length += left_lane_feature_in[i].length_line_;

				float long_distance = (left_end_x[i] - left_start_x[i]);
				float lat_distance  = (left_end_y[i] - left_start_y[i]);
				long_distance       = std::min(dual_lane_feature_length_bound_, long_distance);
				inner_feature_length += std::sqrt(long_distance * long_distance + lat_distance * lat_distance);

				// Test for outer roi
			}
			
			else {
				outer_feature_index_.emplace_back(i);
				sum_outer_feature_length += left_lane_feature_in[i].length_line_;

				float long_distance = (left_end_x[i] - left_start_x[i]);
				float lat_distance  = (left_end_y[i] - left_start_y[i]);
				long_distance       = std::min(dual_lane_feature_length_bound_, long_distance);
				outer_feature_length += std::sqrt(long_distance * long_distance + lat_distance * lat_distance);
			}
		}

		// Solid inner, dashed outer
		if(sum_inner_feature_length > sum_outer_feature_length * (1.0f + multi_lane_longer_feature_factor_)) {
			left_multiple_lane_type_count1_++;
			left_multiple_lane_type_count2_--;
			left_multiple_lane_type_count3_--;

			// Dashed inner, solid outer
		} else if(sum_outer_feature_length > sum_inner_feature_length * (1.0f + multi_lane_longer_feature_factor_)) {
			left_multiple_lane_type_count1_--;
			left_multiple_lane_type_count2_++;
			left_multiple_lane_type_count3_--;

			// Dashed inner, dashed outer
		} else {
			left_multiple_lane_type_count1_--;
			left_multiple_lane_type_count2_--;
			left_multiple_lane_type_count3_++;
		}

		// Bound counts
		left_multiple_lane_type_count1_ = std::max(std::min(left_multiple_lane_type_count1_, multi_lane_max_type_hysteresis_), 0);
		left_multiple_lane_type_count2_ = std::max(std::min(left_multiple_lane_type_count2_, multi_lane_max_type_hysteresis_), 0);
		left_multiple_lane_type_count3_ = std::max(std::min(left_multiple_lane_type_count3_, multi_lane_max_type_hysteresis_), 0);

		// If solid inner, dashed outer
		if(left_multiple_lane_type_count1_ >= left_multiple_lane_type_count2_ && left_multiple_lane_type_count1_ >= left_multiple_lane_type_count3_) {
			if(sum_inner_feature_length < sum_outer_feature_length * (1.0f - multi_lane_longer_feature_factor_)) {
				delta_offset += delta_correction;
				// left_offset = delta_offset;
				left_delta_offset_     = delta_offset;
				correct_classification = 1;
			}
		}

		iteration++;
		delta_correction = delta_correction_dec_rate * delta_correction;
	}

	int num_inner_feature = inner_feature_index_.size();
	int num_outer_feature = outer_feature_index_.size();

	int idx_max_length_in_lane  = 0;
	int idx_max_length_out_lane = 0;

	if(inner_feature_index_.size() > 0) {
		// Compare the edge intensity of the max-length inner lane feature and the max-length outer lane feature to cope with the faded lane marking problem
		idx_max_length_in_lane = inner_feature_index_[0];

		for(int i = 0; i < num_inner_feature; ++i) {
			if(left_lane_feature_in[inner_feature_index_[i]].length_line_ > left_lane_feature_in[idx_max_length_in_lane].length_line_) {
				idx_max_length_in_lane = inner_feature_index_[i];
			}
		}
	}

	if(outer_feature_index_.size() > 0) {
		idx_max_length_out_lane = outer_feature_index_[0];

		for(int i = 0; i < num_outer_feature; ++i) {
			if(left_lane_feature_in[outer_feature_index_[i]].length_line_ > left_lane_feature_in[idx_max_length_out_lane].length_line_) {
				idx_max_length_out_lane = outer_feature_index_[i];
			}
		}
	}

	float out_edge    = static_cast<float>(std::abs(left_lane_feature_in[idx_max_length_out_lane].edge_intensity_));
	float in_edge     = static_cast<float>(std::abs(left_lane_feature_in[idx_max_length_in_lane].edge_intensity_));
	float edge_weight = 2.0f + static_cast<float>(left_lane_feature_in[idx_max_length_out_lane].start_point_y_ - left_lane_feature_in[idx_max_length_in_lane].start_point_y_) / 30.0f;

	if(num_outer_feature > 0 && num_inner_feature > 0 && out_edge > in_edge * edge_weight && left_lane_feature_in[idx_max_length_out_lane].roi_ == 0 && left_lane_feature_in[idx_max_length_in_lane].roi_ == 0) {
		// Copy inner and outer features
		for(int i = 0; i < num_inner_feature; ++i) {
			left_feature_inner.emplace_back(left_lane_feature_in[inner_feature_index_[i]]);
		}

		for(int i = 0; i < num_outer_feature; ++i) {
			left_feature_inner.emplace_back(left_lane_feature_in[outer_feature_index_[i]]);
		}

		dual_lane_flag = 0;

		// Dual lane mode
	} else {
		// Copy inner and outer features
		for(int i = 0; i < num_inner_feature; ++i) {
			left_feature_inner.emplace_back(left_lane_feature_in[inner_feature_index_[i]]);
		}

		for(int i = 0; i < num_outer_feature; ++i) {
			left_feature_outer_.emplace_back(left_lane_feature_in[outer_feature_index_[i]]);
		}

		if(sum_inner_feature_length > min_inner_lane_feature_point_ && mean_abs_error > dual_lane_min_lateral_error_ && inner_feature_length > min_inner_lane_feature_length_ && outer_feature_length > min_outer_lane_feature_length_ && left_start_x[inner_feature_index_[0]] < max_distance_for_inner_lane_feature_selection_) {
			dual_lane_flag = 1;
		} else {
			dual_lane_flag = 0;
		}
	}

	return dual_lane_flag;
}

int FeatureSelection::findRightInnerLaneFeatures(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& right_lane_feature_in, std::array<float, 4>& right_curve, std::vector<LaneFeature>& right_feature_inner) {
	int right_lane_feature_number = right_lane_feature_in.size();

	int dual_lane_flag = 0;

	right_feature_inner.clear();
	right_feature_outer_.clear();

	if(right_lane_feature_number == 0) {
		return dual_lane_flag;
	}

	std::vector<float> right_start_x;
	std::vector<float> right_start_y;
	std::vector<float> right_end_x;
	std::vector<float> right_end_y;

	int sum_outer_feature_length = 0;
	int sum_inner_feature_length = 0;

	int num_selected = 0;

	float inner_feature_length = 0.0f;
	float outer_feature_length = 0.0f;

	float sum_abs_error  = 0.0f;
	float mean_abs_error = 0.0f;

	float sum_weighted_error = 0.0f;
	float delta_offset       = 0.0f;

	float sum_weight = 0.0f;

	float c3 = right_curve[0];
	float c2 = right_curve[1];
	float c1 = right_curve[2];
	float c0 = right_curve[3];

	if(right_lane_feature_number >= g_max_lane_candidate_point) {
		right_lane_feature_number = g_max_lane_candidate_point;
	}

	// Compute the lane equation in real world coordinate for the right lane candidates
	for(int index_feature = 0; index_feature < right_lane_feature_number; ++index_feature) {
		float x;
		float y;

		// Convert the start and end points into the world coordinate

		cam_calib->convertImage2World(static_cast<float>(right_lane_feature_in[index_feature].start_point_x_), static_cast<float>(right_lane_feature_in[index_feature].start_point_y_), x, y);

		right_start_x.emplace_back(x);
		right_start_y.emplace_back(y);

		cam_calib->convertImage2World(static_cast<float>(right_lane_feature_in[index_feature].end_point_x_), static_cast<float>(right_lane_feature_in[index_feature].end_point_y_), x, y);

		right_end_x.emplace_back(x);
		right_end_y.emplace_back(y);
	}

	// Compute decision boundary offset

	for(int i = 0; i < right_lane_feature_number; ++i) {
		// Test for feature length
		if(right_lane_feature_in[i].length_line_ == 0) {
			continue;
		}

		for(int j = 0; j < right_lane_feature_in[i].length_line_; j += inner_lane_selection_subsample_step_) {
			float x;
			float y;

			// If close roi feature
			if(right_lane_feature_in[i].roi_ == 0) {
				cam_calib->convertImage2World(static_cast<float>(right_lane_feature_in[i].point_x_[j]), static_cast<float>(right_lane_feature_in[i].point_y_[j]), x, y);

				// If far roi feature
			}

			float y_est = c3 * x * x * x + c2 * x * x + c1 * x + c0;

			if(x < max_distance_for_inner_lane_feature_selection_ && std::abs(y_est - y) < max_multi_lane_feature_range_) {
				float abs_error = std::abs(y_est - y);
				float weight    = computeMultiLaneWeight(y_est - y);

				sum_weighted_error += (y_est - y) * weight;
				sum_abs_error += abs_error;
				sum_weight += weight;

				num_selected++;
			}
		}
	}

	// Compute the amount of shift on the y-axis
	if(num_selected != 0) {
		mean_abs_error = sum_abs_error / num_selected;
		delta_offset   = -sum_weighted_error / sum_weight;
	} else {
		mean_abs_error = 0.0f;
		delta_offset   = 0.0f;
	}

	// right_offset = delta_offset;
	right_delta_offset_ = delta_offset;

	// Classify inner and outer lane features
	int correct_classification = 1;
	int iteration              = 0;

	// Delta boundary offset correction
	float delta_correction = multi_lane_decision_boundary_correction_;

	// Decreasing rate
	float delta_correction_dec_rate = multi_lane_decision_boundary_correction_dec_rate_;

	while(iteration < multi_lane_decision_boundary_correction_iteration_ && correct_classification == 1) {
		inner_feature_length     = 0.0f;
		outer_feature_length     = 0.0f;
		sum_inner_feature_length = 0;
		sum_outer_feature_length = 0;

		inner_feature_index_.clear();
		outer_feature_index_.clear();

		// Divide the lane features into inner and outer
		correct_classification = 0;

		for(int i = 0; i < right_lane_feature_number; ++i) {
			//      Inner roi       Outer roi
			//  |               | |             |
			//                   Lane equation of the previous frame + boundary offset = decision boundary
			// If the length of the i-th line is shorter than pixels in image coordinate
			if(right_lane_feature_in[i].length_line_ == 0) {
				continue;
			}

			// Compute error between the lane equation and features
			float x                  = right_start_x[i];
			float y_est              = c3 * x * x * x + c2 * x * x + c1 * x + c0;
			float estimation_error_y = y_est + delta_offset - right_start_y[i];

			if(std::abs(estimation_error_y) > 0.5f) {
				continue;
			}

			float long_distance;
			float lat_distance;

			// Test for roi 2

			if(estimation_error_y < -outer_lane_feature_margin_) {
				inner_feature_index_.emplace_back(i);
				sum_inner_feature_length += right_lane_feature_in[i].length_line_;

				long_distance = right_end_x[i] - right_start_x[i];
				lat_distance  = right_end_y[i] - right_start_y[i];
				long_distance = std::min(dual_lane_feature_length_bound_, long_distance);
				inner_feature_length += std::sqrt(long_distance * long_distance + lat_distance * lat_distance);

				// Test for roi 1
			}

			else {
				outer_feature_index_.emplace_back(i);
				sum_outer_feature_length += right_lane_feature_in[i].length_line_;

				long_distance = right_end_x[i] - right_start_x[i];
				lat_distance  = right_end_y[i] - right_start_y[i];
				long_distance = std::min(dual_lane_feature_length_bound_, long_distance);
				outer_feature_length += std::sqrt(long_distance * long_distance + lat_distance * lat_distance);
			}
		}

		// Solid inner, dashed outer
		if(sum_inner_feature_length > sum_outer_feature_length * (1.0f + multi_lane_longer_feature_factor_)) {
			right_multiple_lane_type_count1_++;
			right_multiple_lane_type_count2_--;
			right_multiple_lane_type_count3_--;

			// Dashed inner, solid outer
		} else if(sum_outer_feature_length > sum_inner_feature_length * (1.0f + multi_lane_longer_feature_factor_)) {
			right_multiple_lane_type_count1_--;
			right_multiple_lane_type_count2_++;
			right_multiple_lane_type_count3_--;

			// Dashed inner, dashed outer
		} else {
			right_multiple_lane_type_count1_--;
			right_multiple_lane_type_count2_--;
			right_multiple_lane_type_count3_++;
		}

		// Bound counts
		right_multiple_lane_type_count1_ = std::max(std::min(right_multiple_lane_type_count1_, multi_lane_max_type_hysteresis_), 0);
		right_multiple_lane_type_count2_ = std::max(std::min(right_multiple_lane_type_count2_, multi_lane_max_type_hysteresis_), 0);
		right_multiple_lane_type_count3_ = std::max(std::min(right_multiple_lane_type_count3_, multi_lane_max_type_hysteresis_), 0);

		// If solid inner, dashed outer
		if(right_multiple_lane_type_count1_ >= right_multiple_lane_type_count2_ && right_multiple_lane_type_count1_ >= right_multiple_lane_type_count3_) {
			if(sum_inner_feature_length < sum_outer_feature_length * (1.0f - multi_lane_longer_feature_factor_)) {
				delta_offset -= delta_correction;

				right_delta_offset_    = delta_offset;
				correct_classification = 1;
			}
		}

		iteration++;
		delta_correction = delta_correction_dec_rate * delta_correction;
	}

	int num_inner_feature = inner_feature_index_.size();
	int num_outer_feature = outer_feature_index_.size();

	int idx_max_length_in_lane  = 0;
	int idx_max_length_out_lane = 0;

	if(num_inner_feature > 0) {
		// Compare the edge intensity of the max-length inner lane feature and the max-length outer lane feature to cope with the faded lane marking problem
		idx_max_length_in_lane = inner_feature_index_[0];

		for(int i = 0; i < num_inner_feature; ++i) {
			if(right_lane_feature_in[inner_feature_index_[i]].length_line_ > right_lane_feature_in[idx_max_length_in_lane].length_line_) {
				idx_max_length_in_lane = inner_feature_index_[i];
			}
		}
	}

	if(num_outer_feature > 0) {
		idx_max_length_out_lane = outer_feature_index_[0];

		for(int i = 0; i < num_outer_feature; ++i) {
			if(right_lane_feature_in[outer_feature_index_[i]].length_line_ > right_lane_feature_in[idx_max_length_out_lane].length_line_) {
				idx_max_length_out_lane = outer_feature_index_[i];
			}
		}
	}

	// If the difference between inner lane edge intensity & outer lane edge intensity is large enough judge that a faded lane marking exists and that the lane marking is not a dual lane
	float out_edge    = static_cast<float>(std::abs(right_lane_feature_in[idx_max_length_out_lane].edge_intensity_));
	float in_edge     = static_cast<float>(std::abs(right_lane_feature_in[idx_max_length_in_lane].edge_intensity_));
	float edge_weight = 2.0f + static_cast<float>(right_lane_feature_in[idx_max_length_out_lane].start_point_y_ - right_lane_feature_in[idx_max_length_in_lane].start_point_y_) / 30.0f;

	if(num_outer_feature > 0 && num_inner_feature > 0 && out_edge > in_edge * edge_weight && right_lane_feature_in[idx_max_length_out_lane].roi_ == 0 && right_lane_feature_in[idx_max_length_in_lane].roi_ == 0) {
		for(int i = 0; i < num_inner_feature; ++i) {
			right_feature_inner.emplace_back(right_lane_feature_in[inner_feature_index_[i]]);
		}

		for(int i = 0; i < num_outer_feature; ++i) {
			right_feature_inner.emplace_back(right_lane_feature_in[outer_feature_index_[i]]);
		}

		dual_lane_flag = 0;

		// Dual lane mode
	} else {
		// Copy inner and outer features
		for(int i = 0; i < num_inner_feature; ++i) {
			right_feature_inner.emplace_back(right_lane_feature_in[inner_feature_index_[i]]);
		}

		for(int i = 0; i < num_outer_feature; ++i) {
			right_feature_outer_.emplace_back(right_lane_feature_in[outer_feature_index_[i]]);
		}

		if(sum_inner_feature_length > min_inner_lane_feature_point_ && mean_abs_error > dual_lane_min_lateral_error_ && inner_feature_length > min_inner_lane_feature_length_ && outer_feature_length > min_outer_lane_feature_length_ && right_start_x[inner_feature_index_[0]] < max_distance_for_inner_lane_feature_selection_) {
			dual_lane_flag = 1;
		} else {
			dual_lane_flag = 0;
		}
	}

	return dual_lane_flag;
}

int FeatureSelection::testForMultipleLane(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& inner_lane_feature, std::vector<LaneFeature>& outer_lane_feature) {
	int num_inner_lane_feature = inner_lane_feature.size();
	int num_outer_lane_feature = outer_lane_feature.size();

	int dual_lane = 0;

	float u;
	float v;

	cam_calib->convertWorld2Image(multiple_lane_test_distance_, 0.0f, u, v);

	int close_v = static_cast<int>(v);

	for(int index_i = 0; index_i < num_inner_lane_feature; ++index_i) {
		for(int index_j = 0; index_j < num_outer_lane_feature; ++index_j) {
			// For a pair of an inner feature and an outer lane feature
			if(inner_lane_feature[index_i].start_point_y_ > close_v && outer_lane_feature[index_j].start_point_y_ > close_v && inner_lane_feature[index_i].length_line_ >= multiple_lane_test_min_length_ && outer_lane_feature[index_j].length_line_ >= multiple_lane_test_min_length_) {
				// Test for overlap
				int v_min = std::min(inner_lane_feature[index_i].end_point_y_, outer_lane_feature[index_j].end_point_y_);
				int v_max = std::max(inner_lane_feature[index_i].start_point_y_, outer_lane_feature[index_j].start_point_y_);

				if((v_max - v_min) < (inner_lane_feature[index_i].length_line_ + outer_lane_feature[index_j].length_line_) - multiple_lane_test_min_overlap_) {
					// Compute the lateral distance
					float x1;
					float y1;
					float x2;
					float y2;

					cam_calib->convertImage2World(static_cast<float>(inner_lane_feature[index_i].start_point_x_), static_cast<float>(inner_lane_feature[index_i].start_point_y_), x1, y1);
					cam_calib->convertImage2World(static_cast<float>(outer_lane_feature[index_j].start_point_x_), static_cast<float>(outer_lane_feature[index_j].start_point_y_), x2, y2);

					if(std::abs(y1 - y2) <= multiple_lane_test_max_lat_diff_ && std::abs(y1 - y2) >= multiple_lane_test_min_lat_diff_) {
						dual_lane = 1;
					}
				}
			}
		}
	}

	return dual_lane;
}

int FeatureSelection::findInnerLaneCandidates(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature_in, std::vector<LaneFeature>& left_feature_inner, std::vector<LaneFeature>& right_lane_feature_in, std::vector<LaneFeature>& right_feature_inner, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float vehicle_speed, float yaw_rate, int road_marking_flag) {
	int left_lane_feature_number  = left_lane_feature_in.size();
	int right_lane_feature_number = right_lane_feature_in.size();

	int num_left_outer       = 0;
	int num_right_outer      = 0;
	int return_val           = 0;
	int left_dual_lane_flag  = 0;
	int right_dual_lane_flag = 0;

	// If pavement markings exist
	if(road_marking_flag != 0) {
		// Copy all lane features to the inner feature list
		// Instead of dividing lane features into inner and outer, find the lane feature which is the closest to the lane detected in the previous frame
		left_feature_inner  = left_lane_feature_in;
		right_feature_inner = right_lane_feature_in;

	} else {
		// Find inner and outer lane features
		left_dual_lane_flag = findLeftInnerLaneFeatures(cam_calib, left_lane_feature_in, left_curve, left_feature_inner);

		right_dual_lane_flag = findRightInnerLaneFeatures(cam_calib, right_lane_feature_in, right_curve, right_feature_inner);

		// Left lane
		if(left_dual_lane_flag && testForMultipleLane(cam_calib, left_feature_inner, left_feature_outer_)) {
			left_dual_lane_count_ = std::min(left_dual_lane_count_ + 2, max_dual_lane_count_ + 1);
		} else {
			left_dual_lane_count_ = std::max(left_dual_lane_count_ - 1, 0);
		}

		if(left_dual_lane_count_ >= min_dual_lane_count_) {
			left_dual_lane_decision_ = 1;
		} else if(left_dual_lane_count_ < min_dual_lane_count_) {
			left_dual_lane_decision_ = 0;
		}

		if(left_dual_lane_decision_ == 0 || left_feature_inner.size() == 0) {
			left_feature_inner = left_lane_feature_in;
		}

		// Right lane
		if(right_dual_lane_flag && testForMultipleLane(cam_calib, right_feature_inner, right_feature_outer_)) {
			right_dual_lane_count_ = std::min(right_dual_lane_count_ + 2, max_dual_lane_count_ + 1);
		} else {
			right_dual_lane_count_ = std::max(right_dual_lane_count_ - 1, 0);
		}

		if(right_dual_lane_count_ >= min_dual_lane_count_) {
			right_dual_lane_decision_ = 1;
		} else if(right_dual_lane_count_ < min_dual_lane_count_) {
			right_dual_lane_decision_ = 0;
		}

		if(right_dual_lane_decision_ == 0 || right_feature_inner.size() == 0) {
			right_feature_inner = right_lane_feature_in;
		}
	}

	if(left_dual_lane_decision_ == 1) {
		return_val |= 0x01;
	}

	if(right_dual_lane_decision_ == 1) {
		return_val |= 0x02;
	}

	return return_val;
}

int FeatureSelection::correctTrackROI(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int left_lane_quality, int right_lane_quality) {
	int corrected_position = 0x00;

	// The number of histogram peaks
	int num_hist_peak   = 0;
	int correction_flag = 0;

	float left_corrected_offset  = 0.0f;
	float right_corrected_offset = 0.0f;
	float center_offset          = (left_curve[3] + right_curve[3]) / 2.0f;
	float current_lane_width     = left_curve[3] - right_curve[3];
	float corrected_lane_width   = 0.0f;

	left_corrected_offset  = left_curve[3];
	right_corrected_offset = right_curve[3];

	// Test for the existence of road marking by finding the number of peaks
	int index_i = 2;

	while(index_i < num_histogram_bin_ - 2) {
		num_hist_peak += (sum_lane_feature_histogram_[index_i] > 5 && sum_lane_feature_histogram_[index_i] > sum_lane_feature_histogram_[index_i - 1] && sum_lane_feature_histogram_[index_i] > sum_lane_feature_histogram_[index_i - 2] && sum_lane_feature_histogram_[index_i] > sum_lane_feature_histogram_[index_i + 1] && sum_lane_feature_histogram_[index_i] > sum_lane_feature_histogram_[index_i + 2]);
		index_i++;
	}

	if(num_hist_peak > min_histogram_peaks_) {
		return corrected_position;
	}

	/****************
        For left lane roi
        *****************/
	// Compute the index corresponding to the left curve offset
	index_i         = num_histogram_bin_ / 2 + 7;
	correction_flag = 0;

	while(index_i < num_histogram_bin_) {
		// If the position of possible lane marking is found in the lane feature histogram
		if(sum_lane_feature_histogram_[index_i] > histogram_roi_selection_threshold_) {
			// Set correction flag
			correction_flag        = 1;
			left_correction_index_ = index_i;

			break;
		}

		index_i++;
	}

	// If the correction flag is set, increase correction count
	if(correction_flag) {
		left_corrected_offset = static_cast<float>(left_correction_index_ - num_histogram_bin_ / 2) / 10.0f;

		if(left_correction_count_ == 0) {
			left_correction_count_++;
			left_corrected_offset_prev_ = left_corrected_offset;
		} else if(std::abs(left_corrected_offset_prev_ - left_corrected_offset) < 0.2f && std::abs(left_curve[3] - left_corrected_offset) > 0.2f && std::abs(left_corrected_offset) >= 0.6f) {
			left_correction_count_++;
			left_corrected_offset_prev_ = left_corrected_offset;
		} else {
			left_correction_count_ = std::max(left_correction_count_ - 1, 0);
		}

		// If the correction count is greater than or equal to the threshold, correct lane selection roi
		if(left_correction_count_ >= roi_correction_track_count_) {
			corrected_position |= 0x01;
			left_correction_count_ = 0;
		}
	} else {
		left_correction_count_--;

		if(left_correction_count_ < 0) {
			left_correction_count_ = 0;
		}
	}

	/*****************
        For right lane roi
        ******************/
	index_i         = num_histogram_bin_ / 2 - 7;
	correction_flag = 0;

	while(index_i > 0) {
		// If the position of possible lane marking is found in the lane feature histogram
		if(sum_lane_feature_histogram_[index_i] > histogram_roi_selection_threshold_) {
			// Set correction flag
			correction_flag         = 1;
			right_correction_index_ = index_i;

			break;
		}

		index_i--;
	}

	// If the correction flag is set, increase correction count
	if(correction_flag) {
		right_corrected_offset = static_cast<float>(right_correction_index_ - num_histogram_bin_ / 2) / 10.0f;

		if(right_correction_count_ == 0) {
			right_correction_count_++;
			right_corrected_offset_prev_ = right_corrected_offset;
		} else if(std::abs(right_corrected_offset_prev_ - right_corrected_offset) < 0.2f && std::abs(right_curve[3] - right_corrected_offset) > 0.2f && std::abs(right_corrected_offset) >= 0.6f) {
			right_correction_count_++;
			right_corrected_offset_prev_ = right_corrected_offset;
		} else {
			right_correction_count_ = std::max(right_correction_count_ - 1, 0);
		}

		// If the correction count is greater than or equal to the threshold, correct lane selection roi
		if(right_correction_count_ >= roi_correction_track_count_) {
			corrected_position |= 0x02;
			right_correction_count_ = 0;
		}
	} else {
		right_correction_count_--;

		if(right_correction_count_ < 0) {
			right_correction_count_ = 0;
		}
	}

	corrected_lane_width = left_corrected_offset - right_corrected_offset;

	if(corrected_position) {
		if(corrected_lane_width >= g_min_lane_width && corrected_lane_width <= g_max_lane_width) {
			// Correct offsets
			// if(corrected_lane_width >= 2.7f && corrected_lane_width <= 3.7f) {
            if(corrected_lane_width >= 3.5f && corrected_lane_width <= 4.5f) {
				left_curve[3]  = left_corrected_offset;
				right_curve[3] = right_corrected_offset;
			} else {
				float min_offset  = std::min(std::abs(left_corrected_offset), std::abs(right_corrected_offset));
				float diff_offset = std::abs(left_corrected_offset + right_corrected_offset);

				if(diff_offset < min_offset * 0.35f) {
					left_curve[3]  = left_corrected_offset;
					right_curve[3] = right_corrected_offset;
				} else {
					corrected_position = 0;
				}
			}

			// Correct heading angles, curvatures, and curvature derivatives
			if(corrected_position == 1) {
				if(right_lane_quality >= 2) {
					left_curve[0] = right_curve[0];
					left_curve[1] = right_curve[1];
					left_curve[2] = right_curve[2];
				} else {
					left_curve[0] = 0.0f;
					left_curve[1] = 0.0f;
					left_curve[2] = 0.0f;
				}
			} else if(corrected_position == 2) {
				if(left_lane_quality >= 2) {
					right_curve[0] = left_curve[0];
					right_curve[1] = left_curve[1];
					right_curve[2] = left_curve[2];
				} else {
					right_curve[0] = 0.0f;
					right_curve[1] = 0.0f;
					right_curve[2] = 0.0f;
				}
			} else if(corrected_position == 3) {
				left_curve[0] = 0.0f;
				left_curve[1] = 0.0f;
				left_curve[2] = 0.0f;

				right_curve[0] = 0.0f;
				right_curve[0] = 0.0f;
				right_curve[0] = 0.0f;
			}
		} else {
			corrected_position = 0;
		}
	}

	return corrected_position;
}

float FeatureSelection::computeSigmaLane(float x) {
	const float ratio  = 0.00714f;
	const float offset = 1.0f;

	float a = x * ratio + offset;

	float sigma = (a * a) / 2.0f;

	return sigma;
}

float FeatureSelection::computeMaximumDetectionRange(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& curve_param) {
	int num_lane_feature = lane_feature.size();

	float maximum_detection_range = detection_range_max_;

	const float roi_width = detection_range_analysis_roi_width_;

	std::vector<int> num_feature_distance(4, 0);

	for(int index_i = 0; index_i < num_lane_feature; ++index_i) {
		if(lane_feature[index_i].length_line_ == 0) {
			continue;
		}

		float x;
		float y;

		cam_calib->convertImage2World(static_cast<float>(lane_feature[index_i].start_point_x_), static_cast<float>(lane_feature[index_i].start_point_y_), x, y);

		if(x > detection_range_max_) {
			continue;
		}

		float f = curve_param[0] * std::pow(x, 3) + curve_param[1] * std::pow(x, 2) + curve_param[2] * x + curve_param[3];

		if(std::abs(f - y) < roi_width) {
			if(x > detection_range_analysis_distance1_) {
				num_feature_distance[0]++;
			} else if(x > detection_range_analysis_distance2_) {
				num_feature_distance[0]++;
				num_feature_distance[1]++;
			} else if(x > detection_range_analysis_distance3_) {
				num_feature_distance[0]++;
				num_feature_distance[1]++;
				num_feature_distance[2]++;
			} else if(x > detection_range_analysis_distance4_) {
				num_feature_distance[0]++;
				num_feature_distance[1]++;
				num_feature_distance[2]++;
				num_feature_distance[3]++;
			}
		}
	}

	maximum_detection_range = detection_range_max_;

	if(num_feature_distance[0] >= detection_range_analysis_num_feature1_) {
		maximum_detection_range = detection_range1_;
	}

	if(num_feature_distance[1] >= detection_range_analysis_num_feature2_) {
		maximum_detection_range = detection_range2_;
	}

	if(num_feature_distance[2] >= detection_range_analysis_num_feature3_) {
		maximum_detection_range = detection_range3_;
	}

	return maximum_detection_range;
}

int FeatureSelection::selectLaneFeatureInROI(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& curve_param, std::vector<LaneFeature>& detected_lane_feature, int position, float lane_track_roi_width, int lane_quality, int tar_seam_area_flag) {
	int num_lane_feature = lane_feature.size();

	int num_detected_feature_len = 0;

	float c3 = curve_param[0];
	float c2 = curve_param[1];
	float c1 = curve_param[2];
	float c0 = curve_param[3];

	float threshold_x = min_distance_lane_selection_;

	int inner_lane_feature_flag  = 0;
	int inner_lane_feature_index = 0;

	// Tracking roi width.
	float roi_width = lane_track_roi_width;
	// int roi_width = 1;

	int num_detected = 0;

	lane_log_probability_.clear();
	lane_log_probability_.resize(num_lane_feature);

	for(int feature_index = 0; feature_index < num_lane_feature; ++feature_index) {
		if(lane_feature[feature_index].length_line_ == 0) {
			lane_log_probability_[feature_index] = feature_selection_log_probability_invalid_;

			continue;
		}

		// Compute the start point of the feature point in the world coordinate
		float feature_u = static_cast<float>(lane_feature[feature_index].start_point_x_);
		float feature_v = static_cast<float>(lane_feature[feature_index].start_point_y_);
		float x;
		float y;

		cam_calib->convertImage2World(feature_u, feature_v, x, y);

		float feature_start_x = x;
		float feature_start_y = y;

		feature_u = static_cast<float>(lane_feature[feature_index].end_point_x_);
		feature_v = static_cast<float>(lane_feature[feature_index].end_point_y_);

		cam_calib->convertImage2World(feature_u, feature_v, x, y);

		float feature_end_x = x;
		float feature_end_y = y;

		// Compute the roi range
		x                   = feature_start_x;
		float curve_start_y = curve_param[0] * x * x * x + curve_param[1] * x * x + curve_param[2] * x + curve_param[3];

		x                 = feature_end_x;
		float curve_end_y = curve_param[0] * x * x * x + curve_param[1] * x * x + curve_param[2] * x + curve_param[3];

		if(std::abs(feature_start_y - curve_start_y) <= roi_width && feature_start_x > 0) {
			float sum_sqr_error   = 0.0f;
			float sigma_lane      = 0.0f;
			float error           = 0.0f;
			float log_probability = 0.0f;

			int length = 0;

			for(int point_index = 0; point_index < lane_feature[feature_index].length_line_; ++point_index) {
				cam_calib->convertImage2World(static_cast<float>(lane_feature[feature_index].point_x_[point_index]), static_cast<float>(lane_feature[feature_index].point_y_[point_index]), x, y);

				// If the longitudinal distance of the lane feature is less than 0m or greater then 150m, it's invalid
				if(x < 0 || x > (150.0f)) {
					continue;
				}

				float c3x   = c3 * x;
				float curve = c3x * x * x + c2 * x * x + c1 * x + c0;

				sigma_lane = computeSigmaLane(x);
				error      = (y - curve) / sigma_lane;
				sum_sqr_error += (error * error);

				length++;
			}

			if(length > 0) {
				log_probability                      = -sum_sqr_error / static_cast<float>(length);
				lane_log_probability_[feature_index] = log_probability;
			} else {
				lane_log_probability_[feature_index] = feature_selection_log_probability_invalid_;
			}
		} else {
			lane_log_probability_[feature_index] = feature_selection_log_probability_invalid_;
		}
	}

	// Decide the maximum detection range not to select uncertain lane features
	float max_detection_range = computeMaximumDetectionRange(cam_calib, lane_feature, curve_param);

	if(position == 0) {
		max_detection_range_left_ = max_detection_range;
	} else {
		max_detection_range_right_ = max_detection_range;
	}

	// Search for the lane feature which is the closest to the lane selection roi
	int closest_index  = -1;
	int prev_feature_v = 1000;

	float closest_distance = 1000.0f;

	const float weight_lat   = weight_lateral_;
	const float weight_long  = weight_longitudinal_;
	const float weight_len   = weight_length_;
	const float weight_slope = weight_slope_;

	int selection_roi = 0;
	int stop_flag     = 0;

	// If the lane equation is of high quality
	if(lane_quality >= 2) {
		// Search for the closest lane feature
		for(int feature_index = 0; feature_index < num_lane_feature; ++feature_index) {
			if(lane_log_probability_[feature_index] < feature_selection_min_log_probability_ || lane_feature[feature_index].length_line_ == 0) {
				continue;
			}

			float wx1;
			float wy1;
			float wx2;
			float wy2;

			cam_calib->convertImage2World(static_cast<float>(lane_feature[feature_index].start_point_x_), static_cast<float>(lane_feature[feature_index].start_point_y_), wx1, wy1);
			cam_calib->convertImage2World(static_cast<float>(lane_feature[feature_index].end_point_x_), static_cast<float>(lane_feature[feature_index].end_point_y_), wx2, wy2);

			// Do not select lane features further than the maximum detection range which are uncertain
			if(wx1 >= max_detection_range) {
				continue;
			}

			// Compute distance
			float curve_y = c3 * wx1 * wx1 * wx1 + c2 * wx1 * wx1 + c1 * wx1 + c0;

			// Compute slope
			float slope = (wy2 - wy1) / (wx2 - wx1);
			float wxc   = (wx1 + wx2) / 2.0f;

			float heading_angle    = 3 * c3 * wxc * wxc + 2 * c2 * wxc + c1;
			float feature_distance = weight_long * wx1 + weight_lat * std::abs(wy1 - curve_y) + weight_len * lane_feature[feature_index].length_line_ + weight_slope * std::abs(heading_angle - slope);

			if(feature_distance < closest_distance) {
				closest_distance = feature_distance;
				closest_index    = feature_index;
			}
		}

		if(closest_index != -1) {
			detected_lane_feature.emplace_back(lane_feature[closest_index]);
			num_detected_feature_len += lane_feature[closest_index].length_line_;

			prev_feature_v = lane_feature[closest_index].end_point_y_;
		}

		// Nothing to connect if no feature has been selected
		stop_flag = detected_lane_feature.empty() ? 1 : 0;

		while(stop_flag == 0) {
			// Connect the next lane feature
			closest_distance = 1000.0f;
			closest_index    = -1;

			float wx1;
			float wy1;

			cam_calib->convertImage2World(static_cast<float>(detected_lane_feature[detected_lane_feature.size() - 1].end_point_x_), static_cast<float>(detected_lane_feature[detected_lane_feature.size() - 1].end_point_y_), wx1, wy1);

			for(int feature_index = 0; feature_index < num_lane_feature; ++feature_index) {
				if(lane_log_probability_[feature_index] < feature_selection_min_log_probability_ || lane_feature[feature_index].length_line_ == 0 || lane_feature[feature_index].start_point_y_ >= prev_feature_v || lane_feature[feature_index].roi_ != selection_roi) {
					continue;
				}

				float wx2;
				float wy2;

				cam_calib->convertImage2World(static_cast<float>(lane_feature[feature_index].start_point_x_), static_cast<float>(lane_feature[feature_index].start_point_y_), wx2, wy2);

				// Do not select lane features further than the maximum detection range which are uncertain
				if(wx2 >= max_detection_range) {
					continue;
				}

				// Compute slope
				float slope = (wy2 - wy1) / (wx2 - wx1);
				float wxc   = (wx1 + wx2) / 2.0f;

				// Compute lateral distance
				float curve_y = c3 * wx2 * wx2 * wx2 + c2 * wx2 * wx2 + c1 * wx2 + c0;

				// Compute the heading angle of lane equation at wxc
				float heading_angle    = 3 * c3 * wxc * wxc + 2 * c2 * wxc + c1;
				float feature_distance = weight_long * wx2 + weight_lat * std::abs(wy2 - curve_y) + weight_slope * std::abs(heading_angle - slope);

				if(feature_distance < closest_distance) {
					closest_index    = feature_index;
					closest_distance = feature_distance;
				}
			}

			if(closest_index != -1) {
				detected_lane_feature.emplace_back(lane_feature[closest_index]);
				num_detected_feature_len += lane_feature[closest_index].length_line_;

				prev_feature_v = lane_feature[closest_index].end_point_y_;
			} else {
				// If selecting features in the close roi is finished, search the far roi
				if(selection_roi == 0 && tar_seam_area_flag == 0) {
					selection_roi  = 1;
					prev_feature_v = g_image_quarter_height;
				} else {
					stop_flag = 1;
				}
			}
		}
	}

	num_detected = detected_lane_feature.size();

	// If the lane equation is of low quality or no lane feature is selected in the previous process
	if(num_detected == 0) {
		// Select lane features with probability higher than 65%
		for(int feature_index = 0; feature_index < num_lane_feature; ++feature_index) {
			if(lane_log_probability_[feature_index] < feature_selection_min_log_probability_) {
				continue;
			}

			float x;
			float y;

			cam_calib->convertImage2World(static_cast<float>(lane_feature[feature_index].start_point_x_), static_cast<float>(lane_feature[feature_index].start_point_y_), x, y);

			// Do not select lane features further than the maximum detection range which are uncertain
			if(x >= max_detection_range) {
				continue;
			}

			if(lane_feature[feature_index].length_line_ > 0) {
				detected_lane_feature.emplace_back(lane_feature[feature_index]);
				num_detected_feature_len += lane_feature[feature_index].length_line_;
			}
		}
	}

	num_detected = detected_lane_feature.size();

	// If there's no features of which the probability is greater than or equal to 70%
	if(num_detected == 0) {
		// Select features having probability greater than 0%
		for(int feature_index = 0; feature_index < num_lane_feature; ++feature_index) {
			if(lane_log_probability_[feature_index] > feature_selection_log_probability_invalid_) {
				detected_lane_feature.emplace_back(lane_feature[feature_index]);
				num_detected_feature_len += lane_feature[feature_index].length_line_;
			}
		}
	}

	num_detected = detected_lane_feature.size();

	// In dual lane, it's likely that the closest feature is not of index 0
	int closest_y;

	if(num_detected > 0) {
		// Find the closest feature
		closest_y     = detected_lane_feature[0].start_point_y_;
		closest_index = 0;

		for(int feature_index = 1; feature_index < num_detected; ++feature_index) {
			if(closest_y < detected_lane_feature[feature_index].start_point_y_) {
				closest_y     = detected_lane_feature[feature_index].start_point_y_;
				closest_index = feature_index;
			}
		}

		float feature_u = static_cast<float>(detected_lane_feature[closest_index].start_point_x_);
		float feature_v = static_cast<float>(detected_lane_feature[closest_index].start_point_y_);

		// Check if the closest feature is in the acceptable range
		float x;
		float y;

		cam_calib->convertImage2World(feature_u, feature_v, x, y);

		float feature_start_x = x;
		float feature_start_y = y;

		if(feature_start_x > threshold_x) {
			num_detected = 0;
		}
	}

	return 1;
}

void FeatureSelection::initLaneTrackROI(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int position) {
	float left_offset  = left_curve[3];
	float right_offset = right_curve[3];
	float lane_width   = 0.0f;

	// Initial offset: -1.1m
	int index_right = num_histogram_bin_ / 2 - 11;

	// Initial offset: 1.1m
	int index_left = num_histogram_bin_ / 2 + 11;

	if(position & 0x01) {
		// Search for the left offset
		while(index_left < num_histogram_bin_) {
			if(sum_lane_feature_histogram_[index_left] >= histogram_roi_selection_threshold_) {
				left_offset = static_cast<float>(index_left - num_histogram_bin_ / 2) / 10.0f;

				break;
			}

			index_left++;
		}
	}

	// Search for the right offset
	if(position & 0x02) {
		while(index_right >= 0) {
			if(sum_lane_feature_histogram_[index_right] >= histogram_roi_selection_threshold_) {
				right_offset = static_cast<float>(index_right - num_histogram_bin_ / 2) / 10.0f;

				break;
			}

			index_right--;
		}
	}

	// Update initial tracking roi
	if(left_curve[3] != left_offset) {
		left_curve[0] = 0.0f;
		left_curve[1] = 0.0f;
		left_curve[2] = 0.0f;
		left_curve[3] = left_offset;
	}

	if(right_curve[3] != right_offset) {
		right_curve[0] = 0.0f;
		right_curve[1] = 0.0f;
		right_curve[2] = 0.0f;
		right_curve[3] = right_offset;
	}

	// Iteratively correct tracking rois
	int iteration = 0;

	// while(iteration < 5 && lane_width < 4.0f) {
    while(iteration < 5 && lane_width < 4.5f) {
		lane_width = left_offset - right_offset;

		// If the lane width is narrower than the normal lane width

		if(lane_width >= 3.5f && lane_width <= 4.5f) {
			// Update initial tracking roi
			if(left_curve[3] != left_offset) {
				left_curve[0] = 0.0f;
				left_curve[1] = 0.0f;
				left_curve[2] = 0.0f;
				left_curve[3] = left_offset;
			}

			if(right_curve[3] != right_offset) {
				right_curve[0] = 0.0f;
				right_curve[1] = 0.0f;
				right_curve[2] = 0.0f;
				right_curve[3] = right_offset;
			}

			break;
		}

		if(std::abs(left_offset) < std::abs(right_offset) && (position & 0x01)) {
			// Search for the left offset
			index_left++;

			while(index_left < num_histogram_bin_) {
				if(sum_lane_feature_histogram_[index_left] >= histogram_roi_selection_threshold_) {
					left_offset = static_cast<float>(index_left - num_histogram_bin_ / 2) / 10.0f;

					break;
				}

				index_left++;
			}
		} else if(position & 0x02) {
			// Search for the right offset
			index_right--;

			while(index_right >= 0) {
				if(sum_lane_feature_histogram_[index_right] >= histogram_roi_selection_threshold_) {
					right_offset = static_cast<float>(index_right - num_histogram_bin_ / 2) / 10.0f;

					break;
				}

				index_right--;
			}
		}

		iteration++;
	}
}

void FeatureSelection::computeLaneVanishingPoint(LaneFeature& left_feature, LaneFeature& right_feature, int& point_x, int& point_y) {
	int left_end_x;
	int left_end_y;

	if(left_feature.length_line_ > max_feature_length_for_vanishing_point_) {
		left_end_x = left_feature.point_x_[max_feature_length_for_vanishing_point_ - 1];
		left_end_y = left_feature.point_y_[max_feature_length_for_vanishing_point_ - 1];
	} else {
		left_end_x = left_feature.end_point_x_;
		left_end_y = left_feature.end_point_y_;
	}

	int right_end_x;
	int right_end_y;

	if(right_feature.length_line_ > max_feature_length_for_vanishing_point_) {
		right_end_x = right_feature.point_x_[max_feature_length_for_vanishing_point_ - 1];
		right_end_y = right_feature.point_y_[max_feature_length_for_vanishing_point_ - 1];
	} else {
		right_end_x = right_feature.end_point_x_;
		right_end_y = right_feature.end_point_y_;
	}

	float left_angle;
	float left_offset;

	if((left_end_y - left_feature.start_point_y_) != 0) {
		left_angle  = static_cast<float>(left_end_x - left_feature.start_point_x_) / (left_end_y - left_feature.start_point_y_);
		left_offset = static_cast<float>(left_feature.start_point_x_) - left_angle * left_feature.start_point_y_;
	} else {
		left_angle  = 0.0f;
		left_offset = 0.0f;
	}

	float right_angle;
	float right_offset;

	if((right_end_y - right_feature.start_point_y_) != 0) {
		right_angle  = static_cast<float>(right_end_x - right_feature.start_point_x_) / (right_end_y - right_feature.start_point_y_);
		right_offset = static_cast<float>(right_feature.start_point_x_) - right_angle * right_feature.start_point_y_;
	} else {
		right_angle  = 0.0f;
		right_offset = 0.0f;
	}

	float tmp;

	if(left_angle != right_angle) {
		tmp = (right_offset - left_offset) / (left_angle - right_angle);
	} else {
		tmp = 100.0f;
	}

	point_y = static_cast<int>(tmp);
	point_x = static_cast<int>(tmp * left_angle + left_offset);
}

void FeatureSelection::detectLaneMarkingCandidates(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature_in, std::vector<LaneFeature>& left_lane_feature_out1, std::vector<LaneFeature>& right_lane_feature_in, std::vector<LaneFeature>& right_lane_feature_out1, int& left_lane_marking_flag, int& right_lane_marking_flag, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int road_marking_flag) {
	float post_left_angle  = left_curve[2];
	float post_left_offset = left_curve[3];

	float post_right_angle  = right_curve[2];
	float post_right_offset = right_curve[3];

	int left_lane_feature_number  = left_lane_feature_in.size();
	int right_lane_feature_number = right_lane_feature_in.size();

	int left_lane_feature_flag  = 0;
	int right_lane_feature_flag = 0;

	const float min_lane_width = g_min_lane_width;
	const float max_lane_width = g_max_lane_width;
	const float upper_x        = max_distance_lane_detection_;

	int feature_count = 0;
	int save_start_y  = 0;

	left_lane_marking_flag  = 1;
	right_lane_marking_flag = 1;

	float angle_left  = post_left_angle;
	float offset_left = post_left_offset;

	float angle_right  = post_right_angle;
	float offset_right = post_right_offset;

	float cost_left      = 10000.0f;
	float cost_right     = 10000.0f;
	float min_cost_left  = 10000.0f;
	float min_cost_right = 10000.0f;

	// Weight for the distance between the current candidate and the previous lane
	int weight1 = 100;

	// Weight for the candidate length
	int weight2 = 10;

	// weight for the distance in image
	int weight3 = 1;

	float lane_range;

	if(road_marking_flag != 0) {
		lane_range = feature_detection_roi_width_narrow_;

		weight1 = 2000;
		weight2 = 10;
	} else {
		lane_range = feature_detection_roi_width_normal_;

		weight1 = 100;
		weight2 = 10;
	}

	// Select lines based on the hypothesis of lane
	int max_left_len  = -1;
	int max_right_len = -1;

	// Compute the image point corresponding to the real world point at x = 50m
	float vanishing_u1;
	float vanishing_v1;

	cam_calib->convertWorld2Image(50.0f, 0.0f, vanishing_u1, vanishing_v1);

	// Compute the position of the vanishing point
	float vanishing_u2;
	float vanishing_v2;

	cam_calib->computeCameraVanishingPoint(vanishing_u2, vanishing_v2);

	// Left lane
	for(int i = 0; i < left_lane_feature_number; ++i) {
		// Compute the start point of the i-th lane in the world coordinate
		float left_x;
		float left_y;

		cam_calib->convertImage2World(static_cast<float>(left_lane_feature_in[i].start_point_x_), static_cast<float>(left_lane_feature_in[i].start_point_y_), left_x, left_y);

		// Compute the error between the position of the i-th lane and the predicted left lane position
		float world_distance = std::abs(left_y - (angle_left * left_x + offset_left));

		// Test for the condition if j-th lane
		// The length of the feature in the image coordinate is longer than 5 pixels
		// The lane should be located in max lane width
		// The distance between the i-th lane and the predicted position of the left lane should be closer than the threshold
		// The start position of the i-th lane has to be closer than 2.5m
		// If the condition is not satisfied, skip
		if(!(left_lane_feature_in[i].length_line_ > 0 && left_y < max_lane_width && world_distance < lane_range && left_x < upper_x)) {
			continue;
		}

		// Compute the cost for the left lane
		cost_left = weight1 * world_distance - weight2 * left_lane_feature_in[i].length_line_ - weight3 * left_x;

		// Right lane
		for(int j = 0; j < right_lane_feature_number; ++j) {
			// Compute the start point of the i-th lane in the world coordinate
			float right_x;
			float right_y;

			cam_calib->convertImage2World(static_cast<float>(right_lane_feature_in[j].start_point_x_), static_cast<float>(right_lane_feature_in[j].start_point_y_), right_x, right_y);

			// Compute the error between the position of the j-th lane and the predicted right lane position
			world_distance = std::abs(right_y - (angle_right * right_x + offset_right));

			// Test for the condition of j-th lane
			if(!(right_lane_feature_in[j].length_line_ > 0 && right_y > -max_lane_width && world_distance < lane_range && right_x < upper_x)) {
				continue;
			}

			// Compute the point where the left and the right lines meet
			int vanishing_x;
			int vanishing_y;

			computeLaneVanishingPoint(left_lane_feature_in[i], right_lane_feature_in[j], vanishing_x, vanishing_y);

			// If the point where the two lines meet is not in the acceptable range, skip
			if(vanishing_y < (vanishing_v2 - 40) || vanishing_y > (vanishing_v1 + 35)) {
				continue;
			}

			// Compute the cost for the right lane
			cost_right = weight1 * world_distance - weight2 * right_lane_feature_in[j].length_line_ - weight3 * right_x;

			// If the width of lane satisfies the threshold, find longest lanes

			if(std::abs(left_y - right_y) >= min_lane_width) {
				if(cost_left < min_cost_left) {
					// 0: not used
					// 1: lane is found
					// 2: multiple lane, the lane first found is the innermost lane
					// 3: multiple lane, the lane first found is an outer lane. therefore it has been exchanged for the inner lane
					// 4: the lane candidate found first is wrong. therefore another lane has been selected
					left_lane_feature_flag = 1;
					max_left_len           = left_lane_feature_in[i].length_line_;

					left_lane_feature_out1.clear();
					left_lane_feature_out1.push_back(left_lane_feature_in[i]);

					min_cost_left = cost_left;
				}

				if(cost_right < min_cost_right) {
					right_lane_feature_flag = 1;
					max_right_len           = right_lane_feature_in[j].length_line_;

					right_lane_feature_out1.clear();
					right_lane_feature_out1.push_back(right_lane_feature_in[j]);

					min_cost_right = cost_right;
				}
			}
		}
	}

	// If a pair of left and right lanes are not found
	if(max_left_len == -1 && max_right_len == -1) {
		int left_feature_index  = -1;
		int right_feature_index = -1;
		min_cost_left           = 10000.0f;
		min_cost_right          = 10000.0f;

		// Find the left lane feature with the lowest cost
		// Left lane
		for(int i = 0; i < left_lane_feature_number; ++i) {
			// Compute the start point of the i-th lane in the world coordinate
			float left_x;
			float left_y;

			cam_calib->convertImage2World(static_cast<float>(left_lane_feature_in[i].start_point_x_), static_cast<float>(left_lane_feature_in[i].start_point_y_), left_x, left_y);

			// Compute the error between the position of the i-th lane and predicted left lane position
			float world_distance = std::abs(left_y - (angle_left * left_x + offset_left));

			// Test for the condition if i-th lane
			// The length of the feature in the image coordinate is longer than 5 pixels
			// The lane should be located in max lane width
			// The distance between the i-th lane and the predicted position of the left lane should be closer than the threshold
			// The start position of the i-th lane has to be closer than 2.5m
			// If the condition is not satisfied, skip
			if(!(left_lane_feature_in[i].length_line_ > 0 && left_y < max_lane_width && world_distance < lane_range && left_x < upper_x)) {
				continue;
			}

			// Compute the cost for the left lane
			cost_left = weight1 * world_distance - weight2 * left_lane_feature_in[i].length_line_ - weight3 * left_x;

			if(cost_left < min_cost_left) {
				min_cost_left      = cost_left;
				left_feature_index = i;
			}
		}

		// Find the right lane feature with the lowest cost
		// Right lane
		for(int i = 0; i < right_lane_feature_number; ++i) {
			// Compute the start point of the i-th lane in the world coordinate
			float right_x;
			float right_y;

			cam_calib->convertImage2World(static_cast<float>(right_lane_feature_in[i].start_point_x_), static_cast<float>(right_lane_feature_in[i].start_point_y_), right_x, right_y);

			// Compute the error between the position of the i-th lane and the predicted right lane position
			float world_distance = std::abs(right_y - (angle_right * right_x + offset_right));

			// Test for the condition if i-th lane
			// The length of the feature in the image coordinate is longer than 5 pixels
			// The lane should be located in max lane width
			// The distance between the i-th lane and the predicted position of the left lane should be closer than the threshold
			// The start position of the i-th lane has to be closer than 2.5m
			// If the condition is not satisfied, skip
			if(!(right_lane_feature_in[i].length_line_ > 0 && right_y < max_lane_width && world_distance < lane_range && right_x < upper_x)) {
				continue;
			}

			// Compute the cost for the right lane
			cost_right = weight1 * world_distance - weight2 * right_lane_feature_in[i].length_line_ - weight3 * right_x;

			if(cost_right < min_cost_right) {
				min_cost_right      = cost_right;
				right_feature_index = i;
			}
		}

		// Select one left lane feature which is more likely to be a left lane feature
		if(left_feature_index != -1) {
			left_lane_feature_out1.clear();
			left_lane_feature_out1.emplace_back(left_lane_feature_in[left_feature_index]);

			max_left_len           = left_lane_feature_in[left_feature_index].length_line_;
			left_lane_marking_flag = 1;
		}

		// Select one right lane feature which is more likely to be a right lane feature
		if(right_feature_index != -1) {
			right_lane_feature_out1.clear();
			right_lane_feature_out1.emplace_back(right_lane_feature_in[right_feature_index]);

			max_right_len           = right_lane_feature_in[right_feature_index].length_line_;
			right_lane_marking_flag = 1;
		}
	}

	// If the left lane is not found
	if(max_left_len == -1) {
		left_lane_marking_flag = 4;
		left_lane_feature_flag = 0;

		left_lane_feature_out1.clear();
	}

	// If the right lane is not found
	if(max_right_len == -1) {
		right_lane_marking_flag = 4;
		right_lane_feature_flag = 0;

		right_lane_feature_out1.clear();
	}
}

}  // namespace egolane