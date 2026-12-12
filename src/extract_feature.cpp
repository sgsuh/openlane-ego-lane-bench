#include <opencv2/opencv.hpp>

#include "common.h"
#include "extract_feature.h"

#define INT_SIGN(a)                (a >= 0 ? 1 : -1)
#define CONV1x3(img_ptr, mask_ptr) (*((img_ptr)-1) * *((mask_ptr)-1) + *((img_ptr)) * *((mask_ptr)) + *((img_ptr) + 1) * *((mask_ptr) + 1))
#define CONV1x5(img_ptr, mask_ptr) (*((img_ptr)-2) * *((mask_ptr)-2) + *((img_ptr)-1) * *((mask_ptr)-1) + *((img_ptr)) * *((mask_ptr)) + *((img_ptr) + 1) * *((mask_ptr) + 1) + *((img_ptr) + 2) * *((mask_ptr) + 2))
#define CONV1x7(img_ptr, mask_ptr) (*((img_ptr)-3) * *((mask_ptr)-3) + *((img_ptr)-2) * *((mask_ptr)-1) + *((img_ptr)-1) * *((mask_ptr)-1) + *((img_ptr)) * *((mask_ptr)) + *((img_ptr) + 1) * *((mask_ptr) + 1) + *((img_ptr) + 2) * *((mask_ptr) + 2) + *((img_ptr) + 3) * *((mask_ptr) + 3))

namespace egolane {
FeatureExtractor::FeatureExtractor() {
	num_lane_feature_point_ = 0;

	min_lane_width_.resize(g_image_quarter_height);
	max_lane_width_.resize(g_image_quarter_height);

	lane_width_conversion_factor_.resize(g_image_quarter_height);

	distance_.resize(num_edge_detection_sub_region_ + 1);
	left_.resize(num_edge_detection_sub_region_ + 1);
	right_.resize(num_edge_detection_sub_region_ + 1);
	left_u_.resize(num_edge_detection_sub_region_ + 1);
	left_v_.resize(num_edge_detection_sub_region_ + 1);
	right_u_.resize(num_edge_detection_sub_region_ + 1);
	right_v_.resize(num_edge_detection_sub_region_ + 1);

	distance_int_.resize(num_edge_detection_sub_region_ + 1);
	center_.resize(num_edge_detection_sub_region_ + 1);

	theta_left_.resize(num_edge_detection_sub_region_);
	theta_right_.resize(num_edge_detection_sub_region_);
}

FeatureExtractor::~FeatureExtractor() {
}

void FeatureExtractor::computeMarkerWidthLookupTable(std::shared_ptr<CameraCalibration>& cam_calib, int start_line) {
	// Compute the range of lane marker width
	float min_lane_width = min_lane_marking_width_;
	float max_lane_width = max_lane_marking_width_;

	for(int index_height = start_line; index_height < g_image_quarter_height; ++index_height) {
		// Compute the maximum search range
		float world_x;
		float world_y;

		cam_calib->convertImage2World(static_cast<float>(g_image_quarter_width / 2), static_cast<float>(index_height), world_x, world_y);

		// Compute the minimum lane width in the image coordinate
		float image_u;
		float image_v;

		cam_calib->convertWorld2Image(world_x, world_y - min_lane_width, image_u, image_v);

		min_lane_width_[index_height] = static_cast<int>(image_u) - g_image_quarter_width / 2;

		// Compute the maximum lane width in the image coordinate
		cam_calib->convertWorld2Image(world_x, world_y - max_lane_width, image_u, image_v);

		max_lane_width_[index_height] = static_cast<int>(image_u + 0.5f) - g_image_quarter_width / 2;

		lane_width_conversion_factor_[index_height] = max_lane_width / max_lane_width_[index_height];
	}
}

std::vector<int> FeatureExtractor::detectPosNegEdge(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<unsigned char>& input_image, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int start_line, int end_line) {
	// Which is the radius of median filtering in preprocessing step
	const int width_margin = 0;

	int sum_mask_value = 0;

	for(int index = 0; index < 4; ++index) {
		if(std::fabs(left_curve[index]) == 0.0f) {
			left_curve[index] = 0.0f;
		}

		if(std::fabs(right_curve[index]) == 0.0f) {
			right_curve[index] = 0.0f;
		}
	}

	// Coefficients of the left curve equation
	float cl3 = left_curve[0];
	float cl2 = left_curve[1];
	float cl1 = left_curve[2];
	float cl0 = left_curve[3];

	// Coefficients of the right curve equation
	float cr3 = right_curve[0];
	float cr2 = right_curve[1];
	float cr1 = right_curve[2];
	float cr0 = right_curve[3];

	// Assign distances of sub regions
	distance_[0] = 0.3f;
	distance_[1] = 10.0f;
	distance_[2] = 15.0f;
	distance_[3] = 30.0f;
	distance_[4] = 60.0f;

	// Compute the y-coordinates of the left and the lane equation at the boundaries of subregions
	for(int i = 0; i <= num_edge_detection_sub_region_; ++i) {
		left_[i]  = cl3 * std::pow(distance_[i], 3) + cl2 * std::pow(distance_[i], 2) + cl1 * distance_[i] + cl0;
		right_[i] = cr3 * distance_[i] * distance_[i] * distance_[i] + cr2 * distance_[i] * distance_[i] + cr1 * distance_[i] + cr0;
	}

	// Compute the center position of subregions
	for(int i = 0; i <= num_edge_detection_sub_region_; ++i) {
		cam_calib->convertWorld2Image(distance_[i], left_[i], left_u_[i], left_v_[i]);
		cam_calib->convertWorld2Image(distance_[i], right_[i], right_u_[i], right_v_[i]);

		distance_int_[i] = static_cast<int>((left_v_[i] + right_v_[i]) / 2.0f);
		center_[i]       = static_cast<int>((left_u_[i] + right_u_[i]) / 2.0f);

		// Make odd number to apply loop unrolling
		if(center_[i] % 2 == 0) {
			center_[i]++;
		}

		// Boundary check
		if(center_[i] >= g_image_quarter_width - 1) {
			center_[i] = g_image_quarter_width - 3;
		} else if(center_[i] < 1) {
			center_[i] = 1;
		}
	}

	// Compute the angle of each sub region
	for(int i = 0; i < num_edge_detection_sub_region_; ++i) {
		theta_left_[i]  = std::atan2(left_v_[i] - left_v_[i + 1], left_u_[i + 1] - left_u_[i]);
		theta_right_[i] = std::atan2(right_v_[i] - right_v_[i + 1], right_u_[i + 1] - right_u_[i]);
	}

	// For each subregion, compute the steerable filter
	// Far ROI2
	int sign_left  = INT_SIGN(theta_left_[3]);
	int sign_right = INT_SIGN(theta_right_[3]);

	for(int i = 0; i < 9; ++i) {
		g_left_far3_[i]  = (static_cast<float>(gx_[i]) * std::sin(theta_left_[3]) + static_cast<float>(gy_[i]) * std::cos(theta_left_[3])) * sign_left;
		g_right_far3_[i] = (static_cast<float>(gx_[i]) * std::sin(theta_right_[3]) + static_cast<float>(gy_[i]) * std::cos(theta_right_[3])) * sign_right;
	}

	// Far ROI
	sign_left  = INT_SIGN(theta_left_[2]);
	sign_right = INT_SIGN(theta_right_[2]);

	for(int i = 0; i < 9; ++i) {
		g_left3_[i]  = (static_cast<float>(gx_[i]) * std::sin(theta_left_[2]) + static_cast<float>(gy_[i]) * std::cos(theta_left_[2])) * sign_left;
		g_right3_[i] = (static_cast<float>(gx_[i]) * std::sin(theta_right_[2]) + static_cast<float>(gy_[i]) * std::cos(theta_right_[2])) * sign_right;
	}

	// Middle ROI
	sign_left  = INT_SIGN(theta_left_[1]);
	sign_right = INT_SIGN(theta_right_[1]);

	for(int i = 0; i < 15; ++i) {
		g_left5_[i]  = (static_cast<float>(gx5_[i]) * std::sin(theta_left_[1]) + static_cast<float>(gy5_[i]) * std::cos(theta_left_[1])) * sign_left / 2.0f;
		g_right5_[i] = (static_cast<float>(gx5_[i]) * std::sin(theta_right_[1]) + static_cast<float>(gy5_[i]) * std::cos(theta_right_[1])) * sign_right / 2.0f;
	}

	// Close ROI
	sign_left  = INT_SIGN(theta_left_[0]);
	sign_right = INT_SIGN(theta_right_[0]);

	for(int i = 0; i < 21; ++i) {
		g_left7_[i]  = (static_cast<float>(gx7_[i]) * std::sin(theta_left_[0]) + static_cast<float>(gy7_[i]) * std::cos(theta_left_[0])) * sign_left / 3.0f;
		g_right7_[i] = (static_cast<float>(gx7_[i]) * std::sin(theta_right_[0]) + static_cast<float>(gy7_[i]) * std::cos(theta_right_[0])) * sign_right / 3.0f;
	}

	int mask_size = 3;

	std::vector<int> edge_image(g_image_quarter_width * g_image_quarter_height, 0);

	for(int index_height = start_line + 1; index_height < end_line - 1; ++index_height) {
		unsigned int index_row = index_height * g_image_quarter_width;

		unsigned char* img_m1_ptr = input_image.data() + (index_row - g_image_quarter_width);
		unsigned char* img_ptr    = input_image.data() + index_row;
		unsigned char* img_p1_ptr = input_image.data() + (index_row + g_image_quarter_width);

		// Close Distance
		if(index_height > distance_int_[1]) {
			int row_index = 0;
			mask_size     = 7;

			float* mask_lm1_ptr = g_left7_.data() + 3;
			float* mask_l_ptr   = g_left7_.data() + 10;
			float* mask_lp1_ptr = g_left7_.data() + 17;

			float* mask_rm1_ptr = g_right7_.data() + 3;
			float* mask_r_ptr   = g_right7_.data() + 10;
			float* mask_rp1_ptr = g_right7_.data() + 17;

			img_m1_ptr += mask_size / 2 + width_margin;
			img_ptr += mask_size / 2 + width_margin;
			img_p1_ptr += mask_size / 2 + width_margin;

			int roi_center = center_[row_index + 1];

			unsigned int index = index_row + mask_size / 2 + width_margin;

			for(int index_width = mask_size / 2 + width_margin; index_width < roi_center; ++index_width) {
				sum_mask_value = CONV1x7(img_m1_ptr, mask_lm1_ptr) + CONV1x7(img_ptr, mask_l_ptr) + CONV1x7(img_p1_ptr, mask_lp1_ptr);

				edge_image[index++] = static_cast<int>(sum_mask_value);

				img_m1_ptr++;
				img_ptr++;
				img_p1_ptr++;
			}

			for(int index_width = roi_center; index_width < g_image_quarter_width - mask_size / 2 - width_margin; ++index_width) {
				sum_mask_value = CONV1x7(img_m1_ptr, mask_rm1_ptr) + CONV1x7(img_ptr, mask_r_ptr) + CONV1x7(img_p1_ptr, mask_rp1_ptr);

				edge_image[index++] = static_cast<int>(sum_mask_value);

				img_m1_ptr++;
				img_ptr++;
				img_p1_ptr++;
			}

			// Middle distance
		} else if(index_height > distance_int_[2]) {
			int row_index = 1;
			mask_size     = 5;

			float* mask_lm1_ptr = g_left5_.data() + 2;
			float* mask_l_ptr   = g_left5_.data() + 7;
			float* mask_lp1_ptr = g_left5_.data() + 12;

			float* mask_rm1_ptr = g_right5_.data() + 2;
			float* mask_r_ptr   = g_right5_.data() + 7;
			float* mask_rp1_ptr = g_right5_.data() + 12;

			img_m1_ptr += mask_size / 2 + width_margin;
			img_ptr += mask_size / 2 + width_margin;
			img_p1_ptr += mask_size / 2 + width_margin;

			int roi_center = center_[row_index + 1];

			unsigned int index = index_row + mask_size / 2 + width_margin;

			for(int index_width = mask_size / 2 + width_margin; index_width < roi_center; ++index_width) {
				sum_mask_value = CONV1x5(img_m1_ptr, mask_lm1_ptr) + CONV1x5(img_ptr, mask_l_ptr) + CONV1x5(img_p1_ptr, mask_lp1_ptr);

				edge_image[index++] = static_cast<int>(sum_mask_value);

				img_m1_ptr++;
				img_ptr++;
				img_p1_ptr++;
			}

			for(int index_width = roi_center; index_width < g_image_quarter_width - mask_size / 2 - width_margin; ++index_width) {
				sum_mask_value = CONV1x5(img_m1_ptr, mask_rm1_ptr) + CONV1x5(img_ptr, mask_r_ptr) + CONV1x5(img_p1_ptr, mask_rp1_ptr);

				edge_image[index++] = static_cast<int>(sum_mask_value);

				img_m1_ptr++;
				img_ptr++;
				img_p1_ptr++;
			}

			// Far distance
		} else {
			int row_index = 2;
			mask_size     = 3;

			float* mask_lm1_ptr = g_left3_.data() + 1;
			float* mask_l_ptr   = g_left3_.data() + 4;
			float* mask_lp1_ptr = g_left3_.data() + 7;

			float* mask_rm1_ptr = g_right3_.data() + 1;
			float* mask_r_ptr   = g_right3_.data() + 4;
			float* mask_rp1_ptr = g_right3_.data() + 7;

			img_m1_ptr += mask_size / 2 + width_margin;
			img_ptr += mask_size / 2 + width_margin;
			img_p1_ptr += mask_size / 2 + width_margin;

			int roi_center = center_[row_index + 1];

			unsigned int index = index_row + mask_size / 2 + width_margin;

			for(int index_width = mask_size / 2 + width_margin; index_width < roi_center; ++index_width) {
				sum_mask_value = CONV1x3(img_m1_ptr, mask_lm1_ptr) + CONV1x3(img_ptr, mask_l_ptr) + CONV1x3(img_p1_ptr, mask_lp1_ptr);

				edge_image[index++] = static_cast<int>(sum_mask_value);

				img_m1_ptr++;
				img_ptr++;
				img_p1_ptr++;
			}

			for(int index_width = roi_center; index_width < g_image_quarter_width - mask_size / 2 - width_margin; ++index_width) {
				sum_mask_value = CONV1x3(img_m1_ptr, mask_rm1_ptr) + CONV1x3(img_ptr, mask_r_ptr) + CONV1x3(img_p1_ptr, mask_rp1_ptr);

				edge_image[index++] = static_cast<int>(sum_mask_value);

				img_m1_ptr++;
				img_ptr++;
				img_p1_ptr++;
			}
		}
	}

	return edge_image;
}

std::vector<int> FeatureExtractor::findEdgePeak(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<unsigned char>& input_image, std::vector<int>& edge_image, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int left_dual_lane_flag, int right_dual_lane_flag, int start_line, int end_line) {
	int image_width          = g_image_quarter_width;
	int image_height         = g_image_quarter_height;
	int edge_threshold       = min_edge_intensity_;
	int peak_type            = 0;
	int continuity_count     = 0;
	int min_continuity_count = 2;

	std::array<float, 4> center_curve;

	float sum_lane_width = 0;

	num_lane_feature_point_ = 0;

	for(int index_i = 0; index_i < 4; ++index_i) {
		center_curve[index_i] = (left_curve[index_i] + right_curve[index_i]) / 2.0f;
	}

	float far_dist_u;
	float far_dist_v;

	cam_calib->convertWorld2Image(edge_intensity_far_distance_, 0.0f, far_dist_u, far_dist_v);

	const int window_width = 5;

	// Initialize peak points
	std::vector<int> peak_image(image_width * image_height, 0);

	int max_value;
	int max_index;

	int min_value;
	int min_index;

	// For each row
	for(int index_height = start_line; index_height < end_line; ++index_height) {
		min_continuity_count   = 1;
		unsigned int row_index = index_height * image_width;

		continuity_count = 0;
		peak_type        = edge_type_none_;

		// For each column
		for(int index_width = 0; index_width < image_width; ++index_width) {
			unsigned int index = row_index + index_width;
			edge_threshold     = min_edge_intensity_;

			// If a positive edge is found and looking for the positive peak
			if(peak_type == edge_type_positive_) {
				if(edge_image[index] >= edge_threshold) {
					if(edge_image[index] > max_value) {
						max_value = edge_image[index];
						max_index = index;
					}

					continuity_count++;
				} else {
					// If peak point is found
					if(continuity_count >= min_continuity_count) {
						peak_image[max_index] = positive_edge_;
					}

					continuity_count = 0;
					peak_type        = edge_type_none_;
				}

				// If a negative edge is found and looking for the negative peak
			} else if(peak_type == edge_type_negative_) {
				if(edge_image[index] <= -edge_threshold) {
					if(edge_image[index] < min_value) {
						min_value = edge_image[index];
						min_index = index;
					}

					continuity_count++;
				} else {
					// If peak point is found
					if(continuity_count >= min_continuity_count) {
						peak_image[min_index] = negative_edge_;
					}

					continuity_count = 0;
					peak_type        = edge_type_none_;
				}
			}

			// If no edge of which the intensity is greater than the threshold is not found yet
			if(peak_type == edge_type_none_) {
				// If positive edge is found
				if(edge_image[index] >= edge_threshold) {
					// Positive edge is found
					peak_type        = edge_type_positive_;
					max_value        = edge_image[index];
					max_index        = index;
					continuity_count = 1;
				} else if(edge_image[index] <= -edge_threshold) {
					peak_type        = edge_type_negative_;
					min_value        = edge_image[index];
					min_index        = index;
					continuity_count = 1;
				}
			}
		}
	}

	lane_peak_left_.clear();
	lane_peak_right_.clear();

	// Compute the row of image above which, merged dual lane features are extracted
	float image_u;
	float image_v;

	cam_calib->convertWorld2Image(min_distance_merged_dual_lane_, 0.0f, image_u, image_v);

	int min_distance_merged_dual_lane = static_cast<int>(image_v);

	// Edge pixel pairing
	for(int index_height = end_line; index_height >= start_line; --index_height) {
		unsigned int row_index = index_height * image_width;
		int          pos_u     = 0;
		int          neg_u     = -1000;

		// Test if the positive edge is on the left half plane
		float world_x;
		float world_y;

		cam_calib->convertImage2World(static_cast<float>(image_width / 2), static_cast<float>(index_height), world_x, world_y);

		float x = world_x;
		float y = center_curve[0] * x * x * x + center_curve[1] * x * x + center_curve[2] * x + center_curve[3];

		cam_calib->convertWorld2Image(x, y, image_u, image_v);

		int center_u = static_cast<float>(image_u);

		// Search for positive edges on the left half image
		for(int index_width = 0; index_width < center_u; ++index_width) {
			unsigned int index = row_index + index_width;

			if(peak_image[index] == positive_edge_) {
				pos_u            = index_width;
				int marker_width = pos_u - neg_u;

				if(marker_width >= min_lane_width_[index_height] && marker_width <= max_lane_width_[index_height]) {  //&&
					// num_lane_peak_left_ < num_lane_peak_) {
					LanePeak tmp;

					tmp.neg_edge_u_ = neg_u;
					tmp.pos_edge_u_ = pos_u;
					tmp.edge_v_     = index_height;
					tmp.clustered_  = 0;

					lane_peak_left_.emplace_back(tmp);

					peak_image[index] = positive_lane_edge_;
				} else if(left_dual_lane_flag == 1 && index_height <= min_distance_merged_dual_lane && marker_width >= min_lane_width_[index_height] * factor_merged_dual_lane_width_ && marker_width <= max_lane_width_[index_height] * factor_merged_dual_lane_width_) {
					LanePeak tmp;

					tmp.neg_edge_u_ = neg_u;
					tmp.pos_edge_u_ = pos_u;
					tmp.edge_v_     = index_height;
					tmp.clustered_  = 0;

					lane_peak_left_.emplace_back(tmp);

					peak_image[index] = positive_lane_edge_;
				}

				neg_u = -1000;
			} else if(peak_image[index] == negative_edge_) {
				neg_u = index_width;
			}
		}

		// Search for negative edges on the right half image
		for(int index_width = center_u; index_width < image_width; ++index_width) {
			unsigned int index = row_index + index_width;

			if(peak_image[index] == positive_edge_) {
				pos_u            = index_width;
				int marker_width = pos_u - neg_u;

				if(marker_width >= min_lane_width_[index_height] && marker_width <= max_lane_width_[index_height]) {
					LanePeak tmp;

					tmp.neg_edge_u_ = pos_u;
					tmp.pos_edge_u_ = neg_u;
					tmp.edge_v_     = index_height;
					tmp.clustered_  = 0;

					lane_peak_right_.emplace_back(tmp);

					peak_image[row_index + neg_u] = negative_lane_edge_;
				} else if(right_dual_lane_flag == 1 && index_height <= min_distance_merged_dual_lane && marker_width >= min_lane_width_[index_height] * factor_merged_dual_lane_width_ && marker_width <= max_lane_width_[index_height] * factor_merged_dual_lane_width_) {
					LanePeak tmp;

					tmp.neg_edge_u_ = pos_u;
					tmp.pos_edge_u_ = neg_u;
					tmp.edge_v_     = index_height;
					tmp.clustered_  = 0;

					lane_peak_right_.emplace_back(tmp);

					peak_image[row_index + neg_u] = negative_lane_edge_;
				}

				neg_u = -1000;
			} else if(peak_image[index] == negative_edge_) {
				neg_u = index_width;
			}
		}
	}

	return peak_image;
}

void FeatureExtractor::clusterLanePeak(std::vector<int>& edge_image, std::vector<LanePeak>& lane_peak, std::vector<LaneFeature>& lane_feature, std::vector<int>& lane_feature_x, std::vector<int>& lane_feature_y) {
	int image_width   = g_image_quarter_width;
	int num_lane_peak = lane_peak.size();

	float lane_marker_width = 0.0f;

	for(int index_i = 0; index_i < num_lane_peak; ++index_i) {
		if(lane_peak[index_i].clustered_ == 1) {
			continue;
		}

		lane_peak[index_i].clustered_ = 1;

		// Assign the start address of lane feature buffer
		LaneFeature feature;

		feature.point_x_ = &lane_feature_x[num_lane_feature_point_];
		feature.point_y_ = &lane_feature_y[num_lane_feature_point_];

		feature.start_point_x_ = lane_peak[index_i].pos_edge_u_;
		feature.start_point_y_ = lane_peak[index_i].edge_v_;
		feature.end_point_x_   = lane_peak[index_i].pos_edge_u_;
		feature.end_point_y_   = lane_peak[index_i].edge_v_;
		feature.point_x_[0]    = lane_peak[index_i].pos_edge_u_;
		feature.point_y_[0]    = lane_peak[index_i].edge_v_;
		feature.length_line_   = 1;
		feature.roi_           = 0;

		int edge_intensity_sum = edge_image[image_width * lane_peak[index_i].edge_v_ + lane_peak[index_i].pos_edge_u_];

		// Increase the number of feature points
		num_lane_feature_point_++;

		int width_current = std::abs(lane_peak[index_i].pos_edge_u_ - lane_peak[index_i].neg_edge_u_);

		lane_marker_width = lane_width_conversion_factor_[lane_peak[index_i].edge_v_] * width_current;

		int prev_pos_edge_u = lane_peak[index_i].pos_edge_u_;
		int prev_neg_edge_u = lane_peak[index_i].neg_edge_u_;
		int width_prev      = std::abs(prev_pos_edge_u - prev_neg_edge_u);
		int max_width_diff  = static_cast<int>(std::round(width_prev * 0.3f));

		int clustered = 1;

		// Until no point can be clustered
		int index_j = index_i + 1;

		while(clustered == 1) {
			clustered        = 0;
			int min_distance = 0xffff;
			int min_index;

			while(index_j < num_lane_peak) {
				if(lane_peak[index_j].clustered_ == 1) {
					index_j++;

					continue;
				}

				if(std::abs(feature.end_point_y_ - lane_peak[index_j].edge_v_) <= new_clustering_window_height_ && std::abs(feature.end_point_y_ - lane_peak[index_j].edge_v_) >= 1) {
					int distance = std::abs(feature.end_point_x_ - lane_peak[index_j].pos_edge_u_) + std::abs(feature.end_point_y_ - lane_peak[index_j].edge_v_);

					// Test for feature width
					width_current = std::abs(lane_peak[index_j].pos_edge_u_ - lane_peak[index_j].neg_edge_u_);

					if(std::abs(width_current - width_prev) <= max_width_diff && distance < min_distance && distance <= new_clustering_window_width_) {
						min_distance = distance;
						clustered    = 1;
						min_index    = index_j;
					}
				} else if(std::abs(feature.end_point_y_ - lane_peak[index_j].edge_v_) > new_clustering_window_height_) {
					break;
				}

				index_j++;
			}

			if(clustered) {
				if(std::abs(prev_neg_edge_u - lane_peak[min_index].pos_edge_u_) < std::abs(prev_pos_edge_u - lane_peak[min_index].pos_edge_u_)) {
					break;
				}

				width_current = std::abs(lane_peak[min_index].pos_edge_u_ - lane_peak[min_index].neg_edge_u_);
				lane_marker_width += lane_width_conversion_factor_[lane_peak[min_index].edge_v_] * width_current;

				prev_pos_edge_u = lane_peak[min_index].pos_edge_u_;
				prev_neg_edge_u = lane_peak[min_index].neg_edge_u_;
				width_prev      = std::abs(prev_pos_edge_u - prev_neg_edge_u);
				max_width_diff  = static_cast<int>(std::round(width_prev * 0.3f));

				feature.end_point_x_                   = lane_peak[min_index].pos_edge_u_;
				feature.end_point_y_                   = lane_peak[min_index].edge_v_;
				feature.point_x_[feature.length_line_] = lane_peak[min_index].pos_edge_u_;
				feature.point_y_[feature.length_line_] = lane_peak[min_index].edge_v_;
				feature.length_line_++;

				edge_intensity_sum += edge_image[image_width * lane_peak[min_index].edge_v_ + lane_peak[min_index].pos_edge_u_];

				// Increase the number of feature points
				num_lane_feature_point_++;

				lane_peak[min_index].clustered_ = 1;

				index_j = min_index + 1;
			}
		}

		if(feature.length_line_ >= g_min_line_length_close) {
			feature.edge_intensity_ = edge_intensity_sum / feature.length_line_;
			feature.marker_width_   = lane_marker_width / feature.length_line_;

			lane_feature.emplace_back(feature);

		} else {
			num_lane_feature_point_ -= feature.length_line_;
		}
	}
}

void FeatureExtractor::clusterEdgePeak(std::vector<int>& peak_image, std::vector<int>& edge_image, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, std::vector<int>& lane_feature_x, std::vector<int>& lane_feature_y) {
	clusterLanePeak(edge_image, lane_peak_left_, left_lane_feature, lane_feature_x, lane_feature_y);
	clusterLanePeak(edge_image, lane_peak_right_, right_lane_feature, lane_feature_x, lane_feature_y);
}

float FeatureExtractor::computeLaneMarkerWidth(std::vector<LaneFeature>& lane_feature) {
	int   num_features = lane_feature.size();
	int   sum_length   = 0;
	float sum_width    = 0.0f;

	for(int index_i = 0; index_i < num_features; ++index_i) {
		sum_width += lane_feature[index_i].marker_width_ * lane_feature[index_i].length_line_;
		sum_length += lane_feature[index_i].length_line_;
	}

	float marker_width;

	if(sum_length > 0) {
		marker_width = sum_width / sum_length;
	} else {
		marker_width = 0.0f;
	}

	return marker_width;
}

int FeatureExtractor::detectRoadMarking(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int end_line) {
	int num_left_lane_feature  = left_lane_feature.size();
	int num_right_lane_feature = right_lane_feature.size();
	int num_cluster_count      = 0;
	int road_mark_flag         = 0;

	float u;
	float v;

	cam_calib->convertWorld2Image(15.0f, 0.0f, u, v);

	int max_distance = static_cast<int>(v);

	for(int index_i = max_distance; index_i < end_line; ++index_i) {
		int cross_count = 0;

		for(int index_j = 0; index_j < num_left_lane_feature; ++index_j) {
			if(index_i <= left_lane_feature[index_j].start_point_y_ && index_i >= left_lane_feature[index_j].end_point_y_ && left_lane_feature[index_j].roi_ == 0) {
				float x;
				float y;

				cam_calib->convertImage2World(left_lane_feature[index_j].start_point_x_, left_lane_feature[index_j].start_point_y_, x, y);

				float y_left  = left_curve[0] * std::pow(x, 3) + left_curve[1] * std::pow(x, 2) + left_curve[2] * x + left_curve[3];
				float y_right = right_curve[0] * std::pow(x, 3) + right_curve[1] * std::pow(x, 2) + right_curve[2] * x + right_curve[3];

				if(y < y_left && y > y_right) {
					cross_count++;
				}
			}
		}

		for(int index_j = 0; index_j < num_right_lane_feature; ++index_j) {
			if(index_i <= right_lane_feature[index_j].start_point_y_ && index_i >= right_lane_feature[index_j].end_point_y_ && right_lane_feature[index_j].roi_ == 0) {
				float x;
				float y;

				cam_calib->convertImage2World(right_lane_feature[index_j].start_point_x_, right_lane_feature[index_j].start_point_y_, x, y);

				float y_left  = left_curve[0] * std::pow(x, 3) + left_curve[1] * std::pow(x, 2) + left_curve[2] * x + left_curve[3];
				float y_right = right_curve[0] * std::pow(x, 3) + right_curve[1] * std::pow(x, 2) + right_curve[2] * x + right_curve[3];

				if(y < y_left && y > y_right) {
					cross_count++;
				}
			}
		}

		if(cross_count >= 4) {
			num_cluster_count++;
		}
	}

	if(num_cluster_count >= 5) {
		road_mark_flag = 2;
	} else if(num_cluster_count >= 3) {
		road_mark_flag = 1;
	} else {
		road_mark_flag = 0;
	}

	return road_mark_flag;
}
}  // namespace egolane