#include "detect_tar_seam.h"

namespace egolane {
TarSeamDetector::TarSeamDetector() {
	tar_seam_x_.resize(max_tar_seam_length_);
	tar_seam_y_.resize(max_tar_seam_length_);

	tar_seam_area_recognition_count_ = 0;
}

TarSeamDetector::~TarSeamDetector() {
}

int TarSeamDetector::detectTarSeamPattern(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve) {
	int         num_lane_feature                = lane_feature.size();
	const float max_tar_seam_detection_distance = max_tar_seam_detection_distance_;
	const float tar_seam_error_threshold        = tar_seam_error_threshold_;

	int len_detected_tar_seam = 0;

	float sum_error = 0.0f;

	int num_feature_point = 0;

	float sum_x2 = 0.0f;
	float sum_x  = 0.0f;
	float sum1   = 0.0f;
	float sum_xy = 0.0f;
	float sum_y  = 0.0f;

	// Left lane equation
	float cl3 = left_curve[0];
	float cl2 = left_curve[1];
	float cl1 = left_curve[2];
	float cl0 = left_curve[3];

	// Right lane equation
	float cr3 = right_curve[0];
	float cr2 = right_curve[1];
	float cr1 = right_curve[2];
	float cr0 = right_curve[3];

	for(int index_i = 0; index_i < num_lane_feature; ++index_i) {
		if(lane_feature[index_i].length_line_ == 0) {
			continue;
		}

		// If the current feature is not extracted in the close roi, do not test for tar seam
		if(lane_feature[index_i].roi_ != 0) {
			continue;
		}

		float x;
		float y;

		cam_calib->convertImage2World(lane_feature[index_i].start_point_x_, lane_feature[index_i].start_point_y_, x, y);

		float y_left  = cl3 * std::pow(x, 3) + cl2 * std::pow(x, 2) + cl1 * x + cl0;
		float y_right = cr3 * std::pow(x, 3) + cr2 * std::pow(x, 2) + cr1 * x + cr0;

		// If the lane feature is in the tar seam detection roi
		if(x < max_tar_seam_detection_distance && y < y_left && y > y_right) {
			// Collect lane features in roi for straight line fitting y = slope * x + offset in the world coordinate
			int index_j       = 0;
			sum_x2            = 0.0f;
			sum_x             = 0.0f;
			sum1              = 0.0f;
			sum_xy            = 0.0f;
			sum_y             = 0.0f;
			num_feature_point = 0;

			while(index_j < lane_feature[index_i].length_line_) {
				cam_calib->convertImage2World(static_cast<float>(lane_feature[index_i].point_x_[index_j]), static_cast<float>(lane_feature[index_i].point_y_[index_j]), x, y);

				if(x < max_tar_seam_detection_distance && num_feature_point < max_tar_seam_length_) {
					tar_seam_x_[num_feature_point] = x;
					tar_seam_y_[num_feature_point] = y;

					num_feature_point++;

					sum_x2 += x * x;
					sum_x += x;
					sum1 += 1.0f;
					sum_xy += x * y;
					sum_y += y;
				} else {
					break;
				}

				index_j++;
			}

			num_feature_point = std::min(num_feature_point, max_tar_seam_length_);

			if(num_feature_point >= min_tar_seam_length_) {
				// Line fitting: y = slope * x + offset
				float det    = (sum_x2 * sum1) - (sum_x * sum_x);
				float slope  = ((sum1 * sum_xy) - (sum_x * sum_y)) / det;
				float offset = (-(sum_x * sum_xy) + (sum_x2 * sum_y)) / det;

				// Compute error
				sum_error = 0.0f;

				for(index_j = 0; index_j < num_feature_point; ++index_j) {
					float error = slope * tar_seam_x_[index_j] + offset - tar_seam_y_[index_j];
					sum_error += std::abs(error);
				}

				float mean_error = sum_error / num_feature_point;

				// If the lane feature is recognized as a tar seam
				if(mean_error > tar_seam_error_threshold) {
					len_detected_tar_seam += lane_feature[index_i].length_line_;
				}
			}
		}
	}

	return len_detected_tar_seam;
}

int TarSeamDetector::recognizeTarSeamArea(int removed_tar_seam_length, int road_marking_flag, int left_quality, int right_quality) {
	// Not to classify road marking as tar seam, road marking flag has to be 0
	if(removed_tar_seam_length >= min_removed_tar_seam_length_ && left_quality >= min_lane_quality_for_tar_seam_area_recognition_ && right_quality >= min_lane_quality_for_tar_seam_area_recognition_ && road_marking_flag == 0) {
		tar_seam_area_recognition_count_ += std::min(max_tar_seam_area_increament_, removed_tar_seam_length);
	} else {
		tar_seam_area_recognition_count_--;
	}

	tar_seam_area_recognition_count_ = std::max(tar_seam_area_recognition_count_, 0);
	tar_seam_area_recognition_count_ = std::min(tar_seam_area_recognition_count_, max_tar_seam_area_count_);

	return tar_seam_area_recognition_count_ > 0;
}
}  // namespace egolane