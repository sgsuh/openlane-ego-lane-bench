#pragma once

#include <array>
#include <memory>
#include <vector>

#include "calibrate_camera.h"
#include "common.h"

namespace egolane {
class TarSeamDetector {
   public:
	TarSeamDetector();
	virtual ~TarSeamDetector();

	int detectTarSeamPattern(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve);
	int recognizeTarSeamArea(int removed_tar_seam_length, int road_marking_flag, int left_quality, int right_quality);

   protected:
	const int max_tar_seam_length_                            = 30;
	const int min_tar_seam_length_                            = 5;
	const int min_removed_tar_seam_length_                    = 20;
	const int min_lane_quality_for_tar_seam_area_recognition_ = 2;
	const int max_tar_seam_area_increament_                   = 10;
	const int max_tar_seam_area_count_                        = 25;

	const float max_tar_seam_detection_distance_ = 15.0f;
	const float tar_seam_error_threshold_        = 0.02f;

	int tar_seam_area_recognition_count_;

	std::vector<float> tar_seam_x_;
	std::vector<float> tar_seam_y_;
};
}  // namespace egolane