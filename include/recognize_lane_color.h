#pragma once

#include <vector>

#include "common.h"

namespace egolane {
class LaneColorRecognizer {
   public:
	LaneColorRecognizer();
	virtual ~LaneColorRecognizer();

	void recognizeLaneMarkerColors(std::vector<unsigned char>& yuv_image_qvga, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature);
	void filterLaneFeatureByLaneColor(std::vector<LaneFeature>& lane_feature, int lane_color);

	int recognizeLaneColor(std::vector<LaneFeature>& lane_feature, int position, int quality);

   protected:
	void convertYUV2MeanRGB(std::vector<unsigned char>& image_yuv, int x, int y, int image_width, int& r, int& g, int& b);

	int classifyFeatureColor(std::vector<unsigned char>& yuv_image_qvga, LaneFeature& lane_feature, int position);

	const int color_recognition_max_pixel_length_ = 20;
	const int feature_color_unknown_              = -1;
	const int feature_color_white_                = 0;
	const int feature_color_yellow_               = 1;
	const int feature_color_blue_                 = 2;

	const float yellow_threshold_ = -0.1313f;
	const float blue_threshold_   = -0.3467f;

	const std::vector<float> yellow_weight_ = {0.0349f, 0.0239f, -0.1231f};
	const std::vector<float> blue_weight_   = {-0.1220f, -0.0398f, 0.0562f};

	int left_lane_color_count_white_;
	int left_lane_color_count_yellow_;
	int left_lane_color_count_blue_;

	int right_lane_color_count_white_;
	int right_lane_color_count_yellow_;
	int right_lane_color_count_blue_;
};
}  // namespace egolane