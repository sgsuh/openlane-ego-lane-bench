#pragma once

#include <memory>
#include <vector>

#include "calibrate_camera.h"
#include "common.h"

namespace egolane {
class FeatureExtractor {
   public:
	FeatureExtractor();
	virtual ~FeatureExtractor();

	void computeMarkerWidthLookupTable(std::shared_ptr<CameraCalibration>& cam_calib, int start_line);
	void clusterEdgePeak(std::vector<int>& peak_image, std::vector<int>& edge_image, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, std::vector<int>& lane_feature_x, std::vector<int>& lane_feature_y);

	std::vector<int> detectPosNegEdge(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<unsigned char>& input_image, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int start_line, int end_line);
	std::vector<int> findEdgePeak(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<unsigned char>& input_image, std::vector<int>& edge_image, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int left_dual_lane_flag, int right_dual_lane_flag, int start_line, int end_line);

	int detectRoadMarking(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int end_line);

	float computeLaneMarkerWidth(std::vector<LaneFeature>& lane_feature);

	const int positive_edge_      = 50;
	const int negative_edge_      = -50;
	const int positive_lane_edge_ = 100;
	const int negative_lane_edge_ = -100;

   protected:
	void clusterLanePeak(std::vector<int>& edge_image, std::vector<LanePeak>& lane_peak, std::vector<LaneFeature>& lane_feature, std::vector<int>& lane_feature_x, std::vector<int>& lane_feature_y);

	const int num_edge_detection_sub_region_ = 4;
	// const int min_edge_intensity_ = 50;
	// const int min_edge_intensity_   = 150;
	const int min_edge_intensity_   = 75;
	const int edge_type_none_       = 0;
	const int edge_type_positive_   = 10;
	const int edge_type_negative_   = -10;
	const int num_lane_peak_        = 800;
	const int cluster_search_width_ = 5;
	// const int cluster_search_width_ = 7;
	const int new_clustering_window_width_ = 5;
	// const int new_clustering_window_width_ = 7;
	const int new_clustering_window_height_ = 1;

	const float min_lane_marking_width_ = 0.05f;
	const float max_lane_marking_width_ = 0.5f;

	// const float min_lane_marking_width_ = 0.1f;
	// const float max_lane_marking_width_ = 0.3f;

	const float edge_intensity_far_distance_ = 20.0f;
	// const float edge_intensity_far_distance_ = 30.0f;
	const float min_distance_merged_dual_lane_ = 15.0f;
	const float factor_merged_dual_lane_width_ = 1.5f;

	const std::array<int, 9>  gx_  = {1, 0, -1, 2, 0, -2, 1, 0, -1};
	const std::array<int, 9>  gy_  = {1, 2, 1, 0, 0, 0, -1, -2, -1};
	const std::array<int, 15> gx5_ = {1, 2, 0, -2, -1, 2, 4, 0, -4, -2, 1, 2, 0, -2, -1};
	const std::array<int, 15> gy5_ = {1, 2, 3, 2, 1, 0, 0, 0, 0, 0, -1, -2, -3, -2, -1};
	const std::array<int, 21> gx7_ = {1, 2, 3, 0, -3, -2, -1, 2, 4, 6, 0, -6, -4, -2, 1, 2, 3, 0, -3, -2, -1};
	const std::array<int, 21> gy7_ = {1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, -1, -2, -3, -4, -3, -2, -1};

	int num_lane_feature_point_;
	int num_lane_peak_left_;
	int num_lane_peak_right_;

	std::vector<int> min_lane_width_;
	std::vector<int> max_lane_width_;

	std::vector<float> lane_width_conversion_factor_;
	std::vector<float> distance_;
	std::vector<float> left_;
	std::vector<float> right_;
	std::vector<float> left_u_;
	std::vector<float> left_v_;
	std::vector<float> right_u_;
	std::vector<float> right_v_;

	std::vector<int> distance_int_;
	std::vector<int> center_;

	std::vector<float> theta_left_;
	std::vector<float> theta_right_;

	std::vector<LanePeak> lane_peak_left_;
	std::vector<LanePeak> lane_peak_right_;

	std::array<float, 9> g_left_far3_;
	std::array<float, 9> g_right_far3_;

	std::array<float, 9> g_left3_;
	std::array<float, 9> g_right3_;

	std::array<float, 15> g_left5_;
	std::array<float, 15> g_right5_;

	std::array<float, 21> g_left7_;
	std::array<float, 21> g_right7_;
};
}  // namespace egolane