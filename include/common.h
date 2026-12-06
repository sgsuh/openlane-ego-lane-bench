#pragma once

#include <array>
#include <vector>

// #define DEBUG_DRAW

constexpr int g_max_lane_feature_miss_count = 10;

// OpenLane front camera resolution
constexpr int g_image_width          = 1920;
constexpr int g_image_height         = 1280;
constexpr int g_image_half_width     = g_image_width / 2;
constexpr int g_image_half_height    = g_image_height / 2;
constexpr int g_image_quarter_width  = g_image_half_width / 2;
constexpr int g_image_quarter_height = g_image_half_height / 2;

constexpr int g_max_lane_feature = 50;

// constexpr int g_size_feature_buffer = g_image_quarter_height * 20;
constexpr int g_size_feature_buffer   = g_image_quarter_height * 2000;
constexpr int g_min_line_length_close = 1;

// constexpr int g_max_lane_candidate_point = 200;
constexpr int g_max_lane_candidate_point     = 2000;
constexpr int g_max_feature_to_track         = 20;
constexpr int g_num_frame_to_track_lane_type = 20;
constexpr int g_lane_type_none               = 0;
constexpr int g_lane_type_solid              = 1;
constexpr int g_lane_type_dotted             = 2;

// US road lane width (OpenLane is recorded in the US)
constexpr float g_default_lane_width = 3.7f;
constexpr float g_max_lane_width     = 5.0f;
constexpr float g_min_lane_width     = 2.5f;

// constexpr float g_vehicle_dynamics_sample_time_step = (1.0f / 15.0f);
constexpr float g_vehicle_dynamics_sample_time_step = (1.0f / 10.0f);

// constexpr float g_min_curve_radius = 50.0f;
constexpr float g_min_curve_radius              = 25.0f;

constexpr float g_max_lane_curvature            = 1.0f / (2.0f * g_min_curve_radius);
constexpr float g_max_distance_feature_tracking = 9.0f;
constexpr float g_min_distance_feature_tracking = -15.0f;
// constexpr float g_max_distance_feature_tracking = 20.0f;
// constexpr float g_min_distance_feature_tracking = -10.0f;

namespace egolane {

struct CurveParam {
	std::array<float, 4> left_curve_;
	std::array<float, 4> right_curve_;

	std::vector<float> left_tracked_feature_x_;
	std::vector<float> left_tracked_feature_y_;

	int num_left_tracked_feature_;
	int left_track_valid_;

	std::vector<float> right_tracked_feature_x_;
	std::vector<float> right_tracked_feature_y_;

	int num_right_tracked_feature_;
	int right_track_valid_;
};

struct LanePeak {
	int neg_edge_u_;
	int pos_edge_u_;
	int edge_v_;
	int clustered_;
};

struct LaneFeature {
	int start_point_x_;
	int start_point_y_;
	int end_point_x_;
	int end_point_y_;
	int length_line_;

	int* point_x_;
	int* point_y_;

	int   roi_;
	int   color_;
	float marker_width_;
	int   edge_intensity_;
};
}  // namespace egolane