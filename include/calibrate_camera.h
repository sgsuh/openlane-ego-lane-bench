#pragma once

#include <Eigen/Dense>

#include "common.h"

namespace egolane {
class CameraCalibration {
   public:
	// intrinsic: full-resolution pinhole matrix
	// extrinsic: camera-to-vehicle transform (camera axes: x forward, y left, z up)
	CameraCalibration(const Eigen::Matrix3f& intrinsic, const Eigen::Matrix4f& extrinsic);
	virtual ~CameraCalibration();

	void computeCameraVanishingPoint(float& u, float& v);
	void convertWorld2Image(float x, float y, float& u, float& v);
	void convertImage2World(float u, float v, float& x, float& y);
	void convertLineWorld2Image(float slope_world, float offset_world, float& slope_image, float& offset_image);
	void calibAutoFixBySingleLane(CurveParam& curve_param, int left_lane_quality, int right_lane_quality, float left_view_range_estimation, float right_view_range_estimation, float vehicle_speed, float yaw_rate);

	int autoFixRotation(float vehicle_speed, float yaw_rate, float lane_vanishing_x, float lane_vanishing_y);

   protected:
	void computeProjectionMatrix(Eigen::Matrix3f& r, Eigen::MatrixXf& t);
	void correctProjectionMatrix(float van_x, float van_y);
	void initializeSPC(float van_u, float van_v);
	void estimateVanishingPoint(float um, float vm, float& ue, float& ve);
	void calculateVanishingDataLane(CurveParam& curve_param, int is_available_lane_left, int is_available_lane_right);
	void manageVanishingData();

	int calibAutoFix(float current_auto_fix_u, float current_auto_fix_v, float measure_u, float measure_v, float& estimated_u, float& estimated_v, float vehicle_yaw, float vehicle_speed, int op_mode);
	int isAvailabilityCurrentLane(int lane_quality, float view_range_estimation, std::array<float, 4>& curve, int single_calib_init_flag);

	const int status_running_                   = 1;
	const int status_out_of_range_              = 2;
	const int status_success_                   = 3;
	const int status_timeout_                   = 4;
	const int status_invalid_frame_             = 5;
	const int pitch_convergence_range_          = 5;
	const int yaw_convergence_range_            = 5;
	const int spc_num_calib_frame_              = 100;
	const int auto_fix_num_calib_frame_         = 50;
	const int max_calib_frame_                  = 4500;
	const int operation_mode_spc_               = 1;
	const int operation_mode_autofix_           = 2;
	const int autofix_horizon_threshold_        = 1;
	const int autofix_yaw_threshold_            = 1;
	const int max_horizon_range_                = g_image_quarter_height / 2 + 40;
	const int min_horizon_range_                = g_image_quarter_height / 2 - 30;
	const int max_yaw_range_                    = g_image_quarter_width / 2 + 70;
	const int min_yaw_range_                    = g_image_quarter_width / 2 - 60;
	const int horizon_bound_                    = 1;
	const int yaw_bound_                        = 1;
	const int thres_lane_quality_calib_         = 2;
	const int thres_num_valid_lane_frame_calib_ = 45;
	const int thres_diff_origin_van_u_calib_    = 8;
	const int thres_diff_origin_van_v_calib_    = 8;

	// const float min_vehicle_speed_               = 45.0f;
    const float min_vehicle_speed_               = 4.0f;

	const float max_yaw_rate_range_              = 1.5f;
	const float current_vanishing_point_weight_  = 0.001f;
	const float previous_vanishing_point_weight_ = 1.0f - current_vanishing_point_weight_;
    
	// const float thres_min_veh_spd_kph_ = 40.0f;
	const float thres_min_veh_spd_kph_                 = 4.0f;
	const float thres_max_veh_yaw_rps_                 = 1.0f;
	const float thres_viewrange_calib_                 = 20.0f;
	const float thres_curvature_calib_                 = 0.0002f;
	const float thres_heading_ang_calib_               = 0.035784f;
	const float thres_num_cons_laneloss_               = 0.0f;
	const float thres_var_van_u_calib_                 = 1.0f;
	const float thres_var_van_v_calib_                 = 1.0f;
	const float calib_current_vanishing_point_weight_  = 0.5f;
	const float calib_previous_vanishing_point_weight_ = 1.0f - calib_current_vanishing_point_weight_;

	float focal_length_x_;
	float focal_length_y_;

	float u0_;
	float v0_;

	float k1_;
	float k2_;
	float k3_;

	float p1_;
	float p2_;

	int init_auto_fix_;

	float auto_fix_delta_yaw_;
	float auto_fix_delta_horizon_;

	float vanishing_x0_;
	float vanishing_y0_;

	float auto_fix_yaw_;
	float auto_fix_horizon_;

	float van_estimated_x_;
	float van_estimated_y_;

	float estimated_van_u_;
	float estimated_van_v_;

	float min_horizon_;
	float max_horizon_;

	float min_yaw_;
	float max_yaw_;

	int spc_status_;
	int num_calib_frame_;

	int is_available_lane_left_;
	int is_available_lane_right_;

	int num_both_lane_van_uv_;
	int num_left_van_v_;
	int num_right_van_v_;

	float sum_both_lane_van_u_;
	float sum_both_lane_van_v_;
	float sum_square_both_lane_van_u_;
	float sum_square_both_lane_van_v_;

	float sum_left_van_v_;
	float sum_right_van_v_;

	float sum_square_left_van_v_;
	float sum_square_right_van_v_;

	int single_calib_init_flag_;

	float default_horizon_;
	float default_yaw_;

	Eigen::Matrix3f pm_;
	Eigen::Matrix3f inv_pm_;
	Eigen::Matrix3f new_matrix_;
	Eigen::Matrix3f rotation_matrix_;

	Eigen::MatrixXf translation_matrix_;

	// Consecutive frames without a usable lane (both, left, right)
	int num_cons_lane_loss_both_  = 0;
	int num_cons_lane_loss_left_  = 0;
	int num_cons_lane_loss_right_ = 0;
};
}  // namespace egolane