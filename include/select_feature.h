#pragma once

#include <array>
#include <memory>
#include <vector>

#include "calibrate_camera.h"
#include "common.h"

namespace egolane {
class FeatureSelection {
   public:
	FeatureSelection();
	virtual ~FeatureSelection();

	void makeInitialLaneROI(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve);
	void initLaneFeatureHistogram();
	void initLaneTrackROI(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int position);
	void detectLaneMarkingCandidates(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature_in, std::vector<LaneFeature>& left_lane_feature_out1, std::vector<LaneFeature>& right_lane_feature_in, std::vector<LaneFeature>& right_lane_feature_out1, int& left_lane_marking_flag, int& right_lane_marking_flag, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int road_marking_flag);

	std::array<float, 2> determineLaneTrackROIWidth(std::shared_ptr<CameraCalibration>& cam_calib, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int left_quality, int right_quality, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, int tar_seam_area_flag, int road_marking_flag);

	int computeLaneFeatureHistogram(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature, std::vector<LaneFeature>& right_lane_feature, float vehicle_speed);
	int findInnerLaneCandidates(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature_in, std::vector<LaneFeature>& left_feature_inner, std::vector<LaneFeature>& right_lane_feature_in, std::vector<LaneFeature>& right_feature_inner, std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, float vehicle_speed, float yaw_rate, int road_marking_flag);
	int correctTrackROI(std::array<float, 4>& left_curve, std::array<float, 4>& right_curve, int left_lane_quality, int right_lane_quality);
	int selectLaneFeatureInROI(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& curve_param, std::vector<LaneFeature>& detected_lane_feature, int position, float lane_track_roi_width, int lane_quality, int tar_seam_area_flag);

	float left_delta_offset_;
	float right_delta_offset_;

	float max_detection_range_left_;
	float max_detection_range_right_;

   protected:
	void computeLaneVanishingPoint(LaneFeature& left_feature, LaneFeature& right_feature, int& point_x, int& point_y);

	int findLeftInnerLaneFeatures(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& left_lane_feature_in, std::array<float, 4>& left_curve, std::vector<LaneFeature>& left_feature_inner);
	int findRightInnerLaneFeatures(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& right_lane_feature_in_, std::array<float, 4>& right_curve, std::vector<LaneFeature>& right_feature_inner);
	int testForMultipleLane(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& inner_lane_feature, std::vector<LaneFeature>& outer_lane_feature);

	float computeMultiLaneWeight(float error);
	float computeSigmaLane(float x);
	float computeMaximumDetectionRange(std::shared_ptr<CameraCalibration>& cam_calib, std::vector<LaneFeature>& lane_feature, std::array<float, 4>& curve_param);

	const int num_histogram_frame_               = 1;  // moving frames before lanes are searched (originally 10)
	const int histogram_width_                   = 700;
	const int histogram_unit_                    = 10;
	const int histogram_roi_selection_threshold_ = 15;
	const int num_histogram_bin_                 = histogram_width_ / histogram_unit_;
	const int max_histogram_increment_           = 20;
	// const int max_inner_lane_feature_ = 30;
	const int max_inner_lane_feature_                            = 300;
	const int max_feature_length_for_vanishing_point_            = 50;
	const int max_dual_lane_count_                               = 8;
	const int min_dual_lane_count_                               = 3;
	const int inner_lane_selection_subsample_begin_              = 0;
	const int inner_lane_selection_subsample_step_               = 20;
	const int multi_lane_decision_boundary_correction_iteration_ = 3;
	const int multi_lane_max_type_hysteresis_                    = 5;
	const int multiple_lane_test_min_length_                     = 12;
	const int multiple_lane_test_min_overlap_                    = 5;
	const int min_inner_lane_feature_point_                      = 10;
	const int min_histogram_peaks_                               = 3;
	const int roi_correction_track_count_                        = 3;
	// The histogram holds feature starts closer than feature_histogram_roi_: compare its peaks with the curve here, not at 0 m
	const float roi_correction_reference_distance_ = 7.0f;
	const int detection_range_analysis_num_feature1_             = 11;
	const int detection_range_analysis_num_feature2_             = 13;
	const int detection_range_analysis_num_feature3_             = 15;

	// const int detection_range_analysis_num_feature1_ = 6;
	// const int detection_range_analysis_num_feature2_ = 7;
	// const int detection_range_analysis_num_feature3_ = 8;

	// const float feature_selection_roi_width_normal_ = 0.5f;
    const float feature_selection_roi_width_normal_ = 0.3f;
	

	// const float feature_selection_roi_width_narrow_ = 0.15f;
    const float feature_selection_roi_width_narrow_ = 0.1f;
	
	const float feature_histogram_roi_ = 10.0f;
	// const float feature_histogram_roi_ = 20.0f;
	const float feature_selection_log_probability_invalid_     = -100.0f;
	const float feature_selection_min_log_probability_         = -0.431f;
	const float feature_detection_roi_width_narrow_            = 0.3f;
	const float feature_detection_roi_width_normal_            = 0.5f;
	const float max_distance_for_inner_lane_feature_selection_ = 20.0f;
	// const float max_distance_for_inner_lane_feature_selection_ = 30.0f;

	const float max_multi_lane_feature_range_ = 0.7f;
	const float max_distance_lane_detection_  = 15.0f;
	// const float max_distance_lane_detection_ = 30.0f;

	const float multi_lane_decision_boundary_correction_          = 0.05f;
	const float multi_lane_decision_boundary_correction_dec_rate_ = 0.5f;
	const float multi_lane_longer_feature_factor_                 = 0.2f;
	// Both lines of a double marking must start closer than this distance. 10 m leaves only about
	// 3 m of visible ground for the Waymo front camera (ground visible from about 7 m), which made
	// the double marking decision toggle.
	const float multiple_lane_test_distance_                      = 20.0f;
    
	const float multiple_lane_test_min_lat_diff_ = 0.1f;
	const float multiple_lane_test_max_lat_diff_ = 0.5f;
	const float outer_lane_feature_margin_       = 0.03f;
	const float dual_lane_feature_length_bound_  = 100.0f;
	const float dual_lane_min_lateral_error_     = 0.05f;
	const float min_inner_lane_feature_length_   = 2.0f;
	const float min_outer_lane_feature_length_   = 2.0f;
	const float min_distance_lane_selection_     = 40.0f;
	// const float min_distance_lane_selection_ = 60.0f;

	const float detection_range_max_                = 150.0f;
	const float detection_range_analysis_roi_width_ = 1.5f;
    // const float detection_range_analysis_roi_width_ = 0.1f;

	const float detection_range_analysis_distance1_ = 40.0f;
	const float detection_range_analysis_distance2_ = 30.0f;
	const float detection_range_analysis_distance3_ = 20.0f;
	const float detection_range_analysis_distance4_ = 10.0f;

	// const float detection_range_analysis_distance1_ = 60.0f;
	// const float detection_range_analysis_distance2_ = 40.0f;
	// const float detection_range_analysis_distance3_ = 20.0f;
	// const float detection_range_analysis_distance4_ = 10.0f;

	const float detection_range1_ = 35.0f;
	const float detection_range2_ = 20.0f;
	const float detection_range3_ = 15.0f;

	// const float detection_range1_ = 50.0f;
	// const float detection_range2_ = 40.0f;
	// const float detection_range3_ = 30.0f;

	const float weight_lateral_      = 100.0f;
	const float weight_longitudinal_ = 1.5f;
	const float weight_length_       = -0.02f;
	const float weight_slope_        = 200.0f;

	int histogram_accumulation_count_;
	int histogram_available_;

	int left_correction_count_;
	int right_correction_count_;

	int left_multiple_lane_type_count1_;
	int left_multiple_lane_type_count2_;
	int left_multiple_lane_type_count3_;

	int right_multiple_lane_type_count1_;
	int right_multiple_lane_type_count2_;
	int right_multiple_lane_type_count3_;

	int left_dual_lane_count_;
	int right_dual_lane_count_;

	int left_dual_lane_decision_;
	int right_dual_lane_decision_;

	int left_correction_index_;
	int right_correction_index_;

	float left_corrected_offset_prev_;
	float right_corrected_offset_prev_;

	int stable_lane_detection_count_;

	std::vector<int> lane_feature_histogram_;
	std::vector<int> sum_lane_feature_histogram_;
	std::vector<int> feature_histogram_acc_;
	std::vector<int> current_feature_histogram_;
	std::vector<int> inner_feature_index_;
	std::vector<int> outer_feature_index_;

	std::vector<float> lane_log_probability_;

	std::vector<LaneFeature> left_feature_outer_;
	std::vector<LaneFeature> right_feature_outer_;
};
}  // namespace egolane