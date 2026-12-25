#pragma once

#include <memory>

#include <opencv2/opencv.hpp>

#include "calibrate_camera.h"
#include "common.h"
#include "decide_lane_reliability.h"
#include "detect_tar_seam.h"
#include "extract_feature.h"
#include "fit_lane_curve.h"
#include "output_gate.h"
#include "predict_undetected_lane.h"
#include "promote_model.h"
#include "preprocess_image.h"
#include "recognize_lane_color.h"
#include "recognize_lane_type.h"
#include "select_feature.h"
#include "track_lane_curve.h"
#include "vehicle_model.h"

namespace egolane {
// Ego lane output in the world coordinate (origin on the ground below the camera, x forward, y left)
// Curve: y = c[0] * x^3 + c[1] * x^2 + c[2] * x + c[3]
struct LaneResult {
	std::array<float, 4> left_curve_;
	std::array<float, 4> right_curve_;

	float left_view_range_;
	float right_view_range_;

	int left_quality_;
	int right_quality_;

	int left_type_;
	int right_type_;

	int left_color_;
	int right_color_;

	int left_dual_;
	int right_dual_;

	float left_marker_width_;
	float right_marker_width_;
};

// Image around an output lane: bands beside the lane on the ground, 8-20 m ahead (input of the output gate)
struct LaneBands {
	int   num_samples;             // pixels sampled in each band (0: not measured)
	float inner;                   // median intensity of the band toward the vehicle
	float outer;                   // median intensity of the band away from the vehicle
	float inner_std;               // standard deviation of the intensity in the inner band
	float outer_std;
	float inner_saturation;        // median HSV saturation (0-255) in the inner band
	float outer_saturation;
};

// Internal state behind the lane quality decision of one side, for analysis only
struct LaneQualityDebug {
	int   valid_flag;              // curve fitting valid flag (stale when the speed gate is closed)
	int   invalid_reason;          // LaneCurveFitting::invalid_reason_
	int   solid_no_feature;        // quality forced to 0: solid type and no selected feature
	int   num_lane_feature;        // clustered edge features
	int   num_inner_feature;       // inner lane candidates
	int   num_detected_feature;    // features selected in the roi
	int   num_inlier_points;       // curve fitting inliers
	float inlier_ratio;
	float view_range;              // fitted view range before it is cleared for quality 0
	std::array<float, 4> prediction_error;
	float raw_score;               // score of this frame before smoothing
	float score;                   // smoothed score compared with the quality thresholds
	std::array<float, 4> track_curve;  // tracked curve (inner edge) after the kalman update
	float track_roi_width;         // half width of the tracking roi [m]
	int   roi_corrected;           // tracking roi corrected from the feature histogram in this frame
	LaneBands band;            // image beside the output curve
	float wrong_probability;       // output gate: probability that the lane reported before the gate is wrong (0 if not reported)
	float line_fallback;           // mean abs residual of the line that replaced an over-curved fit, -1 if none
	std::array<float, 4> gate_curve;  // output curve the gate and the bands use (the reported curve before an S shape is replaced)
	int   held;                    // 1: stopped, and the output of the last moving frame is reported (holdStoppedLanes)
	float promote_probability;     // held-back lane model: probability that the lane is correct (-1 if not a candidate)
	int   promoted;                // 1: held-back lane reported with its tracked curve (promoteHeldBackLanes)
	LaneTypeStats type_stats;      // single-frame lane type decision (LaneTypeRecognizer::stats_)
};

struct LaneDebug {
	int speed_gate;                // vehicle speed above the minimum (curve fitting runs)
	int start_lane_detection;      // feature histogram warm-up finished
	int detection_state;           // lane detection state at the end of the frame
	int detection_mode;            // lane pair detection (not tracking) ran in this frame
	int redetected;                // bit 0 left, bit 1 right: lost side found next to the opposite lane
	int moved_inward;              // bit 0 left, bit 1 right: track moved to a parallel line inside a too wide lane
	std::array<float, 4> detection_roi[2];  // initial curves searched in detection mode (left, right)
	// Inner lane candidates in detection mode: start x, start y, end x, end y [m], length [pixels]
	std::vector<std::array<float, 5>> candidates[2];
	int lane_change_flag;
	int tar_seam_area_flag;
	int parallel_flag;             // common curve model used
	LaneQualityDebug left;
	LaneQualityDebug right;
};

// Channels averaged into the intensity image used for edge detection
enum class IntensityChannels {
	kBlueGreen,  // (B + G) / 2
	kRedGreen,   // (R + G) / 2, keeps yellow markings bright
};

// Position of the output curve across a lane marking
enum class LaneReference {
	kInnerEdge,       // Inner edge of the marking (the tracked edge)
	kMarkingCenter,   // Center of the marking, or of both lines for a double marking
};

class LaneDetector {
   public:
	LaneDetector(const Eigen::Matrix3f& intrinsic, const Eigen::Matrix4f& extrinsic);
	virtual ~LaneDetector();

	// vehicle_speed: km/h, yaw_rate: deg/s
	void run(cv::Mat& color_image, float vehicle_speed, float yaw_rate);

	LaneResult getResult() const { return result_; }

	const LaneDebug& getDebug() const { return debug_; }

	void setVisualization(bool enable) { visualization_ = enable; }

	void setIntensityChannels(IntensityChannels channels) { intensity_channels_ = channels; }

	void setLaneReference(LaneReference reference) { lane_reference_ = reference; }

	// Report lanes the output gate finds likely wrong with quality 1 (default on)
	void setOutputGate(bool enable) { output_gate_ = enable; }

	// Report held-back lanes the held-back lane model finds likely correct (default on). Only the output changes,
	// so a run with it off gives the training rows of both models
	void setPromotion(bool enable) { promote_ = enable; }

	// Replace curve fits beyond the curvature limit by a line when its mean absolute residual is below this [m] (0: off, default 0.1)
	void setLineFallback(float max_residual);

	// Seed of the RANSAC sampler (default 0)
	void setRandomSeed(unsigned int seed);

	const cv::Mat& getDebugImage() const { return debug_image_; }

   protected:
	void setLaneDetectionROI();
	void setFarROI();

	void checkLDValidity();

	float computeOutputOffset(int dual_lane_flag) const;

	// Sample the intensity image beside an output curve (position: 0 left, 1 right)
	LaneResult buildResult() const;
	void       holdStoppedLanes();
	void       promoteHeldBackLanes();
	LaneBands measureLaneBands(const std::array<float, 4>& curve, float view_range, int position) const;

	// Output view range of a reported lane from the smoothed and this frame's view range, and the frames since quality 0
	float computeOutputViewRange(float smoothed, float measured, int age) const;

	// Probability that each lane reported in this frame is wrong (OutputGateModel); updates the reported age
	void updateOutputGate();

	// Search the lost side next to the reliable opposite lane, one lane width away (position: 0 left, 1 right)
	void redetectLostLane(int position);

	// In a too wide lane, move the track of a side to a parallel line found inside it (position: 0 left, 1 right)
	void moveToInnerLine(int position);

	int   inner_line_count_[2]  = {0, 0};
	float inner_line_offset_[2] = {0.0f, 0.0f};

	// Whether a lane whose tracking just started looks like an ego lane boundary (position: 0 left, 1 right)
	bool isPlausibleNewLane(int position) const;

	float computeClosestVisibleDistance();
	void drawLaneSelection(cv::Mat& image, int image_width, int image_height);

	void drawCurveFitting(cv::Mat& img_world);
	void drawLaneDetection(cv::Mat& image, int image_width, int image_height);

	const int far_roi_width_               = 160;
	const int far_roi_preprocess_radius_   = 20;  // 80
	const int far_roi_height_              = 40;
	const int min_valid_vanishing_point_v_ = g_image_quarter_height / 2 - 50;
	const int max_valid_vanishing_point_v_ = g_image_quarter_height / 2 + 50;

	const float roi_fartest_distance_world = 40.0f;
	// const float roi_fartest_distance_world = 60.0f;
	const float roi_closest_distance_world = 0.5f;
    // const float roi_closest_distance_world = 0.1f;
	const float lane_change_offset_        = 0.5f;
	const float min_speed_lane_detection_  = 3.0f;

	// A newly tracked lane is reported without waiting for the quality score to build up only if
	// it is not under the vehicle, is seen far enough, has enough inliers and leaves a valid lane width
	const float new_lane_test_distance_     = 12.0f;
	const float min_new_lane_offset_        = 0.8f;
	const float min_new_lane_view_range_    = 12.0f;
	const int   min_new_lane_inlier_points_ = 60;

	// Minimum output view range of a lane reported with quality 2 or more [m]. Shorter lanes are reported
	// with quality 1: the benchmark scores lanes from 10 m and needs 5 samples at 1 m spacing, so a lane
	// ending before 14 m cannot match, and on the full validation split 45% of them have no ground truth.
	const float min_reliable_view_range_ = 14.0f;

	// Up to this many frames after quality 0, a lane whose smoothed view range is still below min_reliable_view_range_
	// is output with the view range measured in this frame when that one reaches it
	const int max_new_lane_age_for_measured_view_range_ = 5;

	// Inner line check: lane width at 12 m above which each side looks for a parallel line inside it, the search
	// window (center offset and half width) inside the tracked curve, the minimum length of the found features,
	// the frames it has to persist at a stable offset, and the tracking roi half width at the new position [m]
	const float max_lane_width_without_inner_check_ = 3.8f;
	const float inner_line_search_offset_           = 0.8f;
	const float inner_line_search_width_            = 0.45f;
	const float min_inner_line_length_              = 5.0f;
	const int   min_inner_line_frames_              = 3;
	const float max_inner_line_offset_change_       = 0.2f;
	const float inner_line_track_width_             = 0.3f;
	const float min_inward_correction_              = 0.3f;  // roi correction toward the vehicle that drops the tracked points

	// Image bands beside an output curve (measureLaneBands): longitudinal range and step, lateral offsets [m]
	const float                band_min_distance_ = 8.0f;
	const float                band_max_distance_ = 20.0f;
	const float                band_step_         = 0.5f;
	const std::array<float, 3> band_offsets_      = {0.25f, 0.4f, 0.6f};

	bool output_gate_ = true;
	bool promote_     = true;

	// Consecutive frames each side (0 left, 1 right) has been reported before the gate, and the gate probability
	int   reported_age_[2]      = {0, 0};
	int   lane_age_[2]          = {0, 0};  // consecutive frames with lane quality above 0 (0 left, 1 right)
	float wrong_probability_[2] = {0.0f, 0.0f};
	LaneBands lane_bands_[2]    = {};

	// Output of this frame, and of the last frame with the speed gate open. While stopped, a side reported in that
	// frame with a gate probability below max_hold_wrong_probability_ is reported unchanged (holdStoppedLanes)
	LaneResult  result_{};
	LaneResult  moving_result_{};
	bool        hold_[2]                    = {false, false};
	const float max_hold_wrong_probability_ = 0.5f;

	// A lane with a valid fit held back only by the score lag, the kalman init frame or the smoothed view range is
	// reported with its tracked curve when the held-back lane model finds it likely correct (promoteHeldBackLanes)
	int         held_back_frames_[2]       = {0, 0};
	int         frames_since_reported_[2]  = {99, 99};
	const float promote_score_threshold_   = 25.0f;  // LaneReliabilityDecision quality 2 score (raw or smoothed)
	const float max_promoted_view_range_   = 20.0f;  // a new track is less accurate far ahead [m]

	// Half width of the search window for a lost side, one lane width from the reliable opposite lane [m]
	const float lost_lane_search_width_ = 1.0f;
	const float time_step_                 = g_vehicle_dynamics_sample_time_step;
	const float scale_factor_              = 2.0f;
	const float dual_lane_draw_width_      = 0.2f;

	// Nominal marking width used to shift the output curve to the marking center [m]
	// The measured width on the quarter resized image overestimates thin markings
	const float nominal_marker_width_ = 0.10f;
	const float lane_width_weight1_        = 0.05f;
	const float lane_width_weight2_        = 0.95f;

	// Bird's eye view drawing size
	const int top_view_width_  = g_image_height / 2;
	const int top_view_height_ = g_image_height;

	std::shared_ptr<CameraCalibration>        camera_calibration_;
	std::shared_ptr<FeatureSelection>         feature_selection_;
	std::shared_ptr<LaneCurveTrack>           lane_curve_track_;
	std::shared_ptr<ImagePreprocessor>        image_preprocessor_;
	std::shared_ptr<FeatureExtractor>         feature_extractor_;
	std::shared_ptr<LaneColorRecognizer>      lane_color_recognizer_;
	std::shared_ptr<VehicleModel>             vehicle_model_;
	std::shared_ptr<LaneCurveFitting>         lane_curve_fitting_;
	std::shared_ptr<LaneTypeRecognizer>       lane_type_recognizer_;
	std::shared_ptr<LaneReliabilityDecision>  lane_reliability_decision_;
	std::shared_ptr<UndetectedLanePrediction> undetected_lane_prediction_;
	std::shared_ptr<TarSeamDetector>          tar_seam_detector_;

	CurveParam curve_param_;

	LaneDebug debug_{};

	// Set first frame flag
	int first_frame_flag_;

	int lane_detection_state_;
	int start_lane_detection_;
	int init_lane_roi_;
	int lane_change_flag_;

	// Flags that indicates lane curves are initialized
	int left_track_init_flag_;
	int right_track_init_flag_;

	int no_lane_feature_count_;

	float lane_width_;
	float lane_width_filter_out_;

	int vanishing_x_;
	int vanishing_y_;

	float left_lane_marker_width_;
	float right_lane_marker_width_;

	int left_dual_lane_flag_;
	int right_dual_lane_flag_;

	int left_dual_lane_flag_prev_;
	int right_dual_lane_flag_prev_;

	int num_left_inlier_points_;
	int num_right_inlier_points_;

	float vehicle_speed_;
	float yaw_rate_;

	int start_line_;
	int end_line_;

	int far_roi_center_;
	int far_roi_top_;

	int left_lane_quality_;
	int right_lane_quality_;

	int num_left_lane_feature_;
	int num_right_lane_feature_;

	float left_lane_track_roi_width_;
	float right_lane_track_roi_width_;

	int dual_lane_flag_;

	int num_left_inner_lane_feature_;
	int num_right_inner_lane_feature_;

	int num_left_detected_feature_;
	int num_right_detected_feature_;

	int left_roi_width_;
	int right_roi_width_;

	int left_lane_mark_flg_;
	int right_lane_mark_flg_;

	int left_lane_color_;
	int right_lane_color_;

	float left_view_range_;
	float right_view_range_;

	float left_inlier_ratio_;
	float right_inlier_ratio_;

	float vehicle_dx_;
	float vehicle_dy_;
	float vehicle_yaw_;

	int valid_flag_;

	int left_curve_valid_flag_;
	int right_curve_valid_flag_;

	int left_lane_type_;
	int right_lane_type_;

	float left_view_range_estimation_;
	float right_view_range_estimation_;

	int initial_lane_detection_;

	float left_line_slope_;
	float left_line_offset_;

	float right_line_slope_;
	float right_line_offset_;

	float lane_van_v_;
	float lane_van_u_;

	int lane_van_point_valid_;

	int lane_prediction_flag_;

	float left_view_range_out_;
	float right_view_range_out_;

	int road_marking_flag_;
	int tar_seam_area_flag_;

	std::vector<unsigned char> yuv_image_quarter_;
	std::vector<unsigned char> yuv_image_half_;
	std::vector<unsigned char> em_image_;

	std::vector<int> edge_image_;
	std::vector<int> peak_image_;

	std::vector<int> lane_feature_x_;
	std::vector<int> lane_feature_y_;

	std::vector<LaneFeature> left_lane_feature_;
	std::vector<LaneFeature> right_lane_feature_;

	std::vector<LaneFeature> left_inner_lane_feature_;
	std::vector<LaneFeature> right_inner_lane_feature_;

	std::vector<LaneFeature> left_detected_lane_feature_;
	std::vector<LaneFeature> right_detected_lane_feature_;

	std::array<float, 4> left_curve_track_;
	std::array<float, 4> right_curve_track_;

	std::array<float, 4> left_prediction_error_{};
	std::array<float, 4> right_prediction_error_{};

	std::array<float, 4> left_lane_out_;
	std::array<float, 4> right_lane_out_;

    std::array<float, 4> left_lane_out_prev_;
	std::array<float, 4> right_lane_out_prev_;

	cv::Mat gray_image_;

	int cnt_left_failure_;
	int cnt_right_failure_;

	IntensityChannels intensity_channels_ = IntensityChannels::kRedGreen;
	LaneReference     lane_reference_     = LaneReference::kMarkingCenter;

	bool    visualization_ = false;
	cv::Mat debug_image_;
};
}  // namespace egolane