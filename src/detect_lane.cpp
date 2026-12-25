#include "detect_lane.h"

#include <limits>

namespace egolane {
LaneDetector::LaneDetector(const Eigen::Matrix3f& intrinsic, const Eigen::Matrix4f& extrinsic) {
	camera_calibration_         = std::make_shared<CameraCalibration>(intrinsic, extrinsic);
	feature_selection_          = std::make_shared<FeatureSelection>();
	lane_curve_track_           = std::make_shared<LaneCurveTrack>();
	image_preprocessor_         = std::make_shared<ImagePreprocessor>();
	feature_extractor_          = std::make_shared<FeatureExtractor>();
	lane_color_recognizer_      = std::make_shared<LaneColorRecognizer>();
	vehicle_model_              = std::make_shared<VehicleModel>();
	lane_curve_fitting_         = std::make_shared<LaneCurveFitting>();
	lane_type_recognizer_       = std::make_shared<LaneTypeRecognizer>();
	lane_reliability_decision_  = std::make_shared<LaneReliabilityDecision>();
	undetected_lane_prediction_ = std::make_shared<UndetectedLanePrediction>();
	tar_seam_detector_          = std::make_shared<TarSeamDetector>();

	first_frame_flag_ = 1;

	feature_selection_->makeInitialLaneROI(curve_param_.left_curve_, curve_param_.right_curve_);
	feature_selection_->initLaneFeatureHistogram();

	lane_detection_state_ = 0;
	start_lane_detection_ = 0;

	lane_curve_track_->initializeLaneTrack(curve_param_.left_curve_, curve_param_.right_curve_, 0.0f, 60.0f);

	init_lane_roi_    = 0;
	lane_change_flag_ = 0;

	// Flags that indicates lane curves are initialized
	left_track_init_flag_  = 0;
	right_track_init_flag_ = 0;

	no_lane_feature_count_ = 0;

	// Initialize lane width
	lane_width_            = g_default_lane_width;
	lane_width_filter_out_ = g_default_lane_width;

	// Initialize the estimate of the vanishing point
	float van_u;
	float van_v;

	camera_calibration_->computeCameraVanishingPoint(van_u, van_v);

	vanishing_x_ = static_cast<int>(van_u + 0.5f);
	vanishing_y_ = static_cast<int>(van_v + 0.5f);

	// Initialize the widths of lane markers
	left_lane_marker_width_  = 0.0f;
	right_lane_marker_width_ = 0.0f;

	left_dual_lane_flag_  = 0;
	right_dual_lane_flag_ = 0;

	left_dual_lane_flag_prev_  = 0;
	right_dual_lane_flag_prev_ = 0;

	num_left_inlier_points_  = 0;
	num_right_inlier_points_ = 0;

	lane_feature_x_.resize(g_size_feature_buffer);
	lane_feature_y_.resize(g_size_feature_buffer);

	yuv_image_quarter_.resize(g_image_quarter_height * g_image_quarter_width * 2);
	yuv_image_half_.resize(g_image_half_height * g_image_half_width * 2);

	em_image_.resize(g_image_quarter_height * g_image_quarter_width);

	left_lane_color_  = 0;
	right_lane_color_ = 0;

	curve_param_.num_left_tracked_feature_  = 0;
	curve_param_.num_right_tracked_feature_ = 0;

	curve_param_.left_track_valid_  = 0;
	curve_param_.right_track_valid_ = 0;

	left_curve_valid_flag_  = 0;
	right_curve_valid_flag_ = 0;

	left_lane_type_  = 0;
	right_lane_type_ = 0;

	left_view_range_estimation_  = 0.0f;
	right_view_range_estimation_ = 0.0f;

	initial_lane_detection_ = 0;

	lane_van_point_valid_ = 0;

    left_lane_quality_ = 0;
    right_lane_quality_ = 0;

    left_lane_out_prev_[0] = 0.0f;
    left_lane_out_prev_[1] = 0.0f;
    left_lane_out_prev_[2] = 0.0f;
    left_lane_out_prev_[3] = g_default_lane_width / 2.0f;

    right_lane_out_prev_[0] = 0.0f;
    right_lane_out_prev_[1] = 0.0f;
    right_lane_out_prev_[2] = 0.0f;
    right_lane_out_prev_[3] = -g_default_lane_width / 2.0f;

    lane_prediction_flag_ = 0;

	cnt_left_failure_  = 0;
	cnt_right_failure_ = 0;

    left_view_range_out_ = 0.0f;
    right_view_range_out_ = 0.0f;
}

LaneDetector::~LaneDetector() {
}

float LaneDetector::computeOutputOffset(int dual_lane_flag) const {
	if(lane_reference_ == LaneReference::kInnerEdge) {
		return 0.0f;
	}

	// A double marking spans from the inner edge of the inner line to the outer edge of the outer line
	if(dual_lane_flag) {
		return (dual_lane_draw_width_ + nominal_marker_width_) / 2.0f;
	}

	return nominal_marker_width_ / 2.0f;
}

void LaneDetector::redetectLostLane(int position) {
	std::array<float, 4> predicted = position == 0 ? curve_param_.right_curve_ : curve_param_.left_curve_;
	predicted[3] += position == 0 ? lane_width_ : -lane_width_;

	auto& inner    = position == 0 ? left_inner_lane_feature_ : right_inner_lane_feature_;
	auto& detected = position == 0 ? left_detected_lane_feature_ : right_detected_lane_feature_;

	feature_selection_->selectLaneFeatureInROI(camera_calibration_, inner, predicted, detected, position, lost_lane_search_width_, 0, tar_seam_area_flag_);

	if(detected.empty()) {
		return;
	}

	// Restart tracking at the predicted position; the tracked feature points belong to the old position
	if(position == 0) {
		curve_param_.left_curve_       = predicted;
		curve_param_.left_track_valid_ = 0;
		left_track_init_flag_          = 0;
		num_left_detected_feature_     = detected.size();
	} else {
		curve_param_.right_curve_       = predicted;
		curve_param_.right_track_valid_ = 0;
		right_track_init_flag_          = 0;
		num_right_detected_feature_     = detected.size();
	}

	debug_.redetected |= 1 << position;
}

void LaneDetector::moveToInnerLine(int position) {
	// A double marking has its own inner line
	if((position == 0 ? left_dual_lane_flag_ : right_dual_lane_flag_) != 0) {
		inner_line_count_[position == 0 ? 0 : 1] = 0;
		return;
	}

	auto& curve = position == 0 ? curve_param_.left_curve_ : curve_param_.right_curve_;
	auto& inner = position == 0 ? left_inner_lane_feature_ : right_inner_lane_feature_;

	// Inward is toward the vehicle: -y for the left lane, +y for the right lane
	const float inward = position == 0 ? -1.0f : 1.0f;

	std::array<float, 4> search = curve;
	search[3] += inward * inner_line_search_offset_;

	std::vector<LaneFeature> found;
	feature_selection_->selectLaneFeatureInROI(camera_calibration_, inner, search, found, position, inner_line_search_width_, 0, tar_seam_area_flag_);

	// Lateral offset of the found features from the tracked curve, weighted by length
	float sum_offset = 0.0f;
	float sum_length = 0.0f;

	for(const auto& feature : found) {
		float x1, y1, x2, y2;
		camera_calibration_->convertImage2World(static_cast<float>(feature.start_point_x_), static_cast<float>(feature.start_point_y_), x1, y1);
		camera_calibration_->convertImage2World(static_cast<float>(feature.end_point_x_), static_cast<float>(feature.end_point_y_), x2, y2);

		const float length = std::hypot(x2 - x1, y2 - y1);
		const float offset = ((y1 - ((curve[0] * x1 + curve[1]) * x1 + curve[2]) * x1 - curve[3]) + (y2 - ((curve[0] * x2 + curve[1]) * x2 + curve[2]) * x2 - curve[3])) / 2.0f;

		sum_offset += offset * length;
		sum_length += length;
	}

	const int k = position == 0 ? 0 : 1;

	if(sum_length < min_inner_line_length_) {
		inner_line_count_[k] = 0;
		return;
	}

	const float offset = sum_offset / sum_length;

	inner_line_count_[k]  = (inner_line_count_[k] > 0 && std::abs(offset - inner_line_offset_[k]) < max_inner_line_offset_change_) ? inner_line_count_[k] + 1 : 1;
	inner_line_offset_[k] = offset;

	if(inner_line_count_[k] < min_inner_line_frames_) {
		return;
	}

	inner_line_count_[k] = 0;

	std::array<float, 4> moved = curve;
	moved[3] += offset;

	auto& detected = position == 0 ? left_detected_lane_feature_ : right_detected_lane_feature_;
	std::vector<LaneFeature> selected;
	feature_selection_->selectLaneFeatureInROI(camera_calibration_, inner, moved, selected, position, inner_line_track_width_, 0, tar_seam_area_flag_);

	if(selected.empty()) {
		return;
	}

	detected = selected;
	curve    = moved;

	if(position == 0) {
		curve_param_.left_track_valid_ = 0;
		left_track_init_flag_          = 0;
		num_left_detected_feature_     = detected.size();
	} else {
		curve_param_.right_track_valid_ = 0;
		right_track_init_flag_          = 0;
		num_right_detected_feature_     = detected.size();
	}

	debug_.moved_inward |= 1 << position;
}

bool LaneDetector::isPlausibleNewLane(int position) const {
	const auto lateral = [this](const std::array<float, 4>& c) {
		const float x = new_lane_test_distance_;
		return ((c[0] * x + c[1]) * x + c[2]) * x + c[3];
	};

	const float left_y  = lateral(curve_param_.left_curve_);
	const float right_y = lateral(curve_param_.right_curve_);

	const float offset      = position == 0 ? left_y : -right_y;
	const float view_range  = position == 0 ? left_view_range_ : right_view_range_;
	const int   num_inliers = position == 0 ? num_left_inlier_points_ : num_right_inlier_points_;
	const int   other_valid = position == 0 ? (right_curve_valid_flag_ && right_lane_quality_ >= 2) : (left_curve_valid_flag_ && left_lane_quality_ >= 2);

	if(offset < min_new_lane_offset_ || view_range < min_new_lane_view_range_ || num_inliers < min_new_lane_inlier_points_) {
		return false;
	}

	// The opposite lane is reliable: the lane width has to be valid
	if(other_valid && left_y - right_y < g_min_lane_width) {
		return false;
	}

	return true;
}

float LaneDetector::computeClosestVisibleDistance() {
	float x;
	float y;

	camera_calibration_->convertImage2World(static_cast<float>(g_image_quarter_width / 2), static_cast<float>(g_image_quarter_height - 1), x, y);

	return std::max(x, 0.0f);
}

void LaneDetector::setRandomSeed(unsigned int seed) {
	lane_curve_fitting_->setRandomSeed(seed);
}

void LaneDetector::setLineFallback(float max_residual) {
	lane_curve_fitting_->setLineFallback(max_residual);
}

float LaneDetector::computeOutputViewRange(float smoothed, float measured, int age) const {
	// The smoothed view range starts from 0 with a new lane and needs a few frames to reach the measured one, which
	// held a new lane below min_reliable_view_range_ even when this frame sees it far enough
	if(age <= max_new_lane_age_for_measured_view_range_ && smoothed < min_reliable_view_range_ && measured >= min_reliable_view_range_) {
		return measured;
	}

	return smoothed;
}

void LaneDetector::updateOutputGate() {
	const std::array<float, 4>* curves[2] = {&left_lane_out_, &right_lane_out_};
	const float view_ranges[2]            = {left_view_range_out_, right_view_range_out_};
	const int   num_lane_features[2]      = {num_left_lane_feature_, num_right_lane_feature_};
	const float inlier_ratios[2]          = {left_inlier_ratio_, right_inlier_ratio_};
	const int   num_inliers[2]            = {num_left_inlier_points_, num_right_inlier_points_};

	// Reported as getResult reports it without the gate
	const bool reported[2] = {left_lane_quality_ >= 2 && left_view_range_out_ >= min_reliable_view_range_,
	                          right_lane_quality_ >= 2 && right_view_range_out_ >= min_reliable_view_range_};

	for(int side = 0; side < 2; ++side) {
		reported_age_[side]      = reported[side] ? reported_age_[side] + 1 : 0;
		wrong_probability_[side] = 0.0f;

		if(!reported[side]) {
			continue;
		}

		const std::array<float, 4>& c = *curves[side];
		const auto y = [&c](float x) { return ((c[0] * x + c[1]) * x + c[2]) * x + c[3]; };

		const LaneBands& band = lane_bands_[side];
		const bool       measured = band.num_samples > 0;
		const float      nan      = std::numeric_limits<float>::quiet_NaN();

		std::array<float, kNumOutputGateFeatures> values;
		values[kViewRange]          = view_ranges[side];
		values[kAge]                = reported_age_[side];
		values[kAbsHeading]         = std::abs(c[2]);
		values[kAbsCurvature]       = std::abs(c[1]);
		values[kFarBend]            = std::abs(y(30.0f) - y(12.0f) - 18.0f * c[2]);
		values[kLaneFeatures]       = num_lane_features[side];
		values[kOtherReported]      = reported[1 - side];
		values[kInlierRatio]        = inlier_ratios[side];
		values[kOffset12]           = side == 0 ? y(12.0f) : -y(12.0f);
		values[kScore]              = lane_reliability_decision_->last_score_[side];
		values[kInliers]            = num_inliers[side];
		values[kSpeed]              = vehicle_speed_;
		values[kBandIntensityDiff]  = measured ? std::abs(band.outer - band.inner) : nan;
		values[kBandSaturationDiff] = measured ? std::abs(band.outer_saturation - band.inner_saturation) : nan;
		values[kBandOuterStd]       = measured ? band.outer_std : nan;
		values[kBandInnerStd]       = measured ? band.inner_std : nan;

		wrong_probability_[side] = OutputGateModel::probability(values);
	}
}

LaneBands LaneDetector::measureLaneBands(const std::array<float, 4>& curve, float view_range, int position) const {
	LaneBands band{};

	const cv::Mat& color = image_preprocessor_->quarter_resized_image_;

	if(color.empty() || view_range < band_min_distance_ + 2.0f) {
		return band;
	}

	// Outward is away from the vehicle: +y for the left lane, -y for the right lane
	const float outward = position == 0 ? 1.0f : -1.0f;

	std::vector<float> intensity[2];
	std::vector<float> saturation[2];

	for(float x = band_min_distance_; x <= std::min(band_max_distance_, view_range) + 1e-3f; x += band_step_) {
		const float y = ((curve[0] * x + curve[1]) * x + curve[2]) * x + curve[3];

		for(int k = 0; k < 2; ++k) {
			const float sign = k == 0 ? -outward : outward;

			for(float offset : band_offsets_) {
				float u;
				float v;
				camera_calibration_->convertWorld2Image(x, y + sign * offset, u, v);

				const int iu = static_cast<int>(u);
				const int iv = static_cast<int>(v);

				if(iu < 0 || iu >= g_image_quarter_width || iv < 0 || iv >= g_image_quarter_height) {
					continue;
				}

				const int index = iv * g_image_quarter_width + iu;
				intensity[k].push_back(em_image_[index]);

				const unsigned char* bgr = color.data + index * 3;
				const int max_c = std::max({bgr[0], bgr[1], bgr[2]});
				const int min_c = std::min({bgr[0], bgr[1], bgr[2]});
				saturation[k].push_back(max_c > 0 ? 255.0f * (max_c - min_c) / max_c : 0.0f);
			}
		}
	}

	const size_t n = std::min(intensity[0].size(), intensity[1].size());

	if(n < 5) {
		return band;
	}

	const auto median = [](std::vector<float> values) {
		std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
		return values[values.size() / 2];
	};

	const auto deviation = [](const std::vector<float>& values) {
		double sum = 0.0, sum_sq = 0.0;
		for(float a : values) { sum += a; sum_sq += a * a; }
		const double mean = sum / values.size();
		return static_cast<float>(std::sqrt(std::max(0.0, sum_sq / values.size() - mean * mean)));
	};

	band.num_samples      = static_cast<int>(n);
	band.inner            = median(intensity[0]);
	band.outer            = median(intensity[1]);
	band.inner_std        = deviation(intensity[0]);
	band.outer_std        = deviation(intensity[1]);
	band.inner_saturation = median(saturation[0]);
	band.outer_saturation = median(saturation[1]);

	return band;
}

// A cubic that changes its bending direction within the view range draws an S shape, which real lanes rarely
// have at this range: report its least squares quadratic over [0, view range] instead. With t = x / L, the best
// quadratic for t^3 on [0, 1] is 3/2 t^2 - 3/5 t + 1/20. Only the output changes; tracking keeps the cubic.
static std::array<float, 4> removeInflection(const std::array<float, 4>& curve, float view_range) {
	const float c3 = curve[0];
	const float c2 = curve[1];
	const float l  = view_range;

	if(c3 == 0.0f || l <= 2.0f || (2.0f * c2) * (2.0f * c2 + 6.0f * c3 * l) > 0.0f) {
		return curve;
	}

	return {0.0f, c2 + 1.5f * c3 * l, curve[2] - 0.6f * c3 * l * l, curve[3] + 0.05f * c3 * l * l * l};
}

// Lanes with a valid fit that the tracker holds back only by the smoothed score (score lag), the kalman init frame
// or the smoothed view range below min_reliable_view_range_ are reported with this frame's tracked curve and fitted
// view range, at most max_promoted_view_range_, when PromoteModel finds them likely correct. The output curve of
// such a lane is otherwise the last reported one. Only the output changes; tracking, the gate and the hold are unaffected.
void LaneDetector::promoteHeldBackLanes() {
	const LaneQualityDebug* dbg[2]       = {&debug_.left, &debug_.right};
	const int quality[2]                 = {result_.left_quality_, result_.right_quality_};
	const float out_view_range[2]        = {result_.left_view_range_, result_.right_view_range_};
	const int dual[2]                    = {result_.left_dual_, result_.right_dual_};
	const bool fitting                   = start_lane_detection_ && vehicle_speed_ > min_speed_lane_detection_;

	for(int side = 0; side < 2; ++side) {
		LaneQualityDebug& d = side == 0 ? debug_.left : debug_.right;
		d.promote_probability = -1.0f;
		d.promoted            = 0;

		frames_since_reported_[side] = quality[side] >= 2 ? 0 : frames_since_reported_[side] + 1;

		// Held-back stage ('a' score lag, 'c' kalman init frame, 'd' short view range; tools/gate/promote.py stage())
		int stage = 0;
		const bool gated = quality[side] == 1 && wrong_probability_[side] > OutputGateModel::threshold;

		if(fitting && dbg[side]->num_detected_feature > 0 && dbg[side]->valid_flag && !gated) {
			const auto& e = dbg[side]->prediction_error;

			if(quality[side] == 1 && dbg[side]->score >= promote_score_threshold_ && out_view_range[side] < min_reliable_view_range_) {
				stage = 'd';
			} else if(quality[side] < 2) {
				if(std::abs(e[0] - 1.0f) < 1e-6f && std::abs(e[3] - 1.0f) < 1e-6f) {
					stage = 'c';
				} else if(dbg[side]->raw_score >= promote_score_threshold_) {
					stage = 'a';
				}
			}
		}

		held_back_frames_[side] = stage ? held_back_frames_[side] + 1 : 0;

		if(!stage || dbg[side]->view_range < min_reliable_view_range_) {
			continue;
		}

		std::array<float, 4> c = dbg[side]->track_curve;
		const float shift      = dual[side] ? (dual_lane_draw_width_ + nominal_marker_width_) / 2.0f : nominal_marker_width_ / 2.0f;
		c[3] += side == 0 ? shift : -shift;
		const auto y = [&c](float x) { return ((c[0] * x + c[1]) * x + c[2]) * x + c[3]; };
		const auto& e = dbg[side]->prediction_error;

		std::array<float, kNumPromoteFeatures> v;
		v[kPromoteViewRange]           = dbg[side]->view_range;
		v[kPromoteFitViewRange]        = dbg[side]->view_range;
		v[kPromoteOutViewRange]        = out_view_range[side];
		v[kPromoteAbsHeading]          = std::abs(c[2]);
		v[kPromoteAbsCurvature]        = std::abs(c[1]);
		v[kPromoteFarBend]             = std::abs(y(30.0f) - y(12.0f) - 18.0f * c[2]);
		v[kPromoteOffset12]            = side == 0 ? y(12.0f) : -y(12.0f);
		v[kPromoteLaneFeatures]        = dbg[side]->num_lane_feature;
		v[kPromoteDetectedFeatures]    = dbg[side]->num_detected_feature;
		v[kPromoteInliers]             = dbg[side]->num_inlier_points;
		v[kPromoteInlierRatio]         = dbg[side]->inlier_ratio;
		v[kPromoteRawScore]            = dbg[side]->raw_score;
		v[kPromoteScore]               = dbg[side]->score;
		v[kPromoteSpeed]               = vehicle_speed_;
		v[kPromoteOtherReported]       = quality[1 - side] >= 2;
		v[kPromoteOffsetError]         = std::abs(e[3]);
		v[kPromoteHeadingError]        = std::abs(e[2]);
		v[kPromoteHeldFrames]          = held_back_frames_[side];
		v[kPromoteFramesSinceReported] = frames_since_reported_[side];
		v[kPromoteDetectionMode]       = debug_.detection_mode;
		v[kPromoteParallel]            = debug_.parallel_flag;
		v[kPromoteScoreLag]            = stage == 'a';
		v[kPromoteKalmanInit]          = stage == 'c';
		v[kPromoteShortViewRange]      = stage == 'd';

		d.promote_probability = PromoteModel::probability(v);

		if(!promote_ || d.promote_probability < PromoteModel::threshold) {
			continue;
		}

		d.promoted = 1;

		if(side == 0) {
			result_.left_curve_      = c;
			result_.left_view_range_ = std::min(dbg[side]->view_range, max_promoted_view_range_);
			result_.left_quality_    = 2;
		} else {
			result_.right_curve_      = c;
			result_.right_view_range_ = std::min(dbg[side]->view_range, max_promoted_view_range_);
			result_.right_quality_    = 2;
		}
	}
}

// The lanes are not fitted while the vehicle is stopped (speed gate), so a lane seen up to the stop is usually lost.
// Report a side unchanged from the last moving frame while stopped, if it was reported there with an output gate
// probability below max_hold_wrong_probability_: a lane still confident at the low speed before the stop.
void LaneDetector::holdStoppedLanes() {
	const bool moving = vehicle_speed_ > min_speed_lane_detection_;

	for(int side = 0; side < 2; ++side) {
		const int quality = side == 0 ? result_.left_quality_ : result_.right_quality_;

		if(moving) {
			hold_[side] = quality >= 2 && wrong_probability_[side] < max_hold_wrong_probability_;
		}

		const bool held = !moving && hold_[side] && quality < 2;

		(side == 0 ? debug_.left : debug_.right).held = held;

		if(!held) {
			continue;
		}

		if(side == 0) {
			result_.left_curve_        = moving_result_.left_curve_;
			result_.left_view_range_   = moving_result_.left_view_range_;
			result_.left_quality_      = moving_result_.left_quality_;
			result_.left_type_         = moving_result_.left_type_;
			result_.left_color_        = moving_result_.left_color_;
			result_.left_dual_         = moving_result_.left_dual_;
			result_.left_marker_width_ = moving_result_.left_marker_width_;
		} else {
			result_.right_curve_        = moving_result_.right_curve_;
			result_.right_view_range_   = moving_result_.right_view_range_;
			result_.right_quality_      = moving_result_.right_quality_;
			result_.right_type_         = moving_result_.right_type_;
			result_.right_color_        = moving_result_.right_color_;
			result_.right_dual_         = moving_result_.right_dual_;
			result_.right_marker_width_ = moving_result_.right_marker_width_;
		}
	}

	if(moving) {
		moving_result_ = result_;
	}
}

LaneResult LaneDetector::buildResult() const {
	LaneResult result;

	result.left_curve_       = removeInflection(left_lane_out_, left_view_range_out_);
	result.right_curve_      = removeInflection(right_lane_out_, right_view_range_out_);
	result.left_view_range_  = left_view_range_out_;
	result.right_view_range_ = right_view_range_out_;
	// A lane seen only a short way ahead is not reported as reliable; the tracking state is unchanged
	result.left_quality_  = (left_lane_quality_ >= 2 && left_view_range_out_ < min_reliable_view_range_) ? 1 : left_lane_quality_;
	result.right_quality_ = (right_lane_quality_ >= 2 && right_view_range_out_ < min_reliable_view_range_) ? 1 : right_lane_quality_;
	// The same for a lane the output gate finds likely wrong
	if(output_gate_ && result.left_quality_ >= 2 && wrong_probability_[0] > OutputGateModel::threshold) {
		result.left_quality_ = 1;
	}

	if(output_gate_ && result.right_quality_ >= 2 && wrong_probability_[1] > OutputGateModel::threshold) {
		result.right_quality_ = 1;
	}

	result.left_type_        = left_lane_type_;
	result.right_type_       = right_lane_type_;
	result.left_color_       = left_lane_color_;
	result.right_color_      = right_lane_color_;
	result.left_dual_        = left_dual_lane_flag_;
	result.right_dual_       = right_dual_lane_flag_;
	result.left_marker_width_  = left_lane_marker_width_;
	result.right_marker_width_ = right_lane_marker_width_;

	return result;
}

void LaneDetector::setLaneDetectionROI() {
	float x = roi_fartest_distance_world;
	float y = 0.0f;
	float u;
	float v;

	camera_calibration_->convertWorld2Image(x, y, u, v);

	// The image coordinate corresponding to the furthest distance of the roi
	start_line_ = static_cast<int>(v);

	x = roi_closest_distance_world;

	camera_calibration_->convertWorld2Image(x, y, u, v);

	// Boundary Check
	end_line_ = std::min(static_cast<int>(v), g_image_quarter_height - 1);

	float van_u;
	float van_v;

	camera_calibration_->computeCameraVanishingPoint(van_u, van_v);

	// Vanishing point
	vanishing_x_ = static_cast<int>(van_u + 0.5f);
	vanishing_y_ = static_cast<int>(van_v + 0.5f);
}

void LaneDetector::setFarROI() {
	std::array<float, 4> center_curve;

	for(int i = 0; i < center_curve.size(); ++i) {
		center_curve[i] = (curve_param_.left_curve_[i] + curve_param_.right_curve_[i]) / 2.0f;
	}

	float x = 40.0f;
	float y = center_curve[0] * x * x * x + center_curve[1] * x * x + center_curve[2] * x + center_curve[3];

	float u;
	float v;

	camera_calibration_->convertWorld2Image(x, y, u, v);

	far_roi_center_ = static_cast<int>(u);
	far_roi_top_    = static_cast<int>(vanishing_y_ + 1);

	// Boundary check
	far_roi_center_ = std::max(far_roi_center_, far_roi_width_ + far_roi_preprocess_radius_ + 1);
	far_roi_center_ = std::min(far_roi_center_, gray_image_.cols - far_roi_width_ - far_roi_preprocess_radius_ - 1);
	far_roi_top_    = std::min(std::max(far_roi_top_, 1), gray_image_.rows - far_roi_height_ * 2 - 1);
}

void LaneDetector::checkLDValidity() {
	if(lane_change_flag_) {
		cnt_left_failure_  = 0;
		cnt_right_failure_ = 0;
	}

	if(std::abs(curve_param_.left_curve_[2] + curve_param_.right_curve_[2]) > 0.2f)

	{
		if((left_lane_quality_ < 2) && (right_lane_quality_ >= 2)) {
			cnt_left_failure_++;
		} else if((left_lane_quality_ >= 2) && (right_lane_quality_ < 2)) {
			cnt_right_failure_++;
		}
	} else {
		cnt_left_failure_  = 0;
		cnt_right_failure_ = 0;
	}

	// The longer failure is tested first: after the shorter one, it could never be reached
	if(cnt_left_failure_ > 10) {
		curve_param_.left_curve_[0] = 0.0f;
		curve_param_.left_curve_[1] = 0.0f;
		curve_param_.left_curve_[2] = 0.0f;
		curve_param_.left_curve_[3] = g_default_lane_width / 2.0f;
	} else if(cnt_left_failure_ > 5) {
		curve_param_.left_curve_[0] = 0.0f;
		curve_param_.left_curve_[1] = 0.0f;
		curve_param_.left_curve_[2] = curve_param_.right_curve_[2];
		curve_param_.left_curve_[3] = curve_param_.right_curve_[3] + g_default_lane_width;
	}

	if(cnt_right_failure_ > 10) {
		curve_param_.right_curve_[0] = 0.0f;
		curve_param_.right_curve_[1] = 0.0f;
		curve_param_.right_curve_[2] = 0.0f;
		curve_param_.right_curve_[3] = -(g_default_lane_width / 2.0f);
	} else if(cnt_right_failure_ > 5) {
		curve_param_.right_curve_[0] = 0.0f;
		curve_param_.right_curve_[1] = 0.0f;
		curve_param_.right_curve_[2] = curve_param_.left_curve_[2];
		curve_param_.right_curve_[3] = curve_param_.left_curve_[3] - g_default_lane_width;
	}
}

void LaneDetector::drawLaneSelection(cv::Mat& draw_image, int image_width, int image_height) {
	float cl3 = curve_param_.left_curve_[0];
	float cl2 = curve_param_.left_curve_[1];
	float cl1 = curve_param_.left_curve_[2];
	float cl0 = curve_param_.left_curve_[3];

	float cr3 = curve_param_.right_curve_[0];
	float cr2 = curve_param_.right_curve_[1];
	float cr1 = curve_param_.right_curve_[2];
	float cr0 = curve_param_.right_curve_[3];

	cv::Scalar color;

	color.val[0] = 0;
	color.val[1] = 0;
	color.val[2] = 255;
	color.val[3] = 255;

	// Draw lane selection roi
	// Draw left roi
	float roi_width = left_lane_track_roi_width_;

	int u_left0;
	int v_left0;
	int u_right0;
	int v_right0;
	int u_boundary0;
	int v_boundary0;

	// Skip the ground in front of the camera that is not visible in the image
	const int first_dist = static_cast<int>(std::ceil(computeClosestVisibleDistance()));

	for(int i = first_dist; i < 100; ++i) {
		float x = static_cast<float>(i);
		float y = cl3 * x * x * x + cl2 * x * x + cl1 * x + cl0;

		float u;
		float v;

		camera_calibration_->convertWorld2Image(x, y + roi_width, u, v);

		int u_left = static_cast<int>(u);
		int v_left = static_cast<int>(v);

		camera_calibration_->convertWorld2Image(x, y - roi_width, u, v);

		int u_right = static_cast<int>(u);
		int v_right = static_cast<int>(v);

		camera_calibration_->convertWorld2Image(x, y + feature_selection_->left_delta_offset_, u, v);

		int u_boundary = static_cast<int>(u);
		int v_boundary = static_cast<int>(v);

		if(i > first_dist) {
			cv::line(draw_image, cv::Point(u_left, v_left), cv::Point(u_left0, v_left0), CV_RGB(0, 255, 0));
			cv::line(draw_image, cv::Point(u_right, v_right), cv::Point(u_right0, v_right0), CV_RGB(0, 255, 0));
			cv::line(draw_image, cv::Point(u_boundary, v_boundary), cv::Point(u_boundary0, v_boundary0), CV_RGB(0, 0, 255));
		}

		u_left0     = u_left;
		v_left0     = v_left;
		u_right0    = u_right;
		v_right0    = v_right;
		u_boundary0 = u_boundary;
		v_boundary0 = v_boundary;
	}

	// Draw left maximum detection range
	float x = feature_selection_->max_detection_range_left_;
	float y = cl3 * x * x * x + cl2 * x * x + cl1 * x + cl0;

	float u;
	float v;

	camera_calibration_->convertWorld2Image(x, y + roi_width, u, v);

	int u_left = static_cast<int>(u);
	int v_left = static_cast<int>(v);

	camera_calibration_->convertWorld2Image(x, y - roi_width, u, v);

	int u_right = static_cast<int>(u);
	int v_right = static_cast<int>(v);

	cv::line(draw_image, cv::Point(u_left, v_left), cv::Point(u_right, v_right), CV_RGB(0, 255, 0));

	// Draw right roi
	roi_width = right_lane_track_roi_width_;

	for(int i = first_dist; i < 100; ++i) {
		x = static_cast<float>(i);
		y = cr3 * x * x * x + cr2 * x * x + cr1 * x + cr0;

		camera_calibration_->convertWorld2Image(x, y + roi_width, u, v);

		u_left = static_cast<int>(u);
		v_left = static_cast<int>(v);

		camera_calibration_->convertWorld2Image(x, y - roi_width, u, v);

		u_right = static_cast<int>(u);
		v_right = static_cast<int>(v);

		camera_calibration_->convertWorld2Image(x, y + feature_selection_->right_delta_offset_, u, v);

		int u_boundary = static_cast<int>(u);
		int v_boundary = static_cast<int>(v);

		if(i > first_dist) {
			cv::line(draw_image, cv::Point(u_left, v_left), cv::Point(u_left0, v_left0), CV_RGB(0, 255, 0));
			cv::line(draw_image, cv::Point(u_right, v_right), cv::Point(u_right0, v_right0), CV_RGB(0, 255, 0));
			cv::line(draw_image, cv::Point(u_boundary, v_boundary), cv::Point(u_boundary0, v_boundary0), CV_RGB(0, 0, 255));
		}

		u_left0     = u_left;
		v_left0     = v_left;
		u_right0    = u_right;
		v_right0    = v_right;
		u_boundary0 = u_boundary;
		v_boundary0 = v_boundary;
	}

	// Draw right maximum detection range
	x = feature_selection_->max_detection_range_right_;
	y = cr3 * x * x * x + cr2 * x * x + cr1 * x + cr0;

	camera_calibration_->convertWorld2Image(x, y + roi_width, u, v);

	u_left = static_cast<int>(u);
	v_left = static_cast<int>(v);

	camera_calibration_->convertWorld2Image(x, y - roi_width, u, v);

	u_right = static_cast<int>(u);
	v_right = static_cast<int>(v);

	cv::line(draw_image, cv::Point(u_left, v_left), cv::Point(u_right, v_right), CV_RGB(0, 255, 0));

	// Draw left lane selection
	for(int i = 0; i < num_left_detected_feature_; ++i) {
		for(int j = 0; j < left_detected_lane_feature_[i].length_line_; ++j) {
			cv::Point pt1;

			pt1.x = left_detected_lane_feature_[i].point_x_[j];
			pt1.y = left_detected_lane_feature_[i].point_y_[j];

			cv::line(draw_image, pt1, pt1, color, 1, 8, 0);
		}
	}

	// Draw right lane selection
	for(int i = 0; i < num_right_detected_feature_; ++i) {
		for(int j = 0; j < right_detected_lane_feature_[i].length_line_; ++j) {
			cv::Point pt1;

			pt1.x = right_detected_lane_feature_[i].point_x_[j];
			pt1.y = right_detected_lane_feature_[i].point_y_[j];

			cv::line(draw_image, pt1, pt1, color, 1, 8, 0);
		}
	}
}

void LaneDetector::drawCurveFitting(cv::Mat& img_world) {
	std::vector<float> left_x  = lane_curve_fitting_->left_x_;
	std::vector<float> left_y  = lane_curve_fitting_->left_y_;
	std::vector<float> right_x = lane_curve_fitting_->right_x_;
	std::vector<float> right_y = lane_curve_fitting_->right_y_;

	int num_left_point  = left_x.size();
	int num_right_point = right_x.size();

	std::vector<float> left_x_inlier  = lane_curve_fitting_->left_x_inlier_;
	std::vector<float> left_y_inlier  = lane_curve_fitting_->left_y_inlier_;
	std::vector<float> right_x_inlier = lane_curve_fitting_->right_x_inlier_;
	std::vector<float> right_y_inlier = lane_curve_fitting_->right_y_inlier_;

	int num_left_inlier  = left_x_inlier.size();
	int num_right_inlier = right_x_inlier.size();

	std::array<float, 4> left_curve  = curve_param_.left_curve_;
	std::array<float, 4> right_curve = curve_param_.right_curve_;

	float left_view_range  = left_view_range_;
	float right_view_range = right_view_range_;

	// Lateral range
	float max_y = 8.0f;
	float min_y = -max_y;

	// Longitudinal range
	float min_x = 0.0f;
	float max_x = 80.0f;

	// int top_view_width = 350;
	// int top_view_height = 700;

	int top_view_width  = top_view_width_;
	int top_view_height = top_view_height_;

	float meter_per_pixel_y = (max_y - min_y) / static_cast<float>(top_view_width);
	float pixel_per_meter_y = 1.0f / meter_per_pixel_y;

	float meter_per_pixel_x = (max_x - min_x) / static_cast<float>(top_view_height);
	float pixel_per_meter_x = 1.0f / meter_per_pixel_x;

	// Grid
	cv::Scalar color = CV_RGB(100, 100, 100);

	for(float world_x = 0.0f; world_x < max_x; world_x += 20.0f) {
		int v = top_view_height - world_x * pixel_per_meter_x;

		cv::line(img_world, cv::Point(0, v), cv::Point(top_view_width, v), color);
	}

	color = CV_RGB(50, 50, 50);

	for(float world_y = -max_y; world_y < max_y; world_y += 0.5f) {
		int u = top_view_width / 2 - world_y * pixel_per_meter_y;

		cv::line(img_world, cv::Point(u, 0), cv::Point(u, top_view_height), color);
	}

	// Curve
	color = CV_RGB(0, 255, 0);

	int dot_count = 0;
	int dot_step  = 4;
	int u0;
	int v0;

	for(int v = 0; v < top_view_height; ++v) {
		float world_x = (top_view_height - v) * meter_per_pixel_x;
		float world_y = left_curve[0] * std::pow(world_x, 3) + left_curve[1] * std::pow(world_x, 2) + left_curve[2] * world_x + left_curve[3];
		int   u       = top_view_width / 2 - world_y * pixel_per_meter_y;

		if(world_x < left_view_range) {
			if(v > 0) {
				cv::line(img_world, cv::Point(u, v), cv::Point(u0, v0), color);
			}

			u0 = u;
			v0 = v;
		} else {
			if(dot_count == dot_step * 2) {
				dot_count = 0;
			} else if(dot_count > dot_step) {
				cv::line(img_world, cv::Point(u, v), cv::Point(u0, v0), color);
			}

			u0 = u;
			v0 = v;
			dot_count++;
		}
	}

	dot_count = 0;

	for(int v = 0; v < top_view_height; ++v) {
		float world_x = (top_view_height - v) * meter_per_pixel_x;
		float world_y = right_curve[0] * std::pow(world_x, 3) + right_curve[1] * std::pow(world_x, 2) + right_curve[2] * world_x + right_curve[3];
		int   u       = top_view_width / 2 - world_y * pixel_per_meter_y;

		if(world_x < right_view_range) {
			if(v > 0) {
				cv::line(img_world, cv::Point(u, v), cv::Point(u0, v0), color);
			}

			u0 = u;
			v0 = v;
		} else {
			if(dot_count == dot_step * 2) {
				dot_count = 0;
			} else if(dot_count > dot_step) {
				cv::line(img_world, cv::Point(u, v), cv::Point(u0, v0), color);
			}

			u0 = u;
			v0 = v;
			dot_count++;
		}
	}

	int radius = 2;
	color      = CV_RGB(255, 0, 100);

	for(int index_point = 0; index_point < num_left_point; ++index_point) {
		float world_x = left_x[index_point];
		float world_y = left_y[index_point];

		if(world_x > max_x || world_x < min_x || world_y > max_y || world_y < min_y) {
			continue;
		}

		int u = top_view_width / 2 - world_y * pixel_per_meter_y;
		int v = top_view_height - world_x * pixel_per_meter_x;

		if(u >= 0 && u < top_view_width && v >= 0 && v < top_view_height) {
			if(world_x <= left_view_range) {
				cv::circle(img_world, cv::Point(u, v), radius, color, -1);
			} else {
				cv::circle(img_world, cv::Point(u, v), radius, color, 0);
			}
		}

		u0 = u;
		v0 = v;
	}

	for(int index_point = 0; index_point < num_right_point; ++index_point) {
		float world_x = right_x[index_point];
		float world_y = right_y[index_point];

		if(world_x > max_x || world_x < min_x || world_y > max_y || world_y < min_y) {
			continue;
		}

		int u = top_view_width / 2 - world_y * pixel_per_meter_y;
		int v = top_view_height - world_x * pixel_per_meter_x;

		if(u >= 0 && u < top_view_width && v >= 0 && v < top_view_height) {
			if(world_x <= right_view_range) {
				cv::circle(img_world, cv::Point(u, v), radius, color, -1);
			} else {
				cv::circle(img_world, cv::Point(u, v), radius, color, 0);
			}
		}

		u0 = u;
		v0 = v;
	}

	color = CV_RGB(255, 255, 255);

	for(int index_point = 0; index_point < num_left_inlier; ++index_point) {
		float world_x = left_x_inlier[index_point];
		float world_y = left_y_inlier[index_point];

		if(world_x > max_x || world_x < min_x || world_y > max_y || world_y < min_y) {
			continue;
		}

		int u = top_view_width / 2 - world_y * pixel_per_meter_y;
		int v = top_view_height - world_x * pixel_per_meter_x;

		if(u >= 0 && u < top_view_width && v >= 0 && v < top_view_height) {
			if(world_x <= left_view_range) {
				cv::circle(img_world, cv::Point(u, v), radius, color, -1);
			} else {
				cv::circle(img_world, cv::Point(u, v), radius, color, 0);
			}
		}

		u0 = u;
		v0 = v;
	}

	for(int index_point = 0; index_point < num_right_inlier; ++index_point) {
		float world_x = right_x_inlier[index_point];
		float world_y = right_y_inlier[index_point];

		if(world_x > max_x || world_x < min_x || world_y > max_y || world_y < min_y) {
			continue;
		}

		int u = top_view_width / 2 - world_y * pixel_per_meter_y;
		int v = top_view_height - world_x * pixel_per_meter_x;

		if(u >= 0 && u < top_view_width && v >= 0 && v < top_view_height) {
			if(world_x <= right_view_range) {
				cv::circle(img_world, cv::Point(u, v), radius, color, -1);
			} else {
				cv::circle(img_world, cv::Point(u, v), radius, color, 0);
			}
		}

		u0 = u;
		v0 = v;
	}
}

void LaneDetector::drawLaneDetection(cv::Mat& image, int image_width, int image_height) {
	float start_dist = std::ceil(computeClosestVisibleDistance());
	int end_dist   = 60;

	float cl3 = left_lane_out_[0];
	float cl2 = left_lane_out_[1];
	float cl1 = left_lane_out_[2];
	float cl0 = left_lane_out_[3];

	float cr3 = right_lane_out_[0];
	float cr2 = right_lane_out_[1];
	float cr1 = right_lane_out_[2];
	float cr0 = right_lane_out_[3];

	// Left lane
	float y = cl3 * std::pow(left_view_range_out_, 3) + cl2 * std::pow(left_view_range_out_, 2) + cl1 * left_view_range_out_ + cl0;

	float image_u;
	float image_v;

	camera_calibration_->convertWorld2Image(left_view_range_out_, y, image_u, image_v);

	int left_view_range_u = static_cast<int>(image_u * scale_factor_);
	int left_view_range_v = static_cast<int>(image_v * scale_factor_);

	if(left_view_range_v < 0) {
		left_view_range_v = image_height;
	}

	cv::Scalar color;

	if(lane_prediction_flag_ & 0x02) {
		color = CV_RGB(0, 0, 255);
	} else if(left_lane_quality_ > 1) {
		color = CV_RGB(0, 255, 0);
	} else {
		color = CV_RGB(0x80, 0, 0x80);
	}

	int left_u0;
	int left_v0;
	int left_u;
	int left_v;

	for(float x = start_dist; x <= left_view_range_out_; x += 0.1f) {
		// Draw left lane
		y = cl3 * std::pow(x, 3) + cl2 * std::pow(x, 2) + cl1 * x + cl0;

		camera_calibration_->convertWorld2Image(x, y, image_u, image_v);

		image_u = image_u * scale_factor_;
		image_v = image_v * scale_factor_;

		if(x > start_dist) {
			left_u0 = left_u;
			left_v0 = left_v;
			left_u  = static_cast<int>(image_u);
			left_v  = static_cast<int>(image_v);
		} else {
			left_u  = static_cast<int>(image_u);
			left_v  = static_cast<int>(image_v);
			left_u0 = left_u;
			left_v0 = left_v;
		}

		if(left_view_range_v < left_v) {
			cv::line(image, cv::Point(left_u0 + 1, left_v0), cv::Point(left_u + 1, left_v), color, 2);
		}
	}

	// If the left lane is dual
	if(left_dual_lane_flag_) {
		for(float x = start_dist; x <= left_view_range_out_; x += 0.1f) {
			y = cl3 * std::pow(x, 3) + cl2 * std::pow(x, 2) + cl1 * x + cl0 + dual_lane_draw_width_;

			camera_calibration_->convertWorld2Image(x, y, image_u, image_v);

			image_u = image_u * scale_factor_;
			image_v = image_v * scale_factor_;

			if(x > start_dist) {
				left_u0 = left_u;
				left_v0 = left_v;
				left_u  = static_cast<int>(image_u);
				left_v  = static_cast<int>(image_v);
			} else {
				left_u  = static_cast<int>(image_u);
				left_v  = static_cast<int>(image_v);
				left_u0 = left_u;
				left_v0 = left_v;
			}

			if(left_view_range_v < left_v) {
				cv::line(image, cv::Point(left_u0 + 1, left_v0), cv::Point(left_u + 1, left_v), color, 2);
			}
		}
	}

	// Right lane
	y = cr3 * std::pow(right_view_range_out_, 3) + cr2 * std::pow(right_view_range_out_, 2) + cr1 * right_view_range_out_ + cr0;

	camera_calibration_->convertWorld2Image(right_view_range_out_, y, image_u, image_v);

	int right_view_range_u = static_cast<int>(image_u * scale_factor_);
	int right_view_range_v = static_cast<int>(image_v * scale_factor_);

	if(right_view_range_v < 0) {
		right_view_range_v = image_height;
	}

	if(lane_prediction_flag_ & 0x01) {
		color = CV_RGB(0, 0, 255);
	} else if(right_lane_quality_ > 1) {
		color = CV_RGB(0, 255, 0);
	} else {
		color = CV_RGB(0x80, 0, 0x80);
	}

	int right_u0;
	int right_v0;
	int right_u;
	int right_v;

	for(float x = start_dist; x <= right_view_range_out_; x += 0.1f) {
		// Draw right lane
		y = cr3 * std::pow(x, 3) + cr2 * std::pow(x, 2) + cr1 * x + cr0;

		camera_calibration_->convertWorld2Image(x, y, image_u, image_v);

		image_u = image_u * scale_factor_;
		image_v = image_v * scale_factor_;

		if(x > start_dist) {
			right_u0 = right_u;
			right_v0 = right_v;
			right_u  = static_cast<int>(image_u);
			right_v  = static_cast<int>(image_v);
		} else {
			right_u  = static_cast<int>(image_u);
			right_v  = static_cast<int>(image_v);
			right_u0 = right_u;
			right_v0 = right_v;
		}

		if(right_view_range_v < right_v) {
			cv::line(image, cv::Point(right_u0 + 1, right_v0), cv::Point(right_u + 1, right_v), color, 2);
		}
	}

	// If the right lane is dual
	if(right_dual_lane_flag_) {
		for(float x = start_dist; x <= right_view_range_out_; x += 0.1f) {
			y = cr3 * std::pow(x, 3) + cr2 * std::pow(x, 2) + cr1 * x + cr0 - dual_lane_draw_width_;

			camera_calibration_->convertWorld2Image(x, y, image_u, image_v);

			image_u = image_u * scale_factor_;
			image_v = image_v * scale_factor_;

			if(x > start_dist) {
				right_u0 = right_u;
				right_v0 = right_v;
				right_u  = static_cast<int>(image_u);
				right_v  = static_cast<int>(image_v);
			} else {
				right_u  = static_cast<int>(image_u);
				right_v  = static_cast<int>(image_v);
				right_u0 = right_u;
				right_v0 = right_v;
			}

			if(right_view_range_v < right_v) {
				cv::line(image, cv::Point(right_u0 - 1, right_v0), cv::Point(right_u - 1, right_v), color, 2);
			}
		}
	}
}

void LaneDetector::run(cv::Mat& color_image, float vehicle_speed, float yaw_rate) {
	debug_.redetected   = 0;
	debug_.moved_inward = 0;

	vehicle_speed_ = vehicle_speed;
	yaw_rate_      = yaw_rate;

	image_preprocessor_->resizeAllImage(color_image);

	// Compute the roi region
	setLaneDetectionROI();

	// If need to reset lane roi, initialize lane equation
	if(init_lane_roi_) {
		feature_selection_->makeInitialLaneROI(curve_param_.left_curve_, curve_param_.right_curve_);

		init_lane_roi_ = 0;
	}

	/******************
        Image preprocessing
        *******************/
	image_preprocessor_->convertBGR2YUV422(yuv_image_quarter_);
	// image_preprocessor_->convertYUV2Em(yuv_image_quarter_, em_image_, start_line_, end_line_);

	// image_preprocessor_->convertBGR2Gray(image_preprocessor_->quarter_resized_image_, gray_image_);

	// BGR channel indices averaged into the intensity image
	const int channel1 = (intensity_channels_ == IntensityChannels::kRedGreen) ? 2 : 0;
	const int channel2 = 1;

	for(int i = 0; i < image_preprocessor_->quarter_resized_image_.rows; ++i) {
		for(int j = 0; j < image_preprocessor_->quarter_resized_image_.cols; ++j) {
			int index = i * image_preprocessor_->quarter_resized_image_.cols + j;

			em_image_[index] = (image_preprocessor_->quarter_resized_image_.data[index * 3 + channel1] + image_preprocessor_->quarter_resized_image_.data[index * 3 + channel2]) / 2;
		}
	}

	/*******************
        Test for lane change
        *******************/
	if(curve_param_.left_curve_[3] < -lane_change_offset_) {
		lane_change_flag_ = 1;

		// Right lane -> left lane
		curve_param_.right_track_valid_ = curve_param_.left_track_valid_;

		// Use multiple features to track in quadratic curve fitting
		curve_param_.right_tracked_feature_x_ = curve_param_.left_tracked_feature_x_;
		curve_param_.right_tracked_feature_y_ = curve_param_.left_tracked_feature_y_;
		curve_param_.right_curve_             = curve_param_.left_curve_;

		curve_param_.left_curve_[3] = curve_param_.right_curve_[3] + lane_width_;

		curve_param_.num_right_tracked_feature_ = curve_param_.num_left_tracked_feature_;

		// Invalidate the left tracked feature
		curve_param_.left_track_valid_ = 0;

		// Initialize kalman filter
		left_track_init_flag_  = 0;
		right_track_init_flag_ = 0;
	} else if(curve_param_.right_curve_[3] > lane_change_offset_) {
		lane_change_flag_ = 2;

		// Left lane -> right lane
		curve_param_.left_track_valid_ = curve_param_.right_track_valid_;

		// Use multiple features to track in the quadratic curve fitting
		curve_param_.left_tracked_feature_x_ = curve_param_.right_tracked_feature_x_;
		curve_param_.left_tracked_feature_y_ = curve_param_.right_tracked_feature_y_;
		curve_param_.left_curve_             = curve_param_.right_curve_;

		curve_param_.right_curve_[3] = curve_param_.left_curve_[3] - lane_width_;

		curve_param_.num_left_tracked_feature_ = curve_param_.num_right_tracked_feature_;

		// Invalidate the right tracked feature
		curve_param_.right_track_valid_ = 0;

		// Initialize kalman filter
		left_track_init_flag_  = 0;
		right_track_init_flag_ = 0;
	} else {
		lane_change_flag_ = 0;

		// Test for lane feature tracking failure count
		if(no_lane_feature_count_ == g_max_lane_feature_miss_count) {
			no_lane_feature_count_ = 0;

			// Initialize lane roi
			init_lane_roi_ = 1;
		}
	}

	/************************
        Lane candidate extraction
        *************************/
	feature_extractor_->computeMarkerWidthLookupTable(camera_calibration_, start_line_);

	checkLDValidity();

	edge_image_ = feature_extractor_->detectPosNegEdge(camera_calibration_, em_image_, curve_param_.left_curve_, curve_param_.right_curve_, start_line_, end_line_);
	peak_image_ = feature_extractor_->findEdgePeak(camera_calibration_, em_image_, edge_image_, curve_param_.left_curve_, curve_param_.right_curve_, left_dual_lane_flag_, right_dual_lane_flag_, start_line_, end_line_);

	left_lane_feature_.clear();
	right_lane_feature_.clear();

	feature_extractor_->clusterEdgePeak(peak_image_, edge_image_, left_lane_feature_, right_lane_feature_, lane_feature_x_, lane_feature_y_);

	num_left_lane_feature_  = left_lane_feature_.size();
	num_right_lane_feature_ = right_lane_feature_.size();

	// road_marking_flag_ = feature_extractor_->detectRoadMarking(camera_calibration_, left_lane_feature_, right_lane_feature_, curve_param_.left_curve_, curve_param_.right_curve_, end_line_);
	road_marking_flag_ = 0;

	int len_tar_seam_pattern = tar_seam_detector_->detectTarSeamPattern(camera_calibration_, left_lane_feature_, curve_param_.left_curve_, curve_param_.right_curve_);
	len_tar_seam_pattern += tar_seam_detector_->detectTarSeamPattern(camera_calibration_, right_lane_feature_, curve_param_.left_curve_, curve_param_.right_curve_);
	tar_seam_area_flag_ = tar_seam_detector_->recognizeTarSeamArea(len_tar_seam_pattern, road_marking_flag_, left_lane_quality_, right_lane_quality_);
	// tar_seam_area_flag_ = 0;

	std::array<float, 2> lane_track_roi_width = feature_selection_->determineLaneTrackROIWidth(camera_calibration_, curve_param_.left_curve_, curve_param_.right_curve_, left_lane_quality_, right_lane_quality_, left_lane_feature_, right_lane_feature_, tar_seam_area_flag_, road_marking_flag_);

	left_lane_track_roi_width_  = lane_track_roi_width[0];
	right_lane_track_roi_width_ = lane_track_roi_width[1];

	lane_color_recognizer_->recognizeLaneMarkerColors(yuv_image_quarter_, left_lane_feature_, right_lane_feature_);

	/*************************
        Estimate vehicle egomotion
        **************************/
	vehicle_model_->computeVehicleEgomotion(vehicle_speed_, yaw_rate_, time_step_, vehicle_dx_, vehicle_dy_, vehicle_yaw_);

	// Compute lane feature histogram to set the roi for lane detection
	if(feature_selection_->computeLaneFeatureHistogram(camera_calibration_, left_lane_feature_, right_lane_feature_, vehicle_speed_) == 1) {
		start_lane_detection_ = 1;
	}

	/***********************
        Find inner lane features
        ************************/
	// For normal lanes
	dual_lane_flag_ = feature_selection_->findInnerLaneCandidates(camera_calibration_, left_lane_feature_, left_inner_lane_feature_, right_lane_feature_, right_inner_lane_feature_, curve_param_.left_curve_, curve_param_.right_curve_, vehicle_speed_, vehicle_yaw_, road_marking_flag_ | tar_seam_area_flag_);

	num_left_inner_lane_feature_  = left_inner_lane_feature_.size();
	num_right_inner_lane_feature_ = right_inner_lane_feature_.size();

	// Save the previous dual lane flag
	left_dual_lane_flag_prev_  = left_dual_lane_flag_;
	right_dual_lane_flag_prev_ = right_dual_lane_flag_;

	// Assign the current dual lane flag
	left_dual_lane_flag_  = dual_lane_flag_ & 0x01;
	right_dual_lane_flag_ = (dual_lane_flag_ >> 1) & 0x01;

	/*********************
        Lane feature selection
        **********************/
	// Set roi using the curve fitting result of the previous frame and select lane features in the roi
	num_left_detected_feature_  = 0;
	num_right_detected_feature_ = 0;

	left_detected_lane_feature_.clear();
	right_detected_lane_feature_.clear();

	int corrected_position = 0;

	if(lane_detection_state_ == 1 && start_lane_detection_) {
		if(lane_change_flag_ == 0 && tar_seam_area_flag_ == 0) {
			const float old_left_offset  = curve_param_.left_curve_[3];
			const float old_right_offset = curve_param_.right_curve_[3];

			corrected_position = feature_selection_->correctTrackROI(curve_param_.left_curve_, curve_param_.right_curve_, left_lane_quality_, right_lane_quality_);

			// If the dual lane flag is changed, set corrected position flag
			corrected_position |= (left_dual_lane_flag_ != left_dual_lane_flag_prev_);
			corrected_position |= ((right_dual_lane_flag_ != right_dual_lane_flag_prev_) << 1);

			// When the correction moves a side inward from a too wide lane (the track was on the outer of two parallel
			// lines), the tracked feature points still lie on the outer line and pull the fit back there: drop them.
			// Other corrections keep them, since they also hold the track when the histogram peak is wrong.
			if(old_left_offset - old_right_offset > max_lane_width_without_inner_check_) {
				if((corrected_position & 0x01) && curve_param_.left_curve_[3] < old_left_offset - min_inward_correction_) {
					curve_param_.left_track_valid_ = 0;
				}

				if((corrected_position & 0x02) && curve_param_.right_curve_[3] > old_right_offset + min_inward_correction_) {
					curve_param_.right_track_valid_ = 0;
				}
			}
		}

		// Select left lane features
		left_roi_width_ = feature_selection_->selectLaneFeatureInROI(camera_calibration_, left_inner_lane_feature_, curve_param_.left_curve_, left_detected_lane_feature_, 0, left_lane_track_roi_width_, left_lane_quality_, tar_seam_area_flag_);

		// Select right lane features
		right_roi_width_ = feature_selection_->selectLaneFeatureInROI(camera_calibration_, right_inner_lane_feature_, curve_param_.right_curve_, right_detected_lane_feature_, 1, right_lane_track_roi_width_, right_lane_quality_, tar_seam_area_flag_);

		num_left_detected_feature_  = left_detected_lane_feature_.size();
		num_right_detected_feature_ = right_detected_lane_feature_.size();

		// A lost side is otherwise searched only around its own stale curve, which has usually drifted
		if(lane_change_flag_ == 0) {
			if(num_left_detected_feature_ == 0 && num_right_detected_feature_ > 0 && right_lane_quality_ >= 2) {
				redetectLostLane(0);
			} else if(num_right_detected_feature_ == 0 && num_left_detected_feature_ > 0 && left_lane_quality_ >= 2) {
				redetectLostLane(1);
			}
		}

		// Two parallel lines (e.g. a bike or parking lane line next to the lane line) can make the track lock on the
		// outer one. When the lane looks too wide, move a side to a parallel line found inside it.
		if(lane_change_flag_ == 0 && left_lane_quality_ >= 2 && right_lane_quality_ >= 2) {
			const float x     = new_lane_test_distance_;
			const auto& l     = curve_param_.left_curve_;
			const auto& r     = curve_param_.right_curve_;
			const float width = (((l[0] * x + l[1]) * x + l[2]) * x + l[3]) - (((r[0] * x + r[1]) * x + r[2]) * x + r[3]);

			if(width > max_lane_width_without_inner_check_) {
				moveToInnerLine(0);
				moveToInnerLine(1);
			} else {
				inner_line_count_[0] = 0;
				inner_line_count_[1] = 0;
			}
		}

		if(num_left_detected_feature_ == 0 && num_right_detected_feature_ == 0) {
			lane_detection_state_ = 0;

			// Increase lane feature missing count to reset lane roi
			no_lane_feature_count_++;
		} else {
			// Reset lane feature missing count
			no_lane_feature_count_ = 0;
		}
	}

	debug_.detection_mode = lane_detection_state_ == 0 && start_lane_detection_;
	debug_.candidates[0].clear();
	debug_.candidates[1].clear();

	// In this state, find lane pair in the roi
	if(lane_detection_state_ == 0 && start_lane_detection_) {
		// Detect lane features
		if(lane_change_flag_ == 0) {
			feature_selection_->initLaneTrackROI(curve_param_.left_curve_, curve_param_.right_curve_, 3);
		}

		debug_.detection_roi[0] = curve_param_.left_curve_;
		debug_.detection_roi[1] = curve_param_.right_curve_;

		for(int side = 0; side < 2; ++side) {
			for(const auto& feature : side == 0 ? left_inner_lane_feature_ : right_inner_lane_feature_) {
				std::array<float, 5> c;
				camera_calibration_->convertImage2World(static_cast<float>(feature.start_point_x_), static_cast<float>(feature.start_point_y_), c[0], c[1]);
				camera_calibration_->convertImage2World(static_cast<float>(feature.end_point_x_), static_cast<float>(feature.end_point_y_), c[2], c[3]);
				c[4] = static_cast<float>(feature.length_line_);
				debug_.candidates[side].push_back(c);
			}
		}

		feature_selection_->detectLaneMarkingCandidates(camera_calibration_, left_inner_lane_feature_, left_detected_lane_feature_, right_inner_lane_feature_, right_detected_lane_feature_, left_lane_mark_flg_, right_lane_mark_flg_, curve_param_.left_curve_, curve_param_.right_curve_, road_marking_flag_);

		num_left_detected_feature_  = left_detected_lane_feature_.size();
		num_right_detected_feature_ = right_detected_lane_feature_.size();

		if(num_left_detected_feature_ > 0 || num_right_detected_feature_ > 0) {
			lane_detection_state_ = 1;

			// Reset lane feature missing count
			no_lane_feature_count_ = 0;
		} else {
			no_lane_feature_count_++;
		}

		left_track_init_flag_  = 0;
		right_track_init_flag_ = 0;
	}

	// Recognize lane color and perform the selected lane feature filtering based on the lane color
	left_lane_color_  = lane_color_recognizer_->recognizeLaneColor(left_detected_lane_feature_, 0, left_lane_quality_);
	right_lane_color_ = lane_color_recognizer_->recognizeLaneColor(right_detected_lane_feature_, 1, right_lane_quality_);

	lane_color_recognizer_->filterLaneFeatureByLaneColor(left_detected_lane_feature_, left_lane_color_);
	lane_color_recognizer_->filterLaneFeatureByLaneColor(right_detected_lane_feature_, right_lane_color_);

	left_lane_marker_width_  = feature_extractor_->computeLaneMarkerWidth(left_detected_lane_feature_);
	right_lane_marker_width_ = feature_extractor_->computeLaneMarkerWidth(right_detected_lane_feature_);

	/************
        Curve fitting
        *************/
	// If the number of lane features is more than 0
	left_view_range_  = 0.0f;
	right_view_range_ = 0.0f;

	// Initialize inlier ratio
	left_inlier_ratio_  = 0.0f;
	right_inlier_ratio_ = 0.0f;

	if(vehicle_speed_ > min_speed_lane_detection_) {
		// Track feature points detected in the previous frame
		lane_curve_track_->trackFeaturePoints(vehicle_dx_, vehicle_dy_, vehicle_yaw_, curve_param_);

		valid_flag_ = lane_curve_fitting_->fitLaneEquation(camera_calibration_, left_detected_lane_feature_, right_detected_lane_feature_, curve_param_, left_view_range_, right_view_range_, left_inlier_ratio_, right_inlier_ratio_, num_left_inlier_points_, num_right_inlier_points_);

		left_curve_valid_flag_  = valid_flag_ & 0x01;
		right_curve_valid_flag_ = (valid_flag_ & 0x02) >> 1;

		left_prediction_error_ = lane_curve_track_->trackLaneCurve(curve_param_.left_curve_, left_track_init_flag_, vehicle_speed_, yaw_rate_, time_step_, 0, left_curve_valid_flag_ | (lane_change_flag_ == 1), corrected_position & 0x01);

		right_prediction_error_ = lane_curve_track_->trackLaneCurve(curve_param_.right_curve_, right_track_init_flag_, vehicle_speed_, yaw_rate_, time_step_, 1, right_curve_valid_flag_ | (lane_change_flag_ == 2), corrected_position & 0x02);

		// The kalman filter reports the maximum prediction error when it starts tracking, which keeps a new lane
		// unreliable for several frames. Skip this delay for a new lane at a plausible ego lane position.
		// A plausible new lane also starts its smoothed score from its own score, not from the score of the lost track
		if(lane_curve_track_->initialized_[0] && isPlausibleNewLane(0)) {
			left_prediction_error_.fill(0.0f);
			lane_reliability_decision_->restartScore(0);
		}

		if(lane_curve_track_->initialized_[1] && isPlausibleNewLane(1)) {
			right_prediction_error_.fill(0.0f);
			lane_reliability_decision_->restartScore(1);
		}

		// If failed to detect both lane
		if(right_curve_valid_flag_ == 0 && left_curve_valid_flag_ == 0) {
			lane_detection_state_ = 0;
		}
	}

	/********************
        Lane type recognition
        *********************/
	// The type history follows the tracked line: it moves with a lane change and restarts with a new track
	if(lane_change_flag_ == 1) {
		lane_type_recognizer_->moveLaneType(0, 1);
	} else if(lane_change_flag_ == 2) {
		lane_type_recognizer_->moveLaneType(1, 0);
	} else if(vehicle_speed_ > min_speed_lane_detection_) {
		if(lane_curve_track_->initialized_[0]) {
			lane_type_recognizer_->resetLaneType(0);
		}

		if(lane_curve_track_->initialized_[1]) {
			lane_type_recognizer_->resetLaneType(1);
		}
	}

	int left_lane_type = lane_type_recognizer_->recognizeLaneType(camera_calibration_, left_detected_lane_feature_, left_lane_feature_, curve_param_.left_curve_, left_lane_color_);

	left_lane_type_ = lane_type_recognizer_->trackLaneType(left_lane_type, 0);

	int right_lane_type = lane_type_recognizer_->recognizeLaneType(camera_calibration_, right_detected_lane_feature_, right_lane_feature_, curve_param_.right_curve_, right_lane_color_);

	right_lane_type_ = lane_type_recognizer_->trackLaneType(right_lane_type, 1);

	/**************************
        Lane reliability estimation
        ***************************/

	if(num_left_detected_feature_ == 0 && left_lane_type == lane_type_recognizer_->lane_type_solid_) {
		left_lane_quality_ = 0;
	} else {
		left_lane_quality_ = lane_reliability_decision_->decideLaneQuality(lane_curve_fitting_->lane_parallel_flag_, 0, left_prediction_error_, left_view_range_, left_curve_valid_flag_, left_inlier_ratio_, num_left_inlier_points_);
	}

	if(num_right_detected_feature_ == 0 && right_lane_type == lane_type_recognizer_->lane_type_solid_) {
		right_lane_quality_ = 0;
	} else {
		right_lane_quality_ = lane_reliability_decision_->decideLaneQuality(lane_curve_fitting_->lane_parallel_flag_, 1, right_prediction_error_, right_view_range_, right_curve_valid_flag_, right_inlier_ratio_, num_right_inlier_points_);
	}

	{
		const bool left_solid_no_feature  = num_left_detected_feature_ == 0 && left_lane_type == lane_type_recognizer_->lane_type_solid_;
		const bool right_solid_no_feature = num_right_detected_feature_ == 0 && right_lane_type == lane_type_recognizer_->lane_type_solid_;

		debug_.speed_gate           = vehicle_speed_ > min_speed_lane_detection_;
		debug_.start_lane_detection = start_lane_detection_;
		debug_.lane_change_flag     = lane_change_flag_;
		debug_.tar_seam_area_flag   = tar_seam_area_flag_;
		debug_.parallel_flag        = lane_curve_fitting_->lane_parallel_flag_;

		debug_.left = {left_curve_valid_flag_, lane_curve_fitting_->invalid_reason_[0], left_solid_no_feature, num_left_lane_feature_, num_left_inner_lane_feature_, num_left_detected_feature_, num_left_inlier_points_, left_inlier_ratio_, left_view_range_, left_prediction_error_, left_solid_no_feature ? 0.0f : lane_reliability_decision_->last_raw_score_[0], left_solid_no_feature ? 0.0f : lane_reliability_decision_->last_score_[0], curve_param_.left_curve_, left_lane_track_roi_width_, corrected_position & 0x01};
		debug_.right = {right_curve_valid_flag_, lane_curve_fitting_->invalid_reason_[1], right_solid_no_feature, num_right_lane_feature_, num_right_inner_lane_feature_, num_right_detected_feature_, num_right_inlier_points_, right_inlier_ratio_, right_view_range_, right_prediction_error_, right_solid_no_feature ? 0.0f : lane_reliability_decision_->last_raw_score_[1], right_solid_no_feature ? 0.0f : lane_reliability_decision_->last_score_[1], curve_param_.right_curve_, right_lane_track_roi_width_, (corrected_position >> 1) & 0x01};
		debug_.left.line_fallback  = lane_curve_fitting_->line_fallback_residual_[0];
		debug_.right.line_fallback = lane_curve_fitting_->line_fallback_residual_[1];
		debug_.left.type_stats     = lane_type_recognizer_->stats_[0];
		debug_.right.type_stats    = lane_type_recognizer_->stats_[1];
		debug_.left.type_stats.rows_selected  = lane_type_recognizer_->countOnCurveRows(camera_calibration_, left_detected_lane_feature_, curve_param_.left_curve_);
		debug_.left.type_stats.rows_inner     = lane_type_recognizer_->countOnCurveRows(camera_calibration_, left_inner_lane_feature_, curve_param_.left_curve_);
		debug_.right.type_stats.rows_selected = lane_type_recognizer_->countOnCurveRows(camera_calibration_, right_detected_lane_feature_, curve_param_.right_curve_);
		debug_.right.type_stats.rows_inner    = lane_type_recognizer_->countOnCurveRows(camera_calibration_, right_inner_lane_feature_, curve_param_.right_curve_);
	}

	// If the reliability of the detected lane is 0, set the view range to 0
	if(left_lane_quality_ == 0) {
		left_view_range_ = 0.0f;
	}

	if(right_lane_quality_ == 0) {
		right_view_range_ = 0.0f;
	}

	/********************
        View range estimation
        *********************/
	left_view_range_estimation_  = lane_reliability_decision_->trackViewRange(vehicle_speed_, left_view_range_, left_view_range_estimation_);
	right_view_range_estimation_ = lane_reliability_decision_->trackViewRange(vehicle_speed_, right_view_range_, right_view_range_estimation_);

	lane_age_[0] = left_lane_quality_ > 0 ? lane_age_[0] + 1 : 0;
	lane_age_[1] = right_lane_quality_ > 0 ? lane_age_[1] + 1 : 0;

	/**********************
        Estimate the lane width
        ***********************/
	float current_lane_width = curve_param_.left_curve_[3] - curve_param_.right_curve_[3];

	// If the width of lane is greater than the iso standard
	if(left_lane_quality_ >= 1 && right_lane_quality_ >= 1 && (current_lane_width < g_min_lane_width || current_lane_width > g_max_lane_width)) {
		// Stop tracking the lane and transit to detection mode
		lane_detection_state_ = 0;

		// Initialize lane roi
		init_lane_roi_ = 1;

		lane_width_            = g_default_lane_width;
		lane_width_filter_out_ = lane_width_;

		// Update lane width
	} else if(left_lane_quality_ >= 2 && right_lane_quality_ >= 2) {
		// If the lane is first detected
		if(initial_lane_detection_ == 0) {
			initial_lane_detection_ = 1;

			lane_width_            = current_lane_width;
			lane_width_filter_out_ = lane_width_;
		} else if(road_marking_flag_ == 0) {
			lane_width_            = (current_lane_width * lane_width_weight1_) + (lane_width_ * lane_width_weight2_);
			lane_width_filter_out_ = lane_width_;
		}
	}

	/****************************
        Autofix & image stabilization
        *****************************/
	// if (left_lane_quality_ > 1 &&
	//     right_lane_quality_ > 1)
	// {
	//     // Project lane equation in the world-coordinate into the image coordinate
	//     camera_calibration_->convertLineWorld2Image(curve_param_.left_curve_[2], curve_param_.left_curve_[3], left_line_slope_, left_line_offset_);
	//     camera_calibration_->convertLineWorld2Image(curve_param_.right_curve_[2], curve_param_.right_curve_[3], right_line_slope_, right_line_offset_);

	//     lane_van_v_ = (right_line_offset_ - left_line_offset_) / (left_line_slope_ - right_line_slope_);
	//     lane_van_u_ = left_line_slope_ * lane_van_v_ + left_line_offset_;

	//     // Test for the validity of the vanishing point
	//     if (lane_van_v_ > min_valid_vanishing_point_v_ && lane_van_v_ < max_valid_vanishing_point_v_)
	//     {
	//         lane_van_point_valid_ = 1;
	//     }
	//     else
	//     {
	//         lane_van_point_valid_ = 0;
	//     }

	//     if (left_view_range_estimation_ >= 10.0f && right_view_range_estimation_ >= 10.0f && lane_van_point_valid_)
	//     {
	//         camera_calibration_->autoFixRotation(vehicle_speed_, yaw_rate_, lane_van_u_, lane_van_v_);
	//     }
	// }

	// camera_calibration_->calibAutoFixBySingleLane(curve_param_,
	//                                               left_lane_quality_, right_lane_quality_,
	//                                               left_view_range_estimation_, right_view_range_estimation_,
	//                                               vehicle_speed_, yaw_rate_);

	// Copy the lane curve to the output lane equation
	// left_lane_out_  = curve_param_.left_curve_;
	// right_lane_out_ = curve_param_.right_curve_;

    

	// If one lane has high quality and the opposite one is of low quality, estimate the opposite lane
	// lane_prediction_flag_ = undetected_lane_prediction_->predictOppositeLane(curve_param_.left_curve_, curve_param_.right_curve_, lane_width_, left_view_range_estimation_, right_view_range_estimation_, left_lane_type, right_lane_type, left_lane_marker_width_, right_lane_marker_width_, left_lane_quality_, right_lane_quality_, vehicle_speed, left_view_range_out_, right_view_range_out_, left_lane_out_, right_lane_out_);

    // The tracked curve follows the inner edge of the marking; shift the output outward
    if(left_lane_quality_ > 1) {
        left_lane_out_  = curve_param_.left_curve_;
        left_lane_out_[3] += computeOutputOffset(left_dual_lane_flag_);
        left_lane_out_prev_ = left_lane_out_;
        left_view_range_out_ = computeOutputViewRange(left_view_range_estimation_, left_view_range_, lane_age_[0]);
    } else {
        left_lane_out_ = left_lane_out_prev_;
    }

    if(right_lane_quality_ > 1) {
        right_lane_out_ = curve_param_.right_curve_;
        right_lane_out_[3] -= computeOutputOffset(right_dual_lane_flag_);
        right_lane_out_prev_ = right_lane_out_;
        right_view_range_out_ = computeOutputViewRange(right_view_range_estimation_, right_view_range_, lane_age_[1]);
    } else {
        right_lane_out_ = right_lane_out_prev_;
    }


	debug_.detection_state = lane_detection_state_;
	lane_bands_[0]         = measureLaneBands(left_lane_out_, left_view_range_out_, 0);
	lane_bands_[1]         = measureLaneBands(right_lane_out_, right_view_range_out_, 1);

	updateOutputGate();

	debug_.left.band               = lane_bands_[0];
	debug_.right.band              = lane_bands_[1];
	debug_.left.wrong_probability  = wrong_probability_[0];
	debug_.right.wrong_probability = wrong_probability_[1];
	debug_.left.gate_curve         = left_lane_out_;
	debug_.right.gate_curve        = right_lane_out_;

	result_ = buildResult();
	holdStoppedLanes();
	promoteHeldBackLanes();

	if(!visualization_) {
		return;
	}

	// int draw_width = g_image_width + 350;
	int draw_width = g_image_half_width + top_view_width_;

	cv::Mat img = cv::Mat::zeros(g_image_half_height + 2 * g_image_quarter_height, draw_width, CV_8UC3);

	// Original image
	// color_image.copyTo(img.rowRange(0, g_image_height).colRange(0, g_image_width));
	image_preprocessor_->half_resized_image_.copyTo(img.rowRange(0, g_image_half_height).colRange(0, g_image_half_width));

	// Edge image
	int max_edge = 1;

	for(int i = 0; i < g_image_quarter_height * g_image_quarter_width; ++i) {
		if(edge_image_[i] > max_edge) {
			max_edge = edge_image_[i];
		}
	}

	for(int i = 0; i < g_image_quarter_height; ++i) {
		int index1 = i * g_image_quarter_width;

		for(int j = 0; j < g_image_quarter_width; ++j) {
			int index2 = index1 + j;
			// int img_idx = (i + g_image_height) * g_image_width + (j + g_image_quarter_width);
			// int img_idx = (i + g_image_height) * draw_width + (j);
			int img_idx = (i + g_image_half_height) * draw_width + (j);

			img.data[img_idx * 3 + 0] = static_cast<unsigned char>((edge_image_[index2] * 127) / max_edge + 127);
			img.data[img_idx * 3 + 1] = static_cast<unsigned char>((edge_image_[index2] * 127) / max_edge + 127);
			img.data[img_idx * 3 + 2] = static_cast<unsigned char>((edge_image_[index2] * 127) / max_edge + 127);
		}
	}

	// Peak image
	for(int i = start_line_; i < end_line_; ++i) {
		unsigned int row_index = i * g_image_quarter_width;

		for(int j = 0; j < g_image_quarter_width; ++j) {
			unsigned int index = row_index + j;
			// int img_idx = (i + g_image_height) * g_image_width + (j + 2 * g_image_quarter_width);
			// int img_idx = (i + g_image_height) * draw_width + (j + g_image_quarter_width);
			int img_idx = (i + g_image_half_height) * draw_width + (j + g_image_quarter_width);

			if(peak_image_[index] == feature_extractor_->positive_lane_edge_) {
				img.data[3 * img_idx + 0] = 255;
			} else if(peak_image_[index] == feature_extractor_->positive_edge_) {
				img.data[3 * img_idx + 0] = 255;
				img.data[3 * img_idx + 1] = 255;
			} else if(peak_image_[index] == feature_extractor_->negative_lane_edge_) {
				img.data[3 * img_idx + 2] = 255;
			} else if(peak_image_[index] == feature_extractor_->negative_edge_) {
				img.data[3 * img_idx + 1] = 255;
				img.data[3 * img_idx + 2] = 255;
			}
		}
	}

	// Cluster image
	for(int i = 0; i < num_left_lane_feature_; ++i) {
		for(int j = 0; j < left_lane_feature_[i].length_line_; ++j) {
			if(left_lane_feature_[i].point_x_[j] >= 0 && left_lane_feature_[i].point_x_[j] < g_image_quarter_width && left_lane_feature_[i].point_y_[j] >= 0 && left_lane_feature_[i].point_y_[j] < g_image_quarter_height) {
				// int img_idx = (left_lane_feature_[i].point_y_[j] + g_image_height) * g_image_width + (left_lane_feature_[i].point_x_[j] + 3 * g_image_quarter_width);
				// int img_idx = (left_lane_feature_[i].point_y_[j] + g_image_height) * draw_width + (left_lane_feature_[i].point_x_[j] + 2 * g_image_quarter_width);
				int img_idx = (left_lane_feature_[i].point_y_[j] + g_image_half_height + g_image_quarter_height) * draw_width + (left_lane_feature_[i].point_x_[j]);

				img.data[img_idx * 3 + 0] = static_cast<unsigned char>(200 + i);
			}
		}
	}

	for(int i = 0; i < num_right_lane_feature_; ++i) {
		for(int j = 0; j < right_lane_feature_[i].length_line_; ++j) {
			if(right_lane_feature_[i].point_x_[j] >= 0 && right_lane_feature_[i].point_x_[j] < g_image_quarter_width && right_lane_feature_[i].point_y_[j] >= 0 && right_lane_feature_[i].point_y_[j] < g_image_quarter_height) {
				// int img_idx = (right_lane_feature_[i].point_y_[j] + g_image_height) * g_image_width + (right_lane_feature_[i].point_x_[j] + 3 * g_image_quarter_width);
				// int img_idx = (right_lane_feature_[i].point_y_[j] + g_image_height) * draw_width + (right_lane_feature_[i].point_x_[j] + 2 * g_image_quarter_width);
				int img_idx = (right_lane_feature_[i].point_y_[j] + g_image_half_height + g_image_quarter_height) * draw_width + (right_lane_feature_[i].point_x_[j]);

				img.data[img_idx * 3 + 2] = static_cast<unsigned char>(200 + i);
			}
		}
	}

	// Em image
	for(int i = 0; i < g_image_quarter_height; ++i) {
		int index1 = i * g_image_quarter_width;

		for(int j = 0; j < g_image_quarter_width; ++j) {
			int index2 = index1 + j;
			// int img_idx = (i + g_image_height) * draw_width + (j + 3 * g_image_quarter_width);
			int img_idx = (i + g_image_half_height + g_image_quarter_height) * draw_width + (j + g_image_quarter_width);

			img.data[img_idx * 3 + 0] = em_image_[index2];
			img.data[img_idx * 3 + 1] = em_image_[index2];
			img.data[img_idx * 3 + 2] = em_image_[index2];
		}
	}

	cv::Mat crop_img;

	// // cv::Mat crop_img = img(cv::Rect(3 * g_image_quarter_width, g_image_height, g_image_quarter_width, g_image_quarter_height));
	crop_img = img(cv::Rect(g_image_quarter_width, g_image_half_height + g_image_quarter_height, g_image_quarter_width, g_image_quarter_height));

	drawLaneSelection(crop_img, g_image_quarter_width, g_image_quarter_height);

	// crop_img = img(cv::Rect(g_image_width, 0, 549, 1098));
	crop_img = img(cv::Rect(g_image_half_width, 0, top_view_width_, top_view_height_));

	drawCurveFitting(crop_img);

	// crop_img = img(cv::Rect(0, 0, g_image_width, g_image_height));
	crop_img = img(cv::Rect(0, 0, g_image_half_width, g_image_half_height));

	drawLaneDetection(crop_img, g_image_half_width, g_image_half_height);

	cv::resize(img, debug_image_, cv::Size(img.cols / 2, img.rows / 2));
}
}  // namespace egolane