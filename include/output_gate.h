#pragma once

#include <array>
#include <cmath>

namespace egolane {

// Logistic model of the probability that a reported lane (quality >= 2) is wrong: no ground truth lane
// or a different lane. Fit by Newton's method (L2 1e-2) on the reported lanes of the OpenLane training split
// (798 segments, line fallback 0.1, seed 0), each labeled by the benchmark matching; never on validation.
// Inputs are taken from the frame as reported before the gate, so the gate never feeds back into them.
enum OutputGateFeature {
	kViewRange,
	kAge,
	kAbsHeading,
	kAbsCurvature,
	kFarBend,
	kLaneFeatures,
	kOtherReported,
	kInlierRatio,
	kOffset12,
	kScore,
	kInliers,
	kSpeed,
	kBandIntensityDiff,
	kBandSaturationDiff,
	kBandOuterStd,
	kBandInnerStd,
	kNumOutputGateFeatures
};

struct OutputGateModel {
	// log(|value| + 1e-6) before standardization
	static constexpr std::array<bool, kNumOutputGateFeatures> log_transform = {true, true, true, true, true, true, false, false, false, false, true, true, true, true, true, true};
	// Training split median, used when a value is not available (band values for a short or clipped lane)
	static constexpr std::array<float, kNumOutputGateFeatures> fill = {27.1762962f, 20.0f, 0.00586746633f, 3.5565763e-06f, 0.00356688041f, 28.0f, 1.0f, 1.0f, 1.76784952f, 126.980919f, 114.0f, 39.8988571f, 3.0f, 3.05023956f, 6.2390027f, 5.11033821f};
	static constexpr std::array<float, kNumOutputGateFeatures> mean = {3.23973103f, 2.86603404f, -5.20336001f, -11.3521967f, -5.39983727f, 3.27817133f, 0.664813762f, 0.975558441f, 1.88894937f, 235.113449f, 4.87804253f, 3.52369245f, 0.0498215979f, 0.762513686f, 1.89122704f, 1.76282834f};
	static constexpr std::array<float, kNumOutputGateFeatures> scale = {0.313503807f, 1.29245289f, 1.86089129f, 2.56757038f, 3.35467284f, 0.922658218f, 0.472055532f, 0.0570641406f, 0.729516401f, 483.126048f, 1.06240138f, 0.737083964f, 4.4754159f, 2.63591408f, 0.857690631f, 0.86794935f};
	static constexpr std::array<float, kNumOutputGateFeatures> weight = {-0.227835507f, -0.219316573f, 0.0121591872f, 0.385612704f, -0.0677367156f, 0.0953727501f, -0.128351943f, -0.100129565f, 0.420931182f, 0.12563958f, -0.116885873f, -0.537661496f, 0.108142967f, 0.0596338468f, 0.437845394f, 0.21399793f};
	static constexpr float bias = -1.6338851f;

	// Lanes above this probability are reported with quality 1 (chosen on the training split: F1 is flat over 0.65-0.75)
	static constexpr float threshold = 0.70f;

	// Missing values are NaN
	static float probability(std::array<float, kNumOutputGateFeatures> values) {
		double z = bias;

		for(int i = 0; i < kNumOutputGateFeatures; ++i) {
			double a = std::isnan(values[i]) ? fill[i] : values[i];

			if(log_transform[i]) {
				a = std::log(std::abs(a) + 1e-6);
			}

			z += weight[i] * (a - mean[i]) / scale[i];
		}

		return static_cast<float>(1.0 / (1.0 + std::exp(-z)));
	}
};

}  // namespace egolane
