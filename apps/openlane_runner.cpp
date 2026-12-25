#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "detect_lane.h"

namespace fs = std::filesystem;

namespace {
struct Options {
	fs::path    data_root = "/data/openlane";
	std::string split     = "validation";
	fs::path    output_dir = "output";
	std::string segment;
	int         max_segments = -1;
	bool        visualize    = false;
	std::string intensity    = "rg";
	std::string reference    = "center";
	unsigned int seed        = 0;
	bool        debug        = false;
	bool        output_gate  = true;
	bool        promote      = true;
	float       line_fallback = 0.1f;
	fs::path    save_vis_dir;
};

struct Frame {
	std::string     timestamp;
	fs::path        label_path;
	fs::path        image_path;
	Eigen::Matrix4f pose;
	float           vehicle_speed;  // km/h
	float           yaw_rate;       // deg/s
};

// File name timestamps are in units of 10 ns
constexpr double g_timestamp_to_sec = 1e-8;

void printUsage(const char* program) {
	std::cout << "Usage: " << program << " [options]\n"
	          << "  --data-root <dir>     OpenLane root directory (default: /data/openlane)\n"
	          << "  --split <name>        training | validation (default: validation)\n"
	          << "  --output <dir>        Output directory for predictions (default: output)\n"
	          << "  --segment <name>      Run a single segment\n"
	          << "  --max-segments <n>    Limit the number of segments\n"
	          << "  --intensity <bg|rg>   Intensity image channels: (B+G)/2 or (R+G)/2 (default: rg)\n"
	          << "  --lane-reference <r>  Output curve position: inner (marking inner edge) or center (default: center)\n"
	          << "  --output-gate <on|off> Report lanes the output gate finds likely wrong with quality 1 (default: on)\n"
	          << "  --promote <on|off>    Report lanes held back by the score lag, the kalman init frame or the smoothed view range when the held-back lane model finds them likely correct (default: on)\n"
	          << "  --line-fallback <m>   Replace fits beyond the curvature limit (inliers to 14 m or more, inlier ratio 0.95) by a line within this mean residual [m] (default: 0.1, 0: off)\n"
	          << "  --debug               Add the lane quality decision state to each prediction line\n"
	          << "  --visualize           Show debug window\n"
	          << "  --save-vis <dir>      Save debug images\n";
}

bool parseOptions(int argc, char** argv, Options& options) {
	for(int i = 1; i < argc; ++i) {
		std::string arg = argv[i];

		auto next = [&]() -> std::string {
			if(i + 1 >= argc) {
				throw std::runtime_error("missing value for " + arg);
			}

			return argv[++i];
		};

		if(arg == "--data-root") {
			options.data_root = next();
		} else if(arg == "--split") {
			options.split = next();
		} else if(arg == "--output") {
			options.output_dir = next();
		} else if(arg == "--segment") {
			options.segment = next();
		} else if(arg == "--max-segments") {
			options.max_segments = std::stoi(next());
		} else if(arg == "--intensity") {
			options.intensity = next();
		} else if(arg == "--lane-reference") {
			options.reference = next();
		} else if(arg == "--seed") {
			options.seed = static_cast<unsigned int>(std::stoul(next()));
		} else if(arg == "--output-gate") {
			const std::string value = next();
			if(value != "on" && value != "off") {
				throw std::runtime_error("output gate must be on or off");
			}
			options.output_gate = value == "on";
		} else if(arg == "--promote") {
			const std::string value = next();
			if(value != "on" && value != "off") {
				throw std::runtime_error("promote must be on or off");
			}
			options.promote = value == "on";
		} else if(arg == "--line-fallback") {
			options.line_fallback = std::stof(next());
		} else if(arg == "--debug") {
			options.debug = true;
		} else if(arg == "--visualize") {
			options.visualize = true;
		} else if(arg == "--save-vis") {
			options.save_vis_dir = next();
		} else if(arg == "-h" || arg == "--help") {
			printUsage(argv[0]);
			return false;
		} else {
			throw std::runtime_error("unknown option: " + arg);
		}
	}

	if(options.split != "training" && options.split != "validation") {
		throw std::runtime_error("split must be training or validation");
	}

	if(options.intensity != "bg" && options.intensity != "rg") {
		throw std::runtime_error("intensity must be bg or rg");
	}

	if(options.reference != "inner" && options.reference != "center") {
		throw std::runtime_error("lane reference must be inner or center");
	}

	return true;
}

fs::path labelDirectory(const Options& options) {
	if(options.split == "training") {
		return options.data_root / "lane3d_1000_training" / "training";
	}

	return options.data_root / "lane3d_1000_validation_test" / "validation";
}

fs::path imageDirectory(const Options& options) {
	return options.data_root / "images" / "images" / options.split;
}

template <int Rows, int Cols>
Eigen::Matrix<float, Rows, Cols> toMatrix(const nlohmann::json& node) {
	Eigen::Matrix<float, Rows, Cols> matrix;

	for(int i = 0; i < Rows; ++i) {
		for(int j = 0; j < Cols; ++j) {
			matrix(i, j) = node[i][j].get<float>();
		}
	}

	return matrix;
}

nlohmann::json loadJson(const fs::path& path) {
	std::ifstream file(path);

	return nlohmann::json::parse(file);
}

float wrapAngle(float angle) {
	return std::atan2(std::sin(angle), std::cos(angle));
}

// Estimate the vehicle speed and yaw rate from consecutive poses
void computeEgoMotion(std::vector<Frame>& frames) {
	const int num_frames = frames.size();

	for(int i = 0; i < num_frames; ++i) {
		// Forward difference for the first frame, backward difference for the others
		int i0 = (i == 0) ? 0 : i - 1;
		int i1 = (i == 0) ? std::min(1, num_frames - 1) : i;

		if(i0 == i1) {
			frames[i].vehicle_speed = 0.0f;
			frames[i].yaw_rate      = 0.0f;
			continue;
		}

		double dt = (std::stod(frames[i1].timestamp) - std::stod(frames[i0].timestamp)) * g_timestamp_to_sec;

		const Eigen::Matrix4f& p0 = frames[i0].pose;
		const Eigen::Matrix4f& p1 = frames[i1].pose;

		float dx = p1(0, 3) - p0(0, 3);
		float dy = p1(1, 3) - p0(1, 3);

		float yaw0 = std::atan2(p0(1, 0), p0(0, 0));
		float yaw1 = std::atan2(p1(1, 0), p1(0, 0));

		frames[i].vehicle_speed = static_cast<float>(std::hypot(dx, dy) / dt * 3.6);
		frames[i].yaw_rate      = static_cast<float>(wrapAngle(yaw1 - yaw0) / dt * 180.0 / M_PI);
	}
}

nlohmann::json toJson(const egolane::LaneResult& result) {
	nlohmann::json left;
	left["curve"]      = result.left_curve_;
	left["view_range"] = result.left_view_range_;
	left["quality"]    = result.left_quality_;
	left["type"]       = result.left_type_;
	left["color"]      = result.left_color_;
	left["dual"]         = result.left_dual_;
	left["marker_width"] = result.left_marker_width_;

	nlohmann::json right;
	right["curve"]      = result.right_curve_;
	right["view_range"] = result.right_view_range_;
	right["quality"]    = result.right_quality_;
	right["type"]       = result.right_type_;
	right["color"]      = result.right_color_;
	right["dual"]         = result.right_dual_;
	right["marker_width"] = result.right_marker_width_;

	return {{"left", left}, {"right", right}};
}

nlohmann::json toJson(const egolane::LaneQualityDebug& side) {
	return {{"valid", side.valid_flag},
	        {"invalid_reason", side.invalid_reason},
	        {"solid_no_feature", side.solid_no_feature},
	        {"num_lane_feature", side.num_lane_feature},
	        {"num_inner_feature", side.num_inner_feature},
	        {"num_detected_feature", side.num_detected_feature},
	        {"num_inliers", side.num_inlier_points},
	        {"inlier_ratio", side.inlier_ratio},
	        {"view_range", side.view_range},
	        {"prediction_error", side.prediction_error},
	        {"raw_score", side.raw_score},
	        {"score", side.score},
	        {"track_curve", side.track_curve},
	        {"track_roi_width", side.track_roi_width},
	        {"roi_corrected", side.roi_corrected},
	        {"band", {{"n", side.band.num_samples},
	                  {"inner", side.band.inner},
	                  {"outer", side.band.outer},
	                  {"inner_std", side.band.inner_std},
	                  {"outer_std", side.band.outer_std},
	                  {"inner_saturation", side.band.inner_saturation},
	                  {"outer_saturation", side.band.outer_saturation}}},
	        {"wrong_probability", side.wrong_probability},
	        {"gate_curve", side.gate_curve},
	        {"held", side.held},
	        {"promote_probability", side.promote_probability},
	        {"promoted", side.promoted},
	        {"line_fallback", side.line_fallback},
	        {"type", {{"raw", side.type_stats.raw_type},
	                  {"rows", side.type_stats.rows},
	                  {"on_curve", side.type_stats.on_curve},
	                  {"on_curve_far", side.type_stats.on_curve_far},
	                  {"near_curve", side.type_stats.near_curve},
	                  {"in_range", side.type_stats.in_range},
	                  {"max_x", side.type_stats.max_x},
	                  {"history", side.type_stats.history_size},
	                  {"dotted_votes", side.type_stats.dotted_votes},
	                  {"rows_selected", side.type_stats.rows_selected},
	                  {"rows_inner", side.type_stats.rows_inner},
	                  {"rows_all", side.type_stats.rows_all}}}};
}

nlohmann::json toJson(const egolane::LaneDebug& debug) {
	return {{"speed_gate", debug.speed_gate},
	        {"start_detection", debug.start_lane_detection},
	        {"state", debug.detection_state},
	        {"detection_mode", debug.detection_mode},
	        {"redetected", debug.redetected},
	        {"moved_inward", debug.moved_inward},
	        {"detection_roi", {debug.detection_roi[0], debug.detection_roi[1]}},
	        {"candidates", {debug.candidates[0], debug.candidates[1]}},
	        {"lane_change", debug.lane_change_flag},
	        {"tar_seam", debug.tar_seam_area_flag},
	        {"parallel", debug.parallel_flag},
	        {"left", toJson(debug.left)},
	        {"right", toJson(debug.right)}};
}

void runSegment(const Options& options, const std::string& segment) {
	const fs::path label_dir = labelDirectory(options) / segment;
	const fs::path image_dir = imageDirectory(options) / segment;

	std::vector<Frame> frames;

	for(const auto& entry : fs::directory_iterator(label_dir)) {
		if(entry.path().extension() != ".json") {
			continue;
		}

		Frame frame;
		frame.timestamp  = entry.path().stem().string();
		frame.label_path = entry.path();
		frame.image_path = image_dir / (frame.timestamp + ".jpg");

		frames.push_back(frame);
	}

	std::sort(frames.begin(), frames.end(), [](const Frame& a, const Frame& b) { return a.timestamp < b.timestamp; });

	if(frames.empty()) {
		std::cerr << "No labels in " << label_dir << std::endl;
		return;
	}

	// Calibration is constant within a segment
	nlohmann::json first_label = loadJson(frames.front().label_path);

	Eigen::Matrix3f intrinsic = toMatrix<3, 3>(first_label["intrinsic"]);
	Eigen::Matrix4f extrinsic = toMatrix<4, 4>(first_label["extrinsic"]);

	for(auto& frame : frames) {
		frame.pose = toMatrix<4, 4>(loadJson(frame.label_path)["pose"]);
	}

	computeEgoMotion(frames);

	egolane::LaneDetector detector(intrinsic, extrinsic);

	const bool draw = options.visualize || !options.save_vis_dir.empty();

	detector.setVisualization(draw);
	detector.setRandomSeed(options.seed);
	detector.setOutputGate(options.output_gate);
	detector.setPromotion(options.promote);
	detector.setLineFallback(options.line_fallback);
	detector.setLaneReference(options.reference == "inner" ? egolane::LaneReference::kInnerEdge : egolane::LaneReference::kMarkingCenter);
	detector.setIntensityChannels(options.intensity == "rg" ? egolane::IntensityChannels::kRedGreen : egolane::IntensityChannels::kBlueGreen);

	fs::create_directories(options.output_dir / options.split);

	if(!options.save_vis_dir.empty()) {
		fs::create_directories(options.save_vis_dir / segment);
	}

	std::ofstream output(options.output_dir / options.split / (segment + ".jsonl"));

	double total_ms = 0.0;

	for(const auto& frame : frames) {
		cv::Mat image = cv::imread(frame.image_path.string(), cv::IMREAD_COLOR);

		if(image.empty()) {
			std::cerr << "Failed to read " << frame.image_path << std::endl;
			continue;
		}

		if(image.cols != g_image_width || image.rows != g_image_height) {
			cv::resize(image, image, cv::Size(g_image_width, g_image_height));
		}

		auto start = std::chrono::steady_clock::now();

		detector.run(image, frame.vehicle_speed, frame.yaw_rate);

		total_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

		nlohmann::json line = toJson(detector.getResult());
		line["timestamp"]     = frame.timestamp;
		line["file_path"]     = options.split + "/" + segment + "/" + frame.timestamp + ".jpg";
		line["vehicle_speed"] = frame.vehicle_speed;
		line["yaw_rate"]      = frame.yaw_rate;

		if(options.debug) {
			line["debug"] = toJson(detector.getDebug());
		}

		output << line.dump() << "\n";

		if(draw && !detector.getDebugImage().empty()) {
			if(!options.save_vis_dir.empty()) {
				cv::imwrite((options.save_vis_dir / segment / (frame.timestamp + ".jpg")).string(), detector.getDebugImage());
			}

			if(options.visualize) {
				cv::imshow("ego lane", detector.getDebugImage());
				cv::waitKey(1);
			}
		}
	}

	std::cout << segment << ": " << frames.size() << " frames, " << total_ms / frames.size() << " ms/frame" << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
	Options options;

	try {
		if(!parseOptions(argc, argv, options)) {
			return 0;
		}
	} catch(const std::exception& e) {
		std::cerr << e.what() << std::endl;
		printUsage(argv[0]);
		return 1;
	}

	std::vector<std::string> segments;

	if(!options.segment.empty()) {
		segments.push_back(options.segment);
	} else {
		for(const auto& entry : fs::directory_iterator(labelDirectory(options))) {
			if(entry.is_directory()) {
				segments.push_back(entry.path().filename().string());
			}
		}

		std::sort(segments.begin(), segments.end());
	}

	if(options.max_segments > 0 && static_cast<int>(segments.size()) > options.max_segments) {
		segments.resize(options.max_segments);
	}

	for(const auto& segment : segments) {
		runSegment(options, segment);
	}

	return 0;
}
