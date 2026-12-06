#include <opencv2/opencv.hpp>

#include "recognize_lane_color.h"

namespace egolane {
LaneColorRecognizer::LaneColorRecognizer() {
}

LaneColorRecognizer::~LaneColorRecognizer() {
}

void LaneColorRecognizer::convertYUV2MeanRGB(std::vector<unsigned char>& image_yuv, int x, int y, int image_width, int& r, int& g, int& b) {
	// Boundary check
	if(x > 2 && x < image_width - 3) {
		// Color space conversion (v, y1, u, y2)
		int y1 = image_yuv[(y * image_width + x) * 2 + 1];
		int y2 = image_yuv[(y * image_width + x) * 2 + 3];

		int u;
		int v;

		if((x % 2) == 0) {
			u = image_yuv[(y * image_width + x) * 2 + 2];
			v = image_yuv[(y * image_width + x) * 2];
		} else {
			u = image_yuv[(y * image_width + x) * 2];
			v = image_yuv[(y * image_width + x) * 2 - 2];
		}

		int c = static_cast<int>((y1 + y2) >> 1) - 16;
		int d = static_cast<int>(u - 128);
		int e = static_cast<int>(v - 128);

		r = std::min(std::max(static_cast<int>(298 * c + 409 * e + 128) >> 8, 0), 255);
		g = std::min(std::max(static_cast<int>(298 * c - 100 * d - 208 * e + 128) >> 8, 0), 255);
		b = std::min(std::max(static_cast<int>(298 * c + 516 * d + 128) >> 8, 0), 255);
	} else {
		r = 0;
		g = 0;
		b = 0;
	}
}

int LaneColorRecognizer::classifyFeatureColor(
    std::vector<unsigned char>& yuv_image_qvga,
    LaneFeature&                lane_feature,
    int                         position) {
	std::vector<int> sum_road(3, 0);
	std::vector<int> sum_feature(3, 0);

	int length = std::min(lane_feature.length_line_, color_recognition_max_pixel_length_);

	std::vector<float> feature(3);

	// 0: white, 1: yellow, 2: blue
	int color = 0;

	// For each edge pixel
	for(int index_j = 0; index_j < length; ++index_j) {
		// For r, g, and b color channel, sample rgb values
		int x = lane_feature.point_x_[index_j];
		int y = lane_feature.point_y_[index_j];

		int r;
		int g;
		int b;

		// If left lane
		if(position == 0) {
			// Color space conversion (v, y1, u, y2)
			if(lane_feature.roi_ == 0) {
				convertYUV2MeanRGB(yuv_image_qvga, x + 1, y, g_image_quarter_width, r, g, b);

				sum_road[0] += static_cast<int>(r);
				sum_road[1] += static_cast<int>(g);
				sum_road[2] += static_cast<int>(b);

				convertYUV2MeanRGB(yuv_image_qvga, x - 2, y, g_image_quarter_width, r, g, b);

				sum_feature[0] += static_cast<int>(r);
				sum_feature[1] += static_cast<int>(g);
				sum_feature[2] += static_cast<int>(b);
			}

			// If right lane
		} else {
			// Color space conversion (v, y1, u, y2)
			if(lane_feature.roi_ == 0) {
				convertYUV2MeanRGB(yuv_image_qvga, x + 1, y, g_image_quarter_width, r, g, b);

				sum_feature[0] += static_cast<int>(r);
				sum_feature[1] += static_cast<int>(g);
				sum_feature[2] += static_cast<int>(b);

				convertYUV2MeanRGB(yuv_image_qvga, x - 2, y, g_image_quarter_width, r, g, b);

				sum_road[0] += static_cast<int>(r);
				sum_road[1] += static_cast<int>(g);
				sum_road[2] += static_cast<int>(b);
			}
		}
	}

	// Compute the difference between r, g, and b colors of road and lane feature
	for(int index_j = 0; index_j < 3; ++index_j) {
		feature[index_j] = (sum_feature[index_j] - sum_road[index_j]) / static_cast<float>(length);
	}

	// Color classification
	float dot_product1 = 0.0f;
	float dot_product2 = 0.0f;

	for(int index_j = 0; index_j < 3; ++index_j) {
		dot_product1 += yellow_weight_[index_j] * feature[index_j];
		dot_product2 += blue_weight_[index_j] * feature[index_j];
	}

	if(dot_product1 >= yellow_threshold_) {
		color = feature_color_yellow_;
	} else if(dot_product2 >= blue_threshold_) {
		color = feature_color_blue_;
	} else {
		color = feature_color_white_;
	}

	return color;
}

void LaneColorRecognizer::recognizeLaneMarkerColors(
    std::vector<unsigned char>& yuv_image_qvga,
    std::vector<LaneFeature>&   left_lane_feature,
    std::vector<LaneFeature>&   right_lane_feature) {
	int num_left_lane_feature  = left_lane_feature.size();
	int num_right_lane_feature = right_lane_feature.size();

	for(int index_i = 0; index_i < num_left_lane_feature; ++index_i) {
		if(left_lane_feature[index_i].length_line_ > 0) {
			left_lane_feature[index_i].color_ = classifyFeatureColor(yuv_image_qvga, left_lane_feature[index_i], 0);
		} else {
			left_lane_feature[index_i].color_ = feature_color_unknown_;
		}
	}

	for(int index_i = 0; index_i < num_right_lane_feature; ++index_i) {
		if(right_lane_feature[index_i].length_line_ > 0) {
			right_lane_feature[index_i].color_ = classifyFeatureColor(yuv_image_qvga, right_lane_feature[index_i], 1);
		} else {
			right_lane_feature[index_i].color_ = feature_color_unknown_;
		}
	}

#ifdef DEBUG_DRAW

	cv::Mat image = cv::Mat::zeros(g_image_quarter_height, g_image_quarter_width, CV_8UC3);

	for(int i = 0; i < num_left_lane_feature; ++i) {
		if(left_lane_feature[i].length_line_ == 0) {
			continue;
		}

		for(int j = 1; j < left_lane_feature[i].length_line_; ++j) {
			int x;
			int y;
			int x0;
			int y0;

			if(left_lane_feature[i].roi_ == 0) {
				x  = left_lane_feature[i].point_x_[j];
				y  = left_lane_feature[i].point_y_[j];
				x0 = left_lane_feature[i].point_x_[j - 1];
				y0 = left_lane_feature[i].point_y_[j - 1];
			}

			if(left_lane_feature[i].color_ == feature_color_white_) {
				cv::line(image, cv::Point(x0, y0), cv::Point(x, y), CV_RGB(255, 255, 255), 2);
			} else if(left_lane_feature[i].color_ == feature_color_yellow_) {
				cv::line(image, cv::Point(x0, y0), cv::Point(x, y), CV_RGB(255, 255, 0), 2);
			} else {
				cv::line(image, cv::Point(x0, y0), cv::Point(x, y), CV_RGB(0, 0, 255), 2);
			}
		}
	}

	for(int i = 0; i < num_right_lane_feature; ++i) {
		for(int j = 1; j < right_lane_feature[i].length_line_; ++j) {
			int x;
			int y;
			int x0;
			int y0;

			if(right_lane_feature[i].roi_ == 0) {
				x  = right_lane_feature[i].point_x_[j];
				y  = right_lane_feature[i].point_y_[j];
				x0 = right_lane_feature[i].point_x_[j - 1];
				y0 = right_lane_feature[i].point_y_[j - 1];
			}

			if(right_lane_feature[i].color_ == feature_color_white_) {
				cv::line(image, cv::Point(x0, y0), cv::Point(x, y), CV_RGB(255, 255, 255), 2);
			} else if(right_lane_feature[i].color_ == feature_color_yellow_) {
				cv::line(image, cv::Point(x0, y0), cv::Point(x, y), CV_RGB(255, 255, 0), 2);
			} else {
				cv::line(image, cv::Point(x0, y0), cv::Point(x, y), CV_RGB(0, 0, 255), 2);
			}
		}
	}

	cv::imshow("color_recog", image);

#endif
}

int LaneColorRecognizer::recognizeLaneColor(std::vector<LaneFeature>& lane_feature, int position, int quality) {
	int num_lane_feature = lane_feature.size();

	int sum_white_feature_length  = 0;
	int sum_yellow_feature_length = 0;
	int sum_blue_feature_length   = 0;
	int lane_color                = 0;

	const int max_count = 5;

	for(int index_i = 0; index_i < num_lane_feature; ++index_i) {
		if(lane_feature[index_i].roi_ > 0) {
			continue;
		}

		if(lane_feature[index_i].color_ == feature_color_white_) {
			sum_white_feature_length += lane_feature[index_i].length_line_;
		} else if(lane_feature[index_i].color_ == feature_color_yellow_) {
			sum_yellow_feature_length += lane_feature[index_i].length_line_;
		} else if(lane_feature[index_i].color_ == feature_color_blue_) {
			sum_blue_feature_length += lane_feature[index_i].length_line_;
		}
	}

	int lane_color_count_white;
	int lane_color_count_yellow;
	int lane_color_count_blue;

	if(position == 0) {
		lane_color_count_white  = left_lane_color_count_white_;
		lane_color_count_yellow = left_lane_color_count_yellow_;
		lane_color_count_blue   = left_lane_color_count_blue_;
	} else {
		lane_color_count_white  = right_lane_color_count_white_;
		lane_color_count_yellow = right_lane_color_count_yellow_;
		lane_color_count_blue   = right_lane_color_count_blue_;
	}

	if(quality <= 1) {
		lane_color_count_white  = 0;
		lane_color_count_yellow = 0;
		lane_color_count_blue   = 0;
	}

	if(sum_white_feature_length > sum_yellow_feature_length && sum_white_feature_length > sum_blue_feature_length) {
		lane_color_count_white  = std::min(lane_color_count_white + 1, max_count);
		lane_color_count_yellow = std::max(lane_color_count_yellow - 1, 0);
		lane_color_count_blue   = std::max(lane_color_count_blue - 1, 0);
	} else if(sum_yellow_feature_length > sum_white_feature_length && sum_yellow_feature_length > sum_blue_feature_length) {
		lane_color_count_white  = std::max(lane_color_count_white - 1, 0);
		lane_color_count_yellow = std::min(lane_color_count_yellow + 1, max_count);
		lane_color_count_blue   = std::max(lane_color_count_blue - 1, 0);
	} else if(sum_blue_feature_length > sum_white_feature_length && sum_blue_feature_length > sum_yellow_feature_length) {
		lane_color_count_white  = std::max(lane_color_count_white - 1, 0);
		lane_color_count_yellow = std::max(lane_color_count_yellow - 1, 0);
		lane_color_count_blue   = std::min(lane_color_count_blue + 1, max_count);
	} else {
		lane_color_count_white  = std::max(lane_color_count_white - 1, 0);
		lane_color_count_yellow = std::max(lane_color_count_yellow - 1, 0);
		lane_color_count_blue   = std::max(lane_color_count_blue - 1, 0);
	}

	if(lane_color_count_yellow > lane_color_count_white && lane_color_count_yellow > lane_color_count_blue) {
		lane_color = feature_color_yellow_;
	} else if(lane_color_count_blue > lane_color_count_white && lane_color_count_blue > lane_color_count_yellow) {
		lane_color = feature_color_blue_;
	} else {
		lane_color = feature_color_white_;
	}

	if(position == 0) {
		left_lane_color_count_white_  = lane_color_count_white;
		left_lane_color_count_yellow_ = lane_color_count_yellow;
		left_lane_color_count_blue_   = lane_color_count_blue;
	} else {
		right_lane_color_count_white_  = lane_color_count_white;
		right_lane_color_count_yellow_ = lane_color_count_yellow;
		right_lane_color_count_blue_   = lane_color_count_blue;
	}

	return lane_color;
}

void LaneColorRecognizer::filterLaneFeatureByLaneColor(std::vector<LaneFeature>& lane_feature, int lane_color) {
	int num_lane_feature = lane_feature.size();

	// If lane is blue
	if(lane_color == feature_color_blue_) {
		for(int index_i = 0; index_i < num_lane_feature; ++index_i) {
			// Remove white features

			lane_feature[index_i].length_line_ = 0;
		}

		// If lane is yellow
	} else if(lane_color == feature_color_yellow_) {
		for(int index_i = 0; index_i < num_lane_feature; ++index_i) {
			// Remove blue features
			if(lane_feature[index_i].color_ == feature_color_blue_) {
				lane_feature[index_i].length_line_ = 0;
			}
		}
	}
}
}  // namespace egolane