#include <cmath>

#include "common.h"
#include "preprocess_image.h"

#define CLIP(x, min, max) std::min(std::max(min, x), max);

namespace egolane {
ImagePreprocessor::ImagePreprocessor() {
}

ImagePreprocessor::~ImagePreprocessor() {
}

void ImagePreprocessor::resizeAllImage(cv::Mat& in_image) {
	cv::resize(in_image, half_resized_image_, cv::Size(in_image.cols / 2, in_image.rows / 2));
	cv::resize(half_resized_image_, quarter_resized_image_, cv::Size(half_resized_image_.cols / 2, half_resized_image_.rows / 2));
}

void ImagePreprocessor::convertBGR2Gray(cv::Mat& in_image, cv::Mat& gray_image) {
	cv::cvtColor(in_image, gray_image, cv::COLOR_BGR2GRAY);
}

void ImagePreprocessor::convertBGR2YUV422(std::vector<unsigned char>& yuv_quarter) {
	// std::vector<unsigned char>& yuv_half) {
	for(int i = 0; i < quarter_resized_image_.rows; ++i) {
		unsigned int row_index = i * quarter_resized_image_.cols / 2;

		for(int j = 0; j < quarter_resized_image_.cols / 2; ++j) {
			// First pixel
			unsigned int index = (row_index + j) * 6;

			int r = static_cast<int>(quarter_resized_image_.data[index + 2]);
			int g = static_cast<int>(quarter_resized_image_.data[index + 1]);
			int b = static_cast<int>(quarter_resized_image_.data[index + 0]);

			int y1 = 66 * r + 129 * g + 25 * b;
			int u1 = -38 * r - 74 * g + 112 * b;
			int v1 = 112 * r - 94 * g - 18 * b;

			y1 = ((y1 + 128) >> 8) + 16;
			u1 = ((u1 + 128) >> 8) + 128;
			v1 = ((v1 + 128) >> 8) + 128;

			// Second pixel
			r = static_cast<int>(quarter_resized_image_.data[index + 5]);
			g = static_cast<int>(quarter_resized_image_.data[index + 4]);
			b = static_cast<int>(quarter_resized_image_.data[index + 3]);

			int y2 = 66 * r + 129 * g + 25 * b;
			int u2 = -38 * r - 84 * g + 112 * b;
			int v2 = 112 * r - 94 * g - 18 * b;

			y2 = ((y2 + 128) >> 8) + 16;
			u2 = ((u2 + 128) >> 8) + 128;
			v2 = ((v2 + 128) >> 8) + 128;

			// Assign to yuv422 image
			index = (row_index + j) * 4;

			yuv_quarter[index + 0] = (static_cast<unsigned char>(v1) + static_cast<unsigned char>(v2)) >> 1;
			yuv_quarter[index + 1] = static_cast<unsigned char>(y1);
			yuv_quarter[index + 2] = (static_cast<unsigned char>(u1) + static_cast<unsigned char>(u2)) >> 1;
			yuv_quarter[index + 3] = static_cast<unsigned char>(y2);
		}
	}
}

void ImagePreprocessor::convertVYU2RGB(std::vector<unsigned char>& yuv_image, unsigned int index, int& r1, int& g1, int& b1) {
	unsigned char v  = yuv_image[index + 0];
	unsigned char y1 = yuv_image[index + 1];
	unsigned char u  = yuv_image[index + 2];

	int c = static_cast<int>(y1) - 16;
	int d = static_cast<int>(u) - 128;
	int e = static_cast<int>(v) - 128;

	r1 = std::max(std::min((298 * c + 409 * e + 128) >> 8, 255), 0);
	g1 = std::max(std::min((298 * c - 100 * d - 208 * e + 128) >> 8, 255), 0);
	b1 = std::max(std::min((298 * c + 516 * d + 128) >> 8, 255), 0);
}

int ImagePreprocessor::findMedian(std::vector<unsigned int>& hist_coarse, std::vector<unsigned int>& hist_fine, int th, int depth_c, int depth_f) {
	unsigned int sum = 0;

	int k;
	for(k = 0; k < depth_c; ++k) {
		sum += hist_coarse[k];

		if(sum > th) {
			sum -= hist_coarse[k];

			break;
		}
	}

	for(k = (depth_f / depth_c) * k; k < depth_f; ++k) {
		sum += hist_fine[k];

		if(sum > th) {
			return k;
		}
	}

	return k;
}

void ImagePreprocessor::convertVYUY2RGBRGB(std::vector<unsigned char>& yuv_image, unsigned int index, int& r1, int& g1, int& b1, int& r2, int& g2, int& b2) {
	unsigned char v  = yuv_image[index + 0];
	unsigned char y1 = yuv_image[index + 1];
	unsigned char u  = yuv_image[index + 2];
	unsigned char y2 = yuv_image[index + 3];

	int c = static_cast<int>(y1) - 16;
	int d = static_cast<int>(u) - 128;
	int e = static_cast<int>(v) - 128;

	r1 = std::max(std::min((298 * c + 409 * e + 128) >> 8, 255), 0);
	g1 = std::max(std::min((298 * c - 100 * d - 208 * e + 128) >> 8, 255), 0);
	b1 = std::max(std::min((298 * c + 516 * d + 128) >> 8, 255), 0);

	c = static_cast<int>(y2) - 16;

	r2 = std::max(std::min((298 * c + 409 * e + 128) >> 8, 255), 0);
	g2 = std::max(std::min((298 * c - 100 * d - 208 * e + 128) >> 8, 255), 0);
	b2 = std::max(std::min((298 * c + 516 * d + 128) >> 8, 255), 0);
}

void ImagePreprocessor::convertYUV2Em(std::vector<unsigned char>& in_image, std::vector<unsigned char>& em_image, int start_line, int end_line) {
	const int depth_fine       = 64;
	const int shift_fine       = 2;
	const int depth_coarse     = 8;
	const int shift_coarse     = 5;
	const int max_radius       = 32;
	const int subsample_factor = 2;

	const int br_offset    = 64;
	const int br_gain      = 4;
	const int br_threshold = 12;
	const int b_threshold  = 5;
	const int l_threshold  = 8;
	const int l_gain       = 4;
	const int y_threshold  = 30;

	// Enhance yellow & blue
	int radius_buffer = 7;

	for(int i = (start_line >> 1) << 1; i < end_line; i += subsample_factor) {
		unsigned int row_index = i * quarter_resized_image_.cols;

		radius_buffer += 1;
		int radius = std::min((radius_buffer >> 1) << 1, max_radius);

		// Histogram initialize
		std::vector<unsigned int> br_hist_fine(depth_fine, 0);
		std::vector<unsigned int> br_hist_coarse(depth_coarse, 0);
		std::vector<unsigned int> b_hist_fine(depth_fine, 0);
		std::vector<unsigned int> b_hist_coarse(depth_coarse, 0);
		std::vector<unsigned int> l_hist_fine(depth_fine, 0);
		std::vector<unsigned int> l_hist_coarse(depth_coarse, 0);

		for(int k = 0; k <= (2 * radius); k += subsample_factor) {
			unsigned int index = 2 * (row_index + k);

			int r;
			int g;
			int b;

			convertVYU2RGB(in_image, index, r, g, b);

			int l  = in_image[index + 1];
			int br = std::min(std::max(b - r + br_offset, 0), 255);

			br_hist_fine[br >> shift_fine]++;
			br_hist_coarse[br >> shift_coarse]++;
			b_hist_fine[b >> shift_fine]++;
			b_hist_coarse[b >> shift_coarse]++;
			l_hist_fine[l >> shift_fine]++;
			l_hist_coarse[l >> shift_coarse]++;
		}

		// Find median
		int br_med = findMedian(br_hist_coarse, br_hist_fine, radius / subsample_factor + 1, depth_coarse, depth_fine) << shift_fine;
		int b_med  = findMedian(b_hist_coarse, b_hist_fine, radius / subsample_factor + 1, depth_coarse, depth_fine) << shift_fine;
		int l_med  = findMedian(l_hist_coarse, l_hist_fine, radius / subsample_factor + 1, depth_coarse, depth_fine) << shift_fine;

		int j;

		for(j = 0; j <= radius; j += subsample_factor) {
			unsigned int index = row_index + j;

			int r;
			int g;
			int b;
			int r2;
			int g2;
			int b2;

			convertVYUY2RGBRGB(in_image, 2 * index, r, g, b, r2, g2, b2);

			int l  = in_image[2 * index + 1];
			int l2 = in_image[2 * index + 3];
			int y  = (r + g) / 2;
			int y2 = (r2 + g2) / 2;

			int br   = std::min(std::max(b - r + br_offset, 0), 255);
			int d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			int d_b  = (b - b_med) > b_threshold;
			int d_l  = l_gain * std::max(l - l_med - l_threshold, 0);
			int d_y  = (l > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index] = static_cast<unsigned char>(std::min(y, 255));

			br   = std::min(std::max(b2 - r2 + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b2 - b_med) > b_threshold;
			d_l  = l_gain * std::max(l2 - l_med - l_threshold, 0);
			d_y  = (l2 > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y2 += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index + 1] = static_cast<unsigned char>(std::min(y2, 255));

			index = row_index + j + quarter_resized_image_.cols;

			convertVYUY2RGBRGB(in_image, 2 * index, r, g, b, r2, g2, b2);

			l  = in_image[2 * index + 1];
			l2 = in_image[2 * index + 3];
			y  = (r + g) / 2;
			y2 = (r2 + g2) / 2;

			br   = std::min(std::max(b - r + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b - b_med) > b_threshold;
			d_l  = l_gain * std::max(l - l_med - l_threshold, 0);
			d_y  = (l > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index] = static_cast<unsigned char>(std::min(y, 255));

			br   = std::min(std::max(b2 - r2 + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b2 - b_med) > b_threshold;
			d_l  = l_gain * std::max(l2 - l_med - l_threshold, 0);
			d_y  = (l2 > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y2 += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index + 1] = static_cast<unsigned char>(std::min(y2, 255));
		}

		// Histogram update
		for(; j < (quarter_resized_image_.cols - radius); j += subsample_factor) {
			// Fill out the right most pixel
			unsigned int index = 2 * (row_index + j - radius - subsample_factor);

			int r;
			int g;
			int b;

			convertVYU2RGB(in_image, index, r, g, b);

			int l  = in_image[index + 1];
			int br = std::min(std::max(b - r + br_offset, 0), 255);

			br_hist_fine[br >> shift_fine]--;
			br_hist_coarse[br >> shift_coarse]--;

			int br_hist_out = (br >> shift_fine) << shift_fine;

			b_hist_fine[b >> shift_fine]--;
			b_hist_coarse[b >> shift_coarse]--;

			int b_hist_out = (b >> shift_fine) << shift_fine;

			l_hist_fine[l >> shift_fine]--;
			l_hist_coarse[l >> shift_coarse]--;

			int l_hist_out = (l >> shift_fine) << shift_fine;

			// Fill in the left most pixel
			index = 2 * (row_index + j + radius);

			convertVYU2RGB(in_image, index, r, g, b);

			l  = in_image[index + 1];
			br = std::min(std::max(b - r + br_offset, 0), 255);

			br_hist_fine[br >> shift_fine]++;
			br_hist_coarse[br >> shift_coarse]++;

			int br_hist_in = (br >> shift_fine) << shift_fine;

			b_hist_fine[b >> shift_fine]++;
			b_hist_coarse[b >> shift_coarse]++;

			int b_hist_in = (b >> shift_fine) << shift_fine;

			l_hist_fine[l >> shift_fine]++;
			l_hist_coarse[l >> shift_coarse]++;

			int l_hist_in = (l >> shift_fine) << shift_fine;

			// Find median
			if((static_cast<int>(br_hist_in) - br_med) * (static_cast<int>(br_hist_out) - br_med) <= 0 && static_cast<int>(br_hist_in) != br_med) {
				br_med = static_cast<int>(findMedian(br_hist_coarse, br_hist_fine, radius / subsample_factor + 1, depth_coarse, depth_fine) << shift_fine);
			}

			if((static_cast<int>(b_hist_in) - b_med) * (static_cast<int>(b_hist_out) - b_med) <= 0 && static_cast<int>(b_hist_in) != b_med) {
				b_med = static_cast<int>(findMedian(b_hist_coarse, b_hist_fine, radius / subsample_factor + 1, depth_coarse, depth_fine) << shift_fine);
			}

			if((static_cast<int>(l_hist_in) - l_med) * (static_cast<int>(l_hist_out) - l_med) <= 0 && static_cast<int>(l_hist_in) != l_med) {
				l_med = static_cast<int>(findMedian(l_hist_coarse, l_hist_fine, radius / subsample_factor + 1, depth_coarse, depth_fine) << shift_fine);
			}

			index = row_index + j;

			int r2;
			int g2;
			int b2;

			convertVYUY2RGBRGB(in_image, 2 * index, r, g, b, r2, g2, b2);

			l      = in_image[2 * index + 1];
			int l2 = in_image[2 * index + 3];
			int y  = (r + g) / 2;
			int y2 = (r2 + g2) / 2;

			br       = std::min(std::max(b - r + br_offset, 0), 255);
			int d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			int d_b  = (b - b_med) > b_threshold;
			int d_l  = l_gain * std::max(l - l_med - l_threshold, 0);
			int d_y  = (l > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index] = static_cast<unsigned char>(std::min(y, 255));

			br   = std::min(std::max(b2 - r2 + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b2 - b_med) > b_threshold;
			d_l  = l_gain * std::max(l2 - l_med - l_threshold, 0);
			d_y  = (l2 > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y2 += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index + 1] = static_cast<unsigned char>(std::min(y2, 255));

			index = row_index + j + quarter_resized_image_.cols;

			convertVYUY2RGBRGB(in_image, 2 * index, r, g, b, r2, g2, b2);

			l  = in_image[2 * index + 1];
			l2 = in_image[2 * index + 3];
			y  = (r + g) / 2;
			y2 = (r2 + g2) / 2;

			br   = std::min(std::max(b - r + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b - b_med) > b_threshold;
			d_l  = l_gain * std::max(l - l_med - l_threshold, 0);
			d_y  = (l > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index] = static_cast<unsigned char>(std::min(y, 255));

			br   = std::min(std::max(b2 - r2 + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b2 - b_med) > b_threshold;
			d_l  = l_gain * std::max(l2 - l_med - l_threshold, 0);
			d_y  = (l2 > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y2 += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index + 1] = static_cast<unsigned char>(std::min(y2, 255));
		}

		for(; j < quarter_resized_image_.cols; j += subsample_factor) {
			int index = row_index + j;

			int r;
			int g;
			int b;
			int r2;
			int g2;
			int b2;

			convertVYUY2RGBRGB(in_image, 2 * index, r, g, b, r2, g2, b2);

			int l  = in_image[2 * index + 1];
			int l2 = in_image[2 * index + 3];
			int y  = (r + g) / 2;
			int y2 = (r2 + g2) / 2;

			int br   = std::min(std::max(b - r + br_offset, 0), 255);
			int d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			int d_b  = (b - b_med) > b_threshold;
			int d_l  = l_gain * std::max(l - l_med - l_threshold, 0);
			int d_y  = (l > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index] = static_cast<unsigned char>(std::min(y, 255));

			br   = std::min(std::max(b2 - r2 + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b2 - b_med) > b_threshold;
			d_l  = l_gain * std::max(l2 - l_med - l_threshold, 0);
			d_y  = (l2 > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y2 += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index + 1] = static_cast<unsigned char>(std::min(y2, 255));

			index = row_index + j + quarter_resized_image_.cols;

			convertVYUY2RGBRGB(in_image, 2 * index, r, g, b, r2, g2, b2);

			l  = in_image[2 * index + 1];
			l2 = in_image[2 * index + 3];
			y  = (r + g) / 2;
			y2 = (r2 + g2) / 2;

			br   = std::min(std::max(b - r + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b - b_med) > b_threshold;
			d_l  = l_gain * std::max(l - l_med - l_threshold, 0);
			d_y  = (l > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index] = static_cast<unsigned char>(std::min(y, 255));

			br   = std::min(std::max(b2 - r2 + br_offset, 0), 255);
			d_br = br_gain * std::max(br - br_med - br_threshold, 0);
			d_b  = (b2 - b_med) > b_threshold;
			d_l  = l_gain * std::max(l2 - l_med - l_threshold, 0);
			d_y  = (l2 > l_med) * br_gain * std::max(br_med - br - y_threshold, 0);

			y2 += std::max(std::max(d_y, d_l), d_br * d_b);

			em_image[index + 1] = static_cast<unsigned char>(std::min(y2, 255));
		}
	}
}
}  // namespace egolane