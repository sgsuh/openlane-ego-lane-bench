#pragma once

#include <opencv2/opencv.hpp>

namespace egolane {
class ImagePreprocessor {
   public:
	ImagePreprocessor();
	virtual ~ImagePreprocessor();

	void resizeAllImage(cv::Mat& in_image);
	void convertBGR2Gray(cv::Mat& in_image, cv::Mat& gray_image);
	void convertBGR2YUV422(std::vector<unsigned char>& yuv_quarter);
	void convertYUV2Em(std::vector<unsigned char>& in_image, std::vector<unsigned char>& em_image, int start_line, int end_line);

	cv::Mat quarter_resized_image_;
	cv::Mat half_resized_image_;

   protected:
	void convertVYU2RGB(std::vector<unsigned char>& yuv_image, unsigned int index, int& r1, int& g1, int& b1);
	void convertVYUY2RGBRGB(std::vector<unsigned char>& yuv_image, unsigned int index, int& r1, int& g1, int& b1, int& r2, int& g2, int& b2);

	int findMedian(std::vector<unsigned int>& hist_coarse, std::vector<unsigned int>& hist_fine, int th, int depth_c, int depth_f);
};
}  // namespace egolane