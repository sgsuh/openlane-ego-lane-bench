#pragma once

#include <Eigen/Dense>
#include <array>

namespace egolane {
class KalmanFilter5x5 {
   public:
	KalmanFilter5x5();
	virtual ~KalmanFilter5x5();

	Eigen::MatrixXf a_ = Eigen::MatrixXf(5, 5);  // State transition matrix
	Eigen::MatrixXf h_ = Eigen::MatrixXf(5, 5);  // Measurement matrix
	Eigen::MatrixXf p_ = Eigen::MatrixXf(5, 5);  // Error convariance matrix
	Eigen::MatrixXf q_ = Eigen::MatrixXf(5, 5);  // Process noise covariance matrix
	Eigen::MatrixXf r_ = Eigen::MatrixXf(5, 5);  // Measurement noise covariance matrix
	Eigen::MatrixXf x_ = Eigen::MatrixXf(5, 1);  // State vector

	Eigen::MatrixXf xp_ = Eigen::MatrixXf(5, 1);  // Predicted state vector
	Eigen::MatrixXf pp_ = Eigen::MatrixXf(5, 5);  // Predicted noise covariance matrix
};
}  // namespace egolane