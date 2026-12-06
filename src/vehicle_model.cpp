#include <cmath>

#include "vehicle_model.h"

namespace egolane {
VehicleModel::VehicleModel() {
}

VehicleModel::~VehicleModel() {
}

void VehicleModel::computeVehicleEgomotion(float vehicle_speed, float yaw_rate, float time_step, float& dx, float& dy, float& vehicle_yaw_angle) {
	const float pi = M_PI;

	float vehicle_speed_mps = vehicle_speed / 3.6f;
	float yaw_rate_rps      = (yaw_rate * pi) / 180.0f;
	float vehicle_yaw       = yaw_rate_rps * time_step;

	dx                = vehicle_speed_mps * time_step * std::cos(vehicle_yaw);
	dy                = vehicle_speed_mps * time_step * std::sin(vehicle_yaw);
	vehicle_yaw_angle = vehicle_yaw;
}
}  // namespace egolane