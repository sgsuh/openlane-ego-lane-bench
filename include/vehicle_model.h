#pragma once

namespace egolane {
class VehicleModel {
   public:
	VehicleModel();

	virtual ~VehicleModel();

	void computeVehicleEgomotion(float vehicle_speed, float yaw_rate, float time_step, float& dx, float& dy, float& vehicle_yaw_angle);
};
}  // namespace egolane