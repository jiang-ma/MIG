std_msgs/Header header
geometry_msgs/Quaternion orientation
geometry_msgs/Vector3 angular_velocity
geometry_msgs/Vector3 linear_acceleration
bodyctrl_msgs/Euler euler
uint32 error

float64[3] angular_velocity_covariance
float64[3] orientation_covariance
float64[3] linear_acceleration_covariance

geometry_msgs/Vector3 position  # IMU位置
geometry_msgs/Vector3 linear_velocity  # 线性速度
