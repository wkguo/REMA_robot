// ROS 2 port of serl_franka_controllers.
// Original: https://github.com/rail-berkeley/serl_franka_controllers

#pragma once

#include <array>
#include <string>
#include <vector>

#include <controller_interface/controller_interface.hpp>
#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <realtime_tools/realtime_buffer.hpp>

using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

namespace serl_franka_controllers_ros2 {

class JointPositionController : public controller_interface::ControllerInterface {
 public:
  [[nodiscard]] controller_interface::InterfaceConfiguration command_interface_configuration()
      const override;
  [[nodiscard]] controller_interface::InterfaceConfiguration state_interface_configuration()
      const override;
  controller_interface::return_type update(const rclcpp::Time& time,
                                           const rclcpp::Duration& period) override;
  CallbackReturn on_init() override;
  CallbackReturn on_configure(const rclcpp_lifecycle::State& previous_state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& previous_state) override;

 private:
  rcl_interfaces::msg::SetParametersResult onParameterChange(
      const std::vector<rclcpp::Parameter>& parameters);
  static double quinticBlend(double progress);

  std::string robot_type_;
  std::string arm_prefix_;
  static constexpr int num_joints = 7;
  static constexpr double kMotionDurationSec = 10.0;

  double elapsed_time_{0.0};
  std::array<double, 7> initial_pose_{};
  realtime_tools::RealtimeBuffer<std::array<double, 7>> target_pose_buffer_{
      std::array<double, 7>{}};
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_callback_handle_;
  bool first_update_after_activation_{true};
};

}  // namespace serl_franka_controllers_ros2
