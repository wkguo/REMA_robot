// ROS 2 port of serl_franka_controllers.
// Original reference:
//   https://github.com/rail-berkeley/serl_franka_controllers
//   https://github.com/frankaemika/franka_ros/blob/develop/franka_example_controllers/src/joint_position_example_controller.cpp

#include <serl_franka_controllers_ros2/joint_position_controller.hpp>

#include <algorithm>
#include <cmath>
#include <string>

namespace serl_franka_controllers_ros2 {

CallbackReturn JointPositionController::on_init() {
  try {
    auto_declare<std::string>("robot_type", "fr3");
    auto_declare<std::string>("arm_prefix", "");
    auto_declare<std::vector<double>>("target_joint_positions", std::vector<double>(7, 0.0));
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_node()->get_logger(), "Exception during init: %s", e.what());
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn JointPositionController::on_configure(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  robot_type_ = get_node()->get_parameter("robot_type").as_string();
  arm_prefix_ = get_node()->get_parameter("arm_prefix").as_string();
  arm_prefix_ = arm_prefix_.empty() ? "" : arm_prefix_ + "_";

  auto target = get_node()->get_parameter("target_joint_positions").as_double_array();
  if (target.size() != 7) {
    RCLCPP_ERROR(get_node()->get_logger(),
                 "target_joint_positions must have 7 elements, got %zu", target.size());
    return CallbackReturn::ERROR;
  }
  std::array<double, 7> target_pose{};
  for (size_t i = 0; i < 7; ++i) {
    target_pose[i] = target[i];
  }
  target_pose_buffer_.initRT(target_pose);

  param_callback_handle_ = get_node()->add_on_set_parameters_callback(
      std::bind(&JointPositionController::onParameterChange, this, std::placeholders::_1));

  RCLCPP_INFO(get_node()->get_logger(), "JointPositionController configured");
  return CallbackReturn::SUCCESS;
}

CallbackReturn JointPositionController::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  // Read initial joint positions from state interfaces
  for (int i = 0; i < num_joints; ++i) {
    initial_pose_[i] = state_interfaces_.at(i).get_value();
    command_interfaces_[i].set_value(initial_pose_[i]);
  }
  elapsed_time_ = 0.0;
  first_update_after_activation_ = true;

  RCLCPP_INFO(get_node()->get_logger(), "JointPositionController activated, moving to target");
  return CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
JointPositionController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_prefix_ + robot_type_ + "_joint" + std::to_string(i) + "/position");
  }
  return config;
}

controller_interface::InterfaceConfiguration
JointPositionController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(
        arm_prefix_ + robot_type_ + "_joint" + std::to_string(i) + "/position");
  }
  return config;
}

controller_interface::return_type JointPositionController::update(
    const rclcpp::Time& /*time*/,
    const rclcpp::Duration& period) {
  const auto* target_pose = target_pose_buffer_.readFromRT();

  if (first_update_after_activation_) {
    for (int i = 0; i < num_joints; ++i) {
      command_interfaces_[i].set_value(initial_pose_[i]);
    }
    first_update_after_activation_ = false;
    return controller_interface::return_type::OK;
  }

  elapsed_time_ = std::min(elapsed_time_ + period.seconds(), kMotionDurationSec);
  const double progress = std::clamp(elapsed_time_ / kMotionDurationSec, 0.0, 1.0);
  const double blend = quinticBlend(progress);

  for (int i = 0; i < num_joints; ++i) {
    const double cmd = initial_pose_[i] + blend * ((*target_pose)[i] - initial_pose_[i]);
    command_interfaces_[i].set_value(cmd);
  }

  return controller_interface::return_type::OK;
}

rcl_interfaces::msg::SetParametersResult JointPositionController::onParameterChange(
    const std::vector<rclcpp::Parameter>& parameters) {
  rcl_interfaces::msg::SetParametersResult result;
  result.successful = true;

  for (const auto& parameter : parameters) {
    if (parameter.get_name() != "target_joint_positions") {
      continue;
    }

    const auto target = parameter.as_double_array();
    if (target.size() != num_joints) {
      result.successful = false;
      result.reason = "target_joint_positions must contain exactly 7 elements";
      return result;
    }

    std::array<double, 7> target_pose{};
    for (int i = 0; i < num_joints; ++i) {
      target_pose[i] = target[i];
    }
    target_pose_buffer_.writeFromNonRT(target_pose);
  }

  return result;
}

double JointPositionController::quinticBlend(double progress) {
  return progress * progress * progress *
         (progress * (progress * 6.0 - 15.0) + 10.0);
}

}  // namespace serl_franka_controllers_ros2

#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(serl_franka_controllers_ros2::JointPositionController,
                       controller_interface::ControllerInterface)
