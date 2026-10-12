// ROS 2 port of serl_franka_controllers.
// Original reference:
//   https://github.com/rail-berkeley/serl_franka_controllers
//   https://github.com/frankaemika/franka_ros/blob/develop/franka_example_controllers/src/cartesian_impedance_example_controller.cpp

#include <serl_franka_controllers_ros2/cartesian_impedance_controller.hpp>
#include <serl_franka_controllers_ros2/pseudo_inversion.hpp>

#include <cmath>
#include <memory>
#include <string>

#include <Eigen/Dense>
#include <franka/robot_state.h>

namespace serl_franka_controllers_ros2 {

CallbackReturn CartesianImpedanceController::on_init() {
  try {
    auto_declare<std::string>("robot_type", "fr3");
    auto_declare<std::string>("arm_prefix", "");

    // Compliance parameters (same defaults as ROS1 dynamic_reconfigure)
    auto_declare<double>("translational_stiffness", 2000.0);
    auto_declare<double>("translational_damping", 89.0);
    auto_declare<double>("rotational_stiffness", 150.0);
    auto_declare<double>("rotational_damping", 7.0);
    auto_declare<double>("nullspace_stiffness", 0.2);
    auto_declare<double>("joint1_nullspace_stiffness", 100.0);

    auto_declare<double>("translational_clip_neg_x", 0.01);
    auto_declare<double>("translational_clip_neg_y", 0.01);
    auto_declare<double>("translational_clip_neg_z", 0.01);
    auto_declare<double>("translational_clip_x", 0.01);
    auto_declare<double>("translational_clip_y", 0.01);
    auto_declare<double>("translational_clip_z", 0.01);
    auto_declare<double>("rotational_clip_neg_x", 0.05);
    auto_declare<double>("rotational_clip_neg_y", 0.05);
    auto_declare<double>("rotational_clip_neg_z", 0.05);
    auto_declare<double>("rotational_clip_x", 0.05);
    auto_declare<double>("rotational_clip_y", 0.05);
    auto_declare<double>("rotational_clip_z", 0.05);

    auto_declare<double>("translational_Ki", 0.0);
    auto_declare<double>("rotational_Ki", 0.0);
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_node()->get_logger(), "Exception during init: %s", e.what());
    return CallbackReturn::ERROR;
  }
  return CallbackReturn::SUCCESS;
}

CallbackReturn CartesianImpedanceController::on_configure(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  // Read robot type and prefix
  robot_type_ = get_node()->get_parameter("robot_type").as_string();
  arm_prefix_ = get_node()->get_parameter("arm_prefix").as_string();
  arm_prefix_ = arm_prefix_.empty() ? "" : arm_prefix_ + "_";

  // Create FrankaRobotModel semantic component
  franka_robot_model_ = std::make_unique<franka_semantic_components::FrankaRobotModel>(
      franka_semantic_components::FrankaRobotModel(
          arm_prefix_ + robot_type_ + "/" + k_robot_model_interface_name,
          arm_prefix_ + robot_type_ + "/" + k_robot_state_interface_name));

  // Apply compliance parameters from config
  applyComplianceParams();

  // Register parameter change callback (replaces dynamic_reconfigure)
  param_callback_handle_ = get_node()->add_on_set_parameters_callback(
      std::bind(&CartesianImpedanceController::onParameterChange, this, std::placeholders::_1));

  // Zero Jacobian is published as 42 doubles in column-major order.
  jacobian_pub_ = get_node()->create_publisher<std_msgs::msg::Float64MultiArray>(
      "~/franka_jacobian", rclcpp::SystemDefaultsQoS());
  jacobian_publisher_ =
      std::make_shared<realtime_tools::RealtimePublisher<std_msgs::msg::Float64MultiArray>>(
          jacobian_pub_);

  // Create equilibrium pose subscriber
  sub_equilibrium_pose_ = get_node()->create_subscription<geometry_msgs::msg::PoseStamped>(
      "~/equilibrium_pose", rclcpp::SystemDefaultsQoS(),
      std::bind(&CartesianImpedanceController::equilibriumPoseCallback, this,
                std::placeholders::_1));

  // Initialize control state
  position_d_.setZero();
  orientation_d_.coeffs() << 0.0, 0.0, 0.0, 1.0;
  position_d_target_.setZero();
  orientation_d_target_.coeffs() << 0.0, 0.0, 0.0, 1.0;
  cartesian_stiffness_.setZero();
  cartesian_damping_.setZero();
  Ki_.setZero();
  Ki_target_.setZero();
  error_.setZero();
  error_i.setZero();
  last_tau_d_.setZero();
  q_d_nullspace_.setZero();
  initial_pose_set_ = false;

  RCLCPP_INFO(get_node()->get_logger(), "CartesianImpedanceController configured successfully");
  return CallbackReturn::SUCCESS;
}

CallbackReturn CartesianImpedanceController::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  // Assign state interfaces to FrankaRobotModel
  franka_robot_model_->assign_loaned_state_interfaces(state_interfaces_);

  // Read initial joint states
  updateJointStates();

  // Get initial end-effector pose from robot model
  std::array<double, 16> initial_pose = franka_robot_model_->getPoseMatrix(franka::Frame::kEndEffector);
  Eigen::Affine3d initial_transform(Eigen::Matrix4d::Map(initial_pose.data()));

  // Set equilibrium point to current state
  position_d_ = initial_transform.translation();
  orientation_d_ = Eigen::Quaterniond(initial_transform.linear());
  position_d_target_ = position_d_;
  orientation_d_target_ = orientation_d_;

  // Set nullspace configuration to initial q
  q_d_nullspace_ = q_;

  // Initialize last commanded torque to zero
  last_tau_d_.setZero();

  // Reset integral error
  error_i.setZero();
  error_.setZero();

  initial_pose_set_ = true;

  RCLCPP_INFO(get_node()->get_logger(), "CartesianImpedanceController activated");
  return CallbackReturn::SUCCESS;
}

CallbackReturn CartesianImpedanceController::on_deactivate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  franka_robot_model_->release_interfaces();
  return CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
CartesianImpedanceController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(arm_prefix_ + robot_type_ + "_joint" + std::to_string(i) + "/effort");
  }
  return config;
}

controller_interface::InterfaceConfiguration
CartesianImpedanceController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;

  // Joint state interfaces (position and velocity for each joint)
  for (int i = 1; i <= num_joints; ++i) {
    config.names.push_back(
        arm_prefix_ + robot_type_ + "_joint" + std::to_string(i) + "/position");
    config.names.push_back(
        arm_prefix_ + robot_type_ + "_joint" + std::to_string(i) + "/velocity");
  }

  // FrankaRobotModel state interfaces (robot_model and robot_state pointers)
  for (const auto& name : franka_robot_model_->get_state_interface_names()) {
    config.names.push_back(name);
  }

  return config;
}

controller_interface::return_type CartesianImpedanceController::update(
    const rclcpp::Time& /*time*/,
    const rclcpp::Duration& /*period*/) {
  // Read joint states from state interfaces
  updateJointStates();

  // Get Coriolis, Jacobian, and EE pose from robot model
  std::array<double, 7> coriolis_array = franka_robot_model_->getCoriolisForceVector();
  jacobian_array_ = franka_robot_model_->getZeroJacobian(franka::Frame::kEndEffector);
  std::array<double, 16> ee_pose = franka_robot_model_->getPoseMatrix(franka::Frame::kEndEffector);

  // Publish Jacobian
  publishZeroJacobian();

  // Map to Eigen
  Eigen::Map<Eigen::Matrix<double, 7, 1>> coriolis(coriolis_array.data());
  Eigen::Map<Eigen::Matrix<double, 6, 7>> jacobian(jacobian_array_.data());
  Eigen::Affine3d transform(Eigen::Matrix4d::Map(ee_pose.data()));
  Eigen::Vector3d position(transform.translation());
  Eigen::Quaterniond orientation(transform.linear());

  // Reset integral error if new equilibrium was received
  if (new_equilibrium_received_.exchange(false)) {
    error_i.setZero();
  }

  // Compute error to desired pose
  // Clip translational error
  error_.head(3) << position - position_d_;
  for (int i = 0; i < 3; i++) {
    error_(i) = std::min(std::max(error_(i), translational_clip_min_(i)),
                         translational_clip_max_(i));
  }

  // Orientation error
  if (orientation_d_.coeffs().dot(orientation.coeffs()) < 0.0) {
    orientation.coeffs() << -orientation.coeffs();
  }
  // "difference" quaternion
  Eigen::Quaterniond error_quaternion(orientation.inverse() * orientation_d_);
  error_.tail(3) << error_quaternion.x(), error_quaternion.y(), error_quaternion.z();
  // Transform to base frame
  error_.tail(3) << -transform.linear() * error_.tail(3);
  // Clip rotation error
  for (int i = 0; i < 3; i++) {
    error_(i + 3) = std::min(std::max(error_(i + 3), rotational_clip_min_(i)),
                             rotational_clip_max_(i));
  }

  // Update integral error (clamped)
  error_i.head(3) << (error_i.head(3) + error_.head(3)).cwiseMax(-0.1).cwiseMin(0.1);
  error_i.tail(3) << (error_i.tail(3) + error_.tail(3)).cwiseMax(-0.3).cwiseMin(0.3);

  // Compute control
  Eigen::VectorXd tau_task(7), tau_nullspace(7), tau_d(7);

  // Pseudoinverse for nullspace handling
  Eigen::MatrixXd jacobian_transpose_pinv;
  pseudoInverse(jacobian.transpose(), jacobian_transpose_pinv);

  // Task-space torque: tau = J^T * (-K*e - D*J*dq - Ki*integral(e))
  tau_task << jacobian.transpose() *
                  (-cartesian_stiffness_ * error_ -
                   cartesian_damping_ * (jacobian * dq_) -
                   Ki_ * error_i);

  // Nullspace torque
  Eigen::Matrix<double, 7, 1> dqe;
  Eigen::Matrix<double, 7, 1> qe;

  qe << q_d_nullspace_ - q_;
  qe.head(1) << qe.head(1) * joint1_nullspace_stiffness_;
  dqe << dq_;
  dqe.head(1) << dqe.head(1) * 2.0 * sqrt(joint1_nullspace_stiffness_);
  tau_nullspace << (Eigen::MatrixXd::Identity(7, 7) -
                    jacobian.transpose() * jacobian_transpose_pinv) *
                       (nullspace_stiffness_ * qe -
                        (2.0 * sqrt(nullspace_stiffness_)) * dqe);

  // Desired torque = task + nullspace + coriolis compensation
  tau_d << tau_task + tau_nullspace + coriolis;

  // Saturate torque rate to avoid discontinuities
  tau_d << saturateTorqueRate(tau_d, last_tau_d_);

  // Command torques
  for (int i = 0; i < num_joints; ++i) {
    command_interfaces_[i].set_value(tau_d(i));
  }

  // Save commanded torque for next cycle's rate limiting
  last_tau_d_ = tau_d;

  // Update filtered parameters (smooth transitions, alpha = 0.005)
  cartesian_stiffness_ =
      filter_params_ * cartesian_stiffness_target_ + (1.0 - filter_params_) * cartesian_stiffness_;
  cartesian_damping_ =
      filter_params_ * cartesian_damping_target_ + (1.0 - filter_params_) * cartesian_damping_;
  nullspace_stiffness_ =
      filter_params_ * nullspace_stiffness_target_ + (1.0 - filter_params_) * nullspace_stiffness_;
  joint1_nullspace_stiffness_ =
      filter_params_ * joint1_nullspace_stiffness_target_ +
      (1.0 - filter_params_) * joint1_nullspace_stiffness_;
  position_d_ = filter_params_ * position_d_target_ + (1.0 - filter_params_) * position_d_;
  orientation_d_ = orientation_d_.slerp(filter_params_, orientation_d_target_);
  Ki_ = filter_params_ * Ki_target_ + (1.0 - filter_params_) * Ki_;

  return controller_interface::return_type::OK;
}

void CartesianImpedanceController::updateJointStates() {
  for (int i = 0; i < num_joints; ++i) {
    const auto& position_interface = state_interfaces_.at(2 * i);
    const auto& velocity_interface = state_interfaces_.at(2 * i + 1);
    q_(i) = position_interface.get_value();
    dq_(i) = velocity_interface.get_value();
  }
}

void CartesianImpedanceController::publishZeroJacobian() {
  if (jacobian_publisher_ && jacobian_publisher_->trylock()) {
    jacobian_publisher_->msg_.data.resize(42);
    for (size_t i = 0; i < 42; i++) {
      jacobian_publisher_->msg_.data[i] = jacobian_array_[i];
    }
    jacobian_publisher_->unlockAndPublish();
  }
}

Eigen::Matrix<double, 7, 1> CartesianImpedanceController::saturateTorqueRate(
    const Eigen::Matrix<double, 7, 1>& tau_d_calculated,
    const Eigen::Matrix<double, 7, 1>& tau_J_d) {
  Eigen::Matrix<double, 7, 1> tau_d_saturated{};
  for (size_t i = 0; i < 7; i++) {
    double difference = tau_d_calculated[i] - tau_J_d[i];
    tau_d_saturated[i] =
        tau_J_d[i] + std::max(std::min(difference, delta_tau_max_), -delta_tau_max_);
  }
  return tau_d_saturated;
}

void CartesianImpedanceController::applyComplianceParams() {
  auto node = get_node();

  double ts = node->get_parameter("translational_stiffness").as_double();
  double td = node->get_parameter("translational_damping").as_double();
  double rs = node->get_parameter("rotational_stiffness").as_double();
  double rd = node->get_parameter("rotational_damping").as_double();

  cartesian_stiffness_target_.setIdentity();
  cartesian_stiffness_target_.topLeftCorner(3, 3) << ts * Eigen::Matrix3d::Identity();
  cartesian_stiffness_target_.bottomRightCorner(3, 3) << rs * Eigen::Matrix3d::Identity();

  cartesian_damping_target_.setIdentity();
  cartesian_damping_target_.topLeftCorner(3, 3) << td * Eigen::Matrix3d::Identity();
  cartesian_damping_target_.bottomRightCorner(3, 3) << rd * Eigen::Matrix3d::Identity();

  nullspace_stiffness_target_ = node->get_parameter("nullspace_stiffness").as_double();
  joint1_nullspace_stiffness_target_ = node->get_parameter("joint1_nullspace_stiffness").as_double();

  translational_clip_min_ << -node->get_parameter("translational_clip_neg_x").as_double(),
                             -node->get_parameter("translational_clip_neg_y").as_double(),
                             -node->get_parameter("translational_clip_neg_z").as_double();
  translational_clip_max_ << node->get_parameter("translational_clip_x").as_double(),
                             node->get_parameter("translational_clip_y").as_double(),
                             node->get_parameter("translational_clip_z").as_double();
  rotational_clip_min_ << -node->get_parameter("rotational_clip_neg_x").as_double(),
                          -node->get_parameter("rotational_clip_neg_y").as_double(),
                          -node->get_parameter("rotational_clip_neg_z").as_double();
  rotational_clip_max_ << node->get_parameter("rotational_clip_x").as_double(),
                          node->get_parameter("rotational_clip_y").as_double(),
                          node->get_parameter("rotational_clip_z").as_double();

  double t_ki = node->get_parameter("translational_Ki").as_double();
  double r_ki = node->get_parameter("rotational_Ki").as_double();
  Ki_target_.setIdentity();
  Ki_target_.topLeftCorner(3, 3) << t_ki * Eigen::Matrix3d::Identity();
  Ki_target_.bottomRightCorner(3, 3) << r_ki * Eigen::Matrix3d::Identity();
}

rcl_interfaces::msg::SetParametersResult CartesianImpedanceController::onParameterChange(
    const std::vector<rclcpp::Parameter>& parameters) {
  rcl_interfaces::msg::SetParametersResult result;
  result.successful = true;

  // Start from current targets and only overwrite fields present in this callback.
  double ts = cartesian_stiffness_target_(0, 0);
  double td = cartesian_damping_target_(0, 0);
  double rs = cartesian_stiffness_target_(3, 3);
  double rd = cartesian_damping_target_(3, 3);
  double t_ki = Ki_target_(0, 0);
  double r_ki = Ki_target_(3, 3);

  double nss = nullspace_stiffness_target_;
  double j1_nss = joint1_nullspace_stiffness_target_;

  double t_clip_neg_x = -translational_clip_min_(0);
  double t_clip_neg_y = -translational_clip_min_(1);
  double t_clip_neg_z = -translational_clip_min_(2);
  double t_clip_x = translational_clip_max_(0);
  double t_clip_y = translational_clip_max_(1);
  double t_clip_z = translational_clip_max_(2);

  double r_clip_neg_x = -rotational_clip_min_(0);
  double r_clip_neg_y = -rotational_clip_min_(1);
  double r_clip_neg_z = -rotational_clip_min_(2);
  double r_clip_x = rotational_clip_max_(0);
  double r_clip_y = rotational_clip_max_(1);
  double r_clip_z = rotational_clip_max_(2);

  auto get_param_double = [](const rclcpp::Parameter& param, double& out) {
    if (param.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) {
      out = param.as_double();
      return true;
    }
    if (param.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) {
      out = static_cast<double>(param.as_int());
      return true;
    }
    return false;
  };

  for (const auto& param : parameters) {
    const auto& name = param.get_name();
    double value = 0.0;

    if (name == "translational_stiffness") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_stiffness must be numeric";
        return result;
      }
      ts = value;
    } else if (name == "translational_damping") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_damping must be numeric";
        return result;
      }
      td = value;
    } else if (name == "rotational_stiffness") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_stiffness must be numeric";
        return result;
      }
      rs = value;
    } else if (name == "rotational_damping") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_damping must be numeric";
        return result;
      }
      rd = value;
    } else if (name == "nullspace_stiffness") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "nullspace_stiffness must be numeric";
        return result;
      }
      nss = value;
    } else if (name == "joint1_nullspace_stiffness") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "joint1_nullspace_stiffness must be numeric";
        return result;
      }
      j1_nss = value;
    } else if (name == "translational_clip_neg_x") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_clip_neg_x must be numeric";
        return result;
      }
      t_clip_neg_x = value;
    } else if (name == "translational_clip_neg_y") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_clip_neg_y must be numeric";
        return result;
      }
      t_clip_neg_y = value;
    } else if (name == "translational_clip_neg_z") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_clip_neg_z must be numeric";
        return result;
      }
      t_clip_neg_z = value;
    } else if (name == "translational_clip_x") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_clip_x must be numeric";
        return result;
      }
      t_clip_x = value;
    } else if (name == "translational_clip_y") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_clip_y must be numeric";
        return result;
      }
      t_clip_y = value;
    } else if (name == "translational_clip_z") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_clip_z must be numeric";
        return result;
      }
      t_clip_z = value;
    } else if (name == "rotational_clip_neg_x") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_clip_neg_x must be numeric";
        return result;
      }
      r_clip_neg_x = value;
    } else if (name == "rotational_clip_neg_y") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_clip_neg_y must be numeric";
        return result;
      }
      r_clip_neg_y = value;
    } else if (name == "rotational_clip_neg_z") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_clip_neg_z must be numeric";
        return result;
      }
      r_clip_neg_z = value;
    } else if (name == "rotational_clip_x") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_clip_x must be numeric";
        return result;
      }
      r_clip_x = value;
    } else if (name == "rotational_clip_y") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_clip_y must be numeric";
        return result;
      }
      r_clip_y = value;
    } else if (name == "rotational_clip_z") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_clip_z must be numeric";
        return result;
      }
      r_clip_z = value;
    } else if (name == "translational_Ki") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "translational_Ki must be numeric";
        return result;
      }
      t_ki = value;
    } else if (name == "rotational_Ki") {
      if (!get_param_double(param, value)) {
        result.successful = false;
        result.reason = "rotational_Ki must be numeric";
        return result;
      }
      r_ki = value;
    } else {
      continue;
    }

    RCLCPP_INFO(get_node()->get_logger(), "Parameter %s updated to %f",
                name.c_str(), value);
  }

  cartesian_stiffness_target_.setIdentity();
  cartesian_stiffness_target_.topLeftCorner(3, 3) << ts * Eigen::Matrix3d::Identity();
  cartesian_stiffness_target_.bottomRightCorner(3, 3) << rs * Eigen::Matrix3d::Identity();

  cartesian_damping_target_.setIdentity();
  cartesian_damping_target_.topLeftCorner(3, 3) << td * Eigen::Matrix3d::Identity();
  cartesian_damping_target_.bottomRightCorner(3, 3) << rd * Eigen::Matrix3d::Identity();

  nullspace_stiffness_target_ = nss;
  joint1_nullspace_stiffness_target_ = j1_nss;

  translational_clip_min_ << -t_clip_neg_x, -t_clip_neg_y, -t_clip_neg_z;
  translational_clip_max_ << t_clip_x, t_clip_y, t_clip_z;
  rotational_clip_min_ << -r_clip_neg_x, -r_clip_neg_y, -r_clip_neg_z;
  rotational_clip_max_ << r_clip_x, r_clip_y, r_clip_z;

  Ki_target_.setIdentity();
  Ki_target_.topLeftCorner(3, 3) << t_ki * Eigen::Matrix3d::Identity();
  Ki_target_.bottomRightCorner(3, 3) << r_ki * Eigen::Matrix3d::Identity();

  return result;
}

void CartesianImpedanceController::equilibriumPoseCallback(
    const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
  // update() low-pass filters the commanded pose toward these targets.
  position_d_target_ << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z;

  Eigen::Quaterniond last_orientation_d_target(orientation_d_target_);
  orientation_d_target_.coeffs() << msg->pose.orientation.x, msg->pose.orientation.y,
      msg->pose.orientation.z, msg->pose.orientation.w;
  if (last_orientation_d_target.coeffs().dot(orientation_d_target_.coeffs()) < 0.0) {
    orientation_d_target_.coeffs() << -orientation_d_target_.coeffs();
  }

  // Signal to update() to reset integral error
  new_equilibrium_received_.store(true);
}

}  // namespace serl_franka_controllers_ros2

#include "pluginlib/class_list_macros.hpp"
// NOLINTNEXTLINE
PLUGINLIB_EXPORT_CLASS(serl_franka_controllers_ros2::CartesianImpedanceController,
                       controller_interface::ControllerInterface)
