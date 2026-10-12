"""Flask server for a Franka arm controlled through ROS 2 (franka_ros2).

Runs the Cartesian impedance controller by default and switches to
joint_position_controller for joint resets.
"""

from flask import Flask, request, jsonify
import numpy as np
import time
import threading
from scipy.spatial.transform import Rotation as R
from absl import app, flags

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, WrenchStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from franka_msgs.srv import SetLoad
from controller_manager_msgs.srv import (
    ConfigureController,
    ListControllers,
    LoadController,
    SwitchController,
    UnloadController,
)
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType

from franka_env.utils import fr3_kinematics


FLAGS = flags.FLAGS
flags.DEFINE_string("robot_ip", "172.16.0.2", "IP address of the franka robot's controller box")
flags.DEFINE_string("robot_type", "fr3", "Robot type: fr3, panda, etc.")
flags.DEFINE_string("gripper_type", "Franka", "Type of gripper: Franka, Robotiq, or None")
flags.DEFINE_string(
    "robotiq_namespace",
    "robotiq",
    "ROS namespace the Robotiq ros2_control stack runs in. An empty value "
    "collides with the FR3 arm's /controller_manager and the gripper "
    "controllers will fail to load.",
)
flags.DEFINE_string("gripper_ip", "ROBOTIQ_GRIPPER_IP", "IP address of the Robotiq gripper (if used)")
flags.DEFINE_list("reset_joint_target", [0, 0, 0, -1.9, -0, 2, 0], "Target joint angles for reset")
flags.DEFINE_string("flask_url", "127.0.0.1", "URL for the flask server to run on.")
# flask_url is a bind address. Use a different flask_port per arm when running
# several servers on one host.
flags.DEFINE_integer("flask_port", 5000, "Port for the flask server to listen on.")
flags.DEFINE_string("namespace", "", "ROS2 namespace for the robot.")


class FrankaServerROS2:
    """Handles the impedance controller and joint reset via ROS 2 controller_manager."""

    def __init__(self, node, robot_type, gripper_type, reset_joint_target, namespace=""):
        self.node = node
        self.robot_type = robot_type
        self.gripper_type = gripper_type
        self.reset_joint_target = [float(x) for x in reset_joint_target]
        self.ns = f"/{namespace}" if namespace else ""

        # State variables
        self.pos = np.zeros(7)
        self.vel = np.zeros(6)
        self.q = np.zeros(7)
        self.dq = np.zeros(7)
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self.jacobian = np.zeros((6, 7))
        self.pose_update_count = 0
        self.joint_state_update_count = 0
        self.wrench_update_count = 0
        self.last_pose_walltime = 0.0
        self.last_pose_monotonic = None

        telemetry_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        # Publisher for equilibrium pose
        self.eepub = node.create_publisher(
            PoseStamped,
            f"{self.ns}/cartesian_impedance_controller/equilibrium_pose", 10,
        )

        # Subscribers
        self.pose_sub = node.create_subscription(
            PoseStamped,
            f"{self.ns}/franka_robot_state_broadcaster/current_pose",
            self._set_pose, telemetry_qos,
        )
        self.joint_state_sub = node.create_subscription(
            JointState,
            f"{self.ns}/franka_robot_state_broadcaster/measured_joint_states",
            self._set_joint_state, telemetry_qos,
        )
        self.wrench_sub = node.create_subscription(
            WrenchStamped,
            f"{self.ns}/franka_robot_state_broadcaster/external_wrench_in_stiffness_frame",
            self._set_wrench, telemetry_qos,
        )
        self.jacobian_sub = node.create_subscription(
            Float64MultiArray,
            f"{self.ns}/cartesian_impedance_controller/franka_jacobian",
            self._set_jacobian, telemetry_qos,
        )

        # Controller manager service clients
        self.switch_ctrl_client = node.create_client(
            SwitchController, f"{self.ns}/controller_manager/switch_controller")
        self.list_ctrl_client = node.create_client(
            ListControllers, f"{self.ns}/controller_manager/list_controllers")
        self.load_ctrl_client = node.create_client(
            LoadController, f"{self.ns}/controller_manager/load_controller")
        # load_controller only reaches 'unconfigured'; configure_controller moves
        # it to 'inactive', which switch_controller requires before activation.
        self.configure_ctrl_client = node.create_client(
            ConfigureController, f"{self.ns}/controller_manager/configure_controller")
        self.unload_ctrl_client = node.create_client(
            UnloadController, f"{self.ns}/controller_manager/unload_controller")

        # SetLoad service client
        self.set_load_client = node.create_client(
            SetLoad, f"{self.ns}/service_server/set_load")

        # Parameter clients
        self.impedance_param_client = node.create_client(
            SetParameters,
            f"{self.ns}/cartesian_impedance_controller/set_parameters",
        )
        self.joint_pos_param_client = node.create_client(
            SetParameters,
            f"{self.ns}/joint_position_controller/set_parameters",
        )

    def state_health(self):
        """Age of the last pose message, measured with the monotonic clock.

        Detects missing telemetry only, not a robot stop that keeps publishing.
        """
        stamp = self.last_pose_monotonic
        age = None if stamp is None else time.monotonic() - stamp
        fresh = age is not None and np.isfinite(age) and 0.0 <= age <= 1.0
        return {
            "state_fresh": bool(fresh),
            "state_age_sec": float(age) if age is not None and np.isfinite(age) else None,
            "state_stale_timeout_sec": 1.0,
            "motion_state_interlock": True,
        }

    def start_impedance(self):
        """Load and activate the impedance controller. Returns (ok, message)."""
        state = self._controller_state("cartesian_impedance_controller")
        if state == "active":
            self.node.get_logger().info("Impedance controller already active")
            return True, "Impedance controller already active"

        ok = self._load_and_activate_controller("cartesian_impedance_controller")
        if ok:
            time.sleep(1)
            self.node.get_logger().info("Impedance controller started")
            return True, "Impedance controller active"
        return False, "Failed to activate impedance controller"

    def stop_impedance(self):
        """Deactivate the impedance controller without unloading it.

        The controller stays 'inactive' and can be re-activated directly.
        Returns (ok, message).
        """
        ok = self._deactivate_controller_only("cartesian_impedance_controller")
        if ok:
            time.sleep(0.5)
            self.node.get_logger().info("Impedance controller stopped (inactive, not unloaded)")
            return True, "Impedance controller deactivated"
        return False, "Failed to deactivate impedance controller"

    def clear(self):
        self.node.get_logger().info("Clear errors requested")

    def reset_joint(self):
        """Move the joints to reset_joint_target, then restore impedance control.

        The controllers are switched in separate BEST_EFFORT calls with a settle
        delay between them. Switching both in one call makes franka_hardware
        stop the robot twice, which can raise communication_constraints_violation.

        Returns (ok, message).
        """
        log = self.node.get_logger()

        # Load joint_position_controller first so its parameter service exists.
        load_ok = self._load_controller("joint_position_controller")
        if not load_ok:
            log.error("Failed to load joint_position_controller")
            return False, "Failed to load joint_position_controller"

        # Set the reset target.
        time.sleep(0.5)
        param_ok = self._set_joint_target_param(self.reset_joint_target)
        if not param_ok:
            log.warn("Failed to set joint target param, using the YAML default")

        # Hand the arm over from impedance to position control.
        self.clear()
        ok = self._deactivate_controller_only("cartesian_impedance_controller")
        if not ok:
            log.warn("Failed to deactivate impedance controller (it may not be active)")

        # Give franka_hardware time to release the effort interfaces.
        time.sleep(1.0)

        activate_ok = self._activate_controller("joint_position_controller")
        if not activate_ok:
            log.error("Failed to activate joint_position_controller")
            self.start_impedance()
            return False, "Failed to activate joint_position_controller"

        log.info("Running joint reset (position mode active)")

        # Wait up to 30 s for the joints to converge.
        time.sleep(1)
        count = 0
        converged = False
        while count < 30:
            if np.allclose(self.reset_joint_target, self.q, atol=1e-2, rtol=1e-2):
                converged = True
                break
            time.sleep(1)
            count += 1

        if not converged:
            log.warn(f"Joint reset TIMEOUT after {count}s")

        log.info("Joint reset done, switching back to impedance")
        self._deactivate_controller_only("joint_position_controller")

        # Let the hardware settle before switching back.
        time.sleep(1.0)
        self.clear()

        imp_ok, imp_msg = self.start_impedance()
        if not imp_ok:
            log.error(f"CRITICAL: Failed to restart impedance: {imp_msg}")
            return False, f"Reset done but impedance failed: {imp_msg}"

        status = "ok" if converged else "timeout_but_impedance_restored"
        return True, f"Joint reset {status}"

    def move(self, pose: list):
        assert len(pose) == 7
        msg = PoseStamped()
        msg.header.frame_id = "0"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.position.x = float(pose[0])
        msg.pose.position.y = float(pose[1])
        msg.pose.position.z = float(pose[2])
        msg.pose.orientation.x = float(pose[3])
        msg.pose.orientation.y = float(pose[4])
        msg.pose.orientation.z = float(pose[5])
        msg.pose.orientation.w = float(pose[6])
        self.eepub.publish(msg)

    def update_compliance_params(self, params_dict):
        if not self.impedance_param_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().error("Impedance parameter service not available")
            return
        req = SetParameters.Request()
        for key, value in params_dict.items():
            param = Parameter()
            param.name = key
            param.value = ParameterValue()
            param.value.type = ParameterType.PARAMETER_DOUBLE
            param.value.double_value = float(value)
            req.parameters.append(param)
        future = self.impedance_param_client.call_async(req)
        self._wait_for_future(future, 2.0, "set impedance parameters")

    def set_load(self, mass, F_x_center_load, load_inertia):
        if not self.set_load_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().error("SetLoad service not available")
            return
        req = SetLoad.Request()
        req.mass = float(mass)
        req.center_of_mass = [float(x) for x in F_x_center_load]
        req.load_inertia = [float(x) for x in load_inertia]
        future = self.set_load_client.call_async(req)
        self._wait_for_future(future, 2.0, "set load")

    def _set_pose(self, msg: PoseStamped):
        pos = msg.pose.position
        ori = msg.pose.orientation
        self.pos = np.array([pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w])
        self.pose_update_count += 1
        self.last_pose_walltime = time.time()
        self.last_pose_monotonic = time.monotonic()

    def _set_joint_state(self, msg: JointState):
        if len(msg.position) >= 7:
            self.q = np.array(msg.position[:7])
        if len(msg.velocity) >= 7:
            self.dq = np.array(msg.velocity[:7])
        self.joint_state_update_count += 1
        try:
            self.vel = self.jacobian @ self.dq
        except Exception:
            self.vel = np.zeros(6)

    def _set_wrench(self, msg: WrenchStamped):
        f = msg.wrench.force
        t = msg.wrench.torque
        self.force = np.array([f.x, f.y, f.z])
        self.torque = np.array([t.x, t.y, t.z])
        self.wrench_update_count += 1

    def _set_jacobian(self, msg: Float64MultiArray):
        if len(msg.data) == 42:
            self.jacobian = np.array(msg.data).reshape((6, 7), order="F")

    def _wait_for_future(self, future, timeout_sec, description):
        deadline = time.time() + timeout_sec
        while rclpy.ok() and not future.done() and time.time() < deadline:
            time.sleep(0.01)
        if not future.done():
            self.node.get_logger().error(f"Timed out: {description}")
            return None
        exc = future.exception()
        if exc is not None:
            self.node.get_logger().error(f"Failed: {description}: {exc}")
            return None
        return future.result()

    def _controller_state(self, name):
        """Return controller lifecycle state, or None if unavailable/not loaded."""
        if not self.list_ctrl_client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().warn("list_controllers service unavailable")
            return None
        future = self.list_ctrl_client.call_async(ListControllers.Request())
        result = self._wait_for_future(future, 2.0, "list controllers")
        if result is None:
            return None
        for controller in result.controller:
            if controller.name == name:
                return controller.state
        return None

    def _load_controller(self, name):
        """Load and configure a controller. Returns True once it is inactive or active.

        An 'unconfigured' controller is silently skipped by a BEST_EFFORT switch.
        """
        state = self._controller_state(name)
        if state in ("inactive", "active"):
            self.node.get_logger().info(f"{name} already loaded ({state})")
            return True
        if state == "unconfigured":
            return self._configure_controller(name)

        if not self.load_ctrl_client.wait_for_service(timeout_sec=5.0):
            self.node.get_logger().error(f"load_controller service unavailable for {name}")
            return False
        req = LoadController.Request()
        req.name = name
        future = self.load_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"load {name}")
        if result is None:
            return False
        if not result.ok:
            # ok=False may mean it is already loaded; the state check below decides.
            self.node.get_logger().info(f"load {name} returned ok=False (may be already loaded)")

        state = self._controller_state(name)
        if state == "unconfigured":
            return self._configure_controller(name)
        if state in ("inactive", "active"):
            return True
        self.node.get_logger().error(
            f"{name} state after load is {state!r}, expected unconfigured/inactive/active")
        return False

    def _configure_controller(self, name):
        """Move a loaded controller from 'unconfigured' to 'inactive'."""
        state = self._controller_state(name)
        if state in ("inactive", "active"):
            return True
        if state != "unconfigured":
            self.node.get_logger().error(
                f"Cannot configure {name}; current state is {state!r}")
            return False

        if not self.configure_ctrl_client.wait_for_service(timeout_sec=5.0):
            self.node.get_logger().error(f"configure_controller service unavailable for {name}")
            return False
        req = ConfigureController.Request()
        req.name = name
        future = self.configure_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"configure {name}")
        if result is None:
            return False
        if not result.ok:
            self.node.get_logger().error(f"configure {name} returned ok=False")
            return False

        state = self._controller_state(name)
        if state in ("inactive", "active"):
            return True
        self.node.get_logger().error(
            f"{name} state after configure is {state!r}, expected inactive/active")
        return False

    def _activate_controller(self, name):
        """Activate an already-loaded controller. Returns True on success."""
        state = self._controller_state(name)
        if state == "active":
            self.node.get_logger().info(f"{name} already active")
            return True
        if state == "unconfigured" and not self._configure_controller(name):
            return False

        if not self.switch_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = SwitchController.Request()
        req.activate_controllers = [name]
        req.deactivate_controllers = []
        req.strictness = SwitchController.Request.BEST_EFFORT
        req.activate_asap = True
        future = self.switch_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"activate {name}")
        if result is None:
            return False
        if not result.ok:
            self.node.get_logger().error(f"activate {name} returned ok=False")
            return False
        # BEST_EFFORT can return ok=True without activating anything, so poll the state.
        deadline = time.time() + 2.0
        while time.time() < deadline:
            if self._controller_state(name) == "active":
                return True
            time.sleep(0.1)
        self.node.get_logger().error(f"{name} did not reach active state after activation")
        return False

    def _load_and_activate_controller(self, name):
        """Load, then activate. Returns True on success."""
        if not self._load_controller(name):
            return False
        return self._activate_controller(name)

    def _switch_controllers(self, activate, deactivate):
        """Deactivate and activate controllers in a single STRICT switch call."""
        if not self.switch_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = SwitchController.Request()
        req.activate_controllers = activate
        req.deactivate_controllers = deactivate
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        future = self.switch_ctrl_client.call_async(req)
        result = self._wait_for_future(
            future, 5.0,
            f"switch {deactivate} -> {activate}",
        )
        if result is None:
            return False
        if not result.ok:
            self.node.get_logger().error(
                f"Switch {deactivate} -> {activate} returned ok=False")
            return False
        return True

    def _deactivate_controller_only(self, name):
        """Deactivate a controller without unloading it, leaving it 'inactive'."""
        state = self._controller_state(name)
        if state == "inactive":
            self.node.get_logger().info(f"{name} already inactive")
            return True
        if state is None:
            self.node.get_logger().info(f"{name} is not loaded")
            return True

        if not self.switch_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = SwitchController.Request()
        req.activate_controllers = []
        req.deactivate_controllers = [name]
        req.strictness = SwitchController.Request.BEST_EFFORT
        future = self.switch_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"deactivate {name}")
        if result is None:
            return False
        return True

    def _deactivate_and_unload_controller(self, name):
        """Deactivate and unload a controller, for cleanup or recovery."""
        self._deactivate_controller_only(name)
        time.sleep(0.3)
        if not self.unload_ctrl_client.wait_for_service(timeout_sec=5.0):
            return False
        req = UnloadController.Request()
        req.name = name
        future = self.unload_ctrl_client.call_async(req)
        result = self._wait_for_future(future, 5.0, f"unload {name}")
        return result is not None

    def _set_joint_target_param(self, target):
        """Set target_joint_positions on joint_position_controller. Returns True on success."""
        if not self.joint_pos_param_client.wait_for_service(timeout_sec=5.0):
            self.node.get_logger().warn("Joint position controller param service not available")
            return False
        req = SetParameters.Request()
        param = Parameter()
        param.name = "target_joint_positions"
        param.value = ParameterValue()
        param.value.type = ParameterType.PARAMETER_DOUBLE_ARRAY
        param.value.double_array_value = [float(x) for x in target]
        req.parameters.append(param)
        future = self.joint_pos_param_client.call_async(req)
        result = self._wait_for_future(future, 5.0, "set joint target param")
        if result is None:
            return False
        for r in result.results:
            if not r.successful:
                self.node.get_logger().error(f"Set param rejected: {r.reason}")
                return False
        return True


###############################################################################


def main(_):
    ROBOT_TYPE = FLAGS.robot_type
    GRIPPER_TYPE = FLAGS.gripper_type
    RESET_JOINT_TARGET = FLAGS.reset_joint_target
    NAMESPACE = FLAGS.namespace

    rclpy.init()
    node = rclpy.create_node("franka_control_api")

    webapp = Flask(__name__)

    # Create gripper server
    gripper_server = None
    if GRIPPER_TYPE == "Franka":
        try:
            from robot_servers.franka_gripper_server_ros2 import FrankaGripperServerROS2
        except ImportError:
            from franka_gripper_server_ros2 import FrankaGripperServerROS2
        gripper_server = FrankaGripperServerROS2(node, namespace=NAMESPACE)
    elif GRIPPER_TYPE == "Robotiq":
        try:
            from robot_servers.robotiq_gripper_server_ros2 import RobotiqGripperServerROS2
        except ImportError:
            from robotiq_gripper_server_ros2 import RobotiqGripperServerROS2
        # The Robotiq stack needs its own non-empty namespace, since the arm
        # already owns /controller_manager.
        gripper_server = RobotiqGripperServerROS2(
            node, namespace=FLAGS.robotiq_namespace
        )
    elif GRIPPER_TYPE == "None":
        try:
            from robot_servers.gripper_server import GripperServer
        except ImportError:
            from gripper_server import GripperServer
        gripper_server = GripperServer()
    else:
        raise NotImplementedError(f"Gripper Type {GRIPPER_TYPE} Not Implemented")

    robot_server = FrankaServerROS2(
        node=node, robot_type=ROBOT_TYPE, gripper_type=GRIPPER_TYPE,
        reset_joint_target=RESET_JOINT_TARGET, namespace=NAMESPACE,
    )

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    node.get_logger().info("Waiting for robot state data...")
    time.sleep(3)

    node.get_logger().info("Starting impedance controller...")
    if robot_server.state_health()["state_fresh"]:
        robot_server.start_impedance()
    else:
        node.get_logger().warn("No fresh robot state; impedance activation deferred")

    @webapp.before_request
    def require_fresh_motion_state():
        if request.path in {
            "/pose", "/jointreset", "/startimp", "/activate_gripper",
            "/reset_gripper", "/open_gripper", "/close_gripper",
            "/close_gripper_slow", "/move_gripper",
        }:
            health = robot_server.state_health()
            if not health["state_fresh"]:
                return jsonify({"ok": False, "error": "robot_state_stale", **health}), 503
        return None

    @webapp.route("/set_load", methods=["POST"])
    def set_load():
        data = request.json
        robot_server.set_load(data["mass"], data["F_x_center_load"], data["load_inertia"])
        return "Set Load"

    @webapp.route("/startimp", methods=["POST"])
    def start_impedance():
        robot_server.clear()
        ok, msg = robot_server.start_impedance()
        return jsonify({"ok": ok, "message": msg})

    @webapp.route("/stopimp", methods=["POST"])
    def stop_impedance():
        ok, msg = robot_server.stop_impedance()
        return jsonify({"ok": ok, "message": msg})

    @webapp.route("/getpos_euler", methods=["POST"])
    def get_pose_euler():
        xyz = robot_server.pos[:3]
        r = R.from_quat(robot_server.pos[3:]).as_euler("xyz")
        return jsonify({"pose": np.concatenate([xyz, r]).tolist()})

    @webapp.route("/getpos", methods=["POST"])
    def get_pos():
        return jsonify({"pose": np.array(robot_server.pos).tolist()})

    @webapp.route("/getvel", methods=["POST"])
    def get_vel():
        return jsonify({"vel": np.array(robot_server.vel).tolist()})

    @webapp.route("/getforce", methods=["POST"])
    def get_force():
        return jsonify({"force": np.array(robot_server.force).tolist()})

    @webapp.route("/gettorque", methods=["POST"])
    def get_torque():
        return jsonify({"torque": np.array(robot_server.torque).tolist()})

    @webapp.route("/getq", methods=["POST"])
    def get_q():
        return jsonify({"q": np.array(robot_server.q).tolist()})

    @webapp.route("/getdq", methods=["POST"])
    def get_dq():
        return jsonify({"dq": np.array(robot_server.dq).tolist()})

    @webapp.route("/getjacobian", methods=["POST"])
    def get_jacobian():
        return jsonify({"jacobian": np.array(robot_server.jacobian).tolist()})

    @webapp.route("/get_gripper", methods=["POST"])
    def get_gripper():
        return jsonify({"gripper": gripper_server.gripper_pos})

    @webapp.route("/jointreset", methods=["POST"])
    def joint_reset():
        robot_server.clear()
        ok, msg = robot_server.reset_joint()
        if ok:
            return jsonify({"ok": True, "message": msg})
        else:
            return jsonify({"ok": False, "message": msg}), 500

    @webapp.route("/activate_gripper", methods=["POST"])
    def activate_gripper():
        result = gripper_server.activate_gripper()
        return result or "Activated"

    @webapp.route("/reset_gripper", methods=["POST"])
    def reset_gripper():
        result = gripper_server.reset_gripper()
        return result or "Reset"

    @webapp.route("/open_gripper", methods=["POST"])
    def open():
        result = gripper_server.open()
        if isinstance(result, str) and "action server is not available" in result:
            return result, 503
        return result or "Opened"

    @webapp.route("/close_gripper", methods=["POST"])
    def close():
        result = gripper_server.close()
        if isinstance(result, str) and "action server is not available" in result:
            return result, 503
        return result or "Closed"

    @webapp.route("/close_gripper_slow", methods=["POST"])
    def close_slow():
        result = gripper_server.close_slow()
        if isinstance(result, str) and "action server is not available" in result:
            return result, 503
        return result or "Closed"

    @webapp.route("/move_gripper", methods=["POST"])
    def move_gripper():
        gripper_pos = request.json
        pos = np.clip(int(gripper_pos["gripper_pos"]), 0, 255)
        result = gripper_server.move(pos)
        return result or "Moved Gripper"

    @webapp.route("/clearerr", methods=["POST"])
    def clear():
        robot_server.clear()
        return "Clear"

    @webapp.route("/pose", methods=["POST"])
    def pose():
        pos = np.array(request.json["arr"])
        robot_server.move(pos)
        return "Moved"

    def _tool_length_and_residual():
        """Measured (flange-to-EE length, off-axis residual), or (None, None) on failure."""
        try:
            return fr3_kinematics.tool_length_from_state(
                robot_server.q, np.array(robot_server.pos)[:3]
            )
        except Exception:
            return None, None

    def _measured_tool_length():
        return _tool_length_and_residual()[0]

    def _measured_tool_residual():
        return _tool_length_and_residual()[1]

    @webapp.route("/getstate", methods=["POST"])
    def get_state():
        return jsonify({
            **robot_server.state_health(),
            "pose": np.array(robot_server.pos).tolist(),
            "vel": np.array(robot_server.vel).tolist(),
            "force": np.array(robot_server.force).tolist(),
            "torque": np.array(robot_server.torque).tolist(),
            "q": np.array(robot_server.q).tolist(),
            "dq": np.array(robot_server.dq).tolist(),
            "jacobian": np.array(robot_server.jacobian).tolist(),
            "gripper_pos": gripper_server.gripper_pos,
            # Gripper backend selected by the launch flag, not the attached hardware.
            "gripper_type": GRIPPER_TYPE,
            # Tool length of the Desk end-effector profile, measured from FK of q
            # and the published O_T_EE (Franka Hand 0.1034 m, Robotiq 2F-85
            # 0.1469-0.1606 m). null means unknown.
            "ee_flange_to_tip": _measured_tool_length(),
            "ee_off_axis_residual": _measured_tool_residual(),
        })

    @webapp.route("/debug_subscriptions", methods=["POST"])
    def debug_subscriptions():
        return jsonify({
            "pose_update_count": robot_server.pose_update_count,
            "joint_state_update_count": robot_server.joint_state_update_count,
            "wrench_update_count": robot_server.wrench_update_count,
            "last_pose_walltime": robot_server.last_pose_walltime,
            "pose": np.array(robot_server.pos).tolist(),
            "q": np.array(robot_server.q).tolist(),
        })

    @webapp.route("/update_param", methods=["POST"])
    def update_param():
        robot_server.update_compliance_params(request.json)
        return "Updated compliance parameters"

    node.get_logger().info(
        f"Starting Flask server on {FLAGS.flask_url}:{FLAGS.flask_port} "
        f"(namespace={NAMESPACE or '/'}, gripper_type={GRIPPER_TYPE})"
    )
    webapp.run(host=FLAGS.flask_url, port=FLAGS.flask_port, use_reloader=False)


if __name__ == "__main__":
    app.run(main)
