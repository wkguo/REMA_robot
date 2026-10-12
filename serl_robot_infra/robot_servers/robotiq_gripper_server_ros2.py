"""Robotiq 2F-85 gripper server for franka_server_ros2.py, using ros2_control.

Interfaces (ns defaults to "robotiq"; it must differ from the arm's namespace):
    action  {ns}/robotiq_gripper_controller/gripper_cmd   control_msgs/GripperCommand
    topic   {ns}/joint_states                             sensor_msgs/JointState

GripperCommand.position is the knuckle angle in radians: 0.0 is open and
0.7929 is closed.

State follows FrankaGripperServerROS2:
    gripper_pos          1.0 = fully open, 0.0 = closed (normalised width)
    binary_gripper_pose  1 = closed, 0 = open

Grip force is set by the driver's gripper_force_multiplier hardware parameter
(0.0 -> 20 N, 0.5 -> ~127 N, 1.0 -> 235 N). The max_effort goal field has no
effect with position_controllers/GripperActionController.

With allow_stalling false, a grasp on an object returns ABORTED with
stalled=True; this is treated as success.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState

try:
    from robot_servers.gripper_server import GripperServer
except ImportError:
    from gripper_server import GripperServer


# Knuckle angle to opening width, from the robotiq_description URDF.
_X0 = 0.03060114
_DX = 0.03152616 + 0.00563134
_DZ = -0.00376347 + 0.04718515

THETA_OPEN = 0.0
THETA_CLOSED = 0.7929
JOINT_NAME = "robotiq_85_left_knuckle_joint"


def _pad_x(theta: float) -> float:
    return _X0 + _DX * math.cos(theta) - _DZ * math.sin(theta)


STROKE_M = 2.0 * (_pad_x(THETA_OPEN) - _pad_x(THETA_CLOSED))


def theta_to_width(theta: float) -> float:
    """Knuckle angle (rad) -> opening width (m), clamped to the usable range."""
    theta = min(max(float(theta), THETA_OPEN), THETA_CLOSED)
    return max(0.0, 2.0 * (_pad_x(theta) - _pad_x(THETA_CLOSED)))


def width_to_theta(width: float) -> float:
    """Opening width (m) -> knuckle angle (rad). Monotonic, so bisect."""
    width = min(max(float(width), 0.0), STROKE_M)
    low, high = THETA_OPEN, THETA_CLOSED
    for _ in range(64):
        mid = 0.5 * (low + high)
        if theta_to_width(mid) > width:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


class RobotiqGripperServerROS2(GripperServer):
    """Robotiq 2F-85 with the same interface as FrankaGripperServerROS2."""

    # Same thresholds as FrankaGripperServerROS2.
    OPEN_THRESHOLD = 0.95
    CLOSED_THRESHOLD = 0.05

    def __init__(
        self,
        node,
        namespace: str = "robotiq",
        joint_name: str = JOINT_NAME,
        max_effort: float = 40.0,  # no effect on grip force, see module docstring
        close_width: float = 0.0,
        open_width: float = STROKE_M,
    ) -> None:
        super().__init__()
        self.node = node
        ns = f"/{namespace.strip('/')}" if namespace and namespace.strip("/") else ""
        self.joint_name = joint_name
        self.max_effort = float(max_effort)
        self.open_width = float(open_width)
        self.close_width = float(close_width)

        self.action_name = f"{ns}/robotiq_gripper_controller/gripper_cmd"
        self.state_topic = f"{ns}/joint_states"

        self.has_gripper_state = False
        self.gripper_pos = 1.0
        self.binary_gripper_pose = 0

        self._goal_lock = threading.Lock()
        self._goal_in_flight = False
        self._goal_kind = None
        self._goal_token = 0
        self._active_goal_token = None
        self._pending_goal_request = None
        # Must exceed the longest time a goal stays in flight, or a queued
        # reversal expires before it is sent. A close on an object ends only
        # after the 1.0 s stall_timeout plus up to 0.56 s of travel.
        self._latest_goal_ttl_sec = 1.75
        self._command_debounce_sec = 0.25
        self._last_request_kind = None
        self._last_request_at = 0.0
        self._last_completed_goal_kind = None
        self._last_completed_goal_at = 0.0
        self._last_unavailable_log_time = 0.0
        self._last_foreign_joint_log_time = 0.0
        self._server_ready = False

        self.gripper_client = ActionClient(node, GripperCommand, self.action_name)
        self.gripper_sub = node.create_subscription(
            JointState, self.state_topic, self._update_gripper, 10
        )

        self.node.get_logger().info(
            f"Waiting for the Robotiq gripper action server ({self.action_name})..."
        )
        self._server_ready = self.gripper_client.wait_for_server(timeout_sec=10.0)
        if self._server_ready:
            self.node.get_logger().info(
                f"Robotiq gripper connected. stroke={STROKE_M:.5f} m, "
                f"state topic {self.state_topic}, joint '{self.joint_name}'"
            )
        else:
            # Not fatal, so the arm can still be used without the gripper.
            self.node.get_logger().error(
                f"Robotiq gripper action server {self.action_name} is NOT available. "
                "Gripper commands will be refused. Start the Robotiq ros2_control "
                "stack in this namespace and confirm with: "
                "ros2 control list_controllers -c /robotiq/controller_manager"
            )

    def _update_gripper(self, msg: JointState) -> None:
        """Track the knuckle angle, looked up by joint name.

        The message carries several Robotiq joints, so position[0] is not
        necessarily the knuckle.
        """
        try:
            index = list(msg.name).index(self.joint_name)
        except ValueError:
            now = time.time()
            if now - self._last_foreign_joint_log_time >= 5.0:
                self._last_foreign_joint_log_time = now
                self.node.get_logger().warn(
                    f"{self.state_topic} carries no '{self.joint_name}' "
                    f"(names={list(msg.name)[:4]}). Is the Robotiq stack running?"
                )
            return
        if index >= len(msg.position):
            return
        theta = float(msg.position[index])
        if not math.isfinite(theta):
            return

        width = theta_to_width(theta)
        self.gripper_pos = width / STROKE_M if STROKE_M > 0.0 else 0.0
        self.has_gripper_state = True
        self.binary_gripper_pose = int(self.gripper_pos <= self.CLOSED_THRESHOLD)

    def _gripper_pos_scalar(self) -> float:
        return float(np.asarray(self.gripper_pos).reshape(-1)[0])

    def _is_open(self) -> bool:
        return self.has_gripper_state and self._gripper_pos_scalar() >= self.OPEN_THRESHOLD

    def _is_closed(self) -> bool:
        return self.has_gripper_state and self._gripper_pos_scalar() <= self.CLOSED_THRESHOLD

    def _clear_goal_state(self, goal_kind=None, goal_token=None) -> None:
        with self._goal_lock:
            if goal_kind is not None and self._goal_kind != goal_kind:
                return
            if goal_token is not None and self._active_goal_token != goal_token:
                return
            self._goal_in_flight = False
            self._goal_kind = None
            self._active_goal_token = None

    def _mark_goal_completed(self, goal_kind=None, goal_token=None) -> None:
        with self._goal_lock:
            if goal_kind is not None and self._goal_kind != goal_kind:
                return
            if goal_token is not None and self._active_goal_token != goal_token:
                return
            self._last_completed_goal_kind = goal_kind
            self._last_completed_goal_at = time.time()

    def _goal_already_satisfied(self, goal_kind: str) -> bool:
        if goal_kind == "open":
            if self._is_open():
                return True
            if self._is_closed():
                return False
            return self._last_completed_goal_kind == "open"
        if goal_kind == "close":
            if self._is_closed():
                return True
            if self._is_open():
                return False
            return self._last_completed_goal_kind == "close"
        return False

    def _active_goal_kind(self):
        with self._goal_lock:
            return self._goal_kind if self._goal_in_flight else None

    def _ensure_action_server(self, goal_kind: str) -> bool:
        ready = self.gripper_client.wait_for_server(timeout_sec=0.05)
        self._server_ready = ready
        if ready:
            return True
        now = time.time()
        if now - self._last_unavailable_log_time >= 1.0:
            self._last_unavailable_log_time = now
            self.node.get_logger().error(
                f"{goal_kind} refused: {self.action_name} is not available."
            )
        return False

    def _start_goal_request(self, request) -> None:
        with self._goal_lock:
            if self._goal_in_flight:
                return
            self._goal_token += 1
            goal_token = self._goal_token
            self._goal_in_flight = True
            self._goal_kind = request["goal_kind"]
            self._active_goal_token = goal_token
            self._last_request_kind = request["goal_kind"]
            self._last_request_at = time.time()

        future = self.gripper_client.send_goal_async(request["goal"])
        future.add_done_callback(
            lambda fut, kind=request["goal_kind"], token=goal_token: self._handle_goal_response(
                fut, kind, token
            )
        )
        self.binary_gripper_pose = request["binary_pose"]

    def _dispatch_pending_goal(self) -> None:
        with self._goal_lock:
            if self._goal_in_flight or self._pending_goal_request is None:
                return
            request = self._pending_goal_request
            self._pending_goal_request = None
        if request.get("expires_at", 0.0) and time.time() > request["expires_at"]:
            self.node.get_logger().info(
                f"Dropping stale {request['goal_kind']} gripper target"
            )
            return
        self._start_goal_request(request)

    def _send_width(self, width: float, goal_kind: str, binary_pose: int):
        if not self._ensure_action_server(goal_kind):
            return f"{goal_kind} gripper action server is not available"

        goal = GripperCommand.Goal()
        # Knuckle angle in radians.
        goal.command.position = float(width_to_theta(width))
        goal.command.max_effort = self.max_effort

        now = time.time()
        request = {
            "goal": goal,
            "goal_kind": goal_kind,
            "binary_pose": binary_pose,
            "expires_at": now + self._latest_goal_ttl_sec,
        }
        with self._goal_lock:
            if self._goal_in_flight:
                if self._goal_kind == goal_kind:
                    return f"{goal_kind} gripper goal already in flight"
                # Keep only the newest opposite target; it expires so a stale
                # command does not fire later.
                self._pending_goal_request = request
                return f"{goal_kind} gripper target retained while busy"

            if (
                goal_kind == self._last_request_kind
                and now - self._last_request_at < self._command_debounce_sec
            ):
                return f"{goal_kind} gripper request debounced"

            if self._goal_already_satisfied(goal_kind):
                return f"{goal_kind} gripper target already satisfied"

            self._pending_goal_request = None

        self._start_goal_request(request)
        return None

    def _handle_goal_response(self, future, goal_kind: str, goal_token: int) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.node.get_logger().warn(f"{goal_kind} gripper goal response failed: {exc}")
            self._clear_goal_state(goal_kind, goal_token)
            self._dispatch_pending_goal()
            return

        if goal_handle is None or not goal_handle.accepted:
            self.node.get_logger().warn(f"{goal_kind} gripper goal was rejected")
            self._clear_goal_state(goal_kind, goal_token)
            self._dispatch_pending_goal()
            return

        with self._goal_lock:
            if self._active_goal_token != goal_token:
                return

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda fut, kind=goal_kind, token=goal_token: self._handle_goal_result(
                fut, kind, token
            )
        )

    def _handle_goal_result(self, future, goal_kind: str, goal_token: int) -> None:
        try:
            wrapped = future.result()
        except Exception as exc:
            self.node.get_logger().warn(f"{goal_kind} gripper goal result failed: {exc}")
        else:
            result = getattr(wrapped, "result", None)
            stalled = bool(getattr(result, "stalled", False))
            reached = bool(getattr(result, "reached_goal", False))
            if reached or stalled:
                # stalled means the fingers closed on an object.
                self._mark_goal_completed(goal_kind, goal_token)
            else:
                self.node.get_logger().warn(
                    f"Gripper {goal_kind} neither reached the goal nor stalled "
                    f"(position={getattr(result, 'position', float('nan')):.4f} rad)"
                )
        self._clear_goal_state(goal_kind, goal_token)
        self._dispatch_pending_goal()

    def open(self):
        if self._active_goal_kind() != "close" and self._is_open():
            return None
        return self._send_width(self.open_width, "open", 0)

    def close(self):
        if self._active_goal_kind() != "open" and self._is_closed():
            return None
        return self._send_width(self.close_width, "close", 1)

    def close_slow(self):
        # GripperCommand has no speed field; speed is set by the hardware
        # parameter gripper_speed_multiplier.
        return self.close()

    def move(self, position: int):
        """Move to a position in [0, 255]: 0 is closed, 255 is fully open, linear in width."""
        position = int(np.clip(int(position), 0, 255))
        width = STROKE_M * (position / 255.0)
        binary_pose = int(width / STROKE_M <= self.CLOSED_THRESHOLD)
        return self._send_width(width, "move", binary_pose)

    def activate_gripper(self):
        """No-op. The hardware component activates the gripper at ros2_control startup.

        The reactivate service is not used because it runs a full open/close
        stroke and blocks the executor.
        """
        self.node.get_logger().info(
            "activate_gripper is a no-op for Robotiq: the hardware component "
            "activates during ros2_control startup."
        )
        return None

    def reset_gripper(self):
        """Open the gripper (see activate_gripper)."""
        self.node.get_logger().info("reset_gripper: re-opening the Robotiq gripper.")
        return self.open()
