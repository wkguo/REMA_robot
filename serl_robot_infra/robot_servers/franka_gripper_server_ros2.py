"""Franka Hand gripper server for ROS 2, using the franka_gripper move/grasp actions."""
import threading
import time

import numpy as np
from rclpy.action import ActionClient
from franka_msgs.action import Grasp, Move
from sensor_msgs.msg import JointState

from robot_servers.gripper_server import GripperServer


class FrankaGripperServerROS2(GripperServer):
    def __init__(self, node, namespace=""):
        super().__init__()
        self.node = node
        ns = f"/{namespace}" if namespace else ""
        self.has_gripper_state = False

        # Action clients for gripper control
        self.move_client = ActionClient(node, Move, f"{ns}/franka_gripper/move")
        self.grasp_client = ActionClient(node, Grasp, f"{ns}/franka_gripper/grasp")

        # Subscriber for gripper joint state
        self.gripper_sub = node.create_subscription(
            JointState,
            f"{ns}/franka_gripper/joint_states",
            self._update_gripper,
            10,
        )
        self.binary_gripper_pose = 0
        self._goal_lock = threading.Lock()
        self._goal_in_flight = False
        self._goal_kind = None
        self._goal_handle = None
        self._goal_sent_at = 0.0
        self._goal_timeout_sec = 1.0
        self._goal_token = 0
        self._active_goal_token = None
        self._pending_goal_request = None
        self._latest_goal_ttl_sec = 0.5
        self._command_debounce_sec = 0.25
        self._last_request_kind = None
        self._last_request_at = 0.0
        self._last_completed_goal_kind = None
        self._last_completed_goal_at = 0.0
        self._move_server_ready = False
        self._grasp_server_ready = False
        self._last_unavailable_log_time = 0.0

        # Wait for action servers
        self.node.get_logger().info("Waiting for franka_gripper action servers...")
        self._move_server_ready = self.move_client.wait_for_server(timeout_sec=10.0)
        self._grasp_server_ready = self.grasp_client.wait_for_server(timeout_sec=10.0)
        if self._move_server_ready and self._grasp_server_ready:
            self.node.get_logger().info("Franka gripper action servers connected")
        else:
            self.node.get_logger().error(
                "Franka gripper action servers are not available. "
                "Start them with: ros2 launch franka_gripper gripper.launch.py "
                "robot_ip:=<robot_ip> robot_type:=fr3 namespace:=/"
            )

    def _gripper_pos_scalar(self):
        return float(np.asarray(self.gripper_pos).reshape(-1)[0])

    def _is_open(self):
        return self.has_gripper_state and self._gripper_pos_scalar() >= 0.95

    def _is_closed(self):
        return self.has_gripper_state and self._gripper_pos_scalar() <= 0.05

    def _clear_goal_state(self, goal_kind=None, goal_token=None):
        with self._goal_lock:
            if goal_kind is not None and self._goal_kind != goal_kind:
                return
            if goal_token is not None and self._active_goal_token != goal_token:
                return
            self._goal_in_flight = False
            self._goal_kind = None
            self._goal_handle = None
            self._goal_sent_at = 0.0
            self._active_goal_token = None

    def _mark_goal_completed(self, goal_kind=None, goal_token=None):
        with self._goal_lock:
            if goal_kind is not None and self._goal_kind != goal_kind:
                return
            if goal_token is not None and self._active_goal_token != goal_token:
                return
            self._last_completed_goal_kind = goal_kind
            self._last_completed_goal_at = time.time()

    def _start_goal_request(self, request):
        with self._goal_lock:
            if self._goal_in_flight:
                return
            self._goal_token += 1
            goal_token = self._goal_token
            self._goal_in_flight = True
            self._goal_kind = request["goal_kind"]
            self._goal_handle = None
            self._goal_sent_at = time.time()
            self._active_goal_token = goal_token
            self._last_request_kind = request["goal_kind"]
            self._last_request_at = self._goal_sent_at

        future = request["client"].send_goal_async(request["goal"])
        future.add_done_callback(
            lambda fut, command=request["goal_kind"], token=goal_token: self._handle_goal_response(
                fut, command, token
            )
        )
        self.binary_gripper_pose = request["binary_pose"]

    def _dispatch_pending_goal(self):
        with self._goal_lock:
            if self._goal_in_flight or self._pending_goal_request is None:
                return
            request = self._pending_goal_request
            self._pending_goal_request = None
            expires_at = request.get("expires_at", 0.0)
        if expires_at and time.time() > expires_at:
            self.node.get_logger().info(
                f"Dropping stale {request['goal_kind']} gripper target"
            )
            return
        self._start_goal_request(request)

    def _send_goal(self, client, goal, goal_kind: str, binary_pose: int):
        if not self._ensure_action_server(client, goal_kind):
            return f"{goal_kind} gripper action server is not available"

        now = time.time()
        request = {
            "client": client,
            "goal": goal,
            "goal_kind": goal_kind,
            "binary_pose": binary_pose,
            "expires_at": now + self._latest_goal_ttl_sec,
        }
        with self._goal_lock:
            if self._goal_in_flight:
                if self._goal_kind == goal_kind:
                    return f"{goal_kind} gripper goal already in flight"
                # The active goal is not cancelled: franka_gripper_node can abort
                # on a fast cancel-then-reverse. Keep only the newest opposite
                # target; it expires so a stale command does not fire later.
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

    def _ensure_action_server(self, client, goal_kind: str):
        ready = client.wait_for_server(timeout_sec=0.05)
        if goal_kind == "open":
            self._move_server_ready = ready
        elif goal_kind == "close":
            self._grasp_server_ready = ready

        if ready:
            return True

        now = time.time()
        if now - self._last_unavailable_log_time >= 1.0:
            self.node.get_logger().error(
                f"{goal_kind} gripper action server is not available. "
                "Start franka_gripper_node before using the gripper."
            )
            self._last_unavailable_log_time = now
        return False

    def _active_goal_kind(self):
        with self._goal_lock:
            if not self._goal_in_flight:
                return None
            return self._goal_kind

    def _goal_already_satisfied(self, goal_kind: str):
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

    def _handle_goal_response(self, future, goal_kind: str, goal_token: int):
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.node.get_logger().warn(
                f"{goal_kind} gripper goal response failed: {exc}"
            )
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
            self._goal_handle = goal_handle

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda fut, command=goal_kind, token=goal_token: self._handle_goal_result(
                fut, command, token
            )
        )

    def _handle_goal_result(self, future, goal_kind: str, goal_token: int):
        try:
            future.result()
        except Exception as exc:
            self.node.get_logger().warn(
                f"{goal_kind} gripper goal result failed: {exc}"
            )
        else:
            self._mark_goal_completed(goal_kind, goal_token)
        self._clear_goal_state(goal_kind, goal_token)
        self._dispatch_pending_goal()

    def open(self):
        active_goal_kind = self._active_goal_kind()
        if active_goal_kind != "close" and self._is_open():
            return
        goal = Move.Goal()
        goal.width = 0.08
        goal.speed = 0.5
        return self._send_goal(self.move_client, goal, "open", 0)

    def close(self):
        active_goal_kind = self._active_goal_kind()
        if active_goal_kind != "open" and self._is_closed():
            return
        goal = Grasp.Goal()
        goal.width = 0.01
        goal.speed = 0.5
        goal.epsilon.inner = 1.0
        goal.epsilon.outer = 1.0
        goal.force = 110.0
        return self._send_goal(self.grasp_client, goal, "close", 1)

    def close_slow(self):
        active_goal_kind = self._active_goal_kind()
        if active_goal_kind != "open" and self._is_closed():
            return
        goal = Grasp.Goal()
        goal.width = 0.01
        goal.speed = 0.3
        goal.epsilon.inner = 1.0
        goal.epsilon.outer = 1.0
        goal.force = 110.0
        return self._send_goal(self.grasp_client, goal, "close", 1)

    def move(self, position: int):
        """Move the gripper to a position in [0, 255]."""
        goal = Move.Goal()
        goal.width = float(position / (255 * 10))  # width in [0, 0.1]m
        goal.speed = 0.3
        self.move_client.send_goal_async(goal)

    def _update_gripper(self, msg):
        """Internal callback to get the latest gripper position."""
        if len(msg.position) > 0:
            self.gripper_pos = np.sum(msg.position) / 0.08
            self.has_gripper_state = True
            self.binary_gripper_pose = int(self.gripper_pos <= 0.05)
