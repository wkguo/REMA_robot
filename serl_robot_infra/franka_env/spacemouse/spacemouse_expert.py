import multiprocessing
import numpy as np
from franka_env.spacemouse import pyspacemouse
from typing import Tuple


class SpaceMouseExpert:
    """
    This class provides an interface to the SpaceMouse.
    It continuously reads the SpaceMouse state and provides
    a "get_action" method to get the latest action and button state.
    """

    def __init__(self):
        self.device = pyspacemouse.open()

        # Manager to handle shared state between processes
        self.manager = multiprocessing.Manager()
        self.lock = multiprocessing.Lock()
        self.latest_data = self.manager.dict()
        self.latest_data["action"] = [0.0] * 6  # Using lists for compatibility
        self.latest_data["buttons"] = []
        # Latch button rising edges so short clicks are not missed between env steps.
        self.latest_data["button_edges"] = []

        device_list = self.device if isinstance(self.device, list) else [self.device]
        device_summaries = []
        for dev in device_list:
            if dev is None:
                continue
            button_count = len(getattr(dev, "button_mapping", []))
            device_summaries.append(f"{dev.name}(buttons={button_count})")
        if device_summaries:
            print("SpaceMouse connected: " + ", ".join(device_summaries))

        # Start a process to continuously read the SpaceMouse state
        self.process = multiprocessing.Process(target=self._read_spacemouse)
        self.process.daemon = True
        self.process.start()

    def _read_spacemouse(self):
        prev_buttons = []
        while True:
            state = pyspacemouse.read_all()
            action = [0.0] * 6
            buttons = []

            if len(state) == 2:
                action = [
                    -state[0].y, state[0].x, state[0].z,
                    -state[0].roll, -state[0].pitch, -state[0].yaw,
                    -state[1].y, state[1].x, state[1].z,
                    -state[1].roll, -state[1].pitch, -state[1].yaw
                ]
                buttons = state[0].buttons + state[1].buttons
            elif len(state) == 1:
                action = [
                    -state[0].y, state[0].x, state[0].z,
                    -state[0].roll, -state[0].pitch, -state[0].yaw
                ]
                buttons = state[0].buttons

            buttons = list(buttons)

            with self.lock:
                button_edges = list(self.latest_data["button_edges"])
                if len(button_edges) != len(buttons):
                    button_edges = button_edges[:len(buttons)] + [0] * max(
                        0, len(buttons) - len(button_edges)
                    )

                for idx, pressed in enumerate(buttons):
                    was_pressed = bool(prev_buttons[idx]) if idx < len(prev_buttons) else False
                    if bool(pressed) and not was_pressed:
                        button_edges[idx] += 1

                self.latest_data["action"] = action
                self.latest_data["buttons"] = buttons
                self.latest_data["button_edges"] = button_edges

            prev_buttons = buttons

    def get_action(self) -> Tuple[np.ndarray, list]:
        """Returns the latest action and button state of the SpaceMouse."""
        action, buttons, _ = self.get_action_with_button_edges()
        return action, buttons

    def get_action_with_button_edges(self) -> Tuple[np.ndarray, list, list]:
        """Returns the latest action, button states, and latched button edges."""
        with self.lock:
            action = list(self.latest_data["action"])
            buttons = list(self.latest_data["buttons"])
            button_edges = list(self.latest_data["button_edges"])
            self.latest_data["button_edges"] = [0] * len(button_edges)

        return np.array(action), buttons, button_edges
    
    def close(self):
        # pyspacemouse.close()
        self.process.terminate()
