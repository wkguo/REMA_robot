from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass
class InterventionRatioTracker:
    window_seconds: float = 60.0
    window_start_ts: float = field(default_factory=time.monotonic)
    last_emit_ts: float = field(default_factory=time.monotonic)
    window_env_steps: int = 0
    window_intervention_steps: int = 0
    minute_index: int = 0

    def record_step(self, intervened: bool) -> None:
        self.window_env_steps += 1
        if intervened:
            self.window_intervention_steps += 1

    def maybe_build_payload(self) -> dict | None:
        now = time.monotonic()
        if now - self.last_emit_ts < self.window_seconds:
            return None
        if self.window_env_steps <= 0:
            self.last_emit_ts = now
            return None

        self.minute_index += 1
        payload = {
            "environment/intervene_ratio": (
                self.window_intervention_steps / self.window_env_steps
            ),
            "environment/intervene_steps": self.window_intervention_steps,
            "environment/env_steps": self.window_env_steps,
            "environment/intervene_ratio_minute": self.minute_index,
        }
        self.window_env_steps = 0
        self.window_intervention_steps = 0
        self.last_emit_ts = now
        return payload