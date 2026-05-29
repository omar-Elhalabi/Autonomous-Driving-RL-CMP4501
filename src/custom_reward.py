"""Custom multi-objective reward for highway-v0 autonomous driving."""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType

from src.config import REWARD_PARAMS, REWARD_WEIGHTS


class CustomHighwayRewardWrapper(gym.Wrapper):
    """
    Replaces the default highway-env reward with a explicit shaping function:

        R = w_s * phi_speed + w_l * phi_lane + w_h * phi_headway
            + w_a * phi_survival - w_c * 1_collision - w_lc * 1_lane_change

    Terms are documented in README.md (LaTeX) and tuned for CMP4501 Option A.
    """

    def __init__(
        self,
        env: gym.Env,
        weights: dict[str, float] | None = None,
        params: dict[str, float] | None = None,
    ) -> None:
        super().__init__(env)
        self.weights = weights if weights is not None else REWARD_WEIGHTS
        self.params = params if params is not None else REWARD_PARAMS
        self._prev_lane_id: int | None = None
        self._last_components: dict[str, float] = {}

    @property
    def last_reward_components(self) -> dict[str, float]:
        """Component breakdown from the most recent reward computation."""
        return dict(self._last_components)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._prev_lane_id = self._current_lane_id()
        self._last_components = {}
        return obs, info

    def step(
        self,
        action: ActType,
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, _base_reward, terminated, truncated, info = self.env.step(action)
        reward, components = self._compute_reward(action)
        self._last_components = components
        speed_mps = float(components.get("speed_mps", 0.0))
        crashed = bool(components.get("collision_penalty", 0.0) > 0.0)
        info["reward_components"] = components
        info["custom_reward"] = float(reward)
        info["speed"] = speed_mps
        info["speed_mps"] = speed_mps
        info["crashed"] = crashed
        return obs, reward, terminated, truncated, info

    def _compute_reward(self, action: ActType) -> tuple[float, dict[str, float]]:
        vehicle = self._ego_vehicle()
        if vehicle is None:
            return 0.0, {}

        speed = float(getattr(vehicle, "speed", 0.0))
        crashed = bool(getattr(vehicle, "crashed", False))
        lane_id = self._current_lane_id()
        lanes_count = int(self.unwrapped.config.get("lanes_count", 4))

        phi_speed = self._speed_term(speed)
        phi_lane = self._lane_term(lane_id, lanes_count)
        phi_headway = self._headway_term(vehicle)
        phi_survival = 1.0 if not crashed else 0.0

        lane_changed = (
            self._prev_lane_id is not None
            and lane_id is not None
            and lane_id != self._prev_lane_id
        )
        self._prev_lane_id = lane_id

        collision_penalty = 1.0 if crashed else 0.0
        lane_change_penalty = 1.0 if lane_changed else 0.0

        w = self.weights
        reward = (
            w["speed"] * phi_speed
            + w["lane"] * phi_lane
            + w["headway"] * phi_headway
            + w["survival"] * phi_survival
            - w["collision"] * collision_penalty
            - w["lane_change"] * lane_change_penalty
        )

        components = {
            "phi_speed": phi_speed,
            "phi_lane": phi_lane,
            "phi_headway": phi_headway,
            "phi_survival": phi_survival,
            "collision_penalty": collision_penalty,
            "lane_change_penalty": lane_change_penalty,
            "total": float(reward),
            "speed_mps": speed,
        }
        return float(reward), components

    def _speed_term(self, speed_mps: float) -> float:
        v_min = self.params["speed_min_mps"]
        v_max = self.params["speed_max_mps"]
        if v_max <= v_min:
            return 0.0
        normalized = (speed_mps - v_min) / (v_max - v_min)
        return float(np.clip(normalized, 0.0, 1.0))

    def _lane_term(self, lane_id: int | None, lanes_count: int) -> float:
        if lane_id is None or lanes_count <= 1:
            return 0.0
        # Prefer rightmost lane (higher index) for disciplined highway driving.
        return float(lane_id) / float(lanes_count - 1)

    def _headway_term(self, vehicle: Any) -> float:
        """Reward maintaining safe following distance; penalize tailgating."""
        front_vehicle = self._front_vehicle(vehicle)
        if front_vehicle is None:
            return 1.0

        distance = self._longitudinal_gap(vehicle, front_vehicle)
        safe = self.params["safe_headway_m"]
        minimum = self.params["min_headway_m"]

        if distance >= safe:
            return 1.0
        if distance <= minimum:
            return 0.0
        return float((distance - minimum) / (safe - minimum))

    def _front_vehicle(self, vehicle: Any) -> Any | None:
        road = getattr(vehicle, "road", None)
        if road is None:
            return None
        try:
            front, _rear = road.neighbour_vehicles(vehicle)
            return front
        except Exception:
            return None

    def _longitudinal_gap(self, ego: Any, other: Any) -> float:
        try:
            return float(abs(ego.lane_distance_to(other)))
        except Exception:
            ego_x = float(ego.position[0])
            other_x = float(other.position[0])
            return max(other_x - ego_x, 0.0)

    def _current_lane_id(self) -> int | None:
        vehicle = self._ego_vehicle()
        if vehicle is None:
            return None
        lane_index = getattr(vehicle, "lane_index", None)
        if lane_index is None:
            return None
        return int(lane_index[2])

    def _ego_vehicle(self) -> Any | None:
        unwrapped = self.unwrapped
        vehicle = getattr(unwrapped, "vehicle", None)
        if vehicle is not None:
            return vehicle
        controlled = getattr(unwrapped, "controlled_vehicles", [])
        if controlled:
            return controlled[0]
        return None
