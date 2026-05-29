"""Environment factory and shared helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import highway_env  # noqa: F401  # registers highway environments
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from src.config import (
    ENV_ID,
    HIGHWAY_ENV_CONFIG,
    METRICS_JSON,
    SEED,
)
from src.custom_reward import CustomHighwayRewardWrapper


class EpisodeStatsWrapper(gym.Wrapper):
    """Accumulate per-episode speed and collision flags for metric logging."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._speeds: list[float] = []
        self._crashed = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        self._speeds = []
        self._crashed = False
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, Any, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        speed = float(info.get("speed_mps", info.get("speed", 0.0)))
        if speed > 0.0:
            self._speeds.append(speed)
        if info.get("crashed", False):
            self._crashed = True
        if terminated or truncated:
            info["episode_mean_speed_mps"] = (
                float(np.mean(self._speeds)) if self._speeds else 0.0
            )
            info["episode_crashed"] = self._crashed
        return obs, reward, terminated, truncated, info


def make_highway_env(
    *,
    render_mode: str | None = None,
    seed: int | None = SEED,
) -> gym.Env:
    """Create a single highway-v0 environment with custom reward shaping."""
    config = dict(HIGHWAY_ENV_CONFIG)
    env = gym.make(ENV_ID, render_mode=render_mode, config=config)
    env = CustomHighwayRewardWrapper(env)
    env = EpisodeStatsWrapper(env)
    env.reset(seed=seed)
    return env


def make_monitored_env(rank: int, seed: int) -> Callable[[], gym.Env]:
    """Factory for vectorized training environments."""

    def _init() -> gym.Env:
        env_seed = seed + rank
        env = make_highway_env(seed=env_seed)
        log_dir = Path(__file__).resolve().parent.parent / "logs" / "monitor"
        log_dir.mkdir(parents=True, exist_ok=True)
        env = Monitor(env, filename=str(log_dir / f"env_{rank}"))
        return env

    return _init


def make_vec_training_env(n_envs: int, seed: int) -> VecEnv:
    """CPU-safe vectorized environment (DummyVecEnv, no subprocess overhead)."""
    env_fns = [make_monitored_env(rank=i, seed=seed) for i in range(n_envs)]
    return DummyVecEnv(env_fns)


def ensure_project_dirs() -> None:
    """Create output directories if missing."""
    from src.config import ASSETS_DIR, LOGS_DIR, MODELS_DIR, VIDEOS_DIR

    for directory in (ASSETS_DIR, LOGS_DIR, MODELS_DIR, VIDEOS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_metrics_json(metrics: dict[str, Any], path: Path | None = None) -> Path:
    """Persist evaluation metrics for README reporting."""
    output = path if path is not None else METRICS_JSON
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return output


def load_metrics_json(path: Path | None = None) -> dict[str, Any]:
    """Load metrics written by training or evaluation."""
    input_path = path if path is not None else METRICS_JSON
    if not input_path.exists():
        return {}
    with input_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
