"""Training callbacks: fractional checkpoints and metric logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.config import CHECKPOINT_FRACTIONS, METRICS_CSV, TOTAL_TIMESTEPS


class FractionCheckpointCallback(BaseCallback):
    """Save model checkpoints at 0%, 25%, 50%, 75%, and 100% of training."""

    def __init__(
        self,
        fractions: tuple[float, ...],
        total_timesteps: int,
        save_dir: Path,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.fractions = fractions
        self.total_timesteps = total_timesteps
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._saved: set[float] = set()

    def _on_training_start(self) -> None:
        self._maybe_save(0.0)

    def _on_step(self) -> bool:
        progress = self.num_timesteps / max(self.total_timesteps, 1)
        for fraction in self.fractions:
            if fraction == 0.0:
                continue
            if progress >= fraction and fraction not in self._saved:
                self._maybe_save(fraction)
        return True

    def _on_training_end(self) -> None:
        self._maybe_save(1.0)

    def _maybe_save(self, fraction: float) -> None:
        if fraction in self._saved:
            return
        pct = int(round(fraction * 100))
        path = self.save_dir / f"checkpoint_{pct:03d}pct"
        self.model.save(str(path))
        self._saved.add(fraction)
        if self.verbose:
            print(f"[Checkpoint] Saved {pct}% model to {path}.zip")


class TrainingMetricsCallback(BaseCallback):
    """
    Log episode-level statistics to CSV for plotting and README metrics.

    Tracks: reward, speed, collision rate, episode length.
    """

    def __init__(self, csv_path: Path, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._episode_idx = 0

    def _on_training_start(self) -> None:
        """Overwrite metrics so plots reflect only the current training run."""
        self._episode_idx = 0
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(METRICS_COLUMNS)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos")
        if not infos:
            return True

        for info in infos:
            if not isinstance(info, dict):
                continue
            episode = info.get("episode")
            if episode is None:
                continue

            self._episode_idx += 1
            reward = float(episode["r"])
            length = int(episode["l"])
            collided = 1.0 if info.get(
                "episode_crashed", info.get("crashed", False)
            ) else 0.0
            speed = float(
                info.get(
                    "episode_mean_speed_mps",
                    info.get("speed", info.get("speed_mps", 0.0)),
                )
            )

            row = [
                self.num_timesteps,
                self._episode_idx,
                reward,
                length,
                speed,
                collided,
            ]
            with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(row)

            self.logger.record("custom/episode_reward", reward)
            self.logger.record("custom/episode_length", length)
            self.logger.record("custom/mean_speed_mps", speed)
            self.logger.record("custom/collision", collided)
        return True


METRICS_COLUMNS: list[str] = [
    "timestep",
    "episode",
    "episode_reward",
    "episode_length",
    "mean_speed_mps",
    "collided",
]


def load_metrics_dataframe(csv_path: Path):
    """Load metrics CSV, repairing files written without a header row."""
    import pandas as pd

    if not csv_path.exists():
        return pd.DataFrame()

    frame = pd.read_csv(csv_path)
    if "episode_reward" in frame.columns:
        return frame

    # Legacy/partial runs may lack headers — re-read with explicit column names.
    return pd.read_csv(csv_path, names=METRICS_COLUMNS)


def aggregate_metrics_from_csv(csv_path: Path) -> dict[str, Any]:
    """Compute summary statistics from the training metrics CSV."""
    frame = load_metrics_dataframe(csv_path)
    if frame.empty:
        return {}

    return {
        "average_reward": float(frame["episode_reward"].mean()),
        "average_episode_length": float(frame["episode_length"].mean()),
        "average_speed_mps": float(frame["mean_speed_mps"].mean()),
        "collision_rate": float(frame["collided"].mean()),
        "num_episodes_logged": int(len(frame)),
    }
