"""Central configuration for training, evaluation, and reporting."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SRC_DIR: Path = PROJECT_ROOT / "src"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
VIDEOS_DIR: Path = PROJECT_ROOT / "videos"
MODELS_DIR: Path = PROJECT_ROOT / "models"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
TENSORBOARD_DIR: Path = LOGS_DIR / "tensorboard"
METRICS_CSV: Path = LOGS_DIR / "training_metrics.csv"
METRICS_JSON: Path = ASSETS_DIR / "training_metrics.json"
REWARD_PLOT_PATH: Path = ASSETS_DIR / "reward_plot.png"
EVOLUTION_GIF_PATH: Path = ASSETS_DIR / "evolution.gif"

ENV_ID: str = "highway-v0"

# Final training budget used for submitted checkpoints and assets (~2–3 h on laptop CPU).
TOTAL_TIMESTEPS: int = 80_000
CHECKPOINT_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
N_ENVS: int = 1
SEED: int = 42

# PPO hyperparameters tuned for fast CPU training on highway-v0.
PPO_CONFIG: dict[str, Any] = {
    "learning_rate": 3e-4,
    "n_steps": 512,
    "batch_size": 64,
    "n_epochs": 5,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "policy_kwargs": {"net_arch": dict(pi=[128, 128], vf=[128, 128])},
}

# Highway-env configuration passed to gymnasium.make().
HIGHWAY_ENV_CONFIG: dict[str, Any] = {
    "lanes_count": 4,
    "vehicles_count": 25,
    "duration": 40,
    "simulation_frequency": 15,
    "policy_frequency": 1,
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 5,
        "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
        "absolute": False,
        "normalize": True,
    },
    "action": {"type": "DiscreteMetaAction"},
    "offscreen_rendering": False,
    "render_agent": False,
    # Base env rewards are replaced by CustomHighwayRewardWrapper.
    "collision_reward": 0.0,
    "high_speed_reward": 0.0,
    "right_lane_reward": 0.0,
    "lane_change_reward": 0.0,
    "normalize_reward": False,
}

# Custom reward weights (documented in README LaTeX).
REWARD_WEIGHTS: dict[str, float] = {
    "speed": 0.35,
    "lane": 0.20,
    "headway": 0.25,
    "survival": 0.15,
    "collision": 1.0,
    "lane_change": 0.05,
}

REWARD_PARAMS: dict[str, float] = {
    "speed_min_mps": 20.0,
    "speed_max_mps": 30.0,
    "safe_headway_m": 12.0,
    "min_headway_m": 3.0,
}

EVAL_EPISODES: int = 20
RECORD_EPISODES_PER_STAGE: int = 1
RECORD_STEPS: int = 40
# Weaker mid-training checkpoint for clearer evolution GIF (vs 50%).
EVOLUTION_HALF_CHECKPOINT: str = "checkpoint_025pct"
RECORD_TITLE_FRAMES: int = 12
RECORD_FPS: int = 8


@dataclass
class CheckpointNames:
    """Standard checkpoint filenames (0%–100%)."""

    fractions: tuple[float, ...] = field(default=CHECKPOINT_FRACTIONS)

    def path_for_fraction(self, fraction: float) -> Path:
        pct = int(round(fraction * 100))
        return MODELS_DIR / f"checkpoint_{pct:03d}pct"

    @property
    def untrained(self) -> Path:
        return self.path_for_fraction(0.0)

    @property
    def half_trained(self) -> Path:
        return self.path_for_fraction(0.50)

    @property
    def fully_trained(self) -> Path:
        return self.path_for_fraction(1.0)
