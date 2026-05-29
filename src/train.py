"""Train PPO agent on highway-v0 with TensorBoard logging and checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList

from src.callbacks import (
    FractionCheckpointCallback,
    TrainingMetricsCallback,
    aggregate_metrics_from_csv,
)
from src.config import (
    CHECKPOINT_FRACTIONS,
    METRICS_CSV,
    METRICS_JSON,
    MODELS_DIR,
    N_ENVS,
    PPO_CONFIG,
    SEED,
    TENSORBOARD_DIR,
    TOTAL_TIMESTEPS,
)
from src.utils import ensure_project_dirs, make_vec_training_env, save_metrics_json, set_global_seed


def train(total_timesteps: int = TOTAL_TIMESTEPS, seed: int = SEED) -> Path:
    """Run full PPO training pipeline on CPU."""
    ensure_project_dirs()
    set_global_seed(seed)

    env = make_vec_training_env(n_envs=N_ENVS, seed=seed)

    checkpoint_cb = FractionCheckpointCallback(
        fractions=CHECKPOINT_FRACTIONS,
        total_timesteps=total_timesteps,
        save_dir=MODELS_DIR,
        verbose=1,
    )
    metrics_cb = TrainingMetricsCallback(csv_path=METRICS_CSV, verbose=0)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        device="cpu",
        seed=seed,
        tensorboard_log=str(TENSORBOARD_DIR),
        verbose=1,
        **PPO_CONFIG,
    )

    callbacks = CallbackList([checkpoint_cb, metrics_cb])
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=False,
        tb_log_name="ppo_highway",
    )

    final_path = MODELS_DIR / "checkpoint_100pct"
    model.save(str(final_path))
    env.close()

    summary = aggregate_metrics_from_csv(METRICS_CSV)
    if not summary:
        print("Warning: no episode metrics in CSV; run evaluate for README stats.")
    summary["total_timesteps"] = total_timesteps
    summary["algorithm"] = "PPO"
    summary["environment"] = "highway-v0"
    save_metrics_json(summary)

    print("\n=== Training summary ===")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nTensorBoard: tensorboard --logdir {TENSORBOARD_DIR}")
    print(f"Metrics JSON: {METRICS_JSON}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on highway-v0 (CPU).")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help="Total training timesteps.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    args = parser.parse_args()
    train(total_timesteps=args.timesteps, seed=args.seed)


if __name__ == "__main__":
    main()
