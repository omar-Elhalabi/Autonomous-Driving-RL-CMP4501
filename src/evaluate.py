"""Evaluate saved checkpoints and export README metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from src.config import (
    CHECKPOINT_FRACTIONS,
    EVAL_EPISODES,
    METRICS_JSON,
    MODELS_DIR,
)
from src.utils import make_highway_env, save_metrics_json, set_global_seed


def evaluate_model(
    model_path: Path,
    n_episodes: int = EVAL_EPISODES,
    seed: int = 42,
) -> dict[str, Any]:
    """Run deterministic evaluation episodes and aggregate metrics."""
    set_global_seed(seed)
    env = make_highway_env(render_mode=None, seed=seed)
    model = PPO.load(str(model_path), device="cpu")

    rewards: list[float] = []
    lengths: list[int] = []
    speeds: list[float] = []
    collisions: list[int] = []

    for episode in range(n_episodes):
        obs, _info = env.reset(seed=seed + episode)
        done = False
        truncated = False
        ep_reward = 0.0
        ep_speeds: list[float] = []
        crashed = False
        steps = 0

        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += float(reward)
            steps += 1
            speed = float(info.get("speed", info.get("speed_mps", 0.0)))
            if speed > 0:
                ep_speeds.append(speed)
            if info.get("crashed", False):
                crashed = True

        rewards.append(ep_reward)
        lengths.append(steps)
        speeds.append(float(np.mean(ep_speeds)) if ep_speeds else 0.0)
        collisions.append(1 if crashed else 0)

    env.close()

    return {
        "checkpoint": model_path.name,
        "average_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "average_episode_length": float(np.mean(lengths)),
        "average_speed_mps": float(np.mean(speeds)),
        "collision_rate": float(np.mean(collisions)),
        "eval_episodes": n_episodes,
    }


def evaluate_all_checkpoints(
    n_episodes: int = EVAL_EPISODES,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate every fractional checkpoint for comparative reporting."""
    results: dict[str, Any] = {"checkpoints": {}}
    for fraction in CHECKPOINT_FRACTIONS:
        pct = int(round(fraction * 100))
        path = MODELS_DIR / f"checkpoint_{pct:03d}pct.zip"
        if not path.exists():
            path = MODELS_DIR / f"checkpoint_{pct:03d}pct"
        if not path.exists():
            print(f"[Skip] Missing checkpoint: checkpoint_{pct:03d}pct")
            continue
        metrics = evaluate_model(path, n_episodes=n_episodes, seed=seed)
        results["checkpoints"][f"{pct}pct"] = metrics

    if results["checkpoints"]:
        fully = results["checkpoints"].get("100pct") or next(
            iter(results["checkpoints"].values())
        )
        results.update(
            {
                "average_reward": fully["average_reward"],
                "average_episode_length": fully["average_episode_length"],
                "average_speed_mps": fully["average_speed_mps"],
                "collision_rate": fully["collision_rate"],
            }
        )
    save_metrics_json(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PPO checkpoints.")
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Path to a single model (.zip). If empty, evaluate all checkpoints.",
    )
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.model:
        metrics = evaluate_model(Path(args.model), n_episodes=args.episodes, seed=args.seed)
        save_metrics_json(metrics)
    else:
        metrics = evaluate_all_checkpoints(n_episodes=args.episodes, seed=args.seed)

    print("\n=== Evaluation results ===")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"\nSaved to {METRICS_JSON}")


if __name__ == "__main__":
    main()
