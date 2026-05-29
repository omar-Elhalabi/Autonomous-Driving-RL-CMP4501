"""Print README-ready metrics table from assets/training_metrics.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import METRICS_JSON


def format_metrics_table(metrics_path: Path) -> str:
    """Build a Markdown table for pasting into README."""
    if not metrics_path.exists():
        return "Metrics file not found. Run: python -m src.evaluate"

    with metrics_path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    fully = data.get("checkpoints", {}).get("100pct", data)
    rows = [
        ("Average reward", fully.get("average_reward", "N/A")),
        ("Average speed (m/s)", fully.get("average_speed_mps", "N/A")),
        ("Collision rate", fully.get("collision_rate", "N/A")),
        ("Average episode length", fully.get("average_episode_length", "N/A")),
    ]

    lines = [
        "| Metric | Value |",
        "|--------|-------|",
    ]
    for name, value in rows:
        if isinstance(value, float):
            value = f"{value:.3f}"
        lines.append(f"| {name} | {value} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate README metrics table.")
    parser.add_argument("--path", type=str, default=str(METRICS_JSON))
    args = parser.parse_args()
    print(format_metrics_table(Path(args.path)))


if __name__ == "__main__":
    main()
