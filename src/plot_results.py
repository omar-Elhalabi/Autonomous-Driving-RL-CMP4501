"""Generate reward vs. training steps plot from logged metrics."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.callbacks import METRICS_COLUMNS, load_metrics_dataframe
from src.config import METRICS_CSV, REWARD_PLOT_PATH
from src.utils import ensure_project_dirs


def clean_training_metrics_csv(
    csv_path: Path,
    *,
    backup: bool = True,
) -> pd.DataFrame:
    """
    De-interleave polluted CSV rows and keep one row per episode.

    Interrupted or concurrent runs may append rows in file order while timesteps
    and episode indices belong to separate monotonic streams. Sorting by timestep
    before segmentation creates artificial diagonal lines on the plot.
    """
    frame = load_metrics_dataframe(csv_path)
    if frame.empty:
        return frame

    if backup and csv_path.exists():
        backup_path = csv_path.with_suffix(".csv.bak")
        shutil.copy2(csv_path, backup_path)

    # One row per episode: keep the last logged row in original file order.
    frame["_row_order"] = np.arange(len(frame))
    frame = (
        frame.sort_values("_row_order")
        .groupby("episode", as_index=False)
        .last()
        .drop(columns=["_row_order"])
    )
    frame = frame.sort_values("episode", kind="mergesort").reset_index(drop=True)

    frame.to_csv(csv_path, index=False)
    return frame


def extract_contiguous_timestep_segments(
    frame: pd.DataFrame,
    *,
    max_timestep_gap: float = 5_000.0,
) -> list[pd.DataFrame]:
    """
    Split into contiguous training windows preserving row order.

    Does not sort the frame. Breaks on backward timesteps, large forward gaps
    (missing logs between runs), or non-consecutive episode indices.
    """
    if frame.empty:
        return []

    segments: list[pd.DataFrame] = []
    start = 0
    for idx in range(1, len(frame)):
        prev = frame.iloc[idx - 1]
        curr = frame.iloc[idx]
        timestep_gap = float(curr["timestep"]) - float(prev["timestep"])
        episode_gap = int(curr["episode"]) - int(prev["episode"])
        is_break = (
            timestep_gap < 0
            or timestep_gap > max_timestep_gap
            or episode_gap > 1
        )
        if is_break:
            segments.append(frame.iloc[start:idx].copy())
            start = idx
    segments.append(frame.iloc[start:].copy())
    return segments


def select_primary_training_run(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Keep all segments from the cleaned run, ordered by time.

    Concatenates contiguous timestep blocks (e.g. early + late logging windows)
    without sorting by timestep globally (which would interleave streams).
    """
    segments = extract_contiguous_timestep_segments(frame)
    if not segments:
        return frame

    segments.sort(key=lambda seg: seg["timestep"].min())
    return pd.concat(segments, ignore_index=True)


def plot_reward_curve(
    csv_path: Path = METRICS_CSV,
    output_path: Path = REWARD_PLOT_PATH,
    window: int = 15,
    *,
    clean_csv: bool = True,
) -> Path:
    """Plot smoothed episode reward against training timesteps."""
    ensure_project_dirs()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Metrics CSV not found at {csv_path}. Run training first: "
            "python -m src.train"
        )

    if clean_csv:
        frame = clean_training_metrics_csv(csv_path)
    else:
        frame = load_metrics_dataframe(csv_path)

    if frame.empty:
        raise ValueError("Metrics CSV is empty.")

    frame = select_primary_training_run(frame)
    if frame.empty:
        raise ValueError("No valid training segment found in metrics CSV.")

    segments = extract_contiguous_timestep_segments(frame)

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")
    fig, ax = plt.subplots(figsize=(10, 5.5))

    total_plotted = 0
    for segment in segments:
        segment = segment.copy()
        segment["smoothed_reward"] = (
            segment["episode_reward"].rolling(window=window, min_periods=1).mean()
        )
        timesteps = segment["timestep"].to_numpy()
        raw = segment["episode_reward"].to_numpy()
        smooth = segment["smoothed_reward"].to_numpy()

        ax.plot(
            timesteps,
            raw,
            alpha=0.25,
            linewidth=1.0,
            color="#6baed6",
            zorder=1,
        )
        ax.plot(
            timesteps,
            smooth,
            linewidth=2.5,
            color="#d62728",
            zorder=2,
        )
        total_plotted += len(segment)

    ax.set_title(
        "PPO Training on highway-v0 — Custom Reward vs. Timesteps",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Training timesteps", fontsize=11)
    ax.set_ylabel("Episodic return (custom reward)", fontsize=11)

    # One legend for the whole figure (avoid duplicate labels per segment).
    ax.plot([], [], alpha=0.25, color="#6baed6", label="Episode reward (raw)")
    ax.plot(
        [],
        [],
        linewidth=2.5,
        color="#d62728",
        label=f"Moving average (window={window})",
    )
    ax.legend(loc="lower right", framealpha=0.95, fontsize=10)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.35)
    ax.set_xlim(left=0)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    ts_min = int(frame["timestep"].min())
    ts_max = int(frame["timestep"].max())
    seg_info = ", ".join(
        f"{len(seg)} pts ({int(seg['timestep'].min())}–{int(seg['timestep'].max())})"
        for seg in segments
    )
    print(
        f"Saved reward plot to {output_path} "
        f"({total_plotted} episodes in {len(segments)} contiguous segment(s): {seg_info})"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training reward curve.")
    parser.add_argument("--csv", type=str, default=str(METRICS_CSV))
    parser.add_argument("--output", type=str, default=str(REWARD_PLOT_PATH))
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Skip CSV de-interleaving (not recommended).",
    )
    args = parser.parse_args()
    plot_reward_curve(
        csv_path=Path(args.csv),
        output_path=Path(args.output),
        window=args.window,
        clean_csv=not args.no_clean,
    )


if __name__ == "__main__":
    main()
