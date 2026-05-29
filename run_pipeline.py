#!/usr/bin/env python3
"""End-to-end pipeline: train, plot, evaluate, record evolution GIF."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(command: list[str]) -> None:
    print(f"\n>>> {' '.join(command)}")
    subprocess.run(command, check=True, cwd=Path(__file__).resolve().parent)


def main() -> None:
    python = sys.executable
    # ~2–3 h on laptop CPU at TOTAL_TIMESTEPS=80_000
    run([python, "-m", "src.train"])
    run([python, "-m", "src.plot_results"])
    run([python, "-m", "src.evaluate"])
    run([python, "-m", "src.record_video"])
    run([python, "-m", "src.generate_report"])
    print("\nPipeline complete. See assets/ and README.md.")


if __name__ == "__main__":
    main()
