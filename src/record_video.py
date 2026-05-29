"""Record evolution GIF: untrained, half-trained (25%), fully trained (100%)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from src.config import (
    EVOLUTION_GIF_PATH,
    EVOLUTION_HALF_CHECKPOINT,
    MODELS_DIR,
    RECORD_EPISODES_PER_STAGE,
    RECORD_FPS,
    RECORD_STEPS,
    RECORD_TITLE_FRAMES,
)
from src.utils import ensure_project_dirs, make_highway_env, set_global_seed


def _resolve_checkpoint(stem: str) -> Path:
    """Resolve checkpoint path with or without .zip extension."""
    path = MODELS_DIR / stem
    zip_path = Path(str(path) + ".zip")
    if zip_path.exists():
        return zip_path
    if path.exists():
        return path
    raise FileNotFoundError(f"Checkpoint not found: {stem}")


def _capture_episode_frames(
    model: PPO | None,
    seed: int,
    max_steps: int,
    *,
    random_actions: bool = False,
    stochastic: bool = False,
) -> List[np.ndarray]:
    """Render one episode and return RGB frames."""
    env = make_highway_env(render_mode="rgb_array", seed=seed)
    obs, _info = env.reset(seed=seed)
    frames: List[np.ndarray] = []

    for _ in range(max_steps):
        if random_actions:
            action = env.action_space.sample()
        else:
            assert model is not None
            action, _ = model.predict(obs, deterministic=not stochastic)
        obs, _reward, done, truncated, _info = env.step(action)
        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))
        if done or truncated:
            break

    env.close()
    return frames


def _label_frame(frame: np.ndarray, label: str) -> np.ndarray:
    """Add a visible title bar on each gameplay frame."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    bar_height = 36
    draw.rectangle([0, 0, image.width, bar_height], fill=(15, 15, 15))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 8), label, fill=(255, 255, 255), font=font)
    return np.asarray(image)


def _title_card(
    text: str,
    subtitle: str,
    size: Tuple[int, int],
    *,
    bg: Tuple[int, int, int] = (25, 35, 55),
) -> np.ndarray:
    """Full-frame title card shown between stages."""
    width, height = size
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22
        )
        sub_font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 14
        )
    except OSError:
        title_font = ImageFont.load_default()
        sub_font = title_font

    draw.text((width // 2, height // 2 - 20), text, fill=(255, 255, 255), font=title_font, anchor="mm")
    draw.text((width // 2, height // 2 + 18), subtitle, fill=(200, 210, 230), font=sub_font, anchor="mm")
    return np.asarray(image)


def record_evolution_gif(
    output_path: Path = EVOLUTION_GIF_PATH,
    seed: int = 42,
) -> Path:
    """
    Sequential GIF for README: random → 25% checkpoint → 100% checkpoint.

    Half-trained uses stochastic actions to show visible mistakes vs final policy.
    """
    ensure_project_dirs()
    set_global_seed(seed)

    stages = [
        (
            "STAGE 1 — Untrained",
            "Random actions (no learned policy)",
            None,
            {"random_actions": True, "stochastic": False, "ep_seed": seed},
        ),
        (
            "STAGE 2 — Half-trained (25%)",
            f"Checkpoint: {EVOLUTION_HALF_CHECKPOINT}",
            _resolve_checkpoint(EVOLUTION_HALF_CHECKPOINT),
            {"random_actions": False, "stochastic": True, "ep_seed": seed + 100},
        ),
        (
            "STAGE 3 — Fully trained (100%)",
            "Checkpoint: checkpoint_100pct",
            _resolve_checkpoint("checkpoint_100pct"),
            {"random_actions": False, "stochastic": False, "ep_seed": seed + 200},
        ),
    ]

    all_frames: List[np.ndarray] = []
    frame_size: Tuple[int, int] | None = None

    for title, subtitle, checkpoint, options in stages:
        model = None if checkpoint is None else PPO.load(str(checkpoint), device="cpu")

        for ep in range(RECORD_EPISODES_PER_STAGE):
            ep_seed = int(options["ep_seed"]) + ep
            gameplay = _capture_episode_frames(
                model=model,
                seed=ep_seed,
                max_steps=RECORD_STEPS,
                random_actions=bool(options["random_actions"]),
                stochastic=bool(options["stochastic"]),
            )
            if not gameplay:
                continue

            if frame_size is None:
                h, w = gameplay[0].shape[:2]
                frame_size = (w, h)

            if not all_frames:
                for _ in range(RECORD_TITLE_FRAMES):
                    all_frames.append(_title_card(title, subtitle, frame_size))
            else:
                for _ in range(RECORD_TITLE_FRAMES):
                    all_frames.append(_title_card(title, subtitle, frame_size))

            stage_label = title.replace("STAGE ", "").replace(" — ", ": ")
            for idx, frame in enumerate(gameplay):
                bar = f"{stage_label}  |  step {idx + 1}/{len(gameplay)}"
                all_frames.append(_label_frame(frame, bar))

    if not all_frames:
        raise RuntimeError("No frames captured; train models before recording.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, all_frames, fps=RECORD_FPS, loop=0)
    print(f"Saved evolution GIF to {output_path} ({len(all_frames)} frames)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Record training evolution GIF.")
    parser.add_argument("--output", type=str, default=str(EVOLUTION_GIF_PATH))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    record_evolution_gif(output_path=Path(args.output), seed=args.seed)


if __name__ == "__main__":
    main()
