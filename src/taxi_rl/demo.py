"""Demonstration system: load a trained policy, roll it out greedily, render the
environment and export terminal, GIF and MP4 demonstrations with on-frame
statistics (selected action, step reward, cumulative reward)."""

from __future__ import annotations

import pathlib
from typing import Optional

import numpy as np

from .config import ACTION_NAMES
from .env_utils import get_action_mask, make_env
from .io_utils import DEMOS_DIR, MODELS_DIR


def load_q_table(path: str | pathlib.Path) -> np.ndarray:
    """Load a Q-table saved by the experiment runner (``.npy`` or run ``.npz``)."""
    path = pathlib.Path(path)
    if path.suffix == ".npz":
        return np.load(path)["q_table"]
    return np.load(path)


def _greedy(q_row: np.ndarray, mask: Optional[np.ndarray]) -> int:
    if mask is not None:
        valid = np.flatnonzero(mask)
        return int(valid[np.argmax(q_row[valid])])
    return int(np.argmax(q_row))


def rollout(q_table, seed=0, use_action_mask=False, render_mode=None,
            max_steps=200):
    """Run one greedy episode, returning frames (if rendering) and a transcript."""
    env = make_env(render_mode=render_mode, max_episode_steps=max_steps)
    obs, info = env.reset(seed=seed)
    mask = get_action_mask(info) if use_action_mask else None
    frames, transcript = [], []
    total_r, step, terminated, truncated = 0.0, 0, False, False
    if render_mode == "rgb_array":
        frames.append((env.render(), "Start", 0.0, 0.0, 0))
    while not (terminated or truncated):
        action = _greedy(q_table[obs], mask)
        obs, reward, terminated, truncated, info = env.step(action)
        mask = get_action_mask(info) if use_action_mask else None
        total_r += reward
        step += 1
        transcript.append({"step": step, "action": ACTION_NAMES[action],
                           "reward": reward, "total": total_r,
                           "state": int(obs)})
        if render_mode == "rgb_array":
            frames.append((env.render(), ACTION_NAMES[action], reward, total_r, step))
        elif render_mode == "ansi":
            frames.append((env.render(), ACTION_NAMES[action], reward, total_r, step))
    env.close()
    return frames, transcript, {"reward": total_r, "steps": step,
                                "success": bool(terminated)}


# --------------------------------------------------------------------------- #
# Frame annotation
# --------------------------------------------------------------------------- #
def _annotate(frame: np.ndarray, action: str, reward: float, total: float,
              step: int, header: int = 64) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(frame)
    w, h = img.size
    canvas = Image.new("RGB", (w, h + header), "white")
    canvas.paste(img, (0, header))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        small = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
        small = font
    draw.text((8, 6), f"Step {step:3d}   Action: {action}", fill="black", font=font)
    color = (200, 0, 0) if reward < 0 else (0, 140, 0)
    draw.text((8, 34), f"Reward: {reward:+.0f}    Cumulative: {total:+.0f}",
              fill=color, font=small)
    return np.asarray(canvas)


def export_gif(q_table, path: Optional[str] = None, seed=0, fps=3,
               use_action_mask=False) -> pathlib.Path:
    import imageio.v2 as imageio
    frames, _, stats = rollout(q_table, seed=seed, use_action_mask=use_action_mask,
                               render_mode="rgb_array")
    annotated = [_annotate(f, a, r, t, s) for (f, a, r, t, s) in frames]
    path = pathlib.Path(path) if path else DEMOS_DIR / f"taxi_demo_seed{seed}.gif"
    imageio.mimsave(path, annotated, fps=fps, loop=0)
    return path


def export_mp4(q_table, path: Optional[str] = None, seed=0, fps=3,
               use_action_mask=False) -> Optional[pathlib.Path]:
    import imageio.v2 as imageio
    frames, _, stats = rollout(q_table, seed=seed, use_action_mask=use_action_mask,
                               render_mode="rgb_array")
    annotated = [_annotate(f, a, r, t, s) for (f, a, r, t, s) in frames]
    path = pathlib.Path(path) if path else DEMOS_DIR / f"taxi_demo_seed{seed}.mp4"
    try:
        imageio.mimsave(path, annotated, fps=fps, codec="libx264",
                        macro_block_size=None)
    except Exception as exc:  # ffmpeg missing
        print(f"[demo] MP4 export skipped ({exc}). GIF is available instead.")
        return None
    return path


def terminal_demo(q_table, seed=0, use_action_mask=False, episodes=1) -> None:
    """Print a text rendering of greedy episodes with per-step statistics."""
    for ep in range(episodes):
        frames, transcript, stats = rollout(
            q_table, seed=seed + ep, use_action_mask=use_action_mask,
            render_mode="ansi")
        print("=" * 60)
        print(f"Episode {ep + 1} (seed={seed + ep})")
        print("=" * 60)
        for (render, action, reward, total, step) in frames:
            print(render)
            print(f"  step={step:3d}  action={action:8s} "
                  f"reward={reward:+.0f}  cumulative={total:+.0f}")
        verdict = "DELIVERED [success]" if stats["success"] else "TIMED OUT [fail]"
        print(f"--> {verdict}  total reward={stats['reward']:+.0f}  "
              f"steps={stats['steps']}\n")


def _find_default_model() -> Optional[pathlib.Path]:
    for pat in ("main__q_learning__mask0__seed0.npy", "*q_learning*seed0.npy", "*.npy"):
        hits = sorted(MODELS_DIR.glob(pat))
        if hits:
            return hits[0]
    runs = sorted((MODELS_DIR.parent / "results" / "runs").glob("main__q_learning*seed0.npz"))
    return runs[0] if runs else None


def main(argv=None):
    import argparse
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Demonstrate a trained Taxi policy.")
    ap.add_argument("--model", default=None, help="path to a saved Q-table (.npy/.npz)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask", action="store_true", help="use action masking")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--mp4", action="store_true")
    ap.add_argument("--terminal", action="store_true")
    ap.add_argument("--episodes", type=int, default=1)
    args = ap.parse_args(argv)

    model = pathlib.Path(args.model) if args.model else _find_default_model()
    if model is None:
        raise SystemExit("No trained model found. Run experiments first.")
    qt = load_q_table(model)
    print(f"Loaded policy from {model}")

    if not (args.gif or args.mp4 or args.terminal):
        args.terminal = True  # default action
    if args.gif:
        print("GIF:", export_gif(qt, seed=args.seed, use_action_mask=args.mask))
    if args.mp4:
        print("MP4:", export_mp4(qt, seed=args.seed, use_action_mask=args.mask))
    if args.terminal:
        terminal_demo(qt, seed=args.seed, use_action_mask=args.mask,
                      episodes=args.episodes)


if __name__ == "__main__":
    main()
