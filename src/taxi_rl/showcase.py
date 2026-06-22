"""High-quality demonstration video for a trained Taxi policy.

Renders several greedy episodes back-to-back into a polished MP4 (and a lighter
GIF) with a heads-up display: title bar, upscaled environment, an action
indicator (directional arrows / pickup / drop-off), per-step and cumulative
reward, live passenger status, and per-episode title & summary cards.
"""

from __future__ import annotations

import pathlib
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import ACTION_NAMES
from .env_utils import get_action_mask, make_env
from .io_utils import DEMOS_DIR

# ---- palette -------------------------------------------------------------- #
BG = (22, 26, 36)
PANEL = (34, 40, 54)
PANEL_HI = (44, 52, 70)
ACCENT = (0, 188, 148)
ACCENT_RED = (226, 92, 92)
ACCENT_BLUE = (86, 156, 230)
GOLD = (240, 196, 84)
TEXT = (236, 240, 248)
MUTED = (150, 162, 184)

LOC_NAMES = ["Red", "Green", "Yellow", "Blue"]


def _font(size: int, bold: bool = False):
    for name in ([] if not bold else ["arialbd.ttf", "Arial Bold.ttf"]) + \
                ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


F_TITLE = _font(30, bold=True)
F_SUB = _font(18)
F_BIG = _font(34, bold=True)
F_MED = _font(22, bold=True)
F_SMALL = _font(17)
F_TINY = _font(14)


def _rounded(draw, box, radius, fill):
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def _text_center(draw, cx, y, text, font, fill):
    w = draw.textlength(text, font=font)
    draw.text((cx - w / 2, y), text, font=font, fill=fill)


def _action_icon(draw, x, y, size, action_idx, active=True):
    """Draw an action indicator tile with a directional arrow or P/D badge."""
    color = ACCENT if active else MUTED
    _rounded(draw, [x, y, x + size, y + size], 14, PANEL_HI)
    cx, cy = x + size / 2, y + size / 2
    s = size * 0.26
    if action_idx == 0:      # South (down)
        draw.polygon([(cx - s, cy - s * 0.6), (cx + s, cy - s * 0.6), (cx, cy + s)], fill=color)
    elif action_idx == 1:    # North (up)
        draw.polygon([(cx - s, cy + s * 0.6), (cx + s, cy + s * 0.6), (cx, cy - s)], fill=color)
    elif action_idx == 2:    # East (right)
        draw.polygon([(cx - s * 0.6, cy - s), (cx - s * 0.6, cy + s), (cx + s, cy)], fill=color)
    elif action_idx == 3:    # West (left)
        draw.polygon([(cx + s * 0.6, cy - s), (cx + s * 0.6, cy + s), (cx - s, cy)], fill=color)
    elif action_idx == 4:    # Pickup
        draw.ellipse([cx - s, cy - s, cx + s, cy + s], outline=GOLD, width=3)
        _text_center(draw, cx, cy - s * 0.95, "P", F_MED, GOLD)
    else:                    # Dropoff
        draw.ellipse([cx - s, cy - s, cx + s, cy + s], outline=ACCENT, width=3)
        _text_center(draw, cx, cy - s * 0.95, "D", F_MED, ACCENT)


def _passenger_status(decoded, delivered):
    _, _, pass_idx, dest_idx = decoded
    dest = LOC_NAMES[dest_idx]
    if delivered:
        return f"Delivered to {dest}", ACCENT
    if pass_idx == 4:
        return f"On board  ->  {dest}", ACCENT_BLUE
    return f"Waiting at {LOC_NAMES[pass_idx]}", GOLD


def _layout(env_w, env_h, scale):
    margin = 26
    header_h = 84
    footer_h = 168
    disp_w, disp_h = env_w * scale, env_h * scale
    width = max(disp_w + 2 * margin, 640)
    height = header_h + disp_h + footer_h + margin
    width += width % 2
    height += height % 2
    return dict(margin=margin, header_h=header_h, footer_h=footer_h,
                disp_w=disp_w, disp_h=disp_h, width=width, height=height)


def _compose(env_rgb, lay, scale, meta):
    """Compose one HUD frame as a uint8 RGB numpy array."""
    canvas = Image.new("RGB", (lay["width"], lay["height"]), BG)
    draw = ImageDraw.Draw(canvas)
    W = lay["width"]

    # Header
    draw.rectangle([0, 0, W, lay["header_h"]], fill=PANEL)
    draw.rectangle([0, lay["header_h"] - 4, W, lay["header_h"]], fill=ACCENT)
    draw.text((lay["margin"], 16), "Gymnasium Taxi", font=F_TITLE, fill=TEXT)
    draw.text((lay["margin"], 52), meta["algo"], font=F_SUB, fill=ACCENT)
    ep_txt = f"Episode {meta['ep']} / {meta['n_ep']}"
    draw.text((W - lay["margin"] - draw.textlength(ep_txt, font=F_MED), 22),
              ep_txt, font=F_MED, fill=TEXT)
    seed_txt = f"seed {meta['seed']}"
    draw.text((W - lay["margin"] - draw.textlength(seed_txt, font=F_SMALL), 54),
              seed_txt, font=F_SMALL, fill=MUTED)

    # Environment (nearest-neighbour upscale to keep the grid crisp)
    env_img = Image.fromarray(env_rgb).resize((lay["disp_w"], lay["disp_h"]), Image.NEAREST)
    ex = (W - lay["disp_w"]) // 2
    ey = lay["header_h"] + lay["margin"] // 2
    canvas.paste(env_img, (ex, ey))
    draw.rectangle([ex - 1, ey - 1, ex + lay["disp_w"], ey + lay["disp_h"]],
                   outline=PANEL_HI, width=2)

    # Footer panel
    fy = ey + lay["disp_h"] + lay["margin"] // 2
    _rounded(draw, [lay["margin"], fy, W - lay["margin"], fy + lay["footer_h"] - 14], 16, PANEL)

    # Action icon + label (left)
    icon = 72
    ix, iy = lay["margin"] + 18, fy + 22
    _action_icon(draw, ix, iy, icon, meta["action_idx"], active=not meta["is_card"])
    draw.text((ix + icon + 18, fy + 20), "ACTION", font=F_TINY, fill=MUTED)
    draw.text((ix + icon + 18, fy + 38), meta["action"], font=F_BIG, fill=TEXT)

    # Stats (right) — three evenly spaced columns that fit the panel width
    rx = W // 2 + 6
    col_w = (W - lay["margin"] - 18 - rx) / 3.0
    c0, c1, c2 = rx, rx + col_w, rx + 2 * col_w
    draw.text((c0, fy + 18), "STEP", font=F_TINY, fill=MUTED)
    draw.text((c0, fy + 34), f"{meta['step']}", font=F_MED, fill=TEXT)
    draw.text((c1, fy + 18), "REWARD", font=F_TINY, fill=MUTED)
    rcol = ACCENT if meta["reward"] > 0 else (ACCENT_RED if meta["reward"] < 0 else MUTED)
    draw.text((c1, fy + 34), f"{meta['reward']:+.0f}", font=F_MED, fill=rcol)
    draw.text((c2, fy + 18), "TOTAL", font=F_TINY, fill=MUTED)
    ccol = ACCENT if meta["total"] >= 0 else ACCENT_RED
    draw.text((c2, fy + 34), f"{meta['total']:+.0f}", font=F_MED, fill=ccol)

    # Passenger status bar
    status, scol = meta["status"]
    sy = fy + 92
    _rounded(draw, [rx, sy, W - lay["margin"] - 18, sy + 40], 10, PANEL_HI)
    draw.ellipse([rx + 12, sy + 13, rx + 26, sy + 27], fill=scol)
    draw.text((rx + 38, sy + 9), status, font=F_MED, fill=TEXT)

    # Success / timeout banner
    if meta.get("banner"):
        btxt, bcol = meta["banner"]
        _rounded(draw, [lay["margin"] + 18, fy + 96, W // 2, fy + 138], 10, bcol)
        _text_center(draw, (lay["margin"] + 18 + W // 2) / 2, fy + 104, btxt, F_MED, BG)
    return np.asarray(canvas)


def _card(lay, lines, accent=ACCENT):
    """A full-canvas title/summary card."""
    canvas = Image.new("RGB", (lay["width"], lay["height"]), BG)
    draw = ImageDraw.Draw(canvas)
    cx = lay["width"] / 2
    draw.rectangle([0, 0, lay["width"], 6], fill=accent)
    y = lay["height"] / 2 - len(lines) * 26
    for txt, font, col in lines:
        _text_center(draw, cx, y, txt, font, col)
        y += font.size + 18
    return np.asarray(canvas)


def make_showcase(q_table, seeds=(0, 1, 2, 3), algo_label="Q-Learning Agent",
                  out_stem="taxi_showcase", scale: Optional[int] = None,
                  use_action_mask=False, fps=24, also_gif=True,
                  max_steps=60) -> dict:
    """Render a multi-episode showcase MP4 (+ optional GIF)."""
    import imageio.v2 as imageio

    env = make_env(render_mode="rgb_array", max_episode_steps=200)
    env.reset(seed=seeds[0])
    sample = env.render()
    env_h, env_w = sample.shape[0], sample.shape[1]
    if scale is None:
        scale = max(1, round(560 / env_w))
    lay = _layout(env_w, env_h, scale)

    timeline: list[tuple[np.ndarray, int]] = []   # (frame, n_repeats)
    hold_step = max(1, round(fps * 0.38))
    hold_card = max(1, round(fps * 1.6))
    hold_end = max(1, round(fps * 1.4))

    episode_stats = []
    for ep_i, seed in enumerate(seeds, 1):
        # Title card
        timeline.append((_card(lay, [
            (algo_label, F_TITLE, TEXT),
            (f"Episode {ep_i}  ·  seed {seed}", F_SUB, MUTED),
        ], ACCENT), hold_card))

        obs, info = env.reset(seed=seed)
        mask = get_action_mask(info) if use_action_mask else None
        total, step, terminated, truncated = 0.0, 0, False, False
        decoded = tuple(env.unwrapped.decode(obs))
        # initial frame
        meta0 = dict(algo=algo_label, ep=ep_i, n_ep=len(seeds), seed=seed,
                     action="Start", action_idx=-1, step=0, reward=0.0, total=0.0,
                     status=_passenger_status(decoded, False), is_card=False)
        timeline.append((_compose(env.render(), lay, scale, meta0), hold_step))

        while not (terminated or truncated) and step < max_steps:
            q_row = q_table[obs]
            if mask is not None:
                valid = np.flatnonzero(mask)
                action = int(valid[np.argmax(q_row[valid])])
            else:
                action = int(np.argmax(q_row))
            obs, reward, terminated, truncated, info = env.step(action)
            mask = get_action_mask(info) if use_action_mask else None
            total += reward
            step += 1
            decoded = tuple(env.unwrapped.decode(obs))
            banner = None
            if terminated:
                banner = ("DELIVERED  +20", ACCENT)
            meta = dict(algo=algo_label, ep=ep_i, n_ep=len(seeds), seed=seed,
                        action=ACTION_NAMES[action], action_idx=action, step=step,
                        reward=reward, total=total,
                        status=_passenger_status(decoded, terminated),
                        is_card=False, banner=banner)
            reps = hold_end if terminated else hold_step
            timeline.append((_compose(env.render(), lay, scale, meta), reps))

        episode_stats.append((seed, total, step, terminated))

    # Summary card
    succ = sum(1 for *_, t in episode_stats if t)
    avg_r = np.mean([r for _, r, _, _ in episode_stats])
    avg_s = np.mean([s for _, _, s, _ in episode_stats])
    timeline.append((_card(lay, [
        ("Showcase complete", F_TITLE, ACCENT),
        (f"{len(seeds)} episodes  ·  {succ}/{len(seeds)} delivered", F_SUB, TEXT),
        (f"avg reward {avg_r:+.1f}   ·   avg {avg_s:.0f} steps", F_SUB, MUTED),
    ], GOLD), hold_card * 2))
    env.close()

    # Expand timeline to frames (duplicate holds; libx264 compresses these cheaply)
    frames = []
    for frame, reps in timeline:
        frames.extend([frame] * reps)

    DEMOS_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = DEMOS_DIR / f"{out_stem}.mp4"
    out = {"mp4": None, "gif": None, "n_frames": len(frames)}
    try:
        imageio.mimsave(mp4_path, frames, fps=fps, codec="libx264",
                        quality=8, macro_block_size=None)
        out["mp4"] = mp4_path
    except Exception as exc:
        print(f"[showcase] MP4 failed ({exc})")

    if also_gif:
        # Lighter GIF: one frame per logical step (skip the heavy holds).
        gif_frames = [t[0] for t in timeline]
        gif_path = DEMOS_DIR / f"{out_stem}.gif"
        imageio.mimsave(gif_path, gif_frames, fps=3, loop=0)
        out["gif"] = gif_path
    return out


if __name__ == "__main__":
    import sys
    from .demo import _find_default_model, load_q_table
    model = _find_default_model()
    if model is None:
        sys.exit("No trained model found; run experiments first.")
    print("Model:", model)
    res = make_showcase(load_q_table(model))
    print("Wrote:", res)
