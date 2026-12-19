"""Composite Photorealistic Blender 4.5 Surgical Frames with Minimal OR Telemetry HUD.

Produces:
  - media/surgical_blender_photoreal.png   (high-res hero still for README)
  - media/surgical_blender_endoscopic.gif  (crisp 2-pass palette GIF < 6 MB)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def compose(recording_path: Path, frames_dir: Path, out_gif: Path, out_hero: Path, stride: int = 5, fps: int = 12) -> None:
    rec = json.loads(recording_path.read_text(encoding="utf-8"))
    K = len(rec["t_active"])
    frame_indices = list(range(0, K, stride))
    if frame_indices[-1] != K - 1:
        frame_indices.append(K - 1)

    f_title = _load_font(17)
    f_badge = _load_font(16)
    f_small = _load_font(13)

    h_arr = np.asarray(rec["h_vals"], dtype=float)
    min_h_mm = np.min(h_arr, axis=1) * 1e3
    mid_idx = len(frame_indices) // 2
    cbf_frames = [i for i, k in enumerate(frame_indices) if bool(rec["cbf_active"][k])]
    hero_target_idx = min(cbf_frames, key=lambda i: abs(i - mid_idx)) if cbf_frames else mid_idx

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for f_num, k in enumerate(frame_indices):
            src_png = frames_dir / f"frame_{f_num:04d}.png"
            im = Image.open(src_png).convert("RGBA")
            W, H = im.size

            overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Subtle dark glass top OR monitor bar
            draw.rectangle([(0, 0), (W, 42)], fill=(7, 13, 24, 198))
            draw.line([(0, 42), (W, 42)], fill=(30, 58, 95, 225), width=2)
            t_cur = float(rec["t_active"][k])
            h_cur = float(min_h_mm[k])
            cbf_on = bool(rec["cbf_active"][k])

            draw.text(
                (16, 11),
                "ADAPTIVE-LASSO CBF-DeePC  |  ENDOSCOPIC SURGERY (BLENDER 4.5)",
                fill=(241, 245, 249, 255), font=f_title,
            )
            right_txt = f"t = {t_cur:4.1f} s  |  h_c = {h_cur:4.1f} mm"
            right_w = draw.textlength(right_txt, font=f_badge)
            draw.text(
                (W - right_w - 18, 12),
                right_txt,
                fill=(94, 234, 212, 255), font=f_badge,
            )

            # Status pill bottom-left
            if cbf_on:
                pill_bg = (124, 45, 18, 222)
                pill_edge = (251, 146, 60, 255)
                pill_txt = "CBF-QP SAFETY FILTER ACTIVE  —  VESSEL DEFLECTION"
                txt_col = (254, 215, 170, 255)
            else:
                pill_bg = (6, 78, 59, 218)
                pill_edge = (52, 211, 153, 255)
                pill_txt = "MODEL-FREE ADAPTIVE-LASSO DeePC  —  ZERO CONTACT"
                txt_col = (167, 243, 208, 255)

            pill_w = int(draw.textlength(pill_txt, font=f_small)) + 28
            draw.rounded_rectangle([(16, H - 44), (16 + pill_w, H - 12)], radius=8, fill=pill_bg, outline=pill_edge, width=2)
            draw.text((30, H - 35), pill_txt, fill=txt_col, font=f_small)

            # Bottom-right anatomical color legend pill (auto-sized with clean padding)
            legend_items = [
                ((220, 38, 38, 255), "Artery"),
                ((59, 130, 246, 255), "Vein"),
                ((245, 158, 11, 255), "Nerve"),
                ((34, 197, 94, 255), "Duct"),
                ((45, 212, 191, 255), "CBF Halo"),
            ]
            item_gap = 16
            item_widths = [14 + int(draw.textlength(lbl, font=f_small)) for _, lbl in legend_items]
            leg_total_w = sum(item_widths) + item_gap * (len(legend_items) - 1) + 28
            leg_x0 = W - 16 - leg_total_w
            draw.rounded_rectangle([(leg_x0, H - 44), (W - 16, H - 12)], radius=8, fill=(11, 17, 32, 208), outline=(51, 65, 85, 225), width=1)
            lx = leg_x0 + 14
            for (col, lbl), iw in zip(legend_items, item_widths):
                draw.ellipse([(lx, H - 33), (lx + 10, H - 23)], fill=col)
                draw.text((lx + 14, H - 35), lbl, fill=(226, 232, 240, 255), font=f_small)
                lx += iw + item_gap

            comp = Image.alpha_composite(im, overlay).convert("RGB")
            out_f = tmp / f"comp_{f_num:04d}.png"
            comp.save(out_f)
            if f_num == hero_target_idx:
                comp.save(out_hero)

        palette = tmp / "palette.png"
        pattern = str(tmp / "comp_%04d.png")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern,
             "-vf", "palettegen=max_colors=224:stats_mode=diff", str(palette)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern, "-i", str(palette),
             "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", str(out_gif)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    print(f"Saved photorealistic GIF {out_gif} ({out_gif.stat().st_size / (1024 * 1024):.2f} MB) and hero still {out_hero}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--out-gif", type=Path, required=True)
    parser.add_argument("--out-hero", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    compose(args.recording, args.frames_dir, args.out_gif, args.out_hero, args.stride, args.fps)


if __name__ == "__main__":
    main()
