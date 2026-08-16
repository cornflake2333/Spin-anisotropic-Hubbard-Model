"""Plot p-wave pair correlation CSV using Pillow (no Matplotlib required)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    filename = "arialbd.ttf" if bold else "arial.ttf"
    path = Path(r"C:\Windows\Fonts") / filename
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def load_rows(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = [
            {
                "distance": float(row["distance"]),
                "correlation": float(row["correlation_real"]),
                "error": float(row["standard_error"]),
            }
            for row in csv.DictReader(stream)
        ]
    if not rows:
        raise ValueError("correlation CSV is empty")
    return rows


def plot(rows: Sequence[dict[str, float]], output: Path) -> None:
    width, height = 1500, 950
    left, right, top, bottom = 155, 70, 120, 135
    plot_width = width - left - right
    plot_height = height - top - bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(34, bold=True)
    label_font = _font(27)
    tick_font = _font(22)
    legend_font = _font(24)

    xs = [row["distance"] for row in rows]
    ys = [row["correlation"] for row in rows]
    errors = [row["error"] for row in rows]
    x_min, x_max = min(xs), max(xs)
    y_min = min(0.0, min(y - error for y, error in zip(ys, errors)))
    y_max = max(y + error for y, error in zip(ys, errors))
    y_padding = 0.08 * max(y_max - y_min, 1.0e-8)
    y_min -= y_padding
    y_max += y_padding

    def x_pixel(value: float) -> float:
        return left + (value - x_min) / max(x_max - x_min, 1.0e-12) * plot_width

    def y_pixel(value: float) -> float:
        return top + (y_max - value) / max(y_max - y_min, 1.0e-12) * plot_height

    grid_color = (220, 225, 232)
    axis_color = (40, 45, 55)
    curve_color = (178, 24, 43)
    fill_color = (244, 165, 130)
    for index in range(7):
        value = y_min + index * (y_max - y_min) / 6
        y = y_pixel(value)
        draw.line((left, y, width - right, y), fill=grid_color, width=2)
        text = f"{value:.3f}"
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text(
            (left - 18 - (box[2] - box[0]), y - (box[3] - box[1]) / 2),
            text,
            fill=axis_color,
            font=tick_font,
        )
    for index in range(7):
        value = x_min + index * (x_max - x_min) / 6
        x = x_pixel(value)
        draw.line((x, top, x, height - bottom), fill=grid_color, width=2)
        text = f"{value:.1f}"
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text(
            (x - (box[2] - box[0]) / 2, height - bottom + 16),
            text,
            fill=axis_color,
            font=tick_font,
        )
    draw.line((left, top, left, height - bottom), fill=axis_color, width=4)
    draw.line(
        (left, height - bottom, width - right, height - bottom),
        fill=axis_color,
        width=4,
    )
    if y_min <= 0.0 <= y_max:
        draw.line(
            (left, y_pixel(0.0), width - right, y_pixel(0.0)),
            fill=(80, 80, 80),
            width=2,
        )

    points = [(x_pixel(x), y_pixel(y)) for x, y in zip(xs, ys)]
    if len(points) > 1:
        draw.line(points, fill=curve_color, width=5, joint="curve")
    for x_value, y_value, error in zip(xs, ys, errors):
        x = x_pixel(x_value)
        y_low = y_pixel(y_value - error)
        y_high = y_pixel(y_value + error)
        draw.line((x, y_low, x, y_high), fill=curve_color, width=3)
        draw.line((x - 8, y_low, x + 8, y_low), fill=curve_color, width=3)
        draw.line((x - 8, y_high, x + 8, y_high), fill=curve_color, width=3)
        y = y_pixel(y_value)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=fill_color, outline=curve_color, width=3)

    title = "Equal-time p-wave pair correlation"
    subtitle = "8x8 lattice, U=2, V=0.9, hole doping=0.125"
    title_box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((width - (title_box[2] - title_box[0])) / 2, 24),
        title,
        fill=axis_color,
        font=title_font,
    )
    subtitle_box = draw.textbbox((0, 0), subtitle, font=legend_font)
    draw.text(
        ((width - (subtitle_box[2] - subtitle_box[0])) / 2, 70),
        subtitle,
        fill=(90, 95, 105),
        font=legend_font,
    )
    x_label = "minimum-image distance r"
    x_box = draw.textbbox((0, 0), x_label, font=label_font)
    draw.text(
        ((width - (x_box[2] - x_box[0])) / 2, height - 62),
        x_label,
        fill=axis_color,
        font=label_font,
    )
    y_label = "C_p(r)"
    label_image = Image.new("RGBA", (180, 70), (255, 255, 255, 0))
    label_draw = ImageDraw.Draw(label_image)
    label_draw.text((8, 8), y_label, fill=axis_color, font=label_font)
    label_image = label_image.rotate(90, expand=True)
    image.paste(label_image, (25, int((height - label_image.height) / 2)), label_image)

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    image.convert("RGB").save(output.with_suffix(".pdf"), "PDF", resolution=150.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plot(load_rows(args.input), args.output)
    print(f"plot written to: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
