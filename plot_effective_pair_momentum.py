"""Plot an effective pair momentum distribution CSV with Pillow."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False):
    filename = "arialbd.ttf" if bold else "arial.ttf"
    path = Path(r"C:\Windows\Fonts") / filename
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _blend(
    start: tuple[int, int, int],
    end: tuple[int, int, int],
    fraction: float,
) -> tuple[int, int, int]:
    fraction = min(max(fraction, 0.0), 1.0)
    return tuple(
        round(a + fraction * (b - a))
        for a, b in zip(start, end)
    )


def _color(value: float, scale: float) -> tuple[int, int, int]:
    white = (247, 247, 247)
    blue = (49, 98, 166)
    red = (190, 45, 55)
    normalized = value / max(scale, 1.0e-15)
    if normalized < 0.0:
        return _blend(white, blue, -normalized)
    return _blend(white, red, normalized)


def _pi_label(mode: int, length: int) -> str:
    numerator = 2 * mode
    denominator = length
    divisor = math.gcd(abs(numerator), denominator)
    numerator //= divisor
    denominator //= divisor
    if numerator == 0:
        return "0"
    sign = "-" if numerator < 0 else ""
    absolute = abs(numerator)
    coefficient = "" if absolute == 1 else str(absolute)
    if denominator == 1:
        return f"{sign}{coefficient}pi"
    return f"{sign}{coefficient}pi/{denominator}"


def load_rows(path: Path) -> list[dict[str, float | int]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = [
            {
                "mode_x": int(row["mode_x"]),
                "mode_y": int(row["mode_y"]),
                "value": float(row["effective_real"]),
                "error": float(row["standard_error"]),
            }
            for row in csv.DictReader(stream)
        ]
    if not rows:
        raise ValueError("momentum-distribution CSV is empty")
    return rows


def plot_rows(
    rows: Sequence[dict[str, float | int]],
    output: Path,
    channel: str,
    lx: int,
    ly: int,
) -> None:
    width, height = 1500, 1160
    left, top, grid_size = 205, 145, 840
    modes_x = sorted({int(row["mode_x"]) for row in rows})
    modes_y = sorted({int(row["mode_y"]) for row in rows})
    if len(modes_x) != lx or len(modes_y) != ly:
        raise ValueError("momentum grid does not match lattice dimensions")
    cell_width = grid_size / lx
    cell_height = grid_size / ly
    values = [float(row["value"]) for row in rows]
    scale = max(abs(min(values)), abs(max(values)), 1.0e-15)
    lookup = {
        (int(row["mode_x"]), int(row["mode_y"])): (
            float(row["value"]),
            float(row["error"]),
        )
        for row in rows
    }
    maximum_row = max(rows, key=lambda row: float(row["value"]))
    maximum_mode = (
        int(maximum_row["mode_x"]),
        int(maximum_row["mode_y"]),
    )

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(35, bold=True)
    subtitle_font = _font(24)
    axis_font = _font(27)
    tick_font = _font(21)
    note_font = _font(22)
    title = f"Effective {channel} pair momentum distribution"
    subtitle = "8x8 lattice, U=2, V=0.9, hole doping=0.125"
    title_box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((width - title_box[2] + title_box[0]) / 2, 28),
        title,
        fill=(35, 40, 48),
        font=title_font,
    )
    subtitle_box = draw.textbbox((0, 0), subtitle, font=subtitle_font)
    draw.text(
        ((width - subtitle_box[2] + subtitle_box[0]) / 2, 78),
        subtitle,
        fill=(85, 90, 100),
        font=subtitle_font,
    )

    for x_index, mode_x in enumerate(modes_x):
        for y_index, mode_y in enumerate(modes_y):
            value, error = lookup[(mode_x, mode_y)]
            x0 = left + x_index * cell_width
            y0 = top + (ly - 1 - y_index) * cell_height
            x1 = left + (x_index + 1) * cell_width
            y1 = top + (ly - y_index) * cell_height
            draw.rectangle(
                (round(x0), round(y0), round(x1), round(y1)),
                fill=_color(value, scale),
                outline=(220, 220, 220),
                width=1,
            )
            if (mode_x, mode_y) == maximum_mode:
                draw.rectangle(
                    (round(x0 + 3), round(y0 + 3), round(x1 - 3), round(y1 - 3)),
                    outline=(235, 185, 45),
                    width=6,
                )

    draw.rectangle(
        (left, top, left + grid_size, top + grid_size),
        outline=(45, 50, 58),
        width=4,
    )
    for index, mode in enumerate(modes_x):
        x = left + (index + 0.5) * cell_width
        text = _pi_label(mode, lx)
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text(
            (x - (box[2] - box[0]) / 2, top + grid_size + 15),
            text,
            fill=(45, 50, 58),
            font=tick_font,
        )
    for index, mode in enumerate(modes_y):
        y = top + (ly - index - 0.5) * cell_height
        text = _pi_label(mode, ly)
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text(
            (left - 18 - (box[2] - box[0]), y - (box[3] - box[1]) / 2),
            text,
            fill=(45, 50, 58),
            font=tick_font,
        )

    x_label = "k_x"
    x_box = draw.textbbox((0, 0), x_label, font=axis_font)
    draw.text(
        (left + (grid_size - x_box[2] + x_box[0]) / 2, top + grid_size + 58),
        x_label,
        fill=(35, 40, 48),
        font=axis_font,
    )
    y_label = "k_y"
    y_image = Image.new("RGBA", (100, 55), (255, 255, 255, 0))
    y_draw = ImageDraw.Draw(y_image)
    y_draw.text((8, 8), y_label, fill=(35, 40, 48), font=axis_font)
    y_image = y_image.rotate(90, expand=True)
    image.paste(
        y_image,
        (45, round(top + (grid_size - y_image.height) / 2)),
        y_image,
    )

    bar_left = left + grid_size + 105
    bar_top = top
    bar_width = 54
    bar_height = grid_size
    steps = 300
    for step in range(steps):
        fraction = step / (steps - 1)
        value = scale * (1.0 - 2.0 * fraction)
        y0 = bar_top + step * bar_height / steps
        y1 = bar_top + (step + 1) * bar_height / steps
        draw.rectangle(
            (bar_left, round(y0), bar_left + bar_width, round(y1)),
            fill=_color(value, scale),
        )
    draw.rectangle(
        (bar_left, bar_top, bar_left + bar_width, bar_top + bar_height),
        outline=(45, 50, 58),
        width=2,
    )
    for fraction, value in ((0.0, scale), (0.5, 0.0), (1.0, -scale)):
        y = bar_top + fraction * bar_height
        text = f"{value:+.3f}"
        draw.line(
            (bar_left + bar_width, y, bar_left + bar_width + 8, y),
            fill=(45, 50, 58),
            width=2,
        )
        draw.text(
            (bar_left + bar_width + 14, y - 12),
            text,
            fill=(45, 50, 58),
            font=tick_font,
        )

    maximum_value = float(maximum_row["value"])
    maximum_error = float(maximum_row["error"])
    note = (
        f"maximum: k=(0, 0),  N_eff={maximum_value:.5f} "
        f"+/- {maximum_error:.5f}"
    )
    draw.text(
        (left, height - 70),
        note,
        fill=(45, 50, 58),
        font=note_font,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    image.convert("RGB").save(output.with_suffix(".pdf"), "PDF", resolution=150.0)


def plot_csv(
    input_path: Path,
    output: Path,
    channel: str,
    lx: int,
    ly: int,
) -> None:
    plot_rows(load_rows(input_path), output, channel, lx, ly)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channel", default="p_average")
    parser.add_argument("--lx", type=int, required=True)
    parser.add_argument("--ly", type=int, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    plot_csv(args.input, args.output, args.channel, args.lx, args.ly)
    print(f"plot written to: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
