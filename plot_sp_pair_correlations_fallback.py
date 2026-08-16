"""Dependency-free SVG plot for s/px/py pair-correlation CSV data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape


CHANNELS = ("s", "px", "py")
COLORS = {"s": "#2166ac", "px": "#b2182b", "py": "#1b7837"}


def _points(values: list[tuple[float, float]], xscale, yscale) -> str:
    return " ".join(f"{xscale(x):.2f},{yscale(y):.2f}" for x, y in values)


def plot_csv(csv_path: Path, output_path: Path, title: str) -> None:
    grouped: dict[str, list[dict[str, float]]] = {key: [] for key in CHANNELS}
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            grouped[raw["channel"]].append(
                {key: float(raw[key]) for key in (
                    "distance", "full_real", "effective_real",
                    "effective_standard_error",
                )}
            )

    width, height = 900, 1080
    left, right, top, bottom = 105, 28, 78, 62
    gap = 35
    panel_height = (height - top - bottom - 2 * gap) / 3
    plot_width = width - left - right
    xmax = max(row["distance"] for rows in grouped.values() for row in rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f'<title>{escape(title)}</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="35" text-anchor="middle" '
        f'font-family="sans-serif" font-size="20">{escape(title)}</text>',
    ]
    for panel, channel in enumerate(CHANNELS):
        rows = grouped[channel]
        y0 = top + panel * (panel_height + gap)
        y_values = [0.0]
        for row in rows:
            y_values.extend((
                row["full_real"],
                row["effective_real"] - row["effective_standard_error"],
                row["effective_real"] + row["effective_standard_error"],
            ))
        ymin, ymax = min(y_values), max(y_values)
        pad = max((ymax - ymin) * 0.10, 1.0e-4)
        ymin, ymax = ymin - pad, ymax + pad
        xscale = lambda x: left + plot_width * x / xmax
        yscale = lambda y: y0 + panel_height * (ymax - y) / (ymax - ymin)
        color = COLORS[channel]

        parts.append(
            f'<rect x="{left}" y="{y0:.2f}" width="{plot_width}" '
            f'height="{panel_height:.2f}" fill="none" stroke="#777"/>'
        )
        for tick in range(5):
            value = ymin + tick * (ymax - ymin) / 4
            py = yscale(value)
            parts.append(
                f'<line x1="{left}" x2="{width-right}" y1="{py:.2f}" y2="{py:.2f}" '
                'stroke="#d5d5d5" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{left-10}" y="{py+4:.2f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="12">{value:.3f}</text>'
            )
        zero = yscale(0.0)
        parts.append(
            f'<line x1="{left}" x2="{width-right}" y1="{zero:.2f}" y2="{zero:.2f}" '
            'stroke="#555" stroke-width="1"/>'
        )
        full = [(row["distance"], row["full_real"]) for row in rows]
        effective = [(row["distance"], row["effective_real"]) for row in rows]
        parts.append(
            f'<polyline points="{_points(full, xscale, yscale)}" fill="none" '
            f'stroke="{color}" stroke-width="2" stroke-dasharray="7 5" opacity="0.65"/>'
        )
        parts.append(
            f'<polyline points="{_points(effective, xscale, yscale)}" fill="none" '
            f'stroke="{color}" stroke-width="2.3"/>'
        )
        for row in rows:
            px = xscale(row["distance"])
            low = yscale(row["effective_real"] - row["effective_standard_error"])
            high = yscale(row["effective_real"] + row["effective_standard_error"])
            cy = yscale(row["effective_real"])
            parts.extend((
                f'<line x1="{px:.2f}" x2="{px:.2f}" y1="{low:.2f}" y2="{high:.2f}" '
                f'stroke="{color}" opacity="0.8"/>',
                f'<circle cx="{px:.2f}" cy="{cy:.2f}" r="3" fill="{color}"/>',
            ))
        parts.append(
            f'<text x="24" y="{y0 + panel_height / 2:.2f}" text-anchor="middle" '
            f'transform="rotate(-90 24 {y0 + panel_height / 2:.2f})" '
            f'font-family="sans-serif" font-size="15">C_{channel}(r)</text>'
        )
        parts.append(
            f'<text x="{left+12}" y="{y0+20:.2f}" font-family="sans-serif" '
            f'font-size="15" font-weight="bold">{channel}</text>'
        )
        if panel == 0:
            legend_x = width - right - 235
            parts.extend((
                f'<line x1="{legend_x}" x2="{legend_x+32}" y1="{y0+18}" y2="{y0+18}" '
                f'stroke="{color}" stroke-width="2"/>',
                f'<circle cx="{legend_x+16}" cy="{y0+18}" r="3" fill="{color}"/>',
                f'<text x="{legend_x+40}" y="{y0+22}" font-family="sans-serif" '
                'font-size="12">effective (Wick-subtracted)</text>',
                f'<line x1="{legend_x}" x2="{legend_x+32}" y1="{y0+38}" y2="{y0+38}" '
                f'stroke="{color}" stroke-width="2" stroke-dasharray="7 5" opacity="0.65"/>',
                f'<text x="{legend_x+40}" y="{y0+42}" font-family="sans-serif" '
                'font-size="12">full</text>',
            ))
        if panel == 2:
            for tick in range(8):
                value = xmax * tick / 7
                px = xscale(value)
                parts.append(
                    f'<text x="{px:.2f}" y="{y0+panel_height+22:.2f}" text-anchor="middle" '
                    f'font-family="sans-serif" font-size="12">{value:.1f}</text>'
                )
            parts.append(
                f'<text x="{left+plot_width/2:.2f}" y="{height-18}" text-anchor="middle" '
                'font-family="sans-serif" font-size="15">minimum-image distance r</text>'
            )
    parts.append('</svg>')
    output_path.write_text("\n".join(parts), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="s/px/py pair correlations")
    args = parser.parse_args(argv)
    plot_csv(args.input.resolve(), args.output.resolve(), args.title)
    print(f"SVG plot written to: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
