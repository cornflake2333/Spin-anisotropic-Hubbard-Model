"""Measure s-, px-, and py-wave pair correlations versus distance.

The input is an optimized fixed-particle-number Pfaffian-Jastrow state.  For
each channel the script records the full equal-time four-point correlation,
its normal Wick contraction, and the vertex/effective correlation obtained by
subtracting the latter.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from effective_pair_momentum import (
    EffectivePairMomentumEvaluator,
    EffectivePairMomentumResult,
)
from measure_finite_size_pairing import load_optimized_state
from metropolis_sampler import MetropolisSampler
from sr_optimizer import VariationalWavefunctionFactory


CHANNELS = ("s", "px_average", "py_average")
CHANNEL_LABELS = {
    "s": "s",
    "px_average": "px",
    "py_average": "py",
}
CSV_FIELDS = (
    "channel",
    "distance_squared",
    "distance",
    "displacement_count",
    "full_real",
    "full_imag",
    "disconnected_real",
    "disconnected_imag",
    "effective_real",
    "effective_imag",
    "effective_standard_error",
)


def _complex_json(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def _radial_rows(
    result: EffectivePairMomentumResult,
    lx: int,
    ly: int,
) -> list[dict[str, object]]:
    groups: dict[int, list[int]] = {}
    for index, (dx, dy) in enumerate(result.displacements):
        mx = min(dx, lx - dx)
        my = min(dy, ly - dy)
        groups.setdefault(mx * mx + my * my, []).append(index)

    rows: list[dict[str, object]] = []
    for distance_squared in sorted(groups):
        indices = groups[distance_squared]
        full = complex(np.mean(result.full_correlation[indices]))
        disconnected = complex(np.mean(result.disconnected_correlation[indices]))
        effective = complex(np.mean(result.effective_correlation[indices]))
        jackknife = result.effective_real_space_jackknife
        if jackknife.shape[0] > 1:
            shell_jackknife = np.mean(jackknife[:, indices], axis=1)
            shell_mean = np.mean(shell_jackknife)
            error = float(
                np.sqrt(
                    (jackknife.shape[0] - 1)
                    / jackknife.shape[0]
                    * np.sum(np.abs(shell_jackknife - shell_mean) ** 2)
                )
            )
        else:
            error = 0.0
        rows.append(
            {
                "channel": CHANNEL_LABELS[result.channel],
                "distance_squared": distance_squared,
                "distance": math.sqrt(distance_squared),
                "displacement_count": len(indices),
                "full_real": full.real,
                "full_imag": full.imag,
                "disconnected_real": disconnected.real,
                "disconnected_imag": disconnected.imag,
                "effective_real": effective.real,
                "effective_imag": effective.imag,
                "effective_standard_error": error,
            }
        )
    return rows


def _tail_analysis(
    rows: Sequence[dict[str, object]],
    minimum_distance: float,
    result: EffectivePairMomentumResult,
    lx: int,
    ly: int,
) -> dict[str, object]:
    tail = [row for row in rows if float(row["distance"]) >= minimum_distance]
    if not tail:
        raise ValueError("tail-distance threshold selects no radial points")
    indices = []
    for index, (dx, dy) in enumerate(result.displacements):
        mx = min(dx, lx - dx)
        my = min(dy, ly - dy)
        if math.hypot(mx, my) >= minimum_distance:
            indices.append(index)
    if not indices:
        raise ValueError("tail-distance threshold selects no displacements")

    plateau = float(np.mean(result.effective_correlation[indices].real))
    full_plateau = float(np.mean(result.full_correlation[indices].real))
    jackknife = result.effective_real_space_jackknife
    if jackknife.shape[0] > 1:
        plateau_jackknife = np.mean(jackknife[:, indices].real, axis=1)
        jackknife_mean = float(np.mean(plateau_jackknife))
        plateau_error = float(
            np.sqrt(
                (jackknife.shape[0] - 1)
                / jackknife.shape[0]
                * np.sum((plateau_jackknife - jackknife_mean) ** 2)
            )
        )
    else:
        plateau_error = math.nan
    c0 = float(result.effective_correlation[0].real)
    significance = (
        plateau / plateau_error
        if np.isfinite(plateau_error) and plateau_error > 0.0
        else math.nan
    )
    evidence = bool(
        plateau > 0.0
        and np.isfinite(significance)
        and significance >= 3.0
        and full_plateau > 0.0
    )
    return {
        "minimum_distance": minimum_distance,
        "radial_points": len(tail),
        "displacement_points": len(indices),
        "effective_plateau": plateau,
        "effective_plateau_standard_error": plateau_error,
        "effective_plateau_significance": significance,
        "full_plateau": full_plateau,
        "effective_plateau_over_c0": (
            plateau / c0 if abs(c0) > 1.0e-14 else None
        ),
        "finite_size_long_range_evidence": evidence,
        "criterion": (
            "positive tail plateau >= 3 covariance-preserving leave-one-out "
            "jackknife standard errors and positive full tail plateau"
        ),
    }

def _plot(
    rows_by_channel: dict[str, list[dict[str, object]]],
    png_path: Path,
    pdf_path: Path,
    title: str,
) -> None:
    if os.name == "nt":
        os.environ.setdefault("WINDIR", os.environ.get("SystemRoot", r"C:\Windows"))
    os.environ.setdefault("MPLCONFIGDIR", str(png_path.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"s": "#2166ac", "px": "#b2182b", "py": "#1b7837"}
    figure, axes = plt.subplots(3, 1, figsize=(7.6, 10.0), sharex=True)
    for axis, channel in zip(axes, ("s", "px", "py")):
        rows = rows_by_channel[channel]
        distance = np.asarray([float(row["distance"]) for row in rows])
        full = np.asarray([float(row["full_real"]) for row in rows])
        effective = np.asarray([float(row["effective_real"]) for row in rows])
        error = np.asarray(
            [float(row["effective_standard_error"]) for row in rows]
        )
        axis.plot(
            distance,
            full,
            linestyle="--",
            linewidth=1.2,
            color=colors[channel],
            alpha=0.7,
            label="full",
        )
        axis.errorbar(
            distance,
            effective,
            yerr=error,
            marker="o",
            markersize=4,
            linewidth=1.5,
            capsize=2.5,
            color=colors[channel],
            label="effective (Wick-subtracted)",
        )
        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.45)
        axis.set_ylabel(rf"$C_{{{channel}}}(r)$")
        axis.grid(alpha=0.22)
        axis.legend(loc="best")
    axes[0].set_title(title)
    axes[-1].set_xlabel(r"minimum-image distance $r$")
    figure.tight_layout()
    figure.savefig(png_path, dpi=220)
    figure.savefig(pdf_path)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure s, px, and py pair correlations versus distance."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--thermalization-sweeps", type=int, default=30)
    parser.add_argument("--sweeps-between-samples", type=int, default=1)
    parser.add_argument("--origins-per-sample", type=int, default=4)
    parser.add_argument("--tail-min-distance", type=float, default=None)
    parser.add_argument("--seed", type=int, default=502003)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.samples < 2:
        raise ValueError("samples must be at least two")
    if args.thermalization_sweeps < 0:
        raise ValueError("thermalization sweeps cannot be negative")
    if args.sweeps_between_samples < 1:
        raise ValueError("sweeps between samples must be positive")
    if args.origins_per_sample < 1:
        raise ValueError("origins per sample must be positive")

    input_path = args.input.resolve()
    lattice, hamiltonian, parameters, n_up, n_down = load_optimized_state(input_path)
    wavefunction = VariationalWavefunctionFactory(hamiltonian).build(parameters)
    sampler = MetropolisSampler(
        wavefunction,
        n_up=n_up,
        n_down=n_down,
        seed=args.seed,
    )
    sampling = sampler.run(
        n_samples=args.samples,
        thermalization_sweeps=args.thermalization_sweeps,
        sweeps_between_samples=args.sweeps_between_samples,
    )

    rows_by_channel: dict[str, list[dict[str, object]]] = {}
    raw_results: dict[str, EffectivePairMomentumResult] = {}
    for offset, channel in enumerate(CHANNELS):
        evaluator = EffectivePairMomentumEvaluator(
            wavefunction,
            channel=channel,
        )
        result = evaluator.measure(
            sampling.samples,
            origins_per_sample=args.origins_per_sample,
            seed=args.seed + 1_000_000 + offset,
        )
        raw_results[channel] = result
        rows_by_channel[CHANNEL_LABELS[channel]] = _radial_rows(
            result,
            lattice.lx,
            lattice.ly,
        )

    tail_minimum = (
        min(lattice.lx, lattice.ly) / 3.0
        if args.tail_min_distance is None
        else float(args.tail_min_distance)
    )
    tail = {
        CHANNEL_LABELS[channel]: _tail_analysis(
            rows_by_channel[CHANNEL_LABELS[channel]],
            tail_minimum,
            raw_results[channel],
            lattice.lx,
            lattice.ly,
        )
        for channel in CHANNELS
    }

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sp_pair_correlations_vs_distance.csv"
    json_path = output_dir / "sp_pair_correlations_details.json"
    png_path = output_dir / "sp_pair_correlations_vs_distance.png"
    pdf_path = output_dir / "sp_pair_correlations_vs_distance.pdf"
    svg_path = output_dir / "sp_pair_correlations_vs_distance.svg"

    all_rows = [
        row
        for channel in ("s", "px", "py")
        for row in rows_by_channel[channel]
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    doping = 1.0 - (n_up + n_down) / lattice.n_sites
    payload: dict[str, object] = {
        "definitions": {
            "full": "N^-1 sum_i <Delta_a^dagger(i+R) Delta_a(i)>",
            "disconnected": "normal-state Wick contractions",
            "effective": "full - disconnected",
            "s": "Delta_s(i)=c_(i,down)c_(i,up)",
            "px": "average of equal-spin x-bond pairs",
            "py": "average of equal-spin y-bond pairs",
        },
        "input_file": str(input_path),
        "lattice": {
            "lx": lattice.lx,
            "ly": lattice.ly,
            "bc_x": lattice.bc_x,
            "bc_y": lattice.bc_y,
        },
        "particles": {
            "n_up": n_up,
            "n_down": n_down,
            "filling": (n_up + n_down) / lattice.n_sites,
            "hole_doping": doping,
        },
        "hamiltonian": {
            "t": hamiltonian.parameters.t,
            "alpha": hamiltonian.parameters.alpha,
            "t_prime": hamiltonian.parameters.t_prime,
            "U": hamiltonian.parameters.U,
            "V": hamiltonian.parameters.V,
            "mu": hamiltonian.parameters.mu,
        },
        "optimized_gaps": {
            "delta_s": _complex_json(parameters.delta_s),
            "delta_px_up": _complex_json(parameters.delta_px_up),
            "delta_py_up": _complex_json(parameters.delta_py_up),
            "delta_px_down": _complex_json(parameters.delta_px_down),
            "delta_py_down": _complex_json(parameters.delta_py_down),
        },
        "sampling": {
            "samples": args.samples,
            "thermalization_sweeps": args.thermalization_sweeps,
            "sweeps_between_samples": args.sweeps_between_samples,
            "origins_per_sample": args.origins_per_sample,
            "acceptance_rate": sampling.acceptance_rate,
            "seed": args.seed,
        },
        "radial_error_note": (
            "radial and tail errors use covariance-preserving leave-one-out "
            "jackknife averages over the shared Monte Carlo samples"
        ),
        "tail_analysis": tail,
        "radial_correlations": rows_by_channel,
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)

    if args.plot:
        title = (
            f"{lattice.lx}x{lattice.ly}, U={hamiltonian.parameters.U:g}, "
            f"alpha={hamiltonian.parameters.alpha:g}, delta={doping:g}"
        )
        try:
            _plot(rows_by_channel, png_path, pdf_path, title)
            print(f"plot written to: {png_path}")
        except ModuleNotFoundError as error:
            if error.name not in {"matplotlib", "matplotlib.pyplot"}:
                raise
            from plot_sp_pair_correlations_fallback import plot_csv

            plot_csv(csv_path, svg_path, title)
            print(f"matplotlib unavailable; SVG plot written to: {svg_path}")
    for channel in ("s", "px", "py"):
        analysis = tail[channel]
        print(
            f"{channel}: tail={analysis['effective_plateau']:.6g} "
            f"+/- {analysis['effective_plateau_standard_error']:.3g}, "
            f"z={analysis['effective_plateau_significance']:.3g}, "
            f"finite-size ODLRO evidence="
            f"{analysis['finite_size_long_range_evidence']}"
        )
    print(f"correlation data written to: {csv_path}")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
