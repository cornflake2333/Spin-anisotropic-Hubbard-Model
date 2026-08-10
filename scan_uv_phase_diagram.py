"""Scan the U-V plane with a d+p Pfaffian-Jastrow VMC ansatz.

The default grid is U=0,...,4 in steps of 0.2 and V=0,...,1 in steps
of 0.1.  Each point is optimized independently with a nearest-neighbour
warm start, classified by its optimized d- and p-wave gaps, checkpointed to
CSV, and finally rendered as a categorical Matplotlib phase diagram.

The pure Pfaffian state has even particle parity.  On a 4x4 lattice the
requested hole doping 0.2 would require 12.8 electrons, so the default
canonical sector is N_up=N_down=6 (12 electrons, effective doping 0.25).
Use a lattice whose number of sites makes (1-doping)*N_sites an even integer
(for example 5x4 at doping 0.2) when exact canonical doping is required.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from gutzwiller_vmc import optimize_gutzwiller
from pairing_phase import PairingPhaseAnalysis, analyze_pairing_phase
from spin_anisotropic_hubbard import (
    ModelParameters,
    SpinAnisotropicHubbardHamiltonian,
)
from square_lattice import SquareLattice
from sr_optimizer import DEFAULT_ACTIVE_PARAMETERS, VariationalParameters


PHASE_ORDER = (
    "normal/no-pairing",
    "d-wave",
    "d-wave dominant",
    "d-wave dominant with p-wave coexistence",
    "mixed p+d (balanced)",
    "p-wave dominant with d-wave coexistence",
    "p-wave dominant",
    "p-wave",
)

PHASE_COLORS = {
    "normal/no-pairing": "#9e9e9e",
    "d-wave": "#2166ac",
    "d-wave dominant": "#4393c3",
    "d-wave dominant with p-wave coexistence": "#92c5de",
    "mixed p+d (balanced)": "#fddbc7",
    "p-wave dominant with d-wave coexistence": "#f4a582",
    "p-wave dominant": "#d6604d",
    "p-wave": "#b2182b",
}

CSV_FIELDS = (
    "U",
    "V",
    "energy",
    "energy_imag",
    "energy_standard_error",
    "energy_per_site",
    "acceptance_rate",
    "mean_double_occupancy",
    "requested_doping",
    "effective_doping",
    "n_up",
    "n_down",
    "delta_d_real",
    "delta_d_imag",
    "delta_px_up_real",
    "delta_px_up_imag",
    "delta_py_up_real",
    "delta_py_up_imag",
    "delta_px_down_real",
    "delta_px_down_imag",
    "delta_py_down_real",
    "delta_py_down_imag",
    "bdg_mu",
    "jastrow_v_nn",
    "jastrow_v_nnn",
    "gutzwiller_g",
    "d_gap",
    "p_gap",
    "p_gap_up",
    "p_gap_down",
    "d_weight",
    "p_weight",
    "p_over_d_ratio",
    "dominant_phase",
    "coexistence",
    "p_structure",
    "chirality_up",
    "chirality_down",
    "seed",
)


@dataclass(frozen=True)
class DopingSelection:
    requested_doping: float
    effective_doping: float
    target_particles: float
    total_particles: int
    n_up: int
    n_down: int

    @property
    def is_exact(self) -> bool:
        return math.isclose(
            self.requested_doping,
            self.effective_doping,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )


def inclusive_grid(start: float, stop: float, step: float) -> np.ndarray:
    """Return an inclusive uniform grid without accumulated round-off."""
    if step <= 0.0:
        raise ValueError("grid step must be positive")
    if stop < start:
        raise ValueError("grid stop must not be smaller than start")
    intervals = int(round((stop - start) / step))
    if not math.isclose(start + intervals * step, stop, abs_tol=1.0e-10):
        raise ValueError("grid range must be an integer multiple of its step")
    return np.asarray(
        [round(start + index * step, 12) for index in range(intervals + 1)],
        dtype=float,
    )


def select_balanced_pfaffian_sector(
    n_sites: int,
    hole_doping: float,
) -> DopingSelection:
    """Choose the nearest spin-balanced, even-particle canonical sector."""
    if n_sites < 1:
        raise ValueError("n_sites must be positive")
    if not 0.0 <= hole_doping <= 1.0:
        raise ValueError("hole doping must lie between 0 and 1")
    target = (1.0 - hole_doping) * n_sites
    pairs = int(math.floor(target / 2.0 + 0.5))
    pairs = min(max(pairs, 0), n_sites)
    total = 2 * pairs
    effective = 1.0 - total / n_sites
    return DopingSelection(
        requested_doping=float(hole_doping),
        effective_doping=float(effective),
        target_particles=float(target),
        total_particles=total,
        n_up=pairs,
        n_down=pairs,
    )


def default_initial_parameters() -> VariationalParameters:
    """Mixed d+helical-p Pfaffian with a short-range density Jastrow factor."""
    return VariationalParameters(
        delta_d=0.4,
        delta_px_up=0.2,
        delta_py_up=0.2j,
        delta_px_down=0.2,
        delta_py_down=-0.2j,
        bdg_mu=0.0,
        jastrow_v_nn=0.15,
        jastrow_v_nnn=0.05,
        gutzwiller_g=0.0,
    )


def parameters_from_row(row: dict[str, str]) -> VariationalParameters:
    return VariationalParameters(
        delta_d=complex(float(row["delta_d_real"]), float(row["delta_d_imag"])),
        delta_px_up=complex(
            float(row["delta_px_up_real"]), float(row["delta_px_up_imag"])
        ),
        delta_py_up=complex(
            float(row["delta_py_up_real"]), float(row["delta_py_up_imag"])
        ),
        delta_px_down=complex(
            float(row["delta_px_down_real"]), float(row["delta_px_down_imag"])
        ),
        delta_py_down=complex(
            float(row["delta_py_down_real"]), float(row["delta_py_down_imag"])
        ),
        bdg_mu=float(row["bdg_mu"]),
        jastrow_v_nn=float(row["jastrow_v_nn"]),
        jastrow_v_nnn=float(row["jastrow_v_nnn"]),
        gutzwiller_g=float(row["gutzwiller_g"]),
    )


def _parameter_columns(parameters: VariationalParameters) -> dict[str, object]:
    return {
        "delta_d_real": parameters.delta_d.real,
        "delta_d_imag": parameters.delta_d.imag,
        "delta_px_up_real": parameters.delta_px_up.real,
        "delta_px_up_imag": parameters.delta_px_up.imag,
        "delta_py_up_real": parameters.delta_py_up.real,
        "delta_py_up_imag": parameters.delta_py_up.imag,
        "delta_px_down_real": parameters.delta_px_down.real,
        "delta_px_down_imag": parameters.delta_px_down.imag,
        "delta_py_down_real": parameters.delta_py_down.real,
        "delta_py_down_imag": parameters.delta_py_down.imag,
        "bdg_mu": parameters.bdg_mu,
        "jastrow_v_nn": parameters.jastrow_v_nn,
        "jastrow_v_nnn": parameters.jastrow_v_nnn,
        "gutzwiller_g": parameters.gutzwiller_g,
    }


def _phase_columns(phase: PairingPhaseAnalysis) -> dict[str, object]:
    ratio: float | str = phase.p_over_d_ratio
    if not math.isfinite(phase.p_over_d_ratio):
        ratio = "infinity"
    return {
        "d_gap": phase.d_gap,
        "p_gap": phase.p_gap,
        "p_gap_up": phase.p_gap_up,
        "p_gap_down": phase.p_gap_down,
        "d_weight": phase.d_weight,
        "p_weight": phase.p_weight,
        "p_over_d_ratio": ratio,
        "dominant_phase": phase.dominant_phase,
        "coexistence": phase.coexistence,
        "p_structure": phase.p_structure,
        "chirality_up": phase.chirality_up,
        "chirality_down": phase.chirality_down,
    }


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows_atomic(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
    temporary.replace(path)


def _point_key(U: float, V: float) -> tuple[float, float]:
    return round(float(U), 10), round(float(V), 10)


def _cell_edges(values: np.ndarray) -> np.ndarray:
    if len(values) == 1:
        return np.asarray([values[0] - 0.5, values[0] + 0.5])
    middle = 0.5 * (values[:-1] + values[1:])
    return np.concatenate(
        ([values[0] - 0.5 * (values[1] - values[0])], middle,
         [values[-1] + 0.5 * (values[-1] - values[-2])])
    )


def plot_phase_diagram(
    rows: Sequence[dict[str, object] | dict[str, str]],
    u_values: np.ndarray,
    v_values: np.ndarray,
    output_png: Path,
    output_pdf: Path,
    requested_doping: float,
    effective_doping: float,
    title_prefix: str = "d+p Pfaffian-Jastrow VMC phase diagram",
) -> None:
    """Render a categorical U-V phase diagram from completed scan rows."""
    try:
        import os

        if os.name == "nt":
            os.environ.setdefault(
                "WINDIR", os.environ.get("SystemRoot", r"C:\Windows")
            )
        matplotlib_config = output_png.parent / ".matplotlib"
        matplotlib_config.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from matplotlib.patches import Patch
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Matplotlib is required for plotting; install it with "
            "'python -m pip install matplotlib' and rerun with --plot-only"
        ) from error

    lookup = {
        _point_key(float(row["U"]), float(row["V"])): str(row["dominant_phase"])
        for row in rows
    }
    present = [
        phase
        for phase in PHASE_ORDER
        if any(value == phase for value in lookup.values())
    ]
    extra = sorted(set(lookup.values()).difference(PHASE_ORDER))
    present.extend(extra)
    if not present:
        raise ValueError("no completed phase points are available for plotting")

    code = {phase: index for index, phase in enumerate(present)}
    phase_grid = np.full((len(v_values), len(u_values)), np.nan)
    for v_index, V in enumerate(v_values):
        for u_index, U in enumerate(u_values):
            phase = lookup.get(_point_key(U, V))
            if phase is not None:
                phase_grid[v_index, u_index] = code[phase]

    fallback_colors = plt.get_cmap("tab20").colors
    colors = [
        PHASE_COLORS.get(phase, fallback_colors[index % len(fallback_colors)])
        for index, phase in enumerate(present)
    ]
    colormap = ListedColormap(colors).with_extremes(bad=(1.0, 1.0, 1.0, 0.0))
    norm = BoundaryNorm(np.arange(-0.5, len(present) + 0.5), len(present))
    u_edges = _cell_edges(u_values)
    v_edges = _cell_edges(v_values)

    figure, axis = plt.subplots(figsize=(9.0, 5.8), constrained_layout=True)
    axis.pcolormesh(
        u_edges,
        v_edges,
        phase_grid,
        cmap=colormap,
        norm=norm,
        shading="flat",
        edgecolors=(1.0, 1.0, 1.0, 0.22),
        linewidth=0.35,
    )
    axis.set_xlim(u_edges[0], u_edges[-1])
    axis.set_ylim(v_edges[0], v_edges[-1])
    axis.set_xlabel("U")
    axis.set_ylabel("V")
    axis.set_title(
        f"{title_prefix}\n"
        f"requested hole doping={requested_doping:.3f}, "
        f"canonical doping={effective_doping:.3f}"
    )
    handles = [
        Patch(facecolor=colors[index], label=phase)
        for index, phase in enumerate(present)
    ]
    axis.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
    )
    axis.grid(False)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=220, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan U and V with a d+p Pfaffian-Jastrow VMC ansatz."
    )
    lattice = parser.add_argument_group("lattice and doping")
    lattice.add_argument("--lx", type=int, default=4)
    lattice.add_argument("--ly", type=int, default=4)
    lattice.add_argument("--bc-x", choices=("PBC", "APBC"), default="APBC")
    lattice.add_argument("--bc-y", choices=("PBC", "APBC"), default="PBC")
    lattice.add_argument("--doping", type=float, default=0.2)

    model = parser.add_argument_group("Hamiltonian and scan grid")
    model.add_argument("--t", type=float, default=1.0)
    model.add_argument("--alpha", type=float, default=0.8)
    model.add_argument("--t-prime", type=float, default=-0.2)
    model.add_argument("--mu", type=float, default=0.0)
    model.add_argument("--u-min", type=float, default=0.0)
    model.add_argument("--u-max", type=float, default=4.0)
    model.add_argument("--u-step", type=float, default=0.2)
    model.add_argument("--v-min", type=float, default=0.0)
    model.add_argument("--v-max", type=float, default=1.0)
    model.add_argument("--v-step", type=float, default=0.1)

    vmc = parser.add_argument_group("VMC and SR")
    vmc.add_argument("--iterations", type=int, default=4)
    vmc.add_argument("--sr-samples", type=int, default=300)
    vmc.add_argument("--thermalization-sweeps", type=int, default=80)
    vmc.add_argument("--sweeps-between-samples", type=int, default=2)
    vmc.add_argument("--final-samples", type=int, default=500)
    vmc.add_argument("--final-thermalization-sweeps", type=int, default=100)
    vmc.add_argument("--learning-rate", type=float, default=0.03)
    vmc.add_argument("--diagonal-shift", type=float, default=1.0e-2)
    vmc.add_argument("--finite-difference-step", type=float, default=1.0e-4)
    vmc.add_argument("--max-update-norm", type=float, default=0.1)
    vmc.add_argument("--cg-tolerance", type=float, default=1.0e-8)
    vmc.add_argument("--cg-max-iterations", type=int, default=None)
    vmc.add_argument("--seed", type=int, default=2026)

    output = parser.add_argument_group("checkpoint and plot")
    output.add_argument("--output-dir", type=Path, default=Path("uv_phase_scan"))
    output.add_argument("--resume", action="store_true")
    output.add_argument("--plot-only", action="store_true")
    output.add_argument(
        "--quick",
        action="store_true",
        help="retain the requested grid but reduce sampling for a workflow check",
    )
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    if args.lx < 2 or args.ly < 2:
        raise ValueError("lx and ly must be at least 2")
    if args.t == 0.0:
        raise ValueError("t must be nonzero for a meaningful U/t scan")
    if args.iterations < 0:
        raise ValueError("iterations cannot be negative")
    if args.sr_samples < 2 or args.final_samples < 1:
        raise ValueError("sr_samples >= 2 and final_samples >= 1 are required")
    if args.thermalization_sweeps < 0 or args.final_thermalization_sweeps < 0:
        raise ValueError("thermalization sweeps cannot be negative")
    if args.sweeps_between_samples < 1:
        raise ValueError("sweeps_between_samples must be positive")


def apply_quick_limits(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.iterations = min(args.iterations, 1)
    args.sr_samples = min(args.sr_samples, 20)
    args.thermalization_sweeps = min(args.thermalization_sweeps, 5)
    args.sweeps_between_samples = 1
    args.final_samples = min(args.final_samples, 30)
    args.final_thermalization_sweeps = min(
        args.final_thermalization_sweeps, 5
    )


def run_scan(args: argparse.Namespace) -> list[dict[str, object] | dict[str, str]]:
    apply_quick_limits(args)
    validate_arguments(args)
    u_values = inclusive_grid(args.u_min, args.u_max, args.u_step)
    v_values = inclusive_grid(args.v_min, args.v_max, args.v_step)
    lattice = SquareLattice(args.lx, args.ly, args.bc_x, args.bc_y)
    doping = select_balanced_pfaffian_sector(lattice.n_sites, args.doping)

    output_dir = args.output_dir.resolve()
    csv_path = output_dir / "uv_scan.csv"
    png_path = output_dir / "uv_phase_diagram.png"
    pdf_path = output_dir / "uv_phase_diagram.pdf"
    config_path = output_dir / "uv_scan_config.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"grid: {len(u_values)} U values x {len(v_values)} V values "
        f"= {len(u_values) * len(v_values)} points"
    )
    print(
        f"requested hole doping={doping.requested_doping:.6f}; "
        f"N_up=N_down={doping.n_up}; "
        f"effective canonical doping={doping.effective_doping:.6f}"
    )
    if not doping.is_exact:
        print(
            "warning: the requested doping is incompatible with an even-particle "
            "Pfaffian on this finite lattice; the nearest balanced sector is used"
        )

    existing_rows = load_rows(csv_path) if (args.resume or args.plot_only) else []
    if args.plot_only:
        plot_phase_diagram(
            existing_rows,
            u_values,
            v_values,
            png_path,
            pdf_path,
            doping.requested_doping,
            doping.effective_doping,
        )
        print(f"phase diagram written to: {png_path}")
        return existing_rows

    completed: dict[tuple[float, float], dict[str, object] | dict[str, str]] = {
        _point_key(float(row["U"]), float(row["V"])): row
        for row in existing_rows
    }
    base_parameters = default_initial_parameters()
    total_points = len(u_values) * len(v_values)
    completed_count = 0

    for v_index, V in enumerate(v_values):
        for u_index, U in enumerate(u_values):
            key = _point_key(U, V)
            completed_count += 1
            if key in completed:
                print(
                    f"[{completed_count:03d}/{total_points:03d}] "
                    f"U={U:.2f}, V={V:.2f}: checkpoint"
                )
                continue

            previous_v = (
                _point_key(U, v_values[v_index - 1]) if v_index > 0 else None
            )
            previous_u = (
                _point_key(u_values[u_index - 1], V) if u_index > 0 else None
            )
            if previous_v is not None and previous_v in completed:
                initial = parameters_from_row(completed[previous_v])
            elif previous_u is not None and previous_u in completed:
                initial = parameters_from_row(completed[previous_u])
            else:
                initial = base_parameters

            point_seed = args.seed + 10_000 * v_index + 100 * u_index
            hamiltonian = SpinAnisotropicHubbardHamiltonian(
                lattice,
                ModelParameters(
                    t=args.t,
                    alpha=args.alpha,
                    t_prime=args.t_prime,
                    U=float(U),
                    V=float(V),
                    mu=args.mu,
                ),
            )
            result = optimize_gutzwiller(
                hamiltonian,
                initial,
                n_up=doping.n_up,
                n_down=doping.n_down,
                n_iterations=args.iterations,
                sr_samples=args.sr_samples,
                thermalization_sweeps=args.thermalization_sweeps,
                sweeps_between_samples=args.sweeps_between_samples,
                final_samples=args.final_samples,
                final_thermalization_sweeps=args.final_thermalization_sweeps,
                active_parameters=DEFAULT_ACTIVE_PARAMETERS,
                learning_rate=args.learning_rate,
                diagonal_shift=args.diagonal_shift,
                finite_difference_step=args.finite_difference_step,
                max_update_norm=args.max_update_norm,
                cg_tolerance=args.cg_tolerance,
                cg_max_iterations=args.cg_max_iterations,
                seed=point_seed,
            )
            parameters = result.parameters
            if not math.isclose(parameters.gutzwiller_g, 0.0, abs_tol=1.0e-14):
                raise RuntimeError("the Jastrow-only scan unexpectedly changed g")
            phase = analyze_pairing_phase(parameters)
            measurement = result.final_sampling.measurement
            row: dict[str, object] = {
                "U": float(U),
                "V": float(V),
                "energy": measurement.mean_energy.real,
                "energy_imag": measurement.mean_energy.imag,
                "energy_standard_error": measurement.energy_standard_error,
                "energy_per_site": measurement.energy_per_site,
                "acceptance_rate": measurement.acceptance_rate,
                "mean_double_occupancy": measurement.mean_double_occupancy,
                "requested_doping": doping.requested_doping,
                "effective_doping": doping.effective_doping,
                "n_up": doping.n_up,
                "n_down": doping.n_down,
                "seed": point_seed,
            }
            row.update(_parameter_columns(parameters))
            row.update(_phase_columns(phase))
            completed[key] = row

            ordered_rows = [
                completed[point]
                for point in sorted(completed, key=lambda item: (item[1], item[0]))
            ]
            write_rows_atomic(csv_path, ordered_rows)
            print(
                f"[{completed_count:03d}/{total_points:03d}] "
                f"U={U:.2f}, V={V:.2f}, E/site={measurement.energy_per_site:.7f}, "
                f"d={phase.d_gap:.4g}, p={phase.p_gap:.4g}, "
                f"phase={phase.dominant_phase}"
            )

    rows = [
        completed[point]
        for point in sorted(completed, key=lambda item: (item[1], item[0]))
    ]
    configuration = {
        "lattice": {
            "lx": args.lx,
            "ly": args.ly,
            "bc_x": args.bc_x,
            "bc_y": args.bc_y,
        },
        "doping": asdict(doping),
        "model": {
            "t": args.t,
            "alpha": args.alpha,
            "t_prime": args.t_prime,
            "mu": args.mu,
        },
        "grid": {
            "U": u_values.tolist(),
            "V": v_values.tolist(),
            "n_points": total_points,
        },
        "active_parameters": list(DEFAULT_ACTIVE_PARAMETERS),
        "ansatz": "density-Jastrow * Pfaffian(d+p), gutzwiller_g=0",
        "vmc": {
            "iterations": args.iterations,
            "sr_samples": args.sr_samples,
            "final_samples": args.final_samples,
            "seed": args.seed,
        },
    }
    with config_path.open("w", encoding="utf-8") as stream:
        json.dump(configuration, stream, indent=2, ensure_ascii=False)
    plot_phase_diagram(
        rows,
        u_values,
        v_values,
        png_path,
        pdf_path,
        doping.requested_doping,
        doping.effective_doping,
    )
    print(f"scan data written to: {csv_path}")
    print(f"phase diagram written to: {png_path}")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_scan(args)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
