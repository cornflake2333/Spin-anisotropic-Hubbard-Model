"""U-V scan with a Gutzwiller-Jastrow-Pfaffian ansatz and boundary multistarts.

Rules implemented by this workflow:

1. At V=0 the p-wave Pfaffian blocks are exactly zero and their coordinates
   are excluded from stochastic reconfiguration.
2. On the full U=0,...,4 interval the onsite Gutzwiller strength is part of
   the wavefunction and is optimized together with the d+p Pfaffian and the
   density Jastrow parameters (for V>0).
3. After a preliminary sweep, points adjacent to a d/p phase change or with
   comparable d and p gaps are reoptimized from mixed, pure-d, and pure-p
   initial states.  The independently measured lowest-energy result is kept.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from gutzwiller_vmc import GutzwillerVMCResult, optimize_gutzwiller
from pairing_phase import PairingPhaseAnalysis, analyze_pairing_phase
from scan_uv_phase_diagram import (
    CSV_FIELDS,
    _parameter_columns,
    _phase_columns,
    _point_key,
    inclusive_grid,
    load_rows,
    parameters_from_row,
    plot_phase_diagram,
    select_balanced_pfaffian_sector,
)
from spin_anisotropic_hubbard import (
    ModelParameters,
    SpinAnisotropicHubbardHamiltonian,
)
from square_lattice import SquareLattice
from sr_optimizer import GUTZWILLER_ACTIVE_PARAMETERS, VariationalParameters


V0_ACTIVE_PARAMETERS = (
    "delta_d_real",
    "bdg_mu",
    "jastrow_v_nn",
    "jastrow_v_nnn",
    "gutzwiller_g",
)

SELECTION_FIELDS = (
    "selection_source",
    "multistart_resolved",
    "energy_margin",
    "combined_standard_error",
    "selection_ambiguous",
)

RESULT_FIELDS = CSV_FIELDS + SELECTION_FIELDS
CANDIDATE_FIELDS = ("candidate", "selected") + RESULT_FIELDS


def force_no_p(parameters: VariationalParameters) -> VariationalParameters:
    """Return an exactly d-only Pfaffian parameterization."""
    return replace(
        parameters,
        delta_px_up=0.0 + 0.0j,
        delta_py_up=0.0 + 0.0j,
        delta_px_down=0.0 + 0.0j,
        delta_py_down=0.0 + 0.0j,
    )


def seed_mixed_p(parameters: VariationalParameters, amplitude: float = 0.12) -> VariationalParameters:
    """Ensure a finite helical p seed when entering V>0 from the V=0 row."""
    phase = analyze_pairing_phase(parameters)
    if phase.p_gap > 1.0e-8:
        return parameters
    return replace(
        parameters,
        delta_px_up=complex(amplitude),
        delta_py_up=complex(0.0, amplitude),
        delta_px_down=complex(amplitude),
        delta_py_down=complex(0.0, -amplitude),
    )


def base_parameters(U: float, V: float) -> VariationalParameters:
    """Smooth initial state used only when no neighbouring checkpoint exists."""
    parameters = VariationalParameters(
        delta_d=0.35,
        delta_px_up=0.15,
        delta_py_up=0.15j,
        delta_px_down=0.15,
        delta_py_down=-0.15j,
        bdg_mu=0.0,
        jastrow_v_nn=0.15,
        jastrow_v_nnn=0.05,
        gutzwiller_g=max(0.0, 0.25 * U),
    )
    return force_no_p(parameters) if math.isclose(V, 0.0, abs_tol=1.0e-12) else parameters


def d_start(parameters: VariationalParameters) -> VariationalParameters:
    amplitude = max(abs(parameters.delta_d), 0.20)
    return force_no_p(replace(parameters, delta_d=complex(amplitude)))


def p_start(parameters: VariationalParameters) -> VariationalParameters:
    phase = analyze_pairing_phase(parameters)
    amplitude = max(phase.p_gap, 0.20)
    return replace(
        parameters,
        delta_d=0.0 + 0.0j,
        delta_px_up=complex(amplitude),
        delta_py_up=complex(0.0, amplitude),
        delta_px_down=complex(amplitude),
        delta_py_down=complex(0.0, -amplitude),
    )


def _write_table_atomic(
    path: Path,
    rows: Iterable[dict[str, object] | dict[str, str]],
    fields: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    temporary.replace(path)


def _result_row(
    U: float,
    V: float,
    requested_doping: float,
    effective_doping: float,
    n_up: int,
    n_down: int,
    result: GutzwillerVMCResult,
    seed: int,
    selection_source: str,
) -> dict[str, object]:
    parameters = result.parameters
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
        "requested_doping": requested_doping,
        "effective_doping": effective_doping,
        "n_up": n_up,
        "n_down": n_down,
        "seed": seed,
        "selection_source": selection_source,
        "multistart_resolved": False,
        "energy_margin": "",
        "combined_standard_error": "",
        "selection_ambiguous": "",
    }
    row.update(_parameter_columns(parameters))
    row.update(_phase_columns(phase))
    return row


def phase_family(row: dict[str, object] | dict[str, str]) -> str:
    """Coarse d/p/mixed family used only to find candidate phase boundaries."""
    d_gap = float(row["d_gap"])
    p_gap = float(row["p_gap"])
    larger = max(d_gap, p_gap)
    if larger <= 1.0e-10:
        return "normal"
    ratio = p_gap / d_gap if d_gap > 1.0e-12 else math.inf
    if 2.0 / 3.0 <= ratio <= 1.5:
        return "mixed"
    return "p" if p_gap > d_gap else "d"


def find_boundary_points(
    rows: Sequence[dict[str, object] | dict[str, str]],
    u_values: np.ndarray,
    v_values: np.ndarray,
) -> tuple[tuple[float, float], ...]:
    """Find V>0 points on either side of a nearest-neighbour family change."""
    lookup = {
        _point_key(float(row["U"]), float(row["V"])): row
        for row in rows
    }
    selected: set[tuple[float, float]] = set()
    for v_index, V in enumerate(v_values):
        if math.isclose(float(V), 0.0, abs_tol=1.0e-12):
            continue
        for u_index, U in enumerate(u_values):
            key = _point_key(U, V)
            row = lookup[key]
            family = phase_family(row)
            if family == "mixed":
                selected.add(key)
            neighbours: list[tuple[float, float]] = []
            if u_index > 0:
                neighbours.append(_point_key(u_values[u_index - 1], V))
            if u_index + 1 < len(u_values):
                neighbours.append(_point_key(u_values[u_index + 1], V))
            if v_index > 0:
                neighbours.append(_point_key(U, v_values[v_index - 1]))
            if v_index + 1 < len(v_values):
                neighbours.append(_point_key(U, v_values[v_index + 1]))
            for neighbour in neighbours:
                if neighbour not in lookup:
                    continue
                if phase_family(lookup[neighbour]) != family:
                    selected.add(key)
                    if neighbour[1] > 0.0:
                        selected.add(neighbour)
    return tuple(sorted(selected, key=lambda point: (point[1], point[0])))


def choose_lowest_energy(
    candidates: Sequence[dict[str, object] | dict[str, str]],
) -> tuple[dict[str, object], float, float, bool]:
    """Choose the lowest mean energy and quantify statistical ambiguity."""
    if len(candidates) < 2:
        raise ValueError("at least two candidates are required")
    ordered = sorted(candidates, key=lambda row: float(row["energy"]))
    best = dict(ordered[0])
    runner_up = ordered[1]
    margin = float(runner_up["energy"]) - float(best["energy"])
    combined_error = math.hypot(
        float(best["energy_standard_error"]),
        float(runner_up["energy_standard_error"]),
    )
    ambiguous = margin <= combined_error
    best["multistart_resolved"] = True
    best["energy_margin"] = margin
    best["combined_standard_error"] = combined_error
    best["selection_ambiguous"] = ambiguous
    return best, margin, combined_error, ambiguous


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scan U-V with Gutzwiller-Jastrow-Pfaffian VMC, remove p pairing "
            "at V=0, and resolve phase boundaries with d/p multistarts."
        )
    )
    lattice = parser.add_argument_group("lattice and doping")
    lattice.add_argument("--lx", type=int, default=5)
    lattice.add_argument("--ly", type=int, default=4)
    lattice.add_argument("--bc-x", choices=("PBC", "APBC"), default="APBC")
    lattice.add_argument("--bc-y", choices=("PBC", "APBC"), default="PBC")
    lattice.add_argument("--doping", type=float, default=0.2)

    model = parser.add_argument_group("Hamiltonian and grid")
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

    preliminary = parser.add_argument_group("preliminary SR")
    preliminary.add_argument("--iterations", type=int, default=4)
    preliminary.add_argument("--sr-samples", type=int, default=300)
    preliminary.add_argument("--thermalization-sweeps", type=int, default=80)
    preliminary.add_argument("--sweeps-between-samples", type=int, default=2)
    preliminary.add_argument("--final-samples", type=int, default=500)
    preliminary.add_argument("--final-thermalization-sweeps", type=int, default=100)

    boundary = parser.add_argument_group("boundary multistart SR")
    boundary.add_argument(
        "--boundary-multistart",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    boundary.add_argument("--boundary-iterations", type=int, default=6)
    boundary.add_argument("--boundary-sr-samples", type=int, default=600)
    boundary.add_argument("--boundary-final-samples", type=int, default=1000)
    boundary.add_argument("--boundary-thermalization-sweeps", type=int, default=120)
    boundary.add_argument("--boundary-final-thermalization-sweeps", type=int, default=160)

    sr = parser.add_argument_group("shared SR controls")
    sr.add_argument("--learning-rate", type=float, default=0.03)
    sr.add_argument("--diagonal-shift", type=float, default=1.0e-2)
    sr.add_argument("--finite-difference-step", type=float, default=1.0e-4)
    sr.add_argument("--max-update-norm", type=float, default=0.1)
    sr.add_argument("--cg-tolerance", type=float, default=1.0e-8)
    sr.add_argument("--cg-max-iterations", type=int, default=None)
    sr.add_argument("--seed", type=int, default=2026)

    output = parser.add_argument_group("output")
    output.add_argument(
        "--output-dir",
        type=Path,
        default=Path("uv_gutzwiller_multistart"),
    )
    output.add_argument("--resume", action="store_true")
    output.add_argument("--plot-only", action="store_true")
    output.add_argument("--quick", action="store_true")
    return parser


def apply_quick_limits(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.iterations = min(args.iterations, 1)
    args.sr_samples = min(args.sr_samples, 20)
    args.thermalization_sweeps = min(args.thermalization_sweeps, 5)
    args.final_samples = min(args.final_samples, 30)
    args.final_thermalization_sweeps = min(args.final_thermalization_sweeps, 5)
    args.boundary_iterations = min(args.boundary_iterations, 1)
    args.boundary_sr_samples = min(args.boundary_sr_samples, 20)
    args.boundary_final_samples = min(args.boundary_final_samples, 30)
    args.boundary_thermalization_sweeps = min(
        args.boundary_thermalization_sweeps, 5
    )
    args.boundary_final_thermalization_sweeps = min(
        args.boundary_final_thermalization_sweeps, 5
    )
    args.sweeps_between_samples = 1


def validate_arguments(args: argparse.Namespace) -> None:
    if args.lx < 2 or args.ly < 2:
        raise ValueError("lx and ly must be at least 2")
    if args.t == 0.0:
        raise ValueError("t must be nonzero")
    for name in ("iterations", "boundary_iterations"):
        if getattr(args, name) < 0:
            raise ValueError(f"{name} cannot be negative")
    for name in ("sr_samples", "boundary_sr_samples"):
        if getattr(args, name) < 2:
            raise ValueError(f"{name} must be at least 2")
    for name in ("final_samples", "boundary_final_samples"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")


def _run_point(
    args: argparse.Namespace,
    lattice: SquareLattice,
    doping,
    U: float,
    V: float,
    initial: VariationalParameters,
    seed: int,
    boundary: bool,
    source: str,
) -> dict[str, object]:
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
    active = V0_ACTIVE_PARAMETERS if math.isclose(V, 0.0, abs_tol=1.0e-12) else GUTZWILLER_ACTIVE_PARAMETERS
    if boundary:
        iterations = args.boundary_iterations
        sr_samples = args.boundary_sr_samples
        thermalization = args.boundary_thermalization_sweeps
        final_samples = args.boundary_final_samples
        final_thermalization = args.boundary_final_thermalization_sweeps
    else:
        iterations = args.iterations
        sr_samples = args.sr_samples
        thermalization = args.thermalization_sweeps
        final_samples = args.final_samples
        final_thermalization = args.final_thermalization_sweeps
    result = optimize_gutzwiller(
        hamiltonian,
        initial,
        n_up=doping.n_up,
        n_down=doping.n_down,
        n_iterations=iterations,
        sr_samples=sr_samples,
        thermalization_sweeps=thermalization,
        sweeps_between_samples=args.sweeps_between_samples,
        final_samples=final_samples,
        final_thermalization_sweeps=final_thermalization,
        active_parameters=active,
        learning_rate=args.learning_rate,
        diagonal_shift=args.diagonal_shift,
        finite_difference_step=args.finite_difference_step,
        max_update_norm=args.max_update_norm,
        cg_tolerance=args.cg_tolerance,
        cg_max_iterations=args.cg_max_iterations,
        seed=seed,
    )
    if math.isclose(V, 0.0, abs_tol=1.0e-12):
        phase = analyze_pairing_phase(result.parameters)
        if phase.p_gap > 1.0e-12:
            raise RuntimeError("V=0 produced a nonzero p-wave component")
    return _result_row(
        U,
        V,
        doping.requested_doping,
        doping.effective_doping,
        doping.n_up,
        doping.n_down,
        result,
        seed,
        source,
    )


def run_workflow(args: argparse.Namespace) -> list[dict[str, object] | dict[str, str]]:
    apply_quick_limits(args)
    validate_arguments(args)
    u_values = inclusive_grid(args.u_min, args.u_max, args.u_step)
    v_values = inclusive_grid(args.v_min, args.v_max, args.v_step)
    lattice = SquareLattice(args.lx, args.ly, args.bc_x, args.bc_y)
    doping = select_balanced_pfaffian_sector(lattice.n_sites, args.doping)
    if not doping.is_exact:
        raise ValueError(
            "this workflow requires exact balanced canonical doping; choose a "
            "lattice compatible with the requested doping"
        )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    preliminary_path = output_dir / "uv_preliminary.csv"
    candidate_path = output_dir / "uv_boundary_candidates.csv"
    final_path = output_dir / "uv_scan.csv"
    png_path = output_dir / "uv_phase_diagram.png"
    pdf_path = output_dir / "uv_phase_diagram.pdf"
    config_path = output_dir / "uv_scan_config.json"

    if args.plot_only:
        rows = load_rows(final_path)
        plot_phase_diagram(
            rows,
            u_values,
            v_values,
            png_path,
            pdf_path,
            doping.requested_doping,
            doping.effective_doping,
            title_prefix="Gutzwiller-Jastrow-Pfaffian multistart phase diagram",
        )
        return rows

    existing_preliminary = load_rows(preliminary_path) if args.resume else []
    preliminary_lookup: dict[tuple[float, float], dict[str, object] | dict[str, str]] = {
        _point_key(float(row["U"]), float(row["V"])): row
        for row in existing_preliminary
    }
    total = len(u_values) * len(v_values)
    done = 0
    print(f"preliminary grid: {len(u_values)} x {len(v_values)} = {total} points")
    for v_index, V in enumerate(v_values):
        for u_index, U in enumerate(u_values):
            done += 1
            key = _point_key(U, V)
            if key in preliminary_lookup:
                print(f"[pre {done:03d}/{total:03d}] U={U:.2f}, V={V:.2f}: checkpoint")
                continue
            previous_v = _point_key(U, v_values[v_index - 1]) if v_index > 0 else None
            previous_u = _point_key(u_values[u_index - 1], V) if u_index > 0 else None
            if previous_v is not None and previous_v in preliminary_lookup:
                initial = parameters_from_row(preliminary_lookup[previous_v])
            elif previous_u is not None and previous_u in preliminary_lookup:
                initial = parameters_from_row(preliminary_lookup[previous_u])
            else:
                initial = base_parameters(float(U), float(V))
            if math.isclose(float(V), 0.0, abs_tol=1.0e-12):
                initial = force_no_p(initial)
            else:
                initial = seed_mixed_p(initial)
            point_seed = args.seed + 10_000 * v_index + 100 * u_index
            row = _run_point(
                args,
                lattice,
                doping,
                float(U),
                float(V),
                initial,
                point_seed,
                boundary=False,
                source="preliminary",
            )
            preliminary_lookup[key] = row
            ordered = [
                preliminary_lookup[point]
                for point in sorted(preliminary_lookup, key=lambda item: (item[1], item[0]))
            ]
            _write_table_atomic(preliminary_path, ordered, RESULT_FIELDS)
            print(
                f"[pre {done:03d}/{total:03d}] U={U:.2f}, V={V:.2f}, "
                f"g={float(row['gutzwiller_g']):.4g}, phase={row['dominant_phase']}"
            )

    preliminary_rows = [
        preliminary_lookup[point]
        for point in sorted(preliminary_lookup, key=lambda item: (item[1], item[0]))
    ]
    final_lookup = {key: dict(row) for key, row in preliminary_lookup.items()}
    boundary_points = (
        find_boundary_points(preliminary_rows, u_values, v_values)
        if args.boundary_multistart
        else tuple()
    )
    print(f"boundary points selected for multistart: {len(boundary_points)}")

    existing_candidates = load_rows(candidate_path) if args.resume else []
    candidate_lookup: dict[tuple[float, float, str], dict[str, object] | dict[str, str]] = {
        (*_point_key(float(row["U"]), float(row["V"])), str(row["candidate"])): row
        for row in existing_candidates
    }

    for index, (U, V) in enumerate(boundary_points, start=1):
        preliminary = preliminary_lookup[(U, V)]
        optimized = parameters_from_row(preliminary)
        starts = {
            "mixed_start": optimized,
            "d_start": d_start(optimized),
            "p_start": p_start(optimized),
        }
        point_candidates: list[dict[str, object] | dict[str, str]] = []
        for start_index, (name, initial) in enumerate(starts.items(), start=1):
            candidate_key = (U, V, name)
            if candidate_key in candidate_lookup:
                row = candidate_lookup[candidate_key]
            else:
                u_index = int(round((U - args.u_min) / args.u_step))
                v_index = int(round((V - args.v_min) / args.v_step))
                seed = (
                    args.seed
                    + 1_000_000
                    + 100_000 * start_index
                    + 1_000 * v_index
                    + 10 * u_index
                )
                row = _run_point(
                    args,
                    lattice,
                    doping,
                    U,
                    V,
                    initial,
                    seed,
                    boundary=True,
                    source=name,
                )
                row["candidate"] = name
                row["selected"] = False
                candidate_lookup[candidate_key] = row
                ordered_candidates = [
                    candidate_lookup[key]
                    for key in sorted(candidate_lookup, key=lambda item: (item[1], item[0], item[2]))
                ]
                _write_table_atomic(candidate_path, ordered_candidates, CANDIDATE_FIELDS)
            point_candidates.append(row)

        best, margin, combined, ambiguous = choose_lowest_energy(point_candidates)
        best_name = str(best["selection_source"])
        best["selection_source"] = best_name
        final_lookup[(U, V)] = best
        for name in starts:
            candidate_lookup[(U, V, name)]["selected"] = name == best_name
        ordered_candidates = [
            candidate_lookup[key]
            for key in sorted(candidate_lookup, key=lambda item: (item[1], item[0], item[2]))
        ]
        _write_table_atomic(candidate_path, ordered_candidates, CANDIDATE_FIELDS)
        final_rows = [
            final_lookup[point]
            for point in sorted(final_lookup, key=lambda item: (item[1], item[0]))
        ]
        _write_table_atomic(final_path, final_rows, RESULT_FIELDS)
        print(
            f"[boundary {index:03d}/{len(boundary_points):03d}] U={U:.2f}, V={V:.2f}, "
            f"selected={best_name}, margin={margin:.4g}, sigma={combined:.4g}, "
            f"ambiguous={ambiguous}"
        )

    final_rows = [
        final_lookup[point]
        for point in sorted(final_lookup, key=lambda item: (item[1], item[0]))
    ]
    _write_table_atomic(final_path, final_rows, RESULT_FIELDS)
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
            "n_points": total,
        },
        "rules": {
            "V0_p_wave_excluded": True,
            "gutzwiller_optimized": True,
            "boundary_multistart": args.boundary_multistart,
            "boundary_points": len(boundary_points),
            "candidate_initial_states": ["mixed", "d", "p"],
        },
        "preliminary_sampling": {
            "iterations": args.iterations,
            "sr_samples": args.sr_samples,
            "final_samples": args.final_samples,
        },
        "boundary_sampling": {
            "iterations": args.boundary_iterations,
            "sr_samples": args.boundary_sr_samples,
            "final_samples": args.boundary_final_samples,
        },
        "seed": args.seed,
    }
    with config_path.open("w", encoding="utf-8") as stream:
        json.dump(configuration, stream, indent=2, ensure_ascii=False)
    plot_phase_diagram(
        final_rows,
        u_values,
        v_values,
        png_path,
        pdf_path,
        doping.requested_doping,
        doping.effective_doping,
        title_prefix="Gutzwiller-Jastrow-Pfaffian multistart phase diagram",
    )
    print(f"final data written to: {final_path}")
    print(f"phase diagram written to: {png_path}")
    return final_rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_workflow(args)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
