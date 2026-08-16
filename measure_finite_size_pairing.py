"""Measure d/p pair structure factors from optimized finite-size VMC states."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from metropolis_sampler import MetropolisSampler
from pair_structure_factor import (
    PairBlockEstimate,
    PairStructureFactorEvaluator,
    normalized_chirality,
    order_parameter_from_structure_factor,
)
from spin_anisotropic_hubbard import (
    ModelParameters,
    SpinAnisotropicHubbardHamiltonian,
)
from square_lattice import SquareLattice
from sr_optimizer import VariationalParameters, VariationalWavefunctionFactory


CSV_FIELDS = (
    "lx",
    "ly",
    "n_sites",
    "n_up",
    "n_down",
    "hole_doping",
    "d_structure_factor",
    "d_standard_error",
    "d_order_squared",
    "d_order_parameter",
    "p_up_structure_factor",
    "p_up_standard_error",
    "p_down_structure_factor",
    "p_down_standard_error",
    "p_structure_factor",
    "p_standard_error",
    "p_order_squared",
    "p_order_parameter",
    "chirality_up",
    "chirality_down",
    "p_structure",
    "leading_channel",
    "acceptance_rate",
    "n_samples",
    "pair_draws",
    "seed",
    "input_file",
)


def _decode_complex(value: object) -> complex:
    if isinstance(value, dict):
        return complex(float(value["real"]), float(value["imag"]))
    return complex(value)  # type: ignore[arg-type]


def _parameters_from_payload(payload: dict[str, object]) -> VariationalParameters:
    values = payload.get("optimized_parameters")
    if not isinstance(values, dict):
        raise ValueError("input JSON has no optimized_parameters object")
    return VariationalParameters(
        delta_s=_decode_complex(values.get("delta_s", 0.0)),
        delta_d=_decode_complex(values["delta_d"]),
        delta_px_up=_decode_complex(values["delta_px_up"]),
        delta_py_up=_decode_complex(values["delta_py_up"]),
        delta_px_down=_decode_complex(values["delta_px_down"]),
        delta_py_down=_decode_complex(values["delta_py_down"]),
        bdg_mu=float(values["bdg_mu"]),
        jastrow_v_nn=float(values["jastrow_v_nn"]),
        jastrow_v_nnn=float(values["jastrow_v_nnn"]),
        gutzwiller_g=float(values.get("gutzwiller_g", 0.0)),
    )


def _mapping(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"input JSON has no {key} object")
    return value


def load_optimized_state(
    path: Path,
) -> tuple[
    SquareLattice,
    SpinAnisotropicHubbardHamiltonian,
    VariationalParameters,
    int,
    int,
]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    lattice_data = _mapping(payload, "lattice")
    particle_data = _mapping(payload, "particles")
    model_data = _mapping(payload, "hamiltonian")
    lattice = SquareLattice(
        int(lattice_data["lx"]),
        int(lattice_data["ly"]),
        str(lattice_data["bc_x"]),
        str(lattice_data["bc_y"]),
    )
    model_parameters = ModelParameters(
        t=float(model_data["t"]),
        alpha=float(model_data["alpha"]),
        t_prime=float(model_data["t_prime"]),
        U=float(model_data["U"]),
        V=float(model_data["V"]),
        mu=float(model_data["mu"]),
    )
    hamiltonian = SpinAnisotropicHubbardHamiltonian(lattice, model_parameters)
    parameters = _parameters_from_payload(payload)
    n_up = int(particle_data["n_up"])
    n_down = int(particle_data["n_down"])
    return lattice, hamiltonian, parameters, n_up, n_down


def _complex_json(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def _matrix_json(matrix: np.ndarray) -> list[list[dict[str, float]]]:
    return [
        [_complex_json(complex(value)) for value in row]
        for row in np.asarray(matrix)
    ]


def _estimate_json(estimate: PairBlockEstimate) -> dict[str, object]:
    return {
        "labels": list(estimate.labels),
        "matrix": _matrix_json(estimate.matrix),
        "element_standard_error": estimate.element_standard_error.tolist(),
        "eigenvalues": estimate.eigenvalues.tolist(),
        "eigenvectors": _matrix_json(estimate.eigenvectors),
        "leading_eigenvalue": estimate.leading_eigenvalue,
        "leading_standard_error": estimate.leading_standard_error,
        "antihermitian_norm_before_symmetrization": estimate.antihermitian_norm,
    }


def _p_structure(chirality_up: float, chirality_down: float) -> str:
    up_chiral = abs(chirality_up) >= 0.5
    down_chiral = abs(chirality_down) >= 0.5
    if up_chiral and down_chiral:
        if chirality_up * chirality_down < 0.0:
            return "helical p-wave"
        return "chiral p-wave"
    if up_chiral or down_chiral:
        return "spin-selective chiral p-wave"
    return "nonchiral/anisotropic p-wave"


def measure_one(
    path: Path,
    n_samples: int,
    thermalization_sweeps: int,
    sweeps_between_samples: int,
    pair_draws: int | None,
    seed: int,
) -> tuple[dict[str, object], dict[str, object]]:
    lattice, hamiltonian, parameters, n_up, n_down = load_optimized_state(path)
    wavefunction = VariationalWavefunctionFactory(hamiltonian).build(parameters)
    sampler = MetropolisSampler(
        wavefunction,
        n_up=n_up,
        n_down=n_down,
        seed=seed,
    )
    sampling = sampler.run(
        n_samples=n_samples,
        thermalization_sweeps=thermalization_sweeps,
        sweeps_between_samples=sweeps_between_samples,
    )
    evaluator = PairStructureFactorEvaluator(wavefunction)
    estimates = evaluator.measure(
        sampling.samples,
        pair_draws=pair_draws,
        seed=seed + 1_000_000,
    )
    d = estimates["d"]
    p_up = estimates["p_up"]
    p_down = estimates["p_down"]
    d_structure = float(d.matrix[0, 0].real)
    p_up_structure = p_up.leading_eigenvalue
    p_down_structure = p_down.leading_eigenvalue
    p_structure = 0.5 * (p_up_structure + p_down_structure)
    p_error = 0.5 * math.hypot(
        p_up.leading_standard_error,
        p_down.leading_standard_error,
    )
    chirality_up = normalized_chirality(p_up.leading_eigenvector)
    chirality_down = normalized_chirality(p_down.leading_eigenvector)
    structure = _p_structure(chirality_up, chirality_down)
    n_sites = lattice.n_sites
    row: dict[str, object] = {
        "lx": lattice.lx,
        "ly": lattice.ly,
        "n_sites": n_sites,
        "n_up": n_up,
        "n_down": n_down,
        "hole_doping": 1.0 - (n_up + n_down) / n_sites,
        "d_structure_factor": d_structure,
        "d_standard_error": d.leading_standard_error,
        "d_order_squared": d_structure / n_sites,
        "d_order_parameter": order_parameter_from_structure_factor(
            d_structure,
            n_sites,
        ),
        "p_up_structure_factor": p_up_structure,
        "p_up_standard_error": p_up.leading_standard_error,
        "p_down_structure_factor": p_down_structure,
        "p_down_standard_error": p_down.leading_standard_error,
        "p_structure_factor": p_structure,
        "p_standard_error": p_error,
        "p_order_squared": p_structure / n_sites,
        "p_order_parameter": order_parameter_from_structure_factor(
            p_structure,
            n_sites,
        ),
        "chirality_up": chirality_up,
        "chirality_down": chirality_down,
        "p_structure": structure,
        "leading_channel": "p" if p_structure > d_structure else "d",
        "acceptance_rate": sampling.acceptance_rate,
        "n_samples": n_samples,
        "pair_draws": "exact" if pair_draws is None else pair_draws,
        "seed": seed,
        "input_file": str(path.resolve()),
    }
    details: dict[str, object] = {
        "input_file": str(path.resolve()),
        "lattice": {
            "lx": lattice.lx,
            "ly": lattice.ly,
            "n_sites": n_sites,
            "bc_x": lattice.bc_x,
            "bc_y": lattice.bc_y,
        },
        "particles": {"n_up": n_up, "n_down": n_down},
        "sampling": {
            "n_samples": n_samples,
            "thermalization_sweeps": thermalization_sweeps,
            "sweeps_between_samples": sweeps_between_samples,
            "pair_draws": "exact" if pair_draws is None else pair_draws,
            "acceptance_rate": sampling.acceptance_rate,
            "seed": seed,
        },
        "channels": {
            name: _estimate_json(estimate)
            for name, estimate in estimates.items()
        },
        "summary": row,
    }
    return row, details


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def _plot(rows: Sequence[dict[str, object]], png: Path, pdf: Path) -> None:
    import os

    if os.name == "nt":
        os.environ.setdefault("WINDIR", os.environ.get("SystemRoot", r"C:\Windows"))
    os.environ.setdefault("MPLCONFIGDIR", str(png.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(rows, key=lambda row: int(row["lx"]))
    inverse_l = np.asarray([1.0 / int(row["lx"]) for row in ordered])
    d_value = np.asarray([float(row["d_order_squared"]) for row in ordered])
    p_value = np.asarray([float(row["p_order_squared"]) for row in ordered])
    d_error = np.asarray(
        [float(row["d_standard_error"]) / int(row["n_sites"]) for row in ordered]
    )
    p_error = np.asarray(
        [float(row["p_standard_error"]) / int(row["n_sites"]) for row in ordered]
    )
    figure, axis = plt.subplots(figsize=(7.0, 5.0))
    axis.errorbar(inverse_l, d_value, yerr=d_error, marker="o", capsize=3, label="d")
    axis.errorbar(inverse_l, p_value, yerr=p_error, marker="s", capsize=3, label="p")
    for x, row in zip(inverse_l, ordered):
        axis.annotate(f"L={row['lx']}", (x, float(row["d_order_squared"])))
    axis.set_xlabel("1 / L")
    axis.set_ylabel(r"pair structure factor / N = $|\Phi|^2_L$")
    axis.set_title("Finite-size superconducting pair structure factors")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(png, dpi=220)
    figure.savefig(pdf)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure number-conserving d/p pair structure factors from "
            "optimized run_vmc or run_gutzwiller_vmc JSON files."
        )
    )
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--thermalization-sweeps", type=int, default=100)
    parser.add_argument("--sweeps-between-samples", type=int, default=2)
    parser.add_argument(
        "--pair-draws",
        type=int,
        default=16,
        help="unbiased valid bond-pair draws per sample and channel block",
    )
    parser.add_argument(
        "--exact-bond-sum",
        action="store_true",
        help="sum every bond pair; intended only for small lattices",
    )
    parser.add_argument("--seed", type=int, default=4200)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("finite_size_pairing"),
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write PNG/PDF finite-size plots when Matplotlib is available",
    )
    return parser


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.thermalization_sweeps < 0:
        raise ValueError("thermalization_sweeps cannot be negative")
    if args.sweeps_between_samples < 1:
        raise ValueError("sweeps_between_samples must be positive")
    if args.pair_draws < 1:
        raise ValueError("pair_draws must be positive")
    if args.quick:
        args.samples = min(args.samples, 8)
        args.thermalization_sweeps = min(args.thermalization_sweeps, 5)
        args.sweeps_between_samples = 1
        args.pair_draws = min(args.pair_draws, 2)
    pair_draws = None if args.exact_bond_sum else args.pair_draws
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    details: list[dict[str, object]] = []
    seen_sizes: set[tuple[int, int]] = set()
    for index, input_path in enumerate(args.inputs):
        path = input_path.resolve()
        if not path.exists():
            raise ValueError(f"optimized result does not exist: {path}")
        print(f"[{index + 1}/{len(args.inputs)}] measuring {path.name}")
        row, detail = measure_one(
            path,
            n_samples=args.samples,
            thermalization_sweeps=args.thermalization_sweeps,
            sweeps_between_samples=args.sweeps_between_samples,
            pair_draws=pair_draws,
            seed=args.seed + 10_000 * index,
        )
        size = int(row["lx"]), int(row["ly"])
        if size in seen_sizes:
            raise ValueError(f"duplicate lattice size in inputs: {size[0]}x{size[1]}")
        seen_sizes.add(size)
        rows.append(row)
        details.append(detail)
        print(
            f"  L={size[0]}x{size[1]}, Sd/N={float(row['d_order_squared']):.6g}, "
            f"Sp/N={float(row['p_order_squared']):.6g}, "
            f"leading={row['leading_channel']}"
        )
    rows.sort(key=lambda row: (int(row["n_sites"]), int(row["lx"])))
    csv_path = output_dir / "pair_structure_factors.csv"
    json_path = output_dir / "pair_structure_factors.json"
    png_path = output_dir / "pair_structure_factors.png"
    pdf_path = output_dir / "pair_structure_factors.pdf"
    _write_csv(csv_path, rows)
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "normalization": {
                    "structure_factor": "S=<A^dagger A>/N_sites",
                    "order_squared": "S/N_sites",
                    "order_parameter": "sqrt(max(S/N_sites,0))",
                    "p_combination": "mean of leading px/py eigenvalues for up/down",
                },
                "results": details,
            },
            stream,
            indent=2,
            ensure_ascii=False,
        )
    if args.plot:
        try:
            _plot(rows, png_path, pdf_path)
        except ModuleNotFoundError:
            print("warning: Matplotlib is unavailable; CSV/JSON were written without plots")
        else:
            print(f"finite-size plot written to: {png_path}")
    print(f"CSV written to: {csv_path}")
    return rows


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
