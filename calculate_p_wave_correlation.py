"""Calculate and plot the equal-time p-wave pair correlation versus distance."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from measure_finite_size_pairing import load_optimized_state
from metropolis_sampler import MetropolisSampler
from p_wave_pair_correlation import PWavePairCorrelationEvaluator
from spin_anisotropic_hubbard import (
    ModelParameters,
    SpinAnisotropicHubbardHamiltonian,
)
from sr_optimizer import VariationalWavefunctionFactory


CSV_FIELDS = (
    "distance_squared",
    "distance",
    "displacement_count",
    "correlation_real",
    "correlation_imag",
    "standard_error",
    "correlation_up_real",
    "correlation_up_imag",
    "correlation_down_real",
    "correlation_down_imag",
)


def _complex_json(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def _matrix_json(matrix: np.ndarray) -> list[list[dict[str, float]]]:
    return [
        [_complex_json(complex(value)) for value in row]
        for row in np.asarray(matrix)
    ]


def _p_structure(chirality_up: float, chirality_down: float) -> str:
    up_chiral = abs(chirality_up) >= 0.5
    down_chiral = abs(chirality_down) >= 0.5
    if up_chiral and down_chiral:
        return (
            "helical p-wave"
            if chirality_up * chirality_down < 0.0
            else "chiral p-wave"
        )
    if up_chiral or down_chiral:
        return "spin-selective chiral p-wave"
    return "nonchiral/anisotropic p-wave"


def _plot(
    rows: Sequence[dict[str, object]],
    png: Path,
    pdf: Path,
    model: ModelParameters,
    doping: float,
) -> None:
    import os

    if os.name == "nt":
        os.environ.setdefault("WINDIR", os.environ.get("SystemRoot", r"C:\Windows"))
    os.environ.setdefault("MPLCONFIGDIR", str(png.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    distance = np.asarray([float(row["distance"]) for row in rows])
    correlation = np.asarray([float(row["correlation_real"]) for row in rows])
    error = np.asarray([float(row["standard_error"]) for row in rows])
    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    axis.errorbar(
        distance,
        correlation,
        yerr=error,
        marker="o",
        linewidth=1.5,
        capsize=3,
        color="#b2182b",
        label=r"$C_p(r)$",
    )
    axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axis.set_xlabel(r"minimum-image distance $r$")
    axis.set_ylabel(r"equal-time pair correlation $C_p(r)$")
    axis.set_title(
        rf"8x8, $U={model.U:g}$, $V={model.V:g}$, "
        rf"hole doping $\delta={doping:g}$"
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(png, dpi=220)
    figure.savefig(pdf)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Re-sample an optimized fixed-N Pfaffian state and measure the "
            "equal-time p-wave pair correlation C_p(r)."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--t", type=float, default=None,
        help="nearest-neighbor hopping scale (default: value in input JSON)",
    )
    parser.add_argument(
        "--alpha", type=float, default=None,
        help="spin-dependent hopping anisotropy (default: input JSON)",
    )
    parser.add_argument(
        "--t-prime", type=float, default=None,
        help="next-nearest-neighbor hopping (default: input JSON)",
    )
    parser.add_argument(
        "--U", "--u", dest="U", type=float, default=None,
        help="onsite Hubbard interaction (default: input JSON)",
    )
    parser.add_argument(
        "--V", "--v", dest="V", type=float, default=None,
        help="same-spin nearest-neighbor interaction (default: input JSON)",
    )
    parser.add_argument(
        "--mu", type=float, default=None,
        help="Hamiltonian chemical potential (default: input JSON)",
    )
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--thermalization-sweeps", type=int, default=100)
    parser.add_argument("--sweeps-between-samples", type=int, default=2)
    parser.add_argument(
        "--origins-per-sample",
        type=int,
        default=8,
        help="random spatial origins per displacement; >=N uses the exact origin sum",
    )
    parser.add_argument("--seed", type=int, default=8125)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="output directory (default: generated from lattice, U, V, and doping)",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--quick", action="store_true")
    return parser


def _number_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def _override_hamiltonian(
    hamiltonian: SpinAnisotropicHubbardHamiltonian,
    args: argparse.Namespace,
) -> SpinAnisotropicHubbardHamiltonian:
    """Return a Hamiltonian with requested CLI overrides applied."""
    original = hamiltonian.parameters
    model = ModelParameters(
        t=original.t if args.t is None else args.t,
        alpha=original.alpha if args.alpha is None else args.alpha,
        t_prime=original.t_prime if args.t_prime is None else args.t_prime,
        U=original.U if args.U is None else args.U,
        V=original.V if args.V is None else args.V,
        mu=original.mu if args.mu is None else args.mu,
    )
    values = np.asarray(
        [model.t, model.alpha, model.t_prime, model.U, model.V, model.mu],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("Hamiltonian parameters must all be finite")
    return SpinAnisotropicHubbardHamiltonian(hamiltonian.lattice, model)


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.thermalization_sweeps < 0:
        raise ValueError("thermalization_sweeps cannot be negative")
    if args.sweeps_between_samples < 1:
        raise ValueError("sweeps_between_samples must be positive")
    if args.origins_per_sample < 1:
        raise ValueError("origins_per_sample must be positive")
    if args.quick:
        args.samples = min(args.samples, 8)
        args.thermalization_sweeps = min(args.thermalization_sweeps, 5)
        args.sweeps_between_samples = 1
        args.origins_per_sample = min(args.origins_per_sample, 2)

    input_path = args.input.resolve()
    if not input_path.exists():
        raise ValueError(f"optimized result does not exist: {input_path}")
    lattice, hamiltonian, parameters, n_up, n_down = load_optimized_state(input_path)
    input_model = hamiltonian.parameters
    hamiltonian = _override_hamiltonian(hamiltonian, args)
    if (lattice.lx, lattice.ly) != (8, 8):
        raise ValueError("this workflow requires an 8x8 optimized state")
    doping = 1.0 - (n_up + n_down) / lattice.n_sites
    if not np.isclose(doping, 0.125):
        raise ValueError("this workflow requires hole doping 0.125")

    wavefunction = VariationalWavefunctionFactory(hamiltonian).build(parameters)
    sampler = MetropolisSampler(
        wavefunction,
        n_up=n_up,
        n_down=n_down,
        seed=args.seed,
    )
    model = hamiltonian.parameters
    if model != input_model:
        print(
            "warning: Hamiltonian overrides are being used with the variational "
            "parameters stored in the input file; re-optimize for production results"
        )
    print(
        f"sampling 8x8: t={model.t:g}, alpha={model.alpha:g}, "
        f"t'={model.t_prime:g}, U={model.U:g}, V={model.V:g}, "
        f"mu={model.mu:g}, N_up={n_up}, N_down={n_down}, "
        f"delta={doping:.6f}"
    )
    sampling = sampler.run(
        n_samples=args.samples,
        thermalization_sweeps=args.thermalization_sweeps,
        sweeps_between_samples=args.sweeps_between_samples,
    )
    evaluator = PWavePairCorrelationEvaluator(wavefunction)
    result = evaluator.measure(
        sampling.samples,
        origins_per_sample=args.origins_per_sample,
        seed=args.seed + 1_000_000,
    )

    rows: list[dict[str, object]] = []
    for point in result.radial:
        rows.append(
            {
                "distance_squared": point.distance_squared,
                "distance": point.distance,
                "displacement_count": point.displacement_count,
                "correlation_real": point.mean.real,
                "correlation_imag": point.mean.imag,
                "standard_error": point.standard_error,
                "correlation_up_real": point.mean_up.real,
                "correlation_up_imag": point.mean_up.imag,
                "correlation_down_real": point.mean_down.real,
                "correlation_down_imag": point.mean_down.imag,
            }
        )

    if args.output_dir is None:
        default_name = (
            f"p_wave_correlation_{lattice.lx}x{lattice.ly}_"
            f"U{_number_tag(model.U)}_V{_number_tag(model.V)}_"
            f"doping{_number_tag(doping)}"
        )
        output_dir = Path(default_name).resolve()
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "p_wave_correlation_vs_distance.csv"
    json_path = output_dir / "p_wave_correlation_details.json"
    png_path = output_dir / "p_wave_correlation_vs_distance.png"
    pdf_path = output_dir / "p_wave_correlation_vs_distance.pdf"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    p_structure = _p_structure(result.chirality_up, result.chirality_down)
    payload: dict[str, object] = {
        "definition": (
            "C_ab^sigma(R)=N^-1 sum_i "
            "<P_a,sigma^dagger(i+R) P_b,sigma(i)>"
        ),
        "normalization": "leading px/py eigenchannel; average of up/down spins",
        "input_file": str(input_path),
        "hamiltonian_overridden": model != input_model,
        "lattice": {
            "lx": lattice.lx,
            "ly": lattice.ly,
            "bc_x": lattice.bc_x,
            "bc_y": lattice.bc_y,
        },
        "particles": {
            "n_up": n_up,
            "n_down": n_down,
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
        "sampling": {
            "samples": args.samples,
            "thermalization_sweeps": args.thermalization_sweeps,
            "sweeps_between_samples": args.sweeps_between_samples,
            "origins_per_sample": args.origins_per_sample,
            "acceptance_rate": sampling.acceptance_rate,
            "seed": args.seed,
        },
        "p_wave": {
            "structure_matrix_up": _matrix_json(result.structure_matrix_up),
            "structure_matrix_down": _matrix_json(result.structure_matrix_down),
            "leading_eigenvalue_up": result.leading_eigenvalue_up,
            "leading_eigenvalue_down": result.leading_eigenvalue_down,
            "leading_vector_up": [
                _complex_json(complex(value)) for value in result.leading_vector_up
            ],
            "leading_vector_down": [
                _complex_json(complex(value)) for value in result.leading_vector_down
            ],
            "chirality_up": result.chirality_up,
            "chirality_down": result.chirality_down,
            "classification": p_structure,
        },
        "radial_correlation": rows,
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    if args.plot:
        try:
            _plot(rows, png_path, pdf_path, model, doping)
        except ModuleNotFoundError:
            print("warning: Matplotlib is unavailable; CSV/JSON were written without plots")
        else:
            print(f"plot written to: {png_path}")
    print(
        f"acceptance={sampling.acceptance_rate:.3f}, "
        f"chirality(up,down)=({result.chirality_up:.3f},{result.chirality_down:.3f}), "
        f"{p_structure}"
    )
    print(f"correlation data written to: {csv_path}")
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
