"""Sample and calculate the effective pair momentum distribution."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from calculate_p_wave_correlation import _number_tag, _override_hamiltonian
from effective_pair_momentum import EffectivePairMomentumEvaluator
from measure_finite_size_pairing import load_optimized_state
from metropolis_sampler import MetropolisSampler
from sr_optimizer import VariationalWavefunctionFactory, VariationalParameters


CHANNELS = (
    "s",
    "d",
    "px_up",
    "py_up",
    "px_down",
    "py_down",
    "p_up",
    "p_down",
    "p_average",
    "px_average",
    "py_average",
)


def _complex_json(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def _normalized_gap_vector(
    x_value: complex,
    y_value: complex,
    fallback: tuple[complex, complex],
) -> np.ndarray:
    vector = np.asarray((x_value, y_value), dtype=np.complex128)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-14:
        vector = np.asarray(fallback, dtype=np.complex128)
        norm = float(np.linalg.norm(vector))
    return vector / norm


def _p_vectors(parameters: VariationalParameters) -> dict[str, np.ndarray]:
    # Pair annihilators transform with the complex-conjugate BdG gap vector.
    # Otherwise a chiral state is projected onto the opposite, subleading
    # chirality.
    return {
        "up": _normalized_gap_vector(
            np.conjugate(parameters.delta_px_up),
            np.conjugate(parameters.delta_py_up),
            (1.0, 1.0j),
        ),
        "down": _normalized_gap_vector(
            np.conjugate(parameters.delta_px_down),
            np.conjugate(parameters.delta_py_down),
            (1.0, -1.0j),
        ),
    }


def _plot_momentum(
    result,
    lx: int,
    ly: int,
    output: Path,
) -> None:
    import os

    if os.name == "nt":
        os.environ.setdefault("WINDIR", os.environ.get("SystemRoot", r"C:\Windows"))
    os.environ.setdefault("MPLCONFIGDIR", str(output.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = sorted(
        zip(
            result.momentum_indices,
            result.momenta,
            result.effective_momentum,
        ),
        key=lambda item: (item[0][1], item[0][0]),
    )
    mode_x = sorted({entry[0][0] for entry in entries})
    mode_y = sorted({entry[0][1] for entry in entries})
    x_lookup = {value: index for index, value in enumerate(mode_x)}
    y_lookup = {value: index for index, value in enumerate(mode_y)}
    values = np.zeros((len(mode_y), len(mode_x)), dtype=float)
    for (nx, ny), _, value in entries:
        values[y_lookup[ny], x_lookup[nx]] = value.real

    kx = 2.0 * np.pi * np.asarray(mode_x, dtype=float) / lx
    ky = 2.0 * np.pi * np.asarray(mode_y, dtype=float) / ly
    figure, axis = plt.subplots(figsize=(7.0, 5.8))
    image = axis.imshow(
        values,
        origin="lower",
        aspect="equal",
        extent=(kx[0], kx[-1], ky[0], ky[-1]),
        interpolation="nearest",
        cmap="coolwarm",
    )
    axis.set_xlabel(r"$k_x$")
    axis.set_ylabel(r"$k_y$")
    axis.set_title(
        rf"$N^{{\rm eff}}_{{{result.channel}\rm-pair}}(\mathbf{{k}})$"
    )
    figure.colorbar(image, ax=axis, label="effective pair momentum distribution")
    figure.tight_layout()
    figure.savefig(output, dpi=220)
    figure.savefig(output.with_suffix(".pdf"))
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate N_eff_pair(k) from an optimized fixed-number "
            "Pfaffian-Jastrow-Gutzwiller state."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--channel", choices=CHANNELS, default="p_average")
    parser.add_argument("--t", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--t-prime", type=float, default=None)
    parser.add_argument("--U", "--u", dest="U", type=float, default=None)
    parser.add_argument("--V", "--v", dest="V", type=float, default=None)
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--thermalization-sweeps", type=int, default=100)
    parser.add_argument("--sweeps-between-samples", type=int, default=2)
    parser.add_argument(
        "--origins-per-sample",
        type=int,
        default=8,
        help="random translation origins per displacement; >=N is exact",
    )
    parser.add_argument("--seed", type=int, default=8125)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--quick", action="store_true")
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.thermalization_sweeps < 0:
        raise ValueError("thermalization_sweeps cannot be negative")
    if args.sweeps_between_samples < 1:
        raise ValueError("sweeps_between_samples must be positive")
    if args.origins_per_sample < 1:
        raise ValueError("origins_per_sample must be positive")
    if args.quick:
        args.samples = min(args.samples, 4)
        args.thermalization_sweeps = min(args.thermalization_sweeps, 3)
        args.sweeps_between_samples = 1
        args.origins_per_sample = min(args.origins_per_sample, 2)

    input_path = args.input.resolve()
    if not input_path.exists():
        raise ValueError(f"optimized result does not exist: {input_path}")
    lattice, hamiltonian, parameters, n_up, n_down = load_optimized_state(
        input_path
    )
    input_model = hamiltonian.parameters
    hamiltonian = _override_hamiltonian(hamiltonian, args)
    model = hamiltonian.parameters
    if model != input_model:
        print(
            "warning: overridden Hamiltonian uses variational parameters from "
            "the input JSON; re-optimize before production measurements"
        )

    doping = 1.0 - (n_up + n_down) / lattice.n_sites
    wavefunction = VariationalWavefunctionFactory(hamiltonian).build(parameters)
    sampler = MetropolisSampler(
        wavefunction,
        n_up=n_up,
        n_down=n_down,
        seed=args.seed,
    )
    print(
        f"sampling {lattice.lx}x{lattice.ly}, channel={args.channel}, "
        f"U={model.U:g}, V={model.V:g}, delta={doping:g}"
    )
    sampling = sampler.run(
        n_samples=args.samples,
        thermalization_sweeps=args.thermalization_sweeps,
        sweeps_between_samples=args.sweeps_between_samples,
    )
    p_vectors = _p_vectors(parameters)
    evaluator = EffectivePairMomentumEvaluator(
        wavefunction,
        channel=args.channel,
        p_vectors=p_vectors,
    )
    result = evaluator.measure(
        sampling.samples,
        origins_per_sample=args.origins_per_sample,
        seed=args.seed + 2_000_000,
    )

    if args.output_dir is None:
        output_name = (
            f"effective_pair_momentum_{args.channel}_"
            f"{lattice.lx}x{lattice.ly}_U{_number_tag(model.U)}_"
            f"V{_number_tag(model.V)}_doping{_number_tag(doping)}"
        )
        output_dir = Path(output_name).resolve()
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    momentum_rows: list[dict[str, object]] = []
    for index, ((nx, ny), (kx, ky)) in enumerate(
        zip(result.momentum_indices, result.momenta)
    ):
        momentum_rows.append(
            {
                "mode_x": nx,
                "mode_y": ny,
                "kx": kx,
                "ky": ky,
                "full_pair_real": result.full_momentum[index].real,
                "full_pair_imag": result.full_momentum[index].imag,
                "disconnected_real": result.disconnected_momentum[index].real,
                "disconnected_imag": result.disconnected_momentum[index].imag,
                "effective_real": result.effective_momentum[index].real,
                "effective_imag": result.effective_momentum[index].imag,
                "standard_error": result.momentum_standard_error[index],
            }
        )
    momentum_csv = output_dir / "effective_pair_momentum_distribution.csv"
    with momentum_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=momentum_rows[0].keys())
        writer.writeheader()
        writer.writerows(momentum_rows)

    real_space_rows: list[dict[str, object]] = []
    for index, (dx, dy) in enumerate(result.displacements):
        real_space_rows.append(
            {
                "dx": dx,
                "dy": dy,
                "full_pair_real": result.full_correlation[index].real,
                "full_pair_imag": result.full_correlation[index].imag,
                "disconnected_real": result.disconnected_correlation[index].real,
                "disconnected_imag": result.disconnected_correlation[index].imag,
                "effective_real": result.effective_correlation[index].real,
                "effective_imag": result.effective_correlation[index].imag,
                "standard_error": result.real_space_standard_error[index],
                "green_up_real": result.green_up[index].real,
                "green_up_imag": result.green_up[index].imag,
                "green_down_real": result.green_down[index].real,
                "green_down_imag": result.green_down[index].imag,
            }
        )
    real_space_csv = output_dir / "effective_pair_correlation_real_space.csv"
    with real_space_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=real_space_rows[0].keys())
        writer.writeheader()
        writer.writerows(real_space_rows)

    maximum_index = int(np.argmax(result.effective_momentum.real))
    maximum_mode = result.momentum_indices[maximum_index]
    maximum_k = result.momenta[maximum_index]
    payload: dict[str, object] = {
        "definition": {
            "full": (
                "C_pair(R)=N^-1 sum_i "
                "<Delta_zeta^dagger(i+R) Delta_zeta(i)>"
            ),
            "disconnected": (
                "C_disc=<c_a^dagger c_c><c_b^dagger c_d>"
                "-<c_a^dagger c_d><c_b^dagger c_c>, summed over pair terms"
            ),
            "effective": "C_eff=C_pair-C_disc",
            "momentum": "N_eff_pair(k)=sum_R exp(+i k.R) C_eff(R)",
        },
        "channel": args.channel,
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
            "t": model.t,
            "alpha": model.alpha,
            "t_prime": model.t_prime,
            "U": model.U,
            "V": model.V,
            "mu": model.mu,
        },
        "p_channel_vectors": {
            spin: [_complex_json(complex(value)) for value in vector]
            for spin, vector in p_vectors.items()
        },
        "sampling": {
            "samples": args.samples,
            "thermalization_sweeps": args.thermalization_sweeps,
            "sweeps_between_samples": args.sweeps_between_samples,
            "origins_per_sample": args.origins_per_sample,
            "acceptance_rate": sampling.acceptance_rate,
            "seed": args.seed,
        },
        "maximum": {
            "mode_x": maximum_mode[0],
            "mode_y": maximum_mode[1],
            "kx": maximum_k[0],
            "ky": maximum_k[1],
            "effective_real": result.effective_momentum[maximum_index].real,
            "effective_imag": result.effective_momentum[maximum_index].imag,
            "standard_error": result.momentum_standard_error[maximum_index],
        },
        "momentum_distribution": momentum_rows,
        "real_space_correlation": real_space_rows,
    }
    json_path = output_dir / "effective_pair_momentum_details.json"
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)

    if args.plot:
        plot_path = output_dir / "effective_pair_momentum_distribution.png"
        try:
            _plot_momentum(result, lattice.lx, lattice.ly, plot_path)
        except ModuleNotFoundError:
            from plot_effective_pair_momentum import plot_csv

            plot_csv(momentum_csv, plot_path, args.channel, lattice.lx, lattice.ly)
            print(f"Pillow fallback plot written to: {plot_path}")
        else:
            print(f"plot written to: {plot_path}")

    print(
        f"maximum at mode={maximum_mode}, "
        f"k=({maximum_k[0]:.6g},{maximum_k[1]:.6g}), "
        f"N_eff={result.effective_momentum[maximum_index].real:.6g}"
    )
    print(f"momentum data written to: {momentum_csv}")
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
