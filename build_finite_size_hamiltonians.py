"""Build 8x8, 12x12, 16x16, and 20x20 anisotropic Hubbard Hamiltonians."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from spin_anisotropic_hubbard import (
    ModelParameters,
    STANDARD_SQUARE_LATTICE_SIZES,
    SpinAnisotropicHubbardHamiltonian,
    build_standard_size_hamiltonians,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Construct finite-size spin-anisotropic Hubbard Hamiltonians "
            "without materializing the exponential many-body matrix."
        )
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(STANDARD_SQUARE_LATTICE_SIZES),
        help="square-lattice linear sizes (default: 8 12 16 20)",
    )
    parser.add_argument("--bc-x", choices=("PBC", "APBC"), default="APBC")
    parser.add_argument("--bc-y", choices=("PBC", "APBC"), default="PBC")
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.8)
    parser.add_argument("--t-prime", type=float, default=-0.2)
    parser.add_argument("--U", type=float, default=4.0)
    parser.add_argument("--V", type=float, default=1.0)
    parser.add_argument("--mu", type=float, default=0.0)
    parser.add_argument(
        "--onsite-only",
        action="store_true",
        help="force t_prime=0 and V=0 while retaining NN hopping and onsite U",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("finite_size_hamiltonians"),
    )
    parser.add_argument(
        "--save-matrices",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save spin-resolved one-body hopping matrices as compressed NPZ",
    )
    return parser


def model_parameters_from_args(args: argparse.Namespace) -> ModelParameters:
    """Apply the requested extended or onsite-only Hamiltonian convention."""
    return ModelParameters(
        t=args.t,
        alpha=args.alpha,
        t_prime=0.0 if args.onsite_only else args.t_prime,
        U=args.U,
        V=0.0 if args.onsite_only else args.V,
        mu=args.mu,
    )

def _nonzero_count(matrix: list[list[float]]) -> int:
    return int(np.count_nonzero(np.asarray(matrix, dtype=float)))


def hamiltonian_summary(
    hamiltonian: SpinAnisotropicHubbardHamiltonian,
) -> dict[str, object]:
    lattice = hamiltonian.lattice
    parameters = hamiltonian.parameters
    return {
        "lx": lattice.lx,
        "ly": lattice.ly,
        "n_sites": lattice.n_sites,
        "bc_x": lattice.bc_x,
        "bc_y": lattice.bc_y,
        "nearest_neighbour_bonds": len(list(lattice.positive_bonds())),
        "next_nearest_neighbour_bonds": len(list(lattice.next_nearest_bonds())),
        "active_next_nearest_hopping_bonds": 0 if parameters.t_prime == 0.0 else len(list(lattice.next_nearest_bonds())),
        "same_spin_nn_interaction_active": parameters.V != 0.0,
        "kinetic_up_nonzero": _nonzero_count(hamiltonian.kinetic_up),
        "kinetic_down_nonzero": _nonzero_count(hamiltonian.kinetic_down),
        "hopping": {
            "t_up_x": parameters.nearest_hopping("up", "x"),
            "t_up_y": parameters.nearest_hopping("up", "y"),
            "t_down_x": parameters.nearest_hopping("down", "x"),
            "t_down_y": parameters.nearest_hopping("down", "y"),
            "t_prime": parameters.t_prime,
        },
    }


def save_one_body_data(
    path: Path,
    hamiltonian: SpinAnisotropicHubbardHamiltonian,
) -> None:
    """Save polynomial-size one-body data; onsite interactions stay in JSON."""
    lattice = hamiltonian.lattice
    coordinates = np.asarray(
        [lattice.coordinate(site) for site in range(lattice.n_sites)],
        dtype=np.int64,
    )
    nn_bonds = np.asarray(
        [
            (
                bond.source,
                bond.target,
                0 if bond.direction == "x" else 1,
                bond.phase,
                int(bond.crosses_boundary),
            )
            for bond in lattice.positive_bonds()
        ],
        dtype=np.int64,
    )
    if hamiltonian.parameters.t_prime == 0.0:
        nnn_bonds = np.empty((0, 4), dtype=np.int64)
    else:
        nnn_bonds = np.asarray(
            [
                (
                    bond.source,
                    bond.target,
                    bond.phase,
                    int(bond.crosses_boundary),
                )
                for bond in lattice.next_nearest_bonds()
            ],
            dtype=np.int64,
        )
    np.savez_compressed(
        path,
        kinetic_up=np.asarray(hamiltonian.kinetic_up, dtype=float),
        kinetic_down=np.asarray(hamiltonian.kinetic_down, dtype=float),
        coordinates=coordinates,
        nn_bonds=nn_bonds,
        nnn_bonds=nnn_bonds,
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    parameters = model_parameters_from_args(args)
    hamiltonians = build_standard_size_hamiltonians(
        parameters=parameters,
        sizes=args.sizes,
        bc_x=args.bc_x,
        bc_y=args.bc_y,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    for size, hamiltonian in hamiltonians.items():
        summary = hamiltonian_summary(hamiltonian)
        if args.save_matrices:
            matrix_path = output_dir / f"hamiltonian_{size}x{size}.npz"
            save_one_body_data(matrix_path, hamiltonian)
            summary["one_body_file"] = matrix_path.name
        summaries.append(summary)
        print(
            f"built {size}x{size}: N={hamiltonian.lattice.n_sites}, "
            f"NN={summary['nearest_neighbour_bonds']}, "
            f"active NNN={summary['active_next_nearest_hopping_bonds']}"
        )

    payload: dict[str, object] = {
        "model_variant": (
            "onsite-only (V=0, t_prime=0)"
            if args.onsite_only else "extended Hubbard"
        ),
        "model": {
            "t": parameters.t,
            "alpha": parameters.alpha,
            "t_prime": parameters.t_prime,
            "U": parameters.U,
            "V": parameters.V,
            "mu": parameters.mu,
        },
        "many_body_matrix_materialized": False,
        "lattices": summaries,
    }
    summary_path = output_dir / "hamiltonian_summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    print(f"summary written to: {summary_path}")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
