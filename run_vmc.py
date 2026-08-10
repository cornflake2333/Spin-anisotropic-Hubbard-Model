"""Executable end-to-end VMC workflow for the 4x4 anisotropic Hubbard model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from local_energy import LocalEnergyEvaluator
from pairing_phase import analyze_pairing_phase
from metropolis_sampler import MetropolisSampler
from spin_anisotropic_hubbard import (
    ModelParameters,
    SpinAnisotropicHubbardHamiltonian,
)
from square_lattice import SquareLattice
from sr_optimizer import (
    DEFAULT_ACTIVE_PARAMETERS,
    SUPPORTED_PARAMETERS,
    SROptimizer,
    VariationalParameters,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run lattice construction, Hamiltonian setup, Pfaffian-Jastrow-"
            "Gutzwiller sampling, local-energy evaluation, and SR-CG optimization."
        )
    )

    lattice = parser.add_argument_group("lattice and particles")
    lattice.add_argument("--lx", type=int, default=4)
    lattice.add_argument("--ly", type=int, default=4)
    lattice.add_argument("--bc-x", choices=("PBC", "APBC"), default="APBC")
    lattice.add_argument(
        "--bc-y",
        choices=("PBC", "APBC"),
        default="PBC",
    )
    lattice.add_argument("--n-up", type=int, default=4)
    lattice.add_argument("--n-down", type=int, default=4)

    model = parser.add_argument_group("physical Hamiltonian")
    model.add_argument("--t", type=float, default=1.0)
    model.add_argument("--alpha", type=float, default=0.8)
    model.add_argument("--t-prime", type=float, default=-0.2)
    model.add_argument("--U", type=float, default=4.0)
    model.add_argument("--V", type=float, default=1.0)
    model.add_argument(
        "--mu",
        type=float,
        default=0.0,
        help="physical chemical potential in H; constant in a fixed-N sector",
    )

    ansatz = parser.add_argument_group("initial variational wavefunction")
    ansatz.add_argument("--delta-d", type=float, default=0.4)
    ansatz.add_argument("--delta-px-up", type=float, default=0.2)
    ansatz.add_argument("--delta-py-up-imag", type=float, default=0.2)
    ansatz.add_argument("--delta-px-down", type=float, default=0.2)
    ansatz.add_argument("--delta-py-down-imag", type=float, default=-0.2)
    ansatz.add_argument("--bdg-mu", type=float, default=0.0)
    ansatz.add_argument("--jastrow-v-nn", type=float, default=0.15)
    ansatz.add_argument("--jastrow-v-nnn", type=float, default=0.05)
    ansatz.add_argument(
        "--gutzwiller-g",
        type=float,
        default=0.0,
        help="onsite soft-projection strength; 0 recovers the previous ansatz",
    )

    sr = parser.add_argument_group("SR and conjugate gradient")
    sr.add_argument("--iterations", type=int, default=5)
    sr.add_argument("--sr-samples", type=int, default=500)
    sr.add_argument("--thermalization-sweeps", type=int, default=100)
    sr.add_argument("--sweeps-between-samples", type=int, default=2)
    sr.add_argument("--learning-rate", type=float, default=0.03)
    sr.add_argument("--diagonal-shift", type=float, default=1.0e-2)
    sr.add_argument("--finite-difference-step", type=float, default=1.0e-4)
    sr.add_argument("--max-update-norm", type=float, default=0.1)
    sr.add_argument("--cg-tolerance", type=float, default=1.0e-8)
    sr.add_argument("--cg-max-iterations", type=int, default=None)
    sr.add_argument(
        "--active",
        nargs="+",
        choices=SUPPORTED_PARAMETERS,
        default=list(DEFAULT_ACTIVE_PARAMETERS),
    )

    output = parser.add_argument_group("final measurement and output")
    output.add_argument("--final-samples", type=int, default=1000)
    output.add_argument("--final-thermalization-sweeps", type=int, default=200)
    output.add_argument("--seed", type=int, default=2026)
    output.add_argument("--output", type=Path, default=Path("vmc_results.json"))
    output.add_argument(
        "--quick",
        action="store_true",
        help="cap sampling and iterations for a short end-to-end smoke run",
    )
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    n_sites = args.lx * args.ly
    if args.lx < 2 or args.ly < 2:
        raise ValueError("lx and ly must both be at least 2")
    if not (0 <= args.n_up <= n_sites and 0 <= args.n_down <= n_sites):
        raise ValueError("n_up and n_down must lie between 0 and lx*ly")
    if (args.n_up + args.n_down) % 2:
        raise ValueError("the pure Pfaffian ansatz requires an even total particle number")
    if args.iterations < 0:
        raise ValueError("iterations cannot be negative")
    if args.sr_samples < 2 or args.final_samples < 1:
        raise ValueError("sr_samples >= 2 and final_samples >= 1 are required")
    if args.thermalization_sweeps < 0 or args.final_thermalization_sweeps < 0:
        raise ValueError("thermalization sweeps cannot be negative")
    if args.sweeps_between_samples < 1:
        raise ValueError("sweeps_between_samples must be positive")
    if args.gutzwiller_g < 0.0:
        raise ValueError("gutzwiller_g must be non-negative")


def complex_json(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


def parameters_json(parameters: VariationalParameters) -> dict[str, object]:
    return {
        "delta_d": complex_json(parameters.delta_d),
        "delta_px_up": complex_json(parameters.delta_px_up),
        "delta_py_up": complex_json(parameters.delta_py_up),
        "delta_px_down": complex_json(parameters.delta_px_down),
        "delta_py_down": complex_json(parameters.delta_py_down),
        "bdg_mu": parameters.bdg_mu,
        "jastrow_v_nn": parameters.jastrow_v_nn,
        "jastrow_v_nnn": parameters.jastrow_v_nnn,
        "gutzwiller_g": parameters.gutzwiller_g,
    }


def apply_quick_limits(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.iterations = min(args.iterations, 2)
    args.sr_samples = min(args.sr_samples, 100)
    args.thermalization_sweeps = min(args.thermalization_sweeps, 20)
    args.sweeps_between_samples = min(args.sweeps_between_samples, 1)
    args.final_samples = min(args.final_samples, 200)
    args.final_thermalization_sweeps = min(
        args.final_thermalization_sweeps, 30
    )


def run_workflow(args: argparse.Namespace) -> dict[str, object]:
    apply_quick_limits(args)
    validate_arguments(args)

    lattice = SquareLattice(
        lx=args.lx,
        ly=args.ly,
        bc_x=args.bc_x,
        bc_y=args.bc_y,
    )
    model_parameters = ModelParameters(
        t=args.t,
        alpha=args.alpha,
        t_prime=args.t_prime,
        U=args.U,
        V=args.V,
        mu=args.mu,
    )
    hamiltonian = SpinAnisotropicHubbardHamiltonian(lattice, model_parameters)
    parameters = VariationalParameters(
        delta_d=complex(args.delta_d),
        delta_px_up=complex(args.delta_px_up),
        delta_py_up=complex(0.0, args.delta_py_up_imag),
        delta_px_down=complex(args.delta_px_down),
        delta_py_down=complex(0.0, args.delta_py_down_imag),
        bdg_mu=args.bdg_mu,
        jastrow_v_nn=args.jastrow_v_nn,
        jastrow_v_nnn=args.jastrow_v_nnn,
        gutzwiller_g=args.gutzwiller_g,
    )

    optimizer = SROptimizer(
        hamiltonian,
        n_up=args.n_up,
        n_down=args.n_down,
        active_parameters=args.active,
        learning_rate=args.learning_rate,
        diagonal_shift=args.diagonal_shift,
        finite_difference_step=args.finite_difference_step,
        max_update_norm=args.max_update_norm,
        cg_tolerance=args.cg_tolerance,
        cg_max_iterations=args.cg_max_iterations,
        seed=args.seed,
    )

    print("=== VMC setup ===")
    print(lattice)
    print(model_parameters)
    print(f"N_up={args.n_up}, N_down={args.n_down}, filling={(args.n_up + args.n_down) / lattice.n_sites:.6f}")
    print(f"active parameters: {', '.join(args.active)}")
    print("=== SR optimization ===")

    history: list[dict[str, object]] = []
    for iteration in range(args.iterations):
        record = optimizer.iteration(
            parameters,
            iteration=iteration,
            n_samples=args.sr_samples,
            thermalization_sweeps=args.thermalization_sweeps,
            sweeps_between_samples=args.sweeps_between_samples,
        )
        parameters = record.parameters_after
        iteration_phase = analyze_pairing_phase(parameters)
        history.append(
            {
                "iteration": iteration,
                "energy": record.estimate.mean_energy,
                "energy_standard_error": record.estimate.energy_standard_error,
                "energy_imaginary_part": record.estimate.energy_imaginary_part,
                "acceptance_rate": record.estimate.acceptance_rate,
                "cg_iterations": record.cg.iterations,
                "cg_residual_norm": record.cg.residual_norm,
                "cg_converged": record.cg.converged,
                "update_norm": float(np.linalg.norm(record.applied_update)),
                "parameters_after": parameters_json(parameters),
                "pairing_phase": iteration_phase.to_dict(),
            }
        )
        status = "converged" if record.cg.converged else "not-converged"
        print(
            f"[{iteration + 1:03d}/{args.iterations:03d}] "
            f"E={record.estimate.mean_energy:.10f} "
            f"+/- {record.estimate.energy_standard_error:.3g}  "
            f"accept={record.estimate.acceptance_rate:.3f}  "
            f"CG={record.cg.iterations}/{record.cg.residual_norm:.2e} "
            f"({status})"
        )

    phase_analysis = analyze_pairing_phase(parameters)
    print("=== Optimized pairing phase ===")
    print(
        f"d_gap={phase_analysis.d_gap:.8g}, "
        f"p_gap={phase_analysis.p_gap:.8g}, "
        f"p_up={phase_analysis.p_gap_up:.8g}, "
        f"p_down={phase_analysis.p_gap_down:.8g}"
    )
    print(f"dominant phase: {phase_analysis.dominant_phase}; {phase_analysis.p_structure}")
    print("=== Final sampling ===")
    final_wavefunction = optimizer.factory.build(parameters)
    final_sampler = MetropolisSampler(
        final_wavefunction,
        n_up=args.n_up,
        n_down=args.n_down,
        seed=args.seed + 1_000_000,
    )
    final_sampling = final_sampler.run(
        n_samples=args.final_samples,
        thermalization_sweeps=args.final_thermalization_sweeps,
        sweeps_between_samples=args.sweeps_between_samples,
    )
    evaluator = LocalEnergyEvaluator(hamiltonian, final_wavefunction)
    points = evaluator.evaluate_configurations(final_sampling.samples)
    energies = [point.energy for point in points if point.energy is not None]
    if len(energies) != args.final_samples:
        raise RuntimeError("a final Metropolis sample unexpectedly lies on a node")

    total = np.asarray([energy.total for energy in energies], dtype=complex)
    kinetic_up = np.asarray([energy.kinetic_up for energy in energies], dtype=complex)
    kinetic_down = np.asarray(
        [energy.kinetic_down for energy in energies], dtype=complex
    )
    onsite_u = np.asarray([energy.onsite_U for energy in energies], dtype=float)
    same_spin_v = np.asarray(
        [energy.same_spin_V for energy in energies], dtype=float
    )
    chemical = np.asarray(
        [energy.chemical_potential for energy in energies], dtype=float
    )
    centered = total - np.mean(total)
    standard_error = float(
        np.sqrt(np.mean(np.abs(centered) ** 2) / len(total))
    )

    final_summary = {
        "energy": complex_json(complex(np.mean(total))),
        "energy_per_site": float(np.mean(total).real / lattice.n_sites),
        "energy_standard_error": standard_error,
        "kinetic_up": complex_json(complex(np.mean(kinetic_up))),
        "kinetic_down": complex_json(complex(np.mean(kinetic_down))),
        "onsite_U": float(np.mean(onsite_u)),
        "same_spin_V": float(np.mean(same_spin_v)),
        "chemical_potential": float(np.mean(chemical)),
        "acceptance_rate": final_sampling.acceptance_rate,
        "mean_filling": final_sampling.mean_filling,
        "mean_double_occupancy": final_sampling.mean_double_occupancy,
        "mean_density_up": final_sampling.mean_density_up.tolist(),
        "mean_density_down": final_sampling.mean_density_down.tolist(),
        "n_samples": len(total),
    }

    result: dict[str, object] = {
        "lattice": {
            "lx": lattice.lx,
            "ly": lattice.ly,
            "bc_x": lattice.bc_x,
            "bc_y": lattice.bc_y,
        },
        "particles": {"n_up": args.n_up, "n_down": args.n_down},
        "hamiltonian": {
            "t": args.t,
            "alpha": args.alpha,
            "t_prime": args.t_prime,
            "U": args.U,
            "V": args.V,
            "mu": args.mu,
        },
        "active_parameters": list(args.active),
        "initial_parameters": parameters_json(
            VariationalParameters(
                delta_d=complex(args.delta_d),
                delta_px_up=complex(args.delta_px_up),
                delta_py_up=complex(0.0, args.delta_py_up_imag),
                delta_px_down=complex(args.delta_px_down),
                delta_py_down=complex(0.0, args.delta_py_down_imag),
                bdg_mu=args.bdg_mu,
                jastrow_v_nn=args.jastrow_v_nn,
                jastrow_v_nnn=args.jastrow_v_nnn,
                gutzwiller_g=args.gutzwiller_g,
            )
        ),
        "optimized_parameters": parameters_json(parameters),
        "pairing_phase": phase_analysis.to_dict(),
        "sr_history": history,
        "final": final_summary,
        "seed": args.seed,
    }

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)

    print(
        f"final E={np.mean(total).real:.10f} "
        f"+/- {standard_error:.3g}, "
        f"E/site={np.mean(total).real / lattice.n_sites:.10f}"
    )
    print(
        f"acceptance={final_sampling.acceptance_rate:.3f}, "
        f"filling={final_sampling.mean_filling:.6f}, "
        f"double occupancy={final_sampling.mean_double_occupancy:.6f}"
    )
    print(f"results written to: {output_path}")
    return result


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

