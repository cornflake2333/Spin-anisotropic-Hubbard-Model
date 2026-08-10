"""Strong-coupling end-to-end Gutzwiller VMC workflow for the d+p state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from gutzwiller_vmc import optimize_gutzwiller
from pairing_phase import analyze_pairing_phase
from spin_anisotropic_hubbard import (
    ModelParameters,
    SpinAnisotropicHubbardHamiltonian,
)
from square_lattice import SquareLattice
from sr_optimizer import (
    GUTZWILLER_ACTIVE_PARAMETERS,
    SUPPORTED_PARAMETERS,
    VariationalParameters,
)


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Optimize a finite-U d+p Pfaffian-Jastrow-Gutzwiller wavefunction "
            "with fixed-number Metropolis sampling and SR-CG."
        )
    )
    lattice = parser.add_argument_group("lattice and particles")
    lattice.add_argument("--lx", type=int, default=4)
    lattice.add_argument("--ly", type=int, default=4)
    lattice.add_argument("--bc-x", choices=("PBC", "APBC"), default="APBC")
    lattice.add_argument("--bc-y", choices=("PBC", "APBC"), default="PBC")
    lattice.add_argument("--n-up", type=int, default=8)
    lattice.add_argument("--n-down", type=int, default=8)

    model = parser.add_argument_group("strong-coupling Hamiltonian")
    model.add_argument("--t", type=float, default=1.0)
    model.add_argument("--alpha", type=float, default=0.8)
    model.add_argument("--t-prime", type=float, default=-0.2)
    model.add_argument("--U", type=float, default=8.0)
    model.add_argument("--V", type=float, default=1.0)
    model.add_argument(
        "--mu",
        type=float,
        default=0.0,
        help="physical chemical potential; constant in a fixed-N calculation",
    )

    ansatz = parser.add_argument_group("initial d+p Gutzwiller state")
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
        default=1.5,
        help="soft projection exp[-g*D]; finite g retains virtual doublons",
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
        default=list(GUTZWILLER_ACTIVE_PARAMETERS),
    )

    output = parser.add_argument_group("final measurement and output")
    output.add_argument("--final-samples", type=int, default=1000)
    output.add_argument("--final-thermalization-sweeps", type=int, default=200)
    output.add_argument("--seed", type=int, default=2026)
    output.add_argument(
        "--output",
        type=Path,
        default=Path("gutzwiller_vmc_results.json"),
    )
    output.add_argument(
        "--quick",
        action="store_true",
        help="run a small end-to-end smoke calculation",
    )
    return parser


def apply_quick_limits(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.iterations = min(args.iterations, 1)
    args.sr_samples = min(args.sr_samples, 40)
    args.thermalization_sweeps = min(args.thermalization_sweeps, 10)
    args.sweeps_between_samples = min(args.sweeps_between_samples, 1)
    args.final_samples = min(args.final_samples, 80)
    args.final_thermalization_sweeps = min(
        args.final_thermalization_sweeps, 10
    )


def validate_arguments(args: argparse.Namespace) -> None:
    n_sites = args.lx * args.ly
    if args.lx < 2 or args.ly < 2:
        raise ValueError("lx and ly must both be at least 2")
    if not (0 <= args.n_up <= n_sites and 0 <= args.n_down <= n_sites):
        raise ValueError("n_up and n_down must lie between 0 and lx*ly")
    if (args.n_up + args.n_down) % 2:
        raise ValueError("the Pfaffian ansatz requires even total particle number")
    if args.gutzwiller_g < 0.0:
        raise ValueError("gutzwiller_g must be non-negative")
    if args.U <= 0.0:
        raise ValueError("the strong-coupling workflow requires repulsive U > 0")
    if args.iterations < 0:
        raise ValueError("iterations cannot be negative")
    if args.sr_samples < 2 or args.final_samples < 1:
        raise ValueError("sr_samples >= 2 and final_samples >= 1 are required")
    if args.thermalization_sweeps < 0 or args.final_thermalization_sweeps < 0:
        raise ValueError("thermalization sweeps cannot be negative")
    if args.sweeps_between_samples < 1:
        raise ValueError("sweeps_between_samples must be positive")


def run_workflow(args: argparse.Namespace) -> dict[str, object]:
    apply_quick_limits(args)
    validate_arguments(args)
    lattice = SquareLattice(
        lx=args.lx,
        ly=args.ly,
        bc_x=args.bc_x,
        bc_y=args.bc_y,
    )
    physical_parameters = ModelParameters(
        t=args.t,
        alpha=args.alpha,
        t_prime=args.t_prime,
        U=args.U,
        V=args.V,
        mu=args.mu,
    )
    hamiltonian = SpinAnisotropicHubbardHamiltonian(
        lattice,
        physical_parameters,
    )
    initial = VariationalParameters(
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
    strong_coupling_ratio = (
        float("inf") if args.t == 0.0 else args.U / abs(args.t)
    )

    print("=== Strong-coupling Gutzwiller VMC ===")
    print(lattice)
    print(physical_parameters)
    print(
        f"N_up={args.n_up}, N_down={args.n_down}, "
        f"filling={(args.n_up + args.n_down) / lattice.n_sites:.6f}"
    )
    print(
        f"U/|t|={strong_coupling_ratio:.6g}, initial g={args.gutzwiller_g:.6g}"
    )
    if strong_coupling_ratio < 4.0:
        print("warning: U/|t| < 4 is outside the usual strong-coupling regime")
    print(f"active parameters: {', '.join(args.active)}")

    result = optimize_gutzwiller(
        hamiltonian,
        initial,
        n_up=args.n_up,
        n_down=args.n_down,
        n_iterations=args.iterations,
        sr_samples=args.sr_samples,
        thermalization_sweeps=args.thermalization_sweeps,
        sweeps_between_samples=args.sweeps_between_samples,
        final_samples=args.final_samples,
        final_thermalization_sweeps=args.final_thermalization_sweeps,
        active_parameters=args.active,
        learning_rate=args.learning_rate,
        diagonal_shift=args.diagonal_shift,
        finite_difference_step=args.finite_difference_step,
        max_update_norm=args.max_update_norm,
        cg_tolerance=args.cg_tolerance,
        cg_max_iterations=args.cg_max_iterations,
        seed=args.seed,
    )

    history_json: list[dict[str, object]] = []
    for record in result.history:
        phase = analyze_pairing_phase(record.parameters_after)
        status = "converged" if record.cg.converged else "not-converged"
        print(
            f"[{record.iteration + 1:03d}/{args.iterations:03d}] "
            f"E={record.estimate.mean_energy:.10f} "
            f"+/- {record.estimate.energy_standard_error:.3g}  "
            f"accept={record.estimate.acceptance_rate:.3f}  "
            f"g={record.parameters_after.gutzwiller_g:.6g}  "
            f"CG={record.cg.iterations}/{record.cg.residual_norm:.2e} "
            f"({status})"
        )
        history_json.append(
            {
                "iteration": record.iteration,
                "energy": record.estimate.mean_energy,
                "energy_standard_error": record.estimate.energy_standard_error,
                "energy_imaginary_part": record.estimate.energy_imaginary_part,
                "acceptance_rate": record.estimate.acceptance_rate,
                "cg_iterations": record.cg.iterations,
                "cg_residual_norm": record.cg.residual_norm,
                "cg_converged": record.cg.converged,
                "update_norm": float(np.linalg.norm(record.applied_update)),
                "parameters_after": parameters_json(record.parameters_after),
                "pairing_phase": phase.to_dict(),
            }
        )

    optimized = result.parameters
    phase = analyze_pairing_phase(optimized)
    measurement = result.final_sampling.measurement
    payload: dict[str, object] = {
        "ansatz": {
            "form": "exp[-g*D] * exp[J] * Pf[F_d+p]",
            "finite_U_soft_projection": True,
        },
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
            "U_over_abs_t": strong_coupling_ratio,
        },
        "active_parameters": list(args.active),
        "initial_parameters": parameters_json(initial),
        "optimized_parameters": parameters_json(optimized),
        "pairing_phase": phase.to_dict(),
        "sr_history": history_json,
        "final": measurement.to_dict(),
        "seed": args.seed,
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)

    print("=== Final independent measurement ===")
    print(
        f"E={measurement.mean_energy.real:.10f} "
        f"+/- {measurement.energy_standard_error:.3g}, "
        f"E/site={measurement.energy_per_site:.10f}"
    )
    print(
        f"acceptance={measurement.acceptance_rate:.3f}, "
        f"double occupancy/site={measurement.mean_double_occupancy:.6f}"
    )
    print(
        f"d_gap={phase.d_gap:.8g}, p_gap={phase.p_gap:.8g}, "
        f"dominant={phase.dominant_phase}; {phase.p_structure}"
    )
    print(f"optimized g={optimized.gutzwiller_g:.8g}")
    print(f"results written to: {output_path}")
    return payload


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
