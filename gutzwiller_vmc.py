r"""Sampling, local-energy measurement, and SR-CG optimization for a Gutzwiller state.

This module keeps the particle numbers fixed.  Every recorded Fock
configuration C is sampled from |Psi_G(C)|^2 and its local energy is

    E_loc(C) = sum_C' H(C,C') Psi_G(C') / Psi_G(C).

The variational coordinates contain d-wave and equal-spin p-wave gaps, the
BdG chemical potential, short-range density Jastrow parameters, and the
onsite Gutzwiller strength g.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from local_energy import LocalEnergyEvaluator, SectorEnergyPoint
from metropolis_sampler import MetropolisSampler
from spin_anisotropic_hubbard import SpinAnisotropicHubbardHamiltonian
from sr_optimizer import (
    GUTZWILLER_ACTIVE_PARAMETERS,
    SRIteration,
    SROptimizer,
    VariationalParameters,
    VariationalWavefunctionFactory,
)


def _complex_dict(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag)}


@dataclass(frozen=True)
class GutzwillerMeasurement:
    """Monte Carlo estimates and resolved local-energy contributions."""

    mean_energy: complex
    energy_standard_error: float
    energy_per_site: float
    kinetic_up: complex
    kinetic_down: complex
    onsite_U: float
    same_spin_V: float
    chemical_potential: float
    acceptance_rate: float
    mean_filling: float
    mean_double_occupancy: float
    mean_density_up: NDArray[np.float64]
    mean_density_down: NDArray[np.float64]
    n_samples: int

    def to_dict(self) -> dict[str, object]:
        return {
            "energy": _complex_dict(self.mean_energy),
            "energy_standard_error": self.energy_standard_error,
            "energy_per_site": self.energy_per_site,
            "kinetic_up": _complex_dict(self.kinetic_up),
            "kinetic_down": _complex_dict(self.kinetic_down),
            "onsite_U": self.onsite_U,
            "same_spin_V": self.same_spin_V,
            "chemical_potential": self.chemical_potential,
            "acceptance_rate": self.acceptance_rate,
            "mean_filling": self.mean_filling,
            "mean_double_occupancy": self.mean_double_occupancy,
            "mean_density_up": self.mean_density_up.tolist(),
            "mean_density_down": self.mean_density_down.tolist(),
            "n_samples": self.n_samples,
        }


@dataclass(frozen=True)
class GutzwillerSamplingResult:
    """Measurement plus each sampled Fock-space local-energy point."""

    measurement: GutzwillerMeasurement
    local_energy_points: tuple[SectorEnergyPoint, ...]


@dataclass(frozen=True)
class GutzwillerVMCResult:
    """Optimized parameters, SR history, and an independent final measurement."""

    parameters: VariationalParameters
    history: tuple[SRIteration, ...]
    final_sampling: GutzwillerSamplingResult


def sample_and_measure_gutzwiller(
    hamiltonian: SpinAnisotropicHubbardHamiltonian,
    parameters: VariationalParameters,
    n_up: int,
    n_down: int,
    n_samples: int = 1000,
    thermalization_sweeps: int = 200,
    sweeps_between_samples: int = 2,
    seed: int | None = None,
) -> GutzwillerSamplingResult:
    """Sample a fixed-number sector and evaluate E_loc at every recorded point."""
    if parameters.gutzwiller_g < 0.0:
        raise ValueError("gutzwiller_g must be non-negative")
    factory = VariationalWavefunctionFactory(hamiltonian)
    wavefunction = factory.build(parameters)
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
    evaluator = LocalEnergyEvaluator(hamiltonian, wavefunction)
    points = tuple(evaluator.evaluate_configurations(sampling.samples))
    energies = [point.energy for point in points if point.energy is not None]
    if len(energies) != n_samples:
        raise RuntimeError("a sampled configuration unexpectedly lies on a node")

    total = np.asarray([energy.total for energy in energies], dtype=np.complex128)
    kinetic_up = np.asarray(
        [energy.kinetic_up for energy in energies], dtype=np.complex128
    )
    kinetic_down = np.asarray(
        [energy.kinetic_down for energy in energies], dtype=np.complex128
    )
    onsite_u = np.asarray([energy.onsite_U for energy in energies], dtype=float)
    same_spin_v = np.asarray(
        [energy.same_spin_V for energy in energies], dtype=float
    )
    chemical = np.asarray(
        [energy.chemical_potential for energy in energies], dtype=float
    )
    mean_energy = complex(np.mean(total))
    centered = total - mean_energy
    standard_error = float(np.sqrt(np.mean(np.abs(centered) ** 2) / len(total)))
    measurement = GutzwillerMeasurement(
        mean_energy=mean_energy,
        energy_standard_error=standard_error,
        energy_per_site=float(mean_energy.real / hamiltonian.lattice.n_sites),
        kinetic_up=complex(np.mean(kinetic_up)),
        kinetic_down=complex(np.mean(kinetic_down)),
        onsite_U=float(np.mean(onsite_u)),
        same_spin_V=float(np.mean(same_spin_v)),
        chemical_potential=float(np.mean(chemical)),
        acceptance_rate=sampling.acceptance_rate,
        mean_filling=sampling.mean_filling,
        mean_double_occupancy=sampling.mean_double_occupancy,
        mean_density_up=sampling.mean_density_up,
        mean_density_down=sampling.mean_density_down,
        n_samples=len(total),
    )
    return GutzwillerSamplingResult(measurement, points)


def optimize_gutzwiller(
    hamiltonian: SpinAnisotropicHubbardHamiltonian,
    initial_parameters: VariationalParameters,
    n_up: int,
    n_down: int,
    n_iterations: int = 5,
    sr_samples: int = 500,
    thermalization_sweeps: int = 100,
    sweeps_between_samples: int = 2,
    final_samples: int = 1000,
    final_thermalization_sweeps: int = 200,
    active_parameters: Sequence[str] = GUTZWILLER_ACTIVE_PARAMETERS,
    learning_rate: float = 0.03,
    diagonal_shift: float = 1.0e-2,
    finite_difference_step: float = 1.0e-4,
    max_update_norm: float | None = 0.1,
    cg_tolerance: float = 1.0e-8,
    cg_max_iterations: int | None = None,
    seed: int | None = 2026,
) -> GutzwillerVMCResult:
    """Optimize the full d+p/Jastrow/Gutzwiller state and measure it."""
    if initial_parameters.gutzwiller_g < 0.0:
        raise ValueError("initial gutzwiller_g must be non-negative")
    if n_iterations < 0:
        raise ValueError("n_iterations cannot be negative")
    optimizer = SROptimizer(
        hamiltonian,
        n_up=n_up,
        n_down=n_down,
        active_parameters=active_parameters,
        learning_rate=learning_rate,
        diagonal_shift=diagonal_shift,
        finite_difference_step=finite_difference_step,
        max_update_norm=max_update_norm,
        cg_tolerance=cg_tolerance,
        cg_max_iterations=cg_max_iterations,
        seed=seed,
    )
    parameters = initial_parameters
    history: list[SRIteration] = []
    for iteration in range(n_iterations):
        record = optimizer.iteration(
            parameters,
            iteration=iteration,
            n_samples=sr_samples,
            thermalization_sweeps=thermalization_sweeps,
            sweeps_between_samples=sweeps_between_samples,
        )
        history.append(record)
        parameters = record.parameters_after

    final_seed = None if seed is None else seed + 1_000_000
    final_sampling = sample_and_measure_gutzwiller(
        hamiltonian,
        parameters,
        n_up=n_up,
        n_down=n_down,
        n_samples=final_samples,
        thermalization_sweeps=final_thermalization_sweeps,
        sweeps_between_samples=sweeps_between_samples,
        seed=final_seed,
    )
    return GutzwillerVMCResult(parameters, tuple(history), final_sampling)


if __name__ == "__main__":
    from spin_anisotropic_hubbard import ModelParameters
    from square_lattice import SquareLattice

    lattice = SquareLattice(bc_x="APBC", bc_y="PBC")
    model = SpinAnisotropicHubbardHamiltonian(
        lattice,
        ModelParameters(t=1.0, alpha=0.8, t_prime=-0.2, U=8.0, V=1.0),
    )
    initial = VariationalParameters(
        delta_d=0.4,
        delta_px_up=0.2,
        delta_py_up=0.2j,
        delta_px_down=0.2,
        delta_py_down=-0.2j,
        bdg_mu=0.0,
        jastrow_v_nn=0.15,
        jastrow_v_nnn=0.05,
        gutzwiller_g=1.5,
    )
    result = optimize_gutzwiller(
        model,
        initial,
        n_up=2,
        n_down=2,
        n_iterations=1,
        sr_samples=50,
        thermalization_sweeps=10,
        sweeps_between_samples=1,
        final_samples=50,
        final_thermalization_sweeps=10,
        seed=2026,
    )
    print(result.parameters)
    print(result.final_sampling.measurement.to_dict())
