r"""Stochastic reconfiguration (SR) with a conjugate-gradient solver.

For real coordinates theta_k and O_k = d log(Psi) / d theta_k,

    (S + lambda I) delta = -g,
    S_kl = Re[<O_k* O_l> - <O_k*> <O_l>],
    g_k = 2 Re[<O_k* E_loc> - <O_k*> <E_loc>].

Central finite differences of wavefunction ratios provide O_k for the full
nonlinear BdG-Pfaffian-Jastrow ansatz.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from gutzwiller_wavefunction import GutzwillerPfaffianWavefunction
from local_energy import LocalEnergyEvaluator
from metropolis_sampler import MetropolisSampler
from pfaffian_wavefunction import (
    DensityJastrow,
    PairingMatrixBuilder,
    PairingParameters,
    PfaffianJastrowWavefunction,
)
from spin_anisotropic_hubbard import SpinAnisotropicHubbardHamiltonian


RealVector = NDArray[np.float64]
RealMatrix = NDArray[np.float64]

SUPPORTED_PARAMETERS = (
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
)

DEFAULT_ACTIVE_PARAMETERS = (
    "delta_d_real",
    "delta_px_up_real",
    "delta_py_up_imag",
    "delta_px_down_real",
    "delta_py_down_imag",
    "bdg_mu",
    "jastrow_v_nn",
    "jastrow_v_nnn",
)

GUTZWILLER_ACTIVE_PARAMETERS = DEFAULT_ACTIVE_PARAMETERS + ("gutzwiller_g",)


@dataclass(frozen=True)
class VariationalParameters:
    """The p+d Pfaffian, Jastrow, and onsite Gutzwiller parameters."""

    delta_d: complex = 0.4
    delta_px_up: complex = 0.2
    delta_py_up: complex = 0.2j
    delta_px_down: complex = 0.2
    delta_py_down: complex = -0.2j
    bdg_mu: float = 0.0
    jastrow_v_nn: float = 0.0
    jastrow_v_nnn: float = 0.0
    gutzwiller_g: float = 0.0

    def component(self, name: str) -> float:
        if name not in SUPPORTED_PARAMETERS:
            raise ValueError(f"unsupported variational parameter: {name}")
        if name in ("bdg_mu", "jastrow_v_nn", "jastrow_v_nnn", "gutzwiller_g"):
            return float(getattr(self, name))
        field_name, part = name.rsplit("_", 1)
        value = complex(getattr(self, field_name))
        return float(value.real if part == "real" else value.imag)

    def vector(self, names: Sequence[str]) -> RealVector:
        return np.asarray([self.component(name) for name in names], dtype=float)

    def with_component(self, name: str, value: float) -> "VariationalParameters":
        self.component(name)
        if name in ("bdg_mu", "jastrow_v_nn", "jastrow_v_nnn", "gutzwiller_g"):
            return replace(self, **{name: float(value)})
        field_name, part = name.rsplit("_", 1)
        old = complex(getattr(self, field_name))
        new = complex(value, old.imag) if part == "real" else complex(old.real, value)
        return replace(self, **{field_name: new})

    def with_vector(
        self, names: Sequence[str], values: Sequence[float]
    ) -> "VariationalParameters":
        if len(names) != len(values):
            raise ValueError("parameter names and values have different lengths")
        result = self
        for name, value in zip(names, values):
            result = result.with_component(name, float(value))
        return result


class VariationalWavefunctionFactory:
    """Rebuild a wavefunction while keeping the physical Hamiltonian fixed."""

    def __init__(self, hamiltonian: SpinAnisotropicHubbardHamiltonian) -> None:
        self.hamiltonian = hamiltonian
        self.lattice = hamiltonian.lattice

    def build(
        self, parameters: VariationalParameters
    ) -> GutzwillerPfaffianWavefunction:
        pairing = PairingMatrixBuilder(
            self.lattice,
            PairingParameters(
                delta_d=parameters.delta_d,
                delta_px_up=parameters.delta_px_up,
                delta_py_up=parameters.delta_py_up,
                delta_px_down=parameters.delta_px_down,
                delta_py_down=parameters.delta_py_down,
                variational_mu=parameters.bdg_mu,
            ),
        )
        kernel = pairing.pair_kernel_from_bdg(self.hamiltonian)
        jastrow = DensityJastrow.from_lattice(
            self.lattice,
            v_nn=parameters.jastrow_v_nn,
            v_nnn=parameters.jastrow_v_nnn,
        )
        return GutzwillerPfaffianWavefunction(
            self.lattice,
            kernel,
            jastrow,
            gutzwiller_g=parameters.gutzwiller_g,
        )


@dataclass(frozen=True)
class ConjugateGradientResult:
    solution: RealVector
    iterations: int
    residual_norm: float
    converged: bool


def conjugate_gradient(
    matrix: RealMatrix,
    right_hand_side: RealVector,
    tolerance: float = 1.0e-8,
    max_iterations: int | None = None,
) -> ConjugateGradientResult:
    """Solve a symmetric positive-definite linear system without inversion."""
    matrix = np.asarray(matrix, dtype=float)
    b = np.asarray(right_hand_side, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("CG matrix must be square")
    if b.shape != (matrix.shape[0],):
        raise ValueError("CG right-hand side has incompatible shape")
    if tolerance <= 0.0:
        raise ValueError("CG tolerance must be positive")
    if max_iterations is None:
        max_iterations = max(1, 10 * len(b))

    solution = np.zeros_like(b)
    residual = b.copy()
    direction = residual.copy()
    residual_squared = float(residual @ residual)
    target = tolerance * max(1.0, float(np.linalg.norm(b)))
    if np.sqrt(residual_squared) <= target:
        return ConjugateGradientResult(solution, 0, np.sqrt(residual_squared), True)

    for iteration in range(1, max_iterations + 1):
        matrix_direction = matrix @ direction
        curvature = float(direction @ matrix_direction)
        if curvature <= 0.0 or not np.isfinite(curvature):
            return ConjugateGradientResult(
                solution, iteration - 1, float(np.sqrt(residual_squared)), False
            )
        alpha = residual_squared / curvature
        solution += alpha * direction
        residual -= alpha * matrix_direction
        new_residual_squared = float(residual @ residual)
        if np.sqrt(new_residual_squared) <= target:
            return ConjugateGradientResult(
                solution, iteration, float(np.sqrt(new_residual_squared)), True
            )
        beta = new_residual_squared / residual_squared
        direction = residual + beta * direction
        residual_squared = new_residual_squared
    return ConjugateGradientResult(
        solution, max_iterations, float(np.sqrt(residual_squared)), False
    )


@dataclass(frozen=True)
class SREstimate:
    mean_energy: float
    energy_standard_error: float
    energy_imaginary_part: float
    covariance: RealMatrix
    gradient: RealVector
    acceptance_rate: float
    n_samples: int


@dataclass(frozen=True)
class SRIteration:
    iteration: int
    parameters_before: VariationalParameters
    parameters_after: VariationalParameters
    estimate: SREstimate
    raw_update: RealVector
    applied_update: RealVector
    cg: ConjugateGradientResult


@dataclass(frozen=True)
class SROptimizationResult:
    parameters: VariationalParameters
    history: tuple[SRIteration, ...]


class SROptimizer:
    """Estimate SR from Metropolis samples and solve each update with CG."""

    def __init__(
        self,
        hamiltonian: SpinAnisotropicHubbardHamiltonian,
        n_up: int,
        n_down: int,
        active_parameters: Sequence[str] = DEFAULT_ACTIVE_PARAMETERS,
        learning_rate: float = 0.05,
        diagonal_shift: float = 1.0e-3,
        finite_difference_step: float = 1.0e-4,
        max_update_norm: float | None = 0.2,
        cg_tolerance: float = 1.0e-8,
        cg_max_iterations: int | None = None,
        seed: int | None = None,
    ) -> None:
        if not active_parameters:
            raise ValueError("at least one variational parameter must be active")
        if len(set(active_parameters)) != len(active_parameters):
            raise ValueError("active variational parameters must be unique")
        for name in active_parameters:
            if name not in SUPPORTED_PARAMETERS:
                raise ValueError(f"unsupported variational parameter: {name}")
        if learning_rate <= 0.0 or diagonal_shift <= 0.0:
            raise ValueError("learning_rate and diagonal_shift must be positive")
        if finite_difference_step <= 0.0:
            raise ValueError("finite_difference_step must be positive")
        if max_update_norm is not None and max_update_norm <= 0.0:
            raise ValueError("max_update_norm must be positive or None")
        self.hamiltonian = hamiltonian
        self.n_up = n_up
        self.n_down = n_down
        self.active_parameters = tuple(active_parameters)
        self.learning_rate = learning_rate
        self.diagonal_shift = diagonal_shift
        self.finite_difference_step = finite_difference_step
        self.max_update_norm = max_update_norm
        self.cg_tolerance = cg_tolerance
        self.cg_max_iterations = cg_max_iterations
        self.seed = seed
        self.factory = VariationalWavefunctionFactory(hamiltonian)

    @staticmethod
    def _ratio(
        numerator: PfaffianJastrowWavefunction,
        denominator_log_abs: float,
        denominator_phase: complex,
        configuration,
    ) -> complex:
        log_abs, phase = numerator.log_amplitude(configuration)
        if not np.isfinite(log_abs):
            return 0.0 + 0.0j
        return complex(
            np.exp(log_abs - denominator_log_abs) * phase / denominator_phase
        )

    def estimate(
        self,
        parameters: VariationalParameters,
        n_samples: int,
        thermalization_sweeps: int,
        sweeps_between_samples: int,
        iteration_seed: int | None = None,
    ) -> SREstimate:
        if n_samples < 2:
            raise ValueError("SR requires at least two samples")
        wavefunction = self.factory.build(parameters)
        sampler = MetropolisSampler(
            wavefunction, self.n_up, self.n_down, seed=iteration_seed
        )
        sampling = sampler.run(
            n_samples=n_samples,
            thermalization_sweeps=thermalization_sweeps,
            sweeps_between_samples=sweeps_between_samples,
        )
        evaluator = LocalEnergyEvaluator(self.hamiltonian, wavefunction)
        points = evaluator.evaluate_configurations(sampling.samples)
        local_energies = np.asarray(
            [point.energy.total for point in points if point.energy is not None],
            dtype=np.complex128,
        )
        if len(local_energies) != n_samples:
            raise RuntimeError("a Metropolis sample unexpectedly lies on a node")

        base_logs_phases = [
            wavefunction.log_amplitude(configuration)
            for configuration in sampling.samples
        ]
        derivative_columns: list[NDArray[np.complex128]] = []
        for name in self.active_parameters:
            value = parameters.component(name)
            step = self.finite_difference_step * max(1.0, abs(value))
            plus_wavefunction = self.factory.build(
                parameters.with_component(name, value + step)
            )
            minus_wavefunction = self.factory.build(
                parameters.with_component(name, value - step)
            )
            derivative = np.empty(n_samples, dtype=np.complex128)
            for index, configuration in enumerate(sampling.samples):
                base_log, base_phase = base_logs_phases[index]
                plus_ratio = self._ratio(
                    plus_wavefunction, base_log, base_phase, configuration
                )
                minus_ratio = self._ratio(
                    minus_wavefunction, base_log, base_phase, configuration
                )
                derivative[index] = (plus_ratio - minus_ratio) / (2.0 * step)
            derivative_columns.append(derivative)

        logarithmic_derivatives = np.column_stack(derivative_columns)
        centered_derivatives = logarithmic_derivatives - np.mean(
            logarithmic_derivatives, axis=0
        )
        centered_energy = local_energies - np.mean(local_energies)
        covariance = np.real(
            centered_derivatives.conjugate().T @ centered_derivatives / n_samples
        )
        covariance = 0.5 * (covariance + covariance.T)
        gradient = 2.0 * np.real(
            np.mean(
                centered_derivatives.conjugate() * centered_energy[:, None],
                axis=0,
            )
        )
        energy_variance = float(np.mean(np.abs(centered_energy) ** 2))
        return SREstimate(
            mean_energy=float(np.mean(local_energies).real),
            energy_standard_error=float(np.sqrt(energy_variance / n_samples)),
            energy_imaginary_part=float(np.mean(local_energies).imag),
            covariance=np.asarray(covariance, dtype=float),
            gradient=np.asarray(gradient, dtype=float),
            acceptance_rate=sampling.acceptance_rate,
            n_samples=n_samples,
        )

    def iteration(
        self,
        parameters: VariationalParameters,
        iteration: int,
        n_samples: int,
        thermalization_sweeps: int,
        sweeps_between_samples: int,
    ) -> SRIteration:
        iteration_seed = None if self.seed is None else self.seed + iteration
        estimate = self.estimate(
            parameters,
            n_samples,
            thermalization_sweeps,
            sweeps_between_samples,
            iteration_seed,
        )
        regularized_metric = estimate.covariance + self.diagonal_shift * np.eye(
            len(self.active_parameters)
        )
        cg = conjugate_gradient(
            regularized_metric,
            -estimate.gradient,
            tolerance=self.cg_tolerance,
            max_iterations=self.cg_max_iterations,
        )
        raw_update = self.learning_rate * cg.solution
        applied_update = raw_update.copy()
        norm = float(np.linalg.norm(applied_update))
        if self.max_update_norm is not None and norm > self.max_update_norm:
            applied_update *= self.max_update_norm / norm
        old_vector = parameters.vector(self.active_parameters)
        new_vector = old_vector + applied_update
        # The repulsive-Hubbard Gutzwiller correlator is physical for g >= 0.
        # Negative trial values remain allowed inside central differences.
        if "gutzwiller_g" in self.active_parameters:
            index = self.active_parameters.index("gutzwiller_g")
            new_vector[index] = max(0.0, new_vector[index])
            applied_update[index] = new_vector[index] - old_vector[index]
        updated = parameters.with_vector(self.active_parameters, new_vector)
        return SRIteration(
            iteration=iteration,
            parameters_before=parameters,
            parameters_after=updated,
            estimate=estimate,
            raw_update=raw_update,
            applied_update=applied_update,
            cg=cg,
        )

    def optimize(
        self,
        initial_parameters: VariationalParameters,
        n_iterations: int,
        n_samples: int = 1000,
        thermalization_sweeps: int = 200,
        sweeps_between_samples: int = 2,
    ) -> SROptimizationResult:
        if n_iterations < 1:
            raise ValueError("n_iterations must be positive")
        parameters = initial_parameters
        history: list[SRIteration] = []
        for iteration_index in range(n_iterations):
            record = self.iteration(
                parameters,
                iteration_index,
                n_samples,
                thermalization_sweeps,
                sweeps_between_samples,
            )
            history.append(record)
            parameters = record.parameters_after
        return SROptimizationResult(parameters, tuple(history))


if __name__ == "__main__":
    from spin_anisotropic_hubbard import ModelParameters
    from square_lattice import SquareLattice

    lattice = SquareLattice(bc_x="APBC", bc_y="PBC")
    hamiltonian = SpinAnisotropicHubbardHamiltonian(
        lattice,
        ModelParameters(t=1.0, alpha=0.8, t_prime=-0.2, U=4.0, V=1.0),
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
    )
    optimizer = SROptimizer(
        hamiltonian,
        n_up=2,
        n_down=2,
        learning_rate=0.03,
        diagonal_shift=1.0e-2,
        seed=2026,
    )
    result = optimizer.optimize(
        initial,
        n_iterations=2,
        n_samples=200,
        thermalization_sweeps=50,
        sweeps_between_samples=1,
    )
    for record in result.history:
        print(
            f"iteration {record.iteration}: "
            f"E={record.estimate.mean_energy:.8f} "
            f"+/- {record.estimate.energy_standard_error:.3g}, "
            f"acceptance={record.estimate.acceptance_rate:.3f}, "
            f"CG iterations={record.cg.iterations}, "
            f"CG residual={record.cg.residual_norm:.3e}"
        )
    print(result.parameters)

