r"""Equal-time p-wave pair correlations in a fixed-particle-number VMC state.

For spin ``sigma`` and directions ``a,b in {x,y}``,

    C_ab^sigma(R) = (1/N) sum_i
        <P_a,sigma^dagger(i+R) P_b,sigma(i)>,

where ``P_a,sigma(i)=eta c_(i+a,sigma)c_(i,sigma)`` and ``eta`` is the
PBC/APBC boundary phase of the oriented bond.  The leading eigenvectors of
``sum_R C^sigma(R)`` determine the px/py combination used for the scalar
radial correlation reported by the executable workflow.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from pair_structure_factor import (
    PairTerm,
    _annihilate_pair,
    _combined_bits,
    _configuration_from_bits,
    _create_pair_adjoint,
    normalized_chirality,
)
from pfaffian_wavefunction import PfaffianJastrowWavefunction
from spin_anisotropic_hubbard import FockConfiguration


ComplexMatrix = NDArray[np.complex128]


@dataclass(frozen=True)
class RadialPairCorrelation:
    distance_squared: int
    distance: float
    displacement_count: int
    mean: complex
    standard_error: float
    mean_up: complex
    mean_down: complex


@dataclass(frozen=True)
class PWaveCorrelationResult:
    displacements: tuple[tuple[int, int], ...]
    mean_matrices_up: NDArray[np.complex128]
    mean_matrices_down: NDArray[np.complex128]
    structure_matrix_up: ComplexMatrix
    structure_matrix_down: ComplexMatrix
    leading_eigenvalue_up: float
    leading_eigenvalue_down: float
    leading_vector_up: NDArray[np.complex128]
    leading_vector_down: NDArray[np.complex128]
    chirality_up: float
    chirality_down: float
    radial: tuple[RadialPairCorrelation, ...]


class PWavePairCorrelationEvaluator:
    """Measure p-wave correlation matrices for every periodic displacement."""

    def __init__(self, wavefunction: PfaffianJastrowWavefunction) -> None:
        self.wavefunction = wavefunction
        self.lattice = wavefunction.lattice
        self.n_sites = self.lattice.n_sites
        self.displacements = tuple(
            (dx, dy)
            for dy in range(self.lattice.ly)
            for dx in range(self.lattice.lx)
        )

    def _orbital(self, site: int, spin: str) -> int:
        if spin == "up":
            return site
        if spin == "down":
            return self.n_sites + site
        raise ValueError("spin must be up or down")

    def _local_term(self, site: int, direction: int, spin: str) -> PairTerm:
        dx, dy = ((1, 0), (0, 1))[direction]
        target, phase, _ = self.lattice.displaced_site(site, dx, dy)
        return PairTerm(
            self._orbital(site, spin),
            self._orbital(target, spin),
            (complex(phase),),
        )

    def _ratio(
        self,
        new_bits: int,
        old_log_abs: float,
        old_phase: complex,
    ) -> complex:
        new = _configuration_from_bits(new_bits, self.n_sites)
        new_log_abs, new_phase = self.wavefunction.log_amplitude(new)
        if not np.isfinite(new_log_abs):
            return 0.0 + 0.0j
        return complex(np.exp(new_log_abs - old_log_abs) * new_phase / old_phase)

    def local_displacement_matrix(
        self,
        configuration: FockConfiguration,
        spin: str,
        displacement: tuple[int, int],
        origins: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> ComplexMatrix:
        """Return an unbiased local estimator of ``C_ab^spin(R)``."""
        if origins is not None and origins < 1:
            raise ValueError("origins must be positive or None")
        if origins is not None and origins < self.n_sites and rng is None:
            raise ValueError("random origin sampling requires a random generator")
        old_log_abs, old_phase = self.wavefunction.log_amplitude(configuration)
        if not np.isfinite(old_log_abs):
            raise ValueError("pair correlation is undefined at a node")
        if origins is None or origins >= self.n_sites:
            selected_origins = np.arange(self.n_sites, dtype=np.int64)
        else:
            assert rng is not None
            selected_origins = rng.choice(
                self.n_sites,
                size=origins,
                replace=False,
            )
        dx, dy = displacement
        bits = _combined_bits(configuration, self.n_sites)
        matrix = np.zeros((2, 2), dtype=np.complex128)
        ratio_cache: dict[int, complex] = {}
        for raw_origin in selected_origins:
            origin = int(raw_origin)
            target_origin, _, _ = self.lattice.displaced_site(origin, dx, dy)
            source_terms = (
                self._local_term(origin, 0, spin),
                self._local_term(origin, 1, spin),
            )
            target_terms = (
                self._local_term(target_origin, 0, spin),
                self._local_term(target_origin, 1, spin),
            )
            for source_direction, source_term in enumerate(source_terms):
                annihilated = _annihilate_pair(bits, source_term)
                if annihilated is None:
                    continue
                for target_direction, target_term in enumerate(target_terms):
                    created = _create_pair_adjoint(annihilated[0], target_term)
                    if created is None:
                        continue
                    new_bits, creation_sign = created
                    if new_bits not in ratio_cache:
                        ratio_cache[new_bits] = self._ratio(
                            new_bits,
                            old_log_abs,
                            old_phase,
                        )
                    coefficient = (
                        annihilated[1]
                        * creation_sign
                        * np.conjugate(target_term.weights[0])
                        * source_term.weights[0]
                    )
                    matrix[target_direction, source_direction] += (
                        coefficient * np.conjugate(ratio_cache[new_bits])
                    )
        return matrix / len(selected_origins)

    def measure(
        self,
        configurations: Sequence[FockConfiguration],
        origins_per_sample: int | None = 8,
        seed: int | None = None,
    ) -> PWaveCorrelationResult:
        if not configurations:
            raise ValueError("at least one configuration is required")
        rng = np.random.default_rng(seed)
        n_samples = len(configurations)
        n_displacements = len(self.displacements)
        samples = np.zeros(
            (n_samples, 2, n_displacements, 2, 2),
            dtype=np.complex128,
        )
        for sample_index, configuration in enumerate(configurations):
            for spin_index, spin in enumerate(("up", "down")):
                for displacement_index, displacement in enumerate(self.displacements):
                    samples[sample_index, spin_index, displacement_index] = (
                        self.local_displacement_matrix(
                            configuration,
                            spin,
                            displacement,
                            origins=origins_per_sample,
                            rng=rng,
                        )
                    )

        means = np.mean(samples, axis=0)
        structure_matrices: list[ComplexMatrix] = []
        eigenvalues: list[NDArray[np.float64]] = []
        eigenvectors: list[ComplexMatrix] = []
        for spin_index in range(2):
            raw_structure = np.sum(means[spin_index], axis=0)
            structure = 0.5 * (
                raw_structure + raw_structure.conjugate().T
            )
            values, vectors = np.linalg.eigh(structure)
            structure_matrices.append(structure)
            eigenvalues.append(values)
            eigenvectors.append(vectors)

        leading_vectors = (
            eigenvectors[0][:, -1],
            eigenvectors[1][:, -1],
        )
        projected = np.zeros(
            (n_samples, 2, n_displacements),
            dtype=np.complex128,
        )
        for spin_index, vector in enumerate(leading_vectors):
            projected[:, spin_index, :] = np.einsum(
                "i,srij,j->sr",
                np.conjugate(vector),
                samples[:, spin_index],
                vector,
            )

        displacement_lookup = {
            displacement: index
            for index, displacement in enumerate(self.displacements)
        }
        symmetrized = projected.copy()
        for index, (dx, dy) in enumerate(self.displacements):
            reverse = ((-dx) % self.lattice.lx, (-dy) % self.lattice.ly)
            reverse_index = displacement_lookup[reverse]
            symmetrized[:, :, index] = 0.5 * (
                projected[:, :, index]
                + np.conjugate(projected[:, :, reverse_index])
            )

        radial_groups: dict[int, list[int]] = {}
        for index, (dx, dy) in enumerate(self.displacements):
            minimum_dx = min(dx, self.lattice.lx - dx)
            minimum_dy = min(dy, self.lattice.ly - dy)
            distance_squared = minimum_dx**2 + minimum_dy**2
            radial_groups.setdefault(distance_squared, []).append(index)

        radial_results: list[RadialPairCorrelation] = []
        for distance_squared in sorted(radial_groups):
            indices = radial_groups[distance_squared]
            spin_radial = np.mean(symmetrized[:, :, indices], axis=2)
            combined = np.mean(spin_radial, axis=1)
            mean = complex(np.mean(combined))
            standard_error = float(
                np.sqrt(
                    np.mean(np.abs(combined - mean) ** 2) / len(combined)
                )
            )
            radial_results.append(
                RadialPairCorrelation(
                    distance_squared=distance_squared,
                    distance=math.sqrt(distance_squared),
                    displacement_count=len(indices),
                    mean=mean,
                    standard_error=standard_error,
                    mean_up=complex(np.mean(spin_radial[:, 0])),
                    mean_down=complex(np.mean(spin_radial[:, 1])),
                )
            )

        return PWaveCorrelationResult(
            displacements=self.displacements,
            mean_matrices_up=means[0],
            mean_matrices_down=means[1],
            structure_matrix_up=structure_matrices[0],
            structure_matrix_down=structure_matrices[1],
            leading_eigenvalue_up=float(eigenvalues[0][-1]),
            leading_eigenvalue_down=float(eigenvalues[1][-1]),
            leading_vector_up=leading_vectors[0],
            leading_vector_down=leading_vectors[1],
            chirality_up=normalized_chirality(leading_vectors[0]),
            chirality_down=normalized_chirality(leading_vectors[1]),
            radial=tuple(radial_results),
        )
