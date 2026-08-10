r"""Number-conserving d- and p-wave pair structure factors for VMC samples.

For a channel operator ``A_a = sum_l w[a,l] P_l`` this module measures

    S_ab = <A_a^dagger A_b> / N_sites.

The anomalous average <A_a> vanishes in a fixed-particle-number sector, while
``S_ab / N_sites`` approaches the squared superconducting order parameter in
the presence of off-diagonal long-range order.  Bond-pair sums can be evaluated
exactly or with unbiased stochastic subsampling for large lattices.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from pfaffian_wavefunction import PfaffianJastrowWavefunction
from spin_anisotropic_hubbard import FockConfiguration
from square_lattice import SquareLattice


ComplexMatrix = NDArray[np.complex128]


@dataclass(frozen=True)
class PairTerm:
    """One oriented pair annihilator ``c_second c_first`` and its weights."""

    first: int
    second: int
    weights: tuple[complex, ...]


@dataclass(frozen=True)
class PairChannelBlock:
    """A set of pair operators with identical spin-number changes."""

    name: str
    labels: tuple[str, ...]
    terms: tuple[PairTerm, ...]

    def __post_init__(self) -> None:
        if not self.labels:
            raise ValueError("a pair-channel block requires at least one label")
        if not self.terms:
            raise ValueError("a pair-channel block requires at least one term")
        if any(len(term.weights) != len(self.labels) for term in self.terms):
            raise ValueError("pair-term weight dimensions do not match labels")


@dataclass(frozen=True)
class PairBlockEstimate:
    """Monte Carlo estimate of one channel structure-factor matrix."""

    name: str
    labels: tuple[str, ...]
    matrix: ComplexMatrix
    element_standard_error: NDArray[np.float64]
    eigenvalues: NDArray[np.float64]
    eigenvectors: ComplexMatrix
    leading_standard_error: float
    antihermitian_norm: float

    @property
    def leading_eigenvalue(self) -> float:
        return float(self.eigenvalues[-1])

    @property
    def leading_eigenvector(self) -> NDArray[np.complex128]:
        return self.eigenvectors[:, -1]


def _annihilate(bits: int, orbital: int) -> tuple[int, int] | None:
    if not (bits >> orbital) & 1:
        return None
    sign = -1 if (bits & ((1 << orbital) - 1)).bit_count() % 2 else 1
    return bits ^ (1 << orbital), sign


def _create(bits: int, orbital: int) -> tuple[int, int] | None:
    if (bits >> orbital) & 1:
        return None
    sign = -1 if (bits & ((1 << orbital) - 1)).bit_count() % 2 else 1
    return bits | (1 << orbital), sign


def _annihilate_pair(bits: int, term: PairTerm) -> tuple[int, int] | None:
    first = _annihilate(bits, term.first)
    if first is None:
        return None
    second = _annihilate(first[0], term.second)
    if second is None:
        return None
    return second[0], first[1] * second[1]


def _create_pair_adjoint(bits: int, term: PairTerm) -> tuple[int, int] | None:
    # (c_second c_first)^dagger = c_first^dagger c_second^dagger;
    # the rightmost creation operator acts first.
    second = _create(bits, term.second)
    if second is None:
        return None
    first = _create(second[0], term.first)
    if first is None:
        return None
    return first[0], second[1] * first[1]


def _combined_bits(configuration: FockConfiguration, n_sites: int) -> int:
    return configuration.up | (configuration.down << n_sites)


def _configuration_from_bits(bits: int, n_sites: int) -> FockConfiguration:
    mask = (1 << n_sites) - 1
    return FockConfiguration(up=bits & mask, down=(bits >> n_sites) & mask)


def build_pair_channel_blocks(lattice: SquareLattice) -> tuple[PairChannelBlock, ...]:
    """Return normalized d, p-up, and p-down bond-operator blocks.

    ``d`` uses ``(B_x^s-B_y^s)/sqrt(2)`` with a normalized singlet bond.
    The p blocks retain the px/py basis so their leading eigenvectors determine
    chiral or anisotropic combinations without assuming one in advance.
    """
    n = lattice.n_sites
    d_terms: list[PairTerm] = []
    p_up_terms: list[PairTerm] = []
    p_down_terms: list[PairTerm] = []
    for bond in lattice.positive_bonds():
        i, j = bond.source, bond.target
        boundary = complex(bond.phase)
        direction_index = 0 if bond.direction == "x" else 1

        p_weights = [0.0 + 0.0j, 0.0 + 0.0j]
        p_weights[direction_index] = boundary
        p_up_terms.append(PairTerm(i, j, tuple(p_weights)))
        p_down_terms.append(PairTerm(n + i, n + j, tuple(p_weights)))

        d_form = 1.0 if bond.direction == "x" else -1.0
        # 1/sqrt(2) for x-y and 1/sqrt(2) for the spin singlet.
        coefficient = 0.5 * boundary * d_form
        d_terms.append(PairTerm(i, n + j, (coefficient,)))
        d_terms.append(PairTerm(n + i, j, (-coefficient,)))

    return (
        PairChannelBlock("d", ("d",), tuple(d_terms)),
        PairChannelBlock("p_up", ("px_up", "py_up"), tuple(p_up_terms)),
        PairChannelBlock(
            "p_down",
            ("px_down", "py_down"),
            tuple(p_down_terms),
        ),
    )


class PairStructureFactorEvaluator:
    """Evaluate pair structure-factor local estimators on VMC configurations."""

    def __init__(
        self,
        wavefunction: PfaffianJastrowWavefunction,
        blocks: Sequence[PairChannelBlock] | None = None,
    ) -> None:
        self.wavefunction = wavefunction
        self.lattice = wavefunction.lattice
        self.n_sites = self.lattice.n_sites
        self.blocks = tuple(blocks or build_pair_channel_blocks(self.lattice))

    def _ratio(
        self,
        new_bits: int,
        old_log_abs: float,
        old_phase: complex,
    ) -> complex:
        new_configuration = _configuration_from_bits(new_bits, self.n_sites)
        new_log_abs, new_phase = self.wavefunction.log_amplitude(new_configuration)
        if not np.isfinite(new_log_abs):
            return 0.0 + 0.0j
        return complex(np.exp(new_log_abs - old_log_abs) * new_phase / old_phase)

    def local_block_matrix(
        self,
        configuration: FockConfiguration,
        block: PairChannelBlock,
        pair_draws: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> ComplexMatrix:
        """Return one unbiased local estimator of ``<A_a^dagger A_b>/N``.

        ``pair_draws=None`` performs the complete bond-pair sum.  A positive
        value randomly samples valid source/target bond pairs and is intended
        for large lattices.
        """
        if pair_draws is not None and pair_draws < 1:
            raise ValueError("pair_draws must be positive or None")
        if pair_draws is not None and rng is None:
            raise ValueError("stochastic pair draws require a random generator")
        old_log_abs, old_phase = self.wavefunction.log_amplitude(configuration)
        if not np.isfinite(old_log_abs):
            raise ValueError("pair structure factor is undefined at a node")
        bits = _combined_bits(configuration, self.n_sites)
        sources: list[tuple[PairTerm, int, int]] = []
        for term in block.terms:
            result = _annihilate_pair(bits, term)
            if result is not None:
                sources.append((term, result[0], result[1]))
        dimension = len(block.labels)
        total = np.zeros((dimension, dimension), dtype=np.complex128)
        if not sources:
            return total
        ratio_cache: dict[int, complex] = {}

        def contribution(
            source: tuple[PairTerm, int, int],
            target: PairTerm,
            created: tuple[int, int],
        ) -> ComplexMatrix:
            source_term, _, source_sign = source
            new_bits, target_sign = created
            if new_bits not in ratio_cache:
                ratio_cache[new_bits] = self._ratio(
                    new_bits,
                    old_log_abs,
                    old_phase,
                )
            # Applying A_a^dagger A_b to the sampled ket gives the coefficient
            # below.  The ket-oriented local estimator uses conjugate Psi ratio.
            scalar = source_sign * target_sign * np.conjugate(
                ratio_cache[new_bits]
            )
            target_weights = np.asarray(target.weights, dtype=np.complex128)
            source_weights = np.asarray(source_term.weights, dtype=np.complex128)
            return scalar * np.outer(np.conjugate(target_weights), source_weights)

        if pair_draws is None:
            for source in sources:
                for target in block.terms:
                    created = _create_pair_adjoint(source[1], target)
                    if created is not None:
                        total += contribution(source, target, created)
            return total / self.n_sites

        assert rng is not None
        for _ in range(pair_draws):
            source = sources[int(rng.integers(len(sources)))]
            valid_targets: list[tuple[PairTerm, tuple[int, int]]] = []
            for target in block.terms:
                created = _create_pair_adjoint(source[1], target)
                if created is not None:
                    valid_targets.append((target, created))
            if not valid_targets:
                continue
            target, created = valid_targets[int(rng.integers(len(valid_targets)))]
            total += (
                len(sources)
                * len(valid_targets)
                * contribution(source, target, created)
            )
        return total / (self.n_sites * pair_draws)

    def measure(
        self,
        configurations: Sequence[FockConfiguration],
        pair_draws: int | None = None,
        seed: int | None = None,
    ) -> dict[str, PairBlockEstimate]:
        if not configurations:
            raise ValueError("at least one configuration is required")
        rng = np.random.default_rng(seed)
        estimates: dict[str, PairBlockEstimate] = {}
        for block in self.blocks:
            samples = np.asarray(
                [
                    self.local_block_matrix(
                        configuration,
                        block,
                        pair_draws=pair_draws,
                        rng=rng,
                    )
                    for configuration in configurations
                ],
                dtype=np.complex128,
            )
            raw_mean = np.mean(samples, axis=0)
            antihermitian_norm = float(
                np.max(np.abs(raw_mean - raw_mean.conjugate().T))
            )
            matrix = 0.5 * (raw_mean + raw_mean.conjugate().T)
            centered = samples - raw_mean
            element_error = np.sqrt(
                np.mean(np.abs(centered) ** 2, axis=0) / len(samples)
            )
            eigenvalues, eigenvectors = np.linalg.eigh(matrix)
            leading = eigenvectors[:, -1]
            projected = np.real(
                np.einsum(
                    "i,sij,j->s",
                    np.conjugate(leading),
                    samples,
                    leading,
                )
            )
            projected_error = float(
                np.sqrt(np.mean((projected - np.mean(projected)) ** 2) / len(projected))
            )
            estimates[block.name] = PairBlockEstimate(
                name=block.name,
                labels=block.labels,
                matrix=matrix,
                element_standard_error=element_error,
                eigenvalues=eigenvalues,
                eigenvectors=eigenvectors,
                leading_standard_error=projected_error,
                antihermitian_norm=antihermitian_norm,
            )
        return estimates


def normalized_chirality(vector: Sequence[complex]) -> float:
    """Return ``2 Im(px* py)`` for a normalized px/py eigenvector."""
    values = np.asarray(vector, dtype=np.complex128)
    if values.shape != (2,):
        raise ValueError("chirality requires a two-component px/py vector")
    norm = float(np.vdot(values, values).real)
    if norm <= 0.0:
        return 0.0
    return float(2.0 * np.imag(np.conjugate(values[0]) * values[1]) / norm)


def order_parameter_from_structure_factor(
    structure_factor: float,
    n_sites: int,
) -> float:
    """Return the finite-size estimator ``sqrt(max(S/N, 0))``."""
    if n_sites < 1:
        raise ValueError("n_sites must be positive")
    return math.sqrt(max(float(structure_factor) / n_sites, 0.0))
