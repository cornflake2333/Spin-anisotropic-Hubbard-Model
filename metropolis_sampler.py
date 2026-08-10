r"""Metropolis sampling of the Pfaffian-Jastrow probability distribution.

The Markov chain samples fixed particle-number configurations according to

    pi(C) = |Psi_Pfaffian+Jastrow(C)|^2 / normalization.

A proposal relocates one electron to an empty site in the same spin sector.
Since the number of occupied and empty sites is fixed, forward and reverse
proposal probabilities are equal and no Hastings correction is required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pfaffian_wavefunction import PfaffianJastrowWavefunction
from spin_anisotropic_hubbard import FockConfiguration


@dataclass(frozen=True)
class SamplingResult:
    """Recorded configurations and elementary sampling diagnostics."""

    samples: tuple[FockConfiguration, ...]
    accepted_moves: int
    proposed_moves: int
    mean_density_up: NDArray[np.float64]
    mean_density_down: NDArray[np.float64]
    mean_double_occupancy: float

    @property
    def acceptance_rate(self) -> float:
        if self.proposed_moves == 0:
            return 0.0
        return self.accepted_moves / self.proposed_moves

    @property
    def mean_filling(self) -> float:
        """Mean total density ``<N_up+N_down>/N_sites``."""
        return float(np.mean(self.mean_density_up + self.mean_density_down))


class MetropolisSampler:
    """Fixed-(N_up,N_down) Metropolis sampler for a Pfaffian wavefunction."""

    def __init__(
        self,
        wavefunction: PfaffianJastrowWavefunction,
        n_up: int,
        n_down: int,
        seed: int | None = None,
        initial_configuration: FockConfiguration | None = None,
        max_initialization_attempts: int = 10_000,
    ) -> None:
        self.wavefunction = wavefunction
        self.n_sites = wavefunction.lattice.n_sites
        if not (0 <= n_up <= self.n_sites and 0 <= n_down <= self.n_sites):
            raise ValueError("particle numbers must lie between 0 and n_sites")
        if max_initialization_attempts < 1:
            raise ValueError("max_initialization_attempts must be positive")
        self.n_up = n_up
        self.n_down = n_down
        self.rng = np.random.default_rng(seed)
        self.configuration, self.log_probability = self._initialize(
            initial_configuration, max_initialization_attempts
        )
        self.accepted_moves = 0
        self.proposed_moves = 0

    def _random_occupation(self, particle_number: int) -> int:
        sites = self.rng.choice(self.n_sites, size=particle_number, replace=False)
        return sum(1 << int(site) for site in sites)

    def _check_particle_numbers(self, configuration: FockConfiguration) -> None:
        if configuration.up.bit_count() != self.n_up:
            raise ValueError("initial configuration has the wrong N_up")
        if configuration.down.bit_count() != self.n_down:
            raise ValueError("initial configuration has the wrong N_down")

    def _initialize(
        self,
        initial: FockConfiguration | None,
        max_attempts: int,
    ) -> tuple[FockConfiguration, float]:
        if initial is not None:
            self._check_particle_numbers(initial)
            log_probability = self.wavefunction.log_probability(initial)
            if not np.isfinite(log_probability):
                raise ValueError("initial configuration is a wavefunction node")
            return initial, log_probability

        for _ in range(max_attempts):
            candidate = FockConfiguration(
                up=self._random_occupation(self.n_up),
                down=self._random_occupation(self.n_down),
            )
            log_probability = self.wavefunction.log_probability(candidate)
            if np.isfinite(log_probability):
                return candidate, log_probability
        raise RuntimeError(
            "could not find a nonzero initial configuration; check particle "
            "parity and pairing parameters"
        )

    def _movable_spins(self) -> list[str]:
        spins: list[str] = []
        if 0 < self.n_up < self.n_sites:
            spins.append("up")
        if 0 < self.n_down < self.n_sites:
            spins.append("down")
        return spins

    def propose(self) -> FockConfiguration | None:
        """Propose a symmetric, particle-number-conserving global move."""
        movable_spins = self._movable_spins()
        if not movable_spins:
            return None
        spin = movable_spins[int(self.rng.integers(len(movable_spins)))]
        occupation = self.configuration.up if spin == "up" else self.configuration.down
        occupied = [site for site in range(self.n_sites) if (occupation >> site) & 1]
        empty = [site for site in range(self.n_sites) if not (occupation >> site) & 1]
        source = occupied[int(self.rng.integers(len(occupied)))]
        target = empty[int(self.rng.integers(len(empty)))]
        moved = occupation ^ (1 << source) ^ (1 << target)
        if spin == "up":
            return FockConfiguration(up=moved, down=self.configuration.down)
        return FockConfiguration(up=self.configuration.up, down=moved)

    def step(self) -> bool:
        """Attempt one move and return whether it was accepted."""
        candidate = self.propose()
        if candidate is None:
            return False
        self.proposed_moves += 1
        candidate_log_probability = self.wavefunction.log_probability(candidate)
        log_acceptance = candidate_log_probability - self.log_probability

        # log(u) comparison remains stable even for extremely different weights.
        accepted = log_acceptance >= 0.0 or (
            np.log(self.rng.random()) < log_acceptance
        )
        if accepted:
            self.configuration = candidate
            self.log_probability = candidate_log_probability
            self.accepted_moves += 1
        return accepted

    def sweep(self, attempts_per_sweep: int | None = None) -> int:
        """Perform one sweep and return the number of accepted moves."""
        if attempts_per_sweep is None:
            attempts_per_sweep = max(1, self.n_up + self.n_down)
        if attempts_per_sweep < 1:
            raise ValueError("attempts_per_sweep must be positive")
        return sum(self.step() for _ in range(attempts_per_sweep))

    def run(
        self,
        n_samples: int,
        thermalization_sweeps: int = 500,
        sweeps_between_samples: int = 5,
        attempts_per_sweep: int | None = None,
    ) -> SamplingResult:
        """Thermalize the chain, record samples, and calculate diagnostics."""
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        if thermalization_sweeps < 0:
            raise ValueError("thermalization_sweeps cannot be negative")
        if sweeps_between_samples < 1:
            raise ValueError("sweeps_between_samples must be positive")

        # Report acceptance statistics for this run, including thermalization.
        accepted_before = self.accepted_moves
        proposed_before = self.proposed_moves
        for _ in range(thermalization_sweeps):
            self.sweep(attempts_per_sweep)

        samples: list[FockConfiguration] = []
        for _ in range(n_samples):
            for _ in range(sweeps_between_samples):
                self.sweep(attempts_per_sweep)
            samples.append(self.configuration)

        accepted = self.accepted_moves - accepted_before
        proposed = self.proposed_moves - proposed_before
        mean_up, mean_down, mean_double = self._measure(samples)
        return SamplingResult(
            samples=tuple(samples),
            accepted_moves=accepted,
            proposed_moves=proposed,
            mean_density_up=mean_up,
            mean_density_down=mean_down,
            mean_double_occupancy=mean_double,
        )

    def _measure(
        self, samples: list[FockConfiguration]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        density_up = np.zeros(self.n_sites, dtype=float)
        density_down = np.zeros(self.n_sites, dtype=float)
        double_occupancy = 0.0
        for configuration in samples:
            for site in range(self.n_sites):
                up = (configuration.up >> site) & 1
                down = (configuration.down >> site) & 1
                density_up[site] += up
                density_down[site] += down
                double_occupancy += up * down
        count = len(samples)
        density_up /= count
        density_down /= count
        # Report double occupancy per site, averaged over samples.
        double_occupancy /= count * self.n_sites
        return density_up, density_down, double_occupancy


class GrandCanonicalMetropolisSampler(MetropolisSampler):
    """Even-parity sampler in which ``mu`` can control the mean filling.

    Relocations mix a fixed-number sector. Pair toggles add or remove two spin
    orbitals, respecting the even parity of a pure Pfaffian state. Orbitals are
    selected before occupancy checks, so every proposal has the same reverse
    probability and needs no Hastings correction.
    """

    def __init__(
        self,
        wavefunction: PfaffianJastrowWavefunction,
        seed: int | None = None,
        initial_configuration: FockConfiguration | None = None,
        pair_update_probability: float = 0.5,
    ) -> None:
        if not 0.0 < pair_update_probability <= 1.0:
            raise ValueError("pair_update_probability must lie in (0, 1]")
        self.wavefunction = wavefunction
        self.n_sites = wavefunction.lattice.n_sites
        self.n_up = 0  # Particle numbers are variable in this subclass.
        self.n_down = 0
        self.rng = np.random.default_rng(seed)
        self.pair_update_probability = pair_update_probability
        self.configuration = initial_configuration or FockConfiguration(up=0, down=0)
        limit = 1 << self.n_sites
        if not (
            0 <= self.configuration.up < limit
            and 0 <= self.configuration.down < limit
        ):
            raise ValueError("initial configuration lies outside the lattice")
        total = self.configuration.up.bit_count() + self.configuration.down.bit_count()
        if total % 2:
            raise ValueError("a pure Pfaffian requires even total particle parity")
        self.log_probability = wavefunction.log_probability(self.configuration)
        if not np.isfinite(self.log_probability):
            raise ValueError("initial configuration is a wavefunction node")
        self.accepted_moves = 0
        self.proposed_moves = 0

    def _pair_toggle_proposal(self) -> FockConfiguration | None:
        n_orbitals = 2 * self.n_sites
        first, second = (
            int(value) for value in self.rng.choice(n_orbitals, size=2, replace=False)
        )

        def occupied(orbital: int) -> bool:
            if orbital < self.n_sites:
                return bool((self.configuration.up >> orbital) & 1)
            return bool((self.configuration.down >> (orbital - self.n_sites)) & 1)

        if occupied(first) != occupied(second):
            return None

        up, down = self.configuration.up, self.configuration.down
        for orbital in (first, second):
            if orbital < self.n_sites:
                up ^= 1 << orbital
            else:
                down ^= 1 << (orbital - self.n_sites)
        return FockConfiguration(up=up, down=down)

    def _relocation_proposal(self) -> FockConfiguration | None:
        spin = "up" if self.rng.random() < 0.5 else "down"
        source, target = (
            int(value)
            for value in self.rng.choice(self.n_sites, size=2, replace=False)
        )
        occupation = self.configuration.up if spin == "up" else self.configuration.down
        if not ((occupation >> source) & 1) or ((occupation >> target) & 1):
            return None
        moved = occupation ^ (1 << source) ^ (1 << target)
        if spin == "up":
            return FockConfiguration(up=moved, down=self.configuration.down)
        return FockConfiguration(up=self.configuration.up, down=moved)

    def propose(self) -> FockConfiguration | None:
        if self.rng.random() < self.pair_update_probability:
            return self._pair_toggle_proposal()
        return self._relocation_proposal()

    def sweep(self, attempts_per_sweep: int | None = None) -> int:
        """Use one attempted update per lattice site by default."""
        if attempts_per_sweep is None:
            attempts_per_sweep = self.n_sites
        if attempts_per_sweep < 1:
            raise ValueError("attempts_per_sweep must be positive")
        return sum(self.step() for _ in range(attempts_per_sweep))


if __name__ == "__main__":
    from pfaffian_wavefunction import (
        DensityJastrow,
        PairingMatrixBuilder,
        PairingParameters,
    )
    from spin_anisotropic_hubbard import (
        ModelParameters,
        SpinAnisotropicHubbardHamiltonian,
    )
    from square_lattice import SquareLattice

    lattice = SquareLattice(bc_x="APBC", bc_y="PBC")
    hamiltonian = SpinAnisotropicHubbardHamiltonian(
        lattice,
        ModelParameters(t=1.0, alpha=0.8, t_prime=-0.2, U=4.0, V=1.0, mu=0.5),
    )
    pairing = PairingMatrixBuilder(
        lattice,
        PairingParameters(
            delta_d=0.4,
            delta_px_up=0.2,
            delta_py_up=0.2j,
            delta_px_down=0.2,
            delta_py_down=-0.2j,
        ),
    )
    pair_kernel = pairing.pair_kernel_from_bdg(hamiltonian)
    jastrow = DensityJastrow.from_lattice(lattice, v_nn=0.15, v_nnn=0.05)
    wavefunction = PfaffianJastrowWavefunction(lattice, pair_kernel, jastrow)
    sampler = MetropolisSampler(wavefunction, n_up=4, n_down=4, seed=2026)
    result = sampler.run(
        n_samples=1_000,
        thermalization_sweeps=200,
        sweeps_between_samples=2,
    )

    print(f"samples: {len(result.samples)}")
    print(f"acceptance rate: {result.acceptance_rate:.3f}")
    print(f"sum <n_up>: {result.mean_density_up.sum():.6f}")
    print(f"sum <n_down>: {result.mean_density_down.sum():.6f}")
    print(f"mean double occupancy per site: {result.mean_double_occupancy:.6f}")
    print(f"mean filling: {result.mean_filling:.6f}")
