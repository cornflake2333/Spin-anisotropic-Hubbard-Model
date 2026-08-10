r"""Local-energy evaluation in a fixed-particle-number Fock sector.

For every configuration C on which Psi(C) is nonzero,

    E_loc(C) = (H Psi)(C) / Psi(C)
             = E_diag(C) + sum_C' H_(C,C') Psi(C') / Psi(C).

The off-diagonal sum uses the hopping connections from
``SpinAnisotropicHubbardHamiltonian.connected_hops``.  Exact sector traversal
is streamed, but a safety limit prevents accidentally traversing the enormous
half-filled 4x4 Hilbert space during a VMC run.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Iterable, Iterator

import numpy as np

from pfaffian_wavefunction import PfaffianJastrowWavefunction
from spin_anisotropic_hubbard import (
    FockConfiguration,
    SpinAnisotropicHubbardHamiltonian,
)


@dataclass(frozen=True)
class LocalEnergyBreakdown:
    """Resolved local-energy contributions at one non-nodal configuration."""

    configuration: FockConfiguration
    kinetic_up: complex
    kinetic_down: complex
    onsite_U: float
    same_spin_V: float
    chemical_potential: float

    @property
    def kinetic(self) -> complex:
        return self.kinetic_up + self.kinetic_down

    @property
    def diagonal(self) -> float:
        return self.onsite_U + self.same_spin_V + self.chemical_potential

    @property
    def total(self) -> complex:
        return self.kinetic + self.diagonal


@dataclass(frozen=True)
class SectorEnergyPoint:
    """One Fock-space point; ``energy=None`` means that Psi(C)=0."""

    configuration: FockConfiguration
    energy: LocalEnergyBreakdown | None

    @property
    def is_node(self) -> bool:
        return self.energy is None


class LocalEnergyEvaluator:
    """Evaluate local energies for the current Hamiltonian and wavefunction."""

    def __init__(
        self,
        hamiltonian: SpinAnisotropicHubbardHamiltonian,
        wavefunction: PfaffianJastrowWavefunction,
    ) -> None:
        if hamiltonian.lattice.n_sites != wavefunction.lattice.n_sites:
            raise ValueError("Hamiltonian and wavefunction lattice sizes differ")
        self.hamiltonian = hamiltonian
        self.wavefunction = wavefunction
        self.n_sites = hamiltonian.lattice.n_sites

    def _wavefunction_ratio(
        self,
        new_configuration: FockConfiguration,
        old_log_abs: float,
        old_phase: complex,
    ) -> complex:
        new_log_abs, new_phase = self.wavefunction.log_amplitude(new_configuration)
        if not np.isfinite(new_log_abs):
            return 0.0 + 0.0j
        return complex(
            np.exp(new_log_abs - old_log_abs) * new_phase / old_phase
        )

    def local_energy(self, configuration: FockConfiguration) -> LocalEnergyBreakdown:
        """Calculate ``E_loc(C)``; raise if C is a wavefunction node."""
        old_log_abs, old_phase = self.wavefunction.log_amplitude(configuration)
        if not np.isfinite(old_log_abs):
            raise ValueError("local energy is undefined at a wavefunction node")

        kinetic_up = 0.0 + 0.0j
        kinetic_down = 0.0 + 0.0j
        for transition in self.hamiltonian.connected_hops(configuration):
            contribution = transition.matrix_element * self._wavefunction_ratio(
                transition.new_configuration, old_log_abs, old_phase
            )
            if transition.spin == "up":
                kinetic_up += contribution
            else:
                kinetic_down += contribution

        return LocalEnergyBreakdown(
            configuration=configuration,
            kinetic_up=kinetic_up,
            kinetic_down=kinetic_down,
            onsite_U=self.hamiltonian.onsite_repulsion_energy(configuration),
            same_spin_V=self.hamiltonian.same_spin_attraction_energy(configuration),
            chemical_potential=self.hamiltonian.chemical_potential_energy(
                configuration
            ),
        )

    def fixed_sector_dimension(self, n_up: int, n_down: int) -> int:
        if not (0 <= n_up <= self.n_sites and 0 <= n_down <= self.n_sites):
            raise ValueError("particle numbers must lie between 0 and n_sites")
        return comb(self.n_sites, n_up) * comb(self.n_sites, n_down)

    def iter_fixed_sector_configurations(
        self, n_up: int, n_down: int
    ) -> Iterator[FockConfiguration]:
        """Stream configurations without storing the full sector in memory."""
        self.fixed_sector_dimension(n_up, n_down)  # validates the inputs

        def occupation_bits(n_particles: int) -> Iterator[int]:
            for sites in combinations(range(self.n_sites), n_particles):
                yield sum(1 << site for site in sites)

        down_occupations = tuple(occupation_bits(n_down))
        for up in occupation_bits(n_up):
            for down in down_occupations:
                yield FockConfiguration(up=up, down=down)

    def iter_fixed_sector_energies(
        self,
        n_up: int,
        n_down: int,
        max_configurations: int | None = 1_000_000,
    ) -> Iterator[SectorEnergyPoint]:
        """Yield the local energy (or a node marker) at every sector point.

        Set ``max_configurations=None`` only when an intentionally large exact
        traversal is acceptable.  VMC normally calls ``evaluate_configurations``
        on sampled points instead.
        """
        dimension = self.fixed_sector_dimension(n_up, n_down)
        if max_configurations is not None and dimension > max_configurations:
            raise ValueError(
                f"sector dimension {dimension:,} exceeds the traversal limit "
                f"{max_configurations:,}; use Metropolis samples or explicitly "
                "set max_configurations=None"
            )
        for configuration in self.iter_fixed_sector_configurations(n_up, n_down):
            log_abs, _ = self.wavefunction.log_amplitude(configuration)
            energy = None if not np.isfinite(log_abs) else self.local_energy(configuration)
            yield SectorEnergyPoint(configuration=configuration, energy=energy)

    def evaluate_configurations(
        self, configurations: Iterable[FockConfiguration]
    ) -> list[SectorEnergyPoint]:
        """Evaluate an arbitrary collection, such as recorded Metropolis samples."""
        points: list[SectorEnergyPoint] = []
        for configuration in configurations:
            log_abs, _ = self.wavefunction.log_amplitude(configuration)
            energy = None if not np.isfinite(log_abs) else self.local_energy(configuration)
            points.append(SectorEnergyPoint(configuration, energy))
        return points


if __name__ == "__main__":
    from pfaffian_wavefunction import (
        DensityJastrow,
        PairingMatrixBuilder,
        PairingParameters,
    )
    from spin_anisotropic_hubbard import ModelParameters
    from square_lattice import SquareLattice

    lattice = SquareLattice(bc_x="APBC", bc_y="PBC")
    hamiltonian = SpinAnisotropicHubbardHamiltonian(
        lattice,
        ModelParameters(
            t=1.0, alpha=0.8, t_prime=-0.2, U=4.0, V=1.0, mu=0.5
        ),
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
    wavefunction = PfaffianJastrowWavefunction(
        lattice,
        pairing.pair_kernel_from_bdg(hamiltonian),
        DensityJastrow.from_lattice(lattice, v_nn=0.15, v_nnn=0.05),
    )
    evaluator = LocalEnergyEvaluator(hamiltonian, wavefunction)
    configuration = FockConfiguration(
        up=sum(1 << site for site in (0, 2, 5, 7)),
        down=sum(1 << site for site in (1, 3, 4, 6)),
    )
    energy = evaluator.local_energy(configuration)
    print(f"kinetic up: {energy.kinetic_up}")
    print(f"kinetic down: {energy.kinetic_down}")
    print(f"onsite U: {energy.onsite_U}")
    print(f"same-spin V: {energy.same_spin_V}")
    print(f"chemical potential: {energy.chemical_potential}")
    print(f"total local energy: {energy.total}")
