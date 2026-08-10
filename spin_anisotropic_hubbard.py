r"""Spin-anisotropic extended Hubbard Hamiltonian on a square lattice.

The convention implemented here is

  H_kin,NN = -t sum_i [c^dagger_i,up c_(i+x),up
                        + alpha c^dagger_i,up c_(i+y),up
                        + alpha c^dagger_i,down c_(i+x),down
                        + c^dagger_i,down c_(i+y),down + h.c.]
  H_kin,NNN = -t' sum_<<ij>>,s eta_ij (c^dagger_i,s c_j,s + h.c.)
  H_diag = U sum_i n_i,up n_i,down - V sum_<ij>,s n_i,s n_j,s
           - mu sum_i,s n_i,s .

Every hopping term also carries the PBC/APBC boundary phase ``eta_ij``.

Thus spin anisotropy means

  t_(up,x)=t,       t_(up,y)=alpha*t,
  t_(down,x)=alpha*t, t_(down,y)=t.

The diagonal next-nearest-neighbour hopping ``t'`` is taken spin independent,
because a diagonal bond has no unique x/y direction.

``eta_ij`` is the PBC/APBC boundary phase.  Positive ``U`` is repulsive and
positive ``V`` is attractive.  The code exposes the objects needed by VMC:
spin-resolved one-body matrices, diagonal interaction energy, and all Fock
configurations connected by one hopping event.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Iterator, Literal, Sequence

from square_lattice import SquareLattice


Spin = Literal["up", "down"]


STANDARD_SQUARE_LATTICE_SIZES = (8, 12, 16, 20)
"""Linear sizes used by the finite-size square-lattice workflow."""


@dataclass(frozen=True)
class ModelParameters:
    """Couplings of the direction- and spin-dependent extended Hubbard model."""

    t: float = 1.0
    alpha: float = 1.0
    t_prime: float = 0.0
    U: float = 0.0
    V: float = 0.0
    mu: float = 0.0

    def nearest_hopping(self, spin: Spin, direction: Literal["x", "y"]) -> float:
        """Return t_(spin,direction) under the crossed-anisotropy convention."""
        if spin not in ("up", "down"):
            raise ValueError("spin must be 'up' or 'down'")
        if direction not in ("x", "y"):
            raise ValueError("direction must be 'x' or 'y'")
        is_strong_direction = (spin == "up" and direction == "x") or (
            spin == "down" and direction == "y"
        )
        return self.t if is_strong_direction else self.alpha * self.t


@dataclass(frozen=True)
class FockConfiguration:
    """Occupation bit strings for the up and down spin sectors."""

    up: int
    down: int


@dataclass(frozen=True)
class HoppingTransition:
    """A nonzero off-diagonal Hamiltonian matrix element ``<new|H|old>``."""

    new_configuration: FockConfiguration
    matrix_element: float
    spin: Spin
    source: int
    target: int


class SpinAnisotropicHubbardHamiltonian:
    """Hamiltonian representation suitable for exact checks and later VMC."""

    def __init__(self, lattice: SquareLattice, parameters: ModelParameters) -> None:
        self.lattice = lattice
        self.parameters = parameters
        self.kinetic_up = self._build_kinetic(
            parameters.nearest_hopping("up", "x"),
            parameters.nearest_hopping("up", "y"),
            parameters.t_prime,
        )
        self.kinetic_down = self._build_kinetic(
            parameters.nearest_hopping("down", "x"),
            parameters.nearest_hopping("down", "y"),
            parameters.t_prime,
        )

    def _build_kinetic(
        self, t_x: float, t_y: float, t_prime: float
    ) -> list[list[float]]:
        """Return K in ``sum_ij K[i][j] c_i^dagger c_j``."""
        n = self.lattice.n_sites
        matrix = [[0.0] * n for _ in range(n)]
        directional_hopping = {"x": t_x, "y": t_y}
        for bond in self.lattice.positive_bonds():
            value = -directional_hopping[bond.direction] * bond.phase
            matrix[bond.source][bond.target] += value
            matrix[bond.target][bond.source] += value
        for bond in self.lattice.next_nearest_bonds():
            value = -t_prime * bond.phase
            matrix[bond.source][bond.target] += value
            matrix[bond.target][bond.source] += value
        return matrix

    def _validate_configuration(self, configuration: FockConfiguration) -> None:
        limit = 1 << self.lattice.n_sites
        if not (0 <= configuration.up < limit and 0 <= configuration.down < limit):
            raise ValueError("occupation bits lie outside the lattice")

    def interaction_energy(self, configuration: FockConfiguration) -> float:
        """Return only the diagonal ``U`` and ``V`` interaction energy."""
        return self.onsite_repulsion_energy(
            configuration
        ) + self.same_spin_attraction_energy(configuration)

    def onsite_repulsion_energy(self, configuration: FockConfiguration) -> float:
        """Return ``U * sum_i n_i_up n_i_down``."""
        self._validate_configuration(configuration)
        up, down = configuration.up, configuration.down
        return self.parameters.U * (up & down).bit_count()

    def same_spin_attraction_energy(
        self, configuration: FockConfiguration
    ) -> float:
        """Return ``-V * sum_<ij>,s n_i_s n_j_s``."""
        self._validate_configuration(configuration)
        up, down = configuration.up, configuration.down
        same_spin_nn_pairs = 0
        for bond in self.lattice.positive_bonds():
            mask_i = 1 << bond.source
            mask_j = 1 << bond.target
            same_spin_nn_pairs += bool(up & mask_i) and bool(up & mask_j)
            same_spin_nn_pairs += bool(down & mask_i) and bool(down & mask_j)
        return -self.parameters.V * same_spin_nn_pairs

    def chemical_potential_energy(self, configuration: FockConfiguration) -> float:
        """Return ``-mu * (N_up + N_down)`` for one configuration."""
        self._validate_configuration(configuration)
        particle_number = configuration.up.bit_count() + configuration.down.bit_count()
        return -self.parameters.mu * particle_number

    def diagonal_energy(self, configuration: FockConfiguration) -> float:
        """Return interactions plus the chemical-potential contribution."""
        return self.interaction_energy(configuration) + self.chemical_potential_energy(
            configuration
        )

    @staticmethod
    def _fermion_hop_sign(occupation: int, source: int, target: int) -> int:
        """Sign of ``c^dagger_target c_source`` in ascending-site ordering."""
        low, high = sorted((source, target))
        between_mask = ((1 << high) - 1) ^ ((1 << (low + 1)) - 1)
        return -1 if (occupation & between_mask).bit_count() % 2 else 1

    def connected_hops(
        self, configuration: FockConfiguration
    ) -> Iterator[HoppingTransition]:
        """Yield every Fock state connected to ``configuration`` by hopping."""
        self._validate_configuration(configuration)
        for spin, occupation, kinetic in (
            ("up", configuration.up, self.kinetic_up),
            ("down", configuration.down, self.kinetic_down),
        ):
            for source in range(self.lattice.n_sites):
                if not (occupation >> source) & 1:
                    continue
                for target in range(self.lattice.n_sites):
                    element = kinetic[target][source]
                    if element == 0.0 or (occupation >> target) & 1:
                        continue
                    new_occupation = occupation ^ (1 << source) ^ (1 << target)
                    new_configuration = FockConfiguration(
                        up=new_occupation if spin == "up" else configuration.up,
                        down=(
                            new_occupation if spin == "down" else configuration.down
                        ),
                    )
                    yield HoppingTransition(
                        new_configuration=new_configuration,
                        matrix_element=(
                            element
                            * self._fermion_hop_sign(occupation, source, target)
                        ),
                        spin=spin,
                        source=source,
                        target=target,
                    )

    def basis(self, n_up: int, n_down: int) -> list[FockConfiguration]:
        """Enumerate the fixed-(N_up,N_down) Fock basis for small exact checks."""
        n = self.lattice.n_sites
        if not (0 <= n_up <= n and 0 <= n_down <= n):
            raise ValueError("particle numbers must lie between 0 and n_sites")

        def occupations(n_particles: int) -> list[int]:
            return [sum(1 << site for site in sites)
                    for sites in combinations(range(n), n_particles)]

        ups = occupations(n_up)
        downs = occupations(n_down)
        return [FockConfiguration(up, down) for up in ups for down in downs]

    def dense_many_body_matrix(
        self, n_up: int, n_down: int, max_dimension: int = 4096
    ) -> tuple[list[FockConfiguration], list[list[float]]]:
        """Build a dense many-body matrix only for a deliberately small sector.

        A half-filled 4x4 sector has dimension C(16,8)^2 = 165,636,900 and must
        never be materialized in VMC.  ``max_dimension`` prevents that mistake.
        """
        dimension = comb(self.lattice.n_sites, n_up) * comb(
            self.lattice.n_sites, n_down
        )
        if dimension > max_dimension:
            raise ValueError(
                f"Hilbert-space dimension {dimension:,} exceeds the safe dense "
                f"limit {max_dimension:,}; use interaction_energy() and "
                "connected_hops() in VMC"
            )

        basis = self.basis(n_up, n_down)
        index = {configuration: i for i, configuration in enumerate(basis)}
        matrix = [[0.0] * dimension for _ in range(dimension)]
        for column, configuration in enumerate(basis):
            matrix[column][column] = self.diagonal_energy(configuration)
            for transition in self.connected_hops(configuration):
                row = index[transition.new_configuration]
                matrix[row][column] += transition.matrix_element
        return basis, matrix


def build_standard_size_hamiltonians(
    parameters: ModelParameters | None = None,
    sizes: Sequence[int] = STANDARD_SQUARE_LATTICE_SIZES,
    bc_x: str = "APBC",
    bc_y: str = "PBC",
) -> dict[int, SpinAnisotropicHubbardHamiltonian]:
    """Construct square-lattice Hamiltonians for a finite-size sequence.

    Only the polynomial-size lattice data and spin-resolved one-body hopping
    matrices are materialized. The exponentially large many-body Hamiltonian
    stays implicit and is accessed through ``connected_hops`` and
    ``diagonal_energy`` during VMC.
    """
    model_parameters = ModelParameters() if parameters is None else parameters
    result: dict[int, SpinAnisotropicHubbardHamiltonian] = {}
    for raw_size in sizes:
        if isinstance(raw_size, bool) or not isinstance(raw_size, int):
            raise TypeError("every lattice size must be an integer")
        if raw_size < 2:
            raise ValueError("every lattice size must be at least 2")
        if raw_size in result:
            raise ValueError(f"duplicate lattice size: {raw_size}")
        lattice = SquareLattice(raw_size, raw_size, bc_x=bc_x, bc_y=bc_y)
        result[raw_size] = SpinAnisotropicHubbardHamiltonian(
            lattice,
            model_parameters,
        )
    if not result:
        raise ValueError("at least one lattice size is required")
    return result


if __name__ == "__main__":
    lattice = SquareLattice(bc_x="APBC", bc_y="PBC")
    parameters = ModelParameters(
        t=1.0,
        alpha=0.8,
        t_prime=-0.2,
        U=4.0,
        V=1.0,
        mu=0.5,
    )
    hamiltonian = SpinAnisotropicHubbardHamiltonian(lattice, parameters)
    example = FockConfiguration(up=(1 << 0) | (1 << 1), down=1 << 0)

    print(lattice)
    print(parameters)
    print(f"example interaction energy: {hamiltonian.interaction_energy(example):.6g}")
    print(f"example diagonal energy: {hamiltonian.diagonal_energy(example):.6g}")
    print(f"number of connected hopping states: {len(list(hamiltonian.connected_hops(example)))}")
