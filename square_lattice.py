"""4x4 square lattice for a variational Monte Carlo Hubbard calculation.

The lattice stores one oriented nearest-neighbour bond in the positive x and
positive y direction for every site.  ``phase`` is the boundary twist carried
by that bond: it is +1 for a periodic boundary and -1 for an antiperiodic
boundary when the bond crosses the corresponding boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal


BoundaryCondition = Literal["PBC", "APBC"]


@dataclass(frozen=True)
class Bond:
    """An oriented nearest-neighbour bond ``source -> target``."""

    source: int
    target: int
    direction: str
    phase: int
    crosses_boundary: bool


class SquareLattice:
    """A rectangular square lattice with selectable boundary conditions.

    Sites use the row-major convention ``site = x + Lx * y``.  By default the
    requested 4x4 lattice is constructed.  ``bc_x`` and ``bc_y`` can be chosen
    independently, which also permits the common mixed PBC/APBC setup.
    """

    _VALID_BC = {"PBC", "APBC"}

    def __init__(
        self,
        lx: int = 4,
        ly: int = 4,
        bc_x: BoundaryCondition = "PBC",
        bc_y: BoundaryCondition | None = None,
    ) -> None:
        if lx < 2 or ly < 2:
            raise ValueError("lx and ly must both be at least 2")

        bc_x = bc_x.upper()
        bc_y = bc_x if bc_y is None else bc_y.upper()
        if bc_x not in self._VALID_BC or bc_y not in self._VALID_BC:
            raise ValueError("boundary condition must be 'PBC' or 'APBC'")

        self.lx = lx
        self.ly = ly
        self.n_sites = lx * ly
        self.bc_x: BoundaryCondition = bc_x  # type: ignore[assignment]
        self.bc_y: BoundaryCondition = bc_y  # type: ignore[assignment]

    def site_index(self, x: int, y: int) -> int:
        """Return the site index at (x, y); coordinates must be in the cell."""
        if not (0 <= x < self.lx and 0 <= y < self.ly):
            raise IndexError(f"coordinate ({x}, {y}) is outside the lattice")
        return x + self.lx * y

    def coordinate(self, site: int) -> tuple[int, int]:
        """Return ``(x, y)`` for a site index."""
        if not (0 <= site < self.n_sites):
            raise IndexError(f"site {site} is outside the lattice")
        return site % self.lx, site // self.lx

    @staticmethod
    def _boundary_phase(bc: BoundaryCondition, crosses: bool) -> int:
        return -1 if crosses and bc == "APBC" else 1

    def displaced_site(self, site: int, dx: int, dy: int) -> tuple[int, int, bool]:
        """Translate a site and return ``(target, boundary_phase, crosses)``.

        The phase contains all boundary twists encountered by the displacement.
        This is used for diagonal next-nearest-neighbour bonds as well as NN
        bonds.  For example, crossing one APBC boundary gives phase -1.
        """
        x, y = self.coordinate(site)
        raw_x, raw_y = x + dx, y + dy
        wraps_x, wraps_y = raw_x // self.lx, raw_y // self.ly
        phase_x = -1 if self.bc_x == "APBC" and wraps_x % 2 else 1
        phase_y = -1 if self.bc_y == "APBC" and wraps_y % 2 else 1
        target = self.site_index(raw_x % self.lx, raw_y % self.ly)
        return target, phase_x * phase_y, wraps_x != 0 or wraps_y != 0

    def positive_bonds(self) -> Iterator[Bond]:
        """Yield each nearest-neighbour bond once, along +x and +y."""
        for y in range(self.ly):
            for x in range(self.lx):
                source = self.site_index(x, y)

                crosses_x = x == self.lx - 1
                yield Bond(
                    source=source,
                    target=self.site_index((x + 1) % self.lx, y),
                    direction="x",
                    phase=self._boundary_phase(self.bc_x, crosses_x),
                    crosses_boundary=crosses_x,
                )

                crosses_y = y == self.ly - 1
                yield Bond(
                    source=source,
                    target=self.site_index(x, (y + 1) % self.ly),
                    direction="y",
                    phase=self._boundary_phase(self.bc_y, crosses_y),
                    crosses_boundary=crosses_y,
                )

    def next_nearest_bonds(self) -> Iterator[Bond]:
        """Yield each diagonal next-nearest-neighbour bond exactly once."""
        for site in range(self.n_sites):
            for dx, dy, direction in ((1, 1, "d+"), (1, -1, "d-")):
                target, phase, crosses = self.displaced_site(site, dx, dy)
                yield Bond(
                    source=site,
                    target=target,
                    direction=direction,
                    phase=phase,
                    crosses_boundary=crosses,
                )

    def neighbors(self, site: int) -> tuple[tuple[int, int], ...]:
        """Return ``(neighbour, phase)`` for +x, -x, +y, and -y."""
        x, y = self.coordinate(site)
        crosses_px = x == self.lx - 1
        crosses_mx = x == 0
        crosses_py = y == self.ly - 1
        crosses_my = y == 0
        return (
            (
                self.site_index((x + 1) % self.lx, y),
                self._boundary_phase(self.bc_x, crosses_px),
            ),
            (
                self.site_index((x - 1) % self.lx, y),
                self._boundary_phase(self.bc_x, crosses_mx),
            ),
            (
                self.site_index(x, (y + 1) % self.ly),
                self._boundary_phase(self.bc_y, crosses_py),
            ),
            (
                self.site_index(x, (y - 1) % self.ly),
                self._boundary_phase(self.bc_y, crosses_my),
            ),
        )

    def hopping_matrix(self, hopping: float = 1.0) -> list[list[float]]:
        """Build the real, Hermitian nearest-neighbour hopping matrix.

        The returned convention is ``K_ij = -hopping * phase``.  Therefore the
        kinetic Hamiltonian can later be written as sum_ij K_ij c_i^dagger c_j.
        A plain Python list is used so this first step has no dependencies.
        """
        matrix = [[0.0] * self.n_sites for _ in range(self.n_sites)]
        for bond in self.positive_bonds():
            value = -hopping * bond.phase
            matrix[bond.source][bond.target] += value
            matrix[bond.target][bond.source] += value
        return matrix

    def __repr__(self) -> str:
        return (
            f"SquareLattice(lx={self.lx}, ly={self.ly}, "
            f"bc_x='{self.bc_x}', bc_y='{self.bc_y}')"
        )


def _demo(boundary: BoundaryCondition) -> None:
    lattice = SquareLattice(bc_x=boundary)
    bonds = list(lattice.positive_bonds())
    boundary_bonds = [bond for bond in bonds if bond.crosses_boundary]

    print(lattice)
    print(f"number of sites: {lattice.n_sites}")
    print(f"number of unique nearest-neighbour bonds: {len(bonds)}")
    print("site coordinates:")
    for site in range(lattice.n_sites):
        print(f"  {site:2d}: {lattice.coordinate(site)}")
    print("boundary-crossing bonds (source -> target, direction, phase):")
    for bond in boundary_bonds:
        print(
            f"  {bond.source:2d} -> {bond.target:2d}, "
            f"{bond.direction}, phase={bond.phase:+d}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Construct a 4x4 square lattice")
    parser.add_argument(
        "--bc",
        choices=("PBC", "APBC"),
        default="PBC",
        help="boundary condition in both directions (default: PBC)",
    )
    args = parser.parse_args()
    _demo(args.bc)
