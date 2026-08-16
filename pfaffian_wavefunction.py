r"""Pfaffian s+p+d pairing wavefunction with a density Jastrow factor.

Orbital ordering follows ``spin_anisotropic_hubbard.py``:

    (0 up, ..., N-1 up, 0 down, ..., N-1 down).

For a configuration C with occupied spin orbitals ``a_1, ..., a_Ne``, the
number-projected variational amplitude is

    Psi(C) = Pf(F_C) exp[-1/2 sum_{i != j} v_ij (n_i-n0)(n_j-n0)].

``F`` is antisymmetric.  Its equal-spin blocks contain odd-parity p-wave
triplet pairs and its opposite-spin blocks contain on-site s-wave and
nearest-neighbour d-wave singlet pairs.  No Gutzwiller projector is applied
in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from spin_anisotropic_hubbard import FockConfiguration
from square_lattice import SquareLattice

if TYPE_CHECKING:
    from spin_anisotropic_hubbard import SpinAnisotropicHubbardHamiltonian


ComplexMatrix = NDArray[np.complex128]


@dataclass(frozen=True)
class PairingParameters:
    """On-site s-wave plus nearest-neighbour p- and d-wave amplitudes.

    ``delta_px_up`` and related equal-spin parameters describe the Sz=+1 and
    Sz=-1 triplet components.  Complex values are allowed; for example
    ``delta_py_up=1j*delta_px_up`` gives a chiral px+i*py component.
    """

    delta_s: complex = 0.0
    delta_d: complex = 0.0
    delta_px_up: complex = 0.0
    delta_py_up: complex = 0.0
    delta_px_down: complex = 0.0
    delta_py_down: complex = 0.0
    variational_mu: float | None = None


def _add_antisymmetric(
    matrix: ComplexMatrix, first: int, second: int, value: complex
) -> None:
    matrix[first, second] += value
    matrix[second, first] -= value


class PairingMatrixBuilder:
    """Construct the s+p+d gap matrix and an optional long-range BdG pair kernel."""

    def __init__(self, lattice: SquareLattice, parameters: PairingParameters) -> None:
        self.lattice = lattice
        self.parameters = parameters

    def orbital(self, site: int, spin: str) -> int:
        if not 0 <= site < self.lattice.n_sites:
            raise IndexError(f"site {site} is outside the lattice")
        if spin == "up":
            return site
        if spin == "down":
            return self.lattice.n_sites + site
        raise ValueError("spin must be 'up' or 'down'")

    def gap_matrix(self) -> ComplexMatrix:
        r"""Return the antisymmetric NN gap matrix Delta.

        On positive x/y bonds the d-wave form factor is +1/-1.  The p-wave
        amplitudes are oriented, so the reverse bond follows from
        ``Delta.T = -Delta``.  Boundary-crossing bonds include the lattice
        PBC/APBC phase.
        """
        n = self.lattice.n_sites
        gap = np.zeros((2 * n, 2 * n), dtype=np.complex128)

        # On-site even-parity spin singlet.  The reversed spin ordering is
        # supplied by antisymmetry of the gap matrix.
        for site in range(n):
            _add_antisymmetric(
                gap,
                self.orbital(site, "up"),
                self.orbital(site, "down"),
                self.parameters.delta_s,
            )

        p_up = {"x": self.parameters.delta_px_up,
                "y": self.parameters.delta_py_up}
        p_down = {"x": self.parameters.delta_px_down,
                  "y": self.parameters.delta_py_down}

        for bond in self.lattice.positive_bonds():
            i, j = bond.source, bond.target
            boundary_phase = bond.phase

            # Equal-spin triplet: spin-symmetric and spatially odd.
            _add_antisymmetric(
                gap,
                self.orbital(i, "up"),
                self.orbital(j, "up"),
                boundary_phase * p_up[bond.direction],
            )
            _add_antisymmetric(
                gap,
                self.orbital(i, "down"),
                self.orbital(j, "down"),
                boundary_phase * p_down[bond.direction],
            )

            # Opposite-spin singlet with d_(x^2-y^2): +x and -y.
            d_form_factor = 1 if bond.direction == "x" else -1
            singlet = boundary_phase * d_form_factor * self.parameters.delta_d
            _add_antisymmetric(
                gap,
                self.orbital(i, "up"),
                self.orbital(j, "down"),
                singlet,
            )
            _add_antisymmetric(
                gap,
                self.orbital(j, "up"),
                self.orbital(i, "down"),
                singlet,
            )

        return gap

    def bdg_matrix(
        self, hamiltonian: "SpinAnisotropicHubbardHamiltonian"
    ) -> ComplexMatrix:
        """Build the Hermitian BdG matrix from the normal and pairing sectors."""
        if hamiltonian.lattice is not self.lattice:
            same_geometry = (
                hamiltonian.lattice.lx == self.lattice.lx
                and hamiltonian.lattice.ly == self.lattice.ly
                and hamiltonian.lattice.bc_x == self.lattice.bc_x
                and hamiltonian.lattice.bc_y == self.lattice.bc_y
            )
            if not same_geometry:
                raise ValueError("Hamiltonian and pairing lattice do not match")

        n = self.lattice.n_sites
        normal = np.zeros((2 * n, 2 * n), dtype=np.complex128)
        normal[:n, :n] = np.asarray(hamiltonian.kinetic_up)
        normal[n:, n:] = np.asarray(hamiltonian.kinetic_down)
        mu = (
            hamiltonian.parameters.mu
            if self.parameters.variational_mu is None
            else self.parameters.variational_mu
        )
        normal -= mu * np.eye(2 * n)
        gap = self.gap_matrix()
        return np.block(
            [[normal, gap], [-gap.conjugate(), -normal.transpose()]]
        ).astype(np.complex128)

    def pair_kernel_from_bdg(
        self,
        hamiltonian: "SpinAnisotropicHubbardHamiltonian",
        rcond: float = 1.0e-10,
    ) -> ComplexMatrix:
        r"""Return the long-range Thouless kernel F from the BdG ground state.

        Positive-energy eigenvectors are split into particle/hole blocks U,V,
        and ``U^dagger F = -V^dagger`` is solved in the least-squares sense.
        Antisymmetrization removes only numerical roundoff.  A nonzero pairing
        gap is recommended when this kernel is used for particle projection.
        """
        bdg = self.bdg_matrix(hamiltonian)
        eigenvalues, eigenvectors = np.linalg.eigh(bdg)
        n_orbitals = 2 * self.lattice.n_sites
        positive = np.argsort(eigenvalues)[-n_orbitals:]
        u = eigenvectors[:n_orbitals, positive]
        v = eigenvectors[n_orbitals:, positive]
        kernel = -np.linalg.pinv(u.conjugate().T, rcond=rcond) @ v.conjugate().T
        return np.asarray(0.5 * (kernel - kernel.transpose()), dtype=np.complex128)


def pfaffian(matrix: NDArray[np.complexfloating] | ComplexMatrix,
              tolerance: float = 1.0e-12) -> complex:
    """Compute the Pfaffian of an even-dimensional antisymmetric matrix.

    The implementation uses skew-symmetric Gaussian elimination with pivoting
    and costs O(n^3), appropriate for the small matrices sampled by this VMC.
    By definition, the Pfaffian of the empty matrix is one.
    """
    work = np.asarray(matrix, dtype=np.complex128)
    if work.ndim != 2 or work.shape[0] != work.shape[1]:
        raise ValueError("Pfaffian requires a square matrix")
    size = work.shape[0]
    if size % 2:
        return 0.0 + 0.0j
    if not np.allclose(work, -work.transpose(), atol=tolerance, rtol=0.0):
        raise ValueError("Pfaffian requires an antisymmetric matrix")
    if size == 0:
        return 1.0 + 0.0j

    work = work.copy()
    result = 1.0 + 0.0j
    for k in range(0, size - 1, 2):
        pivot = k + 1 + int(np.argmax(np.abs(work[k, k + 1:])))
        if abs(work[k, pivot]) < tolerance:
            return 0.0 + 0.0j
        if pivot != k + 1:
            work[[k + 1, pivot], :] = work[[pivot, k + 1], :]
            work[:, [k + 1, pivot]] = work[:, [pivot, k + 1]]
            result *= -1

        pivot_value = work[k, k + 1]
        result *= pivot_value
        if k + 2 < size:
            u = work[k, k + 2:].copy()
            v = work[k + 1, k + 2:].copy()
            work[k + 2:, k + 2:] += (
                np.outer(v, u) - np.outer(u, v)
            ) / pivot_value
    return complex(result)


class DensityJastrow:
    r"""Density Jastrow factor with zero on-site coupling (no Gutzwiller term)."""

    def __init__(self, coupling: NDArray[np.floating], reference_density: float = 1.0):
        coupling = np.asarray(coupling, dtype=float)
        if coupling.ndim != 2 or coupling.shape[0] != coupling.shape[1]:
            raise ValueError("Jastrow coupling must be a square matrix")
        if not np.allclose(coupling, coupling.T):
            raise ValueError("Jastrow coupling must be symmetric")
        if not np.allclose(np.diag(coupling), 0.0):
            raise ValueError("diagonal Jastrow entries must vanish: no Gutzwiller term")
        self.coupling = coupling.copy()
        self.reference_density = float(reference_density)

    @classmethod
    def from_lattice(
        cls,
        lattice: SquareLattice,
        v_nn: float = 0.0,
        v_nnn: float = 0.0,
        reference_density: float = 1.0,
    ) -> "DensityJastrow":
        """Build a translationally invariant NN/NNN density Jastrow matrix."""
        coupling = np.zeros((lattice.n_sites, lattice.n_sites), dtype=float)
        for bonds, strength in (
            (lattice.positive_bonds(), v_nn),
            (lattice.next_nearest_bonds(), v_nnn),
        ):
            for bond in bonds:
                coupling[bond.source, bond.target] += strength
                coupling[bond.target, bond.source] += strength
        return cls(coupling, reference_density)

    def exponent(self, configuration: FockConfiguration) -> float:
        """Return ``-1/2 delta_n.T @ v @ delta_n``."""
        n_sites = self.coupling.shape[0]
        limit = 1 << n_sites
        if not (0 <= configuration.up < limit and 0 <= configuration.down < limit):
            raise ValueError("occupation bits lie outside the Jastrow lattice")
        density = np.fromiter(
            (
                ((configuration.up >> site) & 1)
                + ((configuration.down >> site) & 1)
                for site in range(n_sites)
            ),
            dtype=float,
            count=n_sites,
        )
        fluctuation = density - self.reference_density
        return float(-0.5 * fluctuation @ self.coupling @ fluctuation)

    def amplitude(self, configuration: FockConfiguration) -> float:
        return float(np.exp(self.exponent(configuration)))


class PfaffianJastrowWavefunction:
    r"""Number-projected ``p+d`` Pfaffian multiplied by a Jastrow factor."""

    def __init__(
        self,
        lattice: SquareLattice,
        pair_kernel: NDArray[np.complexfloating],
        jastrow: DensityJastrow,
    ) -> None:
        expected = (2 * lattice.n_sites, 2 * lattice.n_sites)
        pair_kernel = np.asarray(pair_kernel, dtype=np.complex128)
        if pair_kernel.shape != expected:
            raise ValueError(f"pair kernel must have shape {expected}")
        if not np.allclose(pair_kernel, -pair_kernel.T, atol=1.0e-10):
            raise ValueError("pair kernel must be antisymmetric")
        if jastrow.coupling.shape != (lattice.n_sites, lattice.n_sites):
            raise ValueError("Jastrow and pairing lattice sizes do not match")
        self.lattice = lattice
        self.pair_kernel = pair_kernel.copy()
        self.jastrow = jastrow

    def occupied_orbitals(self, configuration: FockConfiguration) -> list[int]:
        n = self.lattice.n_sites
        limit = 1 << n
        if not (0 <= configuration.up < limit and 0 <= configuration.down < limit):
            raise ValueError("occupation bits lie outside the lattice")
        occupied = [site for site in range(n) if (configuration.up >> site) & 1]
        occupied.extend(
            n + site for site in range(n) if (configuration.down >> site) & 1
        )
        return occupied

    def pfaffian_amplitude(self, configuration: FockConfiguration) -> complex:
        occupied = self.occupied_orbitals(configuration)
        if len(occupied) % 2:
            return 0.0 + 0.0j
        restricted = self.pair_kernel[np.ix_(occupied, occupied)]
        return pfaffian(restricted)

    def amplitude(self, configuration: FockConfiguration) -> complex:
        return self.pfaffian_amplitude(configuration) * self.jastrow.amplitude(
            configuration
        )

    def log_amplitude(self, configuration: FockConfiguration) -> tuple[float, complex]:
        """Return ``(log(abs(Psi)), phase)`` without exponentiating Jastrow.

        At a node of the wavefunction this returns ``(-inf, 0j)``.  This form is
        numerically safer than ``amplitude`` for Metropolis acceptance tests.
        """
        pfaffian_value = self.pfaffian_amplitude(configuration)
        magnitude = abs(pfaffian_value)
        if magnitude == 0.0:
            return -np.inf, 0.0 + 0.0j
        return (
            float(np.log(magnitude) + self.jastrow.exponent(configuration)),
            pfaffian_value / magnitude,
        )

    def log_probability(self, configuration: FockConfiguration) -> float:
        """Return ``log(|Psi|^2)`` up to the configuration-independent norm."""
        log_abs, _ = self.log_amplitude(configuration)
        return 2.0 * log_abs

    def amplitude_ratio(
        self, new: FockConfiguration, old: FockConfiguration
    ) -> complex:
        """Return Psi(new)/Psi(old), useful for a first VMC implementation."""
        old_amplitude = self.amplitude(old)
        if abs(old_amplitude) == 0.0:
            raise ZeroDivisionError("old configuration has zero wavefunction amplitude")
        return self.amplitude(new) / old_amplitude


if __name__ == "__main__":
    from spin_anisotropic_hubbard import (
        ModelParameters,
        SpinAnisotropicHubbardHamiltonian,
    )

    lattice = SquareLattice(bc_x="APBC", bc_y="PBC")
    model = SpinAnisotropicHubbardHamiltonian(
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
    kernel = pairing.pair_kernel_from_bdg(model)
    jastrow = DensityJastrow.from_lattice(lattice, v_nn=0.15, v_nnn=0.05)
    wavefunction = PfaffianJastrowWavefunction(lattice, kernel, jastrow)
    configuration = FockConfiguration(
        up=sum(1 << site for site in (0, 2, 5, 7)),
        down=sum(1 << site for site in (1, 3, 4, 6)),
    )

    print(f"gap antisymmetry error: {np.max(np.abs(pairing.gap_matrix().T + pairing.gap_matrix())):.3e}")
    print(f"pair-kernel antisymmetry error: {np.max(np.abs(kernel.T + kernel)):.3e}")
    print(f"Jastrow exponent: {jastrow.exponent(configuration):.6g}")
    print(f"Psi(configuration): {wavefunction.amplitude(configuration)}")
