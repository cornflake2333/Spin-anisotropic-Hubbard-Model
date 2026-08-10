r"""Gutzwiller-projected d+p Pfaffian wavefunction for strong-coupling Hubbard VMC.

The finite-U ansatz is

    Psi_G(C) = exp[-g D(C)] exp[J(C)] Pf[F_C],

where D(C) is the number of doubly occupied sites.  For a repulsive Hubbard
model one normally uses g >= 0.  The limit g -> infinity removes all double
occupancy, while finite g keeps virtual doublon fluctuations required at
finite U.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from pfaffian_wavefunction import (
    DensityJastrow,
    PairingMatrixBuilder,
    PairingParameters,
    PfaffianJastrowWavefunction,
)
from spin_anisotropic_hubbard import (
    FockConfiguration,
    SpinAnisotropicHubbardHamiltonian,
)
from square_lattice import SquareLattice


@dataclass(frozen=True)
class OnsiteGutzwillerFactor:
    """Finite onsite Gutzwiller correlator exp[-g D]."""

    strength: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.strength):
            raise ValueError("Gutzwiller strength must be finite")

    @staticmethod
    def double_occupancy(configuration: FockConfiguration) -> int:
        return (configuration.up & configuration.down).bit_count()

    def exponent(self, configuration: FockConfiguration) -> float:
        return -self.strength * self.double_occupancy(configuration)

    def amplitude(self, configuration: FockConfiguration) -> float:
        return math.exp(self.exponent(configuration))


class GutzwillerPfaffianWavefunction(PfaffianJastrowWavefunction):
    """Number-projected d+p Pfaffian with Jastrow and onsite Gutzwiller factors."""

    def __init__(
        self,
        lattice: SquareLattice,
        pair_kernel: NDArray[np.complexfloating],
        jastrow: DensityJastrow,
        gutzwiller_g: float,
    ) -> None:
        super().__init__(lattice, pair_kernel, jastrow)
        self.gutzwiller = OnsiteGutzwillerFactor(float(gutzwiller_g))

    @property
    def gutzwiller_g(self) -> float:
        return self.gutzwiller.strength

    def amplitude(self, configuration: FockConfiguration) -> complex:
        return (
            self.pfaffian_amplitude(configuration)
            * self.jastrow.amplitude(configuration)
            * self.gutzwiller.amplitude(configuration)
        )

    def log_amplitude(self, configuration: FockConfiguration) -> tuple[float, complex]:
        pfaffian_value = self.pfaffian_amplitude(configuration)
        magnitude = abs(pfaffian_value)
        if magnitude == 0.0:
            return -np.inf, 0.0 + 0.0j
        log_absolute = (
            np.log(magnitude)
            + self.jastrow.exponent(configuration)
            + self.gutzwiller.exponent(configuration)
        )
        return float(log_absolute), pfaffian_value / magnitude


def build_strong_coupling_gutzwiller_wavefunction(
    hamiltonian: SpinAnisotropicHubbardHamiltonian,
    pairing_parameters: PairingParameters,
    gutzwiller_g: float = 1.5,
    jastrow_v_nn: float = 0.15,
    jastrow_v_nnn: float = 0.05,
    reference_density: float = 1.0,
) -> GutzwillerPfaffianWavefunction:
    """Build a complete finite-U strong-coupling d+p variational state."""
    lattice = hamiltonian.lattice
    pairing = PairingMatrixBuilder(lattice, pairing_parameters)
    pair_kernel = pairing.pair_kernel_from_bdg(hamiltonian)
    jastrow = DensityJastrow.from_lattice(
        lattice,
        v_nn=jastrow_v_nn,
        v_nnn=jastrow_v_nnn,
        reference_density=reference_density,
    )
    return GutzwillerPfaffianWavefunction(
        lattice,
        pair_kernel,
        jastrow,
        gutzwiller_g=gutzwiller_g,
    )


if __name__ == "__main__":
    from spin_anisotropic_hubbard import ModelParameters

    lattice = SquareLattice(bc_x="APBC", bc_y="PBC")
    hamiltonian = SpinAnisotropicHubbardHamiltonian(
        lattice,
        ModelParameters(
            t=1.0,
            alpha=0.8,
            t_prime=-0.2,
            U=8.0,
            V=1.0,
            mu=0.0,
        ),
    )
    wavefunction = build_strong_coupling_gutzwiller_wavefunction(
        hamiltonian,
        PairingParameters(
            delta_d=0.4,
            delta_px_up=0.2,
            delta_py_up=0.2j,
            delta_px_down=0.2,
            delta_py_down=-0.2j,
            variational_mu=0.0,
        ),
        gutzwiller_g=1.5,
        jastrow_v_nn=0.15,
        jastrow_v_nnn=0.05,
    )
    no_doublon = FockConfiguration(up=(1 << 0) | (1 << 2), down=(1 << 1) | (1 << 3))
    one_doublon = FockConfiguration(up=(1 << 0) | (1 << 2), down=(1 << 0) | (1 << 3))
    print(f"g = {wavefunction.gutzwiller_g}")
    print(f"G(no doublon) = {wavefunction.gutzwiller.amplitude(no_doublon):.8g}")
    print(f"G(one doublon) = {wavefunction.gutzwiller.amplitude(one_doublon):.8g}")

