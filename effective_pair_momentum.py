r"""Effective pair momentum distribution in a fixed-number VMC state.

For a local pair operator Delta_zeta(i), this module evaluates

    C_pair(R) = (1/N) sum_i <Delta_zeta^dagger(i+R) Delta_zeta(i)>,

subtracts the normal-state Wick contractions,

    C_disc = G(a,c) G(b,d) - G(a,d) G(b,c),

term by term, and Fourier transforms the resulting vertex correlation:

    N_pair_eff(k) = sum_R exp(i k.R) C_pair_eff(R).

The last equality follows from the user's (1/N) sum_ij definition after
translation averaging. Pair fields are periodic even when the underlying
fermions obey antiperiodic boundary conditions, so k_a = 2*pi*n_a/L_a.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from pair_structure_factor import (
    PairTerm,
    _annihilate,
    _annihilate_pair,
    _combined_bits,
    _configuration_from_bits,
    _create,
    _create_pair_adjoint,
)
from pfaffian_wavefunction import PfaffianJastrowWavefunction
from spin_anisotropic_hubbard import FockConfiguration


ComplexArray = NDArray[np.complex128]
RealArray = NDArray[np.float64]


@dataclass(frozen=True)
class EffectivePairMomentumResult:
    channel: str
    displacements: tuple[tuple[int, int], ...]
    full_correlation: ComplexArray
    disconnected_correlation: ComplexArray
    effective_correlation: ComplexArray
    real_space_standard_error: RealArray
    effective_real_space_jackknife: ComplexArray
    momentum_indices: tuple[tuple[int, int], ...]
    momenta: tuple[tuple[float, float], ...]
    full_momentum: ComplexArray
    disconnected_momentum: ComplexArray
    effective_momentum: ComplexArray
    momentum_standard_error: RealArray
    green_up: ComplexArray
    green_down: ComplexArray


def _normalize_vector(vector: Sequence[complex], label: str) -> ComplexArray:
    values = np.asarray(vector, dtype=np.complex128)
    if values.shape != (2,):
        raise ValueError(f"{label} vector must have two components (px, py)")
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{label} vector must have nonzero finite norm")
    return values / norm


def fourier_transform_pair_correlation(
    correlation: Sequence[complex],
    lx: int,
    ly: int,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[float, float], ...],
    ComplexArray,
]:
    """Transform C(R) to sum_R exp(+i k.R) C(R) on the pair momentum grid."""
    values = np.asarray(correlation, dtype=np.complex128)
    if values.shape != (lx * ly,):
        raise ValueError("correlation size must equal lx*ly")
    displacements = tuple((dx, dy) for dy in range(ly) for dx in range(lx))
    momentum_indices: list[tuple[int, int]] = []
    momenta: list[tuple[float, float]] = []
    transformed: list[complex] = []
    for ny in range(ly):
        mode_y = ny if ny <= ly // 2 else ny - ly
        ky = 2.0 * math.pi * mode_y / ly
        for nx in range(lx):
            mode_x = nx if nx <= lx // 2 else nx - lx
            kx = 2.0 * math.pi * mode_x / lx
            phase = np.asarray(
                [
                    np.exp(1.0j * (kx * dx + ky * dy))
                    for dx, dy in displacements
                ],
                dtype=np.complex128,
            )
            momentum_indices.append((mode_x, mode_y))
            momenta.append((kx, ky))
            transformed.append(complex(np.dot(phase, values)))
    return tuple(momentum_indices), tuple(momenta), np.asarray(
        transformed, dtype=np.complex128
    )


class EffectivePairMomentumEvaluator:
    """Measure full, disconnected, and effective d/p pair distributions."""

    _CHANNELS = {
        "s",
        "d",
        "px_up",
        "py_up",
        "px_down",
        "py_down",
        "p_up",
        "p_down",
        "p_average",
        "px_average",
        "py_average",
    }

    def __init__(
        self,
        wavefunction: PfaffianJastrowWavefunction,
        channel: str = "p_average",
        p_vectors: Mapping[str, Sequence[complex]] | None = None,
    ) -> None:
        if channel not in self._CHANNELS:
            choices = ", ".join(sorted(self._CHANNELS))
            raise ValueError(f"unknown pair channel {channel!r}; choose from {choices}")
        self.wavefunction = wavefunction
        self.lattice = wavefunction.lattice
        self.n_sites = self.lattice.n_sites
        self.channel = channel
        supplied = dict(p_vectors or {})
        self.p_vectors = {
            "up": _normalize_vector(
                supplied.get("up", (1.0, 1.0j)), "p_up"
            ),
            "down": _normalize_vector(
                supplied.get("down", (1.0, -1.0j)), "p_down"
            ),
        }
        self.displacements = tuple(
            (dx, dy)
            for dy in range(self.lattice.ly)
            for dx in range(self.lattice.lx)
        )
        self._displacement_lookup = {
            displacement: index
            for index, displacement in enumerate(self.displacements)
        }
        if channel == "p_average":
            self.components = ("p_up", "p_down")
        elif channel == "px_average":
            self.components = ("px_up", "px_down")
        elif channel == "py_average":
            self.components = ("py_up", "py_down")
        else:
            self.components = (channel,)

    def _orbital(self, site: int, spin: str) -> int:
        return site if spin == "up" else self.n_sites + site

    def _p_vector(self, component: str) -> tuple[str, ComplexArray]:
        if component == "px_up":
            return "up", np.asarray((1.0, 0.0), dtype=np.complex128)
        if component == "py_up":
            return "up", np.asarray((0.0, 1.0), dtype=np.complex128)
        if component == "px_down":
            return "down", np.asarray((1.0, 0.0), dtype=np.complex128)
        if component == "py_down":
            return "down", np.asarray((0.0, 1.0), dtype=np.complex128)
        if component == "p_up":
            return "up", self.p_vectors["up"]
        if component == "p_down":
            return "down", self.p_vectors["down"]
        raise ValueError(f"{component!r} is not a p-wave component")

    def _local_terms(self, site: int, component: str) -> tuple[PairTerm, ...]:
        if component == "s":
            return (
                PairTerm(site, self.n_sites + site, (1.0 + 0.0j,)),
            )

        if component == "d":
            terms: list[PairTerm] = []
            for dx, dy, form in ((1, 0, 1.0), (0, 1, -1.0)):
                target, phase, _ = self.lattice.displaced_site(site, dx, dy)
                coefficient = 0.5 * complex(phase) * form
                terms.append(PairTerm(site, self.n_sites + target, (coefficient,)))
                terms.append(
                    PairTerm(self.n_sites + site, target, (-coefficient,))
                )
            return tuple(terms)

        spin, vector = self._p_vector(component)
        terms = []
        for direction, (dx, dy) in enumerate(((1, 0), (0, 1))):
            target, phase, _ = self.lattice.displaced_site(site, dx, dy)
            coefficient = complex(phase) * vector[direction]
            terms.append(
                PairTerm(
                    self._orbital(site, spin),
                    self._orbital(target, spin),
                    (coefficient,),
                )
            )
        return tuple(terms)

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
        return complex(
            np.exp(new_log_abs - old_log_abs) * new_phase / old_phase
        )

    def _selected_origins(
        self,
        origins: int | None,
        rng: np.random.Generator | None,
    ) -> NDArray[np.int64]:
        if origins is None or origins >= self.n_sites:
            return np.arange(self.n_sites, dtype=np.int64)
        if origins < 1:
            raise ValueError("origins_per_sample must be positive or None")
        if rng is None:
            raise ValueError("random origin sampling requires a generator")
        return np.asarray(
            rng.choice(self.n_sites, size=origins, replace=False),
            dtype=np.int64,
        )

    def local_pair_correlation(
        self,
        configuration: FockConfiguration,
        component: str,
        displacement: tuple[int, int],
        origins: int | None,
        rng: np.random.Generator | None,
    ) -> complex:
        """Return an unbiased estimator of one translation-averaged four-point term."""
        old_log_abs, old_phase = self.wavefunction.log_amplitude(configuration)
        if not np.isfinite(old_log_abs):
            raise ValueError("pair correlation is undefined at a wavefunction node")
        selected = self._selected_origins(origins, rng)
        bits = _combined_bits(configuration, self.n_sites)
        dx, dy = displacement
        total = 0.0 + 0.0j
        ratio_cache: dict[int, complex] = {}
        for raw_origin in selected:
            origin = int(raw_origin)
            target_origin, _, _ = self.lattice.displaced_site(origin, dx, dy)
            source_terms = self._local_terms(origin, component)
            target_terms = self._local_terms(target_origin, component)
            for source in source_terms:
                annihilated = _annihilate_pair(bits, source)
                if annihilated is None:
                    continue
                for target in target_terms:
                    created = _create_pair_adjoint(annihilated[0], target)
                    if created is None:
                        continue
                    new_bits, creation_sign = created
                    if new_bits not in ratio_cache:
                        ratio_cache[new_bits] = self._ratio(
                            new_bits, old_log_abs, old_phase
                        )
                    coefficient = (
                        annihilated[1]
                        * creation_sign
                        * np.conjugate(target.weights[0])
                        * source.weights[0]
                    )
                    total += coefficient * np.conjugate(ratio_cache[new_bits])
        return complex(total / len(selected))

    def local_green(
        self,
        configuration: FockConfiguration,
        spin: str,
        displacement: tuple[int, int],
        origins: int | None,
        rng: np.random.Generator | None,
    ) -> complex:
        """Return G_sigma(R)=N^-1 sum_i eta <c^dagger_(i+R) c_i>."""
        old_log_abs, old_phase = self.wavefunction.log_amplitude(configuration)
        if not np.isfinite(old_log_abs):
            raise ValueError("one-body correlation is undefined at a node")
        selected = self._selected_origins(origins, rng)
        bits = _combined_bits(configuration, self.n_sites)
        dx, dy = displacement
        total = 0.0 + 0.0j
        ratio_cache: dict[int, complex] = {}
        for raw_origin in selected:
            origin = int(raw_origin)
            target, boundary_phase, _ = self.lattice.displaced_site(
                origin, dx, dy
            )
            source_orbital = self._orbital(origin, spin)
            target_orbital = self._orbital(target, spin)
            annihilated = _annihilate(bits, source_orbital)
            if annihilated is None:
                continue
            created = _create(annihilated[0], target_orbital)
            if created is None:
                continue
            new_bits, creation_sign = created
            if new_bits not in ratio_cache:
                ratio_cache[new_bits] = self._ratio(
                    new_bits, old_log_abs, old_phase
                )
            total += (
                annihilated[1]
                * creation_sign
                * boundary_phase
                * np.conjugate(ratio_cache[new_bits])
            )
        return complex(total / len(selected))

    def _hermitianize_displacements(self, values: ComplexArray) -> ComplexArray:
        result = np.asarray(values, dtype=np.complex128).copy()
        source = result.copy()
        for index, (dx, dy) in enumerate(self.displacements):
            reverse = (
                (-dx) % self.lattice.lx,
                (-dy) % self.lattice.ly,
            )
            reverse_index = self._displacement_lookup[reverse]
            result[index] = 0.5 * (
                source[index] + np.conjugate(source[reverse_index])
            )
        return result

    def _raw_green(
        self,
        green: ComplexArray,
        creation_orbital: int,
        annihilation_orbital: int,
    ) -> complex:
        creation_spin = creation_orbital // self.n_sites
        annihilation_spin = annihilation_orbital // self.n_sites
        if creation_spin != annihilation_spin:
            return 0.0 + 0.0j
        creation_site = creation_orbital % self.n_sites
        annihilation_site = annihilation_orbital % self.n_sites
        creation_x, creation_y = self.lattice.coordinate(creation_site)
        annihilation_x, annihilation_y = self.lattice.coordinate(
            annihilation_site
        )
        dx = (creation_x - annihilation_x) % self.lattice.lx
        dy = (creation_y - annihilation_y) % self.lattice.ly
        target, phase, _ = self.lattice.displaced_site(
            annihilation_site, dx, dy
        )
        if target != creation_site:
            raise RuntimeError("inconsistent lattice displacement")
        index = self._displacement_lookup[(dx, dy)]
        return complex(phase * green[creation_spin, index])

    def _disconnected_component(
        self,
        component: str,
        green: ComplexArray,
    ) -> ComplexArray:
        source_terms = self._local_terms(0, component)
        result = np.zeros(len(self.displacements), dtype=np.complex128)
        for index, (dx, dy) in enumerate(self.displacements):
            target_origin, _, _ = self.lattice.displaced_site(0, dx, dy)
            target_terms = self._local_terms(target_origin, component)
            total = 0.0 + 0.0j
            for target in target_terms:
                a, b = target.first, target.second
                for source in source_terms:
                    c, d = source.first, source.second
                    wick = (
                        self._raw_green(green, a, c)
                        * self._raw_green(green, b, d)
                        - self._raw_green(green, a, d)
                        * self._raw_green(green, b, c)
                    )
                    total += (
                        np.conjugate(target.weights[0])
                        * source.weights[0]
                        * wick
                    )
            result[index] = total
        return self._hermitianize_displacements(result)

    def _evaluate_means(
        self,
        pair_means: ComplexArray,
        green_mean: ComplexArray,
    ) -> tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray, ComplexArray, ComplexArray]:
        green = np.asarray(
            [
                self._hermitianize_displacements(green_mean[0]),
                self._hermitianize_displacements(green_mean[1]),
            ],
            dtype=np.complex128,
        )
        full = self._hermitianize_displacements(np.mean(pair_means, axis=0))
        disconnected = self._hermitianize_displacements(
            np.mean(
                [
                    self._disconnected_component(component, green)
                    for component in self.components
                ],
                axis=0,
            )
        )
        effective = self._hermitianize_displacements(full - disconnected)
        _, _, full_k = fourier_transform_pair_correlation(
            full, self.lattice.lx, self.lattice.ly
        )
        _, _, disconnected_k = fourier_transform_pair_correlation(
            disconnected, self.lattice.lx, self.lattice.ly
        )
        _, _, effective_k = fourier_transform_pair_correlation(
            effective, self.lattice.lx, self.lattice.ly
        )
        return full, disconnected, effective, full_k, disconnected_k, effective_k

    def measure(
        self,
        configurations: Sequence[FockConfiguration],
        origins_per_sample: int | None = 8,
        seed: int | None = None,
    ) -> EffectivePairMomentumResult:
        if not configurations:
            raise ValueError("at least one configuration is required")
        if origins_per_sample is not None and origins_per_sample < 1:
            raise ValueError("origins_per_sample must be positive or None")
        rng = np.random.default_rng(seed)
        n_samples = len(configurations)
        n_displacements = len(self.displacements)
        pair_samples = np.zeros(
            (n_samples, len(self.components), n_displacements),
            dtype=np.complex128,
        )
        green_samples = np.zeros(
            (n_samples, 2, n_displacements),
            dtype=np.complex128,
        )
        for sample_index, configuration in enumerate(configurations):
            for displacement_index, displacement in enumerate(self.displacements):
                for component_index, component in enumerate(self.components):
                    pair_samples[
                        sample_index, component_index, displacement_index
                    ] = self.local_pair_correlation(
                        configuration,
                        component,
                        displacement,
                        origins_per_sample,
                        rng,
                    )
                for spin_index, spin in enumerate(("up", "down")):
                    green_samples[
                        sample_index, spin_index, displacement_index
                    ] = self.local_green(
                        configuration,
                        spin,
                        displacement,
                        origins_per_sample,
                        rng,
                    )

        pair_mean = np.mean(pair_samples, axis=0)
        green_mean = np.mean(green_samples, axis=0)
        (
            full,
            disconnected,
            effective,
            full_k,
            disconnected_k,
            effective_k,
        ) = self._evaluate_means(pair_mean, green_mean)
        momentum_indices, momenta, _ = fourier_transform_pair_correlation(
            effective, self.lattice.lx, self.lattice.ly
        )

        real_space_error = np.zeros(n_displacements, dtype=np.float64)
        momentum_error = np.zeros(n_displacements, dtype=np.float64)
        jackknife_r = np.empty((0, n_displacements), dtype=np.complex128)
        if n_samples > 1:
            pair_sum = np.sum(pair_samples, axis=0)
            green_sum = np.sum(green_samples, axis=0)
            jackknife_r = np.zeros(
                (n_samples, n_displacements), dtype=np.complex128
            )
            jackknife_k = np.zeros_like(jackknife_r)
            for sample_index in range(n_samples):
                leave_pair = (
                    pair_sum - pair_samples[sample_index]
                ) / (n_samples - 1)
                leave_green = (
                    green_sum - green_samples[sample_index]
                ) / (n_samples - 1)
                evaluated = self._evaluate_means(leave_pair, leave_green)
                jackknife_r[sample_index] = evaluated[2]
                jackknife_k[sample_index] = evaluated[5]
            jackknife_r_mean = np.mean(jackknife_r, axis=0)
            jackknife_k_mean = np.mean(jackknife_k, axis=0)
            real_space_error = np.sqrt(
                (n_samples - 1)
                / n_samples
                * np.sum(
                    np.abs(jackknife_r - jackknife_r_mean) ** 2,
                    axis=0,
                )
            )
            momentum_error = np.sqrt(
                (n_samples - 1)
                / n_samples
                * np.sum(
                    np.abs(jackknife_k - jackknife_k_mean) ** 2,
                    axis=0,
                )
            )

        return EffectivePairMomentumResult(
            channel=self.channel,
            displacements=self.displacements,
            full_correlation=full,
            disconnected_correlation=disconnected,
            effective_correlation=effective,
            real_space_standard_error=real_space_error,
            effective_real_space_jackknife=jackknife_r,
            momentum_indices=momentum_indices,
            momenta=momenta,
            full_momentum=full_k,
            disconnected_momentum=disconnected_k,
            effective_momentum=effective_k,
            momentum_standard_error=momentum_error,
            green_up=self._hermitianize_displacements(green_mean[0]),
            green_down=self._hermitianize_displacements(green_mean[1]),
        )
