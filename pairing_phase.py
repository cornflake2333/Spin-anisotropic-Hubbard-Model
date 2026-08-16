"""Diagnose s-, d-, and p-wave strengths in the optimized variational ansatz."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from sr_optimizer import VariationalParameters


@dataclass(frozen=True)
class PairingPhaseAnalysis:
    """Channel-resolved nearest-neighbour gap amplitudes and phase label."""

    s_gap: float
    d_gap: float
    p_gap: float
    p_gap_up: float
    p_gap_down: float
    s_weight: float
    d_weight: float
    p_weight: float
    p_over_d_ratio: float
    dominant_phase: str
    coexistence: bool
    p_structure: str
    chirality_up: float
    chirality_down: float

    def to_dict(self) -> dict[str, float | str | bool]:
        result = asdict(self)
        if not math.isfinite(self.p_over_d_ratio):
            result["p_over_d_ratio"] = "infinity"
        return result


def _p_spin_gap(px: complex, py: complex) -> float:
    """RMS bond amplitude for one equal-spin p-wave sector."""
    return math.sqrt((abs(px) ** 2 + abs(py) ** 2) / 2.0)


def _normalized_chirality(px: complex, py: complex, tolerance: float) -> float:
    denominator = abs(px) ** 2 + abs(py) ** 2
    if denominator <= tolerance**2:
        return 0.0
    return float(2.0 * (px.conjugate() * py).imag / denominator)


def _classify_p_structure(
    p_up: float,
    p_down: float,
    chirality_up: float,
    chirality_down: float,
    zero_tolerance: float,
    chirality_tolerance: float,
) -> str:
    if max(p_up, p_down) <= zero_tolerance:
        return "absent"
    up_chiral = abs(chirality_up) >= chirality_tolerance
    down_chiral = abs(chirality_down) >= chirality_tolerance
    if up_chiral and down_chiral:
        if chirality_up * chirality_down < 0.0:
            return "helical p-wave (opposite spin chiralities)"
        return "chiral p-wave (same spin chirality)"
    if up_chiral or down_chiral:
        return "spin-selective chiral p-wave"
    return "nonchiral/anisotropic p-wave"


def analyze_pairing_phase(
    parameters: VariationalParameters,
    zero_tolerance: float = 1.0e-10,
    balance_tolerance: float = 0.10,
    coexistence_threshold: float = 0.05,
    chirality_tolerance: float = 0.5,
) -> PairingPhaseAnalysis:
    """Compare optimized d and p bond amplitudes and identify the dominant phase.

    The p-channel value is the RMS over px/py and both equal-spin sectors:

        p_gap^2 = (|px_up|^2 + |py_up|^2
                   + |px_down|^2 + |py_down|^2) / 4.

    A channel is coexisting when its amplitude reaches the configured fraction
    of the larger channel.
    """
    if zero_tolerance < 0.0:
        raise ValueError("zero_tolerance cannot be negative")
    if not 0.0 <= balance_tolerance < 1.0:
        raise ValueError("balance_tolerance must lie in [0, 1)")
    if not 0.0 <= coexistence_threshold <= 1.0:
        raise ValueError("coexistence_threshold must lie in [0, 1]")
    if not 0.0 <= chirality_tolerance <= 1.0:
        raise ValueError("chirality_tolerance must lie in [0, 1]")

    s_gap = float(abs(parameters.delta_s))
    d_gap = float(abs(parameters.delta_d))
    p_gap_up = _p_spin_gap(parameters.delta_px_up, parameters.delta_py_up)
    p_gap_down = _p_spin_gap(parameters.delta_px_down, parameters.delta_py_down)
    p_gap = math.sqrt((p_gap_up**2 + p_gap_down**2) / 2.0)

    total_squared = s_gap**2 + d_gap**2 + p_gap**2
    if total_squared <= zero_tolerance**2:
        s_weight = 0.0
        d_weight = 0.0
        p_weight = 0.0
    else:
        s_weight = s_gap**2 / total_squared
        d_weight = d_gap**2 / total_squared
        p_weight = p_gap**2 / total_squared

    if d_gap <= zero_tolerance:
        ratio = math.inf if p_gap > zero_tolerance else 0.0
    else:
        ratio = p_gap / d_gap

    if s_gap <= zero_tolerance:
        larger = max(d_gap, p_gap)
        smaller = min(d_gap, p_gap)
        coexistence = (
            larger > zero_tolerance
            and smaller / larger >= coexistence_threshold
        )

        if larger <= zero_tolerance:
            dominant_phase = "normal/no-pairing"
        elif d_gap <= zero_tolerance:
            dominant_phase = "p-wave"
        elif p_gap <= zero_tolerance:
            dominant_phase = "d-wave"
        elif abs(d_gap - p_gap) / larger <= balance_tolerance:
            dominant_phase = "mixed p+d (balanced)"
        elif d_gap > p_gap:
            dominant_phase = (
                "d-wave dominant with p-wave coexistence"
                if coexistence
                else "d-wave dominant"
            )
        else:
            dominant_phase = (
                "p-wave dominant with d-wave coexistence"
                if coexistence
                else "p-wave dominant"
            )
    else:
        amplitudes = {"s-wave": s_gap, "d-wave": d_gap, "p-wave": p_gap}
        ordered = sorted(amplitudes.items(), key=lambda item: item[1], reverse=True)
        leading_name, leading_value = ordered[0]
        active_secondary = [
            name
            for name, value in ordered[1:]
            if value > zero_tolerance
            and value / leading_value >= coexistence_threshold
        ]
        coexistence = bool(active_secondary)
        second_name, second_value = ordered[1]
        if leading_value <= zero_tolerance:
            dominant_phase = "normal/no-pairing"
        elif second_value <= zero_tolerance:
            dominant_phase = leading_name
        elif abs(leading_value - second_value) / leading_value <= balance_tolerance:
            dominant_phase = (
                f"mixed {leading_name.removesuffix('-wave')}+"
                f"{second_name.removesuffix('-wave')} (balanced)"
            )
        elif coexistence:
            companions = "+".join(name for name in active_secondary)
            dominant_phase = f"{leading_name} dominant with {companions} coexistence"
        else:
            dominant_phase = f"{leading_name} dominant"

    chirality_up = _normalized_chirality(
        parameters.delta_px_up, parameters.delta_py_up, zero_tolerance
    )
    chirality_down = _normalized_chirality(
        parameters.delta_px_down, parameters.delta_py_down, zero_tolerance
    )
    p_structure = _classify_p_structure(
        p_gap_up,
        p_gap_down,
        chirality_up,
        chirality_down,
        zero_tolerance,
        chirality_tolerance,
    )
    return PairingPhaseAnalysis(
        s_gap=s_gap,
        d_gap=d_gap,
        p_gap=p_gap,
        p_gap_up=p_gap_up,
        p_gap_down=p_gap_down,
        s_weight=s_weight,
        d_weight=d_weight,
        p_weight=p_weight,
        p_over_d_ratio=ratio,
        dominant_phase=dominant_phase,
        coexistence=coexistence,
        p_structure=p_structure,
        chirality_up=chirality_up,
        chirality_down=chirality_down,
    )


if __name__ == "__main__":
    example = VariationalParameters(
        delta_d=0.30,
        delta_px_up=0.20,
        delta_py_up=0.20j,
        delta_px_down=0.20,
        delta_py_down=-0.20j,
    )
    analysis = analyze_pairing_phase(example)
    for key, value in analysis.to_dict().items():
        print(f"{key}: {value}")

