from __future__ import annotations

import math
from typing import Sequence

from fitness_plan_feats.pulse_schema_vault.contracts import PulseViewProfile
from fitness_plan_feats.sensor_null_imputer.contracts import ImputationResult, ImputedWorkoutPoint
from .contracts import CardioNormBundle, NormalizedWorkoutStep


class OnlineCardioAccumulator:
    """Shift-invariant Welford accumulator preventing 1e5 offset cancellation."""

    def __init__(self) -> None:
        self.count: int = 0
        self.anchor: float = 0.0
        self.shifted_sum: float = 0.0
        self.shifted_sq: float = 0.0

    def push(self, value: float) -> None:
        x = float(value)
        if self.count == 0:
            self.anchor = x
        shifted = x - self.anchor
        self.count += 1
        self.shifted_sum += shifted
        self.shifted_sq += shifted * shifted

    def moments(self, variance_floor: float = 1e-8) -> tuple[float, float, bool]:
        if self.count == 0:
            return 0.0, 0.0, True
        mean_shifted = self.shifted_sum / self.count
        mean = self.anchor + mean_shifted
        if self.count == 1:
            return mean, 0.0, True
        var = max(0.0, (self.shifted_sq - (self.shifted_sum * self.shifted_sum) / self.count) / self.count)
        flatline = var <= 1e-12
        std = 0.0 if flatline else math.sqrt(var + variance_floor)
        return mean, std, flatline


def normalize_signal_series(series: Sequence[float], variance_floor: float = 1e-8) -> tuple[list[float], float, bool]:
    acc = OnlineCardioAccumulator()
    for val in series:
        acc.push(val)
    mean, std, flatline = acc.moments(variance_floor=variance_floor)
    if flatline or std <= 0.0:
        return [0.0 for _ in series], mean, True
    return [(float(v) - mean) / std for v in series], mean, False


# Channels monitored for single-channel spikes: (point attribute, view cardio_moments key).
# session_hr_bpm has no population moment band in the view spec and stays on the
# composite z-radius path instead of the single-channel spike path.
_SPIKE_MONITORED_CHANNELS: tuple[tuple[str, str], ...] = (
    ("resting_hr_bpm", "resting_hr"),
    ("rmssd_ms", "rmssd"),
    ("vo2_max_mlkg", "vo2"),
)


def detect_single_channel_spikes(
    points: Sequence[ImputedWorkoutPoint],
    profile: PulseViewProfile,
    spike_z_threshold: float = 4.0,
    spike_normal_band: float = 3.0,
) -> list[list[str]]:
    """Flag steps where exactly one monitored channel surges while the rest stay normal.

    A step is a single-channel spike when exactly one channel's population |z|
    reaches ``spike_z_threshold`` and every other monitored channel stays inside
    ``spike_normal_band``. Multi-channel blowouts are left to the composite
    z-radius / JS-divergence OOD path instead of being quarantined here.
    """
    flags: list[list[str]] = []
    for pt in points:
        z_by_channel: dict[str, float] = {}
        for attr, moment_key in _SPIKE_MONITORED_CHANNELS:
            band = profile.cardio_moments.get(moment_key)
            if band is None or band.sigma <= 0.0:
                continue
            z_by_channel[attr] = (float(getattr(pt, attr)) - band.mu) / band.sigma
        over = sorted(ch for ch, z in z_by_channel.items() if abs(z) >= spike_z_threshold)
        others_calm = all(
            abs(z) < spike_normal_band for ch, z in z_by_channel.items() if ch not in over
        )
        if len(over) == 1 and others_calm:
            flags.append(over)
        else:
            flags.append([])
    return flags


def normalize_cardio_stream(
    imputation: ImputationResult,
    profile: PulseViewProfile,
    variance_floor: float = 1e-8,
    cache_generation: int = 1,
    served_from_cache: bool = False,
    spike_z_threshold: float = 4.0,
    spike_normal_band: float = 3.0,
) -> CardioNormBundle:
    """Normalize wearable heart-rate signals using local shift-invariant Welford + view moments."""
    pts = imputation.points
    if not pts:
        return CardioNormBundle(
            member_id=imputation.member_id,
            view_name=profile.view_name,
            view_config_hash=profile.view_config_hash,
            steps=[],
            member_profile_vec=[0.0, 0.0, 0.0, 0.0, 0.0],
            flatline_channels=["resting_hr_bpm", "rmssd_ms", "vo2_max_mlkg", "session_hr_bpm"],
            cache_generation=cache_generation,
            served_from_cache=served_from_cache,
            channel_means={},
            spike_step_count=0,
            channel_spike_counts={},
        )

    rhr_z_seq, rhr_mu, rhr_flat = normalize_signal_series([p.resting_hr_bpm for p in pts], variance_floor)
    rmssd_z_seq, rmssd_mu, rmssd_flat = normalize_signal_series([p.rmssd_ms for p in pts], variance_floor)
    vo2_z_seq, vo2_mu, vo2_flat = normalize_signal_series([p.vo2_max_mlkg for p in pts], variance_floor)
    shr_z_seq, shr_mu, shr_flat = normalize_signal_series([p.session_hr_bpm for p in pts], variance_floor)
    spike_flags = detect_single_channel_spikes(
        pts,
        profile,
        spike_z_threshold=spike_z_threshold,
        spike_normal_band=spike_normal_band,
    )

    flat_names: list[str] = []
    if rhr_flat:
        flat_names.append("resting_hr_bpm")
    if rmssd_flat:
        flat_names.append("rmssd_ms")
    if vo2_flat:
        flat_names.append("vo2_max_mlkg")
    if shr_flat:
        flat_names.append("session_hr_bpm")

    pop_rhr = profile.cardio_moments.get("resting_hr")
    pop_rmssd = profile.cardio_moments.get("rmssd")
    pop_vo2 = profile.cardio_moments.get("vo2")

    steps: list[NormalizedWorkoutStep] = []
    acc_vec = [0.0, 0.0, 0.0, 0.0, 0.0]

    for i, pt in enumerate(pts):
        pop_r_z = ((pt.resting_hr_bpm - pop_rhr.mu) / pop_rhr.sigma) if pop_rhr else 0.0
        pop_m_z = ((pt.rmssd_ms - pop_rmssd.mu) / pop_rmssd.sigma) if pop_rmssd else 0.0
        pop_v_z = ((pt.vo2_max_mlkg - pop_vo2.mu) / pop_vo2.sigma) if pop_vo2 else 0.0

        r_out = round(0.5 * rhr_z_seq[i] + 0.5 * max(-6.0, min(6.0, pop_r_z)), 8)
        m_out = round(0.5 * rmssd_z_seq[i] + 0.5 * max(-6.0, min(6.0, pop_m_z)), 8)
        v_out = round(0.5 * vo2_z_seq[i] + 0.5 * max(-6.0, min(6.0, pop_v_z)), 8)
        s_out = round(shr_z_seq[i], 8)
        hr_reserve_ratio = max(0.0, min(1.5, (pt.session_hr_bpm - pt.resting_hr_bpm) / max(1.0, 200.0 - pt.resting_hr_bpm)))
        intensity = round(hr_reserve_ratio, 8)

        step = NormalizedWorkoutStep(
            workout_id=pt.workout_id,
            rhr_z=r_out,
            rmssd_z=m_out,
            vo2_z=v_out,
            session_hr_z=s_out,
            intensity_index=intensity,
            spike_channels=spike_flags[i],
        )
        steps.append(step)
        for dim, val in enumerate(step.to_row()):
            acc_vec[dim] += val

    n_steps = len(steps)
    profile_vec = [round(v / n_steps, 8) for v in acc_vec]
    channel_spike_counts: dict[str, int] = {}
    for flags in spike_flags:
        for ch in flags:
            channel_spike_counts[ch] = channel_spike_counts.get(ch, 0) + 1
    return CardioNormBundle(
        member_id=imputation.member_id,
        view_name=profile.view_name,
        view_config_hash=profile.view_config_hash,
        steps=steps,
        member_profile_vec=profile_vec,
        flatline_channels=flat_names,
        cache_generation=cache_generation,
        served_from_cache=served_from_cache,
        channel_means={
            "resting_hr_bpm": round(rhr_mu, 6),
            "rmssd_ms": round(rmssd_mu, 6),
            "vo2_max_mlkg": round(vo2_mu, 6),
            "session_hr_bpm": round(shr_mu, 6),
        },
        spike_step_count=sum(1 for f in spike_flags if f),
        channel_spike_counts=channel_spike_counts,
    )
