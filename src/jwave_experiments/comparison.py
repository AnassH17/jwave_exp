"""Compare matched RF channels and Zea reconstructions."""

import numpy as np

from kwave_experiments.reconstruction import Reconstruction
from kwave_experiments.simulation import ChannelData


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    x, y = left.ravel(), right.ravel()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Both inputs must contain measurable finite energy.")
    return float(np.clip(np.dot(x, y) / norm, -1.0, 1.0))


def echo_gate(channels: ChannelData) -> tuple[float, float]:
    """Bound the pulse-echo arrivals across all targets, receivers, and transmits."""
    scene = channels.scene
    targets = np.array([(target.x_m, target.z_m) for target in scene.targets])
    receivers = scene.probe_geometry()[:, [0, 2]]
    travel = np.linalg.norm(targets[:, None, :] - receivers[None, :, :], axis=-1)
    travel /= scene.sound_speed_m_s
    tx = np.min(
        travel[None, :, :] + channels.transmit.steering_delays(scene)[:, None, :],
        axis=-1,
    )
    arrivals = tx[..., None] + travel[None, :, :]
    cycle = 1.0 / scene.center_frequency_hz
    return float(arrivals.min() - 2 * cycle), float(arrivals.max() + 3 * cycle)


def compare_rf(reference: ChannelData, candidate: ChannelData) -> dict:
    if (
        reference.scene != candidate.scene
        or reference.transmit != candidate.transmit
        or reference.pressure.shape != candidate.pressure.shape
        or not np.isclose(reference.sampling_hz, candidate.sampling_hz, rtol=1e-10, atol=0)
    ):
        raise ValueError("RF comparison requires matched geometry, transmits, and sample grids.")

    start, stop = echo_gate(reference)
    times = reference.times_s
    indices = np.flatnonzero((times >= start) & (times <= stop))
    if indices.size < 2:
        raise ValueError("The matched recordings do not cover the expected echo gate.")
    x = reference.pressure.astype(np.float64)
    y = candidate.pressure.astype(np.float64)
    gated_x, gated_y = x[:, indices], y[:, indices]
    shift = min(round(reference.sampling_hz / reference.scene.center_frequency_hz),
                int(indices[0]), int(times.size - 1 - indices[-1]))
    correlations = {
        lag: _cosine(gated_x, y[:, indices + lag])
        for lag in range(-shift, shift + 1)
    }
    lag = max(correlations, key=lambda offset: (abs(correlations[offset]), -abs(offset)))
    return {
        "echo_gate_us": [start * 1e6, stop * 1e6],
        "zero_lag_rf_correlation": correlations[0],
        "best_lag_rf_correlation": correlations[lag],
        "jwave_lag_samples": lag,
        "jwave_lag_us": lag / reference.sampling_hz * 1e6,
        "jwave_to_kwave_rf_rms_ratio": float(np.linalg.norm(gated_y) / np.linalg.norm(gated_x)),
    }


def compare_images(reference: Reconstruction, candidate: Reconstruction) -> dict:
    if (
        reference.envelope.shape != candidate.envelope.shape
        or not np.array_equal(reference.x_m, candidate.x_m)
        or not np.array_equal(reference.z_m, candidate.z_m)
    ):
        raise ValueError("Image comparison requires identical Zea grid coordinates.")
    correlation = _cosine(reference.envelope, candidate.envelope)
    x = reference.envelope / reference.envelope.max()
    y = candidate.envelope / candidate.envelope.max()
    iz_ref, ix_ref = np.unravel_index(x.argmax(), x.shape)
    iz_other, ix_other = np.unravel_index(y.argmax(), y.shape)
    return {
        "envelope_correlation": correlation,
        "normalized_envelope_relative_l2": float(np.linalg.norm(y - x) / np.linalg.norm(x)),
        "peak_distance_between_solvers_mm": float(1e3 * np.hypot(
            reference.x_m[ix_ref] - candidate.x_m[ix_other],
            reference.z_m[iz_ref] - candidate.z_m[iz_other],
        )),
    }
