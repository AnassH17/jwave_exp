"""Landmark-based sound-speed calibration with Zea time-of-flight correction."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from kwave_experiments.simulation import ChannelData


@dataclass(frozen=True)
class SpeedFit:
    speed_m_s: float
    initial_loss: float
    fitted_loss: float
    grid_speeds_m_s: np.ndarray
    grid_losses: np.ndarray
    steps_m_s: tuple[float, ...]
    autodiff: float
    finite_difference: float
    derivative_at_m_s: float
    converged: bool
    used_bounded_fallback: bool


def make_focus_loss(channels: ChannelData, landmark_xz_m: np.ndarray):
    """Build a JAX objective from Zea-aligned complex channel samples."""
    from keras import backend
    import jax.numpy as jnp
    from zea.beamform.beamformer import tof_correction
    from zea.func.ultrasound import demodulate

    if backend.backend() != "jax":
        raise ValueError("Sound-speed fitting requires KERAS_BACKEND=jax.")
    landmarks = np.asarray(landmark_xz_m)
    if landmarks.ndim != 2 or landmarks.shape[1] != 2 or not landmarks.size:
        raise ValueError("Supply at least one calibration landmark in (x, z) metres.")
    if not np.isfinite(landmarks).all() or np.any(landmarks[:, 1] <= 0):
        raise ValueError("Landmarks require finite lateral coordinates and positive depth.")

    grid = jnp.asarray(np.column_stack((landmarks[:, 0], np.zeros(len(landmarks)), landmarks[:, 1])),
                       dtype=jnp.float32)
    scene = channels.scene
    n_tx, _, n_el = channels.pressure.shape
    frequency = scene.center_frequency_hz
    rms = float(np.sqrt(np.mean(np.square(channels.pressure, dtype=np.float64))))
    if rms <= 0 or not np.isfinite(rms):
        raise ValueError("Calibration requires nonzero finite RF energy.")
    iq = demodulate(
        jnp.asarray(channels.pressure[..., None] / rms, dtype=jnp.float32),
        frequency, channels.sampling_hz,
    )
    inputs = {
        "data": iq,
        "flatgrid": grid,
        "t0_delays": jnp.asarray(channels.transmit.steering_delays(scene), dtype=jnp.float32),
        "tx_apodizations": jnp.ones((n_tx, n_el), dtype=jnp.float32),
        "probe_geometry": jnp.asarray(scene.probe_geometry(), dtype=jnp.float32),
        "initial_times": jnp.zeros(n_tx, dtype=jnp.float32),
        "sampling_frequency": channels.sampling_hz,
        "demodulation_frequency": frequency,
        "f_number": 0.0,
        "polar_angles": jnp.deg2rad(jnp.asarray(channels.transmit.angles_deg, dtype=jnp.float32)),
        "focus_distances": jnp.full((n_tx,), jnp.inf, dtype=jnp.float32),
        "t_peak": jnp.full((n_tx,), 1 / frequency, dtype=jnp.float32),
        "transmit_origins": jnp.zeros((n_tx, 3), dtype=jnp.float32),
    }

    def loss(speed_m_s):
        aligned = tof_correction(sound_speed=speed_m_s, **inputs)
        # Coherently sum the receivers, then sum power across pixels and transmits.
        focused_iq = jnp.mean(aligned, axis=-2)
        return -jnp.mean(jnp.sum(jnp.square(focused_iq), axis=-1))

    return loss


def fit_speed(
    channels: ChannelData,
    landmark_xz_m: np.ndarray,
    initial_m_s: float = 1440.0,
    search_m_s: tuple[float, float] = (1400.0, 1700.0),
) -> SpeedFit:
    """Scan broadly, then refine the best basin with an autodiff gradient."""
    import jax
    import jax.numpy as jnp

    lower, upper = search_m_s
    if not (0 < lower <= initial_m_s <= upper < float("inf") and lower < upper):
        raise ValueError("Initial sound speed must be within finite positive search bounds.")
    value_grad = jax.jit(jax.value_and_grad(make_focus_loss(channels, landmark_xz_m)))

    def evaluate(speed_m_s: float) -> tuple[float, float]:
        value, grad = value_grad(jnp.float32(speed_m_s))
        if not (np.isfinite(float(value)) and np.isfinite(float(grad))):
            raise ValueError("Zea returned a nonfinite focus loss or derivative.")
        return float(value), float(grad)

    speeds = np.linspace(lower, upper, 31)
    losses = np.array([evaluate(speed)[0] for speed in speeds])
    index = int(np.argmin(losses))
    seed = float(speeds[index])
    steps = [seed]

    def objective(x):
        value, grad = evaluate(seed + 100.0 * x[0])
        return value, np.array([100.0 * grad])

    limits = (speeds[max(index - 1, 0)], speeds[min(index + 1, len(speeds) - 1)])
    fit = minimize(
        objective, np.zeros(1), jac=True, method="L-BFGS-B",
        bounds=[((limits[0] - seed) / 100, (limits[1] - seed) / 100)],
        callback=lambda x: steps.append(float(seed + 100 * x[0])),
    )
    gradient_fit = float(seed + 100 * fit.x[0])
    candidates = [(seed, float(losses[index])), (gradient_fit, evaluate(gradient_fit)[0])]
    converged = bool(fit.success)
    used_fallback = not converged
    if used_fallback:
        # Linear interpolation can produce a kink when a delay crosses a sample.
        polish = minimize_scalar(
            lambda speed: evaluate(speed)[0], bounds=limits, method="bounded",
            options={"xatol": 0.01},
        )
        steps.append(float(polish.x))
        candidates.append((float(polish.x), float(polish.fun)))
        converged = bool(polish.success)
    fitted, measured_loss = min(candidates, key=lambda candidate: candidate[1])

    epsilon = min(0.1, (upper - lower) / 8.0)
    derivative_at = float(np.clip(initial_m_s + 0.37, lower + 2 * epsilon, upper - 2 * epsilon))
    derivative = evaluate(derivative_at)[1]
    central_difference = (
        evaluate(derivative_at + epsilon)[0] - evaluate(derivative_at - epsilon)[0]
    ) / (2 * epsilon)
    return SpeedFit(
        fitted, evaluate(initial_m_s)[0], measured_loss, speeds, losses, tuple(steps),
        derivative, central_difference, derivative_at, converged, used_fallback,
    )
