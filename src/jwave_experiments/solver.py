"""j-Wave adapter for the shared pulse-echo scene."""

from functools import lru_cache

from jax import jit
import jax.numpy as jnp
from jwave import FourierSeries
from jwave.acoustics.time_varying import TimeWavePropagationSettings, simulate_wave_propagation
from jwave.geometry import Domain, Medium, Sensors, Sources, TimeAxis
import numpy as np

from kwave_experiments.scene import Scene
from kwave_experiments.simulation import ChannelData
from kwave_experiments.transmit import Transmit, pressure_pulse


@lru_cache(maxsize=12)
def pressure_solver(
    shape: tuple[int, int],
    positions: tuple[tuple[int, ...], tuple[int, ...]],
    spacing: float,
    sound_speed: float,
    padding: int,
    dt: float,
    n_samples: int,
):
    """Compile a recording function that accepts density and driving pressure."""
    domain = Domain(shape, (spacing, spacing))
    indices = tuple(jnp.asarray(axis) for axis in positions)
    sensors = Sensors(positions=indices)
    # TimeAxis uses ceil(t_end / dt); the half step avoids a rounding boundary.
    time_axis = TimeAxis(dt, (n_samples - 0.5) * dt)
    settings = TimeWavePropagationSettings(checkpoint=True)

    @jit
    def solve(density, drive):
        medium = Medium(
            domain=domain, sound_speed=sound_speed, density=FourierSeries(density, domain),
            pml_size=padding,
        )
        sources = Sources(indices, drive, dt, domain)
        return simulate_wave_propagation(
            medium, time_axis, settings=settings, sources=sources, sensors=sensors,
        )[..., 0]

    return solve


def simulate_jwave(scene: Scene, transmit: Transmit) -> ChannelData:
    """Subtract a homogeneous reference, matching the k-Wave acquisition protocol."""
    x, z = scene.grid_axes()
    mask = scene.sensor_mask(x, z)
    padding = max(8, round(0.0024 / scene.spacing_m))
    positions = tuple(tuple(int(i) for i in axis + padding) for axis in np.nonzero(mask))
    density = np.pad(scene.density_map(x, z), padding, mode="edge").astype(np.float32)
    reference = np.full_like(density, scene.background_density_kg_m3)
    dt = scene.cfl * scene.spacing_m / scene.sound_speed_m_s
    n_samples = int(np.ceil(scene.duration_s / dt)) + 1
    times = np.arange(n_samples) * dt
    solve = pressure_solver(
        density.shape, positions, scene.spacing_m, scene.sound_speed_m_s, padding, dt, n_samples,
    )
    density = jnp.asarray(density[..., None])
    reference = jnp.asarray(reference[..., None])
    traces = []
    for delay in transmit.steering_delays(scene):
        drive = pressure_pulse(times[None, :] - delay[:, None], scene.center_frequency_hz)
        drive = jnp.asarray(drive, dtype=jnp.float32)
        traces.append(np.asarray(solve(density, drive) - solve(reference, drive)))
    pressure = np.asarray(traces, dtype=np.float32)
    expected = (len(transmit.angles_deg), n_samples, scene.n_elements)
    if pressure.shape != expected or not np.isfinite(pressure).all():
        raise ValueError(f"Invalid j-Wave pressure recording: {pressure.shape}; expected {expected}")
    return ChannelData(pressure, 1 / dt, scene, transmit)
