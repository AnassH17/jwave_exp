"""Check autodiff through a j-Wave pulse-echo simulation on CPU."""

import json
from pathlib import Path

from jax import value_and_grad
import jax.numpy as jnp
import numpy as np

from kwave_experiments.transmit import pressure_pulse

from .solver import pressure_solver


def check_density_gradient() -> dict:
    """Compare the derivative of scattered echo energy with finite differences."""
    shape = (64, 64)
    x_elements = (27, 30, 33, 36, 39)
    positions = (x_elements, (16,) * len(x_elements))
    spacing = 0.0003
    speed = 1540.0
    dt = 0.22 * spacing / speed
    n_samples = 400
    solve = pressure_solver(shape, positions, spacing, speed, 8, dt, n_samples)

    x, z = np.ogrid[:shape[0], :shape[1]]
    disk = jnp.asarray(((x - 33) ** 2 + (z - 40) ** 2 <= 9)[..., None], dtype=jnp.float32)
    background = jnp.full((*shape, 1), 1000.0, dtype=jnp.float32)
    times = np.arange(n_samples) * dt
    drive = jnp.asarray(
        np.broadcast_to(pressure_pulse(times, 1.2e6), (len(x_elements), n_samples)),
        dtype=jnp.float32,
    )
    reference = solve(background, drive)
    # This window contains the return from the target across the full aperture.
    start, stop = np.searchsorted(times, (8e-6, 14e-6))

    def loss(contrast):
        signal = solve(background + contrast * disk, drive) - reference
        return jnp.mean(signal[start:stop] ** 2)

    contrast = jnp.float32(120.0)
    value, derivative = value_and_grad(loss)(contrast)
    derivative = float(derivative)
    checks = []
    for step in (2.0, 1.0, 0.5):
        difference = float((loss(contrast + step) - loss(contrast - step)) / (2 * step))
        relative_error = abs(difference - derivative) / max(abs(derivative), 1e-20)
        checks.append({
            "step_kg_m3": step,
            "central_difference": difference,
            "relative_error": relative_error,
        })
    return {
        "density_contrast_kg_m3": float(contrast),
        "gate_us": [8.0, 14.0],
        "echo_energy": float(value),
        "autodiff_derivative": derivative,
        "finite_differences": checks,
        "passed": bool(derivative > 0 and all(row["relative_error"] < 0.02 for row in checks)),
    }


def run_gradient(path: Path) -> None:
    report = check_density_gradient()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"j-Wave density gradient → {path}")
    if not report["passed"]:
        raise SystemExit("Autodiff and finite differences disagree.")
