"""Run Zea sound-speed calibration on matched k-Wave and j-Wave acquisitions."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from kwave_experiments.acquisition import write_acquisition
from kwave_experiments.noise import add_noise
from kwave_experiments.reconstruction import Reconstruction, reconstruct
from kwave_experiments.scene import Scene, Target
from kwave_experiments.simulation import ChannelData, simulate
from kwave_experiments.transmit import Transmit

from .runner import SOLVERS, write_json
from .sos import SpeedFit, fit_speed
from .worker import simulate_batch


CALIBRATION = Target(x_m=-0.0018, z_m=0.0108, radius_m=0.00023, name="calibration")
HELD_OUT = Target(x_m=0.0018, z_m=0.015, radius_m=0.00023, name="held-out")


@dataclass(frozen=True)
class SpeedCase:
    name: str
    true_speed_m_s: float
    snr_db: float | None = None


def held_out_error(image: Reconstruction, target: Target = HELD_OUT) -> dict:
    """Measure the strongest image pixel within a two-millimetre target ROI."""
    x = abs(image.x_m - target.x_m) <= 0.002
    z = abs(image.z_m - target.z_m) <= 0.002
    roi = image.envelope[np.ix_(z, x)]
    if not roi.size:
        raise ValueError("Held-out target is outside the evaluation grid.")
    zi, xi = np.unravel_index(roi.argmax(), roi.shape)
    peak_x, peak_z = image.x_m[x][xi], image.z_m[z][zi]
    return {
        "x_mm": float(peak_x * 1e3),
        "z_mm": float(peak_z * 1e3),
        "error_mm": float(np.hypot(peak_x - target.x_m, peak_z - target.z_m) * 1e3),
    }


def save_plot(
    path: Path, label: str, before: Reconstruction, after: Reconstruction,
    fit: SpeedFit, initial: float, truth: float,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 7), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2, height_ratios=(2, 1))
    axes = [figure.add_subplot(grid[0, index]) for index in range(2)]
    common_peak = max(float(before.envelope.max()), float(after.envelope.max()))
    if common_peak <= 0:
        raise ValueError("Cannot plot a reconstruction without measured signal.")
    for ax, image, speed in zip(axes, (before, after), (initial, fit.speed_m_s), strict=True):
        levels = 20 * np.log10(np.maximum(image.envelope / common_peak, 1e-3))
        mesh = ax.pcolormesh(image.x_m * 1e3, image.z_m * 1e3, levels, cmap="gray",
                             vmin=-55, vmax=0, shading="nearest")
        ax.scatter(CALIBRATION.x_m * 1e3, CALIBRATION.z_m * 1e3,
                   facecolors="none", edgecolors="#ffaf32", label="Calibration target")
        ax.scatter(HELD_OUT.x_m * 1e3, HELD_OUT.z_m * 1e3,
                   marker="+", color="#6ee7d8", label="Held-out target")
        ax.set(title=f"Beamforming at {speed:.1f} m/s", xlabel="Lateral position (mm)", aspect="equal")
        ax.invert_yaxis()
    axes[0].set_ylabel("Depth (mm)")
    axes[1].legend(loc="upper right", fontsize=8)
    figure.colorbar(mesh, ax=axes, label="Envelope relative to shared peak (dB)")

    objective = figure.add_subplot(grid[1, :])
    objective.plot(fit.grid_speeds_m_s, fit.grid_losses, color="#165e9a", label="Zea focus loss")
    objective.axvline(initial, color="0.5", linestyle=":", label="Initial speed")
    objective.axvline(truth, color="#198c6e", linestyle="--", label="Simulated speed")
    objective.scatter(fit.speed_m_s, fit.fitted_loss, color="#e18324", zorder=3, label="Autodiff fit")
    objective.set(xlabel="Assumed sound speed (m/s)", ylabel="Focus loss")
    objective.legend(ncol=2, fontsize=8)
    figure.suptitle(label)
    figure.savefig(path, dpi=145)


def run_case(
    case: SpeedCase, backend: str, clean: ChannelData, initial: float, search: tuple[float, float],
    output: Path, temporary_acquisition: Path,
) -> dict:
    channels = clean if case.snr_db is None else add_noise(clean, case.snr_db, seed=2026)
    calibration_xy = np.array([[CALIBRATION.x_m, CALIBRATION.z_m]])
    fit = fit_speed(channels, calibration_xy, initial_m_s=initial, search_m_s=search)

    # Reuse the normal Zea entry point without leaving acquisition files in results.
    write_acquisition(channels, temporary_acquisition)
    initial_image = reconstruct(temporary_acquisition, sound_speed_m_s=initial)
    fitted_image = reconstruct(temporary_acquisition, sound_speed_m_s=fit.speed_m_s)

    folder = output / backend / case.name
    folder.mkdir(parents=True, exist_ok=True)
    save_plot(folder / "calibration.png", f"{SOLVERS[backend]} — {case.name}",
              initial_image, fitted_image, fit, initial, case.true_speed_m_s)
    np.savez_compressed(
        folder / "focus.npz", initial_envelope=initial_image.envelope,
        fitted_envelope=fitted_image.envelope, x_m=fitted_image.x_m, z_m=fitted_image.z_m,
        trial_speeds_m_s=fit.grid_speeds_m_s, trial_losses=fit.grid_losses,
        optimization_speeds_m_s=fit.steps_m_s,
    )
    report = {
        "solver": backend,
        "case": case.name,
        "true_speed_m_s": case.true_speed_m_s,
        "snr_db": case.snr_db,
        "initial_speed_m_s": initial,
        "fitted_speed_m_s": fit.speed_m_s,
        "speed_error_m_s": fit.speed_m_s - case.true_speed_m_s,
        "initial_focus_loss": fit.initial_loss,
        "fitted_focus_loss": fit.fitted_loss,
        "held_out_before": held_out_error(initial_image),
        "held_out_after": held_out_error(fitted_image),
        "derivative_at_m_s": fit.derivative_at_m_s,
        "autodiff": fit.autodiff,
        "central_difference": fit.finite_difference,
        "gradient_relative_difference": abs(fit.autodiff - fit.finite_difference)
                                        / max(abs(fit.finite_difference), 1e-12),
        "optimizer_converged": fit.converged,
        "used_bounded_fallback": fit.used_bounded_fallback,
    }
    write_json(folder / "calibration.json", report)
    print(f"{backend}/{case.name}: fitted {fit.speed_m_s:.1f} m/s (true {case.true_speed_m_s:.0f})",
          flush=True)
    return report


def run_speed_study(config: Path, output: Path, jwave_python: Path) -> int:
    raw = json.loads(config.read_text(encoding="utf-8"))
    cases = [SpeedCase(**case) for case in raw["cases"]]
    names = [case.name for case in cases]
    if not names or len(set(names)) != len(names) or not all(
        re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in names
    ):
        raise ValueError("Sound-speed cases require distinct lowercase names.")

    transmit = Transmit()
    scenes = {
        speed: Scene(targets=(CALIBRATION, HELD_OUT), spacing_m=0.0003, sound_speed_m_s=speed)
        for speed in dict.fromkeys(case.true_speed_m_s for case in cases)
    }
    jwave = simulate_batch(jwave_python, [(scene, transmit) for scene in scenes.values()])
    kwave = {speed: simulate(scene, transmit) for speed, scene in scenes.items()}
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(prefix="zea-speed-study-") as directory:
        acquisition = Path(directory) / "acquisition.hdf5"
        for case in cases:
            scene = scenes[case.true_speed_m_s]
            for backend, recording in (
                ("kwave", kwave[case.true_speed_m_s]), ("jwave", jwave[(scene, transmit)][0]),
            ):
                records.append(run_case(case, backend, recording, raw["initial_m_s"],
                                        tuple(raw["search_m_s"]), output, acquisition))
    write_json(output / "summary.json", {"cases": records})
    return len(records)
