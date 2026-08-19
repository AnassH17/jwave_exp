"""Run matched acquisitions and reconstruct both through the same Zea code."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from kwave_experiments.acquisition import write_acquisition
from kwave_experiments.config import Case, Experiment
from kwave_experiments.metrics import localization_metrics
from kwave_experiments.noise import add_noise
from kwave_experiments.reconstruction import Reconstruction, reconstruct
from kwave_experiments.resolution import two_target_resolution
from kwave_experiments.runner import compare_grids
from kwave_experiments.simulation import ChannelData, simulate
from kwave_experiments.timing import measure_echo

from .comparison import compare_images, compare_rf
from .plotting import save_comparison
from .worker import Recording, simulate_batch

SOLVERS = {"kwave": "k-Wave Python", "jwave": "j-Wave"}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def process_recording(
    clean: ChannelData, case: Case, folder: Path, solver: str,
) -> tuple[ChannelData, Reconstruction, dict]:
    from zea import File

    channels = clean if case.snr_db is None else add_noise(clean, case.snr_db, case.seed)
    path = folder / "acquisition.hdf5"
    write_acquisition(channels, path)
    with File(path, "r+") as saved:
        saved.attrs["description"] = f"Synthetic {SOLVERS[solver]} scattered pressure"

    image = reconstruct(path, sound_speed_m_s=case.assumed_sound_speed_m_s)
    np.savez_compressed(folder / "envelope.npz", envelope=image.envelope, x_m=image.x_m, z_m=image.z_m)
    metrics = localization_metrics(image, case.scene.targets)
    if len(case.scene.targets) == 1:
        echo = measure_echo(clean, case.scene.targets[0])
        metrics["echo_measured_us"] = echo.measured_s * 1e6
        metrics["echo_error_us"] = echo.error_s * 1e6
    elif len(case.scene.targets) == 2:
        metrics["resolution"] = two_target_resolution(image, case.scene.targets)
    return channels, image, metrics


def run_case(case: Case, title: str, folder: Path, recordings: tuple[Recording, Recording]) -> dict:
    report = {
        "case": case.name,
        "grid_spacing_mm": case.scene.spacing_m * 1e3,
        "n_elements": case.scene.n_elements,
        "angles_deg": list(case.transmit.angles_deg),
        "rf_snr_db": case.snr_db,
        "noise_seed": case.seed if case.snr_db is not None else None,
        "assumed_sound_speed_m_s": (
            case.scene.sound_speed_m_s if case.assumed_sound_speed_m_s is None
            else case.assumed_sound_speed_m_s
        ),
    }
    channels = []
    images = []
    for solver, (clean, seconds) in zip(SOLVERS, recordings, strict=True):
        recorded, image, metrics = process_recording(clean, case, folder / solver, solver)
        report[solver] = {"simulation_seconds": seconds, **metrics}
        channels.append(recorded)
        images.append(image)
    rf = compare_rf(*channels)
    report["comparison"] = {**rf, **compare_images(*images)}
    save_comparison(
        folder / "comparison.png", f"{title} — {case.name}",
        tuple(images), tuple(channels), rf["echo_gate_us"],
    )
    write_json(folder / "comparison.json", report)
    return report


def run_suite(groups: dict[str, Experiment], output: Path, jwave_python: Path) -> int:
    keys = list(dict.fromkeys((case.scene, case.transmit)
                             for group in groups.values() for case in group.cases))
    jwave = simulate_batch(jwave_python, keys)
    kwave = {}
    total = 0

    for group_name, experiment in groups.items():
        records = []
        folder = output / group_name
        for case in experiment.cases:
            key = (case.scene, case.transmit)
            if key not in kwave:
                started = perf_counter()
                channels = simulate(*key)
                kwave[key] = (channels, perf_counter() - started)
            recordings = (kwave[key], jwave[key])
            records.append(run_case(case, experiment.title, folder / case.name, recordings))
        summary = {"experiment": experiment.title, "cases": records}
        if experiment.compare_grid_spacing:
            summary["grid_refinement"] = {
                solver: compare_grids([
                    {"case": row["case"], "grid_spacing_mm": row["grid_spacing_mm"], **row[solver]}
                    for row in records
                ])
                for solver in SOLVERS
            }
        write_json(folder / "summary.json", summary)
        total += len(records)
        print(f"{group_name}: {len(records)} comparison(s) → {folder / 'summary.json'}", flush=True)
    return total
