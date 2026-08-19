"""Run j-Wave jobs in an interpreter with its supported JAX version."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import kwave_experiments
import numpy as np

from kwave_experiments.scene import Scene
from kwave_experiments.simulation import ChannelData
from kwave_experiments.transmit import Transmit

SimulationKey = tuple[Scene, Transmit]
Recording = tuple[ChannelData, float]


def run_worker(python: Path, *args: str) -> None:
    env = os.environ.copy()
    roots = [
        str(Path(__file__).resolve().parents[1]),
        str(Path(kwave_experiments.__file__).resolve().parents[1]),
    ]
    if env.get("PYTHONPATH"):
        roots.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(roots)
    env.setdefault("JAX_PLATFORMS", "cpu")
    try:
        subprocess.run(
            [str(python.absolute()), "-m", "jwave_experiments.worker_main", *args],
            env=env, check=True,
        )
    except FileNotFoundError as exc:
        raise ValueError(f"j-Wave Python interpreter was not found: {python}") from exc


def simulate_batch(python: Path, keys: list[SimulationKey]) -> dict[SimulationKey, Recording]:
    """Reuse the j-Wave process and JIT cache across unique acquisition settings."""
    with TemporaryDirectory(prefix="jwave-acquisitions-") as directory:
        root = Path(directory)
        jobs = [
            {"scene": asdict(scene), "angles_deg": transmit.angles_deg}
            for scene, transmit in keys
        ]
        (root / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
        run_worker(python, "simulate", str(root))
        recordings = {}
        for index, key in enumerate(keys):
            scene, transmit = key
            with np.load(root / f"{index}.npz", allow_pickle=False) as recording:
                channels = ChannelData(
                    recording["pressure"], float(recording["sampling_hz"]), scene, transmit,
                )
                recordings[key] = (channels, float(recording["seconds"]))
        return recordings
