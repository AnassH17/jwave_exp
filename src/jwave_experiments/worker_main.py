"""CLI used by the comparison process to call the isolated j-Wave solver."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kwave_experiments.scene import Scene, Target
from kwave_experiments.transmit import Transmit

from .solver import simulate_jwave


def simulate_jobs(root: Path) -> None:
    jobs = json.loads((root / "jobs.json").read_text(encoding="utf-8"))
    for index, job in enumerate(jobs):
        options = job["scene"]
        options["targets"] = tuple(Target(**target) for target in options["targets"])
        started = perf_counter()
        channels = simulate_jwave(Scene(**options), Transmit(tuple(job["angles_deg"])))
        seconds = perf_counter() - started
        np.savez(
            root / f"{index}.npz", pressure=channels.pressure,
            sampling_hz=channels.sampling_hz, seconds=seconds,
        )
        print(f"j-Wave acquisition {index + 1}/{len(jobs)} ({seconds:.1f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["simulate", "gradient"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "simulate":
        simulate_jobs(args.path)
    else:
        from .gradient import run_gradient

        run_gradient(args.path)


if __name__ == "__main__":
    main()
