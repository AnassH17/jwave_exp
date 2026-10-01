"""Command line for matched j-Wave and k-Wave experiments."""

import argparse
import os
from pathlib import Path

from .experiments import load_groups
from .runner import run_suite
from .worker import run_worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Experiment folder name, 'all', 'gradient', or 'sos'.")
    parser.add_argument("--manifest", type=Path, default=Path("experiments/manifest.json"))
    parser.add_argument("--kwave-configs", type=Path, default=Path("../kwave_python_experiments/experiments"))
    parser.add_argument("--jwave-python", type=Path, default=Path(".venv-jwave/bin/python"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--sos-config", type=Path, default=Path("experiments/sound_speed.json"))
    args = parser.parse_args()
    os.environ.setdefault("KERAS_BACKEND", "jax")
    try:
        if args.experiment == "gradient":
            path = args.out / "07_jwave_gradient" / "summary.json"
            run_worker(args.jwave_python, "gradient", str(path.resolve()))
            return
        if args.experiment == "sos":
            from .sos_runner import run_speed_study

            total = run_speed_study(args.sos_config, args.out / "08_zea_sound_speed", args.jwave_python)
            print(f"Completed {total} sound-speed calibrations.")
            return
        selected = None if args.experiment == "all" else args.experiment
        groups = load_groups(args.manifest, args.kwave_configs, selected)
        total = run_suite(groups, args.out, args.jwave_python)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Completed {total} matched comparisons.")


if __name__ == "__main__":
    main()
