"""Select common scenarios from the sibling k-Wave experiment definitions."""

from dataclasses import replace
import json
from pathlib import Path

from kwave_experiments.config import Experiment, load_experiment


def load_groups(
    manifest: Path, kwave_configs: Path, selected: str | None = None,
) -> dict[str, Experiment]:
    group_cases = json.loads(manifest.read_text(encoding="utf-8"))
    if selected is not None:
        if selected not in group_cases:
            raise ValueError(f"Unknown experiment {selected!r}. Choose from {', '.join(group_cases)}.")
        group_cases = {selected: group_cases[selected]}
    groups = {}
    for group, names in group_cases.items():
        experiment = load_experiment(kwave_configs / group / "config.json")
        by_name = {case.name: case for case in experiment.cases}
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Expected distinct cases in {group!r}.")
        removed = set(names) - by_name.keys()
        if removed:
            raise ValueError(f"Cases missing from {group!r}: {sorted(removed)}")
        groups[group] = replace(experiment, cases=tuple(by_name[name] for name in names))
    return groups
