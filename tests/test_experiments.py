from pathlib import Path

import pytest

from jwave_experiments.experiments import load_groups


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "manifest.json"
KWAVE = ROOT.parent / "kwave_python_experiments" / "experiments"


def test_manifest_selects_six_groups_and_reuses_nominal_acquisition():
    groups = load_groups(MANIFEST, KWAVE)
    assert len(groups) == 6
    assert sum(len(experiment.cases) for experiment in groups.values()) == 21
    baseline = groups["01_point_target"].cases[0]
    noisy = groups["03_noise"].cases[-1]
    assert (baseline.scene, baseline.transmit) == (noisy.scene, noisy.transmit)
    assert noisy.snr_db == -10


def test_manifest_rejects_unknown_experiment():
    with pytest.raises(ValueError, match="Unknown experiment"):
        load_groups(MANIFEST, KWAVE, "07_missing")
