from dataclasses import replace

import numpy as np
import pytest

from kwave_experiments.reconstruction import Reconstruction
from kwave_experiments.scene import Scene
from kwave_experiments.simulation import ChannelData
from kwave_experiments.transmit import Transmit

from jwave_experiments.comparison import compare_images, compare_rf


def test_rf_comparison_reports_delay_polarity_and_gain():
    scene = Scene(n_elements=5)
    sampling_hz = 30e6
    times = np.arange(1000) / sampling_hz
    shifted_time = (times - 16e-6) * scene.center_frequency_hz
    wavelet = np.cos(2 * np.pi * shifted_time) * np.exp(-shifted_time ** 2)
    raw = np.broadcast_to(wavelet[None, :, None], (1, times.size, scene.n_elements)).copy()
    reference = ChannelData(raw, sampling_hz, scene, Transmit())
    candidate = replace(reference, pressure=-2 * np.roll(raw, 3, axis=1))
    report = compare_rf(reference, candidate)
    assert report["jwave_lag_samples"] == 3
    assert report["best_lag_rf_correlation"] == pytest.approx(-1)
    assert report["jwave_to_kwave_rf_rms_ratio"] == pytest.approx(2)


def test_rf_comparison_rejects_mismatched_clocks():
    channels = ChannelData(
        np.ones((1, 100, 5)), 20e6, Scene(n_elements=5), Transmit(),
    )
    with pytest.raises(ValueError, match="matched geometry"):
        compare_rf(channels, replace(channels, sampling_hz=21e6))


def test_image_agreement_is_independent_of_gain():
    axis = np.arange(3) * 0.0002
    image = Reconstruction(np.diag([0.0, 1.0, 0.0]), axis, axis)
    report = compare_images(image, replace(image, envelope=image.envelope * 5))
    assert report["envelope_correlation"] == pytest.approx(1)
    assert report["normalized_envelope_relative_l2"] == 0
    assert report["peak_distance_between_solvers_mm"] == 0


def test_image_agreement_reports_physical_peak_distance():
    axis = np.arange(3) * 0.0002
    image = Reconstruction(np.diag([0.0, 1.0, 0.0]), axis, axis)
    moved = np.roll(image.envelope, 1, axis=1)
    report = compare_images(image, replace(image, envelope=moved))
    assert report["peak_distance_between_solvers_mm"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="identical Zea grid"):
        compare_images(image, replace(image, envelope=moved, x_m=axis * 2))
