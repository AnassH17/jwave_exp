import numpy as np
import pytest

from kwave_experiments.reconstruction import Reconstruction
from kwave_experiments.scene import Scene, Target
from kwave_experiments.simulation import ChannelData
from kwave_experiments.transmit import Transmit, pressure_pulse

from jwave_experiments.sos import fit_speed
from jwave_experiments.sos_runner import held_out_error


def test_autodiff_recovers_analytic_pulse_echo_speed(monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    target = Target(x_m=-0.0018, z_m=0.0108)
    scene = Scene(targets=(target,), sound_speed_m_s=1517.0)
    sampling_hz = 40e6
    probe = scene.probe_geometry()[:, [0, 2]]
    distance = np.linalg.norm(probe - [target.x_m, target.z_m], axis=1)
    round_trip = (distance.min() + distance) / scene.sound_speed_m_s
    times = np.arange(1200) / sampling_hz
    traces = pressure_pulse(times[:, None] - round_trip[None, :], scene.center_frequency_hz)
    channels = ChannelData(traces[None, ...].astype(np.float32), sampling_hz, scene, Transmit())

    fit = fit_speed(channels, np.array([[target.x_m, target.z_m]]))
    assert fit.speed_m_s == pytest.approx(scene.sound_speed_m_s, abs=1.0)
    assert fit.fitted_loss < fit.initial_loss
    assert fit.autodiff == pytest.approx(fit.finite_difference, rel=0.02, abs=0.0002)
    assert len(fit.steps_m_s) > 1


def test_held_out_error_uses_only_the_target_neighborhood():
    target = Target(x_m=0.0, z_m=0.012)
    image = Reconstruction(
        envelope=np.array([[10.0, 1.0, 0.0], [8.0, 2.0, 0.5]]),
        x_m=np.array([-0.005, 0.0, 0.001]),
        z_m=np.array([0.012, 0.0125]),
    )
    result = held_out_error(image, target)
    assert result["x_mm"] == pytest.approx(0.0)
    assert result["z_mm"] == pytest.approx(12.5)
    assert result["error_mm"] == pytest.approx(0.5)


def test_speed_fit_recovers_from_a_gradient_line_search_stall(monkeypatch):
    from types import SimpleNamespace

    import jwave_experiments.sos as sos

    monkeypatch.setattr(sos, "make_focus_loss", lambda *_: lambda speed: (speed - 1537.0) ** 2)
    monkeypatch.setattr(sos, "minimize", lambda *_, **__: SimpleNamespace(x=[0.0], success=False))
    scene = Scene()
    channels = ChannelData(np.ones((1, 1200, 25), dtype=np.float32), 40e6, scene, Transmit())
    fit = fit_speed(channels, np.array([[0.0, 0.012]]))
    assert fit.used_bounded_fallback
    assert fit.converged
    assert fit.speed_m_s == pytest.approx(1537.0, abs=0.1)
