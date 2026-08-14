"""Save side-by-side Zea images and the center-channel RF comparison."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from kwave_experiments.reconstruction import Reconstruction
from kwave_experiments.simulation import ChannelData


def save_comparison(
    path: Path,
    title: str,
    images: tuple[Reconstruction, Reconstruction],
    channels: tuple[ChannelData, ChannelData],
    gate_us: list[float],
) -> None:
    labels = ("k-Wave Python", "j-Wave")
    figure = Figure(figsize=(9, 7), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2, height_ratios=(3, 1))
    axes = [figure.add_subplot(grid[0, index]) for index in range(2)]
    scene = channels[0].scene
    for ax, label, image in zip(axes, labels, images, strict=True):
        levels = 20 * np.log10(np.maximum(image.envelope / image.envelope.max(), 1e-3))
        mesh = ax.pcolormesh(
            image.x_m * 1e3, image.z_m * 1e3, levels, cmap="gray",
            vmin=-55, vmax=0, shading="nearest",
        )
        ax.scatter(
            [target.x_m * 1e3 for target in scene.targets],
            [target.z_m * 1e3 for target in scene.targets],
            facecolors="none", edgecolors="#ffaf32", s=45,
        )
        ax.set(title=label, xlabel="Lateral position (mm)", aspect="equal")
        ax.invert_yaxis()
    axes[0].set_ylabel("Depth (mm)")
    figure.colorbar(mesh, ax=axes, label="Envelope relative to own peak (dB)")

    rf_axes = figure.add_subplot(grid[1, :])
    for label, recorded in zip(labels, channels, strict=True):
        times = recorded.times_s * 1e6
        take = (times >= gate_us[0]) & (times <= gate_us[1])
        trace = recorded.pressure[0, take, scene.n_elements // 2]
        amplitude = max(float(np.max(abs(trace))), np.finfo(np.float32).tiny)
        rf_axes.plot(times[take], trace / amplitude, label=label, linewidth=1.1)
    rf_axes.set(xlabel="Time (µs)", ylabel="Normalized RF", xlim=gate_us)
    rf_axes.legend(loc="upper right")
    figure.suptitle(title)
    figure.savefig(path, dpi=140)
