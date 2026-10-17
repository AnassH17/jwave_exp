# j-Wave experiments

This project compares the j-Wave and k-Wave Python time-domain solvers for 2D
pulse-echo ultrasound. It reuses the scenes, transmit pulses, Zea file format,
and image reconstruction of the sibling `kwave_python_experiments` project.
The comparison covers both raw channel data and reconstructed images.

## Install and run

Keep this repo next to `kwave_python_experiments`. The comparison process
uses the sibling Python package and its experiment configurations. The j-Wave
worker has its own environment because j-Wave 0.2.1 requires JAX 0.4.x through
jaxdf. The shared reconstruction runs in the comparison environment.

From this directory, using Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ../kwave_python_experiments -e '.[test]'
python3.11 -m venv .venv-jwave
.venv-jwave/bin/python -m pip install -r requirements-jwave.txt

.venv/bin/python -m jwave_experiments 01_point_target
.venv/bin/python -m jwave_experiments all
.venv/bin/python -m jwave_experiments gradient
.venv/bin/python -m pytest -q
```

Pass `--jwave-python` to use an existing compatible worker environment.
`--kwave-configs` points to the shared experiment configurations and
`--out` selects the output directory. A fresh k-Wave installation may
download platform binaries on first import.

## Experiments

| Experiment | Cases | What is compared |
| --- | ---: | --- |
| `01_point_target` | 1 | RF, echo time, peak location, and point-spread widths |
| `02_two_targets` | 4 | Resolved peaks at lateral and axial separations |
| `03_noise` | 5 | Localization as full-record RF SNR changes from clean to −10 dB |
| `04_sound_speed` | 5 | Depth bias versus the assumed speed in reconstruction |
| `05_probe_and_transmits` | 3 | Aperture width and three-angle compounding |
| `06_grid_resolution` | 3 | Solver agreement at grid spacings of 0.30, 0.20, and 0.15 mm |
| `gradient` | 1 | j-Wave autodiff of echo energy with respect to target density, checked against three finite-difference steps |

The matched cases share the scene, transmits, sensor order, grid spacing,
sample interval, and acquisition duration. Both solvers subtract a homogeneous
reference recording before Zea reconstructs the first RF frame. Noise cases use
the same random seed and independently scale the noise to the requested SNR.
Geometric echo timing uses the clean recordings.

## Read the output

Each case saves `comparison.json` and `comparison.png`. The `kwave/` and
`jwave/` subfolders contain the corresponding Zea HDF5 acquisition and the
linear image envelope with its axes. Each experiment has a `summary.json`.
The j-Wave-only gradient check writes `07_jwave_gradient/summary.json`.

A positive RF lag means that j-Wave's trace occurs later. The lag search spans
at most a carrier period and reports signed correlation at the selected lag.
Correlation here is cosine similarity without mean subtraction.
Image metrics use the original reconstructed grids. The plotted RF traces and
images scale each output to its own peak. The JSON reports the gated RF RMS
ratio separately. Simulation durations include any compilation and are reused
for cases that share an acquisition.

See the [j-Wave source and examples](https://github.com/ucl-bug/jwave),
[k-Wave Python documentation](https://k-wave-python.readthedocs.io/en/latest/),
and [Zea file format](https://zea.readthedocs.io/en/latest/data-acquisition.html).

See the [reference CPU comparison](RESULTS.md) for measured results.

## Differentiable sound-speed calibration

```bash
.venv/bin/python -m jwave_experiments sos
```

The `sos` study fits one homogeneous sound speed from a known calibration
reflector. Both solvers simulate a second reflector, which is held out of the
fit and used to measure localization error before and after calibration.
The study covers three true speeds and two noisy versions of the 1540 m/s
acquisition for each solver.

Zea demodulates the RF, applies differentiable time-of-flight correction and
IQ phase rotation, and aligns the receive channels. The objective maximizes
the coherent IQ power at the calibration location. A coarse speed grid selects
a basin, which a gradient-based optimizer refines using JAX autodiff.
A bounded scalar search handles gradient line-search stalls. The report
compares that derivative with a central difference. This setup estimates one
global speed from a known point in a synthetic scene. See the [Zea autofocusing tutorial](https://zea.readthedocs.io/en/latest/notebooks/pipeline/dbua_example.html).

Results are saved under `results/08_zea_sound_speed/` as before-and-after
images, loss curves, NumPy arrays, and JSON metrics. Use `--sos-config` to
change the cases or search bounds. The study uses temporary Zea acquisitions
for reconstruction.
