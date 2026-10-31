# Reference CPU comparison

The run completed **21 matched cases** across six groups and a separate j-Wave
density-gradient check. It used j-Wave 0.2.1 with JAX 0.4.38 for one solver,
k-Wave Python 0.6.2 for the other, and Zea 0.1.6 with JAX 0.10.2 to reconstruct
both sets of recordings.

| Experiment | Observation |
| --- | --- |
| Single target | Both solvers picked the 16.257 µs echo sample and reconstructed the same peak at (0.96, 12.00) mm. The target was 0.36 mm from that pixel. The zero-lag RF correlation was 0.999979. |
| Two targets | Both solvers merged the 0.8 mm lateral pair and resolved the 1.6 mm and 3.2 mm lateral pairs and the 0.8 mm axial pair. For the two resolved lateral pairs they ranked opposite peaks first. Both matched peaks passed the same resolution test. |
| RF noise | Four of the five cases had identical peak positions. At 10 dB the peaks differed by one 0.12 mm image pixel. |
| Sound speed | Both solvers gave the same peak positions across the sweep. The peak depth shifted from 11.28 to 12.72 mm as the assumed speed rose from 1450 to 1630 m/s. |
| Aperture and angles | With one broadside transmit, moving from 9 to 25 elements reduced lateral FWHM from 3.29 to 2.10 mm in k-Wave Python and from 3.27 to 2.10 mm in j-Wave. For the three-angle case, both measured about 2.05 mm. |
| Grid resolution | The three tested grid spacings gave the same reconstructed peak in both solvers at each spacing. Zero-lag RF correlation ranged from 0.999904 to 0.999994. |
| j-Wave density gradient | Autodiff and central differences agreed within 0.028% at the three tested step sizes. |

The comparisons use synthetic 2D acquisitions with the same physical settings
and the same Zea beamforming for both solvers. Noise uses one shared seed per
SNR. Raw outputs and per-case plots can be reproduced with the [run commands](README.md#install-and-run).

## Differentiable sound-speed calibration

The CPU run completed ten fits starting at 1440 m/s. One reflector provided
the focal-power objective and a second reflector was held out of the fit.
Both solvers used Zea time-of-flight correction and the same reconstruction.

| Case | Simulated speed (m/s) | k-Wave fit (m/s) | j-Wave fit (m/s) | Held-out error before fitting |
| --- | ---: | ---: | ---: | ---: |
| Clean, slower medium | 1480 | 1485.6 | 1485.7 | 0.49 mm |
| Clean, reference medium | 1540 | 1545.1 | 1545.1 | 1.11 mm |
| Clean, faster medium | 1600 | 1606.5 | 1606.5 | 1.60 mm |
| 10 dB RF SNR | 1540 | 1548.7 | 1548.7 | 1.11 mm |
| 0 dB RF SNR | 1540 | 1549.0 | 1549.0 | 1.11 mm |

After fitting, the held-out peak landed on the target pixel in every case
on the 0.12 mm reconstruction grid. In the clean cases the speed error was
5.1–6.5 m/s, rising to 9.0 m/s at 0 dB SNR for the chosen noise seed.
The Zea autodiff gradient agreed with a central difference to within 2.2% at
the checked trial speed. The 0 dB k-Wave case used the bounded scalar fallback.
