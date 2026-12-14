"""fNIRS maths on plain numpy arrays: no labels, no units, time on the first axis.

For a platform that keeps its recordings in its own arrays. The labelled steps in
processing.py (fill_samples, optical_density, concentrations) wrap these, so both give
the same numbers. Units are fixed: distances in mm, concentrations in µM.
"""

import numpy as np

from optopro import _cedalion as cedalion
import optopro._cedalion.nirs  # noqa: F401  (makes cedalion.nirs reachable)

from ..numerics import scholkmann_dpf


def fill_samples(values: np.ndarray, bad: np.ndarray, time: np.ndarray) -> np.ndarray:
    """values (time, ...) with the samples `bad` marks interpolated linearly in time from
    the usable ones around them (at the recording's ends, the nearest one). A series
    with no usable sample is left as it is, since there is no line to draw."""
    out = np.array(values, dtype=float)
    series = out.reshape(len(time), -1)  # a view: filling it fills out
    marks = np.asarray(bad, dtype=bool).reshape(len(time), -1)
    for i in np.flatnonzero(marks.any(0) & ~marks.all(0)):
        gone = marks[:, i]
        series[gone, i] = np.interp(time[gone], time[~gone], series[~gone, i])
    return out


def optical_density(intensity: np.ndarray) -> np.ndarray:
    """-ln(intensity / its mean over time), as cedalion.nirs.int2od, on (time, ...).
    Samples missing or at or below zero, which a logarithm cannot take, become NaN and
    are left out of the mean."""
    usable = np.where(intensity > 0, intensity, np.nan)
    return -np.log(usable / np.nanmean(usable, axis=0))


def concentrations(od: np.ndarray, wavelengths, distances_mm, age: float):
    """HbO and HbR concentration changes (µM) from optical density, by the modified
    Beer-Lambert law, as cedalion.nirs.od2conc: Prahl's extinction spectrum, inverted
    (pseudoinverse), over each wavelength's path, the source-detector distance times
    the differential pathlength factor for the subject's age (scholkmann_dpf).

    od: (..., wavelength), its last axis in the order of `wavelengths`.
    distances_mm: broadcast against od's other axes, e.g. one per channel.
    Returns (hbo, hbr), each shaped like od without its last axis.
    """
    extinction = cedalion.nirs.get_extinction_coefficients("prahl", wavelengths)
    inverse = np.linalg.pinv(extinction.pint.dequantify().values)  # (wavelength, chromo), mm M
    path = np.asarray(distances_mm, dtype=float)[..., None] * scholkmann_dpf(wavelengths, age)
    conc = (od / path) @ inverse * 1e6  # M -> µM
    chromo = list(extinction.chromo.values)
    return conc[..., chromo.index("HbO")], conc[..., chromo.index("HbR")]
