"""fNIRS maths on plain numpy arrays: no labels, no units, time on the first axis.

For a platform that keeps its recordings in its own arrays. The labelled steps in
processing.py wrap these, so both give the same numbers. Units are fixed: distances in
mm, concentrations in µM, sampling rates and bands in Hz, windows in seconds.
"""

from functools import cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, fftconvolve, sosfiltfilt, welch

from ..numerics import scholkmann_dpf
from .cardiac_band import CARDIAC_BAND, CardiacBand, ChannelFit, cardiac_band  # noqa: F401

PRAHL = Path(__file__).resolve().parents[1] / "_cedalion" / "data" / "prahl_absorption_spectrum.tsv"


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


@cache
def _prahl() -> np.ndarray:
    return np.loadtxt(PRAHL, comments="#")


def extinction(wavelengths) -> np.ndarray:
    """Molar extinction coefficients of HbO and HbR, (2, wavelength) in 1/(mm M), from
    Prahl's tabulated spectrum (250-1000 nm, compiled by Scott Prahl; as cedalion's
    get_extinction_coefficients): interpolated linearly, natural-log based. A wavelength
    outside the table is refused rather than extrapolated."""
    table = _prahl()
    wavelengths = np.asarray(wavelengths, dtype=float)
    outside = wavelengths[(wavelengths < table[0, 0]) | (wavelengths > table[-1, 0])]
    if outside.size:
        raise ValueError(
            f"wavelength(s) {', '.join(f'{w:g}' for w in outside)} nm outside Prahl's "
            f"spectrum ({table[0, 0]:g}-{table[-1, 0]:g} nm)"
        )
    # the table is in 1/(cm M), decadic; scaled before interpolating, as cedalion does
    scaled = np.log(10) * table[:, 1:] / 10
    return np.array([np.interp(wavelengths, table[:, 0], scaled[:, i]) for i in (0, 1)])


def concentrations(od: np.ndarray, wavelengths, distances_mm, age: float):
    """HbO and HbR concentration changes (µM) from optical density, by the modified
    Beer-Lambert law, as cedalion.nirs.od2conc: Prahl's extinction spectrum, inverted
    (pseudoinverse), over each wavelength's path, the source-detector distance times
    the differential pathlength factor for the subject's age (scholkmann_dpf).

    od: (..., wavelength), its last axis in the order of `wavelengths`.
    distances_mm: broadcast against od's other axes, e.g. one per channel.
    Returns (hbo, hbr), each shaped like od without its last axis.
    """
    inverse = np.linalg.pinv(extinction(wavelengths))  # (wavelength, HbO/HbR), mm M
    path = np.asarray(distances_mm, dtype=float)[..., None] * scholkmann_dpf(wavelengths, age)
    conc = (od / path) @ inverse * 1e6  # M -> µM
    return conc[..., 0], conc[..., 1]


# --- sanity -------------------------------------------------------------------------

SANITY = {"flat_cv": 0.001, "max_gap_s": 1.0, "max_fraction": 0.05}
"""Default limits. Flat: a detrended spread under 0.1% of the channel's level (healthy
raw channels sit at 0.01-0.1, a dead one jittering around its offset below 1e-5).
Interpolable: every unusable stretch shorter than 1 s and under 5% of the recording
unusable, both strict."""


def subtract_background(values, background):
    """Light with the background (ambient light, read with the source off) subtracted,
    sample by sample: ambient light changes when a door opens or a screen flickers,
    which a constant would miss. Plain arithmetic, so numpy and labelled arrays alike.
    Where the background is as bright as a channel's light the difference reaches zero
    or below: those samples are `unusable`, to fill or to drop the channel by."""
    return values - background


def unusable(values) -> np.ndarray:
    """True where a sample cannot be used: missing, or at or below zero (no light, which
    optical density, a logarithm, cannot take)."""
    values = np.asarray(values, dtype=float)
    return np.isnan(values) | (values <= 0)


def runs(marks) -> tuple[np.ndarray, np.ndarray]:
    """Start index and length of each stretch of consecutive True in a 1-D array."""
    padded = np.concatenate(([False], np.asarray(marks, dtype=bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return edges[0::2], edges[1::2] - edges[0::2]


def flatness(values) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """values (time, ...) -> mean, std and coefficient of variation, each (...), over the
    measured (not missing) samples. The CV is of the linearly detrended signal, so a
    channel that only drifts still reads as flat; missing samples take the mean for the
    detrend only. A zero mean or nothing measured: CV inf (a dead channel, not a flat
    one), mean and std 0."""
    values = np.asarray(values, dtype=float)
    series = values.reshape(len(values), -1).T
    out = np.zeros((3, len(series)))
    for i, signal in enumerate(series):
        missing = np.isnan(signal)
        finite = signal[~missing]
        mean = float(np.mean(finite)) if finite.size else 0.0
        std = float(np.std(finite)) if finite.size else 0.0
        cv = float("inf")
        if mean != 0:
            # scipy's detrend raises spurious FPU flags at some lengths (np.ones(2737));
            # ignored here, and the result checked instead
            with np.errstate(all="ignore"):
                detrended = detrend(np.where(missing, mean, signal))
            if not np.all(np.isfinite(detrended)):
                raise ValueError("detrend produced non-finite values")
            cv = abs(float(np.std(detrended)) / mean)
        out[:, i] = mean, std, cv
    return tuple(o.reshape(values.shape[1:]) for o in out)


def flat(std, cv, min_cv: float = SANITY["flat_cv"]) -> np.ndarray:
    """True where a channel has no signal of its own: no spread at all, or a CV (from
    `flatness`) under `min_cv`."""
    return (np.asarray(std) == 0) | (np.asarray(cv) < min_cv)


def interpolable(
    longest_s,
    share,
    max_gap_s: float = SANITY["max_gap_s"],
    max_fraction: float = SANITY["max_fraction"],
) -> np.ndarray:
    """True where a channel's unusable samples are worth filling: its longest unusable
    stretch (seconds) and their share of the recording both under the limits."""
    return (np.asarray(longest_s) < max_gap_s) & (np.asarray(share) < max_fraction)


# --- quality ------------------------------------------------------------------------

THRESHOLDS = {"sci": 0.7, "psp": 0.05, "snr": 20.0, "cv": 0.15, "cardiac": 0.1}
"""Each quality measure's default cut-off: SCI (Pollonini 2014), PSP (Pollonini 2016, on
this module's scale, where a perfectly shared sinusoid scores 0.25), SNR per window,
CV per window (lower is better), and the share of power in the heartbeat band."""

MAX_FRACTION = 0.3
"""A channel fails a windowed measure when more than this share of its windows fail."""


def window_width(fs: float, window_s: float, min_samples: int = 1) -> int:
    """Samples in a window of `window_s` seconds at `fs` Hz, at least `min_samples`."""
    return max(int(round(window_s * fs)), min_samples)


def windows(values: np.ndarray, fs: float, window_s: float, min_samples: int = 1) -> np.ndarray:
    """values (time, ...) as (window, sample, ...): whole, non-overlapping windows from
    the first sample, the incomplete one at the end left out. A recording shorter than
    two windows is one window, the whole of it, so a pass-rate rule still has something
    to judge."""
    width = window_width(fs, window_s, min_samples)
    count = len(values) // width
    if count < 2:
        return values[None]
    return values[: count * width].reshape(count, width, *values.shape[1:])


def bandpass(values: np.ndarray, fs: float, band) -> np.ndarray:
    """values (time, ...) through a zero-phase 4th-order Butterworth band-pass, as
    cedalion.sigproc.frequency.freq_filter; a band reaching half the sampling rate
    becomes a high-pass from its lower edge, as cedalion's cardiac extraction does."""
    nyquist = fs / 2
    low, high = band
    if low >= nyquist:
        raise ValueError(f"a {fs:g} Hz recording cannot resolve the {low:g}-{high:g} Hz band")
    if high < nyquist:
        sos = butter(4, [low / nyquist, high / nyquist], "bandpass", output="sos")
    else:
        sos = butter(4, low / nyquist, "high", output="sos")
    return sosfiltfilt(sos, values, axis=0)


def scalp_coupling(a, b, fs: float, window_s: float = 5, band=(0.5, 2.5)) -> np.ndarray:
    """Scalp-coupling index (Pollonini et al. 2014) of two wavelengths of the same
    channels, a and b (time, ...), per window: (window, ...). The correlation of their
    heartbeat, the recording filtered to `band` once, then cut into windows. A window
    where either is flat has no shared heartbeat and scores 0."""
    both = windows(bandpass(np.stack([a, b], axis=-1), fs, band), fs, window_s)
    centred = both - both.mean(axis=1, keepdims=True)
    product = centred.prod(axis=-1).mean(axis=1)
    spread = centred.std(axis=1).prod(axis=-1)
    return np.divide(product, spread, out=np.zeros_like(product), where=spread > 0)


def peak_spectral_power(a, b, fs: float, window_s: float = 5, band=(0.5, 2.5)) -> np.ndarray:
    """Peak spectral power (Pollonini et al. 2016) of two wavelengths of the same
    channels, a and b (time, ...), per window: (window, ...). How strong the heartbeat
    they share is: the peak of the power spectrum of their normalised, unbiased,
    Hamming-windowed cross-correlation, as cedalion.sigproc.quality.psp computes it. A
    perfectly shared sinusoid scores 0.25 (MATLAB's one-sided scale would double it)."""
    both = bandpass(np.stack([a, b], axis=-1), fs, band)
    both = (both - both.mean(axis=0)) / both.std(axis=0)
    cut = np.moveaxis(windows(both, fs, window_s), 1, -1)  # (window, ..., 2, sample)
    first, second = cut[..., 0, :], cut[..., 1, :]
    n = first.shape[-1]
    energy = np.sqrt((first**2).sum(-1) * (second**2).sum(-1))
    corr = fftconvolve(first, second[..., ::-1], mode="full", axes=-1)
    lags = np.arange(-(n - 1), n)
    hamming = np.hamming(2 * n - 1)
    corr = corr * np.divide(n, energy, out=np.zeros_like(energy), where=energy > 0)[..., None]
    corr = corr / (n - np.abs(lags)) * hamming
    return (np.abs(np.fft.rfft(corr, axis=-1)) ** 2 / hamming.sum() ** 2).max(axis=-1)


def signal_to_noise(values, fs: float, window_s: float = 10) -> np.ndarray:
    """Mean over standard deviation of the intensity per window: (window, ...); 0 where
    a window is flat."""
    cut = windows(values, fs, window_s)
    std = cut.std(axis=1)
    return np.divide(cut.mean(axis=1), std, out=np.zeros_like(std), where=std > 0)


def coefficient_of_variation(values, fs: float, window_s: float = 30) -> np.ndarray:
    """Baseline stability per window: the standard deviation of the linearly detrended
    intensity in the window over the intensity's mean, (window, ...). Windows of at
    least 64 samples. A channel whose mean is zero has unbounded variation: inf."""
    mean = np.abs(values.mean(axis=0))
    spread = windows(detrend(values, axis=0), fs, window_s, min_samples=64).std(axis=1)
    return np.divide(spread, mean, out=np.full_like(spread, np.inf), where=mean > 0)


def cardiac_power(values, fs: float, band=(0.5, 2.5), window_s: float | None = None):
    """The share of the power (Welch, 4 s segments) inside the heartbeat band: (...), or
    per window (window, ...) with `window_s`. A fixed band, not one estimated per
    recording, so the same pulse gives the same share in every subject. NaN where there
    is no power at all, which is not a share of zero."""
    cut = values if window_s is None else windows(values, fs, window_s)
    at = 0 if window_s is None else 1
    freqs, power = welch(cut, fs=fs, nperseg=min(cut.shape[at], int(4 * fs)), axis=at)
    power = np.moveaxis(power, at, -1)
    inside = (freqs >= band[0]) & (freqs <= band[1])
    total = power.sum(-1)
    return np.divide(
        power[..., inside].sum(-1), total, out=np.full_like(total, np.nan), where=total > 0
    )


def failing(values, method: str, threshold: float):
    """Where a quality measure fails its threshold, True: snr, psp and cardiac below it,
    cv above it, sci at or below it (a value that is not a number fails)."""
    if method in ("snr", "psp", "cardiac"):
        return values < threshold
    if method == "cv":
        return values > threshold
    if method == "sci":
        return ~(values > threshold)
    raise ValueError(f'method: "snr", "cv", "cardiac", "sci" or "psp", not {method!r}')


def fails(values, method: str, threshold: float, max_fraction: float = MAX_FRACTION):
    """Per-window values (window, ...) to a verdict (...): True where more than
    `max_fraction` of the windows fail (see failing)."""
    return failing(np.asarray(values), method, threshold).mean(axis=0) > max_fraction
