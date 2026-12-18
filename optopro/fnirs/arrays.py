"""fNIRS maths on plain numpy arrays: no labels, no units, time on the first axis.

For a platform that keeps its recordings in its own arrays. The labelled steps in
processing.py wrap these, so both give the same numbers. Units are fixed: distances in
mm, concentrations in µM, sampling rates and bands in Hz, windows in seconds.
"""

import warnings
from functools import cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, correlate, detrend, sosfiltfilt, welch

from ..constants import MOTION_WINDOWS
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


# --- motion -------------------------------------------------------------------------

TDDR_LOWPASS_HZ = 0.5  # the reference implementation's split; the motion is below it


def tddr(od, fs: float) -> np.ndarray:
    """od (time, ...) motion-corrected per series by temporal derivative distribution
    repair (Fishburn et al. 2019), as cedalion's tddr, which follows the reference
    implementation: the series' slow part (below 0.5 Hz) is rebuilt from its
    sample-to-sample changes, each weighted down the further it lies outside their
    robust spread (Tukey's biweight), and the fast part added back untouched. It
    repairs every sample, so a slow response shrinks along with the motion. A series
    with a missing sample, or a constant one, is returned as it is."""
    out = np.array(od, dtype=float)
    series = out.reshape(len(out), -1)  # a view: repairing it repairs out
    sos = butter(3, TDDR_LOWPASS_HZ / (fs / 2), "low", output="sos")
    for i in range(series.shape[1]):
        x = series[:, i]
        if np.all(np.isfinite(x)) and not np.allclose(x, x[0], rtol=1e-8, atol=1e-12):
            series[:, i] = _tddr(x, sos)
    return out


def _tddr(x: np.ndarray, sos) -> np.ndarray:
    mean = np.mean(x)
    x = x - mean
    low = sosfiltfilt(sos, x)
    high = x - low
    deriv = np.diff(low)
    w = np.ones(deriv.shape)
    mu, tolerance = np.inf, np.sqrt(np.finfo(float).eps)
    for _ in range(50):
        previous = mu
        mu = np.sum(w * deriv) / np.sum(w)
        deviation = np.abs(deriv - mu)
        sigma = 1.4826 * np.median(deviation)  # MAD as a standard deviation
        if sigma < 1e-10:
            return x + mean
        r = deviation / (sigma * 4.685)  # Tukey's tuning constant
        w = ((1 - r**2) * (r < 1)) ** 2
        if abs(mu - previous) < tolerance * max(abs(mu), abs(previous)):
            break
    rebuilt = np.cumsum(np.insert(w * (deriv - mu), 0, 0.0))
    return rebuilt - np.mean(rebuilt) + high + mean


def motion_windows(
    od,
    fs: float,
    t_motion_s: float = MOTION_WINDOWS["t_motion_s"],
    t_mask_s: float = MOTION_WINDOWS["t_mask_s"],
    stdev_thresh: float = MOTION_WINDOWS["stdev_thresh"],
    amp_thresh: float = MOTION_WINDOWS["amp_thresh"],
) -> np.ndarray:
    """od (time, ...) -> True where a series moves, as cedalion's id_motion (Homer3's
    hmR_MotionArtifactByChannel): a change within `t_motion_s` larger than
    `stdev_thresh` standard deviations of the series' sample-to-sample change, or than
    `amp_thresh`, widened by `t_mask_s` on each side."""
    od = np.asarray(od, dtype=float)
    reach, widen = int(np.round(t_motion_s * fs)), int(np.round(t_mask_s * fs))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-missing series
        limit = np.nanstd(np.diff(od, axis=0), axis=0) * stdev_thresh
    biggest = np.zeros_like(od)
    for k in range(1, reach + 1):
        change = np.zeros_like(od)
        change[: len(od) - k] = np.abs(od[k:] - od[:-k])
        biggest = np.fmax(biggest, change)  # a missing change is no motion
    found = ((biggest > limit) | (biggest > amp_thresh)).astype(int)
    kernel = np.ones(2 * widen + 1)
    return np.apply_along_axis(np.convolve, 0, found, kernel, "same") > 0


def repaired_inside(od, repaired, inside) -> np.ndarray:
    """od (time, ...) with `repaired`'s sample-to-sample changes where `inside` is True
    and its own elsewhere, added up again from the first sample: a jump inside is
    removed as the repair removes it; every change outside stays as measured, so where a
    window ends before a jump is back, the rest of its return stays: a level shift. A
    change from sample t-1 to t is inside when sample t is."""
    od, repaired = np.asarray(od, dtype=float), np.asarray(repaired, dtype=float)
    take = np.broadcast_to(inside, od.shape)[1:]
    change = np.where(take, np.diff(repaired, axis=0), np.diff(od, axis=0))
    return np.concatenate([od[:1], od[:1] + np.cumsum(change, axis=0)])


# --- quality ------------------------------------------------------------------------

THRESHOLDS = {"sci": 0.7, "psp": 0.05, "snr": 2.0, "cv": 0.15, "cardiac": 0.1}
"""Each quality measure's default cut-off: SCI (Pollonini 2014), PSP (Pollonini 2016, on
cedalion's scale, where a perfectly shared sinusoid scores 0.25), SNR over the whole
recording (Homer's and cedalion's 2), CV per window (lower is better), and the share of
power in the heartbeat band."""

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


def coupling_windows(n_samples: int, fs: float, window_s: float) -> tuple[np.ndarray, int]:
    """The SCI and PSP windows as cedalion cuts them: each window's first sample, and the
    width, ceil(window_s * fs) samples. Window k ends at sample k * width; cedalion's
    first window, sample 0 alone with the rest empty, is left out, and so are the samples
    after the last whole window. A recording with no whole window is one, all of it."""
    width = int(np.ceil(window_s * fs))
    count = (n_samples - 1) // width
    if count < 1:
        return np.array([0]), n_samples
    return np.arange(count) * width + 1, width


def freq_filter(values, fs: float, fmin: float, fmax: float, order: int = 4) -> np.ndarray:
    """values (time, ...) through a zero-phase Butterworth filter, forwards and backwards,
    cedalion's freq_filter exactly: a high-pass where fmax is 0, a low-pass where fmin is
    0, a band-pass otherwise (Hz)."""
    nyquist = fs / 2
    low, high = fmin / nyquist, fmax / nyquist
    if low == 0:
        sos = butter(order, high, "low", output="sos")
    elif high == 0:
        sos = butter(order, low, "high", output="sos")
    else:
        sos = butter(order, [low, high], "bandpass", output="sos")
    return sosfiltfilt(sos, values, axis=0)


def bandpass(values: np.ndarray, fs: float, band) -> np.ndarray:
    """values (time, ...) through freq_filter's 4th-order band-pass; a band reaching
    half the sampling rate becomes a high-pass from its lower edge, as cedalion's
    cardiac extraction does."""
    nyquist = fs / 2
    low, high = band
    if low >= nyquist:
        raise ValueError(f"a {fs:g} Hz recording cannot resolve the {low:g}-{high:g} Hz band")
    return freq_filter(values, fs, low, high if high < nyquist else 0)


def _coupling_cut(a, b, fs: float, window_s: float, band):
    """a and b (time, ...) as cedalion's sci and psp prepare them: the heartbeat band,
    each series z-scored over the whole recording, cut into coupling_windows. Returns
    (..., 2, window, sample), time last and contiguous as cedalion reduces it, and the
    width."""
    beat = np.ascontiguousarray(np.moveaxis(bandpass(np.stack([a, b], axis=-1), fs, band), 0, -1))
    beat = (beat - beat.mean(axis=-1, keepdims=True)) / beat.std(axis=-1, keepdims=True)
    starts, width = coupling_windows(beat.shape[-1], fs, window_s)
    cut = beat[..., starts[0] : starts[0] + len(starts) * width]
    return cut.reshape(*cut.shape[:-1], len(starts), width), width


def scalp_coupling(a, b, fs: float, window_s: float = 5, band=(0.5, 2.5)) -> np.ndarray:
    """Scalp-coupling index (Pollonini et al. 2014) of two wavelengths of the same
    channels, a and b (time, ...), per window: (window, ...). The correlation of their
    heartbeat, cedalion's sci exactly (see coupling_windows). A window where either is
    flat has no correlation: NaN, which fails."""
    cut, width = _coupling_cut(a, b, fs, window_s, band)
    centred = cut - cut.mean(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        sci = (centred[..., 0, :, :] * centred[..., 1, :, :]).sum(axis=-1) / width
        sci /= cut.std(axis=-1).prod(axis=-2)
    return np.moveaxis(sci, -1, 0)


def peak_spectral_power(a, b, fs: float, window_s: float = 5, band=(0.5, 2.5)) -> np.ndarray:
    """Peak spectral power (Pollonini et al. 2016) of two wavelengths of the same
    channels, a and b (time, ...), per window: (window, ...). How strong the heartbeat
    they share is: the peak of the power spectrum of their normalised, unbiased,
    Hamming-windowed cross-correlation, cedalion's psp exactly (see coupling_windows). A
    perfectly shared sinusoid scores 0.25 (MATLAB's one-sided scale would double it)."""
    cut, n = _coupling_cut(a, b, fs, window_s, band)
    lags = np.arange(-n + 1, n)
    hamming = np.hamming(len(lags))
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = n / np.sqrt(np.sum(np.power(cut, 2), axis=-1)).prod(axis=-2)
    corr = np.zeros((*scale.shape, len(lags)))
    for at in np.ndindex(scale.shape):  # one window of one series at a time, as cedalion
        lead, window = at[:-1], at[-1]
        corr[at] = correlate(cut[(*lead, 0, window)], cut[(*lead, 1, window)], "full")
    corr *= scale[..., None]
    corr /= n - np.abs(lags)
    corr *= hamming
    power = (np.abs(np.fft.rfft(corr, axis=-1)) ** 2) / np.sum(hamming) ** 2
    return np.moveaxis(np.max(power, axis=-1), -1, 0)


def signal_to_noise(values) -> np.ndarray:
    """Mean over standard deviation of each series' intensity over the whole recording,
    missing samples left out: (...), cedalion's snr (Homer's hmR_PruneChannels)."""
    series = np.ascontiguousarray(np.moveaxis(np.asarray(values, dtype=float), 0, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nanmean(series, axis=-1) / np.nanstd(series, axis=-1)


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
    """Where a quality measure fails its threshold, True: sci, psp and snr at or below it,
    as cedalion's masks (a value that is not a number fails); cardiac below it, cv above
    it."""
    if method in ("sci", "psp", "snr"):
        return np.logical_not(values > threshold)  # not ~: one value is a bool
    if method == "cardiac":
        return values < threshold
    if method == "cv":
        return values > threshold
    raise ValueError(f'method: "snr", "cv", "cardiac", "sci" or "psp", not {method!r}')


def fails(values, method: str, threshold: float, max_fraction: float = MAX_FRACTION):
    """Per-window values (window, ...) to a verdict (...): True where more than
    `max_fraction` of the windows fail (see failing)."""
    return failing(np.asarray(values), method, threshold).mean(axis=0) > max_fraction


def short_channel_regression(
    conc: np.ndarray,
    short: np.ndarray,
    *,
    fs: float | None = None,
    highpass_hz: float = 0.0,
    filter_order: int = 4,
):
    """The scalp signal regressed out of each long channel of conc (time, channel, chromo):
    every short channel, demeaned, is offered to a non-negative least squares fit of the
    demeaned long channel, and the fit is subtracted (optopro's SCR; cedalion has none).
    When `highpass_hz > 0` (which needs `fs`, in Hz), NNLS weights are fitted on high-passed
    traces (`freq_filter`) so slow drift does not bias the scalp weights, and the raw demeaned
    short channels weighted by those weights are subtracted from `conc` without altering
    low-frequency baseline content.
    short: True per short channel; those are returned unchanged. Returns (corrected,
    removed, active): removed, the share of each long channel's variance taken out, and
    active, how many short channels it drew on, each (channel, chromo), NaN and 0 on the
    short channels. With a high-pass, removed is the share of the high-passed variance, so
    it is not comparable with removed at highpass_hz=0."""
    from scipy.optimize import nnls

    if highpass_hz > 0 and fs is None:
        raise ValueError("highpass_hz needs fs, the sampling rate in Hz.")
    short = np.asarray(short, dtype=bool)
    corrected = np.array(conc, dtype=float)
    removed = np.full(conc.shape[1:], np.nan)
    active = np.zeros(conc.shape[1:], dtype=int)
    fit_src = (
        freq_filter(corrected, fs, highpass_hz, 0.0, filter_order) if highpass_hz > 0 else corrected
    )
    for k in range(conc.shape[2]):
        scalp_fit = fit_src[:, short, k]
        scalp_fit = scalp_fit - scalp_fit.mean(axis=0)
        scalp_raw = corrected[:, short, k]
        scalp_raw = scalp_raw - scalp_raw.mean(axis=0)
        for c in np.flatnonzero(~short):
            y_fit = fit_src[:, c, k]
            y_fit0 = y_fit - y_fit.mean()
            weights, _ = nnls(scalp_fit, y_fit0)
            fit = scalp_fit @ weights
            var_y = float(np.var(y_fit0))
            corrected[:, c, k] = corrected[:, c, k] - scalp_raw @ weights
            removed[c, k] = 1.0 - float(np.var(y_fit0 - fit)) / var_y if var_y > 0.0 else 0.0
            active[c, k] = int((weights > 0).sum())
    return corrected, removed, active


def glm(
    conc,
    time,
    events,
    short,
    tasks,
    scalp: str | None = "regressor",
    shape: str = "gaussian",
    before_s: float = 2.0,
    after_s: float | None = None,
    spacing_s: float = 2.0,
    width_s: float | None = None,
):
    """optopro's GLM on plain arrays: the same as the pipeline's
    o.filter("conc", o.suggest_filter(tasks)).glm(tasks), then statistics(beta=True); with
    scalp="scr", o.filter("conc", o.suggest_filter(tasks)).scr().glm(tasks).

    conc: (time, channel, chromo) HbO and HbR in µM, not yet high-passed: the GLM
        high-passes it itself, with the design's high-pass (design_highpass).
    events: (onset_s, duration_s, condition) rows, every block of the recording.
    short: True per short channel.
    scalp: how the scalp signal is removed: "regressor", the average of the short
        channels as a regressor; "scr", short_channel_regression after the high-pass,
        then no regressor; None, not at all.
    tasks: the conditions to model; the rest is the baseline.
    shape: the response's shape, "gaussian" (learnt from the data) or "gamma".
    before_s, after_s, spacing_s, width_s: optional timing overrides for the response
        basis (for "gaussian": pre-onset window, post-block tail, bump spacing, bump width).

    Returns a dict of numpy arrays over the long channels (`long`, their indices):
    value, se, df (task, channel, chromo): each task's block value, the fitted
    response's mean from 3 s after the onset to 3 s after the block minus the baseline
    before, in µM, its standard error and degrees of freedom; contrast_value, _se, _df
    (task, task, channel, chromo): the first task minus the second, NaN on the diagonal;
    reltime and model, model_se, measured (task, reltime, channel, chromo): the fitted
    response block-averaged, ±1 standard error, beside the data block-averaged minus
    the drift and scalp the fit estimated (NaN past a task's own window); and the
    settings it chose: highpass_hz, drift_hz, before_s, after_s, baseline_s, blocks (s per task)."""
    from .glm import glm_arrays

    return glm_arrays(
        conc,
        time,
        events,
        short,
        tasks,
        scalp,
        shape,
        before_s=before_s,
        after_s=after_s,
        spacing_s=spacing_s,
        width_s=width_s,
    )


def blocks(conc, time, events, short, tasks, scalp: str | None = "scr"):
    """SCR alone, tested across the blocks, on plain arrays: the same as the pipeline's
    o.filter("conc", o.suggest_filter(tasks, glm=False)).scr(), then
    statistics(task, beta=False) (one-sample against 0) or with compare=another task
    (Welch). scalp=None leaves out the SCR.

    conc, events, short, tasks: as glm's. conc is filtered here, from the design's
    high-pass to 0.5 Hz.

    Returns glm's keys without model and model_se, over the long channels (`long`):
    value, se, df (task, channel, chromo): the mean over the blocks of each block's
    value (block_means: its mean from 3 s after the onset to 3 s after the block, minus
    the mean over min(5 s, the task's rest) before), the standard error of that mean and
    n - 1, so value / se and df are ttest_1samp's t and degrees of freedom;
    contrast_value, _se, _df (task, task, channel, chromo): the first task minus the
    second, Welch's standard error and degrees of freedom, NaN on the diagonal; NaN
    where a task has fewer than 2 blocks inside the recording. reltime and measured
    (task, reltime, channel, chromo): the blocks averaged (block_average, from 2 s before
    the onset to 5 s after the block; NaN past a task's own window); highpass_hz,
    after_s, blocks (s per task), n_blocks (blocks tested per task)."""
    from .block import block_arrays

    return block_arrays(conc, time, events, short, tasks, scalp)


def block_average(conc, time, events, conditions, before_s: float = 2.0, after_s: float = 5.0):
    """Each condition's blocks averaged, on plain arrays: optopro's block_average (cedalion's
    to_epochs), the same as the pipeline's block averages with SCR or without a method.

    conc: (time, channel, chromo) HbO and HbR in µM, every channel. events: (onset_s,
    duration_s, condition) rows. Each condition's window runs from `before_s` before its
    onsets to `after_s` after its median block, every block baselined by its own mean
    before the onset; blocks whose window leaves the recording are left out.

    Returns a dict: reltime (s from the onset); mean (condition, reltime, channel, chromo),
    NaN past a condition's own window and for a condition without a usable block; n_used
    (blocks averaged per condition); blocks (s per condition)."""
    from .block import block_average_arrays

    return block_average_arrays(conc, time, events, conditions, before_s, after_s)
