"""The cardiac band of one recording, estimated from every usable channel's pulse.

SCI and PSP ask whether two wavelengths agree inside the cardiac band, so a wrong band
quietly invalidates both. A fixed 0.5-2.5 Hz admits respiration at the bottom and the
second harmonic at the top; estimating it per recording narrows it to the pulse that is
there. Numbers only, no verdict: `n_fits_ok`, the per-channel R² and the prominence are
kept so a caller can judge how far to trust the band.

The steps, per channel and then across them:
  1. a flattened spectrum (Welch, smoothed, in dB, minus a polynomial background), so a
     single prominence value finds the pulse on channels of very different power;
  2. the strongest peak in the coarse range, halved when it is the harmonic of a real
     fundamental; their median sets the anchor window all channels must agree on;
  3. a Gaussian (MATLAB's gauss1) fitted to the most prominent peak in that window,
     then re-fitted wider so a truncated peak does not come out too narrow;
  4. the median centre and bandwidth over the accepted channels; at least
     `min_bandwidth_hz` wide, clamped to the search range.

Ported from the optolytics platform (cardiac.band), itself from v1
`heartbeat_band.estimate_heartbeat_band_matrix`. Bandwidth convention as Guglielmini,
Chen & Wolf (Neurophotonics 2026): FW10M by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths, savgol_filter, welch

CARDIAC_BAND = {
    "fallback_low_hz": 0.5,  # the population band, used when the estimate is not
    "fallback_high_hz": 2.5,  # possible; 2.5 Hz covers heart rates to 150 BPM
    "search_low_hz": 0.7,  # outer bound on the band, 42-180 BPM
    "search_high_hz": 3.0,
    "coarse_low_hz": 0.7,  # where step 2 looks; lower at the top than the search range
    "coarse_high_hz": 2.5,  # so the anchor cannot start on a harmonic it cannot halve
    "halfcheck_enabled": True,
    "halfcheck_min_ratio": 0.30,  # power at f0/2, linear fraction of f0's, to prefer it
    "anchor_margin": 0.20,  # anchor window half-width, fraction of the median anchor
    "anchor_min_half_width_hz": 0.40,  # ... at least this
    "anchor_min_hz": 0.6,  # hard clamps on the anchor window
    "anchor_max_hz": 2.5,
    "fit_margin": 0.40,  # wide re-fit window, fraction of the selected centre
    "peak_prominence_db": 0.5,
    "fallback_prominence_db": 0.25,  # only when nothing reaches the strict prominence
    "r_squared_min": 0.5,  # below it the wide re-fit is rejected
    "bw_method": "FW10M",
    "min_bandwidth_hz": 0.3,  # a pulse is never that steady; narrower bands ring
    "min_channels": 4,  # fewer usable channels: the fallback band
}
"""Default settings. A heartbeat that fits to a sharper peak than `min_bandwidth_hz`
still varies beat to beat, and SCI and PSP in a narrower band see mostly the filter's
own ringing (one recording: a 0.02 Hz band flagged 48 channels, 0.3 Hz 27, 0.6 Hz 3)."""

BW_METHODS = ("FWHM", "FWQM", "FW10M", "10dB", "20dB")
EXCLUDED = "excluded by the channel mask"

# The algorithm itself, not settings: changing one changes what is computed.
MIN_FREQ_HZ = 0.1  # below is drift, which would dominate the background fit
NPERSEG_MIN, NPERSEG_MAX, SEGMENTS_TARGET = 256, 4096, 4.5
SG_POLY_ORDER, SG_FRAME_FRACTION = 3, 0.05
BACKGROUND_POLY_DEGREE = 3
MIN_SPECTRUM_BINS = 8
HALF_FREQ_TOLERANCE = 0.15  # look for f0/2 within ±15%
FIT_WINDOW_FACTOR = 2.0  # fit over twice the half-width, so the fit sees the shoulders
MIN_FIT_POINTS = 6  # three free parameters need more than three points
MAX_FIT_EVALUATIONS = 5000
_EPS = float(np.finfo(float).eps)


@dataclass(frozen=True, slots=True)
class ChannelFit:
    """One channel's cardiac peak, Gaussian-fitted in the flattened spectrum."""

    index: int
    fit_ok: bool
    error: str = ""

    center_hz: float = float("nan")
    """Fitted peak centre, the channel's estimate of heart rate in Hz."""

    power: float = float("nan")
    prominence_db: float = float("nan")
    width_c: float = float("nan")
    """Gaussian width parameter, from which every bandwidth below is derived."""

    r_squared: float = float("nan")
    bandwidths_hz: dict[str, float] = field(default_factory=dict)
    """Keyed by `BW_METHODS`. Empty when the fit failed."""

    source: str = ""
    """Which attempt produced it: `wide_strict`, `anchor_fallback`, and so on. A band
    built mostly from fallback fits deserves less confidence than one from strict fits."""


@dataclass(frozen=True, slots=True)
class CardiacBand:
    """The band, how it was reached, and whether it was estimated at all."""

    low_hz: float
    high_hz: float

    estimated: bool
    """False when the fallback band is in force: usable, but a population default
    rather than this subject's pulse."""

    reason: str = ""
    """Why the fallback was used. Empty when `estimated`."""

    center_hz: float = float("nan")
    bandwidth_hz: float = float("nan")
    """The estimated width, before the `min_bandwidth_hz` floor."""
    bw_method: str = "FW10M"

    n_channels: int = 0
    n_considered: int = 0
    """Channels offered to the estimator, after the mask."""

    n_fits_ok: int = 0
    halfcheck_count: int = 0
    """Channels whose anchor the harmonic guard halved. Many on a slow pulse is the
    guard working; many on a fast one suggests it misfires."""

    anchor_hz: float = float("nan")
    anchor_low_hz: float = float("nan")
    anchor_high_hz: float = float("nan")
    channels: tuple[ChannelFit, ...] = ()

    median_prominence_db: float = float("nan")
    """How far the accepted peaks stood above their surroundings. Neither `estimated`
    nor `n_fits_ok` says whether a pulse was there: white noise has peaks, a Gaussian
    fits them, and every channel is accepted. Not calibrated, so no threshold: white
    noise ~1.8 dB, a synthetic pulse ~137 dB, a real recording 3.3 dB at a correct
    72 BPM. Calibrate on real recordings before gating on it."""

    median_r_squared: float = float("nan")
    """Reported for provenance, not confidence: a clean pulse scores worse (~ -0.02)
    than noise (~0.40), as a sharp peak fits a Gaussian over a wide window poorly."""


def cardiac_band(od, fs: float, use=None, **settings) -> CardiacBand:
    """The cardiac band of a recording, from optical density `(time, channel)`.

    `use`: which channels to consider (booleans per channel; all by default). Short
    channels are worth keeping: they see the same pulse, often more strongly. Raw
    intensity is refused: the flattening is scale-sensitive, so it gives a plausible
    but different band (72.3 BPM read as 66.2 BPM on a reference recording).
    `settings` override `CARDIAC_BAND`."""
    unknown = set(settings) - set(CARDIAC_BAND)
    if unknown:
        raise TypeError(f"unknown cardiac_band setting(s): {', '.join(sorted(unknown))}")
    s = {**CARDIAC_BAND, **settings}
    if s["bw_method"] not in BW_METHODS:
        raise ValueError(f"bw_method must be one of {BW_METHODS}, not {s['bw_method']!r}")

    od = np.asarray(od, dtype=float)
    finite = od[np.isfinite(od)]
    # OD is measured against each channel's own mean, so it is negative somewhere unless
    # the channel is flat (then zero): strictly positive everywhere cannot be OD.
    if finite.size and bool(np.all(finite > 0)):
        raise ValueError(
            "cardiac_band needs optical density, but every sample is positive, which "
            "means this is raw amplitude"
        )
    n_channels = od.shape[1]
    use = np.ones(n_channels, bool) if use is None else np.asarray(use, bool)
    considered = [i for i in range(n_channels) if use[i]]

    def fallback(reason: str, **extra) -> CardiacBand:
        return CardiacBand(
            low_hz=s["fallback_low_hz"],
            high_hz=s["fallback_high_hz"],
            estimated=False,
            reason=reason,
            bw_method=s["bw_method"],
            n_channels=n_channels,
            n_considered=len(considered),
            **extra,
        )

    if len(considered) < s["min_channels"]:
        return fallback(f"only {len(considered)} usable channel(s), need {s['min_channels']}")

    spectra, anchors = {}, {}
    for i in considered:
        spectrum = _flat_spectrum(od[:, i], fs)
        anchor = None if spectrum is None else _coarse_anchor(*spectrum, s)
        if anchor is not None:
            spectra[i], anchors[i] = spectrum, anchor
    if not anchors:
        return fallback("no channel produced a cardiac anchor")

    anchor_hz = float(np.median([a[0] for a in anchors.values()]))
    anchor_low, anchor_high = _anchor_window(anchor_hz, s)
    fits = []
    for i in range(n_channels):
        if not use[i]:
            fits.append(ChannelFit(index=i, fit_ok=False, error=EXCLUDED))
        elif i not in spectra:
            fits.append(ChannelFit(index=i, fit_ok=False, error="no usable spectrum"))
        else:
            fits.append(_channel_fit(i, *spectra[i], anchor_low, anchor_high, s))
    accepted = [f for f in fits if f.fit_ok]
    anchoring = {
        "channels": tuple(fits),
        "halfcheck_count": sum(1 for a in anchors.values() if a[1]),
        "anchor_hz": anchor_hz,
        "anchor_low_hz": anchor_low,
        "anchor_high_hz": anchor_high,
    }
    if not accepted:
        return fallback("no channel fit survived the anchor window", **anchoring)

    centre = float(np.median([f.center_hz for f in accepted]))
    bandwidth = float(np.median([f.bandwidths_hz[s["bw_method"]] for f in accepted]))
    width = max(bandwidth, s["min_bandwidth_hz"])
    return CardiacBand(
        # clamped to the search range: half a wide band below the centre can reach
        # respiration, which SCI would then report as scalp coupling
        low_hz=max(s["search_low_hz"], centre - width / 2.0),
        high_hz=min(s["search_high_hz"], centre + width / 2.0),
        estimated=True,
        center_hz=centre,
        bandwidth_hz=bandwidth,
        bw_method=s["bw_method"],
        n_channels=n_channels,
        n_considered=len(considered),
        n_fits_ok=len(accepted),
        median_prominence_db=float(np.median([f.prominence_db for f in accepted])),
        median_r_squared=float(np.median([f.r_squared for f in accepted])),
        **anchoring,
    )


def welch_segments(n_samples: int) -> tuple[int, int, int]:
    """`(nperseg, noverlap, nfft)`: about 4.5 segments, so resolution follows length.
    Clamped to `n_samples` here rather than by scipy, which would warn."""
    nperseg = min(max(NPERSEG_MIN, int(np.floor(n_samples / SEGMENTS_TARGET))), NPERSEG_MAX)
    nperseg = min(nperseg, n_samples)
    nfft = max(NPERSEG_MIN, int(2 ** np.ceil(np.log2(nperseg))))
    return nperseg, nperseg // 2, nfft


def _flat_spectrum(signal, fs: float):
    """`(freq, flat_db, bin_hz)`, or None for a channel too short or with a missing
    sample (a NaN makes the whole flattened spectrum NaN, and argmax then anchors it at
    the lowest frequency, dragging the median)."""
    if signal.size < MIN_SPECTRUM_BINS or not np.all(np.isfinite(signal)):
        return None
    nperseg, noverlap, nfft = welch_segments(signal.size)
    freq, power = welch(
        signal,
        fs=fs,
        window="hamming",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend="constant",
        scaling="density",
    )
    keep = freq >= MIN_FREQ_HZ
    freq, power = freq[keep], power[keep]
    if freq.size < MIN_SPECTRUM_BINS:
        return None
    frame = max(int(round(power.size * SG_FRAME_FRACTION)), 5)
    frame += int(frame % 2 == 0)  # odd, and longer than the polynomial order
    if frame <= SG_POLY_ORDER:
        frame = SG_POLY_ORDER + 2
        frame += int(frame % 2 == 0)
    smoothed = savgol_filter(
        np.maximum(power, _EPS), window_length=frame, polyorder=SG_POLY_ORDER, mode="interp"
    )
    power_db = 10.0 * np.log10(np.maximum(smoothed, _EPS))
    background = np.polyval(np.polyfit(freq, power_db, deg=BACKGROUND_POLY_DEGREE), freq)
    return freq, power_db - background, float(freq[1] - freq[0])


def _coarse_anchor(freq, flat, bin_hz, s):
    """`(freq_hz, halved)`: the strongest peak in the coarse range, or its fundamental
    when there is real power at half of it (at 55 BPM the harmonic can be the taller)."""
    low, high = s["coarse_low_hz"], s["coarse_high_hz"]
    in_range = (freq >= low) & (freq <= high)
    if not np.any(in_range):
        return None
    peak = int(np.argmax(flat[in_range]))
    raw_freq = float(freq[in_range][peak])
    raw_db = float(flat[in_range][peak])
    # below the midpoint, f0/2 would be outside any plausible heart rate
    if not s["halfcheck_enabled"] or raw_freq <= (low + high) / 2.0:
        return raw_freq, False
    half = raw_freq / 2.0
    near_half = (freq >= half - HALF_FREQ_TOLERANCE * half) & (
        freq <= half + HALF_FREQ_TOLERANCE * half
    )
    if not np.any(near_half):
        return raw_freq, False
    half_db = float(np.max(flat[near_half]))
    # compared in linear power: the ratio is a factor, not a dB difference
    if 10.0 ** (half_db / 10.0) < s["halfcheck_min_ratio"] * 10.0 ** (raw_db / 10.0):
        return raw_freq, False
    return float(freq[near_half][int(np.argmax(flat[near_half]))]), True


def _anchor_window(centre_hz: float, s) -> tuple[float, float]:
    """±margin around the median anchor, at least ± the absolute floor (±20% of 0.8 Hz
    is narrower than real between-channel scatter), within the hard clamps."""
    margin, half_width = s["anchor_margin"], s["anchor_min_half_width_hz"]
    low = max(s["anchor_min_hz"], min(centre_hz * (1.0 - margin), centre_hz - half_width))
    high = min(s["anchor_max_hz"], max(centre_hz * (1.0 + margin), centre_hz + half_width))
    return float(low), float(high)


def gauss1(x, amplitude: float, centre: float, width: float):
    """`a * exp(-((x - b) / c)^2)`, MATLAB's gauss1: `c = sigma * sqrt(2)`."""
    return amplitude * np.exp(-(((np.asarray(x, dtype=float) - centre) / width) ** 2))


def bandwidths_from_width(width: float) -> dict[str, float]:
    """Full width at 1/k of the maximum, `2c*sqrt(ln k)`. FW10M and 10dB are the same
    number under two names."""
    width = float(width)
    return {
        "FWHM": 2.0 * width * np.sqrt(np.log(2.0)),
        "FWQM": 2.0 * width * np.sqrt(np.log(4.0)),
        "FW10M": 2.0 * width * np.sqrt(np.log(10.0)),
        "10dB": 2.0 * width * np.sqrt(np.log(10.0)),
        "20dB": 2.0 * width * np.sqrt(np.log(100.0)),
    }


def _fit_peak(freq, flat, bin_hz, low_hz: float, high_hz: float, prominence_db: float):
    """The most prominent peak in the range, Gaussian-fitted: `(centre, power,
    prominence, width_c, r2)`, or None. Most prominent rather than tallest: height in a
    flattened spectrum still carries some background."""
    in_range = (freq >= low_hz) & (freq <= high_hz)
    if not np.any(in_range):
        return None
    freq, flat = freq[in_range], flat[in_range]
    peaks, properties = find_peaks(flat, prominence=prominence_db)
    if peaks.size == 0:
        return None
    best = int(np.argmax(properties["prominences"]))
    peak_index = int(peaks[best])
    peak_hz = float(freq[peak_index])
    width_hz = float(peak_widths(flat, [peak_index], rel_height=0.5)[0][0]) * bin_hz
    # at least two bins: a single-bin peak has no measurable width
    half_window = FIT_WINDOW_FACTOR * max(width_hz / 2.0, 2.0 * bin_hz)
    window = (freq >= peak_hz - half_window) & (freq <= peak_hz + half_window)
    x, y = freq[window], flat[window]
    if x.size < MIN_FIT_POINTS:
        return None

    amplitude_0 = max(0.0, float(flat[peak_index]))
    # soft_l1: the neighbouring peaks (respiration, the harmonic) must not drag the centre
    result = least_squares(
        lambda p: gauss1(x, p[0], p[1], p[2]) - y,
        x0=np.array(
            (amplitude_0, peak_hz, max(width_hz / (2.0 * np.sqrt(np.log(2.0))), 1e-3)),
            dtype=float,
        ),
        bounds=(
            np.array((0.0, float(x[0]), 1e-3), dtype=float),
            np.array(
                (
                    max(1e-6, 2.0 * max(amplitude_0, 1e-6)),
                    float(x[-1]),
                    max(float(x[-1] - x[0]), 1e-3),
                ),
                dtype=float,
            ),
        ),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=MAX_FIT_EVALUATIONS,
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return None
    amplitude, centre, width = (float(v) for v in result.x)
    residual = float(np.sum((y - gauss1(x, amplitude, centre, width)) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - residual / total if total > 0 else float("nan")  # flat: undefined
    return centre, amplitude, float(properties["prominences"][best]), width, r_squared


def _channel_fit(index, freq, flat, bin_hz, anchor_low, anchor_high, s) -> ChannelFit:
    """Pick the peak inside the anchor window (so channels agree which peak is the
    pulse), then measure it wider (a fit truncated by a narrow window comes out too
    narrow). The wide fit counts only inside the anchor window and with enough R²: one
    that wanders has locked onto a neighbouring peak."""
    spectrum = (freq, flat, bin_hz)
    selected = _fit_peak(*spectrum, anchor_low, anchor_high, s["peak_prominence_db"])
    source = "strict"
    if selected is None:
        selected = _fit_peak(*spectrum, anchor_low, anchor_high, s["fallback_prominence_db"])
        source = "fallback"
    if selected is None or not np.isfinite(selected[0]):
        return ChannelFit(index=index, fit_ok=False, error="no peak in the anchor window")

    wide = _fit_peak(
        *spectrum,
        max(s["search_low_hz"], selected[0] * (1.0 - s["fit_margin"])),
        min(s["search_high_hz"], selected[0] * (1.0 + s["fit_margin"])),
        s["fallback_prominence_db"],
    )
    if (
        wide is not None
        and anchor_low <= wide[0] <= anchor_high
        and np.isfinite(wide[4])
        and wide[4] >= s["r_squared_min"]
    ):
        fit, source = wide, f"wide_{source}"
    elif anchor_low <= selected[0] <= anchor_high:
        fit, source = selected, f"anchor_{source}"
    else:
        return ChannelFit(index=index, fit_ok=False, error="fit escaped the anchor window")

    centre, power, prominence, width, r_squared = fit
    return ChannelFit(
        index=index,
        fit_ok=True,
        center_hz=centre,
        power=power,
        prominence_db=prominence,
        width_c=width,
        r_squared=r_squared,
        bandwidths_hz=bandwidths_from_width(width),
        source=source,
    )
