"""Processing steps, in the order data flows through them.

Every step takes data and returns data. Nothing here holds state or reads from a
pipeline object, so each one can be run, tested and reused on its own.
"""

import itertools

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import nnls

from optopro import _cedalion as cedalion
import optopro._cedalion.nirs  # noqa: F401  (makes cedalion.nirs reachable)
import optopro._cedalion.sigproc.frequency  # noqa: F401  (makes cedalion.sigproc.frequency reachable)
from optopro._cedalion import units
from optopro._cedalion.dataclasses.recording import Recording

from . import arrays
from ..numerics import longest_nan_run
from ..constants import IMU_SIGNALS


def to_seconds(rec: Recording) -> Recording:
    """Put every timeseries on a seconds time axis, in place.

    Stimulus onsets are in seconds, so anything that lines events up against the
    data (epoching above all) needs the timeseries on the same scale. Conversion is
    driven by each array's declared unit, not assumed: recordings differ (the NIRx
    exports here are already in seconds while the LSL ones are in milliseconds), and
    converting unconditionally would divide the former by 1000. Re-running is
    therefore harmless, which matters because two fNIRSPro instances can share a rec.
    """
    for key in list(rec.timeseries):
        ts = rec[key]
        if str(ts.time.attrs.get("units", "")) in ("s", "second", "seconds"):
            continue
        rec[key] = ts.assign_coords(time=("time", ts.time.values * 1e-3))
        rec[key].time.attrs["units"] = "s"
    return rec


def backlight_correct(rec: Recording, amp: xr.DataArray | None = None) -> xr.DataArray:
    """Amplitude with the recording's backlight reference (amp_02) subtracted, on every
    channel alike.

    Applied only when called: on the test recording about a third of the channels read a steady
    negative reference, which light cannot be, so what amp_02 holds is not settled. Judging it
    channel by channel would treat channels, and so subjects, differently; it is subtracted on
    all or on none, and the step says how many channels read a negative one.

    The backlight can be as bright as a weak channel's light, so the difference can
    reach zero or below, which optical density, a logarithm, cannot take: follow it
    with interpolate_samples (fNIRSPro.interpolate), which interpolates those samples
    or drops the channel. And with the SNR and SCI checks: channels whose light is at
    the noise floor can still pass, those that flicker around zero (only briefly
    below it each time, so interpolated, not dropped) and those a negative backlight
    lifts just above zero.

    amp: the amplitude to correct, e.g. one with channels already dropped;
        defaults to rec["amp"].
    Some devices do not record a backlight reference; their amplitude is returned
    unchanged.
    """
    if amp is None:
        amp = rec["amp"]
    if "amp_02" not in rec.timeseries:
        print("no backlight reference (amp_02) in this recording; amplitude left as is")
        return amp
    reference = rec["amp_02"].squeeze("wavelength")
    negative = (reference.pint.dequantify().sel(channel=amp.channel.values) < 0).mean("time") > 0.5
    print(
        f"subtracted the backlight reference on all {amp.sizes['channel']} channels; "
        f"{int(negative.sum())} of them read a negative one most of the time"
    )
    corrected = arrays.subtract_background(amp, reference)
    dark = corrected.pint.dequantify() <= 0
    if bool(dark.any()):
        channels = dark.channel.values[dark.any(["wavelength", "time"]).values]
        print(
            f"{int(dark.sum())} sample(s) at or below zero after the subtraction, in "
            f"{listed(channels)}; o.interpolate() interpolates them, or drops the "
            f"channel"
        )
    return corrected


def interpolate_samples(
    amp: xr.DataArray,
    nan: bool = True,
    negative: bool = True,
    max_gap_s: float = arrays.SANITY["max_gap_s"],
    max_fraction: float = arrays.SANITY["max_fraction"],
) -> xr.DataArray:
    """Amplitude with its unusable samples interpolated, and the channels where they
    are too many or last too long dropped.

    Unusable: missing (NaN, with `nan`) and at or below zero (with `negative`), which
    optical density, a logarithm, cannot take; e.g. dropouts, or where the light
    falls below a subtracted backlight. A channel is dropped, on every wavelength since
    the later steps need them as a set, when at its worst wavelength one stretch lasts
    `max_gap_s` seconds or more or the unusable samples are `max_fraction` of it or
    more (arrays.interpolable): measured in time and share, so the rule reads the same at any
    sampling rate. The rest are interpolated linearly in time from their usable
    neighbours (at the recording's ends, the nearest one), so they stay positive.
    """
    unit = amp.pint.units
    data = amp.pint.dequantify().transpose("channel", "wavelength", "time")
    values = data.values.copy()
    bad = np.zeros(values.shape, bool)
    if nan:
        bad |= np.isnan(values)
    if negative:
        bad |= values <= 0  # NaN <= 0 is False

    longest = np.array(
        [
            max(longest_nan_run(bad[ci, wi]) for wi in range(bad.shape[1]))
            for ci in range(bad.shape[0])
        ]
    )
    worth = arrays.interpolable(
        longest / sampling_hz(data.time), bad.mean(axis=2).max(axis=1), max_gap_s, max_fraction
    )
    nothing = bad.all(axis=2).any(axis=1)  # no usable sample to interpolate from
    dropped = data.channel.values[~worth | nothing]
    keep = ~np.isin(data.channel.values, dropped)
    kept = data.isel(channel=keep)
    bad = kept.copy(data=bad[keep])

    kinds = " or ".join(
        kind for kind, on in [("missing", nan), ("at or below zero", negative)] if on
    )
    filled = kept.channel.values[bad.values.any(axis=(1, 2))]
    print(
        f"dropped {listed(dropped)}, with samples {kinds} for {max_gap_s:g} s or more "
        f"at a stretch or in {max_fraction:.0%} of the recording or more; "
        f"interpolated {int(bad.sum())} sample(s) in {listed(filled)}"
    )
    return fill_samples(kept.pint.quantify(unit), bad).transpose(*amp.dims)


def fill_samples(amp: xr.DataArray, bad: xr.DataArray) -> xr.DataArray:
    """amp with the samples `bad` marks interpolated linearly in time from the usable
    ones around them (at the recording's ends, the nearest one).

    Which samples are bad, and which channels are worth filling at all, is the caller's
    rule: interpolate_samples's, or a platform's own channel decisions. A series with no
    usable sample is left as it is, since there is no line to draw. On plain arrays:
    arrays.fill_samples.
    """
    data = amp.pint.dequantify().transpose("time", ...)
    values = arrays.fill_samples(data.values, bad.transpose(*data.dims).values, data.time.values)
    return data.copy(data=values).transpose(*amp.dims).pint.quantify(amp.pint.units)


def optical_density(amp: xr.DataArray) -> xr.DataArray:
    """-ln(amp / its mean over time), per channel and wavelength, as cedalion.nirs.int2od.

    Samples a logarithm cannot take, missing or at or below zero, become NaN and are left
    out of the mean, where int2od stops: a platform may keep channels it has excluded in
    the same array. To keep such samples, interpolate them first (interpolate_samples).
    On plain arrays: arrays.optical_density.
    """
    data = amp.transpose("time", ...)
    od = units.Quantity(arrays.optical_density(data.pint.magnitude), "dimensionless")
    return data.copy(data=od).drop_attrs(deep=False).transpose(*amp.dims)


def concentrations(od: xr.DataArray, distances: xr.DataArray, age: float) -> xr.DataArray:
    """HbO and HbR concentration changes (µM) from optical density, by the modified
    Beer-Lambert law, as cedalion.nirs.od2conc: Prahl's extinction spectrum, inverted
    (pseudoinverse), over each wavelength's path, the source-detector distance times the
    differential pathlength factor for the subject's age (scholkmann_dpf).

    distances: each channel's source-detector distance, over `channel`, with a length
    unit; cedalion.nirs.channel_distances gives them from the optode positions.
    On plain arrays: arrays.concentrations.
    """
    data = od.pint.dequantify().transpose("time", "channel", "wavelength")
    mm = distances.pint.to("mm").pint.dequantify().sel(channel=data.channel).values
    hbo, hbr = arrays.concentrations(data.values, data.wavelength.values, mm, age)
    conc = xr.DataArray(
        np.stack([hbo, hbr]),
        dims=("chromo", "time", "channel"),
        coords={"chromo": ["HbO", "HbR"], **data.drop_vars("wavelength").coords},
        name="concentration",
        attrs={"units": "micromolar"},
    )
    return conc.transpose("chromo", "channel", "time").pint.quantify()


def listed(channels) -> str:
    """Channel names for a message: "3 channel(s): S1D1, S1D2, S2D1"."""
    names = [str(c) for c in channels]
    return f"{len(names)} channel(s)" + (f": {', '.join(names)}" if names else "")


def require_usable(amp: xr.DataArray, what: str, negative: bool = True):
    """Stop if amp has samples `what` cannot take, missing ones (and, with `negative`,
    ones at or below zero), and say which channels and how to deal with them:
    interpolating is the user's choice, not the step's."""
    data = amp.pint.dequantify()
    nan = data.isnull()
    dark = (data <= 0) if negative else xr.zeros_like(nan)
    channels = data.channel.values[(nan | dark).any(["wavelength", "time"]).values]
    if len(channels):
        kinds = (
            f"{int(nan.sum())} missing and {int(dark.sum())} at or below zero"
            if negative
            else f"{int(nan.sum())} missing"
        )
        raise ValueError(
            f"{what}: amp has {kinds} sample(s), in {listed(channels)}. Use "
            f"o.interpolate() first: it interpolates them, or drops the channels where "
            f"they last too long (interpolate_samples, without the class)."
        )


def _chosen_pairs(amp: xr.DataArray, pairs) -> list[tuple]:
    """The wavelength pairs `pairs` asks for: all of them for "mean", "min" and "max",
    or the one pair it names, e.g. (810, 850)."""
    wavelengths = [float(w) for w in amp.wavelength.values]
    if isinstance(pairs, str) and pairs in ("mean", "min", "max"):
        return list(itertools.combinations(wavelengths, 2))
    if (
        not isinstance(pairs, str)
        and len(pairs) == 2
        and all(float(w) in wavelengths for w in pairs)
    ):
        return [tuple(float(w) for w in pairs)]
    raise ValueError(
        f'pairs: "mean" (the average of the wavelength pairs), "min" (the '
        f'worst pair), "max" (the best pair), or one pair of this '
        f"recording's wavelengths {[f'{w:g}' for w in wavelengths]}, e.g. "
        f"(810, 850); not {pairs!r}"
    )


def pairs_text(pairs) -> str:
    """How `pairs` combines the wavelength pairs, in words, e.g. "the 810-850 nm pair"."""
    if isinstance(pairs, str):
        return dict(
            mean="mean of the wavelength pairs",
            min="worst wavelength pair",
            max="best wavelength pair",
        )[pairs]
    return f"{float(pairs[0]):g}-{float(pairs[1]):g} nm pair"


def _seconds(window_length) -> float:
    return (
        float(window_length.to(units.s).magnitude)
        if hasattr(window_length, "to")
        else float(window_length)
    )


def _plain(amp: xr.DataArray):
    """amp as (time, channel, wavelength) values and its sampling rate."""
    data = amp.pint.dequantify().transpose("time", "channel", "wavelength")
    return data, sampling_hz(data.time)


def _starts(amp: xr.DataArray, window_length, min_samples: int = 1) -> np.ndarray:
    """Each window's start time (s), as arrays.windows cuts them."""
    time = amp.time.values
    width = arrays.window_width(sampling_hz(amp.time), _seconds(window_length), min_samples)
    count = len(time) // width
    return time[:1] if count < 2 else time[: count * width : width]


def _over_pairs(measure, amp: xr.DataArray, window_length, pairs) -> xr.DataArray:
    """`measure` (arrays.scalp_coupling or peak_spectral_power, which compare two
    wavelengths) per channel and window: the mean of the wavelength pairs, the worst
    pair ("min"), the best ("max"), or the one pair `pairs` names."""
    data, fs = _per_series(amp)  # cedalion's sampling rate, so its numbers exactly
    starts, _ = arrays.coupling_windows(data.sizes["time"], fs, _seconds(window_length))
    starts = amp.time.values[starts]
    per_pair = [
        xr.DataArray(
            measure(
                data.sel(wavelength=first).values,
                data.sel(wavelength=second).values,
                fs,
                _seconds(window_length),
            ).T,
            dims=("channel", "time"),
            coords={"channel": amp.channel.values, "time": starts},
        )
        for first, second in _chosen_pairs(amp, pairs)
    ]
    if not isinstance(pairs, str):
        return per_pair[0]
    return getattr(xr.concat(per_pair, dim="pair"), pairs)("pair", skipna=False)


def scalp_coupling(amp: xr.DataArray, window_length=5 * units.s, pairs="mean") -> xr.DataArray:
    """Each channel's scalp-coupling index per window, as (channel, time).

    A well-coupled channel carries the same heartbeat at every wavelength, so the
    wavelengths' cardiac bands correlate. The index is a correlation between a
    *pair* of wavelengths (arrays.scalp_coupling): passing three wavelengths at once
    would not make it one. So it is computed for every pair and combined: their mean
    (pairs="mean"); the worst pair (pairs="min"), stricter, since one noisy wavelength
    then decides, in OptoHive recordings usually 735 nm; or the best pair
    (pairs="max"), the most lenient: a channel passes if any two wavelengths carry the
    heartbeat alike. Or one pair alone, e.g. pairs=(810, 850). Missing samples would
    break the correlation, so amp must have none (see interpolate_samples). `time` is
    each window's start; the windows are cedalion's (arrays.coupling_windows).
    """
    require_usable(
        amp, "The scalp coupling index (SCI) cannot take missing samples", negative=False
    )
    return _over_pairs(arrays.scalp_coupling, amp, window_length, pairs)


def _per_window(amp: xr.DataArray, values, starts) -> xr.DataArray:
    """(window, channel, wavelength) values as (channel, wavelength, time)."""
    return xr.DataArray(
        np.moveaxis(values, 0, -1),
        dims=("channel", "wavelength", "time"),
        coords={"channel": amp.channel.values, "wavelength": amp.wavelength.values, "time": starts},
    )


def signal_to_noise(amp: xr.DataArray) -> xr.DataArray:
    """Mean over standard deviation of each channel's intensity over the whole recording,
    per wavelength: (channel, wavelength); cedalion's snr (arrays.signal_to_noise)."""
    data, _ = _plain(amp)
    return xr.DataArray(
        arrays.signal_to_noise(data.values),
        dims=("channel", "wavelength"),
        coords={"channel": amp.channel.values, "wavelength": amp.wavelength.values},
    )


def coefficient_of_variation(amp: xr.DataArray, window_length=30 * units.s) -> xr.DataArray:
    """Each channel's baseline stability per window and wavelength: the standard deviation
    of the linearly detrended intensity in the window over the intensity's mean,
    (channel, wavelength, time). 30 s windows, longer than the cardiac measures', since
    it judges the baseline, not the heartbeat (as the platform's quality.cv)."""
    data, fs = _plain(amp)
    values = arrays.coefficient_of_variation(data.values, fs, _seconds(window_length))
    return _per_window(amp, values, _starts(amp, window_length, min_samples=64))


def cardiac_power(amp: xr.DataArray, band=(0.5, 2.5), window_length=None) -> xr.DataArray:
    """The share of each channel's power (Welch, 4 s segments) inside the heartbeat band,
    per wavelength: (channel, wavelength). A fixed band, as the platform's check has it:
    a band estimated per recording would differ in width between subjects, and the same
    pulse would then give different shares.

    window_length: per window instead, (channel, wavelength, time), time each window's
        start; where the heartbeat fades (the cardiac step judges the whole recording).
    """
    data, fs = _plain(amp)
    seconds = None if window_length is None else _seconds(window_length)
    share = arrays.cardiac_power(data.values, fs, band, seconds)
    if seconds is not None:
        return _per_window(amp, share, _starts(amp, window_length))
    return xr.DataArray(
        share,
        dims=("channel", "wavelength"),
        coords={"channel": amp.channel.values, "wavelength": amp.wavelength.values},
    )


def peak_spectral_power(amp: xr.DataArray, window_length=5 * units.s, pairs="mean") -> xr.DataArray:
    """Each channel's peak spectral power per window, as (channel, time).

    How strong the heartbeat shared between two wavelengths is (Pollonini et al.
    2016; arrays.peak_spectral_power): the peak of the power spectrum of their
    cross-correlation in the cardiac band. The cut-off is 0.05 on this scale. Like
    scalp_coupling it compares a pair of wavelengths, so it is computed for every
    pair and combined the same way (pairs="mean", "min", "max" or one pair such as
    (810, 850)); like it, it needs amp without missing samples. `time` is each
    window's start; the windows are cedalion's (arrays.coupling_windows).
    """
    require_usable(amp, "The peak spectral power (PSP) cannot take missing samples", negative=False)
    return _over_pairs(arrays.peak_spectral_power, amp, window_length, pairs)


def windowed(amp: xr.DataArray, method: str, arguments: dict) -> xr.DataArray:
    """A quality step's measure as the step computes it from its arguments (the step's, as
    its record holds them; threshold and max_fraction unused): per window for cv (per
    wavelength too), sci and psp, time each window's start (s); per channel and wavelength
    for snr and cardiac."""
    a = arguments
    if method == "cardiac":
        return cardiac_power(amp, a["band"])
    if method in ("sci", "psp"):
        measure = scalp_coupling if method == "sci" else peak_spectral_power
        return measure(amp, a["window_length"], a["pairs"])
    if method == "snr":
        return signal_to_noise(amp)
    if method == "cv":
        return coefficient_of_variation(amp, a["window_length"])
    raise ValueError(f'method: "snr", "cv", "cardiac", "sci" or "psp", not {method!r}')


def failing(values: xr.DataArray, method: str, threshold: float) -> xr.DataArray:
    """Where a quality step's measure (windowed) fails it, True: sci, psp and snr at or
    below the threshold, as cedalion's masks (a value that is not a number fails), cardiac
    below it, cv above it; the rule is arrays.failing."""
    return arrays.failing(values, method, threshold)


def failing_windows(amp: xr.DataArray, method: str, arguments: dict):
    """The windows each channel fails in a windowed quality step, as that step judges a
    window: (channel, time) True where it fails, time each window's start (s), and the
    window length (s). cv per wavelength (channel, wavelength, time), since the step
    drops a channel when one wavelength alone fails too often (see failing). `arguments`
    are the step's, as its record holds them."""
    if method not in ("cv", "sci", "psp"):
        raise ValueError(f'method: "cv", "sci" or "psp", not {method!r}')
    length = arguments["window_length"]
    bad = failing(windowed(amp, method, arguments), method, arguments["threshold"])
    seconds = float(length.to(units.s).magnitude) if hasattr(length, "to") else float(length)
    return bad, seconds


def judged(bad: xr.DataArray, seconds: float, max_fraction: float) -> pd.DataFrame:
    """How a windowed quality step judges each channel, from its failing windows
    (failing_windows): how many it fails (at the wavelength failing most, where the step
    judges each alone), of how many; whether their share passes max_fraction, which drops
    the channel; and when (s): the end of the window that takes the share past it. The
    steps' own rule, share > max_fraction (tests)."""
    per = bad if "wavelength" in bad.dims else bad.expand_dims("wavelength")
    per = per.transpose("channel", "wavelength", "time")
    total = per.sizes["time"]
    # the failing share so far, past max_fraction at any wavelength: (channel, time)
    past = (per.values.cumsum(axis=-1) / total > max_fraction).any(axis=1)
    ends = per.time.values + seconds
    return pd.DataFrame(
        {
            "failing": per.values.sum(axis=-1).max(axis=1),
            "of": total,
            "dropped": past[:, -1],
            "dropped at (s)": np.where(past[:, -1], ends[past.argmax(axis=1)], np.nan),
        },
        index=pd.Index(per.channel.values.astype(str), name="channel"),
    )


def flat_channels(amp: xr.DataArray, min_cv: float = arrays.SANITY["flat_cv"]) -> xr.DataArray:
    """(channel) True where the intensity is flat, no light measured, at any wavelength:
    no spread, or a coefficient of variation of the detrended signal over the whole
    recording below `min_cv` (arrays.flatness, arrays.flat)."""
    raw = amp.pint.dequantify().transpose("time", "channel", "wavelength")
    _, std, cv = arrays.flatness(raw.values)
    return xr.DataArray(arrays.flat(std, cv, min_cv).any(axis=1), coords={"channel": raw.channel})


def _per_series(od: xr.DataArray):
    """od as (time, channel, wavelength) numbers, and its sampling rate as cedalion
    takes it (1 / the mean step)."""
    raw = od.pint.dequantify().transpose("time", "channel", "wavelength")
    return raw, 1 / float(np.diff(raw.time.values).mean())


def freq_filter(data: xr.DataArray, fmin: float, fmax: float) -> xr.DataArray:
    """data filtered along time with arrays.freq_filter, cedalion's freq_filter exactly:
    fmin and fmax in Hz, 0 for no bound on that side; at cedalion's sampling rate."""
    unit = data.pint.units
    plain = data.pint.dequantify() if unit is not None else data
    first = plain.transpose("time", ...)
    fs = 1 / float(np.diff(first.time.values).mean())
    out = first.copy(data=arrays.freq_filter(first.values, fs, fmin, fmax)).transpose(*plain.dims)
    return out.pint.quantify(unit) if unit is not None else out


def tddr(od: xr.DataArray) -> xr.DataArray:
    """od motion-corrected by TDDR on every channel (arrays.tddr; cedalion's tddr, the
    reference implementation, exactly)."""
    raw, fs = _per_series(od)
    return (
        raw.copy(data=arrays.tddr(raw.values, fs)).transpose(*od.dims).pint.quantify(od.pint.units)
    )


def motion_windows(od: xr.DataArray) -> xr.DataArray:
    """(channel, time) True where Homer's detector (arrays.motion_windows, as cedalion's
    id_motion) finds motion in the optical density at either wavelength, with
    MOTION_WINDOWS' settings: the samples tddr(local=True) repairs."""
    raw, fs = _per_series(od)
    found = arrays.motion_windows(raw.values, fs).any(axis=2)
    return xr.DataArray(found.T, coords={"channel": raw.channel, "time": raw.time})


def repaired_inside(od: xr.DataArray, repaired: xr.DataArray, inside: xr.DataArray):
    """`od` with `repaired`'s sample-to-sample changes where `inside` (channel, time) is
    True and its own elsewhere (arrays.repaired_inside), both wavelengths alike. Used by
    tddr(local=True), repaired = TDDR's whole-channel repair."""
    raw = od.pint.dequantify().transpose("time", "channel", "wavelength")
    fixed = repaired.pint.dequantify().transpose(*raw.dims).sel(channel=raw.channel)
    take = inside.sel(channel=raw.channel).transpose("time", "channel").values[..., None]
    values = arrays.repaired_inside(raw.values, fixed.values, take)
    print(
        f"TDDR's repair kept inside the motion windows only: {take[1:].mean():.1%} of the "
        f"samples, in {int(take[1:].any(axis=(0, 2)).sum())} of {raw.sizes['channel']} channel(s)"
    )
    return raw.copy(data=values).transpose(*od.dims).pint.quantify(od.pint.units)


def snr_prune(amp: xr.DataArray, min_snr: float = arrays.THRESHOLDS["snr"]) -> xr.DataArray:
    """Amplitude without the channels whose SNR over the recording (signal_to_noise) is
    `min_snr` or below at any wavelength, as cedalion's snr mask."""
    failing = arrays.failing(signal_to_noise(amp), "snr", min_snr)
    bad = amp.channel.values[failing.any("wavelength").values]
    print(f"dropped {listed(bad)}, with an SNR of {min_snr:g} or below at a wavelength")
    return amp.drop_sel(channel=bad)


def cv_prune(
    amp: xr.DataArray,
    max_cv: float = 0.15,
    window_length=30 * units.s,
    max_fraction: float = 0.3,
    min_cv: float = arrays.SANITY["flat_cv"],
) -> xr.DataArray:
    """Amplitude without the unstable and the flat channels: a coefficient of variation
    (coefficient_of_variation) above `max_cv` in more than `max_fraction` of the windows,
    or one over the whole recording below `min_cv` (a flat line, no light measured), at
    any wavelength."""
    unstable = (
        (coefficient_of_variation(amp, window_length) > max_cv).mean("time") > max_fraction
    ).any("wavelength")
    bad = amp.channel.values[(unstable | flat_channels(amp, min_cv)).values]
    print(
        f"dropped {listed(bad)}, with a CV above {max_cv:g} in more than {max_fraction:.0%} "
        f"of {window_length:~P} windows, or below {min_cv:g} (flat), at a wavelength"
    )
    return amp.drop_sel(channel=bad)


def cardiac_prune(amp: xr.DataArray, min_share: float = 0.1, band=(0.5, 2.5)) -> xr.DataArray:
    """Amplitude without the channels whose heartbeat band holds less than `min_share` of
    their power (cardiac_power) at any wavelength."""
    bad = amp.channel.values[(cardiac_power(amp, band) < min_share).any("wavelength").values]
    print(
        f"dropped {listed(bad)}, with less than {min_share:.0%} of their power in the "
        f"{band[0]:g}-{band[1]:g} Hz heartbeat band at a wavelength"
    )
    return amp.drop_sel(channel=bad)


def psp_prune(
    amp: xr.DataArray,
    window_length=5 * units.s,
    min_psp: float = 0.1,
    max_fraction: float = 0.25,
    pairs="mean",
) -> xr.DataArray:
    """Amplitude without the channels whose peak spectral power is `min_psp` or below
    (as cedalion's psp mask) in more than `max_fraction` of the windows.

    Not "in any window" as for the SCI: the heartbeat's power dips below 0.1 now and
    then in almost every channel, so that rule would drop them all.
    """
    psp = peak_spectral_power(amp, window_length, pairs)
    bad = amp.channel.values[((~(psp > min_psp)).mean("time") > max_fraction).values]
    print(
        f"dropped {listed(bad)}, with a PSP ({pairs_text(pairs)}) at or below "
        f"{min_psp:g} in more than {max_fraction:.0%} of {window_length:~P} windows"
    )
    return amp.drop_sel(channel=bad)


def sci_prune(
    amp: xr.DataArray,
    window_length=5 * units.s,
    sci_thresh=0.5,
    max_fraction: float = 0,
    pairs="mean",
) -> xr.DataArray:
    """Amplitude without the badly scalp-coupled channels.

    A channel is dropped if its scalp-coupling index (see scalp_coupling) is at or
    below sci_thresh in any single window, since one detached stretch is enough to
    corrupt every block average it falls into. max_fraction > 0 tolerates that share
    of failing windows instead, as psp_prune does.
    """
    sci = scalp_coupling(amp, window_length, pairs)
    bad = amp.channel.values[((~(sci > sci_thresh)).mean("time") > max_fraction).values]
    share = (
        f"in at least one {window_length:~P} window"
        if max_fraction == 0
        else f"in more than {max_fraction:.0%} of {window_length:~P} windows"
    )
    print(
        f"dropped {listed(bad)}, whose scalp-coupling index ({pairs_text(pairs)}) fell "
        f"to {sci_thresh} or below {share}"
    )
    return amp.drop_sel(channel=bad)


def split_channels(data: xr.DataArray, geo3d, short_range, long_range):
    """Channel labels split by source-detector distance, as (short, long): the
    channels whose distance lies within each range, its limits included.

    The distances are measured here rather than with cedalion's sd_dist, which rounds
    them to 3 decimals in the positions' unit before comparing, and with strict limits:
    in metres that is to the millimetre, so a 39.6 mm channel became 40 mm and fell
    outside a 20-40 mm band, while the same path in the other direction (34 mm: an
    optode's source and detector lie 8 mm apart) stayed in."""
    distance = cedalion.nirs.channel_distances(data, geo3d).pint.to("mm").pint.dequantify()
    distance = distance.round(6).values  # floating-point noise only

    def within(band):
        low, high = np.asarray(units.Quantity(band).to("mm").magnitude, float)
        return (distance >= low) & (distance <= high)

    return data.channel.values[within(short_range)], data.channel.values[within(long_range)]


def short_channel_regression(conc, short_channels, long_channels) -> xr.DataArray:
    """Regress the scalp signal out of each long channel.

    Every short channel is offered to a non-negative least squares fit, so a long
    channel draws on whichever scalp references actually resemble it instead of a
    single nearest neighbour. Non-negativity keeps the fit from inventing an
    anti-correlated 'scalp' component to soak up cortical signal.
    """
    short_data = conc.sel(channel=short_channels).pint.dequantify()
    short_data = short_data - short_data.mean("time")  # scalp reference, demeaned
    long_data = conc.sel(channel=long_channels).pint.dequantify()

    corrected = conc.pint.dequantify().copy()
    removed = xr.zeros_like(long_data.isel(time=0), dtype=float)  # (chromo, channel)
    active = xr.zeros_like(removed)  # how many short channels were used

    for chromo in conc.chromo.values:
        A = short_data.sel(chromo=chromo).transpose("time", "channel").values  # (time, n_short)
        for channel in long_channels:
            y = long_data.sel(chromo=chromo, channel=channel).values
            y0 = y - y.mean()
            weights, _ = nnls(A, y0)  # one non-negative weight per short channel
            fit = A @ weights

            corrected.loc[dict(chromo=chromo, channel=channel)] = y - fit
            removed.loc[dict(chromo=chromo, channel=channel)] = 1 - np.var(y0 - fit) / np.var(y0)
            active.loc[dict(chromo=chromo, channel=channel)] = int((weights > 0).sum())

    for c in removed.chromo.values:
        print(
            f"{c}: variance removed {float(removed.sel(chromo=c).median()):.0%}  "
            f"(median {int(active.sel(chromo=c).median())} of {len(short_channels)} "
            f"short channels active)"
        )

    return corrected.pint.quantify(conc.pint.units)


def imu_signals(rec: Recording, like: xr.DataArray) -> xr.DataArray:
    """The recording's accelerometer and gyroscope, on `like`'s time axis.

    One column per sensor axis and module, as (time, channel). Their time axis is
    in milliseconds like the raw amplitude's, and is converted the same way.
    """
    columns = []
    for name in IMU_SIGNALS:
        aux = rec.aux_ts[name].pint.dequantify()
        aux = aux.assign_coords(time=aux.time.values * 1e-3).interp(time=like.time.values)
        columns.append(aux.transpose("time", "aux_channel").values)
    return xr.DataArray(
        np.hstack(columns),
        dims=("time", "channel"),
        coords={
            "time": like.time,
            "samples": like.samples,
            "channel": [f"{n} {i}" for n in IMU_SIGNALS for i in rec.aux_ts[n].aux_channel.values],
        },
    )


def imu_motion(rec: Recording, like: xr.DataArray) -> xr.DataArray:
    """How much each IMU moved, on `like`'s time axis: (optode, time), the optode each sits
    on (read_snirf names them, e.g. "L12"). The larger of the gyroscope's speed and the
    accelerometer's jerk (its sample-to-sample change), each as a robust z-score: 0 the
    median, 1 a robust standard deviation (1.4826 median absolute deviations), so a few
    units means movement. A channel's motion is that of its source's and detector's optode.
    """
    imu = imu_signals(rec, like)
    optodes = [str(o) for o in rec.aux_ts["GYRO_X"].aux_channel.values]

    def axes(kind: str) -> np.ndarray:  # (axis, time, optode)
        return np.stack(
            [imu.sel(channel=[f"{kind}_{a} {o}" for o in optodes]).values for a in "XYZ"]
        )

    def robust_z(x: np.ndarray) -> np.ndarray:
        median = np.nanmedian(x, axis=0)
        spread = 1.4826 * np.nanmedian(np.abs(x - median), axis=0)
        return (x - median) / np.where(spread > 0, spread, 1)

    accel = axes("ACCEL")
    jerk = np.sqrt((np.diff(accel, axis=1, prepend=accel[:, :1]) ** 2).sum(0))
    gyro = np.sqrt((axes("GYRO") ** 2).sum(0))
    return xr.DataArray(
        np.fmax(robust_z(gyro), robust_z(jerk)).T,
        dims=("optode", "time"),
        coords={"optode": optodes, "time": like.time},
    )


def rest_mask(
    stim: pd.DataFrame, time: xr.DataArray, trial_types, settle_s: float = 20
) -> xr.DataArray:
    """True where no task response is expected: before the first block, and in the
    blocks that are not `trial_types` from `settle_s` after their onset on, once
    the previous task's response has faded.
    """
    rest = time < stim["onset"].min()
    for _, block in stim[~stim["trial_type"].isin(trial_types)].iterrows():
        rest |= (time >= block.onset + settle_s) & (time < block.onset + block.duration)
    return rest


def sampling_hz(time: xr.DataArray) -> float:
    return 1 / float(np.median(np.diff(time.values)))
