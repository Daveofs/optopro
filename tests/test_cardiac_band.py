"""The cardiac band estimate, on synthetic optical density (ported with the estimator
from the optolytics platform, where it matched v1 to 1e-10).

Written with Claude Code (optopro integration, phase 2b).
"""

import numpy as np
import pytest

from optopro.fnirs.arrays import CARDIAC_BAND, cardiac_band
from optopro.fnirs.cardiac_band import _anchor_window, bandwidths_from_width, gauss1

FS = 10.17
N = 6000


def pulse_od(n_channels: int, heart_rate_hz: float, seed: int) -> np.ndarray:
    """Drift, respiration, a pulse and its second harmonic: without the harmonic the
    guard has nothing to guard against."""
    rng = np.random.default_rng(seed)
    t = np.arange(N)[:, None] / FS
    ch = np.arange(n_channels)
    return (
        0.6 * np.sin(2 * np.pi * 0.01 * t + ch)
        + 0.3 * np.sin(2 * np.pi * 0.03 * t)
        + 0.03 * np.sin(2 * np.pi * 0.25 * t)
        + 0.05 * np.sin(2 * np.pi * (heart_rate_hz + 0.01 * ch) * t + 0.3 * ch)
        + 0.02 * np.sin(2 * np.pi * 2 * heart_rate_hz * t)
        + 0.01 * rng.standard_normal((N, n_channels))
    )


def band(od, **settings):
    return cardiac_band(od, FS, **{"min_channels": 1, **settings})


def test_the_band_brackets_the_true_heart_rate():
    for heart_rate_hz in (0.9, 1.2, 1.7):
        b = band(pulse_od(8, heart_rate_hz, 5))
        assert b.estimated and b.low_hz <= heart_rate_hz <= b.high_hz, heart_rate_hz


def test_a_slow_pulse_is_not_reported_as_its_harmonic():
    """0.8 Hz must not come back as 1.6 Hz: why the harmonic guard exists."""
    assert band(pulse_od(10, 0.8, 4)).center_hz < 1.2


def test_noise_gets_a_band_too_and_only_prominence_tells():
    """A known limit: noise has peaks, a Gaussian fits them, every channel is accepted,
    and R² is better for noise than for a sharp pulse. The prominence separates them
    (the margin here is the fixture's, not a threshold)."""
    noise = band(np.random.default_rng(9).standard_normal((N, 5)))
    pulse = band(pulse_od(8, 1.2, 1))
    assert noise.estimated and noise.n_fits_ok == 5
    assert noise.halfcheck_count > 0, "fixture no longer exercises the guard"
    assert noise.median_r_squared > pulse.median_r_squared
    assert noise.median_prominence_db < pulse.median_prominence_db


def test_the_band_is_never_narrower_than_its_floor():
    """Widened around the fitted centre; `bandwidth_hz` keeps reporting the estimate."""
    od = pulse_od(8, 1.2, 5)
    estimated = band(od)
    assert estimated.high_hz - estimated.low_hz < 0.6, "fixture too wide; raise the floor"
    b = band(od, min_bandwidth_hz=0.6)
    assert b.high_hz - b.low_hz == pytest.approx(0.6)
    assert (b.low_hz + b.high_hz) / 2 == pytest.approx(b.center_hz)
    assert b.bandwidth_hz == estimated.bandwidth_hz


def test_too_few_channels_fall_back_and_say_so():
    b = cardiac_band(pulse_od(2, 1.2, 6), FS)
    assert not b.estimated and (b.low_hz, b.high_hz) == (0.5, 2.5)
    assert "need 4" in b.reason
    dead = band(np.zeros((N, 6)))  # OD of channels with no usable sample
    assert not dead.estimated and np.isfinite([dead.low_hz, dead.high_hz]).all()


def test_unused_and_incomplete_channels_do_not_vote():
    """`use` keeps a channel out; a NaN drops it instead of anchoring it at the bottom of
    the range (an all-NaN spectrum argmaxes to index 0)."""
    od = pulse_od(8, 1.2, 1)
    od[:, 0] = np.random.default_rng(0).standard_normal(N) * 50.0
    od[100, 3] = np.nan
    b = band(od, use=[i != 0 for i in range(8)])
    assert b.n_considered == 7
    assert b.channels[0].error == "excluded by the channel mask"
    assert b.channels[3].error == "no usable spectrum"
    assert b.center_hz == pytest.approx(band(np.delete(od, [0, 3], axis=1)).center_hz)


def test_raw_amplitude_is_refused():
    """Plausible but wrong otherwise; OD and a dead (zero) channel pass."""
    with pytest.raises(ValueError, match="raw amplitude"):
        band(1.0 + 0.02 * np.abs(pulse_od(6, 1.2, 8)))
    od = pulse_od(6, 1.2, 9)
    od[:, 0] = 0.0
    assert band(od).estimated


def test_settings_are_checked():
    with pytest.raises(TypeError, match="min_bandwith_hz"):
        band(pulse_od(4, 1.2, 1), min_bandwith_hz=0.3)
    with pytest.raises(ValueError, match="bw_method"):
        band(pulse_od(4, 1.2, 1), bw_method="FW50M")


def test_bandwidths_use_the_gauss1_convention_not_sigma():
    """`c` is not sigma: under the sigma convention every width would be sqrt(2) off."""
    width = 0.3
    curve = bandwidths_from_width(width)
    x = width * np.sqrt(np.log(2.0))
    assert gauss1(np.array([x]), 1.0, 0.0, width)[0] == pytest.approx(0.5)
    assert curve["FWHM"] == pytest.approx(2.0 * x)
    assert curve["FW10M"] == pytest.approx(curve["10dB"])
    assert curve["FWHM"] < curve["FWQM"] < curve["FW10M"] < curve["20dB"]


def test_the_anchor_window_has_a_floor_and_clamps():
    """±20% of 1.2 Hz is narrower than real between-channel scatter: ±0.4 Hz instead;
    and never beyond plausible heart rates."""
    low, high = _anchor_window(1.2, CARDIAC_BAND)
    assert high - low == pytest.approx(2 * CARDIAC_BAND["anchor_min_half_width_hz"])
    low, high = _anchor_window(2.4, CARDIAC_BAND)
    assert low >= CARDIAC_BAND["anchor_min_hz"] and high == CARDIAC_BAND["anchor_max_hz"]
