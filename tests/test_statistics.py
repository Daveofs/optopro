"""Unit tests for optopro.statistics plain-array primitives and highpass SCR."""

import numpy as np
import pytest
from scipy.stats import norm

from optopro import statistics
from optopro.fnirs import arrays


def test_fdr_bh_and_bonferroni_preserve_nans() -> None:
    p = np.array([0.01, np.nan, 0.04, 0.03])
    q = statistics.fdr_bh(p)
    assert np.isnan(q[1])
    assert q[[0, 2, 3]] == pytest.approx([0.03, 0.04, 0.04])

    b = statistics.bonferroni(p)
    assert np.isnan(b[1])
    assert b[[0, 2, 3]] == pytest.approx([0.03, 0.12, 0.09])

    assert statistics.fdr_bh([]).size == 0
    assert statistics.bonferroni([]).size == 0


def test_estimate_t_p_handles_valid_and_invalid_inputs() -> None:
    t, p = statistics.estimate_t_p(2.0, 0.5, 30.0)
    assert t == pytest.approx(4.0)
    assert p < 0.001
    assert statistics.estimate_t_p(1.0, 0.0, 10.0) == (0.0, 1.0)
    assert statistics.estimate_t_p(np.nan, 0.5, 10.0) == (0.0, 1.0)


def test_normality_shapiro_and_lilliefors() -> None:
    assert statistics.normality([1.0, 2.0]) is None
    assert statistics.normality([1.0, 1.0, 1.0, 1.0]) is None
    draws = norm.ppf((np.arange(1, 31) - 0.5) / 30)
    res = statistics.normality(draws)
    assert res is not None and res["n"] == 30
    assert res["shapiro_p"] > 0.05 and res["lilliefors_p"] > 0.05


def test_welch_estimate_diff() -> None:
    diff = statistics.welch_estimate_diff(2.0, 0.3, 20.0, 0.5, 0.4, 25.0)
    assert diff is not None
    assert diff["beta"] == pytest.approx(1.5)
    assert diff["se"] == pytest.approx(0.5)
    assert diff["t"] == pytest.approx(3.0)
    assert diff["p"] < 0.01
    assert statistics.welch_estimate_diff(1.0, 0.0, 20.0, 1.0, 0.0, 20.0) is None


def test_crawford_howell_and_cochran_q() -> None:
    ch = statistics.crawford_howell(5.0, [0.0, 0.2, -0.1, 0.1, 0.3])
    assert ch is not None and ch["n"] == 5 and ch["t"] > 10 and ch["p"] < 0.001
    assert statistics.crawford_howell(1.0, [1.0, 1.0, 1.0]) is None

    q = statistics.cochran_q([0.0, 2.0, 4.0], [0.2, 0.2, 0.2])
    assert q is not None and q["q"] > 100 and q["p"] < 1e-10
    q_same = statistics.cochran_q([1.0, 1.0, 1.0], [0.2, 0.2, 0.2])
    assert q_same is not None and q_same["q"] == 0.0 and q_same["p"] == 1.0


def test_one_sample_paired_and_welch_two_sample_t() -> None:
    one = statistics.one_sample_t([1.0, 1.2, 1.1, 0.9, 1.3])
    assert one is not None and one["t"] is not None and one["p"] < 0.001
    flat = statistics.one_sample_t([1.0, 1.0, 1.0])
    assert flat is not None and flat["t"] is None and flat["p"] is None

    pair = statistics.paired_t([2.0, 2.5, 1.8, 2.2], [0.5, 0.8, 0.3, 0.6])
    assert pair is not None and pair["diff"] > 1.0 and pair["p"] < 0.001

    two = statistics.welch_two_sample_t([2.0, 2.2, 1.9, 2.1], [0.1, -0.1, 0.2, 0.0])
    assert two is not None and two["diff"] > 1.8 and two["t"] > 10 and two["p"] < 0.001
    two_flat = statistics.welch_two_sample_t([1.0, 1.0], [1.0, 1.0])
    assert two_flat is not None and two_flat["t"] is None and two_flat["p"] is None


def test_pattern_correlation() -> None:
    assert statistics.pattern_correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert statistics.pattern_correlation(
        [1.0, 2.0, 3.0], [1.0, 4.0, 9.0], method="spearman"
    ) == pytest.approx(1.0)
    assert statistics.pattern_correlation([1.0, 2.0], [1.0, 2.0]) is None
    assert statistics.pattern_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None


def test_highpass_short_channel_regression_preserves_drift() -> None:
    fs = 10.0
    t = np.arange(1200) / fs
    drift = 5.0 * (t / t[-1])
    scalp = np.sin(2 * np.pi * 0.2 * t)
    brain = 0.5 * np.sin(2 * np.pi * 0.05 * t)
    long_sig = drift + 0.8 * scalp + brain
    short_sig = scalp
    conc = np.stack(
        [np.column_stack([long_sig, short_sig]), np.column_stack([0.5 * scalp, short_sig])],
        axis=-1,
    )
    corrected, removed, active = arrays.short_channel_regression(
        conc, np.array([False, True]), fs=fs, highpass_hz=0.01
    )
    assert active[0, 0] == 1
    assert removed[0, 0] > 0.5
    # Drift remains intact while fast scalp component is removed
    assert np.corrcoef(corrected[:, 0, 0], drift + brain)[0, 1] > 0.99
