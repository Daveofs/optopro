"""fNIRSPro on the test recordings: the known results, and the parts optopro adds to
cedalion 25.1."""

import numpy as np

from optopro import REGIONS, Params, fNIRSPro, read_snirf
from optopro.fnirs.processing import peak_spectral_power, scalp_coupling
from optopro.fnirs.regressors import drift_cosine_regressors

from conftest import DATA


def test_long_channels():
    """The tapping recording has 48 channels of 20-40 mm, the two path directions of
    an optode pair counted apart (they differ in length)."""
    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    assert len(fNIRSPro(rec, Params(subject_age=30)).long_channels) == 48


def test_left_against_right_tapping(tapping_glm):
    """Each hand activates the motor cortex of the other hemisphere, per channel (SCR
    then the GLM): left-hand tapping raises only right-hemisphere channels (SR...),
    right-hand tapping only left ones (SL...), and left against right is higher on the
    right (t > 0) and lower on the left (t < 0)."""
    for task, side in (("Tap left", "SR"), ("Tap right", "SL")):
        table = tapping_glm.statistics(task)
        risen = table.index[(table["q (FDR)"] < 0.05) & (table["t"] > 0)]
        assert len(risen) >= 5 and all(c.startswith(side) for c in risen)
    table = tapping_glm.statistics("Tap left", compare="Tap right")
    found = table.loc[table["q (FDR)"] < 0.05]
    assert len(found) >= 3
    assert (found.loc[found.index.str.startswith("SR"), "t"] > 0).all()
    assert (found.loc[found.index.str.startswith("SL"), "t"] < 0).all()


def test_recipe_repeats(tapping):
    """A pipeline's recipe, run on the same recording, gives the same steps and data."""
    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    again = fNIRSPro(rec, tapping.params).run(tapping.recipe)
    assert again.steps == tapping.steps
    assert np.allclose(again.conc.values, tapping.conc.values, equal_nan=True)


def test_quality_first_window(tapping):
    """SCI and PSP per window are finite, from cedalion's first whole window on, which
    starts at the second sample: cedalion's first, sample 0 alone (inf in cedalion 25.1,
    the second window's value in its development version), is left out."""
    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec, Params(subject_age=30))
    o.backlight_correction()
    o.interpolate()
    for measure in (scalp_coupling, peak_spectral_power):
        values = measure(o.amp)
        assert np.isfinite(values.values).all()
        assert values.time.values[0] == o.amp.time.values[1]
        assert not np.array_equal(values.isel(time=0).values, values.isel(time=1).values)


def test_drift_cosine_regressors(tapping):
    """floor(2 * samples * fmax / sampling rate) cosines, the first a constant."""
    from optopro._cedalion import units

    ts = tapping.conc.transpose("channel", "chromo", "time")
    design = drift_cosine_regressors(ts, fmax=0.005 * units.Hz).common
    fs = 1 / np.diff(ts.time.values).mean()
    assert design.sizes["regressor"] == int(np.floor(2 * ts.sizes["time"] * 0.005 / fs))
    assert np.allclose(design.isel(regressor=0).values, 1)
    assert (
        drift_cosine_regressors(ts, fmax=0 * units.Hz).common.sizes["regressor"] == 1
    )  # the constant stays


def test_beta_statistics(tapping, tapping_glm):
    """The betas' test: the mean of the modelled response, its refusals, and GroupPro
    taking each subject's value from its own test."""
    import pytest

    from optopro import GroupPro

    glm = tapping_glm
    conc, long, curves, sd, blocks, task = glm._responses(
        "Tap left", None, glm._baseline_s("Tap left"), 12
    )
    curve = curves.sel(
        trial_type=task, chromo="HbO"
    )  # the block value's window: 3 s after onset to 3 s after the block
    curve = curve.sel(reltime=(curve.reltime >= 3) & (curve.reltime < blocks[task] + 3))
    alone = glm.statistics(task, beta=True)
    expected = curve.mean("reltime").pint.dequantify().to_series().rename(index=str)
    assert abs(alone["mean"] - expected.reindex(alone.index)).max() < 1e-9
    against = glm.statistics(task, compare="Tap right", regions=REGIONS, beta=True)
    assert against.index.name == "region" and against["t"].notna().all()
    with pytest.raises(ValueError, match="not modelled"):
        glm.statistics("Rest", beta=True)
    with pytest.raises(ValueError, match="block-design GLM"):
        tapping.statistics("Tap left", beta=True)
    group = GroupPro({"a": glm, "b": glm.copy()})
    for beta in (False, True):  # each subject's value is its own test's mean
        together, alone = group.statistics(task, beta=beta), glm.statistics(task, beta=beta)
        assert abs(together["mean"] - alone["mean"].reindex(together.index)).max() < 1e-9
    assert (
        abs(
            group.statistics(task, beta=False)["mean"] - group.statistics(task, beta=True)["mean"]
        ).max()
        > 1e-3
    )
    without = GroupPro({"a": tapping, "b": tapping.copy()}).statistics(task)  # no GLM: as before
    expected = tapping.activation(task).to_series().rename(index=str)
    assert abs(without["mean"] - expected.reindex(without.index)).max() < 1e-9
    with pytest.raises(ValueError, match="block-design GLM"):
        GroupPro({"a": tapping, "b": tapping.copy()}).statistics(task, beta=True)


def test_scr_then_glm(tapping_glm):
    """SCR, then the GLM on what it left, without a scalp regressor of its own; the GLM
    before SCR is refused."""
    import pytest

    both = tapping_glm
    assert both.method == "scr+glm"
    assert not any("short" in str(r) for r in both._model.design.common.regressor.values)
    assert not both._model.design.channel_wise
    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec, Params(subject_age=30)).interpolate().filter("conc", (0.008, 0))
    with pytest.raises(ValueError):
        o.copy().glm(trial_types=["Tap left", "Tap right"]).scr()


def test_glm_pickles(tapping_glm):
    """A pipeline with a GLM saves and loads back whole (pickle), its statistics unchanged:
    the GLM keeps its fit as plain arrays, not statsmodels' results, which do not load back."""
    import pickle

    back = pickle.loads(pickle.dumps(tapping_glm))
    for task in ("Tap left", "Tap right"):
        assert back.statistics(task, beta=True).equals(tapping_glm.statistics(task, beta=True))


def test_glm_conditions():
    """The GLM asks for its task conditions, and models also one that starts just
    before the recording ends (here an "end experiment" block added 20 s before it):
    the regressors beyond the end get no weight instead of stopping the fit."""
    import pandas as pd
    import pytest

    from optopro import to_seconds

    rec = to_seconds(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0])
    end = float(rec["amp"].time.values[-1])
    late_block = {"onset": end - 20, "duration": 30.0, "value": 1.0, "trial_type": "end experiment"}
    rec.stim = pd.concat([rec.stim, pd.DataFrame([late_block])], ignore_index=True)
    o = fNIRSPro(rec, Params(subject_age=30)).interpolate().snr().cv().cardiac().sci().psp()
    tasks = ["Tap left", "Tap right"]
    o = o.filter("conc", o.suggest_filter(tasks)).scr()
    with pytest.raises(ValueError, match="which conditions are the tasks"):
        o.copy().glm()
    with pytest.raises(ValueError, match="no condition named 'tapping'"):
        o.copy().glm("tapping")
    o.glm(tasks + ["end experiment"])
    X = o._model.design.common.sel(chromo="HbO")
    assert not np.isnan(X.values).any()
    late = [str(r) for r in X.regressor.values[~X.values.any(axis=0)]]
    assert late and all(r.startswith("HRF end experiment") for r in late)
    table = o.statistics("Tap left", compare="Tap right")
    found = table.loc[table["q (FDR)"] < 0.05]
    assert len(found) >= 3 and (found.loc[found.index.str.startswith("SR"), "t"] > 0).all()


def test_compare_same_labels(tapping):
    """Two pipelines nothing tells apart (no names, the same steps) still get a column
    each in the comparison."""
    table = tapping.statistics("Tap left", compare=tapping.copy())
    assert {"n first", "n second", "mean first", "mean second"} <= set(table.columns)
    assert abs(table["difference"]).max() < 1e-12


def test_block_sd_is_sample_sd(tapping):
    """The band of plot_response is the blocks' sample SD (n - 1), as in the groups."""
    from optopro._cedalion import units
    from optopro.fnirs.block import block_average

    stim, conc = tapping._blocks(), tapping.conc
    channel, task = [str(conc.channel.values[0])], "Tap left"
    _, sd = block_average(
        conc, stim, [task], channel, {task: 15}, before_s=2, after_s=5, verbose=False
    )
    epochs = conc.sel(channel=channel).cd.to_epochs(
        stim[stim["trial_type"] == task], [task], before=2 * units.s, after=20 * units.s
    )
    epochs = epochs - epochs.sel(reltime=epochs.reltime < 0).mean("reltime")
    expected = epochs.pint.dequantify().std("epoch", ddof=1)
    got = sd.sel(trial_type=task).pint.dequantify()
    assert float(abs(got - expected).max()) < 1e-9 * float(expected.max())


def test_steps_stay_true(tapping):
    """What o.steps says is what was done: a step repeated with other arguments is
    refused, not skipped; a conc set directly is listed; a band that cannot be
    filtered stops with a message."""
    import pytest

    o = tapping.copy()
    o.snr()  # the same call: skipped
    with pytest.raises(ValueError, match="already applied with threshold"):
        o.snr(threshold=30)
    for band in [(0, 0), (0.5, 0.01), (0.01, 50)]:
        with pytest.raises(ValueError, match="band"):
            o.copy().filter("conc", band)
    o.conc = o.conc * 2
    assert o.steps[-1] == "conc set directly"
    assert "conc set directly" not in tapping.steps


def test_plot_compare_list(tapping):
    """Several pipelines on one graph, named by their methods; only channels all kept."""
    import matplotlib
    import pytest

    matplotlib.use("Agg")
    o = tapping.copy()
    assert o.plot_compare([tapping], channel="SL16DL15", time=(300, 320)) == "SL16DL15"
    with pytest.raises(ValueError, match="between compares one pipeline"):
        o.plot_compare([tapping], between=tapping)
    with pytest.raises(ValueError, match="not kept"):
        o.plot_compare([tapping], channel="no such channel")
    # before conc, each by its own name: the scalp correction ("uncorrected") says nothing there
    import matplotlib.pyplot as plt

    named = tapping.copy()
    named.name = "TDDR"
    o.plot_compare([named], stage="od", channel="SL16DL15", time=(300, 320))
    labels = [t.get_text() for a in plt.gcf().axes if a.get_legend() for t in a.get_legend().texts]
    labels += [t.get_text() for t in (plt.gcf().legends[0].texts if plt.gcf().legends else [])]
    assert "TDDR" in labels and "uncorrected" not in labels, labels


def test_backlight_on_every_channel():
    """The reference is subtracted on every channel alike, negative or not."""
    from optopro.fnirs.processing import backlight_correct

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    before = rec["amp"].pint.dequantify()
    after = backlight_correct(rec).pint.dequantify()
    reference = rec["amp_02"].pint.dequantify().squeeze("wavelength")
    assert np.allclose(before - after, reference.broadcast_like(before))
    assert (reference < 0).any()


def test_crop():
    """crop keeps a stretch of every timeseries and aux and the blocks wholly inside, on a new
    recording: a copy made before still has all of it."""
    o = fNIRSPro(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0])
    kept = o.copy().crop(100, 500)
    for data in (kept.amp, kept.od, kept.rec["amp_02"], kept.rec.aux_ts["ACCEL_X"]):
        assert 100 <= data.time.min() and data.time.max() <= 500
    stim = kept.rec.stim
    assert len(stim) and (stim.onset >= 100).all() and (stim.onset + stim.duration <= 500).all()
    assert len(o.rec.stim) > len(stim) and o.amp.time.max() > 600


def test_groups_compared_alike(tapping):
    """Two groups are compared only where they were processed alike and, per channel, wear
    the same cap; a group refuses subjects with other distance bands."""
    import copy

    import pytest

    from optopro import GroupPro

    group = GroupPro({"a": tapping, "b": tapping.copy()}, name="one")
    task = "Tap left"
    assert len(group.statistics(task, compare=GroupPro({"c": tapping, "d": tapping.copy()})))

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    other = (
        fNIRSPro(rec, Params(subject_age=30))
        .interpolate()
        .snr()
        .cv()
        .cardiac()
        .sci()
        .psp()
        .filter("conc", (0.01, 0.4))
        .scr()
    )
    with pytest.raises(ValueError, match="differ"):  # another filter
        group.statistics(task, compare=GroupPro({"c": other, "d": other.copy()}))

    moved = copy.copy(tapping)  # the same cap, 5 mm elsewhere
    moved.__dict__["geo3d"] = tapping.geo3d + 5 * tapping.geo3d.pint.units
    elsewhere = GroupPro({"c": moved, "d": copy.copy(moved)}, name="two")
    with pytest.raises(ValueError, match="different caps"):
        group.statistics(task, compare=elsewhere)
    assert len(group.statistics(task, compare=elsewhere, regions=REGIONS))

    wider = fNIRSPro(rec, Params(subject_age=30, max_long=0.045))
    with pytest.raises(ValueError, match="max_long"):
        GroupPro({"a": fNIRSPro(rec, Params(subject_age=30)), "b": wider})
    GroupPro(
        {"a": fNIRSPro(rec, Params(subject_age=30)), "b": fNIRSPro(rec, Params(subject_age=60))}
    )


def test_multimodal(tapping):
    """fNIRS and EEG of one group: both tables, and the correlation across the subjects
    both have, per channel with its nearest electrode and per region."""
    import mne
    import pandas as pd
    import pytest

    from optopro import EEGParams, EEGPro, GroupPro, Multimodal, read_eeg

    raw = read_eeg(DATA / "eeg/S001R01.edf", preload=True, report=False)
    mne.datasets.eegbci.standardize(raw)
    blocks = pd.DataFrame(
        {
            "onset": [0.0, 20.0, 40.0],
            "duration": [20.0, 20.0, 20.0],
            "trial_type": ["Tap left", "Tap right", "Tap left"],
        }
    )
    eeg = EEGPro(raw, stim=blocks)
    GroupPro(
        {"us": eeg, "eu": EEGPro(raw, stim=blocks, params=EEGParams(line_freq=50.0))}
    )  # two sites
    names = ["s1", "s2", "s3", "s4", "s5"]
    both = Multimodal(
        fnirs=GroupPro({s: tapping.copy() for s in names}),
        eeg=GroupPro({s: eeg.copy() for s in names[1:] + ["s6"]}),
    )
    assert both.subjects == names[1:]  # those with both
    tables = both.statistics("Tap left", compare="Tap right")
    assert set(tables) == {"fNIRS", "EEG"} and len(tables["fNIRS"]) and len(tables["EEG"])

    nearest = both.nearest()
    table = both.correlation("Tap left", compare="Tap right")
    assert set(table.index) <= set(nearest.index) and len(table) == len(tapping.long_channels)
    assert (table["electrode"] == nearest.loc[table.index, "electrode"]).all()
    assert (table["n"] == 4).all() and table["r"].isna().all()  # 4 subjects: under 5, no test
    assert (both.correlation("Tap left", electrode="Cz")["electrode"] == "Cz").all()

    regions = both.correlation("Tap left", regions=REGIONS)
    assert (regions["EEG region"] == regions.index).all()
    paired = both.correlation(
        "Tap left", regions=REGIONS, pairs={"left central": "midline central"}
    )
    assert paired.loc["left central", "EEG region"] == "midline central"
    with pytest.raises(ValueError, match="not an EEG region"):
        both.correlation("Tap left", regions=REGIONS, pairs={"left central": "nowhere"})
    with pytest.raises(ValueError, match="at least 3"):
        Multimodal(
            fnirs=GroupPro({"a": tapping, "b": tapping.copy()}),
            eeg=GroupPro({"a": eeg, "c": eeg.copy()}),
        ).correlation("Tap left")


def test_figures_say_how_the_scalp_was_removed(tapping):
    """The response figures' grey lines tell SCR, the GLM's own short-channel regressor and
    SCR then a GLM without one apart: once when every side has the same, else with the side's
    name; nothing where no method was applied."""
    import contextlib
    import io

    from optopro.plots.fnirs import describe, sides

    task, tasks = "Tap left", ["Tap left", "Tap right"]
    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    with contextlib.redirect_stdout(io.StringIO()):
        base = fNIRSPro(rec).interpolate().snr().cv().cardiac().sci().psp()
        raw = base.copy()
        scr = base.copy().filter("conc", (0.01, 0.5)).scr()
        glm = base.copy().filter("conc", (0.01, 0)).glm(tasks)
        both = base.copy().filter("conc", (0.01, 0)).scr().glm(tasks)
    assert raw._scalp_note is None
    assert "removed by SCR" in scr._scalp_note and "no short-channel" not in scr._scalp_note
    assert "its own short-channel regressor" in glm._scalp_note and "average" in glm._scalp_note
    assert (
        "removed by SCR" in both._scalp_note
        and "no short-channel regressor of its own" in both._scalp_note
    )
    assert len({scr._scalp_note, glm._scalp_note, both._scalp_note}) == 3

    def lines(o, compare=None):
        return describe(sides(o, task, compare, None, 2, "HbO"))[1]

    assert lines(both).count(both._scalp_note) == 1
    assert lines(both, "Tap right").count(both._scalp_note) == 1  # same pipeline twice
    mixed = lines(both, glm)
    assert (
        f"{both._name}: {both._scalp_note}" in mixed and f"{glm._name}: {glm._scalp_note}" in mixed
    )
    assert not any("scalp" in line for line in lines(raw, "Tap right"))
    spans = [float(s["hrf"].reltime.max()) for s in sides(scr, task, glm, None, 2, "HbO")]
    assert (
        scr._after_s < glm._after_s and spans[0] == spans[1]
    )  # compared curves span the same time


def test_failing_windows_shaded(monkeypatch):
    """A channel a windowed check dropped is shown with the windows it failed shaded red;
    those windows are the step's own judgement (any failing window drops the channel when
    max_fraction is 0)."""
    import matplotlib.pyplot as plt

    from optopro.fnirs.processing import failing_windows

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    before = fNIRSPro(rec, Params(subject_age=30)).interpolate()
    strict = before.copy().sci(max_fraction=0)
    dropped = set(map(str, before.amp.channel.values)) - set(map(str, strict.amp.channel.values))
    bad, seconds = failing_windows(before.amp, "sci", strict._log[-1]["arguments"])
    assert seconds == 5 and dropped == set(map(str, bad.channel.values[bad.any("time").values]))
    plt.close("all")
    monkeypatch.setattr(plt, "show", lambda: None)  # keep the figure open to look at it
    channel = strict.plot_compare(before)
    assert channel in dropped and any(ax.patches for ax in plt.gcf().axes)


def test_failing_counts_follow_the_step(monkeypatch):
    """The dashed "passes max_fraction" line marks exactly the channels the step dropped:
    cv judges each wavelength alone, so a channel is dropped only when one wavelength
    fails more than max_fraction of its windows."""
    import optopro.fnirs.pipeline as pipeline

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    before = fNIRSPro(rec, Params(subject_age=30)).interpolate()
    after = before.copy().cv(threshold=0.02, max_fraction=0.1)
    dropped = set(map(str, before.amp.channel.values)) - set(map(str, after.amp.channel.values))
    seen = {}
    monkeypatch.setattr(pipeline, "plot_compare", lambda *a, **k: seen.update(k))
    after.plot_compare(before)
    crossed = {c for c, rows in seen["failing_counts"].items() if rows[0][4] is not None}
    assert dropped and seen["failing"] and crossed == dropped


def test_judged_follows_each_step():
    """The quality section of the app judges a channel as the step does: for each check, the
    channels judged (failing_windows, judged; cardiac and snr by failing alone) are exactly those the
    step drops, with settings strict enough to drop some."""
    from optopro.fnirs.processing import (
        failing,
        failing_windows,
        flat_channels,
        judged,
        windowed,
    )

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    before = fNIRSPro(rec, Params(subject_age=30)).interpolate()
    settings = {
        "snr": dict(threshold=40),
        "cv": dict(threshold=0.02, max_fraction=0.1),
        "cardiac": dict(threshold=0.3),
        "sci": dict(threshold=0.8, max_fraction=0.2),
        "psp": dict(threshold=0.1, max_fraction=0.25),
    }
    every = set(map(str, before.amp.channel.values))
    for check, chosen in settings.items():
        after = getattr(before.copy(), check)(**chosen)
        dropped = every - set(map(str, after.amp.channel.values))
        a = after._log[-1]["arguments"]
        if check in ("cardiac", "snr"):
            bad = failing(windowed(before.amp, check, a), check, a["threshold"])
            found = set(map(str, before.amp.channel.values[bad.any("wavelength").values]))
        else:
            table = judged(*failing_windows(before.amp, check, a), a["max_fraction"])
            if check == "cv":
                table["dropped"] |= flat_channels(before.amp, a["flat"]).values
            found = set(table.index[table["dropped"]])
        assert dropped and found == dropped, check


def test_local_tddr():
    """tddr(local=True) removes a jump put into one channel, with its level shift, and leaves
    every sample-to-sample change outside the motion windows as measured."""
    from optopro.fnirs.processing import motion_windows

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec, Params(subject_age=30)).interpolate()
    amp = o.amp.copy()
    channel, at = str(amp.channel.values[0]), float(amp.time[len(amp.time) // 2])
    jump = amp.loc[dict(channel=channel)].where(amp.time < at, amp.loc[dict(channel=channel)] / 2)
    amp.loc[dict(channel=channel)] = jump  # half the light from `at` on: od rises by ln 2
    o.amp = amp
    fixed = o.copy().tddr(local=True)
    od = fixed.od.sel(channel=channel).pint.dequantify()
    step = od.sel(time=slice(at, at + 5)).median("time") - od.sel(time=slice(at - 5, at)).median(
        "time"
    )
    assert (abs(step) < 0.1 * np.log(2)).all()
    windows = motion_windows(o.od).transpose("channel", "time").values[:, None, 1:]
    change = (fixed.od - o.od).pint.dequantify().transpose("channel", "wavelength", "time")
    assert windows[0].any() and np.allclose(np.where(windows, 0, np.diff(change.values)), 0)
    assert fixed.steps == ["interpolate", "tddr"]


def test_imu_motion_and_cardiac_windows():
    """Each IMU is named after the optode it sits on (from the file), its motion is a robust
    z-score (median near 0) on the light's time axis; the heartbeat's share per window has
    one value per channel, wavelength and window."""
    from optopro.fnirs.processing import cardiac_power, imu_motion

    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec, Params(subject_age=30))
    assert "L12" in rec.aux_ts["GYRO_X"].aux_channel.values
    motion = imu_motion(o.rec, o.amp)
    assert motion.sizes == {"optode": 14, "time": o.amp.sizes["time"]}
    assert abs(float(motion.median())) < 1 and float(motion.max()) > 5  # some movement
    shares = cardiac_power(o.amp, window_length=10)
    assert shares.dims == ("channel", "wavelength", "time") and shares.sizes["time"] > 50


def test_amp_step_after_od_step():
    """Amp follows od: a quality check after tddr() judges the corrected light and keeps the
    TDDR (od then differs from TDDR's by a constant per channel), the steps and the recipe in
    the order applied, which run() repeats; conc steps are still dropped by an earlier one."""
    rec = read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0]
    o = fNIRSPro(rec, Params(subject_age=30)).interpolate()
    fixed = o.copy().tddr()
    both = fixed.copy().snr(threshold=40)
    assert both.steps == ["interpolate", "tddr", "snr"]
    assert [m for m, _ in both.recipe] == ["interpolate", "tddr", "snr"]
    shift = (both.od - fixed.od.sel(channel=both.od.channel)).pint.dequantify()
    assert np.allclose(shift - shift.mean("time"), 0, atol=1e-12)
    again = fNIRSPro(rec, Params(subject_age=30)).run(both.recipe)
    assert again.steps == both.steps and np.allclose(again.od, both.od)
    scr = fixed.copy().filter("conc", (0.01, 0.5)).scr()
    assert scr.copy().snr().steps == ["interpolate", "tddr", "snr"]  # conc steps recomputed away


def test_glm_shapes(tapping):
    """glm()'s response shape by name: a gamma curve fits one weight per condition and
    names itself in figures; an unknown shape is refused before any fit."""
    import pytest

    gamma = tapping.copy().glm(["Tap left", "Tap right"], shape="gamma")
    responses = [
        str(r) for r in gamma._model.design.common.regressor.values if str(r).startswith("HRF")
    ]
    assert sorted(responses) == ["HRF Tap left", "HRF Tap right"]
    assert (
        gamma._name == "SCR+GLM (gamma)" and gamma.steps()["parameters"].str.contains("gamma").any()
    )
    with pytest.raises(ValueError, match="shape: one of"):
        tapping.copy().glm(["Tap left"], shape="boxcar")


def test_od_and_conc_match_cedalion():
    """optical_density and concentrations give cedalion's int2od and od2conc exactly, on a
    recording without unusable samples."""
    from optopro import concentrations, optical_density
    from optopro._cedalion import nirs

    o = fNIRSPro(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0], Params(subject_age=30))
    o.interpolate()
    plain = lambda a: a.pint.dequantify().values  # noqa: E731
    np.testing.assert_array_equal(plain(optical_density(o.amp)), plain(nirs.int2od(o.amp)))
    od = nirs.int2od(o.amp)
    conc = concentrations(od, nirs.channel_distances(od, o.geo3d), 30)
    np.testing.assert_array_equal(plain(conc), plain(nirs.od2conc(od, o.geo3d, o.dpf)))


def test_unusable_samples():
    """optical_density makes samples at or below zero NaN instead of stopping;
    fill_samples fills marked samples and leaves a series with no usable sample alone."""
    import xarray as xr

    from optopro import fill_samples, optical_density

    amp = xr.DataArray(
        [[[1.0, 2.0, -1.0, 4.0]], [[np.nan] * 4]],
        dims=("channel", "wavelength", "time"),
        coords={"channel": ["S1D1", "S1D2"], "wavelength": [760.0], "time": [0.0, 1, 2, 3]},
        attrs={"units": "V"},
    ).pint.quantify()
    od = optical_density(amp).pint.dequantify().values
    assert np.isnan(od[0, 0, 2]) and np.isclose(od[0, 0, 0], -np.log(1 / (7 / 3)))
    filled = fill_samples(amp, amp.isnull() | (amp.pint.dequantify() <= 0)).pint.dequantify()
    assert filled.values[0, 0, 2] == 3.0 and np.isnan(filled.values[1]).all()


def test_arrays_on_plain_numpy():
    """The same maths without labels or units, on (time, series) arrays as a platform
    keeps them; concentrations gives back the changes the Beer-Lambert law was run on."""
    from optopro import scholkmann_dpf
    from optopro._cedalion import nirs
    from optopro.fnirs import arrays

    values = np.array([[1.0, np.nan], [2.0, np.nan], [-1.0, np.nan], [4.0, np.nan]])
    filled = arrays.fill_samples(values, ~(values > 0), np.arange(4.0))
    assert filled[2, 0] == 3.0 and np.isnan(filled[:, 1]).all()
    od = arrays.optical_density(values)
    assert np.isnan(od[2, 0]) and np.isclose(od[0, 0], -np.log(1 / (7 / 3)))

    wavelengths, hb = [760.0, 850.0], np.array([[1.0, -0.5], [2.0, 0.3]])  # (time, HbO/HbR), µM
    extinction = nirs.get_extinction_coefficients("prahl", wavelengths).pint.dequantify().values
    od = hb * 1e-6 @ extinction * 30 * scholkmann_dpf(wavelengths, 25)
    hbo, hbr = arrays.concentrations(od, wavelengths, 30, 25)
    np.testing.assert_allclose(np.stack([hbo, hbr], axis=-1), hb)


def test_quality_on_plain_numpy():
    """SCI and PSP see a shared heartbeat (1 and 0.25, PSP's top on this scale) and not
    noise; a channel fails when more than max_fraction of its windows fail."""
    from optopro.fnirs import arrays

    fs, t = 10.0, np.arange(0, 60, 0.1)
    beat = np.sin(2 * np.pi * 1.2 * t)
    noise = np.random.default_rng(0).standard_normal((len(t), 2))
    sci = arrays.scalp_coupling(
        np.column_stack([beat, noise[:, 0]]), np.column_stack([2 * beat, noise[:, 1]]), fs
    )
    psp = arrays.peak_spectral_power(beat, 2 * beat, fs)
    assert sci.shape == (11, 2) and np.allclose(sci[:, 0], 1) and abs(sci[:, 1]).mean() < 0.5
    assert ((psp > 0.2) & (psp <= 0.25)).all()
    assert arrays.fails([[0.9], [0.9], [0.5]], "sci", 0.7).tolist() == [True]  # 1 of 3 > 30%
    assert arrays.fails([[0.9]] * 7 + [[0.5]] * 3, "sci", 0.7).tolist() == [False]  # 30%


def test_sci_psp_and_snr_as_cedalion():
    """arrays' SCI, PSP and SNR give cedalion's sci, psp and snr exactly, but for
    cedalion's first SCI and PSP window, sample 0 alone, which is left out."""
    from optopro._cedalion import units
    from optopro._cedalion.sigproc import quality
    from optopro.fnirs import arrays

    o = fNIRSPro(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0], Params(subject_age=30))
    amp = o.amp.sel(wavelength=[810.0, 850.0])
    raw = amp.pint.dequantify().transpose("time", "channel", "wavelength")
    fs = 1 / float(np.diff(raw.time.values).mean())
    a, b = raw.values[..., 0], raw.values[..., 1]
    for ours, theirs in [
        (arrays.scalp_coupling, quality.sci),
        (arrays.peak_spectral_power, quality.psp),
    ]:
        cedalions = theirs(amp, 5 * units.s, 0)[0].transpose("time", "channel").values[1:]
        np.testing.assert_array_equal(ours(a, b, fs, 5), cedalions)
        one = ours(a[:, 3], b[:, 3], fs, 5)  # one channel at a time, as a platform may
        np.testing.assert_array_equal(one, cedalions[:, 3])
    starts, width = arrays.coupling_windows(len(raw.time), fs, 5)
    assert (starts[0], width, len(starts)) == (1, 69, 131)
    snr = quality.snr(o.amp, 2.0)[0].transpose("channel", "wavelength").values
    plain = o.amp.pint.dequantify().transpose("time", "channel", "wavelength").values
    np.testing.assert_array_equal(arrays.signal_to_noise(plain), snr)


def test_freq_filter_as_cedalion():
    """freq_filter gives cedalion's freq_filter exactly: band-pass, high-pass (fmax 0)
    and low-pass (fmin 0), on numpy and through the labelled wrapper."""
    from optopro._cedalion import units
    from optopro._cedalion.sigproc.frequency import freq_filter as cedalions
    from optopro.fnirs import arrays
    from optopro.fnirs.processing import freq_filter

    o = fNIRSPro(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0], Params(subject_age=30))
    o.interpolate()
    conc = o.conc
    plain = conc.pint.dequantify().transpose("time", ...)
    fs = 1 / float(np.diff(plain.time.values).mean())
    for fmin, fmax in [(0.01, 0.5), (0.01, 0), (0, 0.5)]:
        theirs = cedalions(conc, fmin * units.Hz, fmax * units.Hz, butter_order=4)
        ours = freq_filter(conc, fmin, fmax)
        assert ours.dims == theirs.dims and ours.pint.units == theirs.pint.units
        np.testing.assert_array_equal(
            ours.pint.dequantify().values, theirs.pint.dequantify().values
        )
        expected = theirs.pint.dequantify().transpose(*plain.dims).values
        np.testing.assert_array_equal(arrays.freq_filter(plain.values, fs, fmin, fmax), expected)


def test_glm_on_arrays_as_the_pipeline():
    """arrays.glm gives the pipeline's filter(suggest_filter), glm() and
    statistics(beta=True) exactly: block values, contrasts and the response curves; and
    arrays.short_channel_regression gives scr()'s."""
    from optopro.fnirs import arrays
    from optopro.fnirs.block import block_durations
    from optopro.fnirs.processing import split_channels

    o = fNIRSPro(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0], Params(subject_age=30))
    o.interpolate()
    tasks = ["Tap left", "Tap right"]
    short, long = split_channels(o.conc, o.geo3d, o.params.short_range, o.params.long_range)
    channels = list(short) + list(long)
    conc = o.conc.pint.dequantify().sel(channel=channels).transpose("time", "channel", "chromo")
    stim = o.rec.stim
    events = list(zip(stim["onset"], stim["duration"], stim["trial_type"]))
    is_short = np.arange(len(channels)) < len(short)

    corrected, _, _ = arrays.short_channel_regression(conc.values, is_short)
    scr = o.copy().scr().conc.pint.dequantify().sel(channel=channels)
    np.testing.assert_array_equal(corrected, scr.transpose("time", "channel", "chromo").values)

    for scalp in ("regressor", "scr"):
        got = arrays.glm(conc.values, conc.time.values, events, is_short, tasks, scalp)
        g = o.copy().filter("conc", o.suggest_filter(tasks))
        (g.scr() if scalp == "scr" else g).glm(tasks)
        names = [str(c) for c in long]
        for i, task in enumerate(tasks):
            for k, chromo in enumerate(("HbO", "HbR")):
                expected = g._beta_values(task, None, None, chromo, None)
                for a, e in zip((got["value"], got["se"], got["df"]), expected):
                    np.testing.assert_array_equal(a[i, :, k], e[names].values)
                expected = g._beta_values(task, tasks[1 - i], None, chromo, None)
                for a, e in zip(("value", "se", "df"), expected):
                    np.testing.assert_array_equal(
                        got[f"contrast_{a}"][i, 1 - i, :, k], e[names].values
                    )
        blocks = block_durations(stim, tasks)
        model, model_se = g._measured.curves(g, tasks, blocks, 2.0, g._after_s)
        picked = dict(trial_type=tasks, channel=list(long))
        order = ("trial_type", "reltime", "channel", "chromo")
        np.testing.assert_array_equal(got["model"], model.sel(picked).transpose(*order).values)
        np.testing.assert_array_equal(
            got["model_se"], model_se.sel(picked).transpose(*order).values
        )


def test_blocks_on_arrays_as_the_pipeline():
    """arrays.blocks gives the pipeline's filter(suggest_filter(glm=False)), scr() and
    statistics(beta=False) exactly: the one-sample and the Welch tests across blocks, and
    the block averages; arrays.block_average gives block_average's."""
    import scipy.stats
    from optopro.fnirs import arrays
    from optopro.fnirs.block import block_average, block_durations
    from optopro.fnirs.processing import split_channels

    o = fNIRSPro(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0], Params(subject_age=30))
    o.interpolate()
    tasks = ["Tap left", "Tap right"]
    short, long = split_channels(o.conc, o.geo3d, o.params.short_range, o.params.long_range)
    channels = list(short) + list(long)
    conc = o.conc.pint.dequantify().sel(channel=channels).transpose("time", "channel", "chromo")
    stim = o.rec.stim
    events = list(zip(stim["onset"], stim["duration"], stim["trial_type"]))
    is_short = np.arange(len(channels)) < len(short)

    got = arrays.blocks(conc.values, conc.time.values, events, is_short, tasks)
    s = o.copy().filter("conc", o.suggest_filter(tasks, glm=False)).scr()
    names = [str(c) for c in long]
    for i, task in enumerate(tasks):
        for k, chromo in enumerate(("HbO", "HbR")):
            for j, compare in ((i, None), (1 - i, tasks[1 - i])):
                table = s.statistics(task, compare, chromo=chromo).loc[names]
                if compare is None:
                    v, se, df = (got[a][i, :, k] for a in ("value", "se", "df"))
                    np.testing.assert_array_equal(v, table["mean"].values)
                else:
                    v, se, df = (got[f"contrast_{a}"][i, j, :, k] for a in ("value", "se", "df"))
                    np.testing.assert_array_equal(v, table["difference"].values)
                np.testing.assert_array_equal(v / se, table["t"].values)
                np.testing.assert_array_equal(
                    2 * scipy.stats.t.sf(np.abs(v / se), df), table["p"].values
                )

    blocks = block_durations(stim, tasks)
    measured, _ = s._measured.curves(s, tasks, blocks, 2.0, s._measured.after_s)
    picked = dict(trial_type=tasks, channel=list(long), chromo=["HbO", "HbR"])
    expected = measured.pint.dequantify().sel(picked)
    np.testing.assert_array_equal(
        got["measured"], expected.transpose("trial_type", "reltime", "channel", "chromo").values
    )

    conditions = sorted(stim["trial_type"].unique())
    got = arrays.block_average(conc.values, conc.time.values, events, conditions)
    blocks = block_durations(stim, conditions)
    mean, _ = block_average(o.conc, stim, conditions, channels, blocks, 2.0, 5.0, verbose=False)
    mean = mean.pint.dequantify().sel(trial_type=conditions, channel=channels)
    np.testing.assert_array_equal(
        got["mean"], mean.transpose("trial_type", "reltime", "channel", "chromo").values
    )
    np.testing.assert_array_equal(got["n_used"], mean.n_blocks.values)


def test_ar_irls_as_cedalion(tapping_glm):
    """ar_irls, the GLM's fast AR-IRLS, gives cedalion's ar_irls_GLM (its development
    version, cedalion_ar_irls.py) to within 1e-8 of each fit's largest weight (1e-12 to
    4e-10 on the tapping recording), on two channels of the tapping GLM's data and design."""
    import pandas as pd

    from cedalion_ar_irls import ar_irls_GLM
    from optopro.fnirs import ar_irls

    model = tapping_glm._measured
    X = model.design.common
    for channel in model.fitted.channel.values[:2]:
        for chromo in ("HbO", "HbR"):
            y = model.fitted.sel(channel=channel, chromo=chromo).pint.dequantify().values
            x = pd.DataFrame(
                X.sel(chromo=chromo).transpose("time", "regressor").values,
                columns=X.regressor.values,
            )
            ours = np.asarray(ar_irls.ar_irls(y, x, 30)[0].params)
            theirs = np.asarray(ar_irls_GLM(pd.Series(y), x, pmax=30).params)
            assert np.abs(ours - theirs).max() <= 1e-8 * np.abs(theirs).max()


def test_extinction_as_cedalion():
    """arrays reads Prahl's table itself: cedalion's numbers exactly, and no guessing
    beyond the table."""
    import pytest

    from optopro._cedalion import nirs
    from optopro.fnirs import arrays

    wavelengths = np.arange(250, 1000.1, 2.5)
    theirs = nirs.get_extinction_coefficients("prahl", wavelengths).pint.dequantify().values
    np.testing.assert_array_equal(arrays.extinction(wavelengths), theirs)
    with pytest.raises(ValueError, match="1200"):
        arrays.extinction([760.0, 1200.0])


def test_sanity_on_plain_numpy():
    """Flat reads the detrended spread (a channel that only drifts is flat), unusable
    is missing or no light, and the interpolation limits are strict."""
    from optopro.fnirs import arrays

    t = np.arange(1000) / 10.0
    drift = 2.0 + 0.01 * t  # no signal of its own, only a slow drift
    live = 2.0 + 0.1 * np.sin(2 * np.pi * 1.2 * t)
    mean, std, cv = arrays.flatness(np.column_stack([drift, live, np.zeros_like(t)]))
    assert list(arrays.flat(std, cv)) == [True, False, True]  # zero: no spread at all
    assert cv[2] == np.inf and mean[2] == 0

    values = live.copy()
    values[10:13] = [np.nan, 0.0, -1.0]
    values[50] = np.nan
    starts, lengths = arrays.runs(arrays.unusable(values))
    assert list(starts) == [10, 50] and list(lengths) == [3, 1]
    assert list(arrays.interpolable([0.99, 1.0, 0.5], [0.01, 0.01, 0.05])) == [True, False, False]
    assert np.array_equal(arrays.subtract_background(values, 0.5), values - 0.5, equal_nan=True)


def test_tddr_and_motion_windows_as_cedalion():
    """arrays' TDDR and Homer's detector give cedalion's tddr and id_motion exactly."""
    from optopro._cedalion import units
    from optopro._cedalion.sigproc import quality
    from optopro._cedalion.sigproc.motion_correct import tddr as cedalions_tddr
    from optopro.constants import MOTION_WINDOWS as W
    from optopro.fnirs import arrays

    o = fNIRSPro(read_snirf(DATA / "fnirs/finger_tapping_1.snirf")[0], Params(30)).interpolate()
    od = o.od.pint.dequantify().transpose("time", "channel", "wavelength")
    fs = 1 / float(np.diff(od.time.values).mean())
    theirs = cedalions_tddr(o.od).pint.dequantify().transpose(*od.dims).values
    np.testing.assert_array_equal(arrays.tddr(od.values, fs), theirs)
    found = quality.id_motion(
        o.od, W["t_motion_s"] * units.s, W["t_mask_s"] * units.s, W["stdev_thresh"], W["amp_thresh"]
    )
    theirs = (found == quality.TAINTED).transpose(*od.dims).values
    np.testing.assert_array_equal(arrays.motion_windows(od.values, fs), theirs)


def test_gaussian_basis_refuses_a_basis_that_outgrows_memory():
    """A window of hours once took the GLM to tens of GB; it is refused before any design,
    while a long block at the default spacing still fits."""
    import pandas as pd
    import pytest

    from optopro.fnirs.glm import gaussian_basis

    def stim(duration):
        return pd.DataFrame(
            {"onset": [10.0], "duration": [duration], "value": [1.0], "trial_type": ["A"]}
        )

    gaussian_basis(stim(30), after_s=12)  # (2 + 30 + 12 - 6 * 2) / 2 = 16 bumps
    gaussian_basis(stim(300), after_s=12)  # 151 bumps
    with pytest.raises(ValueError, match="bumps per condition"):
        gaussian_basis(stim(30), after_s=100000)
    with pytest.raises(ValueError, match="bumps per condition"):
        gaussian_basis(stim(30), spacing_s=0.05)
