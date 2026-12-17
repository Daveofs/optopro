"""The block average: each condition's response as the data has it, averaged over its
blocks; the response of SCR, or of a pipeline without a method. glm.py is its
counterpart for the GLM."""

import numpy as np
import pandas as pd
import xarray as xr

from optopro._cedalion import units


class BlockAverage:
    """SCR's responses, or those of a pipeline without a method: the data, averaged
    over the blocks."""

    band = "±1 SD across blocks"
    after_s = 5.0
    missing = "dropped for lack of usable blocks"

    def curves(self, o, trial_types, blocks, before_s, after_s):
        # its notes (blocks leaving the recording, ...) are about the recording, so
        # the same in every copy: say them once, not at every plot
        reported = o._shared.setdefault("block notes", set())
        key = (tuple(sorted(blocks.items())), before_s, after_s)
        curves = block_average(
            o.conc,
            o.rec.stim,
            trial_types,
            o._long(o.conc),
            blocks,
            before_s,
            after_s,
            verbose=key not in reported,
        )
        reported.add(key)
        return curves

    def data(self, o):
        return o.conc.sel(channel=o._long(o.conc))


BLOCK_AVERAGE = BlockAverage()


def block_durations(
    stim: pd.DataFrame, trial_types=None, block_s: float | dict | None = None
) -> dict:
    """Block length in seconds per condition, read off the stim table.

    Conditions in one protocol can differ in length (a 20 s task next to a 60 s
    one), so each gets its own median rather than a shared guess. A scalar
    `block_s` overrides every condition, a dict overrides the named ones.
    """
    if trial_types is None:
        trial_types = sorted(stim["trial_type"].unique())
    if isinstance(block_s, dict):
        overrides = block_s
    elif block_s is not None:
        overrides = {t: float(block_s) for t in trial_types}
    else:
        overrides = {}

    return {
        t: float(overrides.get(t, stim.loc[stim["trial_type"] == t, "duration"].median()))
        for t in trial_types
    }


def block_average(
    data,
    stim: pd.DataFrame,
    trial_types,
    channels,
    blocks: dict,
    before_s: float,
    after_s: float,
    verbose: bool = True,
):
    """Mean and standard deviation across blocks, per condition, baselined pre-onset;
    the mean carries the blocks averaged per condition as its coordinate n_blocks.

    Each condition is epoched over its own window, so a long task is not cut to the
    length of a short one. That leaves the conditions with different numbers of
    samples, so they are aligned on reltime when recombined and the shorter ones
    carry NaN past their own window, which plots as an absent line rather than a
    fabricated flat one.

    Conditions that lose blocks or are too sparse to have a spread are reported:
    both are invisible in the result, since a single-block condition still yields a
    mean and a standard deviation of exactly zero.
    """
    means, sds = [], []
    for trial_type in trial_types:
        selected = stim[stim["trial_type"] == trial_type]
        block_s = blocks[trial_type]
        epochs = data.sel(channel=channels).cd.to_epochs(
            selected, [trial_type], before=before_s * units.s, after=(block_s + after_s) * units.s
        )

        n_blocks, n_kept = len(selected), epochs.sizes.get("epoch", 0)
        if verbose and n_kept < n_blocks:
            print(
                f"{trial_type!r}: dropped {n_blocks - n_kept} of {n_blocks} block(s), "
                f"their {before_s + block_s + after_s:g}s window leaves the recording"
            )
        if n_kept == 0:
            if verbose:
                print(f"{trial_type!r}: no usable blocks, leaving it out")
            continue
        if verbose and n_kept < 2:
            print(
                f"{trial_type!r}: {n_kept} usable block(s), so it has no spread "
                f"and its ±1 SD band will be flat"
            )

        epochs = epochs - epochs.sel(reltime=epochs.reltime < 0).mean("reltime")
        grouped = epochs.groupby("trial_type")
        mean = grouped.mean("epoch").assign_coords(n_blocks=("trial_type", [n_kept]))
        means.append(mean)
        if n_kept < 2:
            sds.append((mean * np.nan).drop_vars("n_blocks"))
        else:
            sds.append(grouped.std("epoch", ddof=1))

    if not means:
        raise ValueError(
            "no condition had a usable block; check the stim table "
            "against the recording's time span"
        )

    return (
        xr.concat(means, dim="trial_type", join="outer"),
        xr.concat(sds, dim="trial_type", join="outer"),
    )


def block_means(
    data: xr.DataArray,
    stim: pd.DataFrame,
    task: str,
    block_s: float,
    before_s: float = 5.0,
    start_s: float = 3.0,
    end_s: float = 3.0,
) -> xr.DataArray:
    """Each block's response as one number per channel and chromophore: the mean from
    `start_s` after the onset to `end_s` after the block ends, following the
    haemodynamic delay, minus the mean over the `before_s` before the onset (at most
    the rest before it), plain numpy means. Blocks whose window leaves the recording
    are skipped.

    data: (channel, chromo, time), e.g. conc. Returns (block, channel, chromo).
    """
    data = data.pint.dequantify() if hasattr(data, "pint") else data
    data = data.transpose("channel", "chromo", "time")
    values, t = data.values, data.time.values
    rows, onsets = [], []
    for onset in stim.loc[stim["trial_type"] == task, "onset"].sort_values():
        before = (t >= onset - before_s) & (t < onset)
        during = (t >= onset + start_s) & (t < onset + block_s + end_s)
        if onset - before_s < t[0] or onset + block_s + end_s > t[-1]:
            continue
        if not before.any() or not during.any():
            continue
        rows.append(
            np.nanmean(values[..., during], axis=-1) - np.nanmean(values[..., before], axis=-1)
        )
        onsets.append(float(onset))
    return xr.DataArray(
        np.stack(rows) if rows else np.empty((0,) + values.shape[:2]),
        dims=("block", "channel", "chromo"),
        coords={"block": onsets, "channel": data.channel.values, "chromo": data.chromo.values},
    )


def block_arrays(conc, time, events, short, tasks, scalp: str | None = "scr"):
    """arrays.blocks: the pipeline's filter(suggest_filter(glm=False)), scr() and
    statistics(beta=False) on plain arrays (see arrays.blocks)."""
    from .glm import design_highpass, design_timing
    from .processing import freq_filter

    if scalp not in ("scr", None):
        raise ValueError(f'scalp: "scr" or None, not {scalp!r}')
    tasks, short = list(tasks), np.asarray(short, dtype=bool)
    data, stim = _labelled(conc, time, events)
    names = list(data.channel.values)
    passed = int(design_highpass(stim, tasks) * 1e5) / 1e5  # suggest_filter's rounding
    filtered = freq_filter(data.pint.quantify("micromolar"), passed, 0.5).pint.dequantify()
    if scalp == "scr":
        from .arrays import short_channel_regression

        values = filtered.transpose("time", "channel", "chromo").values
        corrected, _, _ = short_channel_regression(values, short)
        filtered = filtered.copy(data=np.transpose(corrected, (2, 1, 0)))
    long = [n for n, s in zip(names, short) if not s]
    filtered = filtered.sel(channel=long)
    blocks = block_durations(stim, tasks)

    # per task, as statistics(beta=False) has them: each block's value, with the
    # baseline capped by the design's inter-block rest across all modelled tasks
    baseline_s = min(5.0, design_timing(stim, tasks)[1])
    per_block = [
        block_means(
            filtered,
            stim,
            t,
            blocks[t],
            before_s=baseline_s,
        ).values
        for t in tasks
    ]
    shape = (len(tasks), len(long), 2)
    value, se, df = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    contrast = np.full((3, len(tasks)) + shape, np.nan)
    n = [v.shape[0] for v in per_block]
    # scipy's own formulas (ttest_1samp, ttest_ind(equal_var=False)), so t = value / se
    # and its p are theirs; a test needs 2 blocks, NaN otherwise, as channel_tests
    var = [v.var(axis=0, ddof=1) if k >= 2 else None for v, k in zip(per_block, n)]
    for i in range(len(tasks)):
        if var[i] is None:
            continue
        value[i], se[i], df[i] = per_block[i].mean(axis=0), np.sqrt(var[i] / n[i]), n[i] - 1
        for j in range(len(tasks)):
            if j == i or var[j] is None:
                continue
            vi, vj = var[i] / n[i], var[j] / n[j]
            contrast[:, i, j] = (
                per_block[i].mean(axis=0) - per_block[j].mean(axis=0),
                np.sqrt(vi + vj),
                (vi + vj) ** 2 / (vi**2 / (n[i] - 1) + vj**2 / (n[j] - 1)),
            )

    after_s = BlockAverage.after_s
    try:
        measured, _ = block_average(
            filtered.pint.quantify("micromolar"),
            stim,
            tasks,
            long,
            blocks,
            2.0,
            after_s,
            verbose=False,
        )
        # reindex: a task without a usable block is left out by block_average, NaN here
        measured = measured.pint.dequantify().reindex(trial_type=tasks).sel(chromo=["HbO", "HbR"])
        reltime = np.asarray(measured.reltime.values, dtype=float)
        measured_values = np.asarray(
            measured.transpose("trial_type", "reltime", "channel", "chromo").values, dtype=float
        )
    except ValueError as error:
        if "no condition had a usable block" not in str(error):
            raise
        reltime = np.empty(0, dtype=float)
        measured_values = np.empty((len(tasks), 0, len(long), 2), dtype=float)
    return dict(
        long=np.flatnonzero(~short),
        value=value,
        se=se,
        df=df,
        contrast_value=contrast[0],
        contrast_se=contrast[1],
        contrast_df=contrast[2],
        reltime=reltime,
        measured=measured_values,
        highpass_hz=passed,
        after_s=after_s,
        blocks=blocks,
        n_blocks=dict(zip(tasks, n)),
    )


def block_average_arrays(conc, time, events, conditions, before_s=2.0, after_s=5.0):
    """arrays.block_average: block_average on plain arrays (see there)."""
    data, stim = _labelled(conc, time, events)
    conditions = list(conditions)
    blocks = block_durations(stim, conditions)
    try:
        mean, _ = block_average(
            data.pint.quantify("micromolar"),
            stim,
            conditions,
            list(data.channel.values),
            blocks,
            before_s,
            after_s,
            verbose=False,
        )
        mean = mean.pint.dequantify().reindex(trial_type=conditions)
        n_used = np.nan_to_num(np.asarray(mean.n_blocks.values, dtype=float)).astype(int)
        mean = mean.sel(chromo=["HbO", "HbR"]).transpose(
            "trial_type", "reltime", "channel", "chromo"
        )
        reltime, values = np.asarray(mean.reltime.values, dtype=float), mean.values
    except ValueError as error:
        if "no condition had a usable block" not in str(error):
            raise
        reltime, n_used = np.empty(0), np.zeros(len(conditions), dtype=int)
        values = np.empty((len(conditions), 0, conc.shape[1], 2))
    return dict(reltime=reltime, mean=np.asarray(values, dtype=float), n_used=n_used, blocks=blocks)


def _labelled(conc, time, events) -> tuple[xr.DataArray, pd.DataFrame]:
    """(time, channel, chromo) µM arrays and (onset_s, duration_s, condition) events as
    cedalion's labelled conc (channels c0, c1, ...; unitless) and stim table."""
    data = xr.DataArray(
        np.transpose(np.asarray(conc, dtype=float), (2, 1, 0)),
        dims=("chromo", "channel", "time"),
        coords={
            "chromo": ["HbO", "HbR"],
            "channel": [f"c{i}" for i in range(np.shape(conc)[1])],
            "time": np.asarray(time, dtype=float),
            "samples": ("time", np.arange(len(time))),
        },
    )
    data.time.attrs["units"] = "s"
    stim = pd.DataFrame(
        [(float(o), float(d), 1.0, str(c)) for o, d, c in events],
        columns=["onset", "duration", "value", "trial_type"],
    )
    return data, stim


def task_response(
    hrf, task: str, block_s: float, chromo: str = "HbO", start_s: float = 3.0, end_s: float = 3.0
):
    """Each channel's mean response over block_means' window, from `start_s` after the
    onset to `end_s` after the block, as a DataArray over channel.

    The mean, not the maximum: the curves are baselined to their own pre-onset
    level, so almost any channel has *some* positive excursion and a maximum comes
    back positive even where the response is plainly negative throughout. Averaging
    across the block keeps the sign the data actually has and does not hang on one
    noisy sample.
    """
    window = hrf.sel(trial_type=task, chromo=chromo).pint.dequantify()
    return window.sel(reltime=slice(start_s, block_s + end_s)).mean("reltime")
