"""The GLM: the design (its timing, the response basis, drift and scalp regressors),
the fit, and the responses and block contrasts read off the fitted weights.
block.py is its counterpart for the data averaged over the blocks."""

import numpy as np
import pandas as pd
import xarray as xr

import optopro._cedalion.models.glm as glm
from optopro._cedalion.models.glm.basis_functions import GammaDeriv
from optopro._cedalion import units

from ..constants import MAX_GAUSSIANS
from . import ar_irls
from .block import block_average
from .regressors import drift_cosine_regressors, hrf_extract_regressors


class GLMModel:
    """The GLM's responses: its model, with the standard error of its weights; its
    blocks are the data it was fitted on minus the drift and scalp it estimated."""

    band = "±1 standard error of the model"
    missing = "not modelled by the GLM (model it with o.glm(trial_types=[...]))"

    def __init__(self, results, design, basis, event_related, after_s, fitted, tasks=()):
        self.fit, self.design, self.basis, self.tasks = (
            fit_arrays(results),
            design,
            basis,
            list(tasks),
        )
        self.event_related, self.after_s, self.fitted = event_related, after_s, fitted

    def curves(self, o, trial_types, blocks, before_s, after_s):
        return glm_response(
            self.fit,
            self.design,
            self.basis,
            o.conc,
            o.rec.stim,
            trial_types,
            blocks,
            before_s,
            after_s,
            self.event_related,
        )

    def data(self, o):
        return glm_cleaned(self.fitted, self.fit, self.design)


def fit_arrays(results) -> xr.Dataset:
    """A GLM's fit as plain arrays, all the responses and contrasts are read off: `params`
    (channel, chromo, regressor), their covariance `cov` (channel, chromo, regressor_r,
    regressor_c) and each fit's `spectral` (ar_irls.spectral_covariance). Takes the
    (channel, chromo) array of statsmodels results glm_hrf(return_fit=True) gives, or such a
    Dataset, as it is. Unlike statsmodels' results, it pickles and loads back, and is small."""
    if isinstance(results, xr.Dataset):
        return results
    spectral = np.vectorize(lambda r: r.spectral, otypes=[object])(results.values)
    return xr.Dataset(
        dict(
            params=results.sm.params,
            cov=results.sm.cov_params(),
            spectral=xr.DataArray(spectral, dims=results.dims, coords=results.coords),
        )
    )


SHAPES = ("gaussian", "gamma", "gamma+derivative")


def response_basis(
    stim: pd.DataFrame,
    shape: str = "gaussian",
    before_s: float = 2,
    after_s: float = 5,
    spacing_s: float = 2,
    width_s: float | None = None,
    delay_s: float = 0,
):
    """The response's shape as the GLM models it, by name:

    gaussian: a row of bumps, `spacing_s` apart and `width_s` wide (2 s), from `before_s`
        before the onset to `after_s` after the longest block (gaussian_basis): one weight
        per bump, so the shape is learnt from the data.
    gamma: one fixed curve, starting `delay_s` after the onset and `width_s` wide (3 s),
        convolved with the block: one weight per condition, so only its size is fitted.
        Where the real response rises more slowly, it misjudges the size.
    gamma+derivative: that curve and its derivative in time: the size, and a shift of the
        response earlier or later.
    """
    if shape == "gaussian":
        return gaussian_basis(stim, spacing_s, width_s or 2, before_s, after_s)
    if shape in ("gamma", "gamma+derivative"):
        kind = glm.Gamma if shape == "gamma" else GammaDeriv
        return kind(tau=delay_s * units.s, sigma=(width_s or 3) * units.s)
    raise ValueError(f"shape: one of {SHAPES}, not {shape!r}")


def gaussian_basis(
    stim: pd.DataFrame,
    spacing_s: float = 2,
    width_s: float = 2,
    before_s: float = 2,
    after_s: float = 5,
):
    """A row of Gaussian bumps after each onset, so the GLM learns the response's shape.

    One bump every `spacing_s`, each `width_s` wide, from `before_s` before the onset
    to `after_s` after the longest block ends. Each bump gets its own weight, so the
    fitted response can take whatever smooth shape the data has: a slow rise, a late
    peak, an undershoot. More than MAX_GAUSSIANS bumps per condition is refused: the
    design would outgrow the memory.
    """
    block_s = float(stim["duration"].max())
    # GaussianKernels' own count, from the window without the sample it adds at each end
    window_s = before_s + block_s + after_s
    count = np.floor((window_s - 6 * width_s) / spacing_s) if spacing_s > 0 else np.inf
    if count > MAX_GAUSSIANS:
        raise ValueError(
            f"The Gaussian basis would need {count:.0f} bumps per condition, more than "
            f"{MAX_GAUSSIANS}: {before_s:g} s before the onset to {after_s:g} s after a "
            f"{block_s:g} s block, one every {spacing_s:g} s. Shorten before_s or after_s, "
            "or widen spacing_s."
        )
    return glm.GaussianKernels(
        t_pre=before_s * units.s,
        t_post=(block_s + after_s) * units.s,
        t_delta=spacing_s * units.s,
        t_std=width_s * units.s,
    )


def design_timing(stim: pd.DataFrame, tasks) -> tuple[float, float]:
    """(T, rest) of a block design in seconds, read off the stim table: rest, the median
    gap from a task block's end to the next task block's onset (what lies between, rest
    blocks or nothing, is the baseline), and T, the median task block plus that rest, one
    cycle of the design. rest is inf with a single block."""
    blocks = stim[stim["trial_type"].isin(tasks)]
    onsets = np.sort(blocks["onset"].to_numpy(float))
    gaps = [
        onsets[onsets > o][0] - (o + d)
        for o, d in zip(blocks["onset"], blocks["duration"])
        if (onsets > o).any()
    ]
    rest = float(np.median(gaps)) if gaps else float("inf")
    return float(blocks["duration"].median()) + rest, rest


def design_highpass(stim: pd.DataFrame, tasks) -> float:
    """The high-pass a block design allows, in Hz: min(0.01, 1/(2T)), T one cycle of the
    design (design_timing), so drift removal stays below the task's own frequency 1/T."""
    return min(0.01, 1 / (2 * design_timing(stim, tasks)[0]))


def glm_hrf(
    conc,
    short_channels,
    long_channels,
    stim: pd.DataFrame,
    nuisance=None,
    basis=None,
    return_fit: bool = False,
    nonnegative_scalp: bool = False,
    scalp: bool = True,
    drift_hz: float = 0.005,
    ar_order: int = 30,
):
    """Model each condition's response, then reconstruct only the modelled part.

    Drift and scalp get their own regressors, so zeroing every non-HRF beta before
    predicting leaves the task response with those components already accounted for
    rather than merely filtered out.

    nuisance: the scalp regressors, e.g. from tcca_regressors; the average of the
        short channels if unset.
    basis: the response's shape; gaussian_basis(stim) if unset, which learns it from
        the data. A fixed shape such as glm.Gamma(tau=0 * units.s, sigma=3 * units.s)
        only scales one curve: where the real response rises more slowly, it
        misjudges its size, down to the wrong sign; the Gaussian basis agrees far
        better with the SCR block average.
    nonnegative_scalp: hold the scalp regressor's weight (the average of the short
        channels) at 0 or above, as SCR does its short channels' (see
        _without_negative_scalp). Only with that regressor: a tCCA component's sign
        is arbitrary.
    scalp: False for no scalp regressor at all, where the scalp was removed before
        (short_channel_regression): a second one would fit the scalp the first left
        behind against the task, and inflate the responses.
    ar_order: the order of the AR model of the noise, in samples (ar_irls.fit).
    drift_hz: the highest drift cosine, in Hz: half the design's high-pass
        (design_highpass), so drift stays below the task's frequency.
    """
    ts_long = conc.sel(channel=long_channels).transpose("channel", "chromo", "time")
    ts_short = conc.sel(channel=short_channels).transpose("channel", "chromo", "time")
    if nonnegative_scalp and nuisance is not None:
        raise ValueError(
            "nonnegative_scalp needs the average short-channel regressor: "
            "the sign of a tCCA component is arbitrary"
        )
    if not scalp and (nuisance is not None or nonnegative_scalp):
        raise ValueError(
            "scalp=False leaves out the scalp regressor: no nuisance or nonnegative_scalp with it"
        )
    if nuisance is None and scalp:
        nuisance = glm.design_matrix.average_short_channel_regressor(ts_short)
    if basis is None:
        basis = gaussian_basis(stim)

    design = (
        _within_recording(glm.design_matrix.hrf_regressors(ts_long, stim, basis))
        & drift_cosine_regressors(ts_long, fmax=drift_hz * units.Hz)  # per trial_type
    )
    if nuisance is not None:
        design = design & nuisance

    # glm.fit(ts_long, design, noise_model="ar_irls", ar_order=30), but faster
    results = ar_irls.fit(ts_long, design, ar_order=ar_order)
    if nonnegative_scalp:
        results = _without_negative_scalp(ts_long, design, results, ar_order)
    betas = results.sm.params
    is_hrf = xr.DataArray(
        [str(r).startswith("HRF") for r in betas.regressor.values],
        dims="regressor",
        coords={"regressor": betas.regressor},
    )
    prediction = (
        glm.predict(ts_long, betas.where(is_hrf, 0), design)
        .transpose("channel", "chromo", "time")
        .assign_coords(time=ts_long.time)
    )
    return (prediction, results, design, basis) if return_fit else prediction


def _within_recording(design):
    """The response regressors, those whose bump lies beyond the recording zeroed.

    A condition starting shortly before the recording ends (an "end experiment"
    marker, say) has late bumps with no data under them. cedalion scales every
    regressor to a peak of 1, which turns such a bump into 0/0 (no fit at all) or its
    faint tail into a full regressor. Zeroed rather than removed, so every fit keeps
    the same regressors and the weight comes out exactly 0 (with 0 variance), as in
    _without_negative_scalp.
    """
    X = design.common
    values = np.nan_to_num(
        X.isel({d: 0 for d in X.dims if d not in ("time", "regressor")})
        .transpose("time", "regressor")
        .values
    )
    names = [str(r) for r in X.regressor.values]
    outside = ~values.any(axis=0)
    if sum(n.startswith("HRF") for n in names) > len({n.rsplit(" ", 1)[0] for n in names}):
        peak = values.argmax(axis=0)  # a row of bumps: each peaks inside, or is cut
        outside |= (peak == 0) | (peak == len(values) - 1)
    if not outside.any():
        return design
    conditions = list(
        dict.fromkeys(
            n.removeprefix("HRF ").rsplit(" ", 1)[0] for n, out in zip(names, outside) if out
        )
    )
    print(
        f"glm: {int(outside.sum())} of {len(names)} response regressors lie outside "
        f"the recording and get no weight (the response of "
        f"{', '.join(repr(c) for c in conditions)} is modelled only as far as the "
        f"recording reaches)"
    )
    keep = xr.DataArray(~outside, dims="regressor", coords={"regressor": X.regressor})
    return glm.design_matrix.DesignMatrix(
        common=X.fillna(0).where(keep, 0), channel_wise=design.channel_wise
    )


def _without_negative_scalp(ts_long, design, results, ar_order: int = 30):
    """The fits whose scalp weight came out negative, fitted again without the scalp
    regressor, so its weight is 0: the best fit with that weight held at 0 or above.

    A long channel can take in scalp signal, not subtract an inverted copy of it. The
    regressor's column is zeroed rather than removed, so every fit keeps the same
    regressors and the zeroed weight comes out exactly 0 (with 0 variance). The
    standard errors of those fits treat that 0 as known, so are slightly optimistic.
    """
    negative = results.sm.params.sel(regressor="short") < 0
    held = [
        f"{c} {h}"
        for c in negative.channel.values
        for h in negative.chromo.values
        if bool(negative.sel(channel=c, chromo=h))
    ]
    print(
        f"scalp weight held at 0 in {len(held)} of {negative.size} fits (channel x "
        f"chromophore)" + (f": {', '.join(held)}" if held else "")
    )
    if not negative.any():
        return results
    channels = negative.channel.values[negative.any("chromo").values]
    zeroed = glm.design_matrix.DesignMatrix(
        common=design.common.where(design.common.regressor != "short", 0),
        channel_wise=design.channel_wise,
    )
    refit = ar_irls.fit(ts_long.sel(channel=channels), zeroed, ar_order=ar_order)
    results = results.copy()
    for channel in channels:
        for chromo in negative.chromo.values:
            if negative.sel(channel=channel, chromo=chromo):
                results.loc[channel, chromo] = refit.loc[channel, chromo].item()
    return results


def glm_response(
    results,
    design,
    basis,
    conc,
    stim: pd.DataFrame,
    trial_types,
    blocks: dict,
    before_s: float,
    after_s: float,
    event_related: bool = False,
):
    """Each condition's response as the fitted GLM has it, ±1 standard error: the GLM's
    counterpart of block_average.

    Both are the response regressors weighted by the fitted weights, r = K β, with
    standard error √(K Σ Kᵀ), Σ the weights' covariance from the fit (exact; cedalion's
    predict_with_uncertainty samples it instead). They differ in K:

    - block designs (default): the response regressors block-averaged around each
      condition's onsets, exactly as block_average averages the data. So r is the
      model's prediction block-averaged, comparable with SCR's block average, and
      like it holding whatever of the neighbouring blocks overlaps.
    - event_related: the basis laid out from the onset (cedalion's
      hrf_extract_regressors), so r is the response to one event, free of the
      neighbouring events, which overlap when trials are a few seconds apart. Only
      for the conditions the GLM modelled. In a regular block design, where a block
      recurs before its response ends, it is poorly determined.

    results, design, basis: the fit (see glm_hrf's return_fit; or its fit_arrays).
    Returns (response, se), each (trial_type, channel, chromo, reltime).
    """
    fit = fit_arrays(results)
    params, cov = fit["params"], fit["cov"]
    weigh = lambda K: _weigh(params, cov, K)

    if event_related:
        regressors = [str(r) for r in params.regressor.values]
        modelled = [
            t
            for t in trial_types
            if any(r == f"HRF {t}" or r.startswith(f"HRF {t} ") for r in regressors)
        ]
        parts = [
            weigh(
                hrf_extract_regressors(conc, stim[stim["trial_type"] == t], basis)
                .common.rename(time="reltime")
                .sel(reltime=slice(-before_s, blocks[t] + after_s))
            )
            for t in modelled
        ]
        index = pd.Index(modelled, name="trial_type")
        response = xr.concat([r for r, _ in parts], dim=index, join="outer")
        se = xr.concat([e for _, e in parts], dim=index, join="outer")
    else:
        response, se = weigh(
            _response_regressors(design, stim, trial_types, blocks, before_s, after_s)
        )
    order = ("trial_type", "channel", "chromo", "reltime")
    return response.transpose(*order), se.transpose(*order)


def _weigh(params, cov, K):
    """K β and its standard error √(K Σ Kᵀ), for weights K with a "regressor" dimension."""
    names = list(K.regressor.values)
    var = xr.dot(
        K.rename(regressor="regressor_r"),
        cov.sel(regressor_r=names, regressor_c=names),
        K.rename(regressor="regressor_c"),
        dim=["regressor_r", "regressor_c"],
    )
    return xr.dot(K, params.sel(regressor=names), dim="regressor"), np.sqrt(var.clip(min=0))


def _response_regressors(design, stim, trial_types, blocks, before_s, after_s):
    """The response regressors block-averaged around each condition's onsets, baselined
    as the data is: (trial_type, regressor, chromo, reltime)."""
    names = [str(r) for r in design.common.regressor.values if str(r).startswith("HRF")]
    X = (
        design.common.sel(regressor=names)
        .rename(regressor="channel")
        .transpose("channel", "chromo", "time")
    )
    # the design keeps the data's times, but not always their unit or sample
    # numbers (tCCA's regressors come without them), which the epoching needs
    X = X.assign_coords(samples=("time", np.arange(X.sizes["time"])))
    X.time.attrs["units"] = "s"
    M, _ = block_average(X, stim, trial_types, names, blocks, before_s, after_s, verbose=False)
    return M.rename(channel="regressor")


def glm_block_contrast(
    results,
    design,
    stim: pd.DataFrame,
    task: str,
    blocks: dict,
    minus: str | None = None,
    before_s: float = 5.0,
    start_s: float = 3.0,
    end_s: float = 3.0,
):
    """The fitted GLM's mean response to `task` over its block, as one linear combination
    of the betas, its standard error and degrees of freedom: (value, se, df), each
    (channel, chromo); value and se in µM. The standard error comes from the spectrum of
    the fit's residuals, not from the fit's own covariance (ar_irls.spectral_covariance).

    A task has one beta per basis function, none of which is its response alone. The
    combination K is the response regressors averaged over block_means' window (from
    `start_s` after the onset to `end_s` after the block), minus the `before_s` before
    it, so K β is the GLM's block value.
    minus: another task, K_task − K_minus, with the covariance between the two tasks'
    betas from the same fit.
    """
    tasks = [task] + ([] if minus is None else [minus])
    M = _response_regressors(design, stim, tasks, blocks, before_s, end_s)

    def mean_over_block(t):
        one = M.sel(trial_type=t, drop=True)
        return one.sel(reltime=(one.reltime >= start_s) & (one.reltime < blocks[t] + end_s)).mean(
            "reltime"
        )

    K = mean_over_block(task) if minus is None else mean_over_block(task) - mean_over_block(minus)
    fit = fit_arrays(results)
    value = xr.dot(K, fit["params"].sel(regressor=list(K.regressor.values)), dim="regressor")
    se, df = xr.full_like(value, np.nan, dtype=float), xr.full_like(value, np.nan, dtype=float)
    fits = fit["spectral"]
    for where in np.ndindex(*fits.shape):
        at = {dim: fits[dim].values[i] for dim, i in zip(fits.dims, where)}
        spectral = fits.values[where]
        weights = (
            K.sel({dim: v for dim, v in at.items() if dim in K.dims})
            .reindex(regressor=spectral["regressors"], fill_value=0)
            .values
        )
        variance, freedom = ar_irls.contrast(spectral, np.asarray(weights, float))
        se.loc[at], df.loc[at] = np.sqrt(variance), freedom
    return value, se, df


def glm_cleaned(conc_long: xr.DataArray, results, design) -> xr.DataArray:
    """The data a GLM was fitted on, minus what it attributed to drift and the scalp:
    the measurement with only the task response (and noise) left, (channel, chromo,
    time). Its blocks can be averaged and compared like SCR's."""
    data = conc_long.pint.dequantify() if hasattr(conc_long, "pint") else conc_long
    data = data.transpose("channel", "chromo", "time")
    betas = fit_arrays(results)["params"]
    is_hrf = xr.DataArray(
        [str(r).startswith("HRF") for r in betas.regressor.values],
        dims="regressor",
        coords={"regressor": betas.regressor},
    )
    nuisance = (
        glm.predict(data, betas.where(~is_hrf, 0), design)
        .transpose("channel", "chromo", "time")
        .assign_coords(time=data.time)
    )
    return data - nuisance


def glm_arrays(
    conc,
    time,
    events,
    short,
    tasks,
    scalp="regressor",
    shape: str = "gaussian",
    before_s: float = 2.0,
    after_s: float | None = None,
    spacing_s: float = 2.0,
    width_s: float | None = None,
):
    """arrays.glm: the pipeline's filter(suggest_filter), glm() and statistics(beta=True)
    on plain arrays, labelled here and unlabelled again (see arrays.glm)."""
    from .block import block_durations
    from .processing import freq_filter

    tasks, short = list(tasks), np.asarray(short, dtype=bool)
    names = [f"c{i}" for i in range(conc.shape[1])]
    data = xr.DataArray(
        np.transpose(np.asarray(conc, dtype=float), (2, 1, 0)),
        dims=("chromo", "channel", "time"),
        coords={
            "chromo": ["HbO", "HbR"],
            "channel": names,
            "time": np.asarray(time, dtype=float),
            "samples": ("time", np.arange(len(time))),
        },
    )
    data.time.attrs["units"] = "s"
    data = data.pint.quantify("micromolar")
    stim = pd.DataFrame(
        [(float(o), float(d), 1.0, str(c)) for o, d, c in events],
        columns=["onset", "duration", "value", "trial_type"],
    )
    task_stim = stim[stim["trial_type"].isin(tasks)]
    _, rest_s = design_timing(stim, tasks)
    resolved_after_s = min(12.0, rest_s) if after_s is None else float(after_s)
    baseline_s = min(5.0, rest_s)
    highpass = design_highpass(stim, tasks)
    passed = int(highpass * 1e5) / 1e5  # suggest_filter's rounding, so it stays below
    if scalp not in ("regressor", "scr", None):
        raise ValueError(f'scalp: "regressor", "scr" or None, not {scalp!r}')
    filtered = freq_filter(data, passed, 0.0) if passed > 0 else data
    if scalp == "scr":
        from .arrays import short_channel_regression

        bare = filtered.pint.dequantify()
        values = bare.transpose("time", "channel", "chromo").values
        corrected, _, _ = short_channel_regression(values, short)
        filtered = bare.copy(data=np.transpose(corrected, (2, 1, 0))).pint.quantify("micromolar")
    long = [n for n, s in zip(names, short) if not s]
    _, results, design, basis = glm_hrf(
        filtered,
        [n for n, s in zip(names, short) if s],
        long,
        task_stim,
        basis=response_basis(task_stim, shape, before_s, resolved_after_s, spacing_s, width_s),
        return_fit=True,
        scalp=scalp == "regressor",
        drift_hz=highpass / 2,
    )
    fit = fit_arrays(results)
    blocks = block_durations(stim, tasks)

    def plain(a, *dims):
        return np.asarray(a.transpose(*dims).values, dtype=float)

    shape_ = (len(tasks), len(long), 2)
    value, se, df = np.empty(shape_), np.empty(shape_), np.empty(shape_)
    contrast = np.full((3, len(tasks)) + shape_, np.nan)
    for i, task in enumerate(tasks):
        found = glm_block_contrast(fit, design, stim, task, blocks, before_s=baseline_s)
        value[i], se[i], df[i] = (plain(a.sel(channel=long), "channel", "chromo") for a in found)
        for j, other in enumerate(tasks[i + 1 :], i + 1):
            found = glm_block_contrast(fit, design, stim, task, blocks, other, baseline_s)
            v, s, d = (plain(a.sel(channel=long), "channel", "chromo") for a in found)
            contrast[:, i, j] = v, s, d
            contrast[:, j, i] = -v, s, d

    try:
        response, response_se = glm_response(
            fit, design, basis, filtered, stim, tasks, blocks, before_s, resolved_after_s
        )
        measured, _ = block_average(
            glm_cleaned(filtered.sel(channel=long), fit, design),
            stim,
            tasks,
            long,
            blocks,
            before_s,
            resolved_after_s,
            verbose=False,
        )
        response, response_se, measured = xr.align(
            response,
            response_se,
            measured.pint.dequantify() if hasattr(measured, "pint") else measured,
            join="outer",
        )
        order = ("trial_type", "reltime", "channel", "chromo")
        picked = dict(trial_type=tasks, channel=long, chromo=["HbO", "HbR"])
        reltime = np.asarray(response.reltime.values, dtype=float)
        model_values = plain(response.reindex(trial_type=tasks).sel(picked), *order)
        model_se_values = plain(response_se.reindex(trial_type=tasks).sel(picked), *order)
        measured_values = plain(measured.reindex(trial_type=tasks).sel(picked), *order)
    except ValueError as error:
        if "no condition had a usable block" not in str(error):
            raise
        empty_curves = np.empty((len(tasks), 0, len(long), 2), dtype=float)
        reltime = np.empty(0, dtype=float)
        model_values = model_se_values = measured_values = empty_curves
    return dict(
        long=np.flatnonzero(~short),
        value=value,
        se=se,
        df=df,
        contrast_value=contrast[0],
        contrast_se=contrast[1],
        contrast_df=contrast[2],
        reltime=reltime,
        model=model_values,
        model_se=model_se_values,
        measured=measured_values,
        highpass_hz=passed,
        drift_hz=highpass / 2,
        before_s=float(before_s),
        after_s=resolved_after_s,
        baseline_s=baseline_s,
        blocks=blocks,
    )
