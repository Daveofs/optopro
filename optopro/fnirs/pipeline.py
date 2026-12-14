import copy
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from optopro import _cedalion as cedalion
import optopro._cedalion.nirs  # noqa: F401  (makes cedalion.nirs reachable)
import optopro._cedalion.sigproc.frequency  # noqa: F401  (makes cedalion.sigproc.frequency reachable)
import optopro._cedalion.sigproc.motion_correct  # noqa: F401  (makes cedalion.sigproc.motion_correct reachable)
from optopro._cedalion import units
from optopro._cedalion.dataclasses.recording import Recording

from ..base import Pipeline, filter_name, step
from ..io import check_stim
from ..numerics import check_band, scholkmann_dpf
from ..plots import fnirs as figures
from ..plots.brain import head_geometry
from ..constants import HEAD_VIEWS, REGIONS
from ..plots.figures import plot_compare, plot_compare_many, plot_stage
from ..regions import activation_by_region, assign, by_region
from ..statistics import channel_tests, estimate_tests
from ..steps import detail
from .arrays import MAX_FRACTION, THRESHOLDS
from .block import BLOCK_AVERAGE, block_average, block_durations, block_means, task_response
from .glm import (
    GLMModel,
    design_highpass,
    design_timing,
    glm_block_contrast,
    glm_hrf,
    response_basis,
)
from .processing import (
    backlight_correct,
    failing_windows,
    imu_signals,
    judged,
    motion_windows,
    repaired_inside,
    cardiac_power,
    cardiac_prune,
    coefficient_of_variation,
    concentrations,
    cv_prune,
    interpolate_samples,
    optical_density,
    pairs_text,
    peak_spectral_power,
    psp_prune,
    require_usable,
    rest_mask,
    scalp_coupling,
    sci_prune,
    short_channel_regression,
    signal_to_noise,
    snr_prune,
    split_channels,
    to_seconds,
)
from .params import Params
from ..plots.scheme import themed


WINDOWED = ("snr", "cv", "sci", "psp")  # the quality steps that judge windows


class fNIRSPro(Pipeline):
    """fNIRS Processing

    The stages build on each other: amp -> od -> conc. amp is the raw light, od is
    computed from it, conc (Beer-Lambert) from od. Changing a stage resets the ones
    after it, steps included: change amp, and od and conc are computed anew. Each step
    changes one stage.

    rec: cedalion Recording. Its timeseries are normalised to seconds in place (see
        to_seconds). rec.stim must be a table of blocks, one row per block, set before
        building fNIRSPro (see check_stim; an example in constants.STIM_EXAMPLE)
    params: see Params. Frozen, because stages already computed cannot pick up a
        changed value.
    name: what to call this recording in figures, e.g. "tempComp on"; it names the two
        sides when pipelines of different recordings are compared (plot_response's
        compare=), where the steps applied may be the same.
    """

    STAGES = ("amp", "od", "conc")
    STAGE_NAMES = {
        "amp": "Light intensity",
        "od": "Optical density",
        "conc": "Concentration",
    }

    def __init__(self, rec: Recording, params: Params = Params(), name: str | None = None):
        assert isinstance(rec, Recording), (
            "rec must be a Recording object -> rec = read_snirf(snirf_path)[0], from optopro"
        )
        super().__init__()
        self.rec = to_seconds(rec)
        check_stim(self.rec.stim, self._end_s, allow_empty=True)
        self.params = params
        self.name = name
        self._amp = self.rec["amp"]
        self._od = None  # computed from amp when first used
        self._conc = None  # computed from od when first used
        self._model = None  # the GLM's fit, once glm() is applied (see _measured)

    # --- stages -----------------------------------------------------------------

    @property
    def amp(self) -> xr.DataArray:
        """Amplitude: the light intensity measured, per channel and wavelength, as the
        SNIRF file holds it."""
        return self._amp

    @amp.setter
    def amp(self, value: xr.DataArray):
        self._amp, self._od, self._conc = value, None, None
        # a step's amp carries the od steps before it (amp follows od, see od), so only the
        # steps on conc are lost; amp set directly may not carry them
        self._forget_after("od" if self._stepping else "amp")

    @property
    def od(self) -> xr.DataArray:
        """Optical density, computed from amp: the logarithm of its change, -log(amp /
        its mean over time) (optical_density), so amp must have no missing samples and
        none at or below zero (see interpolate)."""
        if self._od is None:
            require_usable(
                self.amp,
                "Optical density (a logarithm) cannot take "
                "missing samples or samples at or below zero",
            )
            self._od = optical_density(self.amp)
        return self._od

    @od.setter
    def od(self, value: xr.DataArray):
        # amp follows od: od = -log(amp / its mean) is exactly invertible, so an amp step
        # after an od step (a quality check after tddr) works on the corrected light and
        # keeps the od step; od recomputed from it differs by a constant per channel
        mean = self._amp.mean("time").sel(channel=value.channel)
        self._amp = (mean * np.exp(-value)).transpose(*self._amp.dims)
        self._od, self._conc = value, None
        self._forget_after("od")

    @property
    def conc(self) -> xr.DataArray:
        """HbO/HbR concentrations, computed from od (modified Beer-Lambert law,
        concentrations): Prahl's extinction spectrum, and the differential pathlength
        factor from the subject's age (scholkmann_dpf, params.subject_age)."""
        if self._conc is None:
            distances = cedalion.nirs.channel_distances(self.od, self.geo3d)
            self._conc = concentrations(self.od, distances, self.params.subject_age)
        return self._conc

    @conc.setter
    def conc(self, value: xr.DataArray):
        self._conc = value
        if not self._stepping:  # set directly: the steps cannot say what changed
            self._log.append(
                dict(
                    name="conc set directly",
                    stage="conc",
                    method="conc set directly",
                    arguments={},
                    function="set by the user (o.conc = ...)",
                    libraries=[],
                    notes={},
                )
            )
            if self._model is not None:
                print(
                    "conc set directly: the GLM's fit no longer describes it, so the "
                    "responses are now block averages of the new conc"
                )
                self._model = None

    def _conversions(self) -> dict:
        return {
            "od": ("optical density", detail("optopro.optical_density", "optopro")),
            "conc": (
                "concentrations",
                detail(
                    "optopro.concentrations (Prahl spectrum from cedalion)",
                    ["optopro", "cedalion"],
                    spectrum="prahl",
                    dpf=f"scholkmann_dpf(age={self.params.subject_age})",
                ),
            ),
        }

    @property
    def method(self) -> str | None:
        """The method applied to conc, if any: "scr", "glm", or "scr+glm" (SCR, then
        the GLM on what it left)."""
        applied = [m for m in ("scr", "glm") if m in self._names()]
        return "+".join(applied) or None

    # --- steps on amp -----------------------------------------------------------

    @step("amp", "xarray.DataArray.sel (time slice)", "xarray")
    def crop(self, start_s: float = 0.0, end_s: float | None = None) -> "fNIRSPro":
        """Keep the recording from start_s to end_s (s; None: to its end), e.g. to leave out
        a restless start: amp and the recording's other timeseries and aux alike, and the
        blocks wholly inside (a block an edge cuts is dropped). The times stay as recorded.
        Best first: every later step then sees only what is kept."""
        end = self._end_s if end_s is None else end_s
        if not 0 <= start_s < end:
            raise ValueError(f"crop: start_s={start_s} and end_s={end_s}: 0 <= start_s < end_s")
        rec = copy.copy(self.rec)  # a new one: a copy of this pipeline shares the old
        rec.timeseries = {k: v.sel(time=slice(start_s, end)) for k, v in rec.timeseries.items()}
        rec.aux_ts = {k: v.sel(time=slice(start_s, end)) for k, v in rec.aux_ts.items()}
        stim = rec.stim
        inside = (stim.onset >= start_s) & (stim.onset + stim.duration <= end)
        rec.stim = stim[inside].reset_index(drop=True)
        self.rec = rec
        self._note(kept_s=round(end - start_s, 1), blocks_dropped=int((~inside).sum()))
        return self.amp.sel(time=slice(start_s, end))

    @step("amp", "optopro.backlight_correct", "optopro")
    def backlight_correction(self) -> "fNIRSPro":
        """Subtract the backlight reference (amp_02) from amp, on every channel alike (see
        backlight_correct). Apply it only once what amp_02 holds is settled.

        What falls to zero or below, interpolate() handles next; then snr() and sci()
        the channels at the noise floor that can pass both (see backlight_correct).
        """
        self._note(
            reference="amp_02" if "amp_02" in self.rec.timeseries else "none in this recording"
        )
        return backlight_correct(self.rec, self.amp)

    @step("amp", "optopro.interpolate_samples (numpy.interp)", ["optopro", "numpy"])
    def interpolate(
        self,
        nan: bool = True,
        negative: bool = True,
        max_gap_s: float | None = None,
        max_fraction: float | None = None,
    ) -> "fNIRSPro":
        """Interpolate amp's unusable samples, or drop the channel where they last too
        long (see interpolate_samples).

        Unusable: missing (nan) and at or below zero (negative), which optical density,
        a logarithm, cannot take. Needed before od whenever amp has them, e.g. after
        backlight_correction() or in recordings with dropouts.

        max_gap_s: the longest stretch filled, in seconds; max_fraction: the largest share
            of unusable samples filled; default params.interpolate_max_gap_s and
            params.interpolate_max_fraction.
        """
        if max_gap_s is None:
            max_gap_s = self.params.interpolate_max_gap_s
            self._note(max_gap_s=max_gap_s)
        if max_fraction is None:
            max_fraction = self.params.interpolate_max_fraction
            self._note(max_fraction=max_fraction)
        return interpolate_samples(self.amp, nan, negative, max_gap_s, max_fraction)

    @step("amp", "optopro.signal_to_noise (mean / std per window)", "optopro")
    def snr(
        self,
        threshold: float = THRESHOLDS["snr"],
        window_length=10 * units.s,
        max_fraction: float = MAX_FRACTION,
    ) -> "fNIRSPro":
        """Drop the channels whose signal-to-noise ratio is below `threshold` in more than
        `max_fraction` of the windows, each `window_length` long, at any wavelength (see
        quality)."""
        return snr_prune(self.amp, threshold, window_length, max_fraction)

    @step("amp", "optopro.coefficient_of_variation (scipy.signal.detrend)", ["optopro", "scipy"])
    def cv(
        self,
        threshold: float = THRESHOLDS["cv"],
        window_length=30 * units.s,
        max_fraction: float = MAX_FRACTION,
        flat: float = 0.001,
    ) -> "fNIRSPro":
        """Drop the channels whose baseline is unstable, a coefficient of variation above
        `threshold` in more than `max_fraction` of the windows, each `window_length` long, or
        flat, below `flat` over the whole recording; at any wavelength (see quality)."""
        return cv_prune(self.amp, threshold, window_length, max_fraction, flat)

    @step("amp", "optopro.cardiac_power (scipy.signal.welch)", ["optopro", "scipy"])
    def cardiac(self, threshold: float = THRESHOLDS["cardiac"], band=(0.5, 2.5)) -> "fNIRSPro":
        """Drop the channels with too weak a heartbeat: less than `threshold` of their
        power in `band` (Hz), at any wavelength (see quality)."""
        return cardiac_prune(self.amp, threshold, band)

    @step("amp", lambda a: f"optopro.scalp_coupling, {pairs_text(a['pairs'])}", "optopro")
    def sci(
        self,
        threshold: float = THRESHOLDS["sci"],
        window_length=5 * units.s,
        max_fraction: float = MAX_FRACTION,
        pairs="mean",
    ) -> "fNIRSPro":
        """Drop the badly scalp-coupled channels: those whose scalp coupling index is at
        or below `threshold` in any window, or in more than `max_fraction` of them, each
        `window_length` long (see quality).

        pairs: how the wavelength pairs' indices are combined: "mean", "min" (the worst
            pair, strictest), "max" (the best pair, most lenient), or one pair, e.g.
            (810, 850); see scalp_coupling.
        """
        return sci_prune(self.amp, window_length, threshold, max_fraction, pairs)

    @step("amp", lambda a: f"optopro.peak_spectral_power, {pairs_text(a['pairs'])}", "optopro")
    def psp(
        self,
        threshold: float = THRESHOLDS["psp"],
        max_fraction: float = MAX_FRACTION,
        window_length=5 * units.s,
        pairs="mean",
    ) -> "fNIRSPro":
        """Drop the channels whose peak spectral power is below `threshold` in more than
        `max_fraction` of the windows, each `window_length` long (see quality).

        pairs: how the wavelength pairs' values are combined: "mean", "min" (the worst
            pair, strictest), "max" (the best pair, most lenient), or one pair, e.g.
            (810, 850); see peak_spectral_power.
        """
        return psp_prune(self.amp, window_length, threshold, max_fraction, pairs)

    # --- steps on od ------------------------------------------------------------

    @step(
        "od",
        lambda a: (
            "cedalion.sigproc.motion_correct.tddr"
            + (", inside cedalion.sigproc.quality.id_motion's windows" if a["local"] else "")
        ),
        "cedalion",
    )
    def tddr(self, local: bool = False) -> "fNIRSPro":
        """Motion-correct od (temporal derivative distribution repair).

        TDDR repairs every sample, so a slow response shrinks along with the motion.
        local=True, experimental: TDDR's sample-to-sample changes only inside the motion
        windows cedalion's id_motion finds (constants.MOTION_WINDOWS, see motion_windows), the
        measured ones elsewhere. Where the signal is still moving when a window ends (a spike
        not yet back), the rest of that movement stays: each such window can leave a level
        shift, and over a recording they add up (tutorial_fNIRSPro shows it beside TDDR).

            o.tddr(local=True)
        """
        fixed = cedalion.sigproc.motion_correct.tddr(self.od)
        return repaired_inside(self.od, fixed, motion_windows(self.od)) if local else fixed

    @step("od", "optopro.extras.blissard_correct (port of BLISSARD)", ["optopro", "numpy"])
    def blissard(self) -> "fNIRSPro":
        """Remove the continuous, accelerometer-coupled motion from od (BLISSARD).

        TDDR handles abrupt motion, spikes and steps; BLISSARD the slower motion
        that follows the accelerometer. Apply it after tddr(): before it, or
        without it, BLISSARD spreads the spikes of abrupt motion into channels that
        had none (see optopro.extras.blissard_correct, an optional port).

        Slow: its ICA takes about 4 minutes on the test recording, shown by a
        progress bar.
        """
        if "tddr" not in self._names():
            raise ValueError(
                "o.tddr() first, then o.blissard(): BLISSARD spreads "
                "abrupt motion into clean channels unless TDDR has removed it"
            )
        from ..extras import blissard_correct

        return blissard_correct(self.od, self._accel(self.od))

    # --- filter, on any stage --------------------------------------------------

    @step(
        lambda a: a["stage"],
        "cedalion.sigproc.frequency.freq_filter (Butterworth, forwards and backwards)",
        "cedalion",
        name=filter_name,
    )
    def filter(self, stage: str, band: tuple[float, float]) -> "fNIRSPro":
        """Butterworth-filter one stage, forwards and backwards, so without phase shift.

        band: (fmin, fmax) in Hz, the two edges of what passes through. Only one of
            the three shapes below is ever used at a time, chosen by which side (if
            any) is 0 -- a 0 is not a literal cutoff frequency there, it is a
            sentinel meaning "no bound on this side":

                (fmin, 0)     high-pass: keeps everything ABOVE fmin, unbounded
                              above (up to the Nyquist frequency). fmax=0 means
                              "no upper bound", not "cut off at 0 Hz".
                (0, fmax)     low-pass: keeps everything BELOW fmax, unbounded
                              below, all the way down to 0 Hz -- i.e. the mean/DC
                              component is *included* in what passes through. This
                              is the only shape that leaves a signal's mean intact.
                (fmin, fmax)  band-pass: both nonzero; keeps only what lies between
                              them.

            SCR expects conc band-passed to (0.01, 0.5), 0.01-0.5 Hz; the GLM only
            high-passed to (0.01, 0), above 0.01 Hz, since its noise
            model needs the fast fluctuations.

        Like any step, it recomputes the stages after `stage`. amp can only be
        low-passed (fmin=0): a high-pass or band-pass excludes 0 Hz, removing amp's
        mean and making roughly half its samples negative -- and od takes their
        logarithm.
        """
        if stage not in self.STAGES:
            raise ValueError(
                f'stage must be one of {self.STAGES}, not {stage!r}: e.g. o.filter("conc", (0.01, 0.5))'
            )
        data = getattr(self, stage)
        fmin, fmax = check_band(
            band, float(cedalion.sigproc.frequency.sampling_rate(data).to("Hz").magnitude)
        )
        if stage == "amp" and fmin > 0:
            raise ValueError(
                f'amp can only be low-passed, o.filter("amp", (0, fmax)): '
                f"a high-pass makes intensities negative, and od takes "
                f"their logarithm. High-pass od or conc instead, e.g. "
                f'o.filter("conc", ({fmin}, {fmax}))'
            )
        self._note(butter_order=4)
        return cedalion.sigproc.frequency.freq_filter(
            data, fmin * units.Hz, fmax * units.Hz, butter_order=4
        )

    def suggest_filter(self, tasks: list[str] | str, glm: bool = True) -> tuple[float, float]:
        """The band for filter("conc", band) that this block design allows, ready to pass:

            o.filter("conc", o.suggest_filter(tasks)).scr().glm(tasks)   # (high-pass, 0)
            o.filter("conc", o.suggest_filter(tasks, glm=False)).scr()   # (high-pass, 0.5)

        The high-pass, in Hz: min(0.01, 1/(2T)), T one block of `tasks` plus the rest
        after it (design_highpass), rounded down so it stays below. Drift goes, the task's
        own rhythm (1/T) stays.
        glm: True when a GLM follows (alone or after SCR): no low-pass, since its noise
            model needs the fast fluctuations. False for SCR alone, whose block averages
            take a low-pass at 0.5 Hz, which removes the heartbeat (about 1-1.5 Hz) and
            leaves the haemodynamic response.
        """
        tasks = [tasks] if isinstance(tasks, str) else list(tasks)
        stim = self._blocks()
        unknown = [t for t in tasks if t not in set(stim["trial_type"])]
        if unknown:
            raise ValueError(
                f"no condition named {', '.join(map(repr, unknown))}: this recording has "
                f"{sorted(stim['trial_type'].unique())}"
            )
        cycle_s, _ = design_timing(stim, tasks)
        band = (int(design_highpass(stim, tasks) * 1e5) / 1e5, 0.0 if glm else 0.5)
        print(
            f"{filter_name({'band': band})}: the high-pass from one block and its rest "
            f"({cycle_s:.0f} s), "
            + (
                "no low-pass, for the GLM's noise model"
                if glm
                else "the low-pass for the heartbeat"
            )
        )
        return band

    def _accel(self, like: xr.DataArray) -> xr.DataArray:
        """The accelerometer on `like`'s time axis, for BLISSARD and tCCA."""
        imu = imu_signals(self.rec, like)
        return imu.sel(channel=[c for c in imu.channel.values if c.startswith("ACCEL")])

    # --- steps on conc: SCR, the GLM, or SCR then the GLM ----------------------

    @step(
        "conc",
        lambda a: (
            "optopro.extras.sensitivity.sensitivity_regression (Monte Carlo weights)"
            if a["sensitivity"] is not None
            else "optopro.short_channel_regression (scipy.optimize.nnls)"
        ),
        ["optopro", "scipy"],
    )
    def scr(self, sensitivity: str | None = None, factor: float | None = None) -> "fNIRSPro":
        """Regress the short channels out of the long ones.

        Expects conc band-passed first: o.filter("conc", (0.01, 0.5)); or only
        high-passed, o.filter("conc", (0.01, 0)), where the GLM follows (o.scr().glm()).

        sensitivity: the file of a Monte Carlo sensitivity of this montage (made once
            per cap size and layout by optopro.extras.sensitivity.head_sensitivity,
            and refused if its optodes lie elsewhere): each long
            channel's scalp signal is then predicted from the short channels near it,
            weighted by how much of its light passes through the scalp around each,
            and subtracted, scaled by one factor per channel (see
            sensitivity_regression there). Opt-in, experimental; tested against
            known responses in tutorial_GroundTruth.
        factor: with sensitivity, how much of the prediction to subtract, the same for every
            channel, from 0 (nothing) to 1 (all of it); by default fitted per channel.
        """
        if factor is not None and (sensitivity is None or not 0 <= factor <= 1):
            raise ValueError(
                f"factor={factor}: from 0 to 1, and only with sensitivity, which it "
                f"scales: o.scr(sensitivity=path, factor=1)"
            )
        short, long = self._split()
        self._note(short_channels=len(short), long_channels=len(long))
        if sensitivity is not None:
            from ..extras.sensitivity import _load_sensitivity, sensitivity_regression

            return sensitivity_regression(
                self.conc, _load_sensitivity(sensitivity), self.geo3d, short, long, factor=factor
            )
        return short_channel_regression(self.conc, short, long)

    @step(
        "conc",
        "cedalion.models.glm design, fitted with optopro.ar_irls (AR-IRLS)",
        ["cedalion", "optopro", "statsmodels"],
    )
    def glm(
        self,
        trial_types: list[str] | str | None = None,
        tcca: bool = False,
        basis=None,
        nonnegative_scalp: bool = False,
        event_related: bool = False,
        after_s: float | None = None,
        shape: str = "gaussian",
        before_s: float = 2.0,
        spacing_s: float = 2.0,
        width_s: float | None = None,
        delay_s: float = 0.0,
        drift_hz: float | None = None,
        ar_order: int = 30,
    ) -> "fNIRSPro":
        """Keep only the task responses a GLM models in conc.

        Expects conc high-passed first: o.filter("conc", (0.01, 0)), since the GLM
        models the drift with its own regressors. Not low-passed: its noise model
        needs the fast fluctuations.

        After scr() (o.scr().glm()), the GLM fits the responses to what SCR left,
        without a scalp regressor of its own: a second scalp correction would fit the
        scalp SCR left behind against the task. On known responses added to the
        test recording (tutorial_GroundTruth), this raised fewer false alarms than
        the GLM alone, and SCR alone lost more of the response.

        trial_types: the task conditions, each given a response to fit:
            o.glm(["Tap left", "Tap right"]), or one as a string. Required:
            the conditions left out (the rest blocks) are the baseline the tasks are
            measured against, and with every condition modelled none would remain.
        tcca: model the scalp and head motion with tCCA regressors, learnt from the
            short channels and the accelerometer during rest (von Lühmann's tCCA, an
            optional port: see optopro.extras.tcca_regressors), instead of the
            average of the short channels. Opt-in. tCCA learns from the blocks that
            are not in `trial_types`.
        shape: the response's shape (see response_basis): "gaussian", the default, a
            row of bumps whose weights learn the shape from the data; "gamma", one fixed
            curve, only its size fitted; "gamma+derivative", that curve and a shift in
            time. Its timing:
            before_s: how early before the onset the bumps start (gaussian), 2 s.
            spacing_s, width_s: the bumps' spacing and width (gaussian, 2 s and 2 s), or
                the curve's width (gamma, 3 s).
            delay_s: how long after the onset the curve starts (gamma), 0 s.
        basis: any cedalion basis function instead of `shape` and its timing.
        drift_hz: the highest drift cosine, in Hz; by default half the design's
            high-pass (see below).
        ar_order: the order of the noise's AR model, in samples, 30 by default: how far
            back the noise model looks (about 2 s at 13.7 Hz).
        event_related: for designs of short events a few seconds apart, whose
            responses overlap (e.g. trials of a sustained-attention task). The
            response plot_response and activation show is then the fitted response to
            one event of the condition, free of the neighbouring events; by default it
            is the model block-averaged like the data, as SCR's is, which suits block
            designs.
        after_s: how long after each block or event the response is modelled, and so
            how far plot_response and export_responses show it: 12 s by default, or the
            rest after the blocks where that is shorter (design_timing); 15 s with
            event_related. Longer means more weights to fit.

        The drift is modelled by cosines up to half the design's high-pass,
        min(0.01 Hz, 1/(2T)) with T one block plus the rest after it (design_highpass);
        filter conc with that high-pass first. A note says when conc was high-passed
        above it, which removes part of the task's own frequency, or when the design is
        so slow (1/(2T) below 0.002 Hz) that drift and task are hard to tell apart.
        nonnegative_scalp: hold the scalp regressor's weight at 0 or above, as SCR
            holds its short channels' weights: a long channel can take in scalp
            signal, not subtract an inverted copy of it. Opt-in; not with tcca, whose
            components have no fixed sign. Where the weight is held at 0, the
            standard errors (the GLM's band) are slightly optimistic, since they treat
            that 0 as known in advance.

        Takes about 30 s on the test recording, about 1 minute with tcca (see
        ar_irls.py for why, and how it compares with cedalion's fit).
        """
        stim, conc = self._blocks(), self.conc
        basis_given = basis is not None
        present = list(stim["trial_type"].unique())
        tasks = [trial_types] if isinstance(trial_types, str) else list(trial_types or [])
        unknown = [t for t in tasks if t not in present]
        if not tasks or unknown:
            raise ValueError(
                (
                    f"no condition named {', '.join(repr(t) for t in unknown)}. "
                    if unknown
                    else "the GLM needs to know which conditions are the tasks. "
                )
                + f"This recording has {present}: name the tasks, e.g. "
                f"o.glm([{present[0]!r}]); the conditions left out are the baseline "
                f"they are measured against"
            )
        task_stim = stim[stim["trial_type"].isin(tasks)]
        cycle_s, rest_s = design_timing(stim, tasks)
        after_s = after_s or (15 if event_related else min(12.0, rest_s))
        highpass = design_highpass(stim, tasks)
        passed = [
            e["arguments"]["band"][0]
            for e in self._log
            if e["method"] == "filter" and e["arguments"]["stage"] == "conc"
        ]
        if passed and max(passed) > highpass * 1.001:
            print(
                f"note: conc was high-passed at {max(passed):g} Hz, above this design's "
                f"{highpass:.3g} Hz (one block and its rest, {cycle_s:.0f} s): part of the "
                f'task\'s own frequency is filtered out; o.filter("conc", ({highpass:.3g}, 0))'
            )
        if 1 / (2 * cycle_s) < 0.002:
            print(
                f"note: one block and its rest last {cycle_s:.0f} s, so the task's frequency "
                f"is below 0.002 Hz, where drift and task are hard to tell apart"
            )
        if basis is None:
            basis = response_basis(task_stim, shape, before_s, after_s, spacing_s, width_s, delay_s)
        drift_hz = highpass / 2 if drift_hz is None else drift_hz
        after_scr = self.method == "scr"
        if after_scr and (tcca or nonnegative_scalp):
            raise ValueError(
                "after scr() the GLM has no scalp regressor: tcca and "
                "nonnegative_scalp only apply to the GLM alone, "
                "o.copy().glm(...)"
            )
        short, long = self._split(then_glm=after_scr)
        if any(e["method"] == "filter" and e["arguments"]["band"][1] > 0 for e in self._log):
            print(
                "note: low-passed before the GLM; its noise model needs the fast "
                'fluctuations: high-pass only, o.filter("conc", (0.01, 0))'
            )
        nuisance = None
        if tcca:
            from ..extras import tcca_regressors

            nuisance = tcca_regressors(
                conc.sel(channel=short).transpose("channel", "chromo", "time"),
                conc.sel(channel=long).transpose("channel", "chromo", "time"),
                self._accel(conc),
                rest_mask(stim, conc.time, tasks),
            )
        model, results, design, basis = glm_hrf(
            conc,
            short,
            long,
            task_stim,
            nuisance,
            basis,
            return_fit=True,
            nonnegative_scalp=nonnegative_scalp,
            scalp=not after_scr,
            drift_hz=drift_hz,
            ar_order=ar_order,
        )
        self._model = GLMModel(
            results, design, basis, event_related, after_s, conc.sel(channel=long), tasks
        )
        self._note(
            trial_types=list(tasks),
            after_s=after_s,
            drift_hz=round(drift_hz, 5),
            shape="custom basis" if basis_given else shape,
            scalp="removed by scr() before"
            if after_scr
            else "tCCA"
            if tcca
            else "average of the short channels",
        )
        return model

    def _split(self, then_glm: bool = False):
        """conc's (short, long) channels; refuses a second method on the same conc,
        except the GLM after SCR (`then_glm`)."""
        if self.method is not None and not then_glm:
            raise ValueError(
                f"{self.method} is already applied; to compare methods, "
                f"give each its own copy: o.copy().scr() and o.copy().glm()"
                f"; SCR then the GLM is o.scr().glm(), in that order"
            )
        if not any(e["method"] == "filter" for e in self._log):
            print(
                'note: nothing has been filtered; e.g. o.filter("conc", (0.01, 0.5)) '
                'for scr(), o.filter("conc", (0.01, 0)) for glm()'
            )
        short, long = split_channels(
            self.conc, self.geo3d, self.params.short_range, self.params.long_range
        )
        # SCR and the GLM model the scalp from the short channels; without any, the
        # GLM's scalp regressor is NaN and the fit fails deep inside statsmodels
        for name, channels in [("short", short), ("long", long)]:
            if len(channels) == 0:
                droppers = [
                    s
                    for s in self._names()
                    if s in ("interpolate", "snr", "cv", "cardiac", "sci", "psp")
                ]
                raise ValueError(
                    f"no {name} channels left after {', '.join(droppers) or 'the steps'}"
                    f": SCR and the GLM need both short and long channels. Leave out the "
                    f"step that dropped them, or loosen it, e.g. o.sci(threshold=0.3); "
                    f"o.quality() on a copy from before the step shows why it drops "
                    f"what it drops."
                )
        return short, long

    # --- fixed inputs -----------------------------------------------------------

    @cached_property
    def geo3d(self):
        return self.rec.geo3d.drop_duplicates("label")

    @cached_property
    def dpf(self):
        wavelength = self.rec["amp"].wavelength
        return xr.DataArray(
            scholkmann_dpf(wavelength.values, self.params.subject_age),
            dims="wavelength",
            coords={"wavelength": wavelength},
        )

    @property
    def head(self):
        """A standard head with this montage snapped to its scalp.

        Slow, so built once and shared with every copy, before or after it is built.
        """
        if "head" not in self._shared:
            self._shared["head"] = head_geometry(self.geo3d)
        return self._shared["head"]

    def _blocks(self) -> pd.DataFrame:
        """rec.stim, checked to be a table of blocks (see check_stim): checked again
        where it is used, since it can be replaced after the pipeline is built."""
        return check_stim(self.rec.stim, self._end_s)

    @property
    def _end_s(self) -> float:
        """The recording's length, in seconds."""
        return float(self.rec["amp"].time[-1])

    def _long(self, data) -> list:
        """data's long channels."""
        _, long = split_channels(data, self.geo3d, self.params.short_range, self.params.long_range)
        return long

    @property
    def long_channels(self) -> list[str]:
        """The long channels left after the steps applied so far, in the recording's
        order: the ones plot_response and export_responses take.

            scr.plot_response(scr.long_channels[0], "letters")

        Short channels measure the scalp, not the cortex, and have no response of
        their own to plot.
        """
        return [str(c) for c in self._long(self.amp)]

    @cached_property
    def tasks(self) -> list[str]:
        """The conditions worth plotting, in a stable order, for iterating over.

        Conditions whose blocks do not fit inside the recording are left out, so a
        loop over this does not trip on one. Which those are is settled by running
        the real epoching on a single channel rather than by re-deriving the window
        arithmetic here, and quietly, since plotting reports it again anyway.

        Judged with 2 s before and 5 s after each block; a GLM modelled further
        (glm()'s after_s) can still drop more.
        """
        amp = self.rec["amp"]
        stim = self._blocks()
        trial_types = sorted(str(t) for t in stim["trial_type"].unique())
        try:
            hrf, _ = block_average(
                amp,
                stim,
                trial_types,
                amp.channel.values[:1],
                block_durations(stim, trial_types),
                before_s=2,
                after_s=5,
                verbose=False,
            )
        except ValueError:  # nothing survived at all
            return []
        return [str(t) for t in hrf.trial_type.values]

    # --- signal quality, of amp as it is now ------------------------------------

    def quality(self, measure: str | None = None, window_length=5 * units.s, pairs="mean"):
        """How good each channel is, on amp as it is now; the steps snr(), cv(),
        cardiac(), sci() and psp() drop channels by these measures.

            o.quality()          # one row per channel: the median window of each, at
                                 # the worst wavelength where it is per wavelength
            o.quality("snr")     # per channel, wavelength and 10 s window
            o.quality("cv")      # per channel, wavelength and 30 s window
            o.quality("cardiac") # per channel and wavelength
            o.quality("sci")     # per channel and 5 s window, (channel, time)
            o.quality("psp")

        - SNR: mean over standard deviation of the intensity, per window.
        - CV: the detrended intensity's standard deviation over its mean, per window.
        - cardiac: the share of the power in the heartbeat band, 0.5-2.5 Hz.
        - SCI, scalp coupling index: how alike the heartbeat is at every wavelength.
        - PSP, peak spectral power: how strong that shared heartbeat is (Pollonini et
          al. 2016; cedalion's scale, half of Pollonini's, so his 0.1 is 0.05 here).
        pairs: how SCI and PSP combine the wavelength pairs: "mean", "min", "max", or
            one pair such as (810, 850) (see scalp_coupling).
        """
        if measure == "snr":
            return signal_to_noise(self.amp)
        if measure == "cv":
            return coefficient_of_variation(self.amp)
        if measure == "cardiac":
            return cardiac_power(self.amp)
        if measure == "sci":
            return scalp_coupling(self.amp, window_length, pairs)
        if measure == "psp":
            return peak_spectral_power(self.amp, window_length, pairs)
        if measure is not None:
            raise ValueError(
                f'measure: "snr", "cv", "cardiac", "sci" or "psp" for the values in full, or '
                f"none for the table; not {measure!r}"
            )
        sci = scalp_coupling(self.amp, window_length, pairs)
        psp = peak_spectral_power(self.amp, window_length, pairs)
        table = pd.DataFrame(
            {
                "SNR (median window)": signal_to_noise(self.amp)
                .median("time")
                .min("wavelength")
                .to_series(),
                "CV (median window)": coefficient_of_variation(self.amp)
                .median("time")
                .max("wavelength")
                .to_series(),
                "cardiac share": cardiac_power(self.amp).min("wavelength").to_series(),
                "SCI (median window)": sci.median("time").to_series(),
                "SCI windows <= 0.7": (sci <= 0.7).mean("time").to_series(),
                "PSP (median window)": psp.median("time").to_series(),
            }
        )
        table.index.name = "channel"
        return table.round(3)

    # --- responses --------------------------------------------------------------

    @property
    def _measured(self):
        """What responses are measured on: the GLM's model once glm() is applied,
        otherwise the data block-averaged (SCR, or no method)."""
        return (
            self._model
            if "glm" in (self.method or "") and self._model is not None
            else BLOCK_AVERAGE
        )

    @property
    def _after_s(self) -> float:
        """How long after the block plot_response shows: as far as a GLM modelled the
        response (glm()'s after_s), otherwise 5 s."""
        return self._measured.after_s

    @property
    def _method_label(self) -> str | None:
        """The method as figures and tables name it: "SCR", "GLM", "SCR+GLM", with
        Monte Carlo weights "SCR (Monte Carlo weights)"."""
        if self.method is None:
            return None
        label = self.method.upper()
        shape = next((e["arguments"] for e in self._entries() if e["method"] == "glm"), {})
        if shape.get("basis") is not None or shape.get("shape", "gaussian") != "gaussian":
            label += f" ({'custom basis' if shape.get('basis') is not None else shape['shape']})"
        entry = next((e["arguments"] for e in self._entries() if e["method"] == "scr"), {})
        if entry.get("sensitivity") is None:
            return label
        factor = entry.get("factor")
        name = (
            "Monte Carlo weights" if factor is None else f"Monte Carlo weights, factor {factor:g}"
        )
        return label.replace("SCR", f"SCR ({name})", 1)

    @property
    def _scalp_note(self) -> str | None:
        """What figures say about how the scalp signal was removed: by SCR, by the GLM's
        own short-channel regressor, or by SCR with the GLM after it, which then has none
        of its own (see glm). None where no method was applied."""
        calls = {e["method"]: e["arguments"] for e in self._entries()}
        scr, glm = calls.get("scr"), calls.get("glm")
        if scr is not None:
            how = "SCR (the short channels regressed out of each long channel" + (
                ", weighted by the Monte Carlo sensitivity)"
                if scr["sensitivity"] is not None
                else ")"
            )
            return (
                f"scalp signal removed by {how}"
                if glm is None
                else f"scalp signal removed by {how} first, so the GLM has no short-channel "
                f"regressor of its own"
            )
        if glm is not None:
            return (
                "GLM with its own short-channel regressor for the scalp ("
                + (
                    "tCCA regressors learnt from the short channels"
                    if glm["tcca"]
                    else "the average of the short channels"
                )
                + ")"
            )
        return None

    @property
    def _name(self) -> str:
        """The pipeline as figures name it: its method (see _method_label) or
        "uncorrected", after its name if it has one, e.g. "tempComp on, GLM"."""
        method = self._method_label or "uncorrected"
        return f"{self.name}, {method}" if self.name else method

    def _responses(self, task, block_s, before_s, after_s):
        """Block-averaged (or modelled) responses plus the long channels and the
        resolved task."""
        conc = self.conc
        long = self._long(conc)
        trial_types = sorted(self._blocks()["trial_type"].unique())
        blocks = block_durations(self.rec.stim, trial_types, block_s)
        hrf, sd = self._measured.curves(self, trial_types, blocks, before_s, after_s)

        # Conditions without usable blocks are gone by now, so `task` is checked
        # against what survived rather than against the stim table.
        available = [str(t) for t in hrf.trial_type.values]
        if task is None:
            task = available[0]
        elif task not in available:
            missing = sorted(set(trial_types) - set(available))
            raise ValueError(
                f"task {task!r} has no response. Available: {available}"
                + (f" ({self._measured.missing}: {missing})" if missing else "")
            )
        return conc, long, hrf, sd, blocks, task

    def _differences(self, other: "fNIRSPro") -> tuple[str, str]:
        """Labels for this pipeline and `other`: their names if those differ (e.g. two
        recordings), their methods if those differ (e.g. the two forks, "SCR" and
        "GLM"), otherwise the steps that differ; "first" and "second" where nothing
        tells them apart (e.g. two unnamed recordings with the same steps)."""
        if self.name and other.name and self.name != other.name:
            if self._method_label == other._method_label:  # only the recordings differ
                return self.name, other.name
            return self._name, other._name
        if (
            self.method is not None
            and other.method is not None
            and self._method_label != other._method_label
        ):
            return self._method_label, other._method_label
        mine, theirs = self._step_labels(other)
        if mine and not theirs:
            return f"with {', '.join(mine)}", f"without {', '.join(mine)}"
        if theirs and not mine:
            return f"without {', '.join(theirs)}", f"with {', '.join(theirs)}"
        if mine and theirs:
            return ", ".join(mine), ", ".join(theirs)
        return "first", "second"

    def activation(
        self,
        task: str,
        chromo: str = "HbO",
        block_s: float | dict | None = None,
        regions: dict | None = None,
    ) -> xr.DataArray:
        """Each long channel's response to `task` as one number (µM): its mean from 3 s
        after the onset to 3 s after the block, minus the baseline before, the block
        value statistics() and the brain maps of plot_response use.

            channel = str(scr.activation("letters").idxmax().item())   # the largest

        regions: averaged per region instead (see channel_regions).
        """
        _, _, hrf, _, blocks, task = self._responses(
            task, block_s, self._baseline_s(task), max(self._after_s, 3.0)
        )
        values = task_response(hrf, task, blocks[task], chromo)
        return values if regions is None else activation_by_region(self, values, regions)

    def dot(
        self,
        task: str,
        sensitivity,
        block_s: float | dict | None = None,
        alpha: float = 1.0,
        smooth_mm: float = 5.0,
    ) -> xr.DataArray:
        """Where on the brain `task`'s response lies, as an image (diffuse optical
        tomography). Optional and experimental (optopro.extras.dot, see EXTRAS.md):

            image = both.dot("Tap right", sensitivity="cap.nc")
            image.attrs["peak"]                 # its place, and the nearest 10-10 position

        Every long channel's block value (activation) is reconstructed
        on the cortex with the Monte Carlo sensitivity of this cap (head_sensitivity),
        the file scr(sensitivity=) takes. Apply it after scr() or glm(): the image is of
        the brain only, so scalp left in the channels appears in it as brain.

        The peak's place is the result. The amounts are not calibrated: for how large a
        response is, and whether it is more than chance, use activation and statistics.

        alpha: the regularisation, 1 by default; lower shows more detail and more noise.
        smooth_mm: the image is smoothed over this far; 0 for none.
        Returns (vertex, chromo), µM, with each point's place as x, y, z (mm).
        """
        from ..extras.dot import dot_image

        return dot_image(self, task, sensitivity, block_s=block_s, alpha=alpha, smooth_mm=smooth_mm)

    @themed
    def plot_dot(
        self,
        task: str,
        sensitivity,
        chromo: str = "HbO",
        head: list[str] = ("left", "top", "right"),
        scale: float | None = None,
        block_s: float | dict | None = None,
        alpha: float = 1.0,
        smooth_mm: float = 5.0,
        compare: bool = False,
    ):
        """The image of dot() on the standard brain, a green ring around its peak;
        returns the figure.

            both.plot_dot("Tap right", sensitivity="cap.nc")
            both.plot_dot("Tap right", sensitivity="cap.nc", compare=True)

        compare: draw the map without DOT above it, each channel's value spread around
            its midpoint as plot_response has it, with its own peak and colour scale: the
            difference DOT makes. The two are in different units (µM over a channel's
            light path, µM in the tissue), so compare the places, not the amounts.
        head: the views, from "left", "top", "right", "front", "back".
        scale: the colour scale's end in µM; the image's largest value if unset.
        """
        from ..extras.dot import channel_map, plot_dot

        image = self.dot(task, sensitivity, block_s=block_s, alpha=alpha, smooth_mm=smooth_mm)
        without = channel_map(self, task, chromo, block_s=block_s) if compare else None
        return plot_dot(image, chromo=chromo, views=tuple(head), scale=scale, without=without)

    def channel_regions(self, regions: dict = REGIONS, max_mm: float = 30.0) -> pd.DataFrame:
        """Which region each long channel belongs to: the region of the 10-10
        electrode nearest to its midpoint, within max_mm (see regions.assign).

            from optopro import REGIONS
            scr.channel_regions(REGIONS)
        """
        return assign(self, self.long_channels, regions, max_mm)

    def statistics(
        self,
        task: str,
        compare: "str | fNIRSPro | None" = None,
        chromo: str = "HbO",
        block_s: float | dict | None = None,
        regions: dict | None = None,
        beta: bool | None = None,
    ) -> pd.DataFrame:
        """Per long channel, whether it responds to `task`:

            scr.statistics("letters")                    # against the baseline (0)
            scr.statistics("letters", compare="focus")   # against another task
            on.statistics("tapping", compare=off)        # against another pipeline
            glm.statistics("letters", beta=False)        # across the blocks, not the GLM's fit

        The value is the block value: the mean from 3 s after the onset to 3 s after the
        block ends, following the haemodynamic delay, minus the mean over the 5 s before
        the onset, or the rest before it where that is shorter.

        beta: which test. By default (None) the GLM's contrast where a block-design GLM
        was fitted, and the blocks otherwise.

        beta=True, the GLM's contrast: its fitted response's block value, one linear
        combination of the betas (glm_block_contrast), in µM. Its standard error comes from
        the spectrum of the fit's residuals (ar_irls.spectral_covariance), not from the
        fit's own covariance, which assumes the whitened residuals are white and comes out
        too small; t = value / standard error, p from the t-distribution with
        Satterthwaite's degrees of freedom. compare another task: the difference of the
        two contrasts within the one fit, with their covariance. compare another pipeline:
        independent fits, so se² adds up, with the smaller of the two degrees of freedom.
        regions: the mean over the region's channels, with the mean of their standard
        errors, because neighbouring channels share their noise: that is cautious.

        beta=False, the blocks: each block's value per channel (block_means; for a GLM, on
        the data it was fitted on minus the drift and scalp it estimated). Blocks are never
        paired: two blocks share nothing.

            call                              test                       scipy.stats
            statistics(task)                  one-sample, against 0      ttest_1samp
            statistics(task, compare="b")     unpaired, Welch: the       ttest_ind(...,
                                              task's blocks against b's   equal_var=False)
            statistics(task, compare=other)   unpaired, Welch: against   ttest_ind(...,
                                              the other pipeline's blocks equal_var=False)

        Neighbouring blocks are not fully independent (slow drift), so p tends to be
        optimistic; for a study, test across subjects (GroupPro).

        regions: per region instead of per channel (see channel_regions); q then corrects
            across regions.
        q: p corrected across channels for the false-discovery rate (Benjamini-
        Hochberg, statsmodels.stats.multitest.multipletests, method="fdr_bh"). Sorted
        by p, smallest first.
        """
        _check_compare(compare)
        if beta is None:
            beta = self._block_glm and (not isinstance(compare, fNIRSPro) or compare._block_glm)
        if beta:
            return self._beta_tests(task, compare, chromo, block_s, regions)

        def table(o, name):
            values = o._block_table(name, block_s, chromo)
            return values if regions is None else by_region(o, values, regions)

        mine = table(self, task)
        if compare is None:
            return channel_tests(mine)
        if isinstance(compare, str):
            return channel_tests(mine, table(self, compare), names=(task, compare))
        return channel_tests(mine, table(compare, task), names=self._differences(compare))

    def _beta_tests(self, task, compare, chromo, block_s, regions) -> pd.DataFrame:
        """statistics(beta=True): the tests on the GLM's fit."""

        def values(o, name, minus=None):
            return o._beta_values(name, minus, block_s, chromo, regions)

        if compare is None:
            return estimate_tests(*values(self, task))
        if isinstance(compare, str):
            return estimate_tests(
                *values(self, task, compare),
                names=(task, compare),
                sides=(values(self, task)[0], values(self, compare)[0]),
            )
        (mine, my_se, my_df), (theirs, their_se, their_df) = (
            values(self, task),
            values(compare, task),
        )
        common = mine.index.intersection(theirs.index)
        mine, theirs = mine[common], theirs[common]
        return estimate_tests(
            mine - theirs,
            (my_se[common] ** 2 + their_se[common] ** 2) ** 0.5,
            pd.concat([my_df[common], their_df[common]], axis=1).min(axis=1),
            sides=(mine, theirs),
            names=self._differences(compare),
        )

    def _require_betas(self):
        """The GLM's fit, or a message saying what to do instead."""
        model = self._measured
        if not isinstance(model, GLMModel) or model.event_related:
            raise ValueError(
                "the betas need a block-design GLM: apply o.glm(trial_types=[...]) "
                "first; statistics() without beta tests the blocks of any pipeline"
            )
        return model

    def _beta_values(self, task, minus, block_s, chromo, regions):
        """The GLM's mean response to `task` (minus another task), its standard error and
        degrees of freedom, per channel or region: three Series."""
        model = self._require_betas()
        regressors = [str(r) for r in model.fit["params"].regressor.values]
        for name in filter(None, (task, minus)):
            if not any(r == f"HRF {name}" or r.startswith(f"HRF {name} ") for r in regressors):
                raise ValueError(
                    f"{name!r} was not modelled by the GLM; model it with o.glm(trial_types=[...])"
                )
        blocks = block_durations(self._blocks(), [t for t in (task, minus) if t], block_s)
        value, se, df = glm_block_contrast(
            model.fit,
            model.design,
            self.rec.stim,
            task,
            blocks,
            minus,
            before_s=self._baseline_s(task, minus),
        )
        value, se, df = (
            s.sel(chromo=chromo, drop=True).to_series().rename_axis("channel")
            for s in (value, se, df)
        )
        value.index, se.index, df.index = (s.index.map(str) for s in (value, se, df))
        if regions is None:
            return value, se, df
        rows = lambda s: by_region(self, s.to_frame().T, regions).iloc[0]
        region = assign(self, list(value.index), regions)["region"]
        return rows(value), rows(se), df.groupby(region).min().reindex(rows(value).index)

    @property
    def _block_glm(self) -> bool:
        """Whether a block-design GLM was fitted: then its contrast is the test."""
        return isinstance(self._measured, GLMModel) and not self._measured.event_related

    def _baseline_s(self, *tasks) -> float:
        """The block value's baseline: 5 s before the onset, or the rest between the task
        blocks where that is shorter (design_timing); the tasks the GLM modelled, else
        those named."""
        named = getattr(self._measured, "tasks", None) or [t for t in tasks if isinstance(t, str)]
        return min(5.0, design_timing(self._blocks(), named)[1])

    def _block_table(self, task, block_s, chromo) -> pd.DataFrame:
        """Each block's value per channel, block x channel, for one chromophore: its
        mean from 3 s after the onset to 3 s after the block, minus its mean over the
        baseline before (block_means, _baseline_s), on the signal the responses are
        measured on."""
        blocks = block_durations(self._blocks(), [task], block_s)
        values = block_means(
            self._measured.data(self),
            self.rec.stim,
            task,
            blocks[task],
            before_s=self._baseline_s(task),
        )
        if values.sizes["block"] < 2:
            raise ValueError(
                f"{task!r}: {values.sizes['block']} usable block(s); a "
                f"test across blocks needs at least 2"
            )
        values = values.pint.dequantify() if hasattr(values, "pint") else values
        return values.sel(chromo=chromo).transpose("block", "channel").to_pandas()

    def _block_activation(self, task, chromo, block_s, regions=None) -> pd.Series:
        """One value per channel or region for a test across subjects without beta: the
        mean over the task's blocks of the block means (see _block_table), as this
        recording's own test uses them. Only a block-design GLM differs from activation(),
        whose value for it is the fit; without such a GLM, activation() is the value."""
        model = self._measured
        if not isinstance(model, GLMModel) or model.event_related:
            return self.activation(task, chromo, block_s, regions=regions).to_series()
        values = self._block_table(task, block_s, chromo)
        values = values.set_axis([str(c) for c in values.columns], axis=1)
        return (values if regions is None else by_region(self, values, regions)).mean()

    # --- plots: drawn by plots/fnirs.py and plots/figures.py ----------------------

    @themed
    def plot_stage(
        self,
        stage: str = "amp",
        shade: list[str] | None = None,
        n_channels: int = 4,
        channels: list[str] | None = None,
    ):
        """A few channels of amp, od or conc as they are now, steps included.

        shade: the trial_types to shade, e.g. only the task blocks; all if unset.
        channels: the channels to plot; the first `n_channels` if unset. Pass the
            same ones to compare stages, since steps can drop channels.
        """
        if stage not in self.STAGES:
            raise ValueError(f"stage must be one of {self.STAGES}, not {stage!r}")
        applied = [
            e["name"]
            for e in self._entries()
            if self.STAGES.index(e["stage"]) <= self.STAGES.index(stage)
        ]
        plot_stage(
            getattr(self, stage),
            self._stage_title(stage),
            stim=self.rec.stim,
            shade=shade,
            n_channels=n_channels,
            channels=channels,
            lines=[
                f"steps: {', '.join(applied)}" if applied else "raw: no step applied yet",
                self._scalp_note if stage == "conc" else None,
            ],
        )

    def _stage_title(self, stage: str) -> str:
        """A stage as a figure's title names it, e.g. "Optical density (od)", after
        the pipeline's name if it has one."""
        return (f"{self.name}: " if self.name else "") + self.STAGE_NAMES[stage]

    @themed
    def plot_compare(
        self,
        before: "fNIRSPro | list[fNIRSPro]",
        stage: str | None = None,
        channel: str | None = None,
        shade: list[str] | None = None,
        time: tuple | None = None,
        between: "fNIRSPro | None" = None,
    ) -> str | None:
        """What the steps applied since `before` (an earlier copy) did to one channel.

            before = o.copy()
            o.tddr()
            o.plot_compare(before)

        stage: which stage to compare; defaults to the stage of the newest step.
        channel: defaults to the channel the steps changed most (see plot_compare);
            for a step that drops channels, a dropped one, shown alone with the
            windows it failed.
        time: (start, end) in seconds, to zoom in.
        between: a copy taken in between, drawn as a third curve, to see two steps
            apart:

                before = o.copy()
                o.tddr()
                tddr = o.copy()
                o.blissard()
                o.plot_compare(before, between=tddr)   # before, + tddr, + blissard

        A list instead of `before` draws several pipelines over this one on one graph,
        each named by its method, e.g. every scalp correction against the cleaned signal:

            o.plot_compare([scr, glm, both, weighted], channel="SL16DL15")

        At amp or od, by its name where it has one, e.g. TDDR on the whole channel and inside
        the motion windows only:

            whole, local = o.copy().tddr(), o.copy().tddr(local=True)
            whole.name, local.name = "TDDR", "TDDR, local"
            o.plot_compare([whole, local], stage="od")

        The channel must be kept by all of them (the GLM keeps long channels only).

        Returns the channel plotted.
        """
        if isinstance(before, (list, tuple)):
            if between is not None:
                raise ValueError("between compares one pipeline: leave it out with a list")
            stage = stage or "conc"
            # before conc the scalp correction (_name) says nothing: a pipeline's own name instead
            names = [o.name if stage != "conc" and o.name else o._name for o in before]
            return plot_compare_many(
                getattr(self, stage),
                [getattr(o, stage) for o in before],
                names,
                f"{self.STAGE_NAMES[stage]} in each pipeline",
                channel=channel,
                stim=self.rec.stim,
                shade=shade,
                time=time,
                start=self.name or "before",  # e.g. "unprocessed", for a pipeline with no steps
                lines=[
                    f"{self.name or 'before'}: this pipeline, which the others started from",
                    *(
                        f"{o._name}: {o._scalp_note}"
                        for o in before
                        if stage == "conc" and o._scalp_note
                    ),
                ],
            )

        def added(later, earlier):
            return ", ".join(n for n in later.steps if n not in earlier.steps) or "nothing"

        if stage is None:  # the last stage a new step was applied to
            new = [e["stage"] for e in self._log if e["name"] not in before.steps]
            stage = max(new, key=self.STAGES.index) if new else "amp"
        title = f"{self._stage_title(stage)} before and after {added(self, before)}"
        labels = (
            ("before", f"+ {added(between, before)}", f"+ {added(self, between)}")
            if between is not None
            else ("before", "after")
        )
        # the windows the windowed checks since `before` failed, per channel, to shade red,
        # and how many against the step's max_fraction: (check, failing, of, limit, when)
        failing, counts, checks = {}, {}, []
        for e in self._log:
            if stage == "amp" and e["name"] not in before.steps and e["method"] in WINDOWED:
                bad, seconds = failing_windows(before.amp, e["method"], e["arguments"])
                checks.append(e["name"])
                limit = e["arguments"]["max_fraction"]
                table = judged(bad, seconds, limit)
                # the red windows: failing at any wavelength
                anywhere = bad.any("wavelength") if "wavelength" in bad.dims else bad
                for c in bad.channel.values:
                    row = anywhere.sel(channel=c)
                    starts = sorted(row.time.values[row.values])
                    failing.setdefault(str(c), []).extend((t, t + seconds) for t in starts)
                    j = table.loc[str(c)]
                    when = None if pd.isna(j["dropped at (s)"]) else float(j["dropped at (s)"])
                    counts.setdefault(str(c), []).append(
                        (e["name"], int(j["failing"]), int(j["of"]), limit, when)
                    )
        return plot_compare(
            getattr(before, stage),
            getattr(self, stage),
            title,
            channel=channel,
            stim=self.rec.stim,
            shade=shade,
            time=time,
            labels=labels,
            lines=[self._scalp_note if stage == "conc" else None],
            between=None if between is None else getattr(between, stage),
            dropped_title=f"{self._stage_title(stage)}: a channel {added(self, before)} dropped",
            failing=failing,
            failing_label=(
                f"red: the windows failing {', '.join(checks)}; dashed: where their share "
                f"passes the step's max_fraction"
                if checks
                else None
            ),
            failing_counts=counts,
        )

    @themed
    def plot_montage(
        self,
        head: list[str] = HEAD_VIEWS,
        labels: bool = True,
        regions: dict | None = None,
        max_mm: float = 30.0,
    ):
        """The optodes and every recorded channel between them, on the head, by what
        the analysis does with it:

            o.plot_montage()
            o.plot_montage(head=["front", "top", "left", "right"])
            o.plot_montage(regions=REGIONS)       # and which region each channel is in

        - grey: long channels in use;
        - fine red: long channels a step has dropped (e.g. sci(), interpolate());
        - fine blue: channels outside both distance bands (Params' min/max_long and
          min/max_short), never used, e.g. those longer than 40 mm;
        - short channels, inside one optode, have no length on the head; the lists
          under the figure name them by their optode, in use or dropped.

        Two optodes are often measured both ways (L14 to R14, and R14 to L14): two
        channels on one path. Each is then drawn as the half of the line at its source,
        so a path with one direction kept and the other dropped is grey at one end and
        red at the other. The brain maps draw the lines the same way.

        labels: name the optodes (e.g. "L15"), where each holds a source and a
            detector.
        head: the views of the head, side by side (see plot_response).
        regions: also the regions (see channel_regions): the cortex under each region's
            channels in its colour (one hue per lobe, darker on the left, lighter on the
            right), outlined, and the channels in use listed per region.
        The first plot builds the head model, which takes a few seconds.
        """
        figures.montage(self, head, labels, regions, max_mm)

    @themed
    def plot_response(
        self,
        channel: str,
        task: str,
        compare: "str | fNIRSPro | None" = None,
        block_s: float | dict | None = None,
        before_s: float = 2,
        scale: float | None = None,
        chromo: str = "HbO",
        head: list[str] = HEAD_VIEWS,
        regions: dict | None = None,
    ):
        """One channel's response to `task` beside where it sits on the head.

            scr.plot_response("S3D2", "letters")
            scr.plot_response("S3D2", "letters", compare="focus")   # another task
            scr.plot_response("S3D2", "letters", compare=glm)       # another analysis
            scr.plot_response("left central", "letters", regions=REGIONS)   # a region

        Left, the channel's block-averaged HbO and HbR with their bands (±1 SD across
        blocks; for a GLM ±1 standard error of the model). Right, every long channel's
        block value (activation) spread over the cortex, the channel in green.

        compare: another task of this pipeline (its name), or another pipeline for
            the same recording, e.g. the other fork (same task). Its curves are drawn
            dashed with hatched bands, its map below this one, both maps on one colour
            scale.
        scale: the maps' colour range, ±scale µM; by default the 95th percentile of
            what they show.
        chromo: what the maps show, "HbO" or "HbR".
        head: the views of the head each map shows, side by side, from "front",
            "top", "back", "left" and "right"; e.g. head=["front", "top", "left"].
            The figure widens with them, so each view keeps its size.
        block_s, before_s: the block's length (read from the stim table if unset; a
            dict sets it per task) and the time shown before it. After it, a GLM's
            response is shown as far as the GLM modelled it (glm()'s after_s),
            any other pipeline's 5 s.

        regions: `channel` names a region instead (see channel_regions): its channels'
            responses averaged, the band their bands averaged; the maps paint each
            region in its mean activation, the region outlined in green.

        The first plot builds the head model, which takes a few seconds; every copy of
        the pipeline shares it.
        """
        _check_compare(compare)
        drawn = figures.sides(self, task, compare, block_s, before_s, chromo)
        if regions is not None:
            drawn = figures.by_region(drawn, regions)
        figures.response(drawn, channel, scale, chromo, head)

    @themed
    def export_responses(
        self,
        path,
        task: str,
        channels: list[str] | None = None,
        compare: "str | fNIRSPro | None" = None,
        rows: int = 2,
        columns: int = 4,
        block_s: float | dict | None = None,
        before_s: float = 2,
        scale: float | None = None,
        chromo: str = "HbO",
        head: list[str] = HEAD_VIEWS,
    ) -> Path:
        """plot_response for many channels, as a PDF: `rows` x `columns` per page (A4
        landscape), as many pages as needed. Returns the path written.

            scr.export_responses("letters.pdf", "letters")
            scr.export_responses("letters.pdf", "letters", channels=["S3D2", "S1D1"])
            glm.export_responses("letters_glm_scr.pdf", "letters", compare=scr)
            scr.export_responses("letters_focus.pdf", "letters", compare="focus")

        channels: the channels, in this order; by default every long channel, in the
            recording's order.
        Each cell's heading gives the channel's block value (with
        compare, both); each curve panel is scaled to its own curves, so all of them
        show. All maps share one colour scale. The other arguments are plot_response's;
        path is overwritten if it exists. On the fixed A4 page, more views in `head`
        share a cell's width, so give them fewer `columns`.
        """
        _check_compare(compare)
        return figures.export_responses(
            self,
            path,
            task,
            channels,
            compare,
            rows,
            columns,
            block_s,
            before_s,
            scale,
            chromo,
            head,
        )


def _check_compare(compare):
    if compare is not None and not isinstance(compare, (str, fNIRSPro)):
        raise TypeError(f"compare: a task name or another fNIRSPro, not {type(compare).__name__}")
