"""fNIRS processing built on cedalion, and EEG processing built on MNE.

The processing steps are plain functions: they take data in and return data out, so
they can be tested and reused without constructing anything. `fNIRSPro` holds one
Recording as three stages, amp -> od -> conc, and applies the steps to them.

    from optopro import fNIRSPro, Params, read_snirf

    rec = read_snirf("path/to/recording.snirf")[0]   # its blocks in rec.stim
    o = fNIRSPro(rec, Params(subject_age=35))
    o.interpolate()
    o.snr()
    o.sci()
    o.psp()
    both = o.copy().filter("conc", (0.01, 0)).scr().glm("letters")   # default: SCR, then the GLM
    scr = o.copy().filter("conc", (0.01, 0.5)).scr()
    glm = o.copy().filter("conc", (0.01, 0)).glm("letters")
    scr.plot_response("S3D2", "letters", compare=glm)   # one channel, both forks
    scr.export_responses("letters.pdf", "letters")       # every long channel, as a PDF

Everything is imported from here, `from optopro import ...`; the layout below is
where it lives:

    base              what fNIRSPro and EEGPro share: steps that record themselves,
                      steps(), recipe, run(), copy()
    fnirs/            fNIRS
        pipeline      fNIRSPro: the stages and steps, its frozen Params
        processing    the fNIRS steps as plain functions, in the order data flows
                      through them
        ar_irls       the GLM's fit (AR-IRLS)
    eeg/              EEG
        pipeline      EEGPro, fNIRSPro's counterpart for EEG
        processing    the EEG steps, on MNE alone
        events        naming an EEG's anonymous trigger markers from the named triggers
                      of the session's fNIRS files, and one task's input to EEGPro
    plots/            figures
        fnirs         fNIRSPro's and GroupPro's: montage, responses, statistics maps
        eeg           EEGPro's response figure
        figures       the matplotlib figures both draw with
        brain         the standard head, the montage on it and the cortex maps
    extras/           optional: ports of BLISSARD and tCCA (von Lühmann et al.), and
                      ground_truth (a known activation simulated through the head, to
                      test methods against); imported only when used
    group             GroupPro: many subjects' pipelines (fNIRS or EEG) as one group
    multimodal        Multimodal: a group's fNIRS and EEG together, t-maps and correlation
    statistics        per-channel t-tests and correlations, corrected across channels
    io                reading SNIRF recordings and trigger logs; the blocks' form
    steps             the record of what a pipeline did (o.steps())
    numerics          small dependency-free helpers
"""

from importlib.metadata import PackageNotFoundError, version

import xarray as xr

try:
    __version__ = version("optopro")
except PackageNotFoundError:  # imported from a clone that was never installed
    __version__ = "unknown"

from .eeg.events import map_events, read_markers, read_task
from .eeg.params import EEGParams
from .eeg.pipeline import EEGPro
from .fnirs.params import Params
from .fnirs.pipeline import fNIRSPro
from .fnirs.block import block_average, block_durations, block_means, task_response
from .fnirs.glm import gaussian_basis, glm_hrf, glm_response, response_basis
from .fnirs.processing import (
    backlight_correct,
    imu_signals,
    interpolate_samples,
    fill_samples,
    optical_density,
    concentrations,
    peak_spectral_power,
    psp_prune,
    cardiac_power,
    cardiac_prune,
    coefficient_of_variation,
    cv_prune,
    rest_mask,
    scalp_coupling,
    sci_prune,
    short_channel_regression,
    signal_to_noise,
    snr_prune,
    split_channels,
    to_seconds,
)
from .group import GroupPro
from .regions import plot_regions
from .constants import REGIONS
from .multimodal import Multimodal
from .io import (
    check_stim,
    eeg_triggers,
    hms_to_seconds,
    inspect_eeg,
    read_eeg,
    read_snirf,
    read_trigger_log,
    split_tasks,
)
from .numerics import longest_nan_run, longest_negative_run, scholkmann_dpf
from .plots.figures import (
    plot_activation_compare,
    plot_compare,
    plot_response,
    plot_response_page,
    plot_stage,
)
from .statistics import (
    bonferroni,
    channel_tests,
    cochran_q,
    correlation_tests,
    crawford_howell,
    estimate_t_p,
    fdr_bh,
    normality,
    one_sample_t,
    paired_t,
    pattern_correlation,
    welch_estimate_diff,
    welch_two_sample_t,
)

# xr.dot goes through opt_einsum when it is installed (Anaconda has it), which fails on
# pint units: "no implementation found for 'numpy.tensordot'". numpy's einsum handles them.
xr.set_options(use_opt_einsum=False)

__all__ = [
    # pipelines
    "fNIRSPro",
    "Params",
    "EEGPro",
    "EEGParams",
    "GroupPro",
    "REGIONS",
    "plot_regions",
    "Multimodal",
    # reading recordings and their blocks
    "read_snirf",
    "read_eeg",
    "eeg_triggers",
    "inspect_eeg",
    "split_tasks",
    "read_trigger_log",
    "check_stim",
    "hms_to_seconds",
    "to_seconds",
    "read_markers",
    "map_events",
    "read_task",
    # fNIRS steps as plain functions
    "backlight_correct",
    "interpolate_samples",
    "fill_samples",
    "optical_density",
    "concentrations",
    "signal_to_noise",
    "scalp_coupling",
    "peak_spectral_power",
    "snr_prune",
    "cv_prune",
    "cardiac_prune",
    "coefficient_of_variation",
    "cardiac_power",
    "sci_prune",
    "psp_prune",
    "split_channels",
    "short_channel_regression",
    "gaussian_basis",
    "response_basis",
    "glm_hrf",
    "glm_response",
    "imu_signals",
    "rest_mask",
    "block_average",
    "block_means",
    "block_durations",
    "task_response",
    # statistics
    "channel_tests",
    "correlation_tests",
    "fdr_bh",
    "bonferroni",
    "estimate_t_p",
    "normality",
    "welch_estimate_diff",
    "crawford_howell",
    "cochran_q",
    "one_sample_t",
    "paired_t",
    "welch_two_sample_t",
    "pattern_correlation",
    # helpers
    "longest_nan_run",
    "longest_negative_run",
    "scholkmann_dpf",
    # figures
    "plot_activation_compare",
    "plot_compare",
    "plot_response",
    "plot_response_page",
    "plot_stage",
]
