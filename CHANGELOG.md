# Changelog

What changed in each release of optopro. The newest first; versions as on PyPI
(`pip install optopro==0.1.0`), each tagged in git (`v0.1.0`).

## Unreleased

- `fill_samples(amp, bad)`: the fill of `interpolate_samples`, on the samples the caller marks,
  for a platform that decides channels itself. `interpolate_samples` uses it; same result.
- `optical_density(amp)`: as `cedalion.nirs.int2od`, but samples at or below zero or missing
  become NaN and are left out of the mean, instead of stopping. fNIRSPro's `od` uses it (it
  still requires usable samples first); same result.
- `concentrations(od, distances, age)`: as `cedalion.nirs.od2conc`, from each channel's
  source-detector distance instead of the optode positions. fNIRSPro's `conc` uses it with
  the distances from `geo3d`; same result.
- `optopro.fnirs.arrays`: the same three on plain numpy arrays (time first, distances in mm,
  concentrations in µM), for a platform that keeps recordings in its own arrays. The three
  above wrap them; same result. `extinction(wavelengths)` there reads Prahl's table itself,
  so arrays needs nothing of cedalion; cedalion's numbers exactly.
- The quality measures there too: `scalp_coupling`, `peak_spectral_power`, `signal_to_noise`,
  `coefficient_of_variation`, `cardiac_power`, with the rule (`failing`, `fails`) and the
  default `THRESHOLDS` and `MAX_FRACTION` the pipeline's steps take theirs from. SCI and PSP
  take a `band`, so a platform can pass one estimated per recording.
- SCI, PSP and SNR are optopro's own numpy now and give cedalion's numbers exactly (tested).
  SCI and PSP take cedalion's windows, ceil(5 s x the sampling rate) samples each, but
  leave out cedalion's first, which holds sample 0 alone (SCI inf, PSP near 0); they fail
  at or below the threshold, as cedalion's masks. SNR is cedalion's: mean over standard
  deviation over the whole recording, one value per channel and wavelength, failing at or
  below the threshold, now 2 (Homer's and cedalion's); `snr()` loses `window_length` and
  `max_fraction`. CV and cardiac power are unchanged.
- `freq_filter(values, fs, fmin, fmax)` in `arrays`: cedalion's `freq_filter` exactly
  (tested), on numpy: high-pass where `fmax` is 0, low-pass where `fmin` is 0. `bandpass` and
  the `filter` step use it; same result.
- `glm(conc, time, events, short, tasks)` in `arrays`: the GLM on plain arrays, the same as
  `filter("conc", suggest_filter(tasks))`, `glm(tasks)` and `statistics(beta=True)` (tested):
  each task's block value with its standard error and degrees of freedom, task against
  task, and the response curves, model and data. `short_channel_regression(conc, short)`
  there too, SCR on plain arrays; `scr()` uses it, same result.
- `blocks(conc, time, events, short, tasks)` in `arrays`: SCR alone tested across the blocks,
  the same as `filter("conc", suggest_filter(tasks, glm=False))`, `scr()` and
  `statistics(task)` without beta (tested): each task's mean block value with its standard
  error and degrees of freedom (one-sample), task against task (Welch), and the block
  averages. `block_average(conc, time, events, conditions)` there too: each condition's
  blocks averaged, as `block_average` (tested), whose mean now carries the blocks it
  averaged as the coordinate `n_blocks`.
- The fast AR-IRLS is tested against cedalion's development version of `ar_irls_GLM`
  (`tests/cedalion_ar_irls.py`), to within 1e-8 of the largest weight.
- `cardiac_band(od, fs, use)` in `arrays`: the cardiac band of one recording, estimated from
  every usable channel's pulse (flattened spectrum, harmonic guard, Gaussian peak fits, the
  median across channels, at least `min_bandwidth_hz` = 0.3 Hz wide, the 0.5-2.5 Hz band as
  fallback), with per-channel fits and the settings in `CARDIAC_BAND`. To pass to SCI and
  PSP as `band`; the pipeline's steps keep the fixed 0.5-2.5 Hz. Ported from the optolytics
  platform, bit-identical there.
- The sanity checks in `arrays` too: `flatness` (mean, std, and the CV of the detrended
  signal), `flat`, `unusable` (missing, or at or below zero), `runs`, `interpolable`, with
  the defaults in `SANITY`; and `subtract_background`, which `backlight_correct` uses.
- `flat_channels` (so `cv_prune`'s flat rule) judges the detrended CV, so a channel that
  only drifts counts as flat; and `interpolate_samples` drops a channel at the limits too
  (an unusable stretch of exactly `max_gap_s`, or exactly `max_fraction` unusable), as the
  platform always did. No change on the tutorial recording.
- Motion in `arrays` too: `tddr(od, fs)`, `motion_windows(od, fs)` (Homer's detector, as
  cedalion's `id_motion`, with the defaults in `MOTION_WINDOWS`) and `repaired_inside`. The
  `tddr` step and `motion_windows` in `processing` wrap them, so motion needs nothing of
  cedalion; cedalion's numbers exactly on the tutorial recording.
- `arrays.glm` accepts optional Gaussian basis timing overrides (`before_s`, `after_s`,
  `spacing_s`, `width_s`), plus edge-case guards for single-block tasks and non-overlapping
  events in `arrays.glm` and `arrays.blocks`.
- `arrays.short_channel_regression` accepts optional `fs` and `highpass_hz` so NNLS weights
  can be fitted on high-passed traces while subtracting from raw traces; `highpass_hz`
  without `fs` is refused.
- `optopro.statistics` exposes plain-array statistical primitives (`fdr_bh`, `bonferroni`,
  `estimate_t_p`, `normality`, `welch_estimate_diff`, `crawford_howell`, `cochran_q`,
  `one_sample_t`, `paired_t`, `welch_two_sample_t`, `pattern_correlation`) so platform
  statistics share one implementation with `optopro`. `fdr_bh` is statsmodels'
  Benjamini-Hochberg, and the channel tables' q goes through it.
- `gaussian_basis` refuses a basis of more than `MAX_GAUSSIANS` (300) bumps per condition,
  which would outgrow the memory (an `after_s` of 100000 s took the GLM to tens of GB).
- scipy 1.15 or newer (`normality` seeds its test with `rng=`).

## 0.2.0

- `crop(start_s, end_s)`, a step on amp: keeps a stretch of the recording, its other
  timeseries and aux alike, and the blocks wholly inside; the times stay as recorded.
- `plot_compare`: a channel the step dropped is shown alone, with the windows it failed, no longer
  beside a kept channel of similar intensity; its `kept=` argument is gone.
- The GLM keeps its fit as plain arrays (`fit_arrays`: the weights, their covariance and each
  fit's residual spectrum) instead of statsmodels' results, so a pipeline with a GLM can be saved
  and loaded back with pickle, and is smaller. `glm_response` takes either.
- `plots.brain.standard_surfaces()`: the standard head's surfaces and landmarks without its
  tissue volumes. The brain maps and regions use it: placing the optodes on the head takes
  0.5 s and 0.5 GB instead of about 7-30 s and 5 GB, with the same result. The light
  simulation and DOT keep `standard_head()`.
- `scr(sensitivity=)` places the optodes with `standard_surfaces()` too: it no longer loads the
  head's tissue volumes, which made it run out of memory in a container.
- A step carries the stage it changes (`fNIRSPro.snr.stage == "amp"`; for `filter`, a
  function of its arguments) and the function doing its work, as `o.steps()` names it
  (`fNIRSPro.sci.uses`). `plot_compare([...])` names the curve the pipelines started from
  after that pipeline's `name`, if it has one ("before" otherwise).
- Every figure takes `scheme="light"` (the default) or `"dark"`; the colours are in
  `constants.SCHEMES`, by role (the old `*_COLOUR` constants are gone). Figures are saved at
  200 dpi (`FIGURE_DPI`), the head and brain maps rendered at twice their pixels (`BRAIN_SCALE`;
  the montage with the optodes' names at its window's own size, since VTK draws the names only
  there).
- `fNIRSPro.suggest_filter(tasks, glm=True)`: the band the block design allows, high-pass
  min(0.01 Hz, 1/(2T)) rounded down; no low-pass before a GLM, 0.5 Hz for SCR alone.
- `fNIRSPro.glm()` takes its settings as arguments: `shape` ("gaussian", "gamma",
  "gamma+derivative"), `before_s`, `spacing_s`, `width_s`, `delay_s`, `drift_hz`, `ar_order`;
  figures name a shape other than the default. `response_basis` builds the shape by name.
- Code layout: the block average in `fnirs/block.py`, the GLM in `fnirs/glm.py`, `Params` and
  `EEGParams` in `fnirs/params.py` and `eeg/params.py`, every constant in `constants.py`; one
  `filter_name` for fNIRS and EEG in `base.py`.
- Amp follows od: a step on od (e.g. `tddr()`) also gives amp, as `mean · e^(-od)` (exactly
  `int2od` reversed), so a step on amp after it (a quality check after TDDR) works on the
  corrected light and keeps the od step. Steps, `o.steps()` and `o.recipe` are in the order
  applied; conc's steps still come last (a step on amp or od drops them).
- `read_snirf` names each aux signal's columns after the optode it sits on, where the file says
  (`positionLabels`: OptoHive's IMUs, e.g. "L12"). `imu_motion(rec, like)`: how much each IMU
  moved, a robust z-score of the gyroscope's speed and the accelerometer's jerk.
- `cardiac_power(window_length=)`: the heartbeat's share per window (the step still judges the
  whole recording).
- App: amp shows the chosen channel at one wavelength (a switch), as measured and in every branch
  compared, with every quality check's failing windows of the branch edited (and where it drops
  the channel) and its optodes' IMU motion; a branch that stops says why and what to do, once in
  a dialog; under od, TDDR
  off, whole or local with the motion windows and the IMU; the sidebar's steps are dropdowns in
  their order, a step on amp or od dragged by its header to move it among those (conc's steps
  stay last), its settings inside (thresholds and
  max_fraction as sliders), "Take out" and "Add a step".
  The measurements are a list in the sidebar: click one to show it, delete one you added. The app
  opens on finger_tapping_1, on Tap right and SL16DL12, free to change.
  Branch A starts as the steps of the tests' known results; a new upload opens on a branch with
  them. A group (sidebar, Groups; none at first): each one's block average and their mean at a
  channel, and GroupPro's test of every channel. New groups are made in the sidebar (a name, two
  measurements at least) with their own steps, a branch's copied, applied alike to their
  measurements and apart from the measurements' branches (*Group settings* shows them); other groups are compared with
  one as branches are (a mean curve each, Welch's t-test against it). crop is a step at amp,
  added first, what it leaves out shaded. Results are kept per measurement: each branch and
  group keeps what it uses now (slow steps only: GLM, SCR), replaced when it is computed anew and
  deleted with it, so a GLM is no longer pushed out by other results. A switch at the sidebar's
  top shows the measurements or the groups; the name shown stands above the stage. Test tables
  set t in bold only where q < 0.05 (the chosen row: light green).
  The app computes the example as it starts (`app/serve.py`, `app/preload.py`), so it opens
  and switches between its views at once; a block average is cached without its
  pipeline (some 100 MB copied per view before); a slow step deleted from disk while still in
  memory is written back.
  Changes of view are clean: every view, the bottom panel and the sidebar's parts keep a place of
  their own on the page, so nothing old shows in another's place while the page reruns; a stage,
  or the measurements or groups, hides the other at once and fades the new one in; the bottom
  panel stays at the window's bottom; a chart updated stays shown; the heads are drawn again
  hidden and swapped in when ready.
  The statistics of tutorial_Statistics in the app: the blocks view
  lists every channel's (or region's) test per branch, sorted by p.
  The channel-or-region picker marks the channels and regions that respond (q < 0.05, the branch
  edited, the task and chromophore chosen) magenta;
  each branch's channels at the stage shown: short, long, and others outside both bands.
  The status line counts a computation's seconds from its start, also across a rerun (a click
  while it computes waits for the same computation, it does not start over).
  With no settings saved, the app starts on `app/start_settings.json`: one branch, A, the
  processing of tutorial_fNIRSPro with TDDR after the quality checks, its GLM computed as the app
  starts.
- `tddr(local=True)`, experimental: TDDR's changes only inside the motion windows cedalion's
  `id_motion` finds (settings in `constants.MOTION_WINDOWS`), the measured ones elsewhere, so a
  slow response outside them keeps its size; where a window ends before a spike is back, a level
  shift stays, and they add up over a recording. `motion_windows(od)` gives the windows. tutorial_fNIRSPro shows
  it beside whole-channel TDDR and the signal before; `plot_compare([...])` names a pipeline at
  amp or od by its name (its scalp correction says nothing there).
- The quality checks' rules as functions: `windowed` (a check's measure), `failing` (where it
  fails), `judged` (per channel: failing windows, whether and when the share passes
  `max_fraction`), `flat_channels` (cv's flat rule). `plot_compare` counts with `judged`.

## 0.1.0 — first release

- **fNIRS (`fNIRSPro`):** a SNIRF recording from light intensity to HbO / HbR. Every step is
  the user's call and is recorded (`steps()`, `recipe`, `run()`).
  - Quality checks as agreed for OptoHive's code bases (`common-pipeline-decisions.md`):
    `interpolate()` (gaps of at most 1 s, at most 5% of a channel), `snr()` (per 10 s window,
    above 20 in 70% of them), `cv()` (a steady baseline per 30 s window, and not flat),
    `cardiac()` (at least 10% of the power in 0.5-2.5 Hz), `sci()` and `psp()` (in 70% of
    5 s windows, the mean over all wavelength pairs). Each judges every wavelength. The
    standard chain: `o.interpolate().snr().cv().cardiac().sci().psp()`.
  - Optional, and so not in the examples: `backlight_correction()`, since the device's
    reference reads negative on many channels, and `tddr()`, which repairs abrupt motion but
    also shrinks every slow response.
  - Filters; short-channel regression (SCR); a GLM (AR-IRLS, the response shape learnt from
    the data to 12 s after each block, the drift up to half the design's high-pass
    min(0.01 Hz, 1/(2T)), `design_timing`, `design_highpass`); or SCR then the GLM
    (`o.scr().glm()`, the default).
- **Statistics:** one block value throughout, from 3 s after the onset to 3 s after the
  block, minus up to 5 s before (`statistics()`, `activation()`, the maps, groups). After a
  block-design GLM, `statistics()` tests the GLM's contrast, with a standard error from the
  spectrum of the fit's residuals (`beta=False`: across the blocks), and `GroupPro` takes each
  subject's contrast likewise; see STATISTICS.md.
- **EEG (`EEGPro`):** any format MNE reads and ANT Neuro's `.cnt` (`read_eeg`); filter,
  bad channels, notch, reference, ICA, CSD, rejection; block design (band power) and
  event-related (ERP). `inspect_eeg`, `eeg_triggers` and `split_tasks` for sessions with
  several tasks.
- **Groups (`GroupPro`), fNIRS with EEG (`Multimodal`), regions (`REGIONS`):** statistics
  per channel or region with FDR correction, correlation between the modalities, several
  cap sizes.
- **Figures:** responses beside brain maps on the ICBM152 head, montages with regions. Their
  grey lines say how the scalp signal was removed: by SCR, by the GLM's own short-channel
  regressor, or by SCR with a GLM after it that has none of its own.
- **Optional:** BLISSARD and tCCA, ports of the MATLAB originals (`optopro.extras`).
  Experimental: a Monte Carlo simulation of the light in the head
  (`optopro.extras.sensitivity`), each wavelength with its own tissue properties
  (cedalion uses the 830 nm ones for all), refractive index 1.37, for scalp regression
  weighted by it (`o.scr(sensitivity=...)`) and for ground truth
  (`optopro.extras.ground_truth`): a known activation carried to the channels, as a flat
  patch or cedalion's Gaussian blob (`inject_activation`), added to a real recording and
  scored (`recovery`, `benchmark`); known spikes and steps against which a motion correction
  is scored (`add_motion_artifacts`, `artifact_removal`, cedalion's `sim.synthetic_artifact`).
  `o.dot()` and `o.plot_dot()`: an image of where on the brain a response lies (diffuse
  optical tomography, `optopro.extras.dot`), for the place, not for amounts. Layout design
  (`optopro.extras.layout`): where to put the optodes for a region. See EXTRAS.md.
- **Tutorials:** `tutorial_fNIRSPro`, `tutorial_EEGPro` and `tutorial_Statistics`; in
  `tutorial/experimental/`, `tutorial_GroundTruth` (how the test against known responses
  works, then 20 injections), `tutorial_DOT` and `tutorial_LayoutDesign` (one region). They
  run on the public test
  data in `data/` (`fnirs`, `eeg`, `mc`).
- **Installing:** everything comes with `pip install optopro`, the tests' tools (pytest,
  nbformat, nbclient) included; there are no extras to name. Built on cedalion 25.1 (the parts
  used are included) and MNE; Python 3.11 or newer. It leaves packages already in the
  environment as they are, if they are recent enough.
