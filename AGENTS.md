# AGENTS.md

For coding agents (and people) working on optopro: what the project is, where things
are, the conventions the code follows, and how to check a change. `CLAUDE.md` points
here (`@AGENTS.md`). Users read [README.md](README.md); installation is in
[SETUP.md](SETUP.md), the statistics in [STATISTICS.md](STATISTICS.md).

## The project

A Python library for OptoHive's wearable fNIRS headset, with EEG alongside: from a raw
recording (SNIRF, or any EEG format MNE reads) to haemodynamic responses, statistics per
channel or region, group comparisons, and brain maps. Built on
[cedalion](https://github.com/ibs-lab/cedalion) (fNIRS) and [MNE](https://mne.tools) (EEG).
Python 3.11+, BSD 3-Clause (code adapted from cedalion: MIT, see THIRD_PARTY_NOTICES.md).

## Layout

```
optopro/                      the package: from optopro import ...
  __init__.py                 the public names (__all__); a new public function goes here
  _cedalion/                  the modules of cedalion 25.1.0 in use (MIT), only their
                              imports changed: see Rules, Dependencies
  base.py                     Pipeline and @step: steps that record themselves,
                              steps(), recipe, run(), copy(); filter_name
  constants.py                every constant, by topic: stages, REGIONS, colours, sizes,
                              the head model, the extras' tissue values. A new constant
                              goes here, not at the top of the module that uses it
  fnirs/
    pipeline.py               fNIRSPro: the stages (amp, od, conc) and steps
    params.py                 Params, the processing parameters
    processing.py             the fNIRS steps as plain functions (quality, pruning, SCR);
                              split_channels
    block.py                  responses as the data has them, averaged over the blocks;
                              block_means, BLOCK_AVERAGE (what SCR's responses are read off);
                              block_arrays, block_average_arrays (arrays.blocks, .block_average)
    glm.py                    the GLM: design timing, basis, glm_hrf, its responses and block
                              contrasts; GLMModel (what the GLM's responses are read off)
    ar_irls.py                the GLM's fit (AR-IRLS), adapted from cedalion
  eeg/
    pipeline.py               EEGPro: blocks (epochs, spectrum) and events (trials, ERP)
    processing.py             the EEG steps as plain functions
    events.py                 naming anonymous EEG markers from the session's fNIRS files
  group.py                    GroupPro: many subjects (fNIRS or EEG); caps, regions, events
  multimodal.py               Multimodal: a group's fNIRS and EEG; statistics, correlation
  regions.py                  assigning channels to regions (REGIONS), averaging, region maps,
                              plot_regions()
  statistics.py               per-channel t-tests and correlations, FDR (q)
  io.py                       read_snirf, read_eeg, inspect_eeg, eeg_triggers, split_tasks,
                              trigger logs, check_stim
  plots/
    figures.py                the matplotlib figures; ACTIVATION_CMAP
    scheme.py                 light and dark: @themed adds scheme= to a plot function, colour_of()
                              reads constants.SCHEMES while it draws
    brain.py                  the standard head (ICBM152), projection onto the cortex, rendering
    fnirs.py, eeg.py          the response, montage and map figures of each modality
  extras/                     optional, imported only when used: ports of BLISSARD and tCCA;
                              experimental: sensitivity.py, a Monte Carlo simulation of the
                              light (cedalion's forward model, pmcxcl) and scalp regression
                              weighted by it (o.scr(sensitivity=)); ground_truth.py, a known
                              activation carried to the channels by it and added to a real
                              recording, recovery() scoring a pipeline on it; dot.py, the
                              image of where a response lies (o.dot(), o.plot_dot()); layout.py,
                              where to put the optodes for a region (candidates over the whole
                              head and the cap's 66 positions, cap_grid(), simulated once,
                              design(), compare(), plot())
  steps.py, numerics.py       the step record; small helpers (DPF, longest runs)
tutorial/                     tutorial_fNIRSPro, tutorial_EEGPro, tutorial_Statistics (.ipynb)
  experimental/               tutorial_GroundTruth (about 8 minutes, reads the shipped
                              simulations unless SIMULATE is set), tutorial_DOT,
                              tutorial_LayoutDesign
data/                         what the tutorials and tests read, a README in each folder:
  fnirs/                      OptoHive finger tapping (CC BY 4.0), the test sample
  eeg/                        public PhysioNet EEG (ODC-By)
  mc/                         Monte Carlo simulations: the finger-tapping cap, the whole head's
                              candidate positions (full_head*.npz), OptoHive's 66 cap positions
                              (cap_grid*.npz), one slice (cross_section)
tests/                        pytest: the known results on data/, and the tutorials (slow)
.claude/skills/               skills for agents using the library: optopro-install, -load,
                              -process, -analyze (SKILL.md each); keep them in step too
.github/workflows/            tests.yml (every push: lint, format, the fast tests; in full
                              before a release), publish.yml (PyPI)
CHANGELOG.md, CITATION.cff    what changed per release; how to cite
app/                          the browser app (Streamlit, light only); app.py is the page, top to
                              bottom, the rest what it uses: look.py (style, placeholders, status
                              line), store.py (app_data/: uploads, settings.json, results kept; start_settings.json: the
                              branches a start without settings opens on), pipelines.py
                              (branches run step by step and cached, activation, tests), sidebar.py
                              (branch chips and editor, Apply), groups.py (a group's page, groups compared), serve.py + preload.py (the start: the
                              examples computed into the caches meanwhile), quality.py (the amp view: the chosen
                              channel, every check's failing windows, its IMU motion), motion.py
                              (the od view's TDDR, motion windows, IMU), steps.js (dragging the
                              sidebar's steps), keep_scroll.js (the page keeps its
                              height while it reruns), heads.py + heads.js (the 3D heads,
                              plotly.js). Views: amp, od, conc (a curve
                              per branch), brain (a head each), blocks (block averages, t per
                              pipeline and how it was tested); the channel or a brain region (the mean of its long
                              channels, outlined on the heads) chosen in a popover; app_data/ is git-ignored
Dockerfile, compose.yaml      the app without Python (SETUP.md): optopro
                              installed from the clone (pip install -e .)
```

## Concepts the code relies on

- **A pipeline is a recording plus the steps applied to it.** Every processing method is
  decorated with `@step(stage, uses, libraries)`; it returns the new stage, the decorator
  stores it and records the call, so `o.steps()` and `o.recipe` always say how a result
  was made. Steps never change their input in place: `copy()` gives an independent fork.
- **No fixed recipe:** every step is the analysis' choice, with defaults to start from;
  `GroupPro` refuses pipelines whose `recipe` differs.
- **Block design or event-related (EEG):** annotations with a duration are blocks, without
  one events. Methods check which they get (`EEGPro._require`) and say what to use instead.
- **Caps:** OptoHive's cap comes in 54, 56 and 58 cm, with 66 positions (L1-31, R1-31,
  M1-4), of which a layout fills some. The same optode name can lie elsewhere on another
  size or layout (up to about 11 cm, where a layout numbers its optodes differently): match
  positions, not names. `GroupPro.caps` detects them; per-channel group analyses need one
  cap, regions work across caps (each subject assigned with its own positions).
- **Regions** are lists of 10-10 electrode names (`REGIONS`); an fNIRS channel joins the
  region of the listed electrode nearest to its midpoint, within 30 mm.
- **SCR then the GLM** is the default scalp correction, SCR or the GLM alone the
  alternatives; `_split()` refuses a second method on the same `conc`, except the GLM
  after SCR, which then has no scalp regressor of its own (`glm_hrf(scalp=False)`).
- **Statistics:** one value per block, segment, trial or subject; tests in
  `statistics.channel_tests`; which test a call runs is documented in each docstring and
  in STATISTICS.md.

## Conventions

- **Docstrings explain in prose**: what a function does, why, and an example call; the
  units (µM, dB, s, mm). Comments are rare and say why, not what. Match the density and
  tone of the surrounding code.
- **Messages to the user** are full sentences saying what happened and what to do
  (e.g. which method fits instead), printed by the steps (e.g. "dropped 3 channel(s): ...").
- **Colours carry meaning across every figure**: HbO red, HbR blue; brain maps purple
  (decrease) to orange (increase), `ACTIVATION_CMAP`, both sides equally dark; the
  selected channel or region green; significant (q < 0.05) cyan; dropped channels fine
  red; channels outside the distance band fine blue.
- **Light and dark:** every public plot function is `@themed` (`scheme="light"` or
  `"dark"`) and takes its colours from `colour_of(role)`, never a literal: a new colour is a
  role in `constants.SCHEMES` (the dark set overrides only what must change). Figures are
  saved at `FIGURE_DPI` (shown in a notebook at the usual size: the tutorials use the retina
  format), the head and brain at `BRAIN_SCALE` times their window (not with names: VTK draws
  2D labels only within the default window).
- **Figures** are clean: no clutter, titles that say what is shown, grey subtitles for
  the details, the same size across a tutorial.
- **Channel names** follow SNIRF: `SL2DM1` is source L2 to detector M1. An OptoHive optode
  holds a source and a detector 8 mm apart, so the two directions of a path differ in
  length.
- **No MATLAB**; methods ported from MATLAB live in `extras/` with their original cited.

## Checking a change

Check in an environment made as users make it (`pip install -e .`, which brings the
tests' tools):

```bash
pytest -m "not slow"     # minutes: the known results on data, the head, a brain map
pytest -m slow           # the six tutorials, start to finish
ruff check .             # lint: unused names, undefined names, syntax
ruff format .            # the layout of the code (line length 100); CI runs it with --check
```

ruff is not a dependency: `pip install ruff==0.17.6`, the version CI uses, since another may
format differently. Its settings are in `pyproject.toml`; `optopro/_cedalion`, the
tutorials and the Markdown files are left out.

Run the tests from `tests/` (`cd tests; pytest`) to test the installed package rather
than the folder `optopro/`, as CI does. When a change alters a tutorial's output,
rerun it and save it (nbclient, `kernel_name="python3"`, `resources={"metadata":
{"path": "tutorial"}}`), and update any number its text quotes.

The tests check the known results: on `data/fnirs/finger_tapping_1.snirf`, SCR then the GLM
(filtered by `suggest_filter`), each hand raises HbO only over the other hemisphere's channels
(q < 0.05), and left against right tapping is higher on the right (`SR...`, t > 0) and lower on
the left (`SL...`, t < 0); the recording has 48 long channels (20-40 mm); with the eyes
closed, alpha rises most over the occipital region. GitHub runs the fast tests and the two
ruff checks on every push, on Linux with Python 3.11; before a release (`publish.yml`), or
by hand (*Actions → tests → Run workflow*, `full`), all tests and the tutorials on Windows,
macOS and Linux, each with Python 3.11 (`.github/workflows/tests.yml`).

## Releasing

1. Raise `version` in `pyproject.toml` and in `CITATION.cff`, and describe the changes
   at the top of `CHANGELOG.md`.
2. Merge into `main` (the README's links point there) and push.
3. On GitHub, *Releases → Draft a new release*, tag `v` + the version (e.g. `v0.2.0`),
   publish. `publish.yml` runs the full tests, checks that the tag matches `pyproject.toml`,
   builds and uploads to PyPI. A version number can be uploaded only once, ever.

Once, before the first release: on <https://pypi.org>, *Your projects → Publishing → Add
a new pending publisher*: project `optopro`, owner `optohive`, repository
`optopro`, workflow `publish.yml`, environment `pypi`; and on
GitHub, *Settings → Environments → New environment* `pypi`. If the releasing repository
moves, register the new one there too.

## Rules

- **Do not commit or push** unless asked.
- **No study data in the repository**: only `data/`, which is public. Recordings of
  participants stay outside.
- **Keep the documentation in step** with the code: README.md (usage, kept short),
  STATISTICS.md (tests), EXTRAS.md (tCCA, BLISSARD, the Monte Carlo extras), SETUP.md
  (installation), the docstrings, and the tutorials, rerun so their outputs match.
- **Dependencies** go into `pyproject.toml`, with lowest versions only, never exact ones
  or upper limits unless something is known to break (`pint-xarray<0.5`): `pip install
  optopro` must leave an environment's existing packages alone. So cedalion is not a
  dependency: its package pins some 35 packages to exact versions, and the modules in use
  are in `optopro/_cedalion` instead (MIT, see THIRD_PARTY_NOTICES.md). Import from
  there, and change its files only where a package's new version requires it. What
  cedalion's development version has and 25.1 lacks is adapted in
  `optopro/fnirs/regressors.py`.
