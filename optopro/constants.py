"""Every constant optopro uses, in one place, grouped by what it is for. Modules
import what they need from here; objects built by code (ACTIVATION_CMAP, VIEWS,
BLOCK_AVERAGE, ar_irls.TUKEY) stay beside the code that builds them."""

import math


# --- stim tables: what read_snirf and check_stim expect -------------------------------

STIM_COLUMNS = ("onset", "duration", "value", "trial_type")

STIM_EXAMPLE = """\
          onset  duration  value   trial_type
    0    44.020      15.0    1.0  TempCompOff
    1    79.020      15.0    1.0  TempCompOff
    2   638.195      15.0    1.0   TempCompOn
    3   541.020      30.0    1.0     baseline"""

STIM_FROM_MARKERS = """\
    import pandas as pd

    BLOCK_S = 60.0                                   # seconds, from the protocol
    events = rec.stim.sort_values("onset")
    starts = events[events["trial_type"].str.endswith("_BLOCK_START")]
    rec.stim = pd.DataFrame({
        "onset":      starts["onset"].values,
        "duration":   BLOCK_S,
        "value":      1.0,
        "trial_type": starts["trial_type"].str.replace("_BLOCK_START", "").values,
    })"""


# --- regions --------------------------------------------------------------------------

# A coarse default: lobe and side, by the 10-10 electrodes each covers.
REGIONS = {
    "left frontal": ["Fp1", "AF7", "AF3", "F7", "F5", "F3", "F1", "FC5", "FC3", "FC1"],
    "midline frontal": ["Fpz", "AFz", "Fz", "FCz"],
    "right frontal": ["Fp2", "AF8", "AF4", "F8", "F6", "F4", "F2", "FC6", "FC4", "FC2"],
    "left central": ["C5", "C3", "C1", "CP5", "CP3", "CP1"],
    "midline central": ["Cz", "CPz"],
    "right central": ["C6", "C4", "C2", "CP6", "CP4", "CP2"],
    "left temporal": ["FT7", "T7", "TP7", "FT9", "T9", "TP9"],
    "right temporal": ["FT8", "T8", "TP8", "FT10", "T10", "TP10"],
    "left parietal": ["P7", "P5", "P3", "P1", "PO7", "PO3"],
    "midline parietal": ["Pz", "POz"],
    "right parietal": ["P8", "P6", "P4", "P2", "PO8", "PO4"],
    "occipital": ["O1", "Oz", "O2", "Iz"],
}

# One hue per lobe, one shade per side (left darker, right lighter, midline greyer):
# neighbours differ, left and right pairs read as pairs. Regions named otherwise take Paul Tol's colour-blind-safe "muted"
# palette, in order.
LOBE_COLOURS = {
    "frontal": "#cc6677",
    "central": "#44aa99",
    "temporal": "#ddcc77",
    "parietal": "#6699cc",
    "occipital": "#aa4499",
}
MUTED = [
    "#332288",
    "#88ccee",
    "#44aa99",
    "#117733",
    "#999933",
    "#ddcc77",
    "#cc6677",
    "#882255",
    "#aa4499",
]


# --- fNIRS ----------------------------------------------------------------------------

IMU_SIGNALS = ("ACCEL_X", "ACCEL_Y", "ACCEL_Z", "GYRO_X", "GYRO_Y", "GYRO_Z")

# where tddr(local=True) repairs: cedalion's id_motion with the settings of cedalion's own
# example on optical density (a change over t_motion_s above stdev_thresh standard deviations of
# the channel's sample-to-sample change, or above amp_thresh, widened by t_mask_s on each side)
MOTION_WINDOWS = dict(t_motion_s=0.5, t_mask_s=1.0, stdev_thresh=7.0, amp_thresh=5.0)

# the most Gaussian bumps the GLM's basis may give one condition (gaussian_basis): each is
# a column of the design over the whole recording, so a window of hours ran out of memory
MAX_GAUSSIANS = 300

SPATIAL_DIMENSIONS = ["channel", "vertex", "parcel", "voxel"]


# --- EEG ------------------------------------------------------------------------------

# frontal electrodes that pick up eye movements and blinks, used in place of an EOG
# channel when the recording has none
EOG_PROXIES = ("Fp1", "Fp2", "Fpz", "AF7", "AF8")

TOL = 0.02  # s: largest pairing error (the two systems' jitter is a few ms)
MAX_DRIFT = 1e-4  # largest clock-rate difference accepted (6 ms/min; typically < 1 ms/min)
N_OFFSETS = 5  # candidate offsets paired per alignment


# --- figures: colours and sizes -------------------------------------------------------

# Every colour of the figures, by what it shows; plot_...(scheme="dark") draws with the
# second set (plots/scheme.py). Lines keep their meaning in both: HbO red, HbR blue, the
# maps purple to orange (ACTIVATION_CMAP), the picked-out channel green, significant cyan,
# dropped channels red. The dark set repeats only what changes, lighter so it keeps its
# contrast on black; the head and the brain look the same in both.
_LIGHT = {
    "background": "#ffffff",
    "text": "#1a1a1a",  # titles, ticks, and the darkest marks
    "label": "#4d4d4d",  # grey subtitles, notes, colour-bar labels
    "axis": "#4d4d4d",  # zero lines, the identity line
    "guide": "#b3b3b3",  # reference lines: block ends, axes at zero in scatter plots
    "grid": "#ebebeb",
    "block": "#808080",  # the task blocks' shading (drawn faint)
    "before": "#9a9a9a",  # the state a step started from
    "few": "#a3a3a3",  # a group's channels too few subjects kept; channels in no region
    "between": "#e6a117",  # the middle state, when two steps are compared
    "hbo": "#d62728",
    "hbr": "#1f77b4",
    "point": "#2a78d6",  # scatter points and their fit
    "trace": "#3d5a80",  # an EEG channel's raw trace
    "compare": "#2a6f97",  # the second curve of a comparison
    # EEG curves, one colour per frequency band; the second curve of a compared band
    # stands apart from the band's own, so both can be solid (bluish bands: terracotta)
    "bands": {
        "delta": "#5c6b73",
        "theta": "#2a9d8f",
        "alpha": "#c8553d",
        "beta": "#3d5a80",
        "gamma": "#a0785a",
    },
    "compare_bands": {"delta": "#c8553d", "beta": "#c8553d"},
    # lines told apart by what they are: the pipelines of a comparison, the conditions
    "methods": ("#1b9e77", "#7b5ea7", "#e6a117", "#d9622b", "#6b8e23", "#c44e8a"),
    "conditions": ("#2a6f97", "#d9622b", "#1b9e77", "#7b5ea7", "#e6a117", "#c44e8a"),
    # the head and brain maps. Green is reserved for the picked-out channel and
    # purple/orange for the map, so the optodes stay off both.
    "brain": "#d9d2cc",
    "scalp": "linen",
    "source": "#1a1a1a",
    "detector": "#1f77b4",
    "optode": "#111111",  # an optode holding both a source and a detector
    "channel": "#4d4d4d",
    "active": "#00c04b",
    "dropped": "#d62728",  # long channels the quality checks dropped: fine red lines
    "unused": "#6baed6",  # channels outside both distance bands, never used
    "significant": "#00a3d9",  # channels a test found significant: cyan tubes / discs
    "electrode": "#111111",  # EEG electrodes: small black discs on the scalp
    "region": "#5a5550",  # regions: thin outlines on the cortex (significant: cyan)
    "head_label": "#2b3138",  # the optodes' and electrodes' names on the head
    "target": "#2ca02c",  # the region a layout is for; where DOT places a response
    "free": "#c0392b",  # the free optodes of a layout
    "position": "#7d7d7d",  # the cap positions a layout fills
    "halo": "white",  # around the picked-out and significant channels, behind the head's names
}
SCHEMES = {
    "light": _LIGHT,
    "dark": {
        **_LIGHT,
        "background": "#171614",  # Streamlit's dark theme, so the app and its figures are one
        "text": "#edebe8",
        "label": "#b3b3b3",
        "axis": "#b3b3b3",
        "guide": "#5c5c5c",
        "grid": "#2d2b27",
        "block": "#9aa0a6",
        "before": "#8a8a8a",
        "few": "#6e6e6e",
        "hbo": "#ff6b6b",
        "hbr": "#5aa9e6",
        "point": "#5aa9e6",
        "trace": "#8fb3d9",
        "compare": "#5aa9e6",
        "bands": {**_LIGHT["bands"], "delta": "#9aa8b0", "beta": "#7fa3cc"},
        "methods": ("#1b9e77", "#a58bd1", "#e6a117", "#d9622b", "#8db33a", "#e07ab0"),
        "conditions": ("#5aa9e6", "#d9622b", "#1b9e77", "#a58bd1", "#e6a117", "#e07ab0"),
        "channel": "#5c5c5c",
        "position": "#6e7681",
    },
}
FIGURE_DPI = (
    200  # pixels per inch of saved figures (savefig); shown in a notebook at its usual size
)
BRAIN_SCALE = 2  # the head and brain maps rendered at this many times their window's pixels

# One size for every figure here, so flipping between them in a notebook does
# not make the plots jump around. Panels share it out between themselves.
FIGURE_SIZE = (12.5, 4.0)

UNIT_NAMES = {"micromolar": "µM", "volt": "V", "dimensionless": ""}

GREEK = {"delta": "δ", "theta": "θ", "alpha": "α", "beta": "β", "gamma": "γ"}


# --- the head and brain maps ----------------------------------------------------------

OPTODE_MAX_MM = 15  # same number (S15, D15) and closer: one optode

# Gaussian spread of a channel's value across the surface, in mm
SIGMA_MM, RADIUS_MM, MIN_WEIGHT = 10.0, 22.0, 0.18
MAX_DEPTH_MM = 30.0  # deeper than this, a channel's line fell between the hemispheres

# the views a map can show, by name: direction to look from, which way is up, how far
# back to stand. The head's +x is its right, +y its front, +z its top.
VIEW_ANGLES = {
    "front": ((0, 1, 0), (0, 0, 1), 700),
    "top": ((0, 0, 1), (0, 1, 0), 560),
    "back": ((0, -1, 0), (0, 0, 1), 700),
    "left": ((-1, 0, 0), (0, 0, 1), 700),
    "right": ((1, 0, 0), (0, 0, 1), 700),
}
HEAD_VIEWS = ("front", "top")  # shown by default, side by side

REGION_RADIUS_MM = {False: RADIUS_MM, True: 35.0}  # fNIRS; EEG, whose electrodes lie
# about 5 cm apart

# Spellings of the standard landmarks in recordings, and the names the head model uses.
# The fit pairs landmarks by name and needs at least 3 in common, so a recording that
# writes "NASION" where the head model says "Nz" would otherwise not fit at all.
LANDMARK_NAMES = {
    "NASION": "Nz",
    "NAS": "Nz",
    "NZ": "Nz",
    "INION": "Iz",
    "INI": "Iz",
    "IZ": "Iz",
    "LPA": "LPA",
    "RPA": "RPA",
    "CZ": "Cz",
    "AL": "LPA",
    "AR": "RPA",
    "A1": "LPA",
    "A2": "RPA",
}

# The ICBM152 head as cedalion's development version builds it (cedalion.dot.
# get_standard_headmodel("icbm152")): its surfaces and 10-10 landmarks, from cedalion's
# data server, built with 25.1's TwoSurfaceHeadModel. Same meshes and landmarks.
HEAD_MODEL_URL = "https://doc.ibs.tu-berlin.de/cedalion/datasets/26.5.1/hm_icbm152.zip"
HEAD_MODEL_HASH = "sha256:91bb99709b6ceadd41674acc0db6cf26d70dccb57e41797b474aa9ce6aeed3e8"


# --- extras (experimental): layout design, the light's simulation, ground truth -------

CANDIDATE_MM = 15.0  # candidate spacing: below the cap's placement error, ~10 mm
PAIR_MM = 45.0  # longest pair simulated
CHANNEL_MM = (20.0, 40.0)  # the long channels optopro keeps
# Noise of a 6-block mean, OD at 850 nm, against distance d (mm): the rest blocks of
# an earlier finger-tapping recording with this cap (no longer shipped) after the quality checks and
# TDDR (the recipe before
# 2026-11 (measured by LayoutDesign/noise.py; not yet re-measured without TDDR); 12-block mean,
# exp(-7.93 + 0.059 d)), times sqrt(2).
NOISE_OD = (math.log(math.sqrt(2)) - 7.93, 0.059)
# The largest block-mean response there (right tapping, a 20-40 mm channel), OD at 850 nm.
RESPONSE_OD = 1.3e-2

# OptoHive's 66 cap positions as its layout diagram draws them (pixels: x to the right, y
# down; the nose up, the subject's left on the left), read off the "full" layout image.
OPTOHIVE_GRID_2D = {
    "M1": (357.6, 268.5),
    "L1": (262.4, 294.2),
    "R1": (452.7, 294.2),
    "L2": (321.7, 314.2),
    "R2": (393.5, 314.3),
    "L3": (196.4, 343.6),
    "R3": (518.6, 343.7),
    "L4": (251.9, 359.2),
    "R4": (463.1, 359.3),
    "L5": (308.7, 370.2),
    "R5": (406.4, 370.2),
    "L8": (267.7, 412.6),
    "R8": (447.2, 412.6),
    "L7": (210.9, 414.9),
    "R7": (504.3, 414.9),
    "L6": (151.4, 421.5),
    "R6": (563.6, 421.6),
    "L9": (325.2, 424.8),
    "R9": (389.7, 424.9),
    "L13": (289.5, 465.1),
    "R13": (425.5, 465.2),
    "L12": (235.5, 468.9),
    "R12": (479.6, 468.9),
    "M2": (357.5, 470.5),
    "L11": (183.3, 488.3),
    "R11": (531.9, 488.4),
    "L10": (122.5, 507.4),
    "R10": (592.4, 507.4),
    "L17": (319.9, 508.3),
    "R17": (395.4, 508.3),
    "L16": (271.0, 517.4),
    "R16": (444.0, 517.5),
    "L15": (222.9, 529.9),
    "R15": (492.2, 529.9),
    "M3": (357.5, 536.6),
    "L14": (175.6, 555.3),
    "R14": (539.4, 555.3),
    "L21": (310.5, 556.4),
    "R21": (404.6, 556.4),
    "L20": (265.4, 566.0),
    "R20": (449.4, 566.1),
    "L19": (222.1, 587.4),
    "R19": (492.7, 587.5),
    "L25": (311.8, 598.4),
    "R25": (403.2, 598.5),
    "M4": (357.5, 604.1),
    "L24": (267.3, 612.2),
    "R24": (447.7, 612.3),
    "L18": (183.8, 621.5),
    "R18": (531.1, 621.6),
    "L27": (326.3, 638.7),
    "R27": (389.0, 638.8),
    "L23": (233.6, 642.2),
    "R23": (481.5, 642.3),
    "L26": (282.3, 656.4),
    "R26": (432.6, 656.4),
    "L22": (211.4, 682.6),
    "R22": (503.7, 682.7),
    "L29": (327.1, 688.7),
    "R29": (387.6, 688.7),
    "L28": (274.0, 697.3),
    "R28": (440.8, 697.4),
    "L31": (325.3, 730.5),
    "R31": (389.8, 730.5),
    "L30": (250.7, 732.0),
    "R30": (464.1, 732.1),
}

# (absorption μa, reduced scattering μs') at 830 nm, 1/mm: cedalion's values
AT_830_NM = {
    "scalp": (0.0191, 0.66),
    "skull": (0.0136, 0.86),
    "csf": (0.0026, 0.01),
    "gm": (0.0186, 1.10),
    "wm": (0.0186, 1.10),
}
# water volume fraction: soft tissue, bone, fluid, grey and white matter
WATER_FRACTION = {"scalp": 0.65, "skull": 0.20, "csf": 1.0, "gm": 0.80, "wm": 0.70}
# b in μs' ∝ λ^-b (Jacques 2013, table 2: skin 1.421, bone 0.716, brain 1.611); the fluid
# scatters hardly at all, and evenly
SCATTERING_POWER = {"scalp": 1.421, "skull": 0.716, "csf": 0.0, "gm": 1.611, "wm": 1.611}
OXYGEN_SATURATION = 0.70  # of the blood in every tissue, arteries and veins mixed
REFRACTIVE_INDEX = 1.37  # every tissue; the air around the head 1.0

# water's absorption, 1/cm (Segelstein 1981, from omlc.org/spectra/water)
WATER_ABSORPTION = (
    (681, 0.0042454),
    (685, 0.0045298),
    (690, 0.0048303),
    (695, 0.0053574),
    (700, 0.0060120),
    (705, 0.0073112),
    (710, 0.0088510),
    (715, 0.010544),
    (719, 0.012736),
    (724, 0.015850),
    (729, 0.019810),
    (735, 0.023063),
    (740, 0.024773),
    (745, 0.025818),
    (750, 0.026125),
    (755, 0.026294),
    (760, 0.026114),
    (766, 0.025770),
    (769, 0.024950),
    (775, 0.023981),
    (780, 0.022706),
    (785, 0.021429),
    (791, 0.020374),
    (794, 0.019902),
    (800, 0.019640),
    (805, 0.019815),
    (809, 0.020657),
    (815, 0.022335),
    (820, 0.024829),
    (824, 0.027737),
    (830, 0.030905),
    (836, 0.033732),
    (840, 0.036808),
    (845, 0.039990),
    (849, 0.043343),
    (855, 0.046336),
    (859, 0.048978),
    (865, 0.051515),
    (871, 0.054074),
    (875, 0.056111),
    (879, 0.057942),
)

TASK = "synthetic"
