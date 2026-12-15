"""Ground truth for testing the processing: a known activation in the cortex, carried
to the channels by a Monte Carlo simulation of the light, and added to a real recording.
Optional and experimental, for developing and comparing methods (see EXTRAS.md):

    from optopro.extras.ground_truth import (head_sensitivity, inject_activation,
                                                recovery, scalp_map, synthetic_blocks)

Real recordings have no right answer to check a method against. Adding a response of
known place, timing and size to one does: whatever the recording's own noise (heartbeat,
Mayer waves, scalp blood flow, motion, poor coupling), the method should find the added
response, at its size, where it was put, and nothing where it was not.

    sens = head_sensitivity(rec, "montage.nc")           # once per cap size and layout, ~10 min on a GPU
    blocks = synthetic_blocks(rec, n=10, seed=1)
    rec2, truth = inject_activation(rec, sens, blocks, at="C3", peak_uM=0.15)
    o = fNIRSPro(rec2).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5)).scr()
    table, summary = recovery(o, truth)                  # hits, false alarms, amplitude

The simulation is what makes the added response realistic: each channel sees the
activation as strongly as the light it carries passes through the activated cortex, so
long channels over it see it most, farther ones less, and short channels almost nothing
(on the test cap 0.1 to 0.2% of their pathlength is brain, against 9 to 12% for long
channels). A
task-linked change in the scalp can be added as well (scalp_uM): the hardest case for
scalp regression, since it rises and falls with the task.

Motion artifacts have their own pair: add_motion_artifacts adds known spikes and steps (cedalion's
synthetic artifacts), and artifact_removal scores a step against the recording without them.

Limits: the head is the standard ICBM152 one and the optodes sit where the cap model puts
them, so the spread is typical rather than individual. cedalion 25.1 gives every
wavelength the same tissue properties (AtlasViewer's), so the absolute pathlengths are
not to be trusted (about twice the age-based DPF's): the activation's size is therefore
set in channel space, as the response the most activated channel should show, and only
the simulation's relative spread is used. Not for testing an image reconstruction that
uses the same sensitivity (the "inverse crime").
"""

import contextlib
import copy
import io

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import gamma
from sklearn.metrics import roc_auc_score

import optopro._cedalion.nirs  # noqa: F401  (makes cedalion.nirs reachable)
from optopro import _cedalion as cedalion
from optopro._cedalion.dataclasses.recording import Recording

from ..fnirs.params import Params
from ..fnirs.block import block_means
from ..fnirs.processing import to_seconds
from ..plots.brain import standard_head
from .sensitivity import _load_sensitivity, head_sensitivity  # noqa: F401
from ..constants import TASK
from ..constants import BRAIN_SCALE
from ..plots.scheme import colour_of, themed


def synthetic_blocks(
    rec: Recording,
    n: int = 10,
    block_s: float = 15.0,
    gap_s: tuple[float, float] = (20.0, 35.0),
    margin_s: float = 30.0,
    seed: int = 0,
) -> pd.DataFrame:
    """`n` blocks of `block_s` seconds at random onsets, as a table of blocks
    (trial_type "synthetic"): each block starts a random `gap_s` after the previous
    one ends, the first `margin_s` after the recording starts.

        blocks = synthetic_blocks(rec, n=10, seed=1)

    Random onsets are not locked to anything the recording holds, so its own tasks and
    physiology average out of the synthetic blocks rather than imitating a response.
    """
    rng = np.random.default_rng(seed)
    end = _seconds(rec)[-1] - margin_s
    onsets, t = [], margin_s + rng.uniform(0, gap_s[1] - gap_s[0])
    for _ in range(n):
        if t + block_s > end:
            raise ValueError(
                f"{n} blocks of {block_s:g} s with gaps of {gap_s[0]:g}-"
                f"{gap_s[1]:g} s do not fit in the recording ({end + margin_s:.0f} "
                f"s); ask for fewer blocks or shorter gaps"
            )
        onsets.append(round(t, 3))
        t += block_s + rng.uniform(*gap_s)
    return pd.DataFrame({"onset": onsets, "duration": block_s, "value": 1.0, "trial_type": TASK})


def inject_activation(
    rec: Recording,
    sensitivity: xr.DataArray,
    blocks: pd.DataFrame,
    at: str | tuple = "C3",
    radius_mm: float = 10.0,
    peak_uM: float = 0.15,
    hbr_ratio: float = -0.3,
    scalp_uM: float = 0.0,
    scalp_map: np.ndarray | None = None,
    subject_age: int = 30,
    shape: str = "patch",
) -> tuple[Recording, pd.DataFrame]:
    """A copy of `rec` with a known response added to its light intensity, and the
    response every channel should show: (recording, truth).

        rec2, truth = inject_activation(rec, sens, blocks, at="C3", peak_uM=0.15)
        rec2, truth = inject_activation(rec, sens, blocks, at="F3", scalp_uM=0.15)

    The brain: the cortex within `radius_mm` of the point under `at` (a 10-10 electrode,
    or a point (i, j, k) in the head's voxels, mm) changes by the same amount (`shape`
    "patch"), or, with `shape` "blob", by an amount falling off like a Gaussian of the
    distance along the cortex, as cedalion's build_spatial_activation makes it, with a
    standard deviation of radius_mm / 2 (down to 13% at radius_mm, and less across a fold,
    which the distance along the surface counts as far). Its HbO
    following a canonical haemodynamic response to every block (a double gamma
    convolved with the block, peak about 5 s after a short block) and its HbR
    `hbr_ratio` times that. Its size is set so that the most activated channel shows a
    block mean of `peak_uM` µM HbO, about a typical tapping response at 0.15; 0 adds no
    brain activation (to count false alarms).

    The scalp: `scalp_uM` > 0 adds a task-locked change of HbO in the whole skin,
    faster than the brain's (a gamma peaking about 3 s after a short block), sized so
    that the short channels show a block mean of `scalp_uM` µM (their median). Scalp
    regression should remove it; what is left of it in the long channels is a false
    response. `scalp_map`: how strongly each point of the scalp changes, relative, one
    value per scalp vertex of `sensitivity` (e.g. scalp_map(sensitivity, seed=1));
    the whole skin alike if unset. Real scalp blood flow does not change alike
    everywhere, which favours scalp references near each channel.

    Every channel sees both through the light it carries (`sensitivity`, see
    head_sensitivity), added as optical density to the raw intensity: amp *
    exp(-ΔOD). The blocks are added to rec.stim as trial_type "synthetic".

    truth, one row per channel: "brain HbO" and "brain HbR", the block mean (µM) the
    added brain activation gives this channel when converted as fNIRSPro converts
    (modified Beer-Lambert law, DPF for `subject_age`); "scalp HbO", the same for the
    added scalp change; "distance" in mm. Pass the same subject_age to fNIRSPro's Params.
    """
    if shape not in ("patch", "blob"):
        raise ValueError(f'shape: "patch" or "blob", not {shape!r}')
    rec = copy.deepcopy(rec)
    to_seconds(rec)
    amp = rec["amp"]
    missing = sorted(set(map(str, amp.channel.values)) - set(map(str, sensitivity.channel.values)))
    if missing:
        raise ValueError(
            f"the sensitivity has no {', '.join(missing[:5])}"
            f"{' ...' if len(missing) > 5 else ''}: it was computed for another "
            f"montage; compute it for this recording's (head_sensitivity)"
        )
    sens = sensitivity.sel(channel=amp.channel.values, wavelength=amp.wavelength.values)
    sens = sens.pint.dequantify() if hasattr(sens, "pint") else sens
    t = amp.time.values
    block_s = float(blocks["duration"].max())

    head = standard_head()
    brain_xyz = np.asarray(head.brain.vertices.pint.dequantify().values, float)
    centre = _cortex_point(head, brain_xyz, at)
    is_brain = sens.is_brain.values
    if int(is_brain.sum()) != len(brain_xyz):
        raise ValueError(
            f"the sensitivity has {int(is_brain.sum())} points on the cortex, the "
            f"standard head {len(brain_xyz)}: it was simulated on another head "
            f"model (or with its surfaces simplified differently), so its points "
            f"cannot be told apart; compute it with head_sensitivity"
        )
    if shape == "patch":
        patch = np.linalg.norm(brain_xyz - centre, axis=1) <= radius_mm
        brain_gain = sens.isel(vertex=np.where(is_brain)[0][patch]).sum("vertex")  # mm
    else:
        weights = xr.DataArray(_blob(head, brain_xyz, centre, radius_mm / 2), dims="vertex")
        brain_gain = (sens.isel(vertex=np.where(is_brain)[0]) * weights).sum("vertex")
    scalp = sens.isel(vertex=np.where(~is_brain)[0])
    if scalp_map is not None:
        if len(scalp_map) != scalp.sizes["vertex"]:
            raise ValueError(
                f"scalp_map: one value per scalp vertex of the sensitivity "
                f"({scalp.sizes['vertex']}), not {len(scalp_map)}"
            )
        scalp = scalp * xr.DataArray(np.asarray(scalp_map, float), dims="vertex")
    scalp_gain = scalp.sum("vertex")

    onsets = blocks["onset"].to_numpy(float)
    brain_course = _course(t, onsets, block_s, _double_gamma)
    scalp_course = _course(t, onsets, block_s, _fast_gamma)
    ec = cedalion.nirs.get_extinction_coefficients("prahl", amp.wavelength.values)
    ec = ec.pint.to("1 / millimeter / molar").pint.dequantify()

    def od(gain, hbo, hbr):
        """ΔOD (channel, wavelength, time) of 1 µM HbO (times hbo) and HbR (times hbr)."""
        mua = (ec.sel(chromo="HbO") * hbo + ec.sel(chromo="HbR") * hbr) * 1e-6  # 1/mm per µM
        return (gain * mua).transpose("channel", "wavelength").values[..., None]

    brain_od = od(brain_gain, 1.0, hbr_ratio) * brain_course
    scalp_od = od(scalp_gain, 1.0, 0.0) * scalp_course
    distance = _distances(rec, amp)
    brain = _channel_means(brain_od, amp, rec, blocks, block_s, subject_age)
    scalp = _channel_means(scalp_od, amp, rec, blocks, block_s, subject_age)

    long = distance >= 20
    brain_scale = peak_uM / brain.loc[long, "HbO"].max() if peak_uM else 0.0
    short = distance <= 10
    scalp_scale = scalp_uM / scalp.loc[short, "HbO"].median() if scalp_uM else 0.0
    delta = xr.DataArray(
        brain_scale * brain_od + scalp_scale * scalp_od,
        dims=("channel", "wavelength", "time"),
        coords={"channel": amp.channel, "wavelength": amp.wavelength, "time": amp.time},
    )
    rec["amp"] = (amp * np.exp(-delta)).transpose(*amp.dims).assign_attrs(amp.attrs)
    rec.stim = pd.concat([rec.stim, blocks], ignore_index=True)

    truth = pd.DataFrame(
        {
            "brain HbO": brain_scale * brain["HbO"],
            "brain HbR": brain_scale * brain["HbR"],
            "scalp HbO": scalp_scale * scalp["HbO"],
            "distance": distance,
        }
    )
    truth.index.name = "channel"
    truth.attrs = dict(
        at=at, radius_mm=radius_mm, peak_uM=peak_uM, scalp_uM=scalp_uM, block_s=block_s, shape=shape
    )
    return rec, truth


def scalp_map(
    sensitivity: xr.DataArray, spread: float = 0.5, size_mm: float = 40.0, seed: int = 0
) -> np.ndarray:
    """An uneven scalp change for inject_activation: one positive weight per scalp
    vertex of `sensitivity`, varying smoothly over the head, mean 1, about ±`spread`.

        rec2, truth = inject_activation(rec, sens, blocks, scalp_uM=0.15,
                                        scalp_map=scalp_map(sens, seed=1))

    A sum of random Gaussian bumps `size_mm` wide over the scalp, rescaled.
    """
    head = standard_head()
    xyz = np.asarray(head.scalp.vertices.pint.dequantify().values, float)
    if len(xyz) != int((~sensitivity.is_brain.values).sum()):
        raise ValueError("the sensitivity's scalp is not the standard head's")
    rng = np.random.default_rng(seed)
    field = np.zeros(len(xyz))
    for centre in xyz[rng.choice(len(xyz), 12, replace=False)]:
        field += rng.normal() * np.exp(-np.sum((xyz - centre) ** 2, axis=1) / (2 * size_mm**2))
    field = (field - field.mean()) / (field.std() or 1.0)
    return np.clip(1 + spread * field, 0.05, None)


def recovery(
    o,
    truth: pd.DataFrame,
    regions: dict | None = None,
    chromo: str = "HbO",
    active: float = 0.5,
    quiet: float = 0.1,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.Series]:
    """What pipeline `o` (built on a recording from inject_activation, processed) finds
    in the synthetic blocks, against what was added: (table, summary).

        table, summary = recovery(scr, truth)
        table, summary = recovery(scr, truth, chromo="HbR")      # HbR: a decrease
        table, summary = recovery(glm, truth, regions=REGIONS)   # per region

    Per long channel (or region): "true", the brain block mean of `chromo` added (µM,
    see inject_activation; a region's is the mean over the long channels o kept, as its
    measured value is); "found", the mean of the blocks o.statistics("synthetic",
    chromo=chromo) measures, its "t" and "q (FDR)"; "kind": "active" where true is at
    least `active` times the largest in size, "quiet" where it is at most `quiet` times
    it (everything, when no brain activation was added), else "edge", counted in
    neither.

    summary: "hit rate", the share of active channels found (q < alpha, changed in the
    direction added: up for HbO, down for HbR); "false alarm rate", the share of quiet
    channels with q < alpha either way; "amplitude", the median of found / true over the
    active channels (1 is exact, below 1 the method removed part of the response); "auc",
    how often an active channel's t, in the direction added, beats a quiet channel's (0.5
    chance, 1 perfect): how well the method ranks the channels, whatever the threshold;
    and how many of each kind.
    """
    stats = o.statistics(TASK, regions=regions, chromo=chromo)
    true = truth[f"brain {chromo}"].reindex(o.long_channels)  # the channels o measures
    if regions is not None:
        from ..regions import by_region

        true = by_region(o, true.to_frame().T, regions).iloc[0]
    found_col = next(c for c in stats.columns if str(c).startswith("mean"))
    table = pd.DataFrame(
        {
            "true": true.reindex(stats.index),
            "found": stats[found_col],
            "t": stats["t"],
            "q (FDR)": stats["q (FDR)"],
        }
    )
    sign = np.sign(table["true"].sum()) or 1.0  # the direction that was added
    table["kind"] = _kinds(table["true"], active, quiet)
    on, off = table[table.kind == "active"], table[table.kind == "quiet"]
    summary = pd.Series(
        {
            "hit rate": ((on["q (FDR)"] < alpha) & (np.sign(on["t"]) == sign)).mean()
            if len(on)
            else np.nan,
            "false alarm rate": (off["q (FDR)"] < alpha).mean() if len(off) else np.nan,
            "amplitude": (on["found"] / on["true"]).median() if len(on) else np.nan,
            "auc": roc_auc_score(
                [1] * len(on) + [0] * len(off), sign * pd.concat([on["t"], off["t"]])
            )
            if len(on) and len(off)
            else np.nan,  # auc
            "active": len(on),
            "quiet": len(off),
        }
    )
    return table, summary


def benchmark(
    rec: Recording,
    sensitivity: xr.DataArray,
    methods: dict,
    sizes=(0.10, 0.15, 0.30),
    n: int = 20,
    nulls: int = 10,
    scalp_uM: float = 0.15,
    subject_age: int = 30,
    seed: int = 0,
) -> pd.DataFrame:
    """Every method in `methods` on the same injections, scored by recovery: one row per
    injection and method, with its size (peak µM, 0 for a null), case, method and
    recovery's summary (hit rate, false alarm rate, amplitude, auc).

        methods = {"SCR then GLM": lambda r: fNIRSPro(r).interpolate().snr().cv().cardiac().sci().psp()
                       .filter("conc", (0.01, 0)).scr().glm(trial_types="synthetic"),
                   "SCR": lambda r: fNIRSPro(r).interpolate().snr().cv().cardiac().sci().psp().filter("conc", (0.01, 0.5)).scr()}
        results = benchmark(rec, sens, methods)
        results[results["size"] > 0].groupby(["size", "method"])["auc"].agg(["mean", "sem"])

    `n` responses of each size under a random long channel, each with its own 10 blocks
    of 15 s and an uneven, task-locked scalp change of `scalp_uM`; then `nulls` with the
    scalp change alone, where only false alarms count. A method is a function from the
    injected recording to a processed pipeline; its messages are silenced. The same
    `seed` gives the same injections, so methods benchmarked apart compare case by case.
    """
    rng = np.random.default_rng(seed)
    distance = _distances(rec, rec["amp"])
    p = Params()
    long = distance[distance.between(p.min_long * 1000, p.max_long * 1000)].index
    rows = []
    for size, case in [(s, k) for s in sizes for k in range(n)] + [(0.0, k) for k in range(nulls)]:
        draw = int(rng.integers(1 << 31))
        injected, truth = inject_activation(
            rec,
            sensitivity,
            synthetic_blocks(rec, n=10, seed=draw),
            at=cortex_under(sensitivity, str(rng.choice(long))),
            peak_uM=size,
            scalp_uM=scalp_uM,
            scalp_map=scalp_map(sensitivity, seed=draw + 1),
            subject_age=subject_age,
        )
        for name, method in methods.items():
            with contextlib.redirect_stdout(io.StringIO()):
                o = method(injected)
            rows.append({"size": size, "case": case, "method": name, **recovery(o, truth)[1]})
    return pd.DataFrame(rows)


def response_curves(
    o,
    truth: pd.DataFrame,
    chromo: str = "HbO",
    active: float = 0.5,
    quiet: float = 0.1,
    before_s: float = 2.0,
    after_s: float = 5.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What pipeline `o` finds over time against what was added: (found, true), each with
    the seconds from the block's onset as index and columns "active" and "quiet", the mean
    response (µM) over those channels (see recovery for the two kinds).

        found, true = response_curves(glm, truth)

    found: the responses plot_response draws, block-averaged or, after a GLM, modelled.
    true: the brain activation that was injected, block-averaged in the same way: every
    channel follows the same course, scaled to its block mean in truth. Without the scalp
    change, so that what a method leaves of the scalp shows as a difference.
    """
    _, _, curves, _, blocks, task = o._responses(TASK, None, before_s, after_s)
    curves = curves.sel(trial_type=task, chromo=chromo).pint.dequantify()
    channels = [c for c in o.long_channels if c in set(map(str, curves.channel.values))]
    means = truth[f"brain {chromo}"].reindex(channels)
    kinds = _kinds(means, active, quiet)
    reltime = curves.reltime.values
    time = (
        o.conc.time.pint.dequantify().values if hasattr(o.conc.time, "pint") else o.conc.time.values
    )
    onsets = o.rec.stim.loc[o.rec.stim["trial_type"] == TASK, "onset"].to_numpy(float)
    block_s = blocks[task]
    course = _course(time, onsets, block_s, _double_gamma)
    shape = np.mean([np.interp(onset + reltime, time, course) for onset in onsets], axis=0)
    shape -= shape[reltime < 0].mean()
    shape /= shape[(reltime >= 0) & (reltime < block_s)].mean()
    found, true = {}, {}
    for kind in ("active", "quiet"):
        members = list(kinds.index[kinds == kind])
        found[kind] = curves.sel(channel=members).mean("channel").values
        true[kind] = means[members].mean() * shape
    index = pd.Index(reltime, name="seconds from onset")
    return pd.DataFrame(found, index=index), pd.DataFrame(true, index=index)


@themed
def plot_overlap(sens: xr.DataArray, truth: pd.DataFrame, channels: list[str]):
    """How a channel gets its share of an injected activation; returns the figure.

        rec2, truth = inject_activation(rec, sens, blocks, at="C3", radius_mm=30)
        fig = plot_overlap(sens, truth, ["SL12DL13", "SL16DL15"])

    Per channel, its light (orange) and the activated patch (teal) laid over each other on
    the cortex: where they overlap turns dark. The light in that overlap, added up, is the
    channel's gain, which sets the response it receives. `sens`: the sensitivity the
    activation was injected with, so that the figure shows what the channels really got.
    Log scale, three decades, the longest wavelength.
    """
    import matplotlib.pyplot as plt
    import pyvista as pv
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    head = standard_head()
    xyz = np.asarray(head.brain.vertices.pint.dequantify().values, float)
    faces = np.asarray(head.brain.mesh.faces)
    mesh = pv.PolyData(xyz, np.hstack([np.full((len(faces), 1), 3), faces]).astype(np.int64))
    centre = _cortex_point(head, xyz, truth.attrs["at"])
    patch = np.linalg.norm(xyz - centre, axis=1) <= truth.attrs["radius_mm"]
    longest = sens.sel(wavelength=float(sens.wavelength.max()))
    light = {c: longest.sel(channel=c).values[sens.is_brain.values] for c in channels}
    top = max(v[patch].max() for v in light.values())
    direction = (centre - xyz.mean(0)) / np.linalg.norm(centre - xyz.mean(0))
    plain, orange, teal, dark = (
        np.array(to_rgb(c)) for c in ("#e9e4dc", "#ef8a3c", "#3fb8a8", "#2b1140")
    )

    def render(channel):
        strength = np.clip((np.log10(np.clip(light[channel] / top, 1e-6, None)) + 3) / 3, 0, 1)[
            :, None
        ]
        colour = plain * (1 - strength) + orange * strength
        colour[patch] = (teal * (1 - strength) + dark * strength)[patch]
        mesh.point_data["c"] = (255 * colour).astype(np.uint8)
        plotter = pv.Plotter(off_screen=True, window_size=(640, 560))
        plotter.set_background(colour_of("background"))
        plotter.add_mesh(
            mesh, scalars="c", rgb=True, smooth_shading=True, ambient=0.45, diffuse=0.6, specular=0
        )
        plotter.camera_position = [tuple(centre + direction * 190), tuple(centre), (0, 0, 1)]
        image = plotter.screenshot(return_img=True, scale=BRAIN_SCALE)
        plotter.close()
        return image

    fig, axes = plt.subplots(
        1, len(channels), figsize=(max(3.4 * len(channels), 10), 4.6), squeeze=False
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.72, bottom=0.1, wspace=0.03)
    for ax, channel in zip(axes[0], channels):
        ax.imshow(render(channel))
        ax.axis("off")
        ax.text(0, 1.17, channel, transform=ax.transAxes, fontsize=11, fontweight="bold")
        ax.set_title(
            f"light in the overlap: {light[channel][patch].sum():.2f} mm\n"  # two lines,
            f"so it gets {truth.loc[channel, 'brain HbO']:.2f} µM",  # or they meet
            loc="left",
            fontsize=9.5,
            color=colour_of("label"),
        )
    fig.suptitle(
        "How much a channel gets from the injection: where its light overlaps the patch",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Patch(color=orange, label="the channel's light"),
            Patch(color=teal, label="the activated patch"),
            Patch(color=dark, label="overlap: darker means more of its light there"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    return fig


# --- helpers ------------------------------------------------------------------


def _kinds(true: pd.Series, active: float, quiet: float) -> pd.Series:
    """Per channel "active", "quiet" or, in between, "edge", from the response it was given."""
    top = true.abs().max()
    if not top > 0:
        return pd.Series("quiet", index=true.index)
    kinds = pd.Series("edge", index=true.index)
    kinds[true.abs() >= active * top] = "active"
    kinds[true.abs() <= quiet * top] = "quiet"
    return kinds


def _seconds(rec: Recording) -> np.ndarray:
    t = rec["amp"].time
    scale = 1.0 if str(t.attrs.get("units", "")) in ("s", "second", "seconds") else 1e-3
    return t.values * scale


def _cortex_point(head, brain_xyz: np.ndarray, at) -> np.ndarray:
    """The cortex vertex nearest to a 10-10 electrode (by name) or to a point (i, j, k)."""
    if isinstance(at, str):
        landmarks = head.landmarks.pint.dequantify()
        names = {str(label).upper(): i for i, label in enumerate(landmarks.label.values)}
        if at.upper() not in names:
            raise ValueError(
                f"at={at!r}: not a 10-10 position of the head model; e.g. "
                f"'C3', 'C4', 'F3', 'Fz', or a point (i, j, k)"
            )
        point = np.asarray(landmarks.values[names[at.upper()]], float)
    else:
        point = np.asarray(at, float)
    return brain_xyz[np.argmin(np.linalg.norm(brain_xyz - point, axis=1))]


def _double_gamma(s: np.ndarray) -> np.ndarray:
    """The canonical haemodynamic response (SPM's): a peak at 5 s, an undershoot later."""
    return gamma.pdf(s, 6) - gamma.pdf(s, 16) / 6


def _blob(head, brain_xyz: np.ndarray, centre: np.ndarray, sigma_mm: float) -> np.ndarray:
    """cedalion's blob on the cortex: a Gaussian of the distance along the surface from the
    vertex nearest `centre`, 1 there, one weight per vertex."""
    from .._cedalion import units
    from .._cedalion.sim.synthetic_hrf import build_spatial_activation

    seed = int(np.argmin(np.linalg.norm(brain_xyz - centre, axis=1)))
    # the standard head's surfaces carry no unit, their coordinates are mm: say the same
    unit = units.dimensionless if head.brain.units.dimensionless else units.mm
    blob = build_spatial_activation(
        head, seed, spatial_scale=sigma_mm * unit, intensity_scale=1 * units.micromolar
    )
    return np.asarray(blob.pint.to("micromolar").pint.dequantify().values, float)


def _fast_gamma(s: np.ndarray) -> np.ndarray:
    """A faster response, peaking at 3 s, without an undershoot: the scalp's."""
    return gamma.pdf(s, 4)


def _course(t: np.ndarray, onsets: np.ndarray, block_s: float, kernel) -> np.ndarray:
    """The response to every block, on the time axis t: the blocks convolved with the
    kernel, scaled so that one block alone peaks at 1."""
    dt = float(np.median(np.diff(t)))
    k = kernel(np.arange(0, 32, dt))
    box = np.zeros_like(t, dtype=float)
    for onset in onsets:
        box[(t >= onset) & (t < onset + block_s)] = 1.0
    single = np.convolve(np.ones(int(round(block_s / dt))), k).max()
    return np.convolve(box, k)[: len(t)] / single


def _distances(rec: Recording, amp: xr.DataArray) -> pd.Series:
    """Source-detector distance per channel, mm."""
    geo = rec.geo3d.drop_duplicates("label").pint.to("mm").pint.dequantify()
    d = [
        np.linalg.norm(geo.sel(label=str(s)).values - geo.sel(label=str(det)).values)
        for s, det in zip(amp.source.values, amp.detector.values)
    ]
    return pd.Series(d, index=[str(c) for c in amp.channel.values])


def _channel_means(
    delta_od: np.ndarray,
    amp: xr.DataArray,
    rec: Recording,
    blocks: pd.DataFrame,
    block_s: float,
    subject_age: int,
) -> pd.DataFrame:
    """The block mean (µM) of HbO and HbR each channel shows for an added ΔOD, converted
    as fNIRSPro converts (cedalion.nirs.od2conc, DPF for the age)."""
    from ..numerics import scholkmann_dpf

    od = xr.DataArray(
        delta_od,
        dims=("channel", "wavelength", "time"),
        coords={
            "channel": amp.channel,
            "wavelength": amp.wavelength,
            "time": amp.time,
            "source": amp.source,
            "detector": amp.detector,
        },
    ).pint.quantify("1")
    dpf = xr.DataArray(
        scholkmann_dpf(amp.wavelength.values, subject_age),
        dims="wavelength",
        coords={"wavelength": amp.wavelength},
    )
    conc = cedalion.nirs.od2conc(od, rec.geo3d.drop_duplicates("label"), dpf, spectrum="prahl")
    conc = conc.pint.to("micromolar").pint.dequantify()
    means = block_means(conc, blocks, TASK, block_s).mean("block")
    return (
        means.to_pandas()
        .reindex(columns=["HbO", "HbR"])
        .set_axis([str(c) for c in means.channel.values])
    )


def played_backwards(rec: Recording) -> Recording:
    """A copy of `rec` played backwards, without its annotations: the base for
    inject_activation. The noise keeps its size and rhythms, while the recording's own
    responses lose their shape and timing, so they cannot count as false alarms."""
    backwards = copy.deepcopy(rec)
    for name, series in list(backwards.timeseries.items()):
        backwards[name] = series.copy(data=series.values[..., ::-1].copy())
    backwards.stim = backwards.stim.iloc[:0]
    return backwards


def add_motion_artifacts(
    rec: Recording,
    n_spikes: int = 8,
    n_shifts: int = 3,
    spike_s: tuple[float, float] = (0.3, 1.5),
    scale: float = 1.0,
    channels: list[str] | None = None,
    margin_s: float = 20.0,
    seed: int = 0,
) -> tuple[Recording, pd.DataFrame]:
    """A copy of `rec` with known motion artifacts added to its light intensity, and
    their timing: (recording, timing). The base for scoring the motion correction and the
    quality checks, which the response tests (inject_activation) do not reach.

        dirty, timing = add_motion_artifacts(rec, n_spikes=8, n_shifts=3, seed=1)
        table, summary = artifact_removal(clean, dirty_od, fixed_od)

    cedalion's synthetic artifacts (cedalion.sim.synthetic_artifact): a spike is a Gaussian
    in time with a standard deviation drawn from `spike_s` seconds, a shift a step, both
    positive in intensity, at random times at least `margin_s` from the ends. Each is as
    large as `scale` times the channel's own typical fluctuation (the median over 120
    sample windows of the range of its signal, per wavelength), so strong and weak channels
    are hurt alike. `channels`: only these; every channel by default, as head movement
    reaches all of them. The recording's other data and its blocks are untouched.

    timing, one row per artifact: onset and duration in seconds, trial_type "spike" or
    "shift". Run the same steps on `rec` (the truth) and on the result, with and without
    the step under test, and score them with artifact_removal.
    """
    from .._cedalion.sim.synthetic_artifact import (
        add_artifacts,
        add_event_timing,
        gen_bl_shift,
        gen_spike,
    )

    rec = copy.deepcopy(rec)
    to_seconds(rec)
    amp = rec["amp"]
    t = amp.time.values
    if t[-1] - t[0] < 2 * margin_s + 1:
        raise ValueError(
            f"the recording ({t[-1] - t[0]:.0f} s) is too short for margins of "
            f"{margin_s:g} s; use a smaller margin_s"
        )
    rng = np.random.default_rng(seed)
    where = None if channels is None else [str(c) for c in channels]
    timing = None
    for kind, n in (("spike", n_spikes), ("shift", n_shifts)):
        if n:
            onsets = np.sort(rng.uniform(t[0] + margin_s, t[-1] - margin_s, n))
            lengths = rng.uniform(*spike_s, n) if kind == "spike" else np.zeros(n)
            timing = add_event_timing(
                [(float(o), float(d)) for o, d in zip(onsets, lengths)], kind, where, timing
            )
    if timing is None:
        return rec, pd.DataFrame(columns=["onset", "duration", "trial_type"])
    amp = amp.assign_coords(time=("time", t))  # cedalion's functions take seconds
    amp.time.attrs["units"] = "s"
    # channels are named as strings in the table; a selection by name, as the recording has them
    timing["channel"] = [
        None if where is None else [c for c in map(str, amp.channel.values) if c in where]
    ] * len(timing)
    rec["amp"] = add_artifacts(
        amp, timing, {"spike": gen_spike, "shift": gen_bl_shift}, mode="auto", scale=scale
    ).assign_attrs(rec["amp"].attrs)
    return rec, timing[["onset", "duration", "trial_type"]].sort_values("onset").reset_index(
        drop=True
    )


def artifact_removal(clean, dirty, fixed, stage: str = "od") -> tuple[pd.DataFrame, pd.Series]:
    """How much of the artifacts a step removed, against the signal without them:
    (table, summary).

        clean = fNIRSPro(rec).run(steps)                  # the recording as it was
        dirty = fNIRSPro(artifacts).run(steps)            # with the artifacts, step left out
        fixed = dirty.copy().tddr()                       # the step under test
        table, summary = artifact_removal(clean, dirty, fixed)

    Per channel the three pipelines have in common: the RMS difference of `stage` (over
    wavelengths and time) between dirty and clean, between fixed and clean, and "removed",
    1 - fixed's / dirty's: 1 when the step restored the clean signal, 0 when it changed
    nothing, negative when it made the channel worse. The summary gives the median and the
    share of channels that got worse, and the channels `clean` keeps but `fixed` dropped
    (the quality steps judging the artifacts, if `fixed` ran them).
    """

    def values(o):
        data = getattr(o, stage)
        return data.pint.dequantify() if hasattr(data, "pint") else data

    names = [set(map(str, values(o).channel.values)) for o in (clean, dirty, fixed)]
    common = [c for c in map(str, values(clean).channel.values) if all(c in n for n in names)]
    if not common:
        raise ValueError("no channel is kept by all three pipelines")
    base = values(clean).sel(channel=common)

    def rms(o):
        return np.sqrt(
            ((values(o).sel(channel=common) - base) ** 2).mean(
                [d for d in base.dims if d != "channel"]
            )
        ).to_series()

    table = pd.DataFrame({"dirty": rms(dirty), "fixed": rms(fixed)})
    table["removed"] = 1 - table["fixed"] / table["dirty"]
    table.index = table.index.map(str)
    table.index.name = "channel"
    dropped = sorted(names[0] - names[2])
    summary = pd.Series(
        {
            "removed (median)": table["removed"].median(),
            "worse": float((table["removed"] < 0).mean()),
            "dropped": len(dropped),
            "channels": len(table),
        }
    )
    summary.attrs["dropped"] = dropped
    return table, summary


def cortex_under(sens: xr.DataArray, channel: str) -> tuple:
    """The point of the cortex that `channel` sees most strongly, for inject_activation's
    `at`: inject_activation(rec, sens, blocks, at=cortex_under(sens, "SL12DL13"))."""
    brain = standard_head().brain.vertices.pint.dequantify().values
    seen = sens.sel(channel=channel).isel(wavelength=0).values[sens.is_brain.values]
    return tuple(brain[int(np.argmax(seen))])


@themed
def plot_curves(found: dict, true: pd.DataFrame, title: str = "", block_s: float = 15.0):
    """The curves of response_curves for several methods, against the injected signal;
    returns the figure.

        found = {name: response_curves(o, truth)[0] for name, o in methods.items()}
        fig = plot_curves(found, response_curves(o, truth)[1], "One injection")

    Left the channels that got the response, where a good method follows the black curve;
    right the channels that did not, where a good method stays at zero.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    panels = [
        ("active", "Active channels: should follow the black curve"),
        ("quiet", "Inactive channels: should stay at zero"),
    ]
    for ax, (kind, name) in zip(axes, panels):
        ax.axvspan(0, block_s, color=colour_of("grid"), zorder=0)
        ax.axhline(0, color=colour_of("axis"), linewidth=0.8)
        for (setting, curves), colour in zip(found.items(), colour_of("methods")):
            ax.plot(curves.index, curves[kind], color=colour, linewidth=2.2, label=setting)
        ax.plot(
            true.index,
            true[kind],
            color=colour_of("text"),
            linewidth=3.2,
            label="injected brain signal (the truth)",
        )
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_xlabel("seconds from block onset (grey: the block)")
        ax.grid(axis="y", color=colour_of("grid"))
        ax.set_axisbelow(True)
    axes[0].set_ylabel("HbO (µM)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=10,
        ncol=5,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.93),
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig
