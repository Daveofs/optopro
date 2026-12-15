"""The amp view: the chosen channel of the edited branch alone, its intensity, the windows each
quality check (snr, cv, cardiac, sci, psp) fails on the intensities the branch gives it (amp
after the steps before the check), as optopro judges them (failing, judged), and the IMU motion
of its optodes. The checks' settings are changed in the sidebar's steps.
"""

import json

import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

import pipelines
from optopro.constants import SCHEMES
from optopro.fnirs.processing import (
    cardiac_power,
    failing,
    flat_channels,
    imu_motion,
    judged,
    windowed,
)

CHECKS = ("snr", "cv", "cardiac", "sci", "psp")
LIVE = {
    "threshold",
    "max_fraction",
    "flat",
}  # judged at once; the other settings change the measure
COLOUR = SCHEMES["light"]
FAILING = "rgba({},{},{},0.4)".format(
    *(int(COLOUR["dropped"][i : i + 2], 16) for i in (1, 3, 5))
)  # a failing window: the dropped red, light
LIGHT_PX, CHECK_PX, MOTION_PX, GAP_PX = 300, 16, 110, 12  # the figure's rows and gaps (px)
CARDIAC_WINDOW_S = (
    10  # cardiac shown per window, where the heartbeat fades; the step judges the whole
)


def before(recipe: list, check: str) -> tuple:
    """The branch's steps before `check`: what gives the check its intensities. A check the
    branch does not run: where it would be added (pipelines.placed)."""
    names = [pipelines.named(*e) for e in recipe]
    if check not in names:
        names = list(pipelines.placed(dict.fromkeys(names), check, {}))
    return tuple(recipe[: names.index(check)])


def settings_of(branch: dict, check: str) -> dict:
    """A check's settings in the branch: its own, else optopro's defaults, as saved (JSON)."""
    base = {p.name: pipelines.plain(p.default) for p in pipelines.parameters(check)}
    return json.loads(json.dumps({**base, **branch.get(check, {})}))


@st.cache_data(max_entries=64, show_spinner=False)
def measured(path: str, age: int, steps: tuple, check: str, shape: dict):
    """The check's measure (optopro's windowed) on the intensities after `steps`, for the
    settings that change it (`shape`: the window, the wavelength pairs, the heartbeat band)."""
    amp = pipelines.upto(path, age, steps)[0].amp
    return windowed(amp, check, pipelines.with_units(check, shape))


def verdict(path: str, age: int, steps: tuple, check: str, chosen: dict) -> tuple:
    """How the check judges each channel with the `chosen` settings: its values, where they fail,
    and a table, a row per channel, whether it is dropped (for a windowed check: how many windows
    fail, of how many, and when their share passes max_fraction; cv: flat too), as the step."""
    values = measured(path, age, steps, check, {k: v for k, v in chosen.items() if k not in LIVE})
    bad = failing(values, check, chosen["threshold"])
    if check in ("cardiac", "snr"):  # over the whole recording
        lowest = "heartbeat share (lowest)" if check == "cardiac" else "SNR (lowest)"
        table = pd.DataFrame(
            {
                lowest: values.min("wavelength").values,
                "dropped": bad.any("wavelength").values,
            },
            index=pd.Index(values.channel.values.astype(str), name="channel"),
        )
        return values, bad, table
    table = judged(bad, float(chosen["window_length"]), chosen["max_fraction"])
    if check == "cv":
        amp = pipelines.upto(path, age, steps)[0].amp
        table["flat"] = flat_channels(amp, chosen["flat"]).values
        table["dropped"] |= table["flat"]
    return values, bad, table


def worst(values, check: str):
    """A windowed check's value per channel and window at the wavelength judged worst."""
    if "wavelength" not in values.dims:
        return values
    return values.min("wavelength") if check in ("snr", "cardiac") else values.max("wavelength")


@st.cache_data(max_entries=64, show_spinner=False)
def cardiac_windows(path: str, age: int, steps: tuple, band) -> object:
    """The heartbeat's share per CARDIAC_WINDOW_S window, on the intensities after `steps`."""
    amp = pipelines.upto(path, age, steps)[0].amp
    return cardiac_power(amp, tuple(band), CARDIAC_WINDOW_S)


def windows_of(path: str, age: int, steps: tuple, check: str, settings: dict) -> tuple:
    """A check's values per window, where they fail, and the window's length (s); cardiac per
    CARDIAC_WINDOW_S window against its threshold, for information."""
    if check == "cardiac":
        values = cardiac_windows(path, age, steps, settings["band"])
        return values, failing(values, check, settings["threshold"]), CARDIAC_WINDOW_S
    values, bad, _ = verdict(path, age, steps, check, settings)
    if check == "snr":  # one value over the recording: one window, all of it
        time = pipelines.upto(path, age, steps)[0].amp.time.values
        first = {"time": [time[0]]}
        return values.expand_dims(first, -1), bad.expand_dims(first, -1), float(time[-1] - time[0])
    return values, bad, float(settings["window_length"])


@st.cache_data(max_entries=8, show_spinner=False)
def moved(path: str, age: int):
    """Each optode's IMU motion on the recording's time axis (optopro's imu_motion); None for a
    recording without IMUs."""
    o = pipelines.load(path, age)
    return imu_motion(o.rec, o.amp) if "GYRO_X" in o.rec.aux_ts else None


def motion_of(path: str, age: int, o, channels: list) -> tuple | None:
    """(time, motion, optodes): the IMU motion of the channels' own source and detector optodes,
    their mean, as robust z-scores (a few units: movement); None for a recording without IMUs,
    or channels without one."""
    motion = moved(path, age)
    if motion is None:
        return None
    present = [c for c in channels if c in o.amp.channel.values]
    ends = [
        str(o.amp[e].sel(channel=c).item())[1:] for c in present for e in ("source", "detector")
    ]
    own = [e for e in dict.fromkeys(ends) if e in motion.optode.values]  # a short channel: one
    if not own:
        return None
    return motion.time.values, motion.sel(optode=own).mean("optode").values, own


def over_blocks(motion: tuple, onsets, reltime) -> tuple:
    """The motion averaged over blocks, each from its onset: on the block average's time axis
    (`reltime`, s from onset), so motion that comes with the task shows."""
    time, y, own = motion
    return reltime, np.mean([np.interp(t + reltime, time, y) for t in onsets], 0), own


def stage_curves(compared: dict, stage: str, level, pick) -> tuple[dict, str]:
    """{label: (time, values)}: `stage` at `level` (a wavelength; HbO or HbR at conc) of the
    choice in each of `compared` ({label: pipeline}) that has it, and their unit. `pick(data)`:
    the choice's data, a channel's or a region's mean (one channel)."""
    curves, unit = {}, ""
    for label, o in compared.items():
        try:
            data = pick(getattr(o, stage))
        except (ValueError, KeyError):  # no such stage (light at or below zero), or dropped
            continue
        unit = unit or (f"{data.pint.units:~P}" if data.pint.units else "")
        trace = data.sel({"chromo" if stage == "conc" else "wavelength": level}).isel(channel=0)
        trace = trace.pint.dequantify()
        curves[label] = (trace.time.values, trace.values)
    return curves, unit


def figure(
    curves: dict, y_title: str, key: str, motion=None, spans=(), checks=(), x_title=None, cut=()
):
    """The views' figure, rows on one time axis: `curves` ({label: (x, y)}, the first grey: the
    recording as measured; the others in the methods' colours); `checks`, a thin row each
    ({label, and for a check with windows: x, z, values, check, when}); `motion` (motion_of),
    the mean of the choice's optodes, a grey line; `spans` ((start, end)) shaded grey across; `cut`
    ((start, end), cropped), darker, named "cropped"."""
    rows_px = [LIGHT_PX, *[CHECK_PX * len(checks)] * bool(checks), *[MOTION_PX] * bool(motion)]
    plot_px = sum(rows_px) + GAP_PX * (len(rows_px) - 1)
    fig = make_subplots(
        rows=len(rows_px),
        cols=1,
        shared_xaxes=True,
        row_heights=rows_px,
        vertical_spacing=GAP_PX / plot_px if len(rows_px) > 1 else 0,
    )
    for k, (label, (x, y)) in enumerate(curves.items()):
        colour = COLOUR["before"] if k == 0 else COLOUR["methods"][(k - 1) % len(COLOUR["methods"])]
        fig.add_scatter(x=x, y=y, line=dict(width=1, color=colour), name=label, row=1, col=1)
    fig.update_yaxes(title_text=y_title, row=1, col=1)
    for i, row in enumerate(checks):  # numeric rows: heatmaps sharing a category axis draw blank
        if row.get("x") is None:
            continue
        fig.add_heatmap(
            x=row["x"],
            y=[i],
            z=[row["z"]],
            customdata=[row["values"]],
            zmin=0,
            zmax=1,
            colorscale=[[0, "#f7f7f7"], [1, FAILING]],
            showscale=False,
            hovertemplate=f"{row['check']}: %{{customdata:.3g}}, window from %{{x:.0f}} s"
            "<extra></extra>",
            row=2,
            col=1,
        )
        if pd.notna(row.get("when", np.nan)):
            fig.add_scatter(
                x=[row["when"]],
                y=[i],
                mode="markers",
                marker=dict(
                    symbol="line-ns-open", size=14, line=dict(width=2, color=COLOUR["text"])
                ),
                hovertemplate=f"{row['check']} drops it at %{{x:.0f}} s<extra></extra>",
                showlegend=False,
                row=2,
                col=1,
            )
    if checks:
        fig.update_yaxes(
            range=[len(checks) - 0.5, -0.5],
            tickvals=list(range(len(checks))),
            ticktext=[row["label"] for row in checks],
            showgrid=False,
            row=2,
            col=1,
        )
    if motion:
        x, y, own = motion
        last = len(rows_px)
        fig.add_scatter(
            x=x,
            y=y,
            line=dict(width=1, color=COLOUR["text"]),
            name=f"motion, mean of optodes {', '.join(own)}",
            hovertemplate="motion: %{y:.1f} at %{x:.0f} s<extra></extra>",
            row=last,
            col=1,
        )
        fig.update_yaxes(title_text="motion (z)", row=last, col=1)
    # the spans across every row, set at once: add_vrect rescans the shapes on every call (seconds)
    axes = ["" if r == 1 else str(r) for r in range(1, len(rows_px) + 1)]
    fig.update_layout(
        shapes=[
            *fig.layout.shapes,
            *(
                dict(
                    type="rect",
                    xref=f"x{a}",
                    yref=f"y{a} domain",
                    x0=start,
                    x1=end,
                    y0=0,
                    y1=1,
                    fillcolor=COLOUR["block"],
                    opacity=0.12,
                    line_width=0,
                    layer="above",
                )
                for start, end in spans
                for a in axes
            ),
            *(
                dict(
                    type="rect",
                    xref=f"x{a}",
                    yref=f"y{a} domain",
                    x0=start,
                    x1=end,
                    y0=0,
                    y1=1,
                    fillcolor=COLOUR["before"],
                    opacity=0.35,
                    line_width=0,
                    layer="above",
                    label=dict(text="cropped", textposition="top center") if a == "" else {},
                )
                for start, end in cut
                for a in axes
            ),
        ]
    )
    fig.update_layout(
        height=plot_px + 30 + 45,  # the margins: the legend above, the time axis below
        margin=dict(l=0, r=0, t=30, b=45),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
        plot_bgcolor="white",
    )
    fig.update_xaxes(title_text=x_title or "time (s)", row=len(rows_px), col=1)
    st.plotly_chart(fig, key=key)


def cropped(compared: dict) -> list[tuple]:
    """Where a pipeline of `compared` ({label: pipeline}, the recording as measured first) keeps
    less of the recording than the first, e.g. after crop: (start, end) in s."""
    first, *rest = compared.values()
    whole = first.amp.time.values
    spans = set()
    for o in rest:
        kept = o.amp.time.values
        if kept[0] > whole[0]:
            spans.add((float(whole[0]), float(kept[0])))
        if kept[-1] < whole[-1]:
            spans.add((float(kept[-1]), float(whole[-1])))
    return sorted(spans)


def task_spans(stim, tasks: list) -> list[tuple]:
    """The task blocks as (start, end) in seconds."""
    blocks = stim[stim.trial_type.isin(tasks)]
    return list(zip(blocks.onset, blocks.onset + blocks.duration))


def channel_figure(path, age, recipe, branch, choice, tasks, name, wavelength, compared: dict):
    """The chosen channel alone: its intensity at `wavelength` in each of `compared` ({label:
    pipeline}, the recording as measured first, grey), and below it on the same time axis a row
    per check, red where it fails a window and | where it drops the channel, each check on the
    intensities branch `name` gives it, with its settings; cardiac per window, for information
    (the step judges the whole recording). Then the motion."""
    o = pipelines.upto(path, age, before(recipe, CHECKS[0]))[0]  # what the checks start from
    if choice not in o.amp.channel.values:
        st.caption(f"{choice} is not among the intensities the checks start from.")
        return
    curves, unit = stage_curves(compared, "amp", wavelength, lambda d: d.sel(channel=[choice]))
    grey = f"<span style='color:{COLOUR['before']}'>{{}}</span>"
    checks = []
    for check in [c for c in branch if c in CHECKS]:  # the branch's checks, in its order
        settings = settings_of(branch, check)
        steps = before(recipe, check)
        label = check + (" · info" if check == "cardiac" else "")
        if pipelines.upto(path, age, steps)[1]:  # a step before it stopped the branch
            checks.append(
                dict(label=grey.format(f"{label} · not reached: the branch stops before"))
            )
            continue
        table = verdict(path, age, steps, check, settings)[2]
        if choice not in table.index:
            checks.append(dict(label=grey.format(f"{label} · dropped before")))
            continue
        values, bad, seconds = windows_of(path, age, steps, check, settings)
        row = bad.sel(channel=choice)
        row = row.any("wavelength") if "wavelength" in row.dims else row
        if table.loc[choice, "dropped"]:
            label = f"<span style='color:{COLOUR['dropped']}'>{label} ✕</span>"
        checks.append(
            dict(
                label=label,
                x=row.time.values + seconds / 2,
                z=row.values.astype(float),
                values=worst(values, check).sel(channel=choice).values,
                check=check,
                when=table.loc[choice].get("dropped at (s)", np.nan),
            )
        )
    if not checks:
        checks.append(dict(label=grey.format(f"no quality check in branch {name}")))
    st.markdown(f"**{choice} · {wavelength:g} nm · the checks of branch {name}**")
    st.caption(
        f"{choice} alone: its intensity at {wavelength:g} nm, as measured (grey) and in each branch"
        f" compared; red, the windows each check fails on what branch {name} gives"
        f" it (✕: it drops the channel, | where); cardiac per {CARDIAC_WINDOW_S} s for information"
        " (the step judges the whole recording); below, the motion of its own optodes' IMUs, their mean."
    )
    figure(
        curves,
        f"{wavelength:g} nm" + (f" ({unit})" if unit else ""),
        f"q:channel:{name}",
        motion_of(path, age, o, [choice]),
        task_spans(o.rec.stim, tasks),
        checks,
        cut=cropped(compared),
    )
