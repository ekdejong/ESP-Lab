"""Teleconnection fidelity figures (3b, 4c, 5b and the batch script).

Both follow the skill figures (3a, 4a, 5a): ``(a) MAY init`` panel titles,
lead seasons numbered 1, 2, ... (``lead:season`` ticks), one forecast-system
colour everywhere (``esp_lab.plot_styles``) and one legend row below.

- ``plot_fidelity_summary``: one row per start month, one column per metric.
- ``plot_taylor_diagram``: one panel per start month; each point is numbered
  with its lead season; the correlation arc and radius fit the data.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib import transforms
import numpy as np
import xarray as xr

from esp_lab.plot_styles import system_style

# (variable, column header, no-skill/reference value or None)
SUMMARY_METRICS = (
    ("pattern_correlation", "Pattern correlation", 0.0),
    ("centered_rmse", "Centered RMSE", None),
    ("amplitude_ratio", "Amplitude ratio", 1.0),
    ("sign_agreement_fraction", "Sign agreement", 0.5),  # 0.5 = chance
)
SEASONS = {1: "DJF", 2: "JFM", 3: "FMA", 4: "MAM", 5: "AMJ", 6: "MJJ",
           7: "JJA", 8: "JAS", 9: "ASO", 10: "SON", 11: "OND", 12: "NDJ"}
MONTH_NAMES = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
STYLE = {
    "font_size": 12, "line_width": 1.6, "marker_size": 5.0, "column_width": 4.3,
    "row_height": 2.6, "top_inches": 0.95, "bottom_inches": 0.75, "legend_inches": 0.3,
}


def lead_season_label(init_month: int, lead: int, position: int) -> str:
    """``position:season`` for a seasonal lead ``L`` (centre month L-1 after the start month)."""
    centre = (int(init_month) + int(lead) - 2) % 12 + 1
    return f"{position}:{SEASONS[centre]}"


def plot_fidelity_summary(
    metrics_ds: xr.Dataset,
    *,
    variable: str,
    index_display: str,
    systems: Sequence[str],
    display_names: Mapping[str, str],
    init_months: Sequence[int],
    initialization_years: tuple[int, int] | None = None,
    title_suffix: str = "",
):
    """Draw the summary for one field and return the figure.

    ``metrics_ds`` holds the four metrics on ``(variable, system, init_month,
    L)``; ``display_names`` maps a system key to its legend label, which also
    selects its colour.
    """
    fontz = STYLE["font_size"]
    data = metrics_ds.sel(variable=variable)
    leads = [int(lead) for lead in data.L.values
             if np.isfinite(data["pattern_correlation"].sel(L=lead)).any()]
    systems = [s for s in systems if s in set(data.system.values.astype(str))]
    nrow, ncol = len(init_months), len(SUMMARY_METRICS)
    title = f"{index_display}–{variable} Teleconnection Fidelity{title_suffix}"
    if initialization_years:
        title += f"\nForecasts started {initialization_years[0]}–{initialization_years[1]}"
    top = STYLE["top_inches"] + 0.25 * title.count("\n")
    height = nrow * STYLE["row_height"] + top + STYLE["bottom_inches"] + STYLE["legend_inches"]
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * STYLE["column_width"], height),
                             squeeze=False, sharey="col")
    position = np.arange(1, len(leads) + 1)

    for row, init_month in enumerate(init_months):
        for col, (metric, header, reference) in enumerate(SUMMARY_METRICS):
            ax = axes[row, col]
            panel = chr(ord("a") + row * ncol + col)
            ax.set_title(f"({panel}) {MONTH_NAMES[int(init_month) - 1]} init", loc="left", fontsize=fontz)
            if row == 0:  # metric header above the panel title
                ax.text(0.5, 1.2, header, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=fontz * 1.05, fontweight="bold")
            if reference is not None:
                ax.axhline(reference, color="black", linewidth=1.0, zorder=1)
            for system in systems:
                label = display_names.get(system, system)
                style = system_style(label)
                values = data[metric].sel(system=system, init_month=int(init_month)).reindex(L=leads)
                if values.isnull().all():
                    continue
                ax.plot(position, values.values, color=style["color"], linestyle=style["linestyle"],
                        marker=style["marker"], linewidth=STYLE["line_width"],
                        markersize=STYLE["marker_size"], label=label, zorder=3)
            ax.set_xticks(position)
            ax.set_xticklabels([lead_season_label(init_month, lead, k)
                                for k, lead in zip(position, leads)], fontsize=fontz * 0.72)
            ax.set_xlim(0.5, len(leads) + 0.5)
            ax.tick_params(axis="y", labelsize=fontz * 0.85)
            ax.grid(True, color="0.85", linewidth=0.6)
            if row == nrow - 1:
                ax.set_xlabel("Lead season (3-month mean)", fontsize=fontz * 0.9)

    handles, labels = [], []
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False,
                   fontsize=fontz * 0.85, bbox_to_anchor=(0.5, 0.08 / height))
    fig.suptitle(title, fontsize=fontz * 1.15, fontweight="bold", y=1 - 0.12 / height)
    fig.subplots_adjust(left=0.06, right=0.99, wspace=0.28, hspace=0.45,
                        top=1 - top / height,
                        bottom=(STYLE["bottom_inches"] + STYLE["legend_inches"]) / height)
    return fig


def _taylor_extent(correlations: np.ndarray, ratios: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Angle (deg), radius and correlation ticks covering the data: a quarter
    circle unless some correlation is negative, then just past the lowest."""
    low = float(np.nanmin(correlations)) if np.isfinite(correlations).any() else 0.0
    if low >= 0:
        theta_max, ticks = 90.0, [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    else:
        floor = np.floor((low - 0.05) * 10) / 10          # one 0.1 step past the data
        theta_max = float(np.degrees(np.arccos(max(floor, -1.0))))
        ticks = [*np.round(np.arange(floor, 0.0, 0.2 if floor < -0.4 else 0.1), 1),
                 0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    top = float(np.nanmax(ratios)) if np.isfinite(ratios).any() else 1.0
    r_max = max(1.5, np.ceil((top + 0.1) * 4) / 4)       # 0.25 steps, at least 1.5
    return theta_max, r_max, np.array(sorted(set(ticks)))


def _repel_label_offsets(
    points: np.ndarray,
    *,
    start: float = 8.0,
    label_gap: float = 10.0,
    marker_gap: float = 7.5,
    iterations: int = 300,
) -> np.ndarray:
    """Offsets (in points) that keep lead-season labels apart.

    ``points`` are marker positions in points. Each label starts up-right of
    its marker and is pushed away from other labels (closer than
    ``label_gap``) and from every marker (closer than ``marker_gap``), while a
    weak spring keeps it near its own marker. Markers never move.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(points)
    if n == 0:
        return points.copy()
    labels = points + start / np.sqrt(2.0)
    rng = np.random.default_rng(0)  # deterministic tie-breaking for identical points
    for _ in range(iterations):
        force = np.zeros_like(labels)
        for i in range(n):
            delta = labels[i] - labels
            dist = np.hypot(delta[:, 0], delta[:, 1])
            close = (dist < label_gap) & (np.arange(n) != i)
            if close.any():
                d = np.where(dist[close, None] > 1e-6, delta[close], rng.normal(size=(close.sum(), 2)))
                norm = np.hypot(d[:, 0], d[:, 1])[:, None]
                force[i] += ((label_gap - dist[close])[:, None] * d / norm).sum(axis=0) * 0.5
            delta = labels[i] - points
            dist = np.hypot(delta[:, 0], delta[:, 1])
            close = dist < marker_gap
            if close.any():
                d = np.where(dist[close, None] > 1e-6, delta[close], np.array([[1.0, 1.0]]))
                norm = np.hypot(d[:, 0], d[:, 1])[:, None]
                force[i] += ((marker_gap - dist[close])[:, None] * d / norm).sum(axis=0) * 0.5
            spring = labels[i] - points[i]
            length = np.hypot(*spring)
            if length > start:
                force[i] -= spring / length * (length - start) * 0.1
        labels += np.clip(force, -2.0, 2.0)
        if not np.abs(force).max() > 0.05:
            break
    return labels - points


def _draw_lead_labels(ax, fig, entries) -> None:
    """Number each Taylor point by lead season without overlapping labels.

    ``entries``: (theta, radius, text, colour) for every point in the panel.
    """
    if not entries:
        return
    scale = 72.0 / fig.dpi
    display = ax.transData.transform([(th, r) for th, r, _, _ in entries])
    offsets = _repel_label_offsets(display * scale)
    for (th, r, text, colour), (dx, dy) in zip(entries, offsets):
        far = np.hypot(dx, dy) > 11.5
        ax.annotate(
            text, xy=(th, r), xytext=(dx, dy), textcoords="offset points",
            ha="center", va="center", fontsize=STYLE["font_size"] * 0.62,
            fontweight="bold", color=colour, zorder=7, annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=colour, linewidth=0.5, alpha=0.7,
                            shrinkA=0, shrinkB=3) if far else None,
        )


def plot_taylor_diagram(
    metrics_ds: xr.Dataset,
    *,
    variable: str,
    index_display: str,
    systems: Sequence[str],
    display_names: Mapping[str, str],
    init_months: Sequence[int],
    initialization_years: tuple[int, int] | None = None,
    title_suffix: str = "",
    reference_label: str = "Observed",
):
    """Taylor diagram of the teleconnection pattern, one panel per start month.

    Angle: pattern correlation; radius: amplitude ratio (model/observed spatial
    standard deviation); the observed pattern is the star at (1, 1) and the
    dotted arcs are centered RMSE (normalized). Points are numbered by lead
    season (1 = the first 3-month season after the start).
    """
    fontz = STYLE["font_size"]
    data = metrics_ds.sel(variable=variable)
    leads = [int(lead) for lead in data.L.values
             if np.isfinite(data["pattern_correlation"].sel(L=lead)).any()]
    systems = [s for s in systems if s in set(data.system.values.astype(str))]
    selected = data.sel(system=systems, L=leads)
    theta_max, r_max, corr_ticks = _taylor_extent(
        selected["pattern_correlation"].values, selected["amplitude_ratio"].values)

    title = f"{index_display}–{variable} Teleconnection Fidelity (Taylor diagram){title_suffix}"
    if initialization_years:
        title += f"\nForecasts started {initialization_years[0]}–{initialization_years[1]}"
    ncol = len(init_months)
    panel_width = 5.6 if theta_max <= 90 else 6.3
    fig = plt.figure(figsize=(panel_width * ncol, 6.9))
    # Final layout first, so label offsets are computed on the final axes.
    fig.subplots_adjust(left=0.04, right=0.98, top=0.8, bottom=0.19, wspace=0.12)
    thetas = np.radians(np.linspace(0, theta_max, 200))

    for col, init_month in enumerate(init_months):
        ax = fig.add_subplot(1, ncol, col + 1, projection="polar")
        ax.set_thetamin(0)
        ax.set_thetamax(theta_max)
        ax.set_ylim(0, r_max)
        ax.grid(True, color="0.88", linewidth=0.6)
        ax.set_xticks(np.arccos(corr_ticks))
        ax.set_xticklabels([f"{c:g}" for c in corr_ticks], fontsize=fontz * 0.8, color="0.3")
        r_ticks = np.arange(0.5, r_max + 1e-9, 0.5)
        ax.set_yticks(r_ticks)
        ax.set_yticklabels([f"{t:g}" for t in r_ticks], fontsize=fontz * 0.8, color="0.3")

        # Centered RMSE (normalized) around the observed point, labelled lightly.
        radius, angle = np.meshgrid(np.linspace(0, r_max, 160), thetas)
        crmse = np.sqrt(radius ** 2 + 1 - 2 * radius * np.cos(angle))
        contours = ax.contour(angle, radius, crmse, levels=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
                              colors="0.6", linestyles=":", linewidths=0.8)
        ax.clabel(contours, inline=True, fontsize=fontz * 0.65, fmt="%g", colors="0.5")
        ax.plot(thetas, np.ones_like(thetas), color="0.4", linestyle="--", linewidth=0.9)
        ax.plot(0, 1.0, marker="*", markersize=15, color="gold", markeredgecolor="black",
                markeredgewidth=0.9, linestyle="none", zorder=6, clip_on=False, label=reference_label)

        lead_labels = []
        for system in systems:
            label = display_names.get(system, system)
            style = system_style(label)
            sub = data.sel(system=system, init_month=int(init_month)).reindex(L=leads)
            corr, ratio = sub["pattern_correlation"].values, sub["amplitude_ratio"].values
            valid = np.isfinite(corr) & np.isfinite(ratio)
            if not valid.any():
                continue
            theta = np.arccos(np.clip(corr[valid], -1, 1))
            ax.plot(theta, ratio[valid], color=style["color"], linestyle=style["linestyle"],
                    linewidth=1.0, alpha=0.45, zorder=4)
            ax.plot(theta, ratio[valid], color=style["color"], marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=0.7, linestyle="none", zorder=5,
                    label=label)
            lead_labels += [
                (th, r, str(number), style["color"])
                for number, th, r in zip(np.flatnonzero(valid) + 1, theta, ratio[valid])
            ]
        _draw_lead_labels(ax, fig, lead_labels)

        ax.set_title(f"({chr(ord('a') + col)}) {MONTH_NAMES[int(init_month) - 1]} init",
                     loc="left", fontsize=fontz, pad=26)
        # Axis names: radial along the bottom edge, correlation along the arc.
        below = transforms.offset_copy(ax.transData, fig=fig, y=-26, units="points")
        ax.text(0, r_max / 2, "Amplitude ratio (normalized std. dev.)", transform=below,
                ha="center", va="top", fontsize=fontz * 0.85, color="0.2")
        mid = np.radians(theta_max / 2)
        ax.text(mid, r_max * 1.25, "Pattern correlation", ha="center", va="center",
                rotation=np.degrees(mid) - 90, rotation_mode="anchor",
                fontsize=fontz * 0.85, color="0.2")

    handles, labels = [], []
    for ax in fig.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=fontz * 0.85, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.045, "Numbers: lead season (1 = first 3-month season after the start)",
             ha="center", fontsize=fontz * 0.75, color="0.35")
    fig.suptitle(title, fontsize=fontz * 1.15, fontweight="bold")
    return fig


__all__ = ["SUMMARY_METRICS", "lead_season_label", "plot_fidelity_summary", "plot_taylor_diagram"]
