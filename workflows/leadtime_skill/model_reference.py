"""Score one hindcast system against another system's ensemble as the reference.

The lead-time notebooks score every system against observations. When two
systems start from the same states (e.g. an emulator such as SamudrACE run from
the E3SM hindcast initial conditions), it is also useful to treat one of them as
"truth": the scores then measure how faithfully the test system reproduces the
reference system's predicted anomalies, by location and lead.

Inputs are prepared anomalies, dims ``(Y, L, M, ...)``, with each source's own
lead-dependent drift removed (as the 1a/1b notebooks prepare them). Statistics
follow :func:`esp_lab.stats.compute_skill_seasonal`: anomalies are linearly
detrended over start years (per lead and member), and ensemble means are
compared with Pearson correlation (effective-sample-size p-values) and RMSE over
start years. With a model as the reference:

* ACC (``corr``) and RMSE use the reference *ensemble mean*.
* ``nrmse`` divides the RMSE by the interannual standard deviation of one
  reference member (``sigma_member``, e.g. ``"EN00"``), a single realization
  comparable to observations; ``nrmse_em`` divides by the (smaller) ensemble-mean
  standard deviation instead.
* ``sig_ratio_em`` is the test/reference ratio of ensemble-mean standard
  deviations (< 1: weaker predictable signal than the reference).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
import xskillscore as xs

from esp_lab.leadtime_plot_utils import seasonal_label
from esp_lab.stats import detrend_linear

# (name, lat_min, lat_max, lon_min, lon_max), lon in 0-360.
REGIONS = (
    ("Global", -90, 90, 0, 360),
    ("Tropics (20S-20N)", -20, 20, 0, 360),
    ("NH extratropics (20-90N)", 20, 90, 0, 360),
    ("SH extratropics (90-20S)", -90, -20, 0, 360),
    ("Nino3.4", -5, 5, 190, 240),
    ("North Atlantic (0-60N, 280-360E)", 0, 60, 280, 360),
    ("North Pacific (20-60N, 120-240E)", 20, 60, 120, 240),
)
MONTH_NAMES = ("", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def _start_years(values) -> list[int]:
    """Start years from prepared-cache labels ('YYYYMMDDHH'), years, or dates."""
    return [int(v.year) if hasattr(v, "year") else int(str(v)[:4]) for v in values]


def score_against_reference(
    test: xr.DataArray,
    reference: xr.DataArray,
    *,
    detrend: bool = True,
    sigma_member: str | None = "EN00",
    member_dim: str = "M",
    year_dim: str = "Y",
) -> xr.Dataset:
    """ACC, RMSE and nRMSE of the test ensemble mean against the reference ensemble mean.

    ``test`` and ``reference`` are anomalies with dims (Y, [L,] M, ...) on the
    same grid, paired by start year and lead. Start labels may be strings
    ('1980050100'), integers or dates; both are matched on the start year.
    """
    test = test.assign_coords({year_dim: _start_years(test[year_dim].values)})
    reference = reference.assign_coords({year_dim: _start_years(reference[year_dim].values)})
    test, reference = xr.align(test, reference, join="inner", exclude=[member_dim])
    if test.sizes[year_dim] < 3:
        raise ValueError("Fewer than three common start years")
    if detrend:
        test = detrend_linear(test.chunk({year_dim: -1}), year_dim).load()
        reference = detrend_linear(reference.chunk({year_dim: -1}), year_dim).load()
    t_em = test.mean(member_dim)
    r_em = reference.mean(member_dim)
    pair = t_em.notnull() & r_em.notnull()
    t_em, r_em = t_em.where(pair), r_em.where(pair)

    rmse = xs.rmse(t_em, r_em, dim=year_dim, skipna=True)
    sig_ref_em = r_em.std(year_dim)
    sig_test_em = t_em.std(year_dim)
    valid = pair.sum(year_dim).astype("int16")
    out = {
        "corr": xs.pearson_r(t_em, r_em, dim=year_dim, skipna=True),
        "pval": xs.pearson_r_eff_p_value(t_em, r_em, dim=year_dim, skipna=True),
        "rmse_abs": rmse,
        "sig_ref_em": sig_ref_em,
        "sig_test_em": sig_test_em,
        "sig_ratio_em": sig_test_em / sig_ref_em,
        "sig_ref_member_mean": reference.where(pair).std(year_dim).mean(member_dim),
        "sig_test_member_mean": test.where(pair).std(year_dim).mean(member_dim),
        "valid_sample_count": valid,
        "nrmse_em": rmse / sig_ref_em,
    }
    other = [d for d in valid.dims if d != "L"]
    out["sample_count"] = valid.max(other) if other else valid
    if sigma_member is not None:
        out["sig_ref_member"] = reference.sel({member_dim: sigma_member}).where(pair).std(year_dim)
        out["nrmse"] = rmse / out["sig_ref_member"]
    else:
        out["nrmse"] = out["nrmse_em"]
    ds = xr.Dataset(out)
    years = test[year_dim].values
    ds.attrs = {
        "detrend": int(detrend),
        "nrmse_denominator": f"reference member {sigma_member}" if sigma_member else "reference ensemble mean",
        "statistics": "test vs reference ensemble means; Pearson r and RMSE over start years",
        "start_years": f"{int(years.min())}-{int(years.max())}",
        "start_year_count": int(years.size),
    }
    return ds


def grid_label(da: xr.DataArray) -> str:
    """'5x5deg'-style label of a regular lat/lon grid."""
    return f"{abs(float(da.lat[1] - da.lat[0])):g}x{abs(float(da.lon[1] - da.lon[0])):g}deg"


def probabilistic_scores_against_members(
    forecast: xr.DataArray,
    reference: xr.DataArray,
    *,
    detrend: bool = True,
    min_years: int = 10,
    leave_one_out: bool = False,
) -> xr.Dataset:
    """Per-year probabilistic scores of an ensemble with each reference member as the truth.

    A probabilistic score needs a single verifying realization, so the
    ``forecast`` ensemble (Y, L, M, lat, lon) is scored against every member of
    ``reference`` in turn with :func:`esp_lab.probabilistic_skill.compute_probabilistic_scores`
    (leave-one-year-out terciles, fair RPS/CRPS). The truths are stacked along
    ``esp_lab.probabilistic_skill.SUBSET_DIM``, so ``pooled_scores`` and
    ``score_maps`` pool the cases over truths (and average ROC areas).

    ``leave_one_out=True`` is the reference system's perfect-model skill: each
    reference member is predicted by the other reference members (``forecast``
    is ignored). Start labels are matched on the start year.
    """
    from esp_lab import probabilistic_skill as ps

    reference = reference.assign_coords(Y=_start_years(reference["Y"].values))
    if not leave_one_out:
        forecast = forecast.assign_coords(Y=_start_years(forecast["Y"].values))
        forecast, reference = xr.align(forecast, reference, join="inner", exclude=["M"])
    years = np.asarray(reference["Y"].values, dtype=int)
    per_truth = []
    for member in reference["M"].values:
        truth = reference.sel(M=member, drop=True)
        ens = reference.drop_sel(M=member) if leave_one_out else forecast
        ens = ens.transpose(*ps.FORECAST_DIMS)
        truth = truth.transpose(*ps.OBSERVATION_DIMS)
        if detrend:
            fa, oa = ps.detrend_ensemble(ens, truth, x=years)
        else:
            common = ens.mean("M", skipna=True).notnull() & truth.notnull()
            fa, oa = ens.where(common), truth.where(common)
        per_truth.append(ps.compute_probabilistic_scores(fa, oa, min_years=min_years))
    scores = xr.concat(per_truth, dim=ps.SUBSET_DIM, data_vars="all", coords="minimal", compat="override")
    scores = scores.assign_coords({ps.SUBSET_DIM: [str(m) for m in reference["M"].values]})
    scores.attrs.update(
        verification="each reference member in turn" + (" (leave-one-out perfect model)" if leave_one_out else ""),
        detrend=int(detrend), min_years=int(min_years),
    )
    return scores


def teleconnection_fidelity_against_reference(
    metrics_ds: xr.Dataset,
    test: str,
    reference: str,
    *,
    analysis: dict | None = None,
    observed_name: str = "observed",
) -> xr.Dataset:
    """Teleconnection pattern fidelity with a model's correlation map as the reference.

    ``metrics_ds`` is a 3b/4c/5b teleconnection dataset (``model_correlation``,
    ``model_pvalue``, ``observed_correlation`` ... on (variable, system,
    init_month, L, lat, lon)). The test system's map and the observed map are
    each scored against the ``reference`` system's map with
    ``sst_teleconnections.weighted_spatial_metrics``; the result has systems
    ``test`` and ``observed_name`` and can be passed to the summary and Taylor
    figures. ``analysis`` holds the notebook's ``CONFIG["analysis"]`` options.
    """
    from workflows.diagnostics.sst_teleconnections import weighted_spatial_metrics

    analysis = dict(analysis or {})
    options = dict(
        latitude_bounds=tuple(analysis.get("latitude_bounds", (-80.0, 80.0))),
        area_weighted=analysis.get("area_weighted", True),
        sign_agreement_threshold=analysis.get("sign_agreement_threshold", 0.0),
        alpha=analysis.get("alpha", 0.10),
    )
    ref = metrics_ds.sel(system=reference)
    candidates = {
        test: (metrics_ds["model_correlation"].sel(system=test), metrics_ds["model_pvalue"].sel(system=test)),
        observed_name: (ref["observed_correlation"], ref["observed_pvalue"]),
    }
    parts = []
    for name, (corr, pval) in candidates.items():
        metrics = weighted_spatial_metrics(corr, ref["model_correlation"], pval, ref["model_pvalue"], **options)
        parts.append(metrics.expand_dims(system=[name]))
    out = xr.concat(parts, dim="system")
    out.attrs.update(reference_system=reference, statistics="pattern fidelity against the reference system's map")
    return out


def shock_indices_against_reference(test: xr.Dataset, reference: xr.Dataset) -> xr.Dataset:
    """Initial-shock monthly indices with a reference model in place of the observations.

    ``test`` and ``reference`` are per-case outputs of
    :func:`esp_lab.diagnostics.initial_shock.compute_initial_shock_index` (6a
    caches: global-mean ``monthly_model_index`` and ``monthly_first_member_index``
    on (Y, lead_month)). The reference's ensemble-mean index takes the place of
    the observed index, and the standardizing sigma for each calendar month is
    the interannual sigma of the reference's *first member* (a single
    realization, e.g. E3SM EN00) at the leads verifying that month. The result
    can be passed to ``initial_shock_error.compute_initial_shock_error_index``.
    """
    test, reference = xr.align(test, reference, join="inner", exclude=["month_phase", "block", "season", "lead_year"])
    member = reference["monthly_first_member_index"]
    lead_sigma = member.std("Y", ddof=1)
    month_sigma = lead_sigma.groupby(reference["calendar_month"]).mean().rename(calendar_month="month_phase")
    month_sigma = month_sigma.reindex(month_phase=np.arange(1, 13))
    sigma = month_sigma.sel(month_phase=reference["calendar_month"]).drop_vars("month_phase")
    out = xr.Dataset(
        {
            "monthly_model_index": test["monthly_model_index"],
            "monthly_first_member_index": test["monthly_first_member_index"],
            "monthly_observation_index": reference["monthly_model_index"],
            "monthly_observation_climatology_std": month_sigma,
            "monthly_standardized_error": (test["monthly_model_index"] - reference["monthly_model_index"]) / sigma,
            "monthly_first_member_standardized_error":
                (test["monthly_first_member_index"] - reference["monthly_model_index"]) / sigma,
        },
        coords={name: test[name] for name in ("calendar_month",) if name in test.coords},
    )
    out.attrs.update(reference="model ensemble-mean index",
                     sigma="interannual sigma of the reference's first member, per calendar month")
    return out


def plot_shock_drift_against_reference(
    curves_by_month,
    *,
    figure_path,
    title,
    caption,
    save_figure=None,
    month_names=None,
    ylabel="standardized difference",
):
    """Mean (and 10-90% range over starts) of standardized index differences by lead month.

    ``curves_by_month`` maps init month -> {label: DataArray (Y, lead_month)}.
    """
    import matplotlib.pyplot as plt

    from esp_lab.plot_styles import system_style

    months = list(curves_by_month)
    fig, axes = plt.subplots(1, len(months), figsize=(6.5 * len(months), 4.4), squeeze=False, sharey=True)
    for ax, month in zip(axes[0], months):
        for label, values in curves_by_month[month].items():
            style = system_style(label)
            x = values["lead_month"].values
            ax.fill_between(x, values.quantile(0.1, "Y"), values.quantile(0.9, "Y"), color=style["color"], alpha=0.12)
            ax.plot(x, values.mean("Y"), color=style["color"], linestyle=style["linestyle"],
                    marker=style["marker"], ms=3.5, lw=1.6, label=label)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title((month_names or {}).get(month, MONTH_NAMES[int(month)]) + " initialization", fontweight="bold")
        ax.set_xlabel("lead month")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    if save_figure is not None:
        save_figure(fig, figure_path, mode="", metric="shock_drift_model_reference", title=title,
                    caption=caption, dpi=200)
    else:
        fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    return fig


def skill_cache_path(diag_root, test_tag, reference_tag, realm, field, init_month, *, years, climatology,
                     detrend=True, grid_token="") -> Path:
    """Fixed-name cache next to the test source's obs-referenced skill."""
    y0, y1 = (int(y) for y in years)
    name = (f"{test_tag}_vs_{reference_tag}_init{int(init_month):02d}_{field}_skill_y{y0}-{y1}_ny{y1 - y0 + 1}"
            f"_clim_{climatology[0]}_{climatology[1]}{'_' + grid_token if grid_token else ''}"
            f"{'_detrend' if detrend else ''}.nc")
    return Path(diag_root) / test_tag / "leadtime_acc" / "skill_vs_model" / realm / field / name


def find_prepared_anomaly(diag_root, tag, realm, field, init_month, years, *, nlat=None) -> Path | None:
    """The 1a prepared (skill) anomaly cache of one source, optionally on a grid with ``nlat`` latitudes."""
    folder = Path(diag_root) / tag / "leadtime_acc" / "prepared_skill" / realm / field
    y0, y1 = (int(y) for y in years)
    matches = sorted(folder.glob(f"{tag}_init{int(init_month):02d}_{field}_seasonal_anomaly_y{y0}-{y1}_*_skill_*.nc"))
    if nlat is not None:
        keep = []
        for path in matches:
            with xr.open_dataset(path) as ds:
                if ds.sizes.get("lat") == nlat:
                    keep.append(path)
        matches = keep
    return matches[-1] if matches else None


def open_anomaly(path) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        da = ds["anomaly"].load()
        da.attrs.update(ds.attrs)
    return da


def area_weights(da: xr.DataArray) -> xr.DataArray:
    return np.cos(np.deg2rad(da["lat"])).clip(min=0.0)


def region_mask(da: xr.DataArray, lat0, lat1, lon0, lon1) -> xr.DataArray:
    lon = da["lon"] % 360
    lat_ok = (da["lat"] >= lat0) & (da["lat"] <= lat1)
    lon_ok = (lon >= lon0) & (lon <= lon1) if lon0 < lon1 else (lon >= lon0) | (lon <= lon1)
    return lat_ok & lon_ok


def regional_mean(da: xr.DataArray, region) -> xr.DataArray:
    """Area-weighted mean of a (.., lat, lon) map over one region, skipping missing cells."""
    _, lat0, lat1, lon0, lon1 = region
    masked = da.where(region_mask(da, lat0, lat1, lon0, lon1))
    return masked.weighted(area_weights(masked)).mean(("lat", "lon"))


def regional_index_skill(test, reference, region, **kwargs) -> xr.Dataset:
    """Skill of the region-mean anomaly (an index), not the region mean of point skill."""
    return score_against_reference(regional_mean(test, region), regional_mean(reference, region), **kwargs)


def lead_season_labels(init_month: int, n_leads: int = 8) -> list[str]:
    """Panel labels as in the 1a figures, e.g. '1: JJA' for the first May season."""
    return [f"{3 * k + 1}: {seasonal_label(init_month, 3 * k + 1)}" for k in range(n_leads)]


def plot_map_grid(
    scores_by_month,
    variable,
    *,
    figure_path,
    title,
    caption,
    colorbar_label,
    color_interval,
    color_min,
    color_max,
    cmap="blue2red_acc",
    cutoff=0.5,
    significance_level=None,
    marker_style=None,
    max_leads=7,
    font_size=14,
    metric="leadtime_acc_model_reference",
):
    """Maps of ``variable`` with init months as columns and seasonal leads as rows.

    ``scores_by_month`` maps init month -> :func:`score_against_reference`
    output with seasonal lead coordinate ``L`` (3, 6, ...). With
    ``significance_level``, cells with ``pval`` below it are dotted and the
    significant area percentage is printed, as in the obs-referenced figures;
    otherwise each panel shows its global area mean. The figure is saved and
    registered with ``mov_utils.save_figure``.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    from esp_lab.leadtime_plot_utils import (
        add_lead_badge,
        add_pointwise_significance_markers,
        style_global_map_axis,
    )
    from esp_lab.utils import mapplot_utils as maps
    from esp_lab.utils import mov_utils as mov

    months = list(scores_by_month)
    leads = [int(lead) for lead in scores_by_month[months[0]].L.values][:max_leads]
    nrows, ncols = len(leads), len(months)
    projection = ccrs.PlateCarree()
    map_style = {"lon_ticks": [-160, -80, 0, 80, 160], "lat_ticks": [-60, -30, 0, 30, 60],
                 "tick_length": 2.5, "tick_width": 0.5, "grid_linewidth": 0.35,
                 "grid_color": "0.35", "grid_alpha": 0.35}
    markers = {"latlim": 80, "marker_stride": 1, "marker_size": 1.2, "marker_color": "black"}
    markers.update(marker_style or {})

    fig = plt.figure(figsize=(5.2 * ncols, 2.9 * nrows + 1.6))
    mappable = None
    for col, month in enumerate(months):
        ds = scores_by_month[month]
        lon2d, lat2d = np.meshgrid(ds.lon, ds.lat)
        for row, lead in enumerate(leads):
            subplot = row * ncols + col + 1
            panel_title = f"{MONTH_NAMES[int(month)]} initialization" if row == 0 else ""
            ax, mappable = maps.map_pcolor_global_subplot(
                fig, ds[variable].sel(L=lead), ds.lon, ds.lat, color_interval, color_min, color_max,
                panel_title, nrows, ncols, subplot, projection, cmap=cmap, cutoff=cutoff, fontsize=font_size,
            )
            style_global_map_axis(ax, row=row, column=col, nrows=nrows, label_size=font_size * 0.75,
                                  style=map_style)
            display_lead = lead - 2
            add_lead_badge(ax, f"{display_lead}: {seasonal_label(int(month), display_lead)}",
                           font_size=font_size * 0.8, location="lower right")
            if significance_level is not None:
                add_pointwise_significance_markers(
                    ax, ds.sel(L=leads), row, longitude_2d=lon2d, latitude_2d=lat2d,
                    significance_level=significance_level, style=markers,
                    font_size=font_size * 0.7, label_position="lower left",
                    label_bbox=dict(facecolor=(1, 1, 1, 0.78), edgecolor="0.25", linewidth=0.4,
                                    boxstyle="round,pad=0.1"),
                )
            else:
                mean = float(regional_mean(ds[variable].sel(L=lead), REGIONS[0]))
                add_lead_badge(ax, f"global {mean:.2f}", font_size=font_size * 0.7, location="lower left")
    fig.suptitle(title, fontsize=font_size * 1.1, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    cax = fig.add_axes([0.25, 0.025, 0.5, 0.012])
    bar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    bar.set_label(colorbar_label, fontsize=font_size, fontweight="bold")
    bar.ax.tick_params(labelsize=font_size * 0.8)
    mov.save_figure(fig, figure_path, mode="", metric=metric, title=title, caption=caption, dpi=150)
    return fig


def plot_regional_reference_curves(
    reference_scores,
    obs_skill,
    regions,
    *,
    figure_path,
    title,
    caption,
    test_label,
    reference_label,
    save_figure,
    max_leads=7,
    month_colors=None,
    min_reference_std=None,
):
    """Regional ACC and nRMSE vs lead: test vs reference model, and each vs observations.

    ``reference_scores`` maps init month -> :func:`score_against_reference`
    output; ``obs_skill`` maps (label, init month) -> an obs-referenced 1a skill
    dataset (``corr``, ``rmse`` = nRMSE, ``sig_obs``) for ``test_label`` and
    ``reference_label``. ``regions`` are ``regional_skill.REGIONS`` entries;
    each is reduced with ``regional_acc.regional_skill_metrics`` (the same
    weights and masks as the 2a figures). As for the obs-referenced curves,
    cells whose reference sigma is below ``min_reference_std`` (e.g. sea ice
    that is never or always present) are left out of the regional nRMSE.
    """
    import matplotlib.pyplot as plt

    from workflows.leadtime_skill.regional_acc import regional_skill_metrics

    colors = month_colors or {2: "tab:green", 5: "tab:red", 8: "tab:purple", 11: "tab:blue"}
    reduced = {}
    for month, ds in reference_scores.items():
        sigma = ds["sig_ref_member"] if "sig_ref_member" in ds else ds["sig_ref_em"]
        keep = np.isfinite(ds["nrmse"]) & (sigma > 0)
        if min_reference_std:
            keep = keep & (sigma >= float(min_reference_std))
        as_skill = xr.Dataset({"corr": ds["corr"], "rmse": ds["nrmse"].where(keep), "sig_obs": sigma})
        reduced["model", month] = regional_skill_metrics(as_skill, regions)
    for (label, month), ds in obs_skill.items():
        reduced[label, month] = regional_skill_metrics(ds, regions)

    names = list(regions)
    fig, axes = plt.subplots(len(names), 2, figsize=(10.5, 2.3 * len(names) + 1.2), sharex=True, squeeze=False)
    for row, name in enumerate(names):
        for col, (metric, ylabel) in enumerate((("corr", "ACC"), ("rmse", "nRMSE"))):
            ax = axes[row, col]
            for month in reference_scores:
                color = colors.get(int(month), "k")
                for key, style, label in (
                    (("model", month), "-o", f"{test_label} vs {reference_label}"),
                    ((test_label, month), "--", f"{test_label} vs obs"),
                    ((reference_label, month), ":", f"{reference_label} vs obs"),
                ):
                    if key not in reduced:
                        continue
                    values = reduced[key][metric].sel(region=name)
                    leads = [int(lead) for lead in values.L.values][:max_leads]
                    ax.plot([lead - 2 for lead in leads], values.sel(L=leads), style, color=color, ms=3.5,
                            lw=1.6 if key[0] == "model" else 1.2,
                            label=f"{MONTH_NAMES[int(month)]}: {label}")
            ax.axhline(0.0 if metric == "corr" else 1.0, color="0.6", lw=0.6)
            ax.set_ylim((-0.2, 1.0) if metric == "corr" else (0.0, 1.6))
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(ylabel, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{regions[name]['label']}\n{ylabel}", fontsize=9)
            if row == len(names) - 1:
                ax.set_xlabel("lead (months; seasonal means)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(title, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    save_figure(fig, figure_path, mode="", metric="regional_acc_nrmse_model_reference",
                title=title, caption=caption, dpi=150)
    return fig


def plot_index_reference_curves(
    reference_scores,
    obs_skill=None,
    *,
    figure_path,
    title,
    caption,
    test_label,
    reference_label,
    save_figure,
    lead_offset=0,
    xlabel="lead month",
    month_colors=None,
    metric="index_skill_model_reference",
):
    """ACC and nRMSE of an index (SST index, ELI, mode PC) vs lead.

    ``reference_scores`` maps init month -> :func:`score_against_reference`
    output over lead ``L`` only; ``obs_skill`` optionally maps (label, init
    month) -> a dataset or mapping with ``corr`` and ``rmse`` (nRMSE) over ``L``
    for each system against observations. Lead ``L`` is shifted by
    ``lead_offset`` for display (e.g. -2 for seasonal lead coordinates 3, 6, ...).
    """
    import matplotlib.pyplot as plt

    colors = month_colors or {2: "tab:green", 5: "tab:red", 8: "tab:purple", 11: "tab:blue"}
    obs_skill = obs_skill or {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for month, ds in reference_scores.items():
        color = colors.get(int(month), "k")
        name = MONTH_NAMES[int(month)]
        x = ds.L.values + lead_offset
        axes[0].plot(x, ds["corr"], "-o", color=color, ms=3.5, lw=1.8, label=f"{name}: {test_label} vs {reference_label}")
        axes[1].plot(x, ds["nrmse"], "-o", color=color, ms=3.5, lw=1.8)
        axes[2].plot(x, ds["sig_ratio_em"], "-o", color=color, ms=3.5, lw=1.8,
                     label=f"{name}: ensemble-mean sigma ratio")
        if "sig_ref_member" in ds:
            axes[2].plot(x, ds["sig_test_member_mean"] / ds["sig_ref_member"], "--", color=color, lw=1.2,
                         label=f"{name}: single-member sigma ratio")
        for label, style in ((test_label, "--"), (reference_label, ":")):
            obs = obs_skill.get((label, month))
            if obs is None:
                continue
            ox = np.asarray(obs["corr"].L.values) + lead_offset
            axes[0].plot(ox, obs["corr"], style, color=color, lw=1.2, label=f"{name}: {label} vs obs")
            if "rmse" in obs:
                axes[1].plot(ox, obs["rmse"], style, color=color, lw=1.2)
    for ax, ylabel, ref, ylim in ((axes[0], "ACC", 0.0, (-0.2, 1.0)), (axes[1], "nRMSE", 1.0, (0.0, 1.6)),
                                  (axes[2], f"sigma ratio ({test_label} / {reference_label})", 1.0, (0.0, 2.0))):
        ax.axhline(ref, color="0.6", lw=0.6)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    axes[2].legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, figure_path, mode="", metric=metric, title=title, caption=caption, dpi=150)
    return fig


__all__ = [
    "REGIONS", "area_weights", "plot_shock_drift_against_reference", "shock_indices_against_reference", "teleconnection_fidelity_against_reference", "probabilistic_scores_against_members", "find_prepared_anomaly", "plot_index_reference_curves", "grid_label", "open_anomaly", "plot_regional_reference_curves", "lead_season_labels", "plot_map_grid", "region_mask",
    "regional_index_skill", "regional_mean", "score_against_reference", "skill_cache_path",
]
