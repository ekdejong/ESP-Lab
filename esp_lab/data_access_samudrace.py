"""Convert SamudrACE hindcast output into the E3SM post-processed archive layout.

SamudrACE writes one directory per start, ``<root>/<YYYYMM>/{atmosphere,ocean}/
monthly_mean_predictions.nc``, with dimensions ``(sample, time, lat, lon)`` on a
180x360 Gauss-Legendre grid. Sample ``i`` starts from E3SM member ``EN0i``.

The E3SM workflows read ``<data_dir>/<case_prefix>_<YYYYMM>0100/EN??/post/
<realm>/<grid>/ts/monthly/2yr/<FIELD>_<start>_<end>.nc`` on a regular 1-degree
grid. This module rewrites SamudrACE output into that layout (same file names,
field names and units as E3SM), so SamudrACE is read by the unmodified E3SM
loaders as one more case.

Two common grids are supported:

``"e3sm"`` (default)
    SamudrACE is remapped onto the E3SM ``180x360_aave`` grid; E3SM files are
    used as they are.
``"samudrace"``
    SamudrACE stays on its Gaussian grid and E3SM files are remapped onto it.

Both grids share the same longitudes, so remapping is first-order conservative
in sin(latitude) only and exact.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cftime
import numpy as np
import xarray as xr

from esp_lab.utils.unit_conversion import (
    KELVIN_OFFSET,
    SEAWATER_DENSITY,
    SEAWATER_HEAT_CAPACITY,
)

COMMON_GRIDS = ("e3sm", "samudrace")
# Archive grid directory name for each common grid; the E3SM loaders take it
# as their ``grid`` argument.
GRID_DIRNAME = {"e3sm": "180x360_aave", "samudrace": "180x360_gaussian"}
NLEAD = 24
CONVERSION_VERSION = "samudrace_archive_v1"

# SamudrACE coarse ocean layer interfaces (m); must match the checkpoint's idepth_*.
OCEAN_INTERFACES = np.array(
    [0.0, 20.0, 30.0, 40.0, 50.0, 80.0, 110.0, 140.0, 170.0, 230.0, 410.0,
     530.0, 1020.0, 1080.0, 1720.0, 1980.0, 2820.0, 3380.0, 4620.0, 6380.0]
)  # fmt: skip
N_OCEAN_LAYERS = OCEAN_INTERFACES.size - 1

GRAVITY = 9.80616
RDAIR = 287.04


# -----------------------------------------------------------------------------
# Grids and conservative latitude remapping
# -----------------------------------------------------------------------------
def gaussian_latitudes(nlat: int = 180) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre latitudes (deg, south to north) and cell edges in sin(lat)."""
    nodes, weights = np.polynomial.legendre.leggauss(nlat)
    edges = np.concatenate([[-1.0], -1.0 + np.cumsum(weights)])
    edges[-1] = 1.0
    return np.degrees(np.arcsin(nodes)), edges


def regular_latitudes(nlat: int = 180) -> Tuple[np.ndarray, np.ndarray]:
    """Regular cell-centred latitudes (deg) and edges in sin(lat)."""
    edges_deg = np.linspace(-90.0, 90.0, nlat + 1)
    return 0.5 * (edges_deg[:-1] + edges_deg[1:]), np.sin(np.radians(edges_deg))


def grid_latitudes(grid: str) -> Tuple[np.ndarray, np.ndarray]:
    if grid == "e3sm":
        return regular_latitudes()
    if grid == "samudrace":
        return gaussian_latitudes()
    raise ValueError(f"grid must be one of {COMMON_GRIDS}, got {grid!r}")


def conservative_lat_weights(src_edges: np.ndarray, dst_edges: np.ndarray) -> np.ndarray:
    """Overlap fraction of each source cell in each destination cell.

    Edges are in sin(latitude), increasing. Row ``j`` sums to 1 for every
    destination cell covered by the source grid.
    """
    lo = np.maximum(dst_edges[:-1, None], src_edges[None, :-1])
    hi = np.minimum(dst_edges[1:, None], src_edges[None, 1:])
    overlap = np.clip(hi - lo, 0.0, None)
    return overlap / np.diff(dst_edges)[:, None]


def remap_lat(
    da: xr.DataArray,
    weights: np.ndarray,
    dst_lat: np.ndarray,
    min_valid_fraction: float = 0.5,
) -> xr.DataArray:
    """Conservatively remap ``da`` in latitude, ignoring missing source cells.

    Destination cells whose valid-source coverage is below
    ``min_valid_fraction`` are set missing, which keeps land/ocean masks sharp.
    """
    values = np.asarray(da.transpose(..., "lat", "lon").values, dtype=np.float64)
    valid = np.isfinite(values)
    filled = np.where(valid, values, 0.0)
    num = np.einsum("ji,...il->...jl", weights, filled)
    cover = np.einsum("ji,...il->...jl", weights, valid.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / cover
    out[cover < min_valid_fraction] = np.nan
    dims = [d for d in da.transpose(..., "lat", "lon").dims]
    coords = {k: v for k, v in da.coords.items() if "lat" not in v.dims}
    coords["lat"] = dst_lat
    return xr.DataArray(out.astype(np.float32), dims=dims, coords=coords, attrs=da.attrs)


def grid_coordinates(grid: str, lon: np.ndarray) -> xr.Dataset:
    """lat/lon with bounds, gw and area matching the E3SM archive files."""
    lat, sin_edges = grid_latitudes(grid)
    lat_edges = np.degrees(np.arcsin(np.clip(sin_edges, -1.0, 1.0)))
    lon = np.asarray(lon, dtype=np.float64)
    dlon = 360.0 / lon.size
    lon_edges = np.stack([lon - dlon / 2.0, lon + dlon / 2.0], axis=1)
    gw = np.diff(sin_edges)
    area = gw[:, None] * np.radians(dlon) * np.ones((1, lon.size))
    ds = xr.Dataset(
        {
            "lat_bnds": (("lat", "nbnd"), np.stack([lat_edges[:-1], lat_edges[1:]], 1)),
            "lon_bnds": (("lon", "nbnd"), lon_edges),
            "gw": (("lat",), gw),
            "area": (("lat", "lon"), area),
        },
        coords={"lat": lat, "lon": lon},
    )
    ds.lat.attrs = {"units": "degrees_north", "standard_name": "latitude", "bounds": "lat_bnds", "axis": "Y"}
    ds.lon.attrs = {"units": "degrees_east", "standard_name": "longitude", "bounds": "lon_bnds", "axis": "X"}
    ds.area.attrs = {"units": "steradian", "long_name": "Solid angle subtended by gridcell"}
    return ds


# -----------------------------------------------------------------------------
# Derived fields
# -----------------------------------------------------------------------------
def sea_level_pressure(ps, phis, tstar):
    """Sea-level pressure (Pa) by the CAM/E3SM ``cpslec`` reduction.

    Uses Trenberth et al. (1993) as in CAM: ``tstar`` is the surface air
    temperature (SamudrACE ``Tat2m``), ``phis`` the surface geopotential.
    """
    ps, phis, tstar = (np.asarray(a, dtype=np.float64) for a in (ps, phis, tstar))
    ps, phis, tstar = np.broadcast_arrays(ps, phis, tstar)
    tstar = tstar.copy()
    lapse = 0.0065
    alpha_std = lapse * RDAIR / GRAVITY
    t0 = tstar + lapse * phis / GRAVITY
    alpha = np.full(ps.shape, alpha_std)
    with np.errstate(invalid="ignore", divide="ignore"):
        cold_to_warm = (tstar <= 290.5) & (t0 > 290.5)
        alpha = np.where(cold_to_warm, RDAIR / phis * (290.5 - tstar), alpha)
    warm = (tstar > 290.5) & (t0 > 290.5)
    alpha = np.where(warm, 0.0, alpha)
    tstar = np.where(warm, 0.5 * (290.5 + tstar), tstar)
    tstar = np.where(tstar < 255.0, 0.5 * (255.0 + tstar), tstar)
    beta = phis / (RDAIR * tstar)
    psl = ps * np.exp(beta * (1.0 - alpha * beta / 2.0 + (alpha * beta) ** 2 / 3.0))
    return np.where(np.abs(phis / GRAVITY) < 1.0e-4, ps, psl)


def ocean_heat_content(layers: Sequence[xr.DataArray], depth_m: float = 700.0) -> xr.DataArray:
    """Heat content (J m-2, degC) of the top ``depth_m`` from coarse layer temperatures.

    Layers missing below the bathymetry contribute no water. For the layer
    that straddles ``depth_m``, temperature is interpolated linearly in depth
    between the centres of it and the layer above, evaluated at the middle of
    the part above ``depth_m`` (the coarse-layer mean is biased cold there).
    """
    if len(layers) != N_OCEAN_LAYERS:
        raise ValueError(f"Expected {N_OCEAN_LAYERS} ocean layers, got {len(layers)}")
    top, bottom = OCEAN_INTERFACES[:-1], OCEAN_INTERFACES[1:]
    dz = np.clip(np.minimum(bottom, depth_m) - top, 0.0, None)
    centre = 0.5 * (top + bottom)
    total = None
    for k, temp in enumerate(layers):
        if dz[k] == 0.0:
            continue
        temp = temp.astype(np.float64)
        if bottom[k] > depth_m and k > 0:
            above = layers[k - 1].astype(np.float64)
            mid = top[k] + 0.5 * dz[k]
            frac = (mid - centre[k - 1]) / (centre[k] - centre[k - 1])
            temp = above + frac * (temp - above)
        term = (temp * dz[k]).fillna(0.0)
        total = term if total is None else total + term
    total = (SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY * total).where(layers[0].notnull())
    total.attrs = {"units": "J m-2", "long_name": f"ocean heat content 0-{depth_m:g} m (degC)"}
    return total


def encode_mpas_ohc(ohc_jm2: xr.DataArray, depth_m: float = 700.0) -> xr.DataArray:
    """Express J m-2 heat content the way the E3SM archive stores it.

    Exact inverse of :func:`esp_lab.utils.unit_conversion.convert_mpas_ohc_to_jm2`
    on the E3SM 180x360 grid, so both models share one conversion downstream.
    """
    from esp_lab.diagnostics.native_eli import DEFAULT_MPAS_MESH_FILE
    from esp_lab.utils.unit_conversion import DEFAULT_OHC_REMAP_FILE, _mpas_box_means

    area, depth, land_ice = _mpas_box_means(
        str(DEFAULT_MPAS_MESH_FILE), str(DEFAULT_OHC_REMAP_FILE),
        tuple(np.asarray(ohc_jm2["lat"].values, dtype=float)),
        tuple(np.asarray(ohc_jm2["lon"].values, dtype=float)), float(depth_m),
    )
    offset = SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY * KELVIN_OFFSET * depth
    encoded = ((ohc_jm2 + offset) * area).where(~land_ice & np.isfinite(area))
    encoded.attrs = {"units": "J", "long_name": "MPAS-convention cell-integrated heat content (K)"}
    return encoded


# -----------------------------------------------------------------------------
# Field registry
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class FieldSpec:
    """One E3SM archive field and how to build it from SamudrACE output."""

    name: str
    realm: str  # E3SM archive realm: atm, ocn, ice
    inputs: Tuple[Tuple[str, str], ...]  # (SamudrACE component, variable)
    build: Callable[..., xr.DataArray]
    units: str
    long_name: str


def _identity(scale: float = 1.0, offset: float = 0.0):
    def build(x, **_):
        return x * scale + offset
    return build


def _build_psl(ps, tas, *, phis, **_):
    values = sea_level_pressure(ps.values, phis.values[None, None], tas.values)
    return xr.DataArray(values, dims=ps.dims, coords=ps.coords)


def _build_ohc(*layers, grid, **_):
    # Heat content is converted after remapping (see convert_start).
    return ocean_heat_content(list(layers))


FIELDS: Dict[str, FieldSpec] = {
    spec.name: spec
    for spec in [
        FieldSpec("TREFHT", "atm", (("atmosphere", "Tat2m"),), _identity(), "K", "Reference height temperature"),
        FieldSpec("TS", "atm", (("atmosphere", "TS"),), _identity(), "K", "Surface temperature (radiative)"),
        # SamudrACE precipitation is kg m-2 s-1 (mm/s); E3SM PRECT is m/s.
        FieldSpec("PRECT", "atm", (("atmosphere", "surface_precipitation_rate"),), _identity(1.0e-3), "m/s", "Total precipitation rate"),
        FieldSpec("PS", "atm", (("atmosphere", "PS"),), _identity(), "Pa", "Surface pressure"),
        FieldSpec("PSL", "atm", (("atmosphere", "PS"), ("atmosphere", "Tat2m")), _build_psl, "Pa",
                  "Sea level pressure (derived from PS, Tat2m, PHIS by cpslec)"),
        FieldSpec("LHFLX", "atm", (("atmosphere", "LHFLX"),), _identity(), "W/m2", "Surface latent heat flux"),
        FieldSpec("SHFLX", "atm", (("atmosphere", "SHFLX"),), _identity(), "W/m2", "Surface sensible heat flux"),
        FieldSpec("FLUT", "atm", (("atmosphere", "FLUT"),), _identity(), "W/m2", "Upwelling longwave flux at top of model"),
        FieldSpec("QREFHT", "atm", (("atmosphere", "Qat2m"),), _identity(), "kg/kg", "Reference height humidity"),
        FieldSpec("timeMonthly_avg_activeTracers_temperature", "ocn", (("ocean", "sst"),),
                  _identity(offset=-KELVIN_OFFSET), "C", "Sea surface temperature"),
        # Top coarse layer is 0-20 m; the E3SM field is MPAS's top (~10 m) layer.
        FieldSpec("timeMonthly_avg_activeTracers_salinity", "ocn", (("ocean", "salinityCoarsened_0"),),
                  _identity(), "1.e-3", "Salinity of the top 0-20 m layer"),
        FieldSpec("timeMonthly_avg_ssh", "ocn", (("ocean", "ssh"),), _identity(), "m", "Sea surface height"),
        FieldSpec("timeMonthly_avg_oceanHeatContentSfcTo700m", "ocn",
                  tuple(("ocean", f"temperatureCoarsened_{k}") for k in range(N_OCEAN_LAYERS)),
                  _build_ohc, "J", "Ocean heat content 0-700 m"),
        FieldSpec("timeMonthly_avg_iceAreaCell", "ice", (("ocean", "ocean_sea_ice_fraction"),),
                  _identity(), "1", "Sea ice fraction of ocean area"),
        FieldSpec("timeMonthly_avg_iceVolumeCell", "ice", (("ocean", "iceVolumeTotal"),),
                  _identity(), "m", "Sea ice volume per unit area"),
    ]
}
DEFAULT_FIELDS = tuple(FIELDS)


# -----------------------------------------------------------------------------
# Paths and I/O
# -----------------------------------------------------------------------------
def start_tag(year: int, month: int) -> str:
    return f"{int(year):04d}{int(month):02d}"


def prediction_path(source_root, year: int, month: int, component: str) -> Path:
    return Path(source_root) / start_tag(year, month) / component / "monthly_mean_predictions.nc"


def available_starts(source_root) -> List[Tuple[int, int]]:
    """(year, month) of every start with both components written."""
    starts = []
    for path in sorted(Path(source_root).glob("[12][0-9][0-9][0-9][01][0-9]")):
        year, month = int(path.name[:4]), int(path.name[4:])
        if all(prediction_path(source_root, year, month, c).is_file() for c in ("atmosphere", "ocean")):
            starts.append((year, month))
    return starts


def start_members(source_root, year: int, month: int) -> List[int]:
    """E3SM member number of each SamudrACE sample, from the start's ocean IC file.

    Sample ``i`` starts from the IC file's ``members`` entry ``i`` (e.g.
    ``"EN00 EN04 ..."``). Falls back to ``0..n-1`` when the attribute is absent.
    """
    import yaml

    run_dir = Path(source_root) / start_tag(year, month)
    with open(run_dir / "config.yaml") as f:
        config = yaml.safe_load(f)
    ic_path = config["initial_condition"]["ocean"]["path"]
    with xr.open_dataset(ic_path) as ic:
        labels = ic.attrs.get("members")
        n = ic.sizes["sample"]
    if not labels:
        return list(range(n))
    members = [int(label.removeprefix("EN")) for label in labels.split()]
    if len(members) != n:
        raise ValueError(f"{ic_path}: {n} samples but members={labels!r}")
    return members


def archive_file(out_root, case_prefix, year, month, member, realm, grid, field) -> Path:
    start = start_tag(year, month)
    end_index = int(year) * 12 + int(month) - 1 + NLEAD - 1
    end = f"{end_index // 12:04d}{end_index % 12 + 1:02d}"
    return (
        Path(out_root) / f"{case_prefix}_{start}0100" / f"EN{int(member):02d}" / "post"
        / realm / GRID_DIRNAME[grid] / "ts" / "monthly" / "2yr" / f"{field}_{start}_{end}.nc"
    )


def monthly_time(year: int, month: int, n: int = NLEAD) -> xr.Dataset:
    """Mid-month noleap times with month bounds, as E3SM archive files use."""
    starts = [cftime.DatetimeNoLeap(year + (month - 1 + i) // 12, (month - 1 + i) % 12 + 1, 1) for i in range(n + 1)]
    mids = [a + (b - a) / 2 for a, b in zip(starts[:-1], starts[1:])]
    ds = xr.Dataset(
        {"time_bnds": (("time", "nbnd"), np.array([starts[:-1], starts[1:]]).T)},
        coords={"time": mids},
    )
    ds.time.attrs["bounds"] = "time_bnds"
    return ds


def open_component(source_root, year: int, month: int, component: str, variables) -> xr.Dataset:
    """Open the first 24 complete months of one start; checks the time axis."""
    path = prediction_path(source_root, year, month, component)
    ds = xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    valid = ds["valid_time"].isel(sample=0).values
    first = valid[0]
    if (first.year, first.month) != (year, month):
        ds.close()
        raise ValueError(f"{path}: first month {first.year}-{first.month:02d} is not the start month")
    if ds.sizes["time"] < NLEAD:
        ds.close()
        raise ValueError(f"{path}: only {ds.sizes['time']} months")
    out = ds[list(variables)].isel(time=slice(0, NLEAD)).load()
    ds.close()
    return out


def load_phis(forcing_file) -> xr.DataArray:
    with xr.open_dataset(forcing_file) as ds:
        return ds["PHIS"].load()


def _encoding(ds: xr.Dataset, field: str) -> dict:
    enc = {field: {"zlib": True, "complevel": 1, "dtype": "float32", "_FillValue": np.float32(1.0e20)}}
    enc["time"] = {"units": "days since 1850-01-01 00:00:00", "calendar": "noleap", "dtype": "float64"}
    enc["time_bnds"] = {"units": "days since 1850-01-01 00:00:00", "calendar": "noleap", "dtype": "float64"}
    for name in ("lat", "lon", "lat_bnds", "lon_bnds", "gw", "area"):
        enc[name] = {"_FillValue": None}
    return enc


def write_field(values: xr.DataArray, path: Path, field: str, grid: str, year: int, month: int, attrs: dict) -> None:
    """Write one (time, lat, lon) field atomically in the E3SM archive format."""
    coords = grid_coordinates(grid, values["lon"].values)
    times = monthly_time(year, month, values.sizes["time"])
    data = values.transpose("time", "lat", "lon").astype(np.float32).drop_vars(
        [c for c in values.coords if c not in ("lat", "lon")], errors="ignore"
    )
    data = data.assign_coords(time=times.time, lat=coords.lat, lon=coords.lon)
    data.attrs = attrs
    ds = xr.merge([coords, times, data.to_dataset(name=field)])
    ds.attrs = {"source": "SamudrACE", "conversion": CONVERSION_VERSION, "common_grid": grid}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    ds.to_netcdf(tmp, encoding=_encoding(ds, field), unlimited_dims=["time"])
    os.replace(tmp, path)


# -----------------------------------------------------------------------------
# Conversion drivers
# -----------------------------------------------------------------------------
def convert_start(
    source_root,
    out_root,
    case_prefix: str,
    year: int,
    month: int,
    *,
    grid: str = "e3sm",
    fields: Iterable[str] = DEFAULT_FIELDS,
    phis: Optional[xr.DataArray] = None,
    overwrite: bool = False,
    n_members: int = 10,
    members: Optional[Sequence[int]] = None,
    fill_missing: bool = True,
) -> List[Path]:
    """Write every member of one SamudrACE start in the E3SM archive layout.

    ``members`` gives the E3SM member number of each SamudrACE sample (default:
    :func:`start_members`, else ``0..n-1``). Members ``0..n_members-1`` without
    a sample are written as missing values, so every start has the same
    members; with ``fill_missing=False`` they are left alone instead (to add
    members from a separate run). Fields whose files all exist are skipped
    unless ``overwrite``.
    """
    if grid not in COMMON_GRIDS:
        raise ValueError(f"grid must be one of {COMMON_GRIDS}, got {grid!r}")
    specs = [FIELDS[name] for name in fields]
    src_lat, src_edges = gaussian_latitudes()
    dst_lat, dst_edges = grid_latitudes(grid)
    weights = None if grid == "samudrace" else conservative_lat_weights(src_edges, dst_edges)

    by_component: Dict[str, set] = {}
    for spec in specs:
        for component, var in spec.inputs:
            by_component.setdefault(component, set()).add(var)
    written = []
    todo = []
    targets = range(n_members) if fill_missing or members is None else [int(m) for m in members]
    for spec in specs:
        paths = [archive_file(out_root, case_prefix, year, month, m, spec.realm, grid, spec.name) for m in targets]
        if overwrite or not all(p.is_file() for p in paths):
            todo.append(spec)
    if not todo:
        return written
    data = {c: open_component(source_root, year, month, c, sorted(v)) for c, v in by_component.items()}
    for component, ds in data.items():
        if not np.allclose(ds["lat"].values, src_lat, atol=1e-4):
            raise ValueError(f"{component}: latitudes are not the expected Gaussian grid")

    for spec in todo:
        inputs = [data[c][v] for c, v in spec.inputs]
        if spec.name == "PSL" and phis is None:
            raise ValueError("PSL needs phis (surface geopotential on the SamudrACE grid)")
        values = spec.build(*inputs, phis=phis, grid=grid)
        if weights is not None:
            values = remap_lat(values, weights, dst_lat)
        else:
            values = values.astype(np.float32)
        if spec.name == "timeMonthly_avg_oceanHeatContentSfcTo700m":
            if grid == "e3sm":
                values = encode_mpas_ohc(values)
                units = "J"
            else:
                units = "J m-2"
        else:
            units = spec.units
        attrs = {"units": units, "long_name": spec.long_name, "samudrace_inputs": ",".join(v for _, v in spec.inputs)}
        if members is None:
            try:
                members = start_members(source_root, year, month)
            except FileNotFoundError:
                members = list(range(values.sizes["sample"]))
        members = [int(m) for m in members]
        if len(members) != values.sizes["sample"] or len(set(members)) != len(members) or max(members) >= n_members:
            raise ValueError(f"members {members} do not match {values.sizes['sample']} samples / {n_members} members")
        for member in range(n_members):
            path = archive_file(out_root, case_prefix, year, month, member, spec.realm, grid, spec.name)
            if member in members:
                member_values = values.isel(sample=members.index(member))
                member_attrs = dict(attrs, samudrace_sample=members.index(member))
            elif not fill_missing:
                continue
            else:
                member_values = xr.full_like(values.isel(sample=0), np.nan)
                member_attrs = dict(attrs, samudrace_sample="missing")
            write_field(member_values, path, spec.name, grid, year, month, member_attrs)
            written.append(path)
    return written


def regrid_e3sm_file(src: Path, dst: Path, field: str) -> None:
    """Remap one E3SM archive file onto the SamudrACE Gaussian grid.

    MPAS OHC is converted to J m-2 on the E3SM grid first, since its
    conversion only exists there.
    """
    _, src_edges = regular_latitudes()
    dst_lat, dst_edges = gaussian_latitudes()
    weights = conservative_lat_weights(src_edges, dst_edges)
    with xr.open_dataset(src, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as ds:
        values = ds[field].load()
        if field == "timeMonthly_avg_oceanHeatContentSfcTo700m":
            from esp_lab.utils.unit_conversion import convert_mpas_ohc_to_jm2

            values = convert_mpas_ohc_to_jm2(values)
        remapped = remap_lat(values, weights, dst_lat)
        remapped.attrs = dict(ds[field].attrs, units=values.attrs.get("units", ds[field].attrs.get("units")))
        out = grid_coordinates("samudrace", ds["lon"].values)
        out[field] = remapped.assign_coords(lat=out.lat)
        bounds = ds["time"].attrs.get("bounds")
        if bounds in ds:
            out[bounds] = ds[bounds].load()
        out["time"].attrs.update({k: v for k, v in ds["time"].attrs.items() if k == "bounds"})
        out.attrs = dict(ds.attrs, common_grid="samudrace", conversion=CONVERSION_VERSION)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    encoding = {field: {"zlib": True, "complevel": 1, "dtype": "float32", "_FillValue": np.float32(1.0e20)}}
    out.to_netcdf(tmp, encoding=encoding, unlimited_dims=["time"])
    os.replace(tmp, dst)


__all__ = [
    "COMMON_GRIDS", "GRID_DIRNAME", "FIELDS", "DEFAULT_FIELDS", "OCEAN_INTERFACES",
    "available_starts", "archive_file", "start_members", "conservative_lat_weights", "convert_start",
    "encode_mpas_ohc", "gaussian_latitudes", "grid_coordinates", "load_phis",
    "ocean_heat_content", "regrid_e3sm_file", "regular_latitudes", "remap_lat",
    "sea_level_pressure",
]
