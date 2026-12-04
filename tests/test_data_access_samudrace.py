import numpy as np
import pytest
import xarray as xr

from esp_lab import data_access_e3sm, data_access_samudrace as sa
from esp_lab.utils.unit_conversion import SEAWATER_DENSITY, SEAWATER_HEAT_CAPACITY


def _area_mean(values, sin_edges):
    w = np.diff(sin_edges)[:, None]
    return float(np.nansum(values * w) / np.sum(np.isfinite(values) * w))


@pytest.mark.parametrize("src,dst", [("samudrace", "e3sm"), ("e3sm", "samudrace")])
def test_lat_remap_is_conservative(src, dst):
    _, src_edges = sa.grid_latitudes(src)
    dst_lat, dst_edges = sa.grid_latitudes(dst)
    weights = sa.conservative_lat_weights(src_edges, dst_edges)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)
    rng = np.random.default_rng(0)
    da = xr.DataArray(rng.normal(size=(2, 180, 360)), dims=("time", "lat", "lon"),
                      coords={"lat": sa.grid_latitudes(src)[0], "lon": np.arange(360) + 0.5})
    out = sa.remap_lat(da, weights, dst_lat)
    for t in range(2):
        assert _area_mean(out.values[t], dst_edges) == pytest.approx(_area_mean(da.values[t], src_edges), abs=1e-6)


def test_lat_remap_masks_mostly_missing_cells():
    _, src_edges = sa.gaussian_latitudes()
    dst_lat, dst_edges = sa.regular_latitudes()
    values = np.ones((180, 360))
    values[:90] = np.nan
    da = xr.DataArray(values, dims=("lat", "lon"), coords={"lat": sa.gaussian_latitudes()[0]})
    out = sa.remap_lat(da, sa.conservative_lat_weights(src_edges, dst_edges), dst_lat)
    assert np.isnan(out.values[:89]).all()
    np.testing.assert_allclose(out.values[91:], 1.0)


def test_sea_level_pressure_limits():
    ps = np.array([100000.0, 85000.0])
    assert sa.sea_level_pressure(ps[:1], np.zeros(1), np.array([288.0]))[0] == 100000.0
    # 1500 m at 280 K: standard-lapse hypsometric reduction.
    phis, t = 1500 * sa.GRAVITY, 280.0
    beta = phis / (sa.RDAIR * t)
    alpha = 0.0065 * sa.RDAIR / sa.GRAVITY
    expected = 85000.0 * np.exp(beta * (1 - alpha * beta / 2 + (alpha * beta) ** 2 / 3))
    assert sa.sea_level_pressure(ps[1:], np.array([phis]), np.array([t]))[0] == pytest.approx(expected)


def test_ocean_heat_content_uniform_and_shallow():
    layers = [xr.DataArray([10.0, 10.0]) for _ in range(sa.N_OCEAN_LAYERS)]
    for k in range(4, sa.N_OCEAN_LAYERS):  # second column is 50 m deep
        layers[k] = xr.DataArray([10.0, np.nan])
    ohc = sa.ocean_heat_content(layers)
    rho_cp = SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY
    np.testing.assert_allclose(ohc.values, [rho_cp * 10 * 700, rho_cp * 10 * 50])


def test_ocean_heat_content_interpolates_straddling_layer():
    # Linear profile T = -z/100: layer means equal the profile at layer centres.
    centres = 0.5 * (sa.OCEAN_INTERFACES[:-1] + sa.OCEAN_INTERFACES[1:])
    layers = [xr.DataArray([-c / 100.0]) for c in centres]
    expected = -(700.0 ** 2) / 2 / 100.0 * SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY
    assert float(sa.ocean_heat_content(layers)[0]) == pytest.approx(expected, rel=1e-12)


def _fake_start(root, year, month, n_samples=2):
    import cftime

    lat, _ = sa.gaussian_latitudes()
    lon = np.arange(360) + 0.5
    nt = 25
    starts = [cftime.DatetimeNoLeap(year + (month - 1 + i) // 12, (month - 1 + i) % 12 + 1, 15) for i in range(nt)]
    shape = (n_samples, nt, 180, 360)
    coords = {"lat": lat, "lon": lon, "time": np.arange(nt)}
    base = {
        "valid_time": (("sample", "time"), np.array([starts] * n_samples)),
        "init_time": (("sample",), np.array([cftime.DatetimeNoLeap(year, month, 1)] * n_samples)),
    }
    atm = xr.Dataset({**base, "Tat2m": (("sample", "time", "lat", "lon"), np.full(shape, 280.0, np.float32))}, coords=coords)
    sst = np.full(shape, 290.0, np.float32)
    sst[..., :20, :] = np.nan
    ocn = xr.Dataset({**base, "sst": (("sample", "time", "lat", "lon"), sst)}, coords=coords)
    for component, ds in (("atmosphere", atm), ("ocean", ocn)):
        path = sa.prediction_path(root, year, month, component)
        path.parent.mkdir(parents=True)
        ds.to_netcdf(path)


def test_convert_start_is_readable_by_e3sm_loader(tmp_path):
    src, out = tmp_path / "src", tmp_path / "archive"
    _fake_start(src, 1990, 11)
    assert sa.available_starts(src) == [(1990, 11)]
    fields = ["TREFHT", "timeMonthly_avg_activeTracers_temperature"]
    written = sa.convert_start(src, out, "SamudrACE_test", 1990, 11, fields=fields, n_members=2)
    assert len(written) == 4
    assert sa.convert_start(src, out, "SamudrACE_test", 1990, 11, fields=fields, n_members=2) == []

    for field, realm, value in (("TREFHT", "atm", 280.0),
                                ("timeMonthly_avg_activeTracers_temperature", "ocn", 290.0 - 273.15)):
        ds = data_access_e3sm.get_monthly_data(
            str(out), "SamudrACE_test", ["EN00", "EN01"], ["1990110100"], field, 24, realm=realm,
        ).load()
        assert dict(ds[field].sizes) == {"Y": 1, "L": 24, "M": 2, "lat": 180, "lon": 360}
        np.testing.assert_allclose(ds.lat.values, sa.regular_latitudes()[0])
        months = [(t.year, t.month) for t in ds.time.values[0]]
        assert months[0] == (1990, 11) and months[-1] == (1992, 10)
        np.testing.assert_allclose(np.nanmax(ds[field].values), value, rtol=1e-6)
    sst = ds[field].isel(Y=0, L=0, M=0)
    assert sst.isel(lat=0).isnull().all() and sst.isel(lat=-1).notnull().all()


def test_convert_start_fills_members_without_a_sample(tmp_path):
    src, out = tmp_path / "src", tmp_path / "archive"
    _fake_start(src, 2011, 5, n_samples=1)
    sa.convert_start(src, out, "SamudrACE_test", 2011, 5, fields=["TREFHT"], n_members=3, members=[2])
    ds = data_access_e3sm.get_monthly_data(
        str(out), "SamudrACE_test", ["EN00", "EN01", "EN02"], ["2011050100"], "TREFHT", 24,
    ).load()
    assert ds.TREFHT.isel(M=[0, 1]).isnull().all()
    np.testing.assert_allclose(ds.TREFHT.isel(M=2), 280.0)


def test_convert_start_adds_members_without_touching_others(tmp_path):
    src, extra, out = tmp_path / "src", tmp_path / "extra", tmp_path / "archive"
    _fake_start(src, 2011, 5, n_samples=1)
    sa.convert_start(src, out, "SamudrACE_test", 2011, 5, fields=["TREFHT"], n_members=3, members=[0])
    _fake_start(extra, 2011, 5, n_samples=2)
    sa.convert_start(extra, out, "SamudrACE_test", 2011, 5, fields=["TREFHT"], n_members=3,
                     members=[1, 2], fill_missing=False, overwrite=True)
    ds = data_access_e3sm.get_monthly_data(
        str(out), "SamudrACE_test", ["EN00", "EN01", "EN02"], ["2011050100"], "TREFHT", 24,
    ).load()
    np.testing.assert_allclose(ds.TREFHT, 280.0)
