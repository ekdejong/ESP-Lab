import numpy as np
import pytest
import xarray as xr

from workflows.leadtime_skill import model_reference as vr


def _anomaly(values, members=("EN00", "EN01")):
    ny = values.shape[0]
    return xr.DataArray(
        values, dims=("Y", "L", "M", "lat", "lon"),
        coords={"Y": [f"{1980 + i}050100" for i in range(ny)], "L": [3], "M": list(members),
                "lat": [0.0, 5.0], "lon": [0.0, 5.0]},
    )


def test_identical_ensembles_score_perfectly():
    rng = np.random.default_rng(1)
    ref = _anomaly(rng.normal(size=(20, 1, 2, 2, 2)))
    out = vr.score_against_reference(ref.copy(), ref, detrend=False)
    np.testing.assert_allclose(out.corr, 1.0)
    np.testing.assert_allclose(out.rmse_abs, 0.0, atol=1e-12)
    np.testing.assert_allclose(out.sig_ratio_em, 1.0)


def test_nrmse_uses_member_sigma_and_trend_is_removed():
    rng = np.random.default_rng(2)
    years = np.arange(30, dtype=float)
    em = rng.normal(size=(30, 1, 1, 2, 2))
    ref = _anomaly(np.concatenate([em + 0.5, em - 0.5], axis=2))  # EN00 = em + 0.5
    test = _anomaly(np.repeat(em + 3.0 * years[:, None, None, None, None], 2, axis=2))
    out = vr.score_against_reference(test, ref, detrend=True)
    np.testing.assert_allclose(out.corr, 1.0, atol=1e-10)  # the trend is removed
    np.testing.assert_allclose(out.nrmse, out.rmse_abs / out.sig_ref_member)
    assert out.attrs["nrmse_denominator"] == "reference member EN00"


def test_regional_mean_and_labels():
    da = xr.DataArray(np.ones((2, 2)), dims=("lat", "lon"), coords={"lat": [0.0, 60.0], "lon": [0.0, 200.0]})
    da[1, 1] = np.nan
    assert float(vr.regional_mean(da, vr.REGIONS[0])) == pytest.approx(1.0)
    assert float(vr.regional_mean(da * 0 + 2, vr.REGIONS[4])) == 2.0  # only (0N, 200E) is in Nino3.4
    assert np.isnan(float(vr.regional_mean(da, ("box", 30, 50, 0, 10))))
    assert vr.lead_season_labels(5, 2) == ["1: JJA", "4: SON"]
    assert vr.lead_season_labels(11, 1) == ["1: DJF"]
