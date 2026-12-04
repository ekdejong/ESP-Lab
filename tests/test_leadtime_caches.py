import numpy as np
import pytest
import xarray as xr

from esp_lab.leadtime_prepared_cache import (
    build_prepared_skill_dataset,
    cache_status,
    expected_prepared_skill_attrs,
    open_prepared_skill_dataset,
    prepared_skill_cache_status,
    prepared_skill_path,
    write_prepared_skill_dataset,
)
from esp_lab.leadtime_skill_cache import (
    SkillComparisonCacheLayout,
    acc_superiority_fraction,
    build_member_selection_dataset,
    expected_skill_cache_attrs,
    file_inventory_digest,
    generate_member_indices,
    member_selection_attrs,
    source_fingerprint,
    stable_resampling_seed,
    validate_member_selection_dataset,
    verification_year_token,
    year_number,
)

PROVENANCE = {
    "source_data_identity": "/archive/case-a/TREFHT",
    "case_prefix": "case-a-prefix",
    "requested_years": (2000, 2001, 2002),
    "target_grid": "latlon_1.0x1.0_periodic",
    "regridding_method": "conservative",
    "ensemble_member_count": 2,
    "lead_count": 2,
    "unit_conversion_version": "kelvin_to_celsius_v1",
}


def _prepared_dataset():
    years = np.arange(2000, 2003)
    leads = np.arange(1, 3)
    members = np.arange(2)
    anomaly = xr.DataArray(
        np.arange(12, dtype=float).reshape(3, 2, 2),
        dims=("Y", "L", "M"),
        coords={"Y": years, "L": leads, "M": members},
        attrs={"units": "K"},
    )
    climatology = anomaly.mean(("Y", "M"))
    time = xr.DataArray(
        np.array(
            [
                ["2000-01-15", "2000-04-15"],
                ["2001-01-15", "2001-04-15"],
                ["2002-01-15", "2002-04-15"],
            ],
            dtype="datetime64[ns]",
        ),
        dims=("Y", "L"),
        coords={"Y": years, "L": leads},
    )
    return build_prepared_skill_dataset(
        anomaly,
        climatology,
        time,
        source="case-a",
        component="atm",
        variable="TREFHT",
        init_month=1,
        climatology_years=(2000, 2001),
        **PROVENANCE,
    )


def test_prepared_skill_round_trip(tmp_path):
    dataset = _prepared_dataset()
    path = prepared_skill_path(
        "case-a",
        "atm",
        "TREFHT",
        1,
        (2000, 2001),
        **PROVENANCE,
        root=tmp_path,
    )
    write_prepared_skill_dataset(dataset, path)

    expected = expected_prepared_skill_attrs(
        source="case-a",
        component="atm",
        variable="TREFHT",
        init_month=1,
        climatology_years=(2000, 2001),
        **PROVENANCE,
    )
    with open_prepared_skill_dataset(path, expected_attrs=expected) as loaded:
        xr.testing.assert_allclose(loaded["anomaly"], dataset["anomaly"])
        xr.testing.assert_allclose(loaded["climatology"], dataset["climatology"])
        xr.testing.assert_equal(loaded["time"], dataset["time"])


def test_prepared_skill_rejects_wrong_climatology_period(tmp_path):
    dataset = _prepared_dataset()
    path = tmp_path / "prepared.nc"
    write_prepared_skill_dataset(dataset, path)
    expected = expected_prepared_skill_attrs(
        source="case-a",
        component="atm",
        variable="TREFHT",
        init_month=1,
        climatology_years=(1981, 2010),
        **PROVENANCE,
    )

    with pytest.raises(ValueError, match="climatology_start_year"):
        open_prepared_skill_dataset(path, expected_attrs=expected)

    compatible, reason = prepared_skill_cache_status(path, expected_attrs=expected)
    assert not compatible
    assert "climatology_start_year" in reason


def test_prepared_skill_writer_rejects_missing_contract_metadata(tmp_path):
    dataset = _prepared_dataset()
    del dataset.attrs["source"]

    with pytest.raises(ValueError, match="missing attributes.*source"):
        write_prepared_skill_dataset(dataset, tmp_path / "prepared.nc")


def test_prepared_skill_writer_rejects_dimension_metadata_mismatch(tmp_path):
    dataset = _prepared_dataset()
    dataset.attrs["lead_count"] = 24

    with pytest.raises(ValueError, match="lead count"):
        write_prepared_skill_dataset(dataset, tmp_path / "prepared.nc")


def test_prepared_skill_writer_rejects_old_contract_version(tmp_path):
    dataset = _prepared_dataset()
    dataset.attrs["prepared_skill_version"] = "1"

    with pytest.raises(ValueError, match="prepared_skill_version"):
        write_prepared_skill_dataset(dataset, tmp_path / "prepared.nc")


@pytest.mark.parametrize(
    ("changed_key", "changed_value"),
    [
        ("requested_years", (2000, 2001)),
        ("target_grid", "latlon_2.0x2.0_periodic"),
        ("regridding_method", "bilinear"),
        ("ensemble_member_count", 10),
        ("lead_count", 8),
        ("unit_conversion_version", "kelvin_to_celsius_v2"),
        ("case_prefix", "different-case-prefix"),
        ("source_data_identity", "/archive/reprocessed/case-a/TREFHT"),
    ],
)
def test_prepared_skill_rejects_stale_provenance(tmp_path, changed_key, changed_value):
    dataset = _prepared_dataset()
    path = tmp_path / "prepared.nc"
    write_prepared_skill_dataset(dataset, path)
    changed = dict(PROVENANCE)
    changed[changed_key] = changed_value
    expected = expected_prepared_skill_attrs(
        source="case-a",
        component="atm",
        variable="TREFHT",
        init_month=1,
        climatology_years=(2000, 2001),
        **changed,
    )

    compatible, reason = prepared_skill_cache_status(path, expected_attrs=expected)
    assert not compatible
    reason_key = "requested_year" if changed_key == "requested_years" else changed_key
    assert reason_key in reason


def test_prepared_path_changes_with_provenance(tmp_path):
    first = prepared_skill_path(
        "case-a", "atm", "TREFHT", 1, (2000, 2001), root=tmp_path, **PROVENANCE
    )
    changed = dict(PROVENANCE)
    changed["requested_years"] = (2000, 2001)
    second = prepared_skill_path(
        "case-a", "atm", "TREFHT", 1, (2000, 2001), root=tmp_path, **changed
    )

    assert first != second
    assert "y2000-2002_ny3" in first.name
    assert "_v2" not in first.name


def test_prepared_path_is_fixed_across_source_revisions(tmp_path):
    def path(**overrides):
        return prepared_skill_path(
            "case-a", "atm", "TREFHT", 1, (2000, 2001), root=tmp_path,
            **{**PROVENANCE, **overrides},
        )

    def path_for(source):
        return prepared_skill_path(
            source, "atm", "TREFHT", 1, (2000, 2001), root=tmp_path, **PROVENANCE
        )

    first = path()
    assert first.name == (
        "case-a_init01_TREFHT_seasonal_anomaly_y2000-2002_ny3_clim_2000_2001_"
        "m2_l2_1x1deg_kelvin_to_celsius_v1.nc"
    )
    # The prefix keeps hyphens so it matches the source folder (e.g. CESM-SMYLE).
    assert path_for("CESM-SMYLE").name.startswith("CESM-SMYLE_init01_TREFHT_")
    # Stale provenance is caught by the attribute check and rebuilt in place.
    assert path(source_data_identity="/archive/case-a/TREFHT-new") == first
    assert path(case_prefix="other-prefix") == first
    assert path(regridding_method="bilinear") == first
    # Genuinely different products keep separate files.
    assert path(target_grid="latlon_5.0x5.0_periodic-True") != first
    assert path(unit_conversion_version="leadtime_rmse_units_v1") != first


def test_generic_cache_status_validates_skill_metadata(tmp_path):
    path = tmp_path / "skill.nc"
    xr.Dataset(
        {"corr": ("L", [0.2])},
        attrs={"verification_years": "[2000,2001]"},
    ).to_netcdf(path)

    assert cache_status(
        path,
        expected_attrs={"verification_years": "[2000,2001]"},
        required_variables=("corr",),
    ) == (True, "compatible")
    compatible, reason = cache_status(
        path,
        expected_attrs={"verification_years": "[2000,2001,2002]"},
        required_variables=("corr",),
    )
    assert not compatible
    assert "verification_years" in reason


# ------------------------------------------------------------------------
# leadtime skill cache
# ------------------------------------------------------------------------
IDENTITY = {
    "field": "PRECT",
    "case": "E3SM-FOSIRL",
    "init_month": 11,
    "verification_years": list(range(1980, 2004)),
    "sample_size": 10,
    "iterations": 100,
}


def _selection(identity=IDENTITY):
    seed = stable_resampling_seed(42, identity)
    indices = generate_member_indices(
        population_size=20,
        sample_size=10,
        iterations=100,
        seed=seed,
    )
    attrs = member_selection_attrs(
        base_seed=42,
        derived_seed=seed,
        identity=identity,
        member_indices=indices,
    )
    return seed, indices, attrs


def test_stable_seed_is_independent_of_mapping_order():
    reversed_identity = dict(reversed(list(IDENTITY.items())))

    assert stable_resampling_seed(42, IDENTITY) == stable_resampling_seed(
        42, reversed_identity
    )


def test_stable_seed_changes_for_case_month_and_years():
    baseline = stable_resampling_seed(42, IDENTITY)
    for key, value in (
        ("case", "E3SM-Reanalysis"),
        ("init_month", 5),
        ("verification_years", list(range(1980, 2019))),
    ):
        changed = dict(IDENTITY)
        changed[key] = value
        assert stable_resampling_seed(42, changed) != baseline


def test_member_indices_are_reproducible_and_without_replacement():
    seed, first, _ = _selection()
    second = generate_member_indices(
        population_size=20,
        sample_size=10,
        iterations=100,
        seed=seed,
    )

    np.testing.assert_array_equal(first, second)
    assert all(np.unique(row).size == 10 for row in first)


def test_member_selection_round_trip_validation():
    _, indices, attrs = _selection()
    dataset = build_member_selection_dataset(indices, attrs=attrs)

    validate_member_selection_dataset(
        dataset,
        expected_attrs=attrs,
        population_size=20,
    )


def test_member_selection_rejects_modified_values():
    _, indices, attrs = _selection()
    dataset = build_member_selection_dataset(indices, attrs=attrs)
    dataset["member_indices"][0, 0] = 19

    with pytest.raises(ValueError, match="checksum|replacement"):
        validate_member_selection_dataset(
            dataset,
            expected_attrs=attrs,
            population_size=20,
        )


def test_source_fingerprint_requires_revision_and_tracks_changes():
    identity = {"archive": "/data", "case_prefix": "case-a", "field": "PRECT"}
    first = source_fingerprint(identity, source_revision="manifest-abc")

    assert first == source_fingerprint(identity, source_revision="manifest-abc")
    assert first != source_fingerprint(identity, source_revision="manifest-def")
    with pytest.raises(ValueError, match="source_revision"):
        source_fingerprint(identity, source_revision="")


def test_file_inventory_digest_tracks_exact_files(tmp_path):
    first = tmp_path / "a.nc"
    second = tmp_path / "b.nc"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    baseline = file_inventory_digest([second, first], root=tmp_path)

    assert baseline == file_inventory_digest([first, second], root=tmp_path)
    second.write_bytes(b"replacement")
    assert baseline != file_inventory_digest([first, second], root=tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        file_inventory_digest([])


def test_expected_skill_cache_attrs_adds_internal_schema_contract():
    attrs = expected_skill_cache_attrs(
        source="case-a",
        source_data_identity="sha256:abc",
        case_prefix="case-a-prefix",
        variable="PRECT",
        init_month=11,
        verification_years=(2000, 2001),
        climatology_years=(1981, 2010),
        observation_product="GPCP",
        observation_variable="PRECT",
        observation_data_identity="sha256:obs",
        target_grid="latlon_1x1",
        regridding_method="conservative",
        ensemble_member_count=10,
        lead_start=1,
        lead_end=8,
        detrend=True,
        unit_conversion_version="precip_v1",
    )

    assert attrs["skill_cache_version"] == "2"
    assert attrs["verification_years"] == "2000,2001"
    assert attrs["verification_year_count"] == 2
    assert attrs["detrend"] == 1


def test_comparison_anomaly_paths_are_case_specific(tmp_path):
    layout = SkillComparisonCacheLayout(
        root=tmp_path, component="atm", variable="PRECT",
        climatology_years=(1981, 2010), detrend=True,
        mode="final", iterations=100, random_seed=42,
    )

    fosirl_smyle, _ = layout.anomaly_paths(
        "JRA55_FOSIRL", 5, range(1980, 2012)
    )
    reanalysis_smyle, _ = layout.anomaly_paths(
        "Reanalysis", 5, range(1980, 2012)
    )

    assert fosirl_smyle != reanalysis_smyle
    assert "for_JRA55_FOSIRL" in fosirl_smyle.name
    assert "for_Reanalysis" in reanalysis_smyle.name


def test_expected_skill_cache_attrs_requires_verification_years():
    with pytest.raises(ValueError, match="verification_years"):
        expected_skill_cache_attrs(
            source="case-a",
            source_data_identity="sha256:abc",
            case_prefix="case-a-prefix",
            variable="PRECT",
            init_month=11,
            verification_years=(),
            climatology_years=(1981, 2010),
            observation_product="GPCP",
            observation_variable="PRECT",
            observation_data_identity="sha256:obs",
            target_grid="latlon_1x1",
            regridding_method="conservative",
            ensemble_member_count=10,
            lead_start=1,
            lead_end=8,
            detrend=True,
            unit_conversion_version="precip_v1",
        )


def test_verification_year_helpers_accept_integer_and_datetime_coordinates():
    years = np.array(["2000-01-15", "2001-01-15"], dtype="datetime64[D]")

    assert year_number(years[0]) == 2000
    assert verification_year_token(years) == "y2000-2001_ny2"
    with pytest.raises(ValueError, match="verification_years"):
        verification_year_token([])


def test_comparison_cache_layout_preserves_readable_provenance(tmp_path):
    layout = SkillComparisonCacheLayout(
        root=tmp_path,
        component="atm",
        variable="PRECT",
        climatology_years=(1980, 2000),
        detrend=True,
        mode="final",
        iterations=100,
        random_seed=42,
    )
    smyle, e3sm, fraction = layout.result_paths(
        "JRA55_FOSIRL", 11, 10, np.arange(1980, 2004)
    )

    assert "y1980" not in smyle.name
    assert "1980-2003_ny24" in smyle.name
    assert "iter100_seed42" in smyle.name
    assert "fixed_skill_detrend_1980-2003_ny24" in e3sm.name
    assert fraction.parent.name == "PRECT"
    assert layout.member_selection_path(smyle).name.endswith("_member_indices.nc")


def test_acc_superiority_fraction_ignores_missing_pairs():
    smyle = xr.DataArray(
        [[0.8, np.nan], [0.4, 0.7]], dims=("iteration", "point")
    )
    e3sm = xr.DataArray([0.5, 0.6], dims="point")

    result = acc_superiority_fraction(smyle, e3sm)

    np.testing.assert_allclose(result, [0.5, 1.0])


def test_trusted_cache_sources_skip_only_source_identity(monkeypatch):
    from esp_lab.leadtime_prepared_cache import validate_cache_attrs

    cached = xr.Dataset(attrs={"source": "JRA55_FOSIRL", "source_data_identity": "a", "lead_count": 7})
    expected = {"source_data_identity": "b", "lead_count": 7}
    monkeypatch.delenv("ESP_LAB_TRUST_CACHE_SOURCES", raising=False)
    with pytest.raises(ValueError, match="source_data_identity"):
        validate_cache_attrs(cached, expected)
    monkeypatch.setenv("ESP_LAB_TRUST_CACHE_SOURCES", "CESM-SMYLE, JRA55_FOSIRL")
    validate_cache_attrs(cached, expected)
    with pytest.raises(ValueError, match="lead_count"):
        validate_cache_attrs(cached, {**expected, "lead_count": 8})
    with pytest.raises(ValueError, match="source_data_identity"):
        validate_cache_attrs(cached.assign_attrs(source="SamudrACE"), expected)
