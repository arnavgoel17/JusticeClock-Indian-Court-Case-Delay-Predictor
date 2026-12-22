"""Tests for centralized path configuration."""

from pathlib import Path

from justiceclock.config import PathSettings, load_path_settings


def test_load_path_settings_uses_project_defaults(
    monkeypatch,
    tmp_path: Path,
) -> None:
    for variable in (
        "JUSTICECLOCK_DATA_DIR",
        "JUSTICECLOCK_REPORTS_DIR",
        "JUSTICECLOCK_MODELS_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)

    settings = load_path_settings(project_root=tmp_path)

    assert settings == PathSettings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        models_dir=tmp_path / "models",
    )
    assert settings.app_data_dir == tmp_path / "data" / "app"
    assert settings.metrics_path == tmp_path / "reports" / "metrics.json"


def test_load_path_settings_honors_environment_overrides(
    monkeypatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "custom_data"
    reports_dir = tmp_path / "custom_reports"
    models_dir = tmp_path / "custom_models"
    monkeypatch.setenv("JUSTICECLOCK_DATA_DIR", str(data_dir))
    monkeypatch.setenv("JUSTICECLOCK_REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("JUSTICECLOCK_MODELS_DIR", str(models_dir))

    settings = load_path_settings(project_root=tmp_path)

    assert settings.data_dir == data_dir
    assert settings.reports_dir == reports_dir
    assert settings.models_dir == models_dir
    assert settings.synthetic_dataset_path == (
        data_dir / "processed" / "synthetic_rajasthan_cases_2010_2012.parquet"
    )
