"""Centralized project settings, artifact paths, and the canonical schema.

Artifact directories can be redirected with the optional environment variables
``JUSTICECLOCK_DATA_DIR``, ``JUSTICECLOCK_REPORTS_DIR``, and
``JUSTICECLOCK_MODELS_DIR``. Other modules import paths from here instead of
hardcoding file locations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PathSettings:
    """Resolved directories and artifact paths used across the project."""

    project_root: Path
    data_dir: Path
    reports_dir: Path
    models_dir: Path

    @property
    def raw_data_dir(self) -> Path:
        """Directory for downloaded source case files."""
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """Directory for cleaned Parquet datasets."""
        return self.data_dir / "processed"

    @property
    def app_data_dir(self) -> Path:
        """Directory for compact files consumed by the Streamlit app."""
        return self.data_dir / "app"

    @property
    def sample_data_dir(self) -> Path:
        """Directory for the committed synthetic sample dataset."""
        return self.data_dir / "sample"

    @property
    def figures_dir(self) -> Path:
        """Directory for generated EDA figures."""
        return self.reports_dir / "figures"

    @property
    def app_summary_path(self) -> Path:
        """JSON summary written for the app."""
        return self.app_data_dir / "app_summary.json"

    @property
    def district_survival_path(self) -> Path:
        """Precomputed district survival curves."""
        return self.app_data_dir / "district_survival.parquet"

    @property
    def overall_survival_path(self) -> Path:
        """Precomputed overall survival curves."""
        return self.app_data_dir / "overall_survival.parquet"

    @property
    def workload_profiles_path(self) -> Path:
        """Precomputed monthly workload profiles."""
        return self.app_data_dir / "workload_profiles.parquet"

    @property
    def rajasthan_geojson_path(self) -> Path:
        """Optional Rajasthan district boundary file."""
        return self.app_data_dir / "rajasthan_districts.geojson"

    @property
    def sample_data_path(self) -> Path:
        """Synthetic sample CSV committed for local development."""
        return self.sample_data_dir / "synthetic_cases.csv"

    @property
    def synthetic_dataset_path(self) -> Path:
        """Processed synthetic dataset path."""
        return self.processed_data_dir / "synthetic_rajasthan_cases_2010_2012.parquet"

    @property
    def real_dataset_path(self) -> Path:
        """Processed real dataset path."""
        return self.processed_data_dir / "rajasthan_cases_2010_2012.parquet"

    @property
    def metrics_path(self) -> Path:
        """Training metrics JSON path."""
        return self.reports_dir / "metrics.json"

    @property
    def best_model_path(self) -> Path:
        """Serialized best-model bundle path."""
        return self.models_dir / "best_survival_model.joblib"

    @property
    def xgboost_explanation_model_path(self) -> Path:
        """Serialized XGBoost explanation-model bundle path."""
        return self.models_dir / "xgboost_aft_explanation_model.joblib"

    @property
    def cox_hazard_ratios_path(self) -> Path:
        """Cox hazard-ratio table path."""
        return self.reports_dir / "cox_hazard_ratios.csv"

    @property
    def cox_assumptions_path(self) -> Path:
        """Cox proportional-hazards check report path."""
        return self.reports_dir / "cox_ph_assumption_check.txt"

    @property
    def shap_importance_path(self) -> Path:
        """Global SHAP importance table path."""
        return self.reports_dir / "shap_importance.csv"

    @property
    def shap_explanations_path(self) -> Path:
        """Plain-language SHAP explanations JSON path."""
        return self.reports_dir / "shap_explanations.json"


def load_path_settings(
    *,
    project_root: Path = PROJECT_ROOT,
    data_dir: Path | None = None,
    reports_dir: Path | None = None,
    models_dir: Path | None = None,
) -> PathSettings:
    """Resolve artifact directories, honoring optional environment overrides."""

    def _resolve(override: Path | None, env_name: str, default: Path) -> Path:
        if override is not None:
            return Path(override)
        env_value = os.environ.get(env_name)
        return Path(env_value).expanduser() if env_value else default

    return PathSettings(
        project_root=project_root,
        data_dir=_resolve(data_dir, "JUSTICECLOCK_DATA_DIR", project_root / "data"),
        reports_dir=_resolve(
            reports_dir, "JUSTICECLOCK_REPORTS_DIR", project_root / "reports"
        ),
        models_dir=_resolve(
            models_dir, "JUSTICECLOCK_MODELS_DIR", project_root / "models"
        ),
    )


PATH_SETTINGS = load_path_settings()
DATA_DIR = PATH_SETTINGS.data_dir
RAW_DATA_DIR = PATH_SETTINGS.raw_data_dir
PROCESSED_DATA_DIR = PATH_SETTINGS.processed_data_dir
APP_DATA_DIR = PATH_SETTINGS.app_data_dir
APP_SUMMARY_PATH = PATH_SETTINGS.app_summary_path
DISTRICT_SURVIVAL_PATH = PATH_SETTINGS.district_survival_path
OVERALL_SURVIVAL_PATH = PATH_SETTINGS.overall_survival_path
WORKLOAD_PROFILES_PATH = PATH_SETTINGS.workload_profiles_path
RAJASTHAN_GEOJSON_PATH = PATH_SETTINGS.rajasthan_geojson_path
SAMPLE_DATA_DIR = PATH_SETTINGS.sample_data_dir
SAMPLE_DATA_PATH = PATH_SETTINGS.sample_data_path
SYNTHETIC_DATASET_PATH = PATH_SETTINGS.synthetic_dataset_path
REAL_DATASET_PATH = PATH_SETTINGS.real_dataset_path
REPORTS_DIR = PATH_SETTINGS.reports_dir
FIGURES_DIR = PATH_SETTINGS.figures_dir
MODELS_DIR = PATH_SETTINGS.models_dir
METRICS_PATH = PATH_SETTINGS.metrics_path
BEST_MODEL_PATH = PATH_SETTINGS.best_model_path
XGBOOST_EXPLANATION_MODEL_PATH = PATH_SETTINGS.xgboost_explanation_model_path
COX_HAZARD_RATIOS_PATH = PATH_SETTINGS.cox_hazard_ratios_path
COX_ASSUMPTIONS_PATH = PATH_SETTINGS.cox_assumptions_path
SHAP_IMPORTANCE_PATH = PATH_SETTINGS.shap_importance_path
SHAP_EXPLANATIONS_PATH = PATH_SETTINGS.shap_explanations_path

# Time grid used by the app and local case-level explanations.
APP_TIME_GRID_START_DAYS = 1.0
APP_TIME_GRID_END_DAYS = 3652.0
APP_TIME_GRID_POINTS = 121
APP_EXPLANATION_TOP_N = 6

TARGET_STATE = "Rajasthan"
# Set from the inspected state lookup; do not guess the source dataset's code.
TARGET_STATE_CODE: str | None = None
SYNTHETIC_STATE_CODE = "SYNTHETIC_RJ"
FILING_YEAR_START = 2010
FILING_YEAR_END = 2012
DATASET_END_DATE = date(2018, 12, 31)
SOURCE_DATE_FORMAT: str | None = None
SYNTHETIC_DATE_FORMAT = "%Y-%m-%d"

SAMPLE_ROW_COUNT = 20_000
SAMPLE_PENDING_FRACTION = 0.30
SAMPLE_RANDOM_SEED = 42

# These are JusticeClock's normalized output names, not claims about source columns.
CASE_ID = "case_id"
STATE = "state"
STATE_CODE = "state_code"
DISTRICT = "district"
COURT_TYPE = "court_type"
COURT_ID = "court_id"
CASE_NATURE = "case_nature"
CASE_TYPE = "case_type"
ACT_SECTION_TEXT = "act_section_text"
ACT_SECTION_CATEGORY = "act_section_category"
FILING_DATE = "filing_date"
DECISION_DATE = "decision_date"
EVENT = "event"
DURATION_DAYS = "duration_days"
FILING_YEAR = "filing_year"
FILING_MONTH = "filing_month"
PETITIONER_GENDER = "petitioner_gender"
RESPONDENT_GENDER = "respondent_gender"
COURT_WORKLOAD_AT_FILING = "court_workload_at_filing"
PETITIONER_FEMALE = "petitioner_female"
RESPONDENT_FEMALE = "respondent_female"
CASE_COUNT = "case_count"
PENDING_RATE = "pending_rate"
KM_MEDIAN_DAYS = "km_median_days"
CURVE_TIME_DAYS = "time_days"
SURVIVAL_PROBABILITY = "survival_probability"
PRIOR_CASE_COUNT = "prior_case_count"
ACTIVE_COURT_COUNT = "active_court_count"
RAW_FILING_DATE_VALUE = "_raw_filing_date_value"
RAW_DECISION_DATE_VALUE = "_raw_decision_date_value"
CASES_FILED_ON_DATE = "_cases_filed_on_date"
CUMULATIVE_CASES = "_cumulative_cases"

CANONICAL_COLUMNS = (
    CASE_ID,
    STATE,
    STATE_CODE,
    DISTRICT,
    COURT_ID,
    COURT_TYPE,
    CASE_NATURE,
    CASE_TYPE,
    ACT_SECTION_TEXT,
    ACT_SECTION_CATEGORY,
    FILING_DATE,
    DECISION_DATE,
    EVENT,
    DURATION_DAYS,
    FILING_YEAR,
    FILING_MONTH,
    PETITIONER_GENDER,
    RESPONDENT_GENDER,
)

FEATURE_COLUMNS = (
    COURT_WORKLOAD_AT_FILING,
    PETITIONER_FEMALE,
    RESPONDENT_FEMALE,
)
CATEGORICAL_FEATURES = (
    CASE_NATURE,
    CASE_TYPE,
    ACT_SECTION_CATEGORY,
    COURT_TYPE,
    DISTRICT,
)
NUMERIC_FEATURES = (
    FILING_YEAR,
    FILING_MONTH,
    COURT_WORKLOAD_AT_FILING,
    PETITIONER_FEMALE,
    RESPONDENT_FEMALE,
)
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CALIBRATION_HORIZONS_YEARS = (1, 2, 3)
DEFAULT_TEST_START_YEAR: int | None = None
RANDOM_SEED = 42

# Fill source-column values only after inspecting the downloaded files.
RAW_CASE_COLUMN_MAP: dict[str, str | None] = {
    CASE_ID: None,
    STATE_CODE: None,
    DISTRICT: None,
    COURT_ID: None,
    COURT_TYPE: None,
    CASE_NATURE: None,
    CASE_TYPE: None,
    ACT_SECTION_TEXT: None,
    FILING_DATE: None,
    DECISION_DATE: None,
    PETITIONER_GENDER: None,
    RESPONDENT_GENDER: None,
}

# Lookup-table source column names are intentionally unset until file inspection.
RAW_LOOKUP_COLUMN_MAP: dict[str, dict[str, str | None]] = {
    "state": {"key": None, "label": None},
    "district": {"key": None, "label": None},
    "court": {"key": None, "label": None},
    "case_type": {"key": None, "label": None},
    "disposition": {"key": None, "label": None},
    "acts_sections": {"key": None, "label": None},
}

RAJASTHAN_DISTRICTS = (
    "Ajmer",
    "Alwar",
    "Banswara",
    "Baran",
    "Barmer",
    "Bharatpur",
    "Bhilwara",
    "Bikaner",
    "Bundi",
    "Chittorgarh",
    "Churu",
    "Dausa",
    "Dholpur",
    "Dungarpur",
    "Ganganagar",
    "Hanumangarh",
    "Jaipur",
    "Jaisalmer",
    "Jalore",
    "Jhalawar",
    "Jhunjhunu",
    "Jodhpur",
    "Karauli",
    "Kota",
    "Nagaur",
    "Pali",
    "Pratapgarh",
    "Rajsamand",
    "Sawai Madhopur",
    "Sikar",
    "Sirohi",
    "Tonk",
    "Udaipur",
)

CIVIL = "civil"
CRIMINAL = "criminal"
CASE_NATURES = (CIVIL, CRIMINAL)

ACT_CATEGORY_CIVIL_PROCEDURE = "Civil procedure"
ACT_CATEGORY_PROPERTY = "Property"
ACT_CATEGORY_FAMILY_LAW = "Family law"
ACT_CATEGORY_CRIMINAL_LAW = "Criminal law"
ACT_CATEGORY_TRAFFIC = "Traffic"
ACT_CATEGORY_UNKNOWN = "Unknown"
ALL_GROUPS = "All"
ACT_SECTION_RULES = (
    (ACT_CATEGORY_TRAFFIC, r"motor vehicles?|motor vehicle|mv act|traffic"),
    (
        ACT_CATEGORY_FAMILY_LAW,
        r"family|marriage|matrimonial|maintenance|domestic violence",
    ),
    (ACT_CATEGORY_PROPERTY, r"property|land|rent|registration act"),
    (
        ACT_CATEGORY_CIVIL_PROCEDURE,
        r"civil procedure|code of civil procedure|\bcpc\b",
    ),
    (
        ACT_CATEGORY_CRIMINAL_LAW,
        r"criminal|indian penal code|\bipc\b|\bcrpc\b|bharatiya nyaya",
    ),
)
FEMALE_GENDER_VALUES = ("female", "f", "woman")
MALE_GENDER_VALUES = ("male", "m", "man")
