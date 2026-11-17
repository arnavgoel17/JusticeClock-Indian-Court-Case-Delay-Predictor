"""Project settings and the canonical schema used by the pipeline."""

from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
APP_DATA_DIR = DATA_DIR / "app"
APP_SUMMARY_PATH = APP_DATA_DIR / "app_summary.json"
DISTRICT_SURVIVAL_PATH = APP_DATA_DIR / "district_survival.parquet"
OVERALL_SURVIVAL_PATH = APP_DATA_DIR / "overall_survival.parquet"
WORKLOAD_PROFILES_PATH = APP_DATA_DIR / "workload_profiles.parquet"
RAJASTHAN_GEOJSON_PATH = APP_DATA_DIR / "rajasthan_districts.geojson"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
SAMPLE_DATA_PATH = SAMPLE_DATA_DIR / "synthetic_cases.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = REPORTS_DIR / "metrics.json"
BEST_MODEL_PATH = MODELS_DIR / "best_survival_model.joblib"
XGBOOST_EXPLANATION_MODEL_PATH = MODELS_DIR / "xgboost_aft_explanation_model.joblib"
COX_HAZARD_RATIOS_PATH = REPORTS_DIR / "cox_hazard_ratios.csv"
COX_ASSUMPTIONS_PATH = REPORTS_DIR / "cox_ph_assumption_check.txt"
SHAP_IMPORTANCE_PATH = REPORTS_DIR / "shap_importance.csv"
SHAP_EXPLANATIONS_PATH = REPORTS_DIR / "shap_explanations.json"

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
