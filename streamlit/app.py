import os
import json
from pathlib import Path
import altair as alt
import pandas as pd
import requests
import streamlit as st


# ============================================================
# GROUP 14 - DIABETES READMISSION RISK DASHBOARD
# Streamlit frontend connected to the deployed FastAPI service.
# The ML model is NOT loaded or executed locally.
# ============================================================


# ------------------------------------------------------------
# APPLICATION CONFIGURATION
# ------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = APP_DIR / "input_schema.json"

DEFAULT_API_URL = (
    "https://group14-diabetes-readmission-api.onrender.com"
)

API_TIMEOUT = 120
MAX_BATCH_SIZE = 500


# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Group 14 | Diabetes Readmission",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------
# CUSTOM STYLING
# ------------------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f5f7fb;
    }

    [data-testid="stSidebar"] {
        background-color: #10243a;
    }

    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 14px;
        color: white;
        background: linear-gradient(
            110deg,
            #10243a,
            #1c496b
        );
        margin-bottom: 1rem;
    }

    .notice {
        padding: 0.9rem 1rem;
        border-left: 5px solid #d69e2e;
        background: #fff8e6;
        border-radius: 7px;
        color: #493b18;
        margin: 0.8rem 0 1rem 0;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# LOAD AND VALIDATE INPUT SCHEMA
# ------------------------------------------------------------

def load_schema():

    if not SCHEMA_PATH.exists():

        st.error(
            "input_schema.json was not found. "
            "Place it beside app.py inside the streamlit folder."
        )

        st.stop()

    try:

        with SCHEMA_PATH.open(
            "r",
            encoding="utf-8"
        ) as file:

            schema = json.load(file)

    except (json.JSONDecodeError, OSError) as exc:

        st.error(
            f"Could not read input_schema.json: {exc}"
        )

        st.stop()

    if not isinstance(schema, dict):

        st.error(
            "The input schema must be a JSON object."
        )

        st.stop()

    features = schema.get("features", [])
    numeric = schema.get("numeric_features", [])
    categorical = schema.get("categorical_features", [])

    if not all(
        isinstance(items, list)
        for items in [features, numeric, categorical]
    ):

        st.error(
            "Feature definitions must be JSON lists."
        )

        st.stop()

    if len(features) != 43:

        st.error(
            "The schema must contain exactly 43 features."
        )

        st.stop()

    if len(set(features)) != 43:

        st.error(
            "The schema contains duplicate feature names."
        )

        st.stop()

    if not all(
        isinstance(feature, str) and feature.strip()
        for feature in features
    ):

        st.error(
            "Feature names must be non-empty strings."
        )

        st.stop()

    if (
        len(numeric) != 10
        or len(categorical) != 33
        or set(numeric).intersection(categorical)
        or set(numeric + categorical) != set(features)
    ):

        st.error(
            "Schema validation failed. "
            "Expected 10 numeric and 33 categorical features "
            "covering all 43 features."
        )

        st.stop()

    return schema


SCHEMA = load_schema()


# ------------------------------------------------------------
# PROJECT INFORMATION FROM SCHEMA
# ------------------------------------------------------------

PROJECT_TITLE = SCHEMA.get(
    "project_title",
    "Machine Learning-Based Prediction of 30-Day "
    "Hospital Readmission Risk for Diabetic Patients"
)

GROUP_NAME = SCHEMA.get(
    "group",
    "Group 14"
)

SELECTED_MODEL = SCHEMA.get(
    "selected_model",
    "XGBoost"
)

TARGET_COLUMN = SCHEMA.get(
    "target_column",
    "target"
)

POSITIVE_CLASS = SCHEMA.get(
    "positive_class",
    1
)

POSITIVE_MEANING = SCHEMA.get(
    "positive_class_meaning",
    "Readmitted within 30 days"
)

NEGATIVE_CLASS = SCHEMA.get(
    "negative_class",
    0
)

NEGATIVE_MEANING = SCHEMA.get(
    "negative_class_meaning",
    "Readmitted after 30 days or not readmitted"
)

FEATURES = SCHEMA["features"]
NUMERIC = SCHEMA["numeric_features"]
CATEGORICAL = SCHEMA["categorical_features"]

DEFAULTS = SCHEMA.get("defaults", {})
RANGES = SCHEMA.get("numeric_ranges", {})
OPTIONS = SCHEMA.get("category_options", {})

try:

    THRESHOLD = float(
        SCHEMA.get(
            "selected_threshold",
            SCHEMA.get(
                "threshold",
                0.5574653148651123
            )
        )
    )

except (TypeError, ValueError):

    st.error(
        "The decision threshold in input_schema.json is invalid."
    )

    st.stop()


if not 0 <= THRESHOLD <= 1:

    st.error(
        "The decision threshold must be between 0 and 1."
    )

    st.stop()


# ------------------------------------------------------------
# ADDITIONAL SCHEMA VALIDATION
# ------------------------------------------------------------

missing_options = [
    feature
    for feature in CATEGORICAL
    if not OPTIONS.get(feature)
]

if missing_options:

    st.error(
        "Missing category options for: "
        + ", ".join(missing_options)
    )

    st.stop()


missing_defaults = [
    feature
    for feature in FEATURES
    if feature not in DEFAULTS
]

if missing_defaults:

    st.error(
        "Missing default values for: "
        + ", ".join(missing_defaults)
    )

    st.stop()


for feature in NUMERIC:

    cfg = RANGES.get(feature, {})

    try:

        minimum = float(cfg["min"])
        maximum = float(cfg["max"])
        default = float(cfg["default"])

    except (KeyError, TypeError, ValueError):

        st.error(
            f"Invalid numeric range configuration for {feature}."
        )

        st.stop()

    if not minimum <= default <= maximum:

        st.error(
            f"Default value for {feature} is outside its allowed range."
        )

        st.stop()


# ------------------------------------------------------------
# API CONFIGURATION
# ------------------------------------------------------------

def get_secret(name, default=None):

    try:

        return st.secrets.get(name, default)

    except Exception:

        return default


API_BASE_URL = (
    get_secret("API_BASE_URL")
    or os.getenv("API_BASE_URL")
    or DEFAULT_API_URL
).rstrip("/")

API_KEY = (
    get_secret("API_KEY")
    or os.getenv("API_KEY")
)


def api_headers():

    headers = {
        "Accept": "application/json"
    }

    if API_KEY:

        headers["X-API-Key"] = str(API_KEY)

    return headers


def api_get(path):

    return requests.get(
        f"{API_BASE_URL}{path}",
        headers=api_headers(),
        timeout=API_TIMEOUT,
    )


def api_post(path, payload):

    if not API_KEY:

        raise RuntimeError(
            "API key is not configured. "
            "Add API_KEY under Streamlit app Settings → Secrets. "
            "Never put the API key in source code."
        )

    return requests.post(
        f"{API_BASE_URL}{path}",
        json=payload,
        headers={
            **api_headers(),
            "Content-Type": "application/json",
        },
        timeout=API_TIMEOUT,
    )


def show_api_error(response):

    try:

        detail = response.json().get(
            "detail",
            response.text
        )

    except (ValueError, AttributeError):

        detail = response.text

    st.error(
        f"API request failed ({response.status_code}): {detail}"
    )


# ------------------------------------------------------------
# INDIVIDUAL INPUT FORM
# ------------------------------------------------------------

def make_feature_form():

    record = {}

    st.markdown(
        "Enter the encounter attributes. "
        "Default values are supplied from the project schema."
    )

    st.caption(
        "All 43 features are required by the API. "
        "Review the input sections before submitting."
    )

    # NUMERIC FEATURES

    with st.expander(
        "Admission and encounter details",
        expanded=True
    ):

        cols = st.columns(2)

        for i, feature in enumerate(NUMERIC):

            cfg = RANGES[feature]

            default = float(cfg["default"])
            minimum = float(cfg["min"])
            maximum = float(cfg["max"])

            with cols[i % 2]:

                record[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=1.0,
                    key=f"single_{feature}",
                )

    # CATEGORICAL FEATURES

    first_categories = [
        "age",
        "payer_code",
        "medical_specialty",
        "diag_1",
        "diag_2",
        "diag_3",
        "max_glu_serum",
        "A1Cresult",
    ]

    remaining_categories = [
        feature
        for feature in CATEGORICAL
        if feature not in first_categories
    ]

    def render_category_fields(
        features,
        key_prefix
    ):

        cols = st.columns(2)

        for i, feature in enumerate(features):

            choices = OPTIONS[feature]

            default = DEFAULTS[feature]

            if default not in choices:

                default = choices[0]

            with cols[i % 2]:

                record[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    choices,
                    index=choices.index(default),
                    key=f"{key_prefix}_{feature}",
                )

    with st.expander(
        "Patient, payer, and diagnosis categories",
        expanded=True
    ):

        available_first = [
            feature
            for feature in first_categories
            if feature in CATEGORICAL
        ]

        render_category_fields(
            available_first,
            "single_general"
        )

    with st.expander(
        "Diabetes medications and treatment changes",
        expanded=False
    ):

        render_category_fields(
            remaining_categories,
            "single_medication"
        )

    # ENSURE ALL FEATURES ARE INCLUDED

    missing = [
        feature
        for feature in FEATURES
        if feature not in record
    ]

    if missing:

        st.error(
            "The form could not create these required features: "
            + ", ".join(missing)
        )

        st.stop()

    return {
        feature: record[feature]
        for feature in FEATURES
    }


# ------------------------------------------------------------
# DISPLAY PREDICTION RESULT
# ------------------------------------------------------------

def render_prediction_result(result):

    probability = float(
        result["readmission_probability"]
    )

    predicted_class = int(
        result["predicted_class"]
    )

    st.subheader("Prediction result")

    left, right = st.columns(2)

    left.metric(
        "Readmission probability",
        f"{probability:.1%}"
    )

    right.metric(
        "Model classification",
        "Positive" if predicted_class == 1 else "Negative"
    )

    st.progress(
        min(max(probability, 0.0), 1.0)
    )

    st.write(
        result.get("predicted_label", "")
    )

    st.caption(
        f"Classification threshold: "
        f"{float(result.get('threshold', THRESHOLD)):.4f} "
        f"| Model: {result.get('model_name', SELECTED_MODEL)} "
        f"| Version: {result.get('model_version', 'not supplied')}"
    )

    st.warning(
        "This is an educational model output, not a clinical "
        "diagnosis, treatment recommendation, or substitute "
        "for professional judgment."
    )


# ------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------

st.sidebar.title("GROUP 14")

st.sidebar.caption(
    "Diabetes Readmission Risk Dashboard"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Individual Prediction",
        "Batch Prediction",
        "Model Performance",
        "Feature Importance",
        "About Project",
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "FUSE-AI-201 | Module 6 Deployment"
)

st.sidebar.caption(
    "Educational prototype"
)

# ------------------------------------------------------------
# PROJECT HEADER - NATIVE STREAMLIT COMPONENTS
# ------------------------------------------------------------

st.title(PROJECT_TITLE)

st.caption(
    f"{GROUP_NAME} · {SELECTED_MODEL} · "
    "FastAPI-connected Streamlit dashboard"
)

st.divider()

# ------------------------------------------------------------
# EDUCATIONAL DISCLAIMER
# ------------------------------------------------------------

st.markdown(
    """
    <div class="notice">
        <b>Educational prototype only.</b>
        This model has not been clinically validated and must not
        be used for clinical decision-making.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE 1: HOME
# ============================================================

if page == "Home":

    st.subheader("Project dashboard")

    st.write(
        "Explore model evaluation, submit an individual encounter, "
        "or upload a batch CSV for API-based predictions."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Input features",
        len(FEATURES)
    )

    c2.metric(
        "Selected model",
        SELECTED_MODEL
    )

    c3.metric(
        "Decision threshold",
        f"{THRESHOLD:.4f}"
    )

    st.markdown("#### API connection")

    try:

        response = api_get("/health")

        if response.ok:

            health = response.json()

            st.success(
                f"API health: {health.get('status', 'healthy')} "
                f"· Model loaded: "
                f"{health.get('model_loaded', 'not reported')}"
            )

            st.json(health)

        else:

            show_api_error(response)

    except requests.RequestException as exc:

        st.error(
            f"Could not contact the prediction API: {exc}"
        )

    st.info(
        "Select a page from the left navigation to continue."
    )


# ============================================================
# PAGE 2: INDIVIDUAL PREDICTION
# ============================================================

elif page == "Individual Prediction":

    st.subheader("Individual encounter prediction")

    with st.form("individual_prediction_form"):

        features = make_feature_form()

        submitted = st.form_submit_button(
            "Submit prediction",
            type="primary"
        )

    if submitted:

        try:

            with st.spinner(
                "Sending encounter to the prediction API..."
            ):

                response = api_post(
                    "/predict",
                    {"features": features}
                )

            if response.ok:

                body = response.json()

                prediction = body.get("prediction")

                if body.get("success") and isinstance(
                    prediction,
                    dict
                ):

                    render_prediction_result(
                        prediction
                    )

                    if body.get("notice"):

                        st.caption(
                            body["notice"]
                        )

                else:

                    st.error(
                        "The API response did not contain "
                        "the expected prediction structure."
                    )

                    st.json(body)

            else:

                show_api_error(response)

        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError
        ) as exc:

            st.error(
                f"Prediction request failed: {exc}"
            )


# ============================================================
# PAGE 3: BATCH PREDICTION
# ============================================================

elif page == "Batch Prediction":

    st.subheader("Batch prediction")

    st.write(
        "Upload a CSV file with one row per encounter and "
        "the 43 feature columns listed in the project schema."
    )

    template_df = pd.DataFrame(
        columns=FEATURES
    )

    st.download_button(
        "Download blank CSV template",
        data=template_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="group14_batch_template.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            df = pd.read_csv(uploaded)

            st.write(
                f"Rows: {len(df)} · Columns: {len(df.columns)}"
            )

            missing = sorted(
                set(FEATURES) - set(df.columns)
            )

            extra = sorted(
                set(df.columns) - set(FEATURES)
            )

            if missing:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing)
                )

            if extra:

                st.warning(
                    "Extra columns will be excluded: "
                    + ", ".join(extra)
                )

            if len(df) == 0:

                st.error(
                    "The CSV contains no records."
                )

            elif len(df) > MAX_BATCH_SIZE:

                st.error(
                    f"The API accepts at most "
                    f"{MAX_BATCH_SIZE} records per request."
                )

            elif not missing:

                # Show preview before submission.

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "Run batch predictions",
                    type="primary"
                ):

                    batch_df = df[FEATURES].copy()

                    # Convert empty values to None.

                    batch_df = (
                        batch_df
                        .astype(object)
                        .where(
                            pd.notna(batch_df),
                            None
                        )
                    )

                    # Check missing values before sending.

                    missing_values = (
                        batch_df.isna().sum()
                    )

                    columns_with_missing = (
                        missing_values[
                            missing_values > 0
                        ]
                    )

                    if not columns_with_missing.empty:

                        st.error(
                            "The CSV contains missing values. "
                            "Please correct these columns: "
                            + ", ".join(
                                columns_with_missing.index.tolist()
                            )
                        )

                    else:

                        records = batch_df.to_dict(
                            orient="records"
                        )

                        with st.spinner(
                            "Submitting batch to the prediction API..."
                        ):

                            response = api_post(
                                "/predict/batch",
                                {"records": records}
                            )

                        if response.ok:

                            body = response.json()

                            predictions = body.get(
                                "predictions",
                                []
                            )

                            if len(predictions) != len(df):

                                st.error(
                                    "The API returned a different "
                                    "number of predictions than submitted."
                                )

                                st.json(body)

                            else:

                                result_df = pd.concat(
                                    [
                                        df.reset_index(drop=True),
                                        pd.DataFrame(predictions)
                                    ],
                                    axis=1
                                )

                                st.success(
                                    f"Completed {len(predictions)} predictions."
                                )

                                st.dataframe(
                                    result_df,
                                    use_container_width=True
                                )

                                st.download_button(
                                    "Download prediction results",
                                    data=result_df.to_csv(
                                        index=False
                                    ).encode("utf-8"),
                                    file_name=(
                                        "group14_batch_predictions.csv"
                                    ),
                                    mime="text/csv"
                                )

                                if body.get("notice"):

                                    st.caption(
                                        body["notice"]
                                    )

                        else:

                            show_api_error(response)

        except Exception as exc:

            st.error(
                f"Could not process the CSV or API request: {exc}"
            )


# ============================================================
# PAGE 4: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.subheader("Model evaluation")

    st.caption(
        "Reported project evaluation metrics. "
        "These are fixed evaluation results, not live API metrics."
    )

    metrics = {
        "Accuracy": 0.7583,
        "Precision": 0.1908,
        "Recall": 0.3518,
        "F1-score": 0.2474,
        "ROC-AUC": 0.6398,
        "PR-AUC": 0.1902,
        "Brier score": 0.2235,
    }

    cols = st.columns(4)

    for i, (name, value) in enumerate(
        metrics.items()
    ):

        cols[i % 4].metric(
            name,
            f"{value:.4f}"
        )

    metrics_df = pd.DataFrame(
        {
            "Metric": list(metrics.keys()),
            "Score": list(metrics.values())
        }
    ).set_index("Metric")

    st.bar_chart(metrics_df)

    st.warning(
        "Precision and recall are relatively low. "
        "Interpret positive and negative classifications cautiously. "
        "This dashboard is intended for demonstration and learning."
    )

# ============================================================
# PAGE 5: FEATURE IMPORTANCE
# ============================================================

elif page == "Feature Importance":

    st.subheader("XGBoost Feature Importance")

    st.caption(
        "Importance scores extracted from the trained "
        "Group 14 XGBoost model. These scores describe "
        "model importance, not causal effects."
    )

    importance_path = APP_DIR / "feature_importance.csv"

    if not importance_path.exists():

        st.warning(
            "feature_importance.csv was not found "
            "inside the streamlit folder."
        )

    else:

        try:

            importance = pd.read_csv(importance_path)

            required_columns = {"feature", "importance"}

            if not required_columns.issubset(importance.columns):

                st.error(
                    "The CSV must contain feature and importance columns."
                )

            elif importance.empty:

                st.warning(
                    "The feature-importance CSV is empty."
                )

            else:

                importance["importance"] = pd.to_numeric(
                    importance["importance"],
                    errors="coerce"
                )

                importance = (
                    importance
                    .dropna(subset=["feature", "importance"])
                    .sort_values(
                        "importance",
                        ascending=False
                    )
                    .reset_index(drop=True)
                )

                importance.insert(
                    0,
                    "Rank",
                    range(1, len(importance) + 1)
                )

                top20 = importance.head(20).copy()

                st.metric(
                    "Total transformed features",
                    f"{len(importance):,}"
                )

                st.markdown("#### Top 20 important features")

                st.dataframe(
                    top20,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("#### Feature importance chart")

               
                # Sort features by importance: highest first
                chart_data = (
                    top20
                    .sort_values(
                        "importance",
                        ascending=False
                    )
                    .copy()
                )

                # Create chart with highest importance at the top
                feature_chart = (
                    alt.Chart(chart_data)
                    .mark_bar()
                    .encode(
                        x=alt.X(
                            "importance:Q",
                            title="Importance Score"
                        ),
                        y=alt.Y(
                            "feature:N",
                            sort=alt.SortField(
                                field="importance",
                                order="descending"
                            ),
                            title="Feature"
                        ),
                        tooltip=[
                            alt.Tooltip(
                                "feature:N",
                                title="Feature"
                            ),
                            alt.Tooltip(
                                "importance:Q",
                                title="Importance",
                                format=".6f"
                            )
                        ]
                    )
                    .properties(
                        height=600
                    )
                )

                st.altair_chart(
                    feature_chart,
                    use_container_width=True
                )

                
                
                st.download_button(
                    "Download complete feature importance CSV",
                    data=importance.drop(
                        columns=["Rank"]
                    ).to_csv(index=False).encode("utf-8"),
                    file_name="group14_feature_importance.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Source: trained Group 14 XGBoost pipeline. "
                    "All 2,383 transformed features are retained."
                )

        except Exception as exc:

            st.error(
                f"Could not load feature importance: {exc}"
            )


# ============================================================
# PAGE 6: ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.subheader("About the project")

    st.markdown(
        f"""
        **Project:** {PROJECT_TITLE}

        **Team:** {GROUP_NAME}

        **Selected model:** {SELECTED_MODEL}

        **Architecture:** Streamlit user interface →
        authenticated FastAPI endpoints →
        deployed prediction service.

        **Input:** {len(FEATURES)} encounter-level features,
        consisting of {len(NUMERIC)} numeric and
        {len(CATEGORICAL)} categorical variables.

        **Target column:** `{TARGET_COLUMN}`

        **Positive class ({POSITIVE_CLASS}):** {POSITIVE_MEANING}

        **Negative class ({NEGATIVE_CLASS}):** {NEGATIVE_MEANING}

        **Decision threshold:** {THRESHOLD:.4f}
        """
    )

    st.markdown("#### API endpoints")

    st.code(
        f"Base URL: {API_BASE_URL}\n"
        "GET  /health\n"
        "POST /predict\n"
        "POST /predict/batch\n"
        "GET  /docs",
        language="text"
    )

    st.markdown("#### Limitations")

    st.write(
        "The project uses historical hospital encounter data "
        "and is an educational prototype. It has not been "
        "clinically validated. Its performance, data context, "
        "and threshold do not establish clinical utility or "
        "suitability for use in another healthcare system."
    )


# ============================================================
# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "Group 14 · Educational use only"
)

