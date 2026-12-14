import os
import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# ------------------------------------------------------------
# Group 14 Diabetes Readmission Dashboard
# Streamlit frontend for the existing FastAPI prediction API.
# This app does not load or run the ML model locally.
# ------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = APP_DIR / "input_schema.json"

DEFAULT_API_URL = "https://group14-diabetes-readmission-api.onrender.com"
API_TIMEOUT = 120
MAX_BATCH_SIZE = 500

st.set_page_config(
    page_title="Group 14 | Diabetes Readmission",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #f5f7fb; }
    [data-testid="stSidebar"] { background-color: #10243a; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 14px;
        color: white;
        background: linear-gradient(110deg, #10243a, #1c496b);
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


def load_schema():
    if not SCHEMA_PATH.exists():
        st.error(
            "input_schema.json was not found. Add it beside app.py "
            "inside the streamlit/ folder in GitHub."
        )
        st.stop()
    with SCHEMA_PATH.open("r", encoding="utf-8") as f:
        schema = json.load(f)

    features = schema.get("features", [])
    numeric = schema.get("numeric_features", [])
    categorical = schema.get("categorical_features", [])

    if len(features) != 43 or len(set(features)) != 43:
        st.error("The input schema must define exactly 43 unique features.")
        st.stop()
    if set(numeric).intersection(categorical) or set(numeric + categorical) != set(features):
        st.error("Numeric and categorical feature definitions do not match features.")
        st.stop()
    return schema


SCHEMA = load_schema()
FEATURES = SCHEMA["features"]
NUMERIC = SCHEMA["numeric_features"]
CATEGORICAL = SCHEMA["categorical_features"]
DEFAULTS = SCHEMA.get("defaults", {})
RANGES = SCHEMA.get("numeric_ranges", {})
OPTIONS = SCHEMA.get("category_options", {})
THRESHOLD = float(SCHEMA.get("selected_threshold", SCHEMA.get("threshold", 0.5574653148651123)))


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

API_KEY = get_secret("API_KEY") or os.getenv("API_KEY")


def api_headers():
    headers = {"Accept": "application/json"}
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
            "API key is not configured. Add API_KEY in Streamlit app "
            "Settings → Secrets. Do not put the key in source code."
        )
    return requests.post(
        f"{API_BASE_URL}{path}",
        json=payload,
        headers={**api_headers(), "Content-Type": "application/json"},
        timeout=API_TIMEOUT,
    )


def show_api_error(response):
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        detail = response.text
    st.error(f"API request failed ({response.status_code}): {detail}")


def make_feature_form():
    record = {}
    st.markdown("Enter the encounter attributes. Defaults are supplied from the project schema.")
    st.caption("All 43 features are required by the API. Review each section before submitting.")

    with st.expander("Admission and encounter details", expanded=True):
        cols = st.columns(2)
        for i, feature in enumerate(NUMERIC):
            cfg = RANGES.get(feature, {})
            default = float(cfg.get("default", DEFAULTS.get(feature, 0)))
            minimum = float(cfg.get("min", default))
            maximum = float(cfg.get("max", max(default, minimum + 1)))
            with cols[i % 2]:
                record[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=min(max(default, minimum), maximum),
                    step=1.0,
                    key=f"single_{feature}",
                )

    with st.expander("Patient, payer, and diagnosis categories", expanded=True):
        first = ["age", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3",
                 "max_glu_serum", "A1Cresult"]
        cols = st.columns(2)
        for i, feature in enumerate(first):
            choices = OPTIONS.get(feature, [])
            default = DEFAULTS.get(feature, choices[0] if choices else "")
            if choices:
                idx = choices.index(default) if default in choices else 0
                with cols[i % 2]:
                    record[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        choices,
                        index=idx,
                        key=f"single_{feature}",
                    )

    with st.expander("Diabetes medications and treatment changes", expanded=False):
        med_features = [f for f in CATEGORICAL if f not in {
            "age", "payer_code", "medical_specialty", "diag_1", "diag_2",
            "diag_3", "max_glu_serum", "A1Cresult"
        }]
        cols = st.columns(2)
        for i, feature in enumerate(med_features):
            choices = OPTIONS.get(feature, [])
            default = DEFAULTS.get(feature, choices[0] if choices else "")
            if choices:
                idx = choices.index(default) if default in choices else 0
                with cols[i % 2]:
                    record[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        choices,
                        index=idx,
                        key=f"single_{feature}",
                    )

    # Return keys in schema order and ensure every feature is present.
    return {feature: record.get(feature, DEFAULTS.get(feature)) for feature in FEATURES}


def render_prediction_result(result):
    probability = float(result["readmission_probability"])
    predicted_class = int(result["predicted_class"])
    st.subheader("Prediction result")
    left, right = st.columns(2)
    left.metric("Readmission probability", f"{probability:.1%}")
    right.metric("Model classification", "Positive" if predicted_class == 1 else "Negative")
    st.progress(min(max(probability, 0.0), 1.0))
    st.write(result.get("predicted_label", ""))
    st.caption(
        f"Classification threshold: {float(result.get('threshold', THRESHOLD)):.4f} "
        f"| Model: {result.get('model_name', 'XGBoost')} "
        f"| Version: {result.get('model_version', 'not supplied')}"
    )
    st.warning(
        "This is an educational model output, not a clinical diagnosis, "
        "treatment recommendation, or substitute for professional judgment."
    )


# ------------------------------------------------------------
# Sidebar and shared header
# ------------------------------------------------------------
st.sidebar.title("GROUP 14")
st.sidebar.caption("Diabetes Readmission Risk Dashboard")
page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Individual Prediction",
        "Batch Prediction",
        "Model Performance",
        "Feature Importance",
        "About Project",
    ],
)
st.sidebar.divider()
st.sidebar.caption("FUSE-AI-201 | Module 6 Deployment")
st.sidebar.caption("Educational prototype")

st.markdown(
    f"""
    <div class="hero">
      <h2 style="margin:0;">Machine Learning-Based Prediction of 30-Day Hospital Readmission Risk for Diabetic Patients</h2>
      <p style="margin:0.5rem 0 0 0;">Group 14 · XGBoost · FastAPI-connected Streamlit dashboard</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="notice"><b>Educational prototype only.</b> '
    'This model has not been clinically validated and must not be used '
    'for clinical decision-making.</div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# HOME
# ------------------------------------------------------------
if page == "Home":
    st.subheader("Project dashboard")
    st.write(
        "Explore the model evaluation, submit an individual encounter, "
        "or upload a batch CSV for API-based predictions."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Input features", "43")
    c2.metric("Selected model", "XGBoost")
    c3.metric("Decision threshold", f"{THRESHOLD:.4f}")
    st.markdown("#### API connection")
    try:
        response = api_get("/health")
        if response.ok:
            health = response.json()
            st.success(
                f"API health: {health.get('status', 'healthy')} · "
                f"Model loaded: {health.get('model_loaded', 'reported by API')}"
            )
            st.json(health)
        else:
            show_api_error(response)
    except requests.RequestException as exc:
        st.error(f"Could not contact the prediction API: {exc}")
    st.info("Select a page from the left navigation to continue.")

# ------------------------------------------------------------
# INDIVIDUAL PREDICTION
# ------------------------------------------------------------
elif page == "Individual Prediction":
    st.subheader("Individual encounter prediction")
    with st.form("individual_prediction_form"):
        features = make_feature_form()
        submitted = st.form_submit_button("Submit prediction", type="primary")
    if submitted:
        try:
            with st.spinner("Sending encounter to the prediction API..."):
                response = api_post("/predict", {"features": features})
            if response.ok:
                body = response.json()
                if body.get("success") and body.get("prediction"):
                    render_prediction_result(body["prediction"])
                    st.caption(body.get("notice", ""))
                else:
                    st.error("The API response did not contain a prediction.")
                    st.json(body)
            else:
                show_api_error(response)
        except (requests.RequestException, RuntimeError) as exc:
            st.error(str(exc))

# ------------------------------------------------------------
# BATCH PREDICTION
# ------------------------------------------------------------
elif page == "Batch Prediction":
    st.subheader("Batch prediction")
    st.write(
        "Upload a CSV file with one row per encounter and exactly the 43 "
        "feature columns listed in the project schema."
    )
    st.download_button(
        "Download blank CSV template",
        data=pd.DataFrame(columns=FEATURES).to_csv(index=False).encode("utf-8"),
        file_name="group14_batch_template.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded, dtype={f: "string" for f in CATEGORICAL})
            st.write(f"Rows: {len(df)} · Columns: {len(df.columns)}")
            missing = sorted(set(FEATURES) - set(df.columns))
            extra = sorted(set(df.columns) - set(FEATURES))
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
            if extra:
                st.warning(f"Extra columns will be excluded: {', '.join(extra)}")
            if len(df) == 0:
                st.error("The CSV contains no records.")
            elif len(df) > MAX_BATCH_SIZE:
                st.error(f"The API accepts at most {MAX_BATCH_SIZE} records per request.")
            elif not missing and st.button("Run batch predictions", type="primary"):
                records = df[FEATURES].where(pd.notna(df[FEATURES]), None).to_dict(orient="records")
                try:
                    with st.spinner("Submitting batch to the prediction API..."):
                        response = api_post("/predict/batch", {"records": records})
                    if response.ok:
                        body = response.json()
                        predictions = body.get("predictions", [])
                        if len(predictions) != len(df):
                            st.error("The API returned a different number of predictions than submitted.")
                        else:
                            result_df = pd.concat(
                                [df.reset_index(drop=True), pd.DataFrame(predictions)],
                                axis=1,
                            )
                            st.success(f"Completed {len(predictions)} predictions.")
                            st.dataframe(result_df, use_container_width=True)
                            st.download_button(
                                "Download prediction results",
                                data=result_df.to_csv(index=False).encode("utf-8"),
                                file_name="group14_batch_predictions.csv",
                                mime="text/csv",
                            )
                            st.caption(body.get("notice", ""))
                    else:
                        show_api_error(response)
                except (requests.RequestException, RuntimeError) as exc:
                    st.error(str(exc))
            st.dataframe(df.head(10), use_container_width=True)
        except Exception as exc:
            st.error(f"Could not read the CSV file: {exc}")

# ------------------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------------------
elif page == "Model Performance":
    st.subheader("Model evaluation")
    st.caption("Reported project evaluation metrics. These are fixed evaluation results, not live API metrics.")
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
    for i, (name, value) in enumerate(metrics.items()):
        cols[i % 4].metric(name, f"{value:.4f}")
    st.bar_chart(pd.DataFrame(
        {"Metric": list(metrics.keys()), "Score": list(metrics.values())}
    ).set_index("Metric"))
    st.warning(
        "Precision and recall are relatively low. Interpret positive and negative "
        "classifications cautiously; the dashboard is for demonstration and learning."
    )

# ------------------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------------------
elif page == "Feature Importance":
    st.subheader("Feature importance")
    candidates = [
        APP_DIR / "feature_importance.csv",
        APP_DIR.parent / "models" / "feature_importance.csv",
        APP_DIR.parent / "evaluation" / "feature_importance.csv",
    ]
    importance_path = next((p for p in candidates if p.exists()), None)
    if importance_path is None:
        st.info(
            "Feature-importance data has not yet been added to the repository. "
            "Upload feature_importance.csv into the streamlit/ folder to display it."
        )
    else:
        try:
            importance = pd.read_csv(importance_path)
            st.dataframe(importance, use_container_width=True)
            numeric_cols = importance.select_dtypes(include="number").columns.tolist()
            feature_col = next(
                (c for c in importance.columns if c.lower() in {"feature", "feature_name", "name"}),
                importance.columns[0],
            )
            value_col = next(
                (c for c in numeric_cols if c.lower() in {"importance", "importance_score", "gain", "weight"}),
                numeric_cols[0] if numeric_cols else None,
            )
            if value_col:
                chart_df = importance[[feature_col, value_col]].dropna()
                chart_df = chart_df.sort_values(value_col, ascending=False).head(20)
                st.bar_chart(chart_df.set_index(feature_col))
            else:
                st.warning("Could not identify a numeric importance column in this CSV.")
        except Exception as exc:
            st.error(f"Could not load feature importance: {exc}")

# ------------------------------------------------------------
# ABOUT PROJECT
# ------------------------------------------------------------
elif page == "About Project":
    st.subheader("About the project")
    st.markdown(
        """
        **Project:** Machine Learning-Based Prediction of 30-Day Hospital
        Readmission Risk for Diabetic Patients

        **Team:** Group 14

        **Selected model:** XGBoost

        **Architecture:** Streamlit user interface → authenticated FastAPI
        endpoints → deployed prediction service.

        **Input:** 43 encounter-level features, consisting of 10 numeric and
        33 categorical variables.

        **Target:** `target`, where class 1 represents readmission within
        30 days and class 0 represents readmission after 30 days or no
        readmission, as defined in the project schema.
        """
    )
    st.markdown("#### API endpoints")
    st.code(
        f"Base URL: {API_BASE_URL}\n"
        "GET  /health\n"
        "POST /predict\n"
        "POST /predict/batch\n"
        "POST /docs",
        language="text",
    )
    st.markdown("#### Limitations")
    st.write(
        "The project uses historical hospital encounter data and is an "
        "educational prototype. It has not been clinically validated. "
        "Its performance, data context, and threshold do not establish "
        "clinical utility or suitability for use in another healthcare system."
    )

st.sidebar.divider()
st.sidebar.caption("Group 14 · Educational use only")
