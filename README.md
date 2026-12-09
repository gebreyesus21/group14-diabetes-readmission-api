# Group 14 – Diabetes 30-Day Hospital Readmission Risk Prediction

**YEEAP Capstone Project | FUSE AI-201: AI Model Development and Implementation | Module 6**

## 1. Project Overview

**Project Title:** Machine Learning-Based Prediction of 30-Day Hospital Readmission Risk for Diabetic Patients

Group 14 developed an educational machine-learning application to estimate the likelihood that an eligible hospital encounter involving a patient with diabetes will have a recorded readmission within 30 days.

The project uses the public **Diabetes 130-US Hospitals for Years 1999–2008** dataset. It demonstrates the machine-learning development lifecycle, model evaluation, API development, containerization, deployment preparation, monitoring, drift analysis, retraining evaluation, and model governance.

The application is intended for educational demonstration and model evaluation only. It is not a clinically validated medical device and must not be used to make patient-care, treatment, discharge, or resource-allocation decisions.

## 2. Project Information

| Item | Details |
|---|---|
| Group | Group 14 |
| Course | FUSE AI-201 |
| Programme | YEEAP |
| Domain | Healthcare |
| Dataset | Diabetes 130-US Hospitals (1999–2008) |
| Machine-learning task | Binary classification |
| Selected model | XGBoost |
| Application | Streamlit |
| API framework | FastAPI |
| Containerization | Docker |
| Deployment platform | Render |

## 3. Group Members

1. Ababa Gudisa Lebeta
2. Abraham Gebremedhin Kebedow
3. Amanuel Tadele Kinati
4. Ebisa Chemeda Kesi
5. Eyob Tekaligne Koricha
6. Frehiwot Tsegazeab Kidane
7. Gebreyesus Gebrerufael Kidanu – Group Leader
8. Geremew Dessalegn Kersie
9. Muna Abdulsemed Kedir
10. Yohannes Kebede

## 4. Prediction Target

The project uses the original `readmitted` column to create a binary target:

- **Class 1:** `readmitted == '<30'`, representing a recorded readmission within 30 days.
- **Class 0:** `readmitted == '>30'` or `readmitted == 'NO'`, representing no recorded readmission within 30 days.

Class 0 does not mean that a patient was never readmitted. It means that the encounter was not labelled as a readmission within 30 days in the dataset.

The model estimates the probability of a recorded 30-day readmission for an eligible diabetic hospital encounter.

## 5. Dataset and Preparation

The project uses the UCI Diabetes 130-US Hospitals dataset, containing 101,766 hospital encounters from 71,518 patients across 130 US hospitals.

The modelling dataset contains 99,343 encounters after the specified discharge-disposition exclusions.

Data preparation included:

- Data quality inspection and cleaning.
- Missing-value and categorical-value handling.
- Exclusion of specified discharge disposition records.
- Removal of identifiers from model predictors.
- Patient-level grouping during data partitioning to reduce leakage.
- Preparation of numeric and categorical features for model training.

The dataset is historical and US-based. Its results do not establish generalizability to Ethiopian hospitals or current clinical practice.

## 6. Machine-Learning Model

Group 14 selected an XGBoost classification pipeline for the final application.

The pipeline includes:

- Data preprocessing using a `ColumnTransformer`.
- Numeric and categorical feature handling.
- XGBoost classification.
- Probability estimation.
- A selected classification threshold of approximately **0.5575**.

The saved model expects 43 input features.

**Model artifact:** `models/readmission_pipeline.joblib`

**Input schema:** `models/input_schema.json`

## 7. Final Test Results

The selected model was evaluated using a held-out test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 75.83% |
| Precision | 19.08% |
| Recall | 35.18% |
| F1-score | 0.2474 |
| ROC-AUC | 0.6398 |
| PR-AUC | 0.1902 |
| Brier score | 0.2235 |
| Top-20% recall | 34.17% |

The test set contained 14,849 encounters, including 1,677 positive cases.

The results show that the model can identify some encounters associated with recorded 30-day readmission, but its predictive performance and probability calibration remain limited.

The proposed performance targets were not all achieved. These results are reported transparently rather than presenting the model as clinically reliable.

## 8. Application and Deployment

### Streamlit Application

The Streamlit dashboard provides an educational interface for exploring the project and demonstrating predictions.

**[Open Group 14 – Diabetes Readmission Risk Prediction App](https://8501-m-s-use1b4-wdv8e9mk4hs8-b.us-east1.prod.r.colab.dev/)**

The application includes:

- Home and project overview.
- Individual prediction.
- Batch prediction.
- Model performance.
- Feature importance.
- About the project.

The Streamlit application sends prediction requests to the FastAPI service. It does not perform local model inference for these prediction requests.

**Important:** The current Streamlit address is provided by a Google Colab session. It is temporary and may become unavailable when the session ends.

### FastAPI Prediction Service

The prediction API is deployed on Render.

- API service: https://group14-diabetes-readmission-api.onrender.com
- Health check: https://group14-diabetes-readmission-api.onrender.com/health
- Interactive API documentation: https://group14-diabetes-readmission-api.onrender.com/docs

The API provides individual and batch prediction endpoints, input validation, health checks, and API-key authentication for prediction requests.

API credentials must be stored securely as environment variables and must never be committed to the repository.

### Docker

Docker was used to package the API and model dependencies into a reproducible container.

The project includes a Dockerfile and supporting configuration for building and running the API container.

## 9. Module 6 Implementation

The following Module 6 activities were completed:

| Module | Implementation |
|---|---|
| 6.1 | MLflow experiment tracking and model registry |
| 6.2 | FastAPI REST prediction service |
| 6.3 | Docker containerization |
| 6.4 | GitHub and Render deployment |
| 6.5 | Streamlit application integration |
| 6.6 | Prediction-service monitoring and logging |
| 6.7 | Data and model drift analysis |
| 6.8 | Controlled retraining evaluation |
| 6.9 | Model versioning and governance documentation |
| 6.10 | Final presentation and project retrospective preparation |

### Monitoring

The API records operational information such as request identifiers, timestamps, processing latency, prediction counts, model version, and HTTP status.

Raw patient input features are not intentionally written to the application monitoring logs.

### Drift Detection

The project compares reference training data with held-out test data using statistical drift indicators.

The results are an offline demonstration, not evidence of continuous monitoring or temporal production drift.

### Retraining

A candidate retraining experiment was conducted and evaluated against the existing model.

The candidate was not approved for promotion because its validation results were worse across the reported evaluation metrics. The existing champion model, Version 1, remained unchanged.

### Governance

The project includes a model card, version history, audit-trail policy, fairness and bias policy, incident response policy, and model retirement policy.

Subgroup fairness assessment remains outstanding.

## 10. Repository Structure

```text
Group14_Module6_Final_Assignment_Submission/
│
├── A_Project_Portfolio/
│   ├── application/
│   │   ├── app.py
│   │   ├── requirements.txt
│   │   ├── input_schema.json
│   │   ├── test_metrics.json
│   │   ├── feature_importance.csv
│   │   └── final_test_confusion_matrix.png
│   │
│   ├── models/
│   │   └── readmission_pipeline.joblib
│   │
│   ├── evaluation/
│   │   ├── test_metrics.json
│   │   ├── feature_importance.csv
│   │   └── final_test_confusion_matrix.png
│   │
│   ├── screenshots/
│   ├── evidence/
│   │   ├── 6.1_mlflow_tracking/
│   │   ├── 6.2_fastapi/
│   │   ├── 6.6_monitoring/
│   │   ├── 6.7_drift_detection/
│   │   ├── 6.8_retraining/
│   │   └── 6.9_governance/
│   │
│   ├── documentation/
│   │   ├── Module6_1_MLflow_Tracking_and_Registry_Report.md
│   │   ├── Module6_2_FastAPI_REST_API_Report.md
│   │   ├── Module6_5_Streamlit_Integration_Report.md
│   │   ├── Module6_6_Production_Monitoring_Report.md
│   │   ├── Module6_7_Data_and_Model_Drift_Detection_Report.md
│   │   ├── Module6_8_Automated_Retraining_Pipeline_Report.md
│   │   ├── Module6_9_Model_Versioning_Governance_and_Documentation_Report.md
│   │   ├── Monitoring_Support_and_Maintenance_Plan.md
│   │   └── Group14_Simulated_Data_Statement.md
│   │
│   └── README.md
│
├── B_Capstone_Video/
├── C_Written_Retrospective/
└── D_Simulated_Data_Statement/
```

The portfolio contains the application, model artifacts, evaluation outputs, documentation, and implementation evidence. The secure API source is maintained in the group's private GitHub repository rather than exposing credentials or deployment secrets in the portfolio.

## 11. Installation and Local Setup

### Requirements

- Python 3.10 or later, subject to package compatibility.
- pip.
- Git (optional).
- Access to the deployed prediction API for live prediction functionality.

### Install dependencies

Open a terminal in the application directory and run:

```bash
pip install -r requirements.txt
```

### Configure the API connection

Set the API base URL and API key as environment variables.

Do not place API keys directly in source code, README files, screenshots, or public repositories.

### Run the Streamlit application

```bash
streamlit run app.py
```

The application will start locally and provide a browser address in the terminal.

## 12. Testing and Verification

The project includes verification of:

- API health and model-loading status.
- Individual predictions.
- Batch predictions.
- Missing and invalid input handling.
- Authentication for prediction endpoints.
- Docker container health.
- Streamlit integration with the deployed API.
- MLflow model registration and prediction consistency.
- Monitoring log generation.
- Offline drift analysis.
- Retraining candidate evaluation.
- Governance documentation and artifact checks.

Testing used benchmark or synthetic, non-identifiable demonstration inputs where appropriate. Synthetic demonstration inputs were not used to train or evaluate the final model.

## 13. Limitations and Responsible Use

The project has several important limitations:

1. The dataset covers historical US hospital encounters from 1999–2008.
2. The model has not been clinically validated.
3. Predictive performance and probability calibration are limited.
4. Subgroup fairness assessment has not yet been completed.
5. Offline drift analysis does not establish real-world temporal stability.
6. Continuous production monitoring and scheduled automatic retraining are not implemented.
7. Results cannot be assumed to generalize to Ethiopian hospitals or other healthcare systems.

This application is an educational prototype. It must not be used to diagnose patients, determine treatment, make discharge decisions, or allocate healthcare resources.

Any future use with local hospital data would require institutional authorization, ethics and privacy review, external validation, security safeguards, and appropriate clinical governance.

## 14. Future Improvements

Possible future work includes:

- External validation using more recent and geographically diverse data.
- Probability calibration and further model improvement.
- Subgroup fairness and bias assessment.
- More comprehensive model explainability.
- Durable monitoring storage and operational alerting.
- Testing automated retraining with newly labelled data.
- Improved application availability through permanent hosting.
- Security and governance review before any real-world use.

## 15. Project Conclusion

Group 14 has developed an end-to-end educational machine-learning prototype for estimating recorded 30-day hospital readmission risk among diabetic hospital encounters.

The project demonstrates data preparation, model development, evaluation, experiment tracking, API development, Docker containerization, cloud deployment, Streamlit integration, monitoring, drift analysis, retraining evaluation, and model governance.

The implementation provides a practical demonstration of the AI development and deployment lifecycle while documenting its performance limitations, outstanding fairness assessment, and responsible-use boundaries.

**Project Status:** Module 6 implementation and portfolio prepared. The capstone video must be recorded and added to the submission package before final submission.

---

**Group 14 | YEEAP | FUSE AI-201**

**Educational Prototype Only – Not for Clinical Decision-Making**
